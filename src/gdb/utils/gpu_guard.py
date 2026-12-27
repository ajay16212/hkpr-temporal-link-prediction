r"""Exclusive GPU lock, run-level accounting and a hard campaign budget.

Why this exists (ledger L73a-c). Process-grep guards silently failed (``WMIC.exe`` is absent on this host),
two queues ran concurrently, four trainers shared one 8 GiB card and two runs died with CUDA illegal-memory
errors. "The GPU looks idle" is not evidence that nothing is armed. The only reliable concurrency control is a
lock **held by the process that uses the GPU**, enforced by the operating system.

Design.

* ``acquire`` takes a **non-blocking exclusive OS lock** on ``<root>/gpu.lock`` (``msvcrt.locking`` on
  Windows, ``fcntl.flock`` elsewhere). A second trainer therefore raises :class:`GpuBusy` immediately,
  whoever launched it. The OS releases the lock when the process dies, however it dies.
* The owner writes ``gpu_owner.json`` (run id, pid, tag, start, heartbeat). If a new owner finds a
  ``running`` record whose run id has no terminal accounting entry, the previous owner died without
  releasing: its time is booked as ``killed_unreleased`` using its last heartbeat. Killed runs are
  therefore **never missing from the accounting**.
* Every run appends one JSON line to ``gpu_accounting.jsonl``. Wall time of the lock-holding process is the
  project's GPU-process-hour convention (ledger L50).
* A campaign has a hard cap in seconds. :meth:`GpuGuard.remaining_s` is checked by the trainer itself, so the
  stop does not depend on an external supervisor surviving.

Accounting is conservative: for a run that died without a final heartbeat the booked time is bounded below by
its last heartbeat, so the true time may exceed the booked time by at most one heartbeat interval.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

if os.name == "nt":  # pragma: no cover - platform branch
    import msvcrt
else:  # pragma: no cover
    import fcntl

REPO = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = REPO / "results" / "gpu"
HEARTBEAT_S = 15.0
TERMINAL = {"ok", "killed_unreleased", "killed_by_runner", "budget_stop", "stalled"}


class GpuBusy(RuntimeError):
    """Another process holds the GPU lock."""


class BudgetExhausted(RuntimeError):
    """The campaign's GPU-second cap is already spent."""


def _atomic_write(path: Path, payload: dict[str, Any], retries: int = 25) -> None:
    """Write ``payload`` to ``path`` atomically, tolerating a reader holding the destination open.

    On Windows ``os.replace`` raises ``PermissionError`` while *any* process has the destination open, even
    for a microsecond. The queue runner polls ``gpu_owner.json`` every few seconds, and one such collision
    killed a healthy training run (ledger L93). The retry is bounded (~3 s worst case); readers hold the file
    for far less.
    """
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    delay = 0.01
    for _ in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(delay)
            delay = min(delay * 1.6, 0.25)
    tmp.unlink(missing_ok=True)
    raise PermissionError(f"could not replace {path} after {retries} attempts")


def read_accounting(root: Path = DEFAULT_ROOT) -> list[dict[str, Any]]:
    """All accounting entries, oldest first. Malformed lines are skipped, never fatal."""
    p = root / "gpu_accounting.jsonl"
    out: list[dict[str, Any]] = []
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def append_accounting(entry: dict[str, Any], root: Path = DEFAULT_ROOT) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "gpu_accounting.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def campaign_used_s(campaign: str, root: Path = DEFAULT_ROOT) -> float:
    r"""Booked GPU-process seconds for ``campaign``: :math:`\sum_i \text{wall}_i` over terminal entries."""
    return float(
        sum(e.get("wall_s", 0.0) for e in read_accounting(root) if e.get("campaign") == campaign)
    )


def read_campaign(root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    p = root / "campaign.json"
    if not p.exists():
        raise FileNotFoundError(f"no campaign registered at {p}; create it with set_campaign()")
    return json.loads(p.read_text(encoding="utf-8"))


def set_campaign(name: str, cap_s: float, root: Path = DEFAULT_ROOT) -> None:
    """Register (or replace) the active campaign and its hard cap in GPU-process seconds."""
    root.mkdir(parents=True, exist_ok=True)
    _atomic_write(
        root / "campaign.json", {"name": name, "cap_s": float(cap_s), "registered": time.time()}
    )


class GpuGuard:
    """Context manager holding the exclusive GPU lock for the lifetime of one run."""

    def __init__(self, tag: str, argv: list[str] | None = None, root: Path = DEFAULT_ROOT) -> None:
        self.tag = tag
        self.argv = argv if argv is not None else sys.argv[1:]
        self.root = root
        self.run_id = uuid.uuid4().hex[:12]
        self._fh: Any = None
        self._t0 = 0.0
        self._last_beat = 0.0
        self._prior_used = 0.0
        self.campaign = ""
        self.cap_s = 0.0
        self._released = False
        self.beat_failures = 0

    # -- locking ---------------------------------------------------------------------------------
    def _try_lock(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        lock_path = self.root / "gpu.lock"
        fh = open(lock_path, "a+b")  # noqa: SIM115 - held for the process lifetime on purpose
        try:
            if fh.seek(0, 2) == 0:
                fh.write(b"x")
                fh.flush()
            fh.seek(0)
            if os.name == "nt":
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:  # pragma: no cover
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            fh.close()
            owner = self._read_owner()
            raise GpuBusy(f"GPU lock held (owner={owner})") from exc
        self._fh = fh

    def _read_owner(self) -> dict[str, Any] | None:
        p = self.root / "gpu_owner.json"
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _recover_stale_owner(self) -> None:
        """Book the time of a previous owner that died without releasing."""
        prev = self._read_owner()
        if not prev or prev.get("status") != "running":
            return
        done = {
            e.get("run_id")
            for e in read_accounting(self.root)
            if e.get("status") not in (None, "running")
        }
        if prev.get("run_id") in done:
            return
        wall = max(0.0, float(prev.get("heartbeat", prev["t_start"])) - float(prev["t_start"]))
        append_accounting(
            {
                "run_id": prev["run_id"],
                "campaign": prev.get("campaign"),
                "tag": prev.get("tag"),
                "pid": prev.get("pid"),
                "t_start": prev["t_start"],
                "t_end": prev.get("heartbeat"),
                "wall_s": wall,
                "status": "killed_unreleased",
                "note": "owner died without releasing; wall is heartbeat-bounded (lower bound)",
            },
            self.root,
        )

    # -- public API ------------------------------------------------------------------------------
    def acquire(self) -> GpuGuard:
        self._try_lock()
        try:
            self._recover_stale_owner()
            camp = read_campaign(self.root)
            self.campaign, self.cap_s = camp["name"], float(camp["cap_s"])
            self._prior_used = campaign_used_s(self.campaign, self.root)
            if self._prior_used >= self.cap_s:
                raise BudgetExhausted(
                    f"campaign {self.campaign!r}: {self._prior_used:.0f}s used of {self.cap_s:.0f}s cap"
                )
        except Exception:
            self._unlock()
            raise
        self._t0 = time.time()
        self._last_beat = 0.0
        self.beat(force=True)
        return self

    def remaining_s(self) -> float:
        """Seconds left in the campaign, counting this run's elapsed time."""
        return self.cap_s - self._prior_used - (time.time() - self._t0)

    def elapsed_s(self) -> float:
        return time.time() - self._t0

    def beat(self, force: bool = False, **extra: Any) -> None:
        """Refresh the owner heartbeat (rate-limited to ``HEARTBEAT_S``)."""
        now = time.time()
        if not force and now - self._last_beat < HEARTBEAT_S:
            return
        self._last_beat = now
        try:
            _atomic_write(
                self.root / "gpu_owner.json",
                {
                    "run_id": self.run_id,
                    "campaign": self.campaign,
                    "tag": self.tag,
                    "pid": os.getpid(),
                    "t_start": self._t0,
                    "heartbeat": now,
                    "status": "running",
                    "argv": self.argv[:24],
                    **extra,
                },
            )
        except OSError:
            # A missed heartbeat only makes the stall detector's view slightly stale; it must never abort
            # the run being supervised. The failure is counted so it is visible in the report.
            self.beat_failures += 1

    def release(self, status: str = "ok", **extra: Any) -> float:
        """Book this run's wall time and free the lock. Idempotent. Returns booked seconds."""
        if self._released:
            return 0.0
        self._released = True
        t_end = time.time()
        wall = t_end - self._t0
        append_accounting(
            {
                "run_id": self.run_id,
                "campaign": self.campaign,
                "tag": self.tag,
                "pid": os.getpid(),
                "t_start": self._t0,
                "t_end": t_end,
                "wall_s": wall,
                "status": status,
                "argv": self.argv[:24],
                **extra,
            },
            self.root,
        )
        try:
            _atomic_write(
                self.root / "gpu_owner.json",
                {
                    "run_id": self.run_id,
                    "status": status,
                    "t_end": t_end,
                    "heartbeat": t_end,
                    "t_start": self._t0,
                },
            )
        except OSError:
            pass  # accounting is already booked above; the lock must be released regardless
        finally:
            self._unlock()
        return wall

    def _unlock(self) -> None:
        if self._fh is None:
            return
        try:
            self._fh.seek(0)
            if os.name == "nt":
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:  # pragma: no cover
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> GpuGuard:
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            self.release("ok")
        elif exc_type is KeyboardInterrupt:
            self.release("killed_by_runner", note="KeyboardInterrupt")
        else:
            self.release(f"error:{exc_type.__name__}")


def accounting_summary(campaign: str, root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    """Totals by status and by tag, for the final report."""
    rows = [e for e in read_accounting(root) if e.get("campaign") == campaign]
    by_status: dict[str, float] = {}
    by_tag: dict[str, float] = {}
    for e in rows:
        by_status[e["status"]] = by_status.get(e["status"], 0.0) + e.get("wall_s", 0.0)
        by_tag[e["tag"]] = by_tag.get(e["tag"], 0.0) + e.get("wall_s", 0.0)
    return {
        "campaign": campaign,
        "n_runs": len(rows),
        "total_s": sum(e.get("wall_s", 0.0) for e in rows),
        "total_h": sum(e.get("wall_s", 0.0) for e in rows) / 3600.0,
        "by_status_s": by_status,
        "by_tag_s": by_tag,
    }

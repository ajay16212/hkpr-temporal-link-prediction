"""Serial GPU job queue with a hard wall-clock cutoff (Phase 8 official campaign).

* Waits for ``--after-pid`` to exit (tasklist polling, no WMIC).
* Before every job, re-reads the JSON job file, so pending jobs may be appended or reordered while
  the queue runs. Jobs already in the ledger with returncode 0 are skipped; a failed job is recorded and
  not retried automatically.
* Never starts a job whose estimated end (``est_h``) would pass ``--cutoff`` (ISO local time). This
  protects the reserved finalisation window.

Job file: ``[{"id": str, "args": [script, ...], "est_h": float}, ...]``; ``args[0]`` is relative to scripts/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


def alive(pid: int) -> bool:
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True
    ).stdout
    return str(pid) in out


def done_ids(ledger: Path) -> set[str]:
    if not ledger.is_file():
        return set()
    ids = set()
    for line in ledger.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        ids.add(rec["id"])  # success or failure: never auto-retried
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--after-pid", type=int, default=0)
    ap.add_argument("--cutoff", required=True, help="local ISO time, e.g. 2026-12-22T18:00")
    a = ap.parse_args()
    jobs_path, ledger = Path(a.jobs), Path(a.ledger)
    cutoff = datetime.fromisoformat(a.cutoff)
    logs = REPO / "results" / "phase8_hkpr" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    while a.after_pid and alive(a.after_pid):
        time.sleep(60)
    while True:
        jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
        finished = done_ids(ledger)
        pending = [j for j in jobs if j["id"] not in finished]
        if not pending:
            break
        job = None
        for j in pending:
            if datetime.now() + timedelta(hours=float(j["est_h"])) <= cutoff:
                job = j
                break
            with ledger.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "id": j["id"],
                            "skipped": "would pass cutoff",
                            "returncode": None,
                            "time": datetime.now().isoformat(timespec="seconds"),
                        }
                    )
                    + "\n"
                )
        if job is None:
            continue
        log = logs / f"{job['id']}.log"
        start = datetime.now()
        with log.open("w", encoding="utf-8") as fh:
            rc = subprocess.run(
                [PY, "-u", str(REPO / "scripts" / job["args"][0]), *job["args"][1:]],
                cwd=REPO,
                stdout=fh,
                stderr=subprocess.STDOUT,
            ).returncode
        with ledger.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "id": job["id"],
                        "start": start.isoformat(timespec="seconds"),
                        "end": datetime.now().isoformat(timespec="seconds"),
                        "returncode": rc,
                        "log": str(log.relative_to(REPO)),
                    }
                )
                + "\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

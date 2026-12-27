"""Serial Phase 8 job queue: one subprocess per (dataset, arm, seed, stage); failures are logged, not fatal."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "phase8_hkpr"
PY = sys.executable


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="JSON list of [dataset, arm, seed, confirm]")
    ap.add_argument("--name", required=True)
    ap.add_argument("--after-pid", type=int, default=0, help="wait until this process exits")
    a = ap.parse_args()
    if a.after_pid:
        import time

        while (
            subprocess.run(
                ["tasklist", "/FI", f"PID eq {a.after_pid}"], capture_output=True, text=True
            ).stdout.find(str(a.after_pid))
            >= 0
        ):
            time.sleep(30)
    jobs = json.loads(Path(a.jobs).read_text(encoding="utf-8"))
    logdir = OUT / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    ledger = OUT / "queue_ledger.jsonl"
    for dataset, arm, seed, confirm in jobs:
        stage = "confirm" if confirm else "screen"
        tag = f"{stage}_{dataset}_{arm}_s{seed}"
        log = logdir / f"{tag}.log"
        if arm == "CRAFT-R+A1":
            cmd = [
                PY,
                "-u",
                str(REPO / "scripts" / "phase8_craft_ref.py"),
                "--dataset",
                dataset,
                "--seed",
                str(seed),
            ]
        elif arm == "HKPR_ID":
            cmd = [
                PY,
                "-u",
                str(REPO / "scripts" / "phase8b_hkpr_id.py"),
                "--dataset",
                dataset,
                "--seed",
                str(seed),
            ]
        else:
            cmd = [
                PY,
                "-u",
                str(REPO / "scripts" / "phase8_hkpr.py"),
                "--dataset",
                dataset,
                "--arm",
                arm,
                "--seed",
                str(seed),
            ]
        if confirm:
            cmd.append("--confirm")
        start = dt.datetime.now().isoformat(timespec="seconds")
        with log.open("w", encoding="utf-8") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(REPO))
        rec = {
            "queue": a.name,
            "job": tag,
            "start": start,
            "end": dt.datetime.now().isoformat(timespec="seconds"),
            "returncode": rc,
            "log": str(log.relative_to(REPO)),
        }
        with ledger.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

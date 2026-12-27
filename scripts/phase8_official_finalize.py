"""Regenerate every official-evaluation artefact from saved runs (CPU only; no training, no re-scoring)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STEPS = [
    ["scripts/phase8_official_stats.py"],  # primary: seeds 0-2
    ["scripts/phase8_official_stats.py", "--extension"],  # seeds 0-4, separate *_s5 files
    ["scripts/phase8_robustness.py"],
    ["scripts/phase8_robustness.py", "--extension"],
    ["scripts/phase8_screens_csv.py"],
    ["scripts/phase8_buckets.py", "--scope", "official"],
    ["scripts/phase8_buckets.py", "--scope", "inner"],
    ["scripts/make_tables.py", "--phase8"],
    ["scripts/phase8_figures.py"],
    ["scripts/phase8_official_report.py"],
    ["scripts/phase8_report.py"],
    ["scripts/phase8_final_report.py"],
]


def main() -> int:
    log = REPO / "results" / "phase8_hkpr" / "logs" / "official_finalize.log"
    with log.open("w", encoding="utf-8") as fh:
        for step in STEPS:
            rc = subprocess.call(
                [sys.executable, *step], cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT
            )
            fh.write(f"\n=== {' '.join(step)} -> rc={rc}\n")
            fh.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

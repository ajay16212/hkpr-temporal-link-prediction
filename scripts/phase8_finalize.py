"""Regenerate every Phase 8 artifact from saved runs (no training, no held-out data)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STEPS = [
    ["scripts/phase8_summarize.py"],
    ["scripts/phase8_confirm_stats.py"],
    ["scripts/phase8_inspect.py"],
    ["scripts/phase8_selfmatch.py"],
    ["scripts/make_tables.py", "--phase8"],
    ["scripts/phase8_report.py"],
    ["scripts/phase8_buckets.py", "--scope", "inner"],
    ["scripts/phase8_figures.py"],
]


def main() -> int:
    log = REPO / "results" / "phase8_hkpr" / "logs" / "finalize.log"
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

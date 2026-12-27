"""Write SHA-256 digests of the final Phase 8 deliverables (read-only over the artefacts).

Output: ``results/phase8_hkpr/ARTIFACT_HASHES.csv`` with columns ``group, path, bytes, sha256``.
Groups: main figures, appendix figures, draw.io sources, tables, freeze records, reports, key CSVs.
Superseded figures under ``figures/archive/`` are listed too, so an archived version can be identified.

Usage: ``python scripts/phase8_artifact_hashes.py``
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "phase8_hkpr"
FIG = RES / "figures"

GROUPS: dict[str, list[str]] = {
    "figure_main": ["figures/main/*"],
    "figure_appendix": ["figures/appendix/*"],
    "figure_source": ["figures/architecture_src/*.drawio"],
    "figure_archive": ["figures/archive/**/*"],
    "table": ["tables/*.tex"],
    "freeze": [
        "official/FREEZE.json",
        "official/PROTOCOL.md",
        "PREREGISTRATION.md",
        "MATHEMATICAL_FORMULATION.md",
    ],
    "manifest": ["LARGE_FILES.sha256"],
    "results_csv": [
        "official/official_results.csv",
        "official/official_summary.csv",
        "official/official_paired_tests.csv",
        "official/official_summary_s5.csv",
        "official/official_paired_tests_s5.csv",
        "official/robustness.csv",
        "official/robustness_time_blocks.csv",
        "official/config_reconciliation.csv",
        "official/training_budgets.csv",
        "stageC_runs.csv",
        "stageC_paired_tests.csv",
        "exploratory_screens.csv",
        "rxm_screen.csv",
        "stageC_ablation_tests.csv",
        "bucket_decomposition_official.csv",
        "bucket_decomposition_inner.csv",
    ],
    "report": ["*.md", "figures/*.md"],
}


def sha256(p: Path) -> str:
    """Hex SHA-256 of a file, streamed in 1 MiB chunks."""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect() -> list[tuple[str, Path]]:
    """(group, path) pairs for every existing file matched by ``GROUPS``, without duplicates."""
    seen: set[Path] = set()
    out: list[tuple[str, Path]] = []
    for g, pats in GROUPS.items():
        for pat in pats:
            for p in sorted(RES.glob(pat)):
                if p.is_file() and p not in seen:
                    seen.add(p)
                    out.append((g, p))
    return out


def main() -> int:
    dst = RES / "ARTIFACT_HASHES.csv"
    items = [(g, p) for g, p in collect() if p != dst]
    with dst.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "path", "bytes", "sha256"])
        for g, p in items:
            w.writerow([g, p.relative_to(REPO).as_posix(), p.stat().st_size, sha256(p)])
    print(f"wrote {dst} ({len(items)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

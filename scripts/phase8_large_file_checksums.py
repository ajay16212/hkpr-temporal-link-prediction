r"""Write SHA-256 checksums of the large Phase 8 binaries that are not suitable for plain Git.

Covers every ``*.pt`` (checkpoints), ``*.npy`` (per-query reciprocal ranks, negatives, score dumps),
``prediction_trace.csv`` and any other file of at least 2 MB (e.g. ``validation_a_predictions.csv``) under
``results/phase8_hkpr/``, excluding ``figures/`` (kept in Git). Output: ``results/phase8_hkpr/LARGE_FILES.sha256``
in ``sha256sum`` format (``<digest>  <path relative to the repo>``), plus a size summary on stdout.
Read-only with respect to the files it hashes.

Usage: ``python scripts/phase8_large_file_checksums.py``
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "phase8_hkpr"
OUT = RES / "LARGE_FILES.sha256"
BIG = 2_000_000  # bytes


def sha256(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def large_files() -> list[Path]:
    fs = [p for p in RES.rglob("*") if p.is_file()]
    return sorted(
        p
        for p in fs
        if (
            p.suffix in (".pt", ".npy")
            or p.name == "prediction_trace.csv"
            or p.stat().st_size >= BIG
        )
        and "archive" not in p.parts
        and "figures" not in p.parts
        and p != OUT
    )


def main() -> int:
    files = large_files()
    n, size = Counter(), Counter()
    lines = []
    for p in files:
        rel = p.relative_to(REPO).as_posix()
        lines.append(f"{sha256(p)}  {rel}")
        k = p.suffix if p.suffix in (".pt", ".npy") else p.name
        n[k] += 1
        size[k] += p.stat().st_size
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for k in sorted(n):
        print(f"{k}: {n[k]} files, {size[k] / 1e6:.0f} MB")
    print(f"wrote {OUT} ({len(lines)} entries, {sum(size.values()) / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

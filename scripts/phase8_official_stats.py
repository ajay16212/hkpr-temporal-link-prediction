r"""Official-test statistics for Phase 8 (reads only ``official/official_results.csv`` and run artefacts).

Per dataset and protocol (FC = full catalogue, STD = CRAFT reference 100 negatives):
seed-averaged per-query reciprocal ranks; paired contiguous 10-block bootstrap (2000 resamples) of
:math:`\Delta=\overline{RR}_{A}-\overline{RR}_{B}`; two-sided :math:`p` floored at 1/2000; Holm within each
dataset × protocol family. HKPR is the primary method. HKPR_RXM (exploratory) is tested in its own family.
FC and STD are never compared with each other.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from phase8_confirm_stats import holm, paired  # noqa: E402

OUT = REPO / "results" / "phase8_hkpr" / "official"
PRIMARY_BASELINES = ("CRAFT-R+A1", "PARAM_MATCHED", "TRACE", "LocalGlobal")
FILES = {"FC": "confirmation_rr.npy", "STD": "test_std_rr.npy"}
# Preregistered primary evidence = seeds 0-2 (PROTOCOL.md). Seeds 3-4 are a separately reported extension.
PRIMARY_SEEDS = (0, 1, 2)
EXTENSION_SEEDS = (0, 1, 2, 3, 4)


def load(seeds: tuple[int, ...] = PRIMARY_SEEDS) -> dict[tuple[str, str], list[dict]]:
    """Official runs restricted to ``seeds``; per-query RR are checked against the ledger means."""
    runs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with (OUT / "official_results.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if int(r["seed"]) not in seeds:
                continue
            d = REPO / r["run_dir"]
            rec = {"seed": int(r["seed"]), "row": r}
            for proto, f in FILES.items():
                rec[proto] = np.load(d / f)
            if (
                abs(rec["FC"].mean() - float(r["test_fc_mrr"])) > 1e-9
                or abs(rec["STD"].mean() - float(r["test_std_mrr"])) > 1e-9
            ):
                raise ValueError(f"saved per-query RR disagree with the ledger for {d}")
            runs[(r["dataset"], r["method"])].append(rec)
    # one run per (dataset, method, seed): keep the first, refuse silent duplicates
    for k, v in runs.items():
        seeds = [x["seed"] for x in v]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"duplicate seeds for {k}: {seeds}")
    return runs


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--extension",
        action="store_true",
        help="seeds 0-4 (five-seed extension); writes *_s5.csv instead of the primary files",
    )
    a = ap.parse_args()
    runs = load(EXTENSION_SEEDS if a.extension else PRIMARY_SEEDS)
    suffix = "_s5" if a.extension else ""
    datasets = sorted({d for d, _ in runs})
    summ, tests = [], []
    for ds in datasets:
        for (d, m), v in sorted(runs.items()):
            if d != ds:
                continue
            for proto in FILES:
                vals = [float(x["row"][f"test_{proto.lower()}_mrr"]) for x in v]
                summ.append(
                    {
                        "dataset": ds,
                        "method": m,
                        "protocol": proto,
                        "n_seeds": len(v),
                        "seeds": " ".join(
                            str(x["seed"]) for x in sorted(v, key=lambda x: x["seed"])
                        ),
                        "mean_mrr": float(np.mean(vals)),
                        "sd_mrr": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                        "mean_val_fc_mrr": float(
                            np.mean([float(x["row"]["val_fc_mrr_best"]) for x in v])
                        ),
                    }
                )
        for proto in FILES:
            for family, cand, bases in (
                # PROTOCOL.md: FC is the primary family; STD is "a secondary family" (same test)
                ("primary" if proto == "FC" else "secondary", "HKPR", PRIMARY_BASELINES),
                ("exploratory", "HKPR_RXM", ("HKPR", "TRACE", "LocalGlobal")),
                ("exploratory_R", "HKPR_R", ("HKPR", "TRACE", "LocalGlobal", "CRAFT-R+A1")),
            ):
                if (ds, cand) not in runs:
                    continue
                a = np.vstack([x[proto] for x in runs[(ds, cand)]]).mean(0)
                fam = []
                for b in bases:
                    if (ds, b) not in runs:
                        continue
                    bb = np.vstack([x[proto] for x in runs[(ds, b)]]).mean(0)
                    if len(bb) != len(a):
                        raise ValueError(f"query count mismatch {ds} {cand} vs {b}")
                    res = paired(a, bb)
                    fam.append(
                        {
                            "dataset": ds,
                            "protocol": proto,
                            "family": family,
                            "comparison": f"{cand} - {b}",
                            "n_seeds_a": len(runs[(ds, cand)]),
                            "n_seeds_b": len(runs[(ds, b)]),
                            **res,
                        }
                    )
                for row, ph in zip(fam, holm([r["p_boot"] for r in fam]), strict=True):
                    row["p_holm"] = ph
                tests.extend(fam)
    for name, rows in (
        (f"official_summary{suffix}.csv", summ),
        (f"official_paired_tests{suffix}.csv", tests),
    ):
        if not rows:
            continue
        with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {len(summ)} summary rows and {len(tests)} tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

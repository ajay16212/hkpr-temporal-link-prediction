r"""Robustness analysis of the official HKPR comparisons (reads saved per-query reciprocal ranks only).

Uses no new test scoring, no model, and no tuning. Every number is computed from the ``*_rr.npy``
files listed in ``official/official_results.csv``.

For dataset :math:`D`, protocol :math:`P \in \{FC, STD\}`, and baseline :math:`B`, let
:math:`d_q = \overline{RR}^{HKPR}_q - \overline{RR}^{B}_q`, averaged over seeds, for query :math:`q`
in chronological test order (:math:`n` queries).

1. **Block-length sensitivity.** Paired contiguous block bootstrap of :math:`\bar d` with
   :math:`K \in \{5, 10, 20, 50\}` blocks (2000 resamples, rng seed 0). The preregistered value is
   :math:`K = 10`. The sign and CI must not hinge on :math:`K`.
2. **Temporal consistency.** :math:`\bar d_k` on 10 equal contiguous time blocks; we report
   :math:`\#\{k : \bar d_k > 0\}` and :math:`\min_k \bar d_k`.
3. **Seed consistency.** For each seed :math:`s` with both methods present,
   :math:`\Delta_s = \mathrm{MRR}^{HKPR}_s - \mathrm{MRR}^{B}_s`. A deterministic baseline with one
   run (LocalGlobal) is paired with every HKPR seed. We report :math:`\#\{s : \Delta_s > 0\}`,
   :math:`\min_s \Delta_s` and :math:`\max_s \Delta_s`.
4. **Leave-one-seed-out.** :math:`\bar d` recomputed with one HKPR seed (and the matching
   baseline seed) dropped; range over the dropped seed.

``--extension`` uses seeds 0-4 and writes ``robustness_s5.csv``; the default uses the
preregistered seeds 0-2 and writes ``robustness.csv``. Holm correction is not re-applied: these are
sensitivity checks of the primary tests in ``official_paired_tests.csv``, not new hypotheses.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from phase8_official_stats import (  # noqa: E402
    EXTENSION_SEEDS,
    FILES,
    OUT,
    PRIMARY_BASELINES,
    PRIMARY_SEEDS,
    load,
)

N_BOOT = 2000
KS = (5, 10, 20, 50)


def block_boot(d: np.ndarray, k: int, seed: int = 0) -> tuple[float, float, float]:
    r"""95% CI and two-sided p of :math:`\bar d` under a :math:`k`-block contiguous bootstrap."""
    blocks = np.array_split(np.arange(len(d)), k)
    sums = np.array([d[b].sum() for b in blocks])
    sizes = np.array([len(b) for b in blocks])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, k, size=(N_BOOT, k))
    boot = sums[pick].sum(1) / sizes[pick].sum(1)
    p = 2.0 * min((boot <= 0).mean(), (boot >= 0).mean())
    return (
        float(np.quantile(boot, 0.025)),
        float(np.quantile(boot, 0.975)),
        float(min(1.0, max(p, 1.0 / N_BOOT))),
    )


def by_seed(v: list[dict]) -> dict[int, dict]:
    return {x["seed"]: x for x in v}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extension", action="store_true")
    a = ap.parse_args()
    seeds = EXTENSION_SEEDS if a.extension else PRIMARY_SEEDS
    runs = load(seeds)
    rows: list[dict] = []
    block_rows: list[dict] = []
    for ds in sorted({d for d, _ in runs}):
        if (ds, "HKPR") not in runs:
            continue
        hk = by_seed(runs[(ds, "HKPR")])
        for b in PRIMARY_BASELINES:
            if (ds, b) not in runs:
                continue
            bs = by_seed(runs[(ds, b)])
            single = len(bs) == 1  # deterministic baseline: pair its one run with every HKPR seed
            for proto in FILES:
                A = np.vstack([hk[s][proto] for s in sorted(hk)]).mean(0)
                Bm = np.vstack([bs[s][proto] for s in sorted(bs)]).mean(0)
                d = A - Bm
                row: dict = {
                    "dataset": ds,
                    "protocol": proto,
                    "comparison": f"HKPR - {b}",
                    "seeds_hkpr": " ".join(map(str, sorted(hk))),
                    "seeds_base": " ".join(map(str, sorted(bs))),
                    "delta": float(d.mean()),
                }
                for k in KS:
                    lo, hi, p = block_boot(d, k)
                    row[f"ci_lo_K{k}"], row[f"ci_hi_K{k}"], row[f"p_K{k}"] = lo, hi, p
                row["sign_stable_over_K"] = all(
                    (row[f"ci_lo_K{k}"] > 0) == (row["ci_lo_K10"] > 0)
                    and (row[f"ci_hi_K{k}"] < 0) == (row["ci_hi_K10"] < 0)
                    for k in KS
                )
                tb = [float(d[ix].mean()) for ix in np.array_split(np.arange(len(d)), 10)]
                block_rows.extend(
                    {
                        "dataset": ds,
                        "protocol": proto,
                        "comparison": f"HKPR - {b}",
                        "time_block": k,
                        "delta": x,
                    }
                    for k, x in enumerate(tb)
                )
                row["time_blocks_positive_of_10"] = int(sum(x > 0 for x in tb))
                row["time_block_min"] = min(tb)
                row["time_block_max"] = max(tb)
                pair = (
                    [(s, s if not single else next(iter(bs))) for s in sorted(hk)]
                    if single
                    else [(s, s) for s in sorted(hk) if s in bs]
                )
                ds_ = [float(hk[s][proto].mean() - bs[t][proto].mean()) for s, t in pair]
                row["seeds_positive"] = f"{sum(x > 0 for x in ds_)}/{len(ds_)}"
                row["seed_delta_min"], row["seed_delta_max"] = min(ds_), max(ds_)
                loso = []
                for s, t in pair:
                    keep = [(u, w) for u, w in pair if u != s]
                    if not keep:
                        continue
                    a_ = np.vstack([hk[u][proto] for u, _ in keep]).mean(0)
                    b_ = (
                        bs[t][proto]
                        if single
                        else np.vstack([bs[w][proto] for _, w in keep]).mean(0)
                    )
                    loso.append(float((a_ - b_).mean()))
                row["loso_delta_min"] = min(loso) if loso else None
                row["loso_delta_max"] = max(loso) if loso else None
                rows.append(row)
    sfx = "_s5" if a.extension else ""
    for name, rr in (
        (f"robustness{sfx}.csv", rows),
        (f"robustness_time_blocks{sfx}.csv", block_rows),
    ):
        with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
        print(f"wrote {OUT / name} ({len(rr)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

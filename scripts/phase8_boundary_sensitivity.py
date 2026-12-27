r"""Read-only sensitivity of the Wikipedia verdicts to the val/test boundary query.

    python scripts/phase8_boundary_sensitivity.py

On Wikipedia the last validation event and the first test event share a timestamp; the heuristics
(TRACE, LocalGlobal) scored that test query after the validation event had updated their state.
This script reuses the stored per-query reciprocal ranks of the official primary runs (seeds 0-2)
and the frozen test functions (``phase8_confirm_stats.paired`` and ``holm``):

1. it recomputes every Wikipedia comparison on all queries and checks that the recorded
   :math:`\Delta`, CI and :math:`p_{\mathrm{Holm}}` are reproduced exactly;
2. it drops the test queries whose timestamp equals the shared boundary timestamp and recomputes
   :math:`\Delta=N^{-1}\sum_i d_i`, the block-bootstrap CI and Holm within each protocol family.

No model is run and nothing is re-scored: only stored arrays are read.
Writes ``results/phase8_hkpr/manuscript/revision/boundary_sensitivity.csv``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from phase8_confirm_stats import holm, paired  # noqa: E402
from phase8_official_stats import FILES, PRIMARY_BASELINES, load  # noqa: E402

OFF = REPO / "results" / "phase8_hkpr" / "official"
OUT = REPO / "results" / "phase8_hkpr" / "manuscript" / "revision" / "boundary_sensitivity.csv"
DS = "wikipedia"


def verdict(r: dict) -> int:
    if r["p_holm"] < 0.05 and r["ci_lo"] > 0:
        return 1
    if r["p_holm"] < 0.05 and r["ci_hi"] < 0:
        return -1
    return 0


def main() -> None:
    runs = load()
    rec = {
        (r["protocol"], r["comparison"]): r
        for r in csv.DictReader((OFF / "official_paired_tests.csv").open(encoding="utf-8"))
        if r["dataset"] == DS and r["family"] in ("primary", "secondary")
    }
    # boundary timestamp: the last validation timestamp, read from the neural prediction trace
    hk = runs[(DS, "HKPR")][0]
    trace = REPO / hk["row"]["run_dir"] / "prediction_trace.csv"
    ts = np.array([float(r["timestamp"]) for r in csv.DictReader(trace.open(encoding="utf-8"))])
    t0 = ts.min()
    drop = np.flatnonzero(ts == t0)
    keep = np.setdiff1d(np.arange(len(ts)), drop)
    out = []
    for proto in FILES:
        a = np.vstack([x[proto] for x in runs[(DS, "HKPR")]]).mean(0)
        assert len(a) == len(ts)
        fam_all, fam_drop = [], []
        for b in PRIMARY_BASELINES:
            bb = np.vstack([x[proto] for x in runs[(DS, b)]]).mean(0)
            fam_all.append({"comparison": f"HKPR - {b}", **paired(a, bb)})
            fam_drop.append({"comparison": f"HKPR - {b}", **paired(a[keep], bb[keep])})
        for fam in (fam_all, fam_drop):
            for row, ph in zip(fam, holm([r["p_boot"] for r in fam]), strict=True):
                row["p_holm"] = ph
        for ra, rd in zip(fam_all, fam_drop, strict=True):
            r0 = rec[(proto, ra["comparison"])]
            for k in ("delta", "ci_lo", "ci_hi", "p_holm"):
                if abs(float(r0[k]) - float(ra[k])) > 1e-12:
                    raise RuntimeError(
                        f"recorded {k} not reproduced for {proto} {ra['comparison']}"
                    )
            out.append(
                {
                    "dataset": DS,
                    "protocol": proto,
                    "comparison": ra["comparison"],
                    "boundary_timestamp": t0,
                    "queries_all": len(ts),
                    "queries_dropped": len(drop),
                    "delta_all": ra["delta"],
                    "delta_dropped": rd["delta"],
                    "ci_lo_dropped": rd["ci_lo"],
                    "ci_hi_dropped": rd["ci_hi"],
                    "p_holm_dropped": rd["p_holm"],
                    "verdict_all": verdict(ra),
                    "verdict_dropped": verdict(rd),
                }
            )
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    ch = [r for r in out if r["verdict_all"] != r["verdict_dropped"]]
    print(f"dropped {len(drop)} query at t={t0}; {len(out)} comparisons; {len(ch)} verdict changes")
    for r in out:
        print(
            r["protocol"],
            r["comparison"],
            f"{r['delta_all']:.6f} -> {r['delta_dropped']:.6f}",
            r["verdict_all"],
            r["verdict_dropped"],
        )


if __name__ == "__main__":
    main()

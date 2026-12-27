r"""Flatten the three preregistered exploratory screens into one CSV (development data only).

Reads ``rxm_decision.json`` (HKPR_RXM, selection block, seed 0), ``pool_decision.json`` (LOP2,
confirmation block, seeds 0-2) and ``resid_decision_stage1.json`` (HKPR_R, confirmation block,
seed 0). Each row has :math:`\Delta = \mathrm{MRR}_{cand} - \mathrm{MRR}_{ref}`, the preregistered
threshold, and the pass flag exactly as each decision script wrote them. No number is recomputed
here. Output: ``results/phase8_hkpr/exploratory_screens.csv``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results" / "phase8_hkpr"


def main() -> int:
    out = []
    rxm = json.loads((RES / "rxm_decision.json").read_text(encoding="utf-8"))
    for ds, v in rxm["per_dataset"].items():
        out.append(
            {
                "screen": "HKPR_RXM (repeat-explore mixture)",
                "block": "inner selection, seed 0",
                "dataset": ds,
                "candidate": "HKPR_RXM",
                "reference": "HKPR",
                "mrr_candidate": v["HKPR_RXM"],
                "mrr_reference": v["HKPR"],
                "delta": v["delta_RXM"],
                "ci_lo": "",
                "ci_hi": "",
                "threshold": v["threshold"],
                "pass": v["RXM_pass"],
                "promoted": rxm["promoted"],
            }
        )
    for fname, cand, label, block in (
        (
            "pool_decision.json",
            "LOP2",
            "LOP2 (log-opinion pool HKPR+TRACE)",
            "inner confirmation, seeds 0-2",
        ),
        (
            "resid_decision_stage1.json",
            "HKPR_R",
            "HKPR_R (TRACE-offset residual)",
            "inner confirmation, seed 0",
        ),
    ):
        dec = json.loads((RES / fname).read_text(encoding="utf-8"))
        for ds, v in dec["per_dataset"].items():
            out.append(
                {
                    "screen": label,
                    "block": block,
                    "dataset": ds,
                    "candidate": cand,
                    "reference": v["reference"],
                    "mrr_candidate": v[cand],
                    "mrr_reference": v[v["reference"]],
                    "delta": v["delta"],
                    "ci_lo": v["ci_lo"],
                    "ci_hi": v["ci_hi"],
                    "threshold": v["threshold"],
                    "pass": v["pass"],
                    "promoted": dec.get("promoted", dec.get("pass")),
                }
            )
    with (RES / "exploratory_screens.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {RES / 'exploratory_screens.csv'} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CPU-only inspection of saved Phase 8 checkpoints: learned time scales and adapter usage.

For each HKPR-family run: initial and learned ``theta_j`` (in units of the fit median gap and in
seconds), and the Frobenius norm of the adapter columns per feature group
(phi per layer/scale, kappa, empty-history indicator).  Output: ``learned_scales.csv``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "phase8_hkpr"


def main() -> int:
    rows = []
    for stage in ("screen", "confirm"):
        for mp in sorted((OUT / f"runs_{stage}").glob("*/metrics.json")):
            m = json.loads(mp.read_text(encoding="utf-8"))
            meta = m.get("phase7") or {}
            if not str(m.get("method", "")).startswith("HKPR"):
                continue
            sd = torch.load(mp.parent / "checkpoint.pt", map_location="cpu", weights_only=True)
            tau = torch.exp(sd["hkpr_log_tau"]).tolist()
            w = sd["hkpr_adapter.weight"]  # (D_in, F)
            hm = meta["hkpr_meta"]
            n_l, n_h, j = hm["n_layers"], hm["n_heads"], len(tau)
            gap = meta["fit_median_timestamp_gap"]
            row = {
                "stage": stage,
                "dataset": m["dataset"],
                "method": m["method"],
                "seed": m["seed"],
                "run_id": m["run_id"],
                "fit_median_gap": gap,
            }
            for k in range(j):
                row[f"theta{k}_init_gaps"] = meta["time_scale_multipliers"][k]
                row[f"theta{k}_learned_gaps"] = tau[k] / gap
                row[f"theta{k}_learned_seconds"] = tau[k]
            col = 0
            for layer in range(n_l):
                for k in range(j):
                    row[f"norm_phi_L{layer}_s{k}"] = float(w[:, col : col + n_h].norm())
                    col += n_h
            row["norm_kappa"] = float(w[:, col : col + j].norm())
            row["norm_nohist"] = float(w[:, col + j].norm())
            rows.append(row)
    if rows:
        keys = sorted(
            {k for r in rows for k in r},
            key=lambda k: (k not in rows[0], list(rows[0]).index(k) if k in rows[0] else 0, k),
        )
        with (OUT / "learned_scales.csv").open("w", newline="", encoding="utf-8") as fh:
            wtr = csv.DictWriter(fh, fieldnames=keys)
            wtr.writeheader()
            wtr.writerows(rows)
    for r in rows:
        print(
            {
                k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in r.items()
                if k.startswith(("dataset", "method", "theta", "norm"))
            }
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

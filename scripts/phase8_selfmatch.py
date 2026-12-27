r"""CPU diagnostic: does a trained HKPR model already realize the P3 self-match regime?

For layer-1 logits :math:`s_m(c)=\langle W_Q\,\mathrm{LN}(e_c)+b_Q,\;W_K\,\mathrm{LN}(e_{x_m}+p_m)+b_K\rangle_h/\sqrt{d_h}`
we report, per head and averaged over positions m, the self-match margin

.. math:: \mu_h = \mathbb E_{c}\,\mathbb E_m\big[s_m(c)\,|\,x_m=c\big] - \mathbb E_{c\ne x}\,\mathbb E_m\big[s_m(c)\,|\,x_m=x\big],

over a fixed random sample of destination ids (seeded).  This is a property of the trained
weights only; no data split is touched.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "phase8_hkpr"


def margins(sd: dict, n_ids: int = 400, seed: int = 0) -> list[float]:
    emb = sd["node_embedding.weight"][1:]  # drop padding row
    pos = sd["position_embedding.weight"]
    ln_w, ln_b = sd["LayerNorm.weight"], sd["LayerNorm.bias"]
    pre = "cross_attention.layer.0.multi_head_attention."
    wq, bq, wk, bk = (
        sd[pre + "query.weight"],
        sd[pre + "query.bias"],
        sd[pre + "key.weight"],
        sd[pre + "key.bias"],
    )
    d = emb.shape[1]
    heads = 2
    dh = d // heads
    g = np.random.default_rng(seed)
    ids = torch.as_tensor(g.choice(emb.shape[0], size=min(n_ids, emb.shape[0]), replace=False))

    def ln(x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.layer_norm(x, (d,), ln_w, ln_b, eps=1e-12)

    q = (ln(emb[ids]) @ wq.T + bq).view(len(ids), heads, dh)  # (N,H,dh)
    out = []
    for h in range(heads):
        same, diff = [], []
        for m in range(pos.shape[0]):
            k = (ln(emb[ids] + pos[m]) @ wk.T + bk).view(len(ids), heads, dh)[:, h]  # (N,dh)
            s = (q[:, h] @ k.T) / math.sqrt(
                dh
            )  # (N,N): candidate i vs history item j at position m
            same.append(torch.diagonal(s).mean().item())
            diff.append(((s.sum() - torch.diagonal(s).sum()) / (s.numel() - len(ids))).item())
        out.append(float(np.mean(same) - np.mean(diff)))
    return out


def main() -> int:
    rows = []
    for stage in ("screen", "confirm"):
        for mp in sorted((OUT / f"runs_{stage}").glob("*/metrics.json")):
            m = json.loads(mp.read_text(encoding="utf-8"))
            sd = torch.load(mp.parent / "checkpoint.pt", map_location="cpu", weights_only=True)
            mg = margins(sd)
            row = {
                "stage": stage,
                "dataset": m["dataset"],
                "method": m.get("method"),
                "seed": m["seed"],
                "run_id": m["run_id"],
                "margin_head0": mg[0],
                "margin_head1": mg[1],
            }
            if "hkpr_id_beta" in sd:
                row["beta_layer0"] = ";".join(f"{v:.4f}" for v in sd["hkpr_id_beta"][0].tolist())
            rows.append(row)
    keys = sorted(
        {k for r in rows for k in r},
        key=lambda k: [
            "stage",
            "dataset",
            "method",
            "seed",
            "run_id",
            "margin_head0",
            "margin_head1",
            "beta_layer0",
        ].index(k),
    )
    with (OUT / "selfmatch_margins.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["stage"] == "screen":
            print(
                r["dataset"],
                r["method"],
                round(r["margin_head0"], 2),
                round(r["margin_head1"], 2),
                r.get("beta_layer0", ""),
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())

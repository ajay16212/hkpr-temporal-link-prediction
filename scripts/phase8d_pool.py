r"""Phase 8d logarithmic opinion pool of HKPR and TRACE (development data only; see
results/phase8_hkpr/POOL_PREREGISTRATION.md, sha256 in POOL_PREREGISTRATION.sha256).

For a query with candidate set :math:`C`, :math:`\ell_k(c)=\log\operatorname{softmax}_C(s_k)(c)`.

* LOP2:  :math:`p(c)\propto\exp(a\,\ell_H(c)+b\,\ell_T(c))`. The NLL is convex in :math:`(a,b)`, and
  :math:`\partial\mathrm{NLL}/\partial a=\mathbb E_p[\ell_H]-\ell_H(c^+)`.
* LOP-A: :math:`a=a_0+a_1\eta_H+a_2\eta_T`, :math:`b=b_0+b_1\eta_H+b_2\eta_T`, where
  :math:`\eta_k=H(p_k)/\log|C|`.
* LIN:   :math:`p=g\,p_H+(1-g)\,p_T` with :math:`g=\sigma(u)` (linear opinion pool; control).

Weights are fitted on the inner selection block (``va``) by full-catalogue NLL, and scored once on
the inner confirmation block (``vb``). Inputs are written by ``scripts/phase8d_dev_scores.py``.
Rank rule: mid-rank ties.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from phase8_confirm_stats import paired  # noqa: E402

D = REPO / "results" / "phase8_hkpr" / "dev_pool"
PREREG = REPO / "results" / "phase8_hkpr" / "POOL_PREREGISTRATION.md"
DATASETS = ("uci", "wikipedia", "mooc")
SEEDS = (0, 1, 2)
CRIT = {"uci": ("TRACE", 0.005), "wikipedia": ("TRACE", 0.002), "mooc": ("HKPR", -0.003)}


def midrank_rr(scores: torch.Tensor, pos: torch.Tensor) -> np.ndarray:
    p = scores.gather(1, pos[:, None])
    gt = (scores > p).sum(1).double()
    eq = (scores == p).sum(1).double() - 1.0
    return (1.0 / (1.0 + gt + 0.5 * eq)).numpy()


def expert_terms(z: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-probabilities and normalised entropy :math:`\\eta=H(p)/\\log|C|` of one expert."""
    lz = torch.log_softmax(torch.from_numpy(z).double(), dim=1)
    eta = -(lz.exp() * lz).sum(1) / np.log(z.shape[1])
    return lz, eta


def pool_scores(kind: str, w: torch.Tensor, lh, lt, eh, et) -> torch.Tensor:
    if kind == "LOP2":
        return w[0] * lh + w[1] * lt
    if kind == "LOPA":
        a = w[0] + w[1] * eh + w[2] * et
        b = w[3] + w[4] * eh + w[5] * et
        return a[:, None] * lh + b[:, None] * lt
    if kind == "LIN":
        g = torch.sigmoid(w[0])
        return torch.logaddexp(torch.log(g) + lh, torch.log1p(-g) + lt)
    raise ValueError(kind)


INIT = {"LOP2": [1.0, 1.0], "LOPA": [1.0, 0, 0, 1.0, 0, 0], "LIN": [0.0]}


def fit(kind: str, lh, lt, eh, et, pos) -> tuple[np.ndarray, float]:
    """Minimise full-catalogue NLL on the selection block (L-BFGS, float64)."""
    w = torch.tensor(INIT[kind], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w], lr=1.0, max_iter=200, tolerance_grad=1e-9, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        s = pool_scores(kind, w, lh, lt, eh, et)
        loss = -(s.gather(1, pos[:, None])[:, 0] - torch.logsumexp(s, 1)).mean()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        s = pool_scores(kind, w, lh, lt, eh, et)
        nll = float(-(s.gather(1, pos[:, None])[:, 0] - torch.logsumexp(s, 1)).mean())
    return w.detach().numpy().copy(), nll


def main() -> int:
    prereg_sha = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    rows, tests, decision = [], [], {"preregistration_sha256": prereg_sha, "per_dataset": {}}
    for ds in DATASETS:
        rr_by: dict[str, list[np.ndarray]] = {}
        for seed in SEEDS:
            stem = D / f"{ds}_s{seed}"
            ex = {}
            for blk in ("va", "vb"):
                lh, eh = expert_terms(np.load(f"{stem}_HKPR_{blk}.npy"))
                lt, et = expert_terms(np.load(f"{stem}_TRACE_{blk}.npy"))
                pos = torch.from_numpy(np.load(f"{stem}_pos_{blk}.npy").astype(np.int64))
                ex[blk] = (lh, lt, eh, et, pos)
            for name, sc in (("HKPR", ex["vb"][0]), ("TRACE", ex["vb"][1])):
                rr = midrank_rr(sc, ex["vb"][4])
                rr_by.setdefault(name, []).append(rr)
                rows.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "method": name,
                        "params": "",
                        "va_nll": "",
                        "vb_mrr": float(rr.mean()),
                    }
                )
            for kind in ("LOP2", "LOPA", "LIN"):
                w, nll = fit(kind, *ex["va"])
                with torch.no_grad():
                    s = pool_scores(kind, torch.from_numpy(w), *ex["vb"][:4])
                rr = midrank_rr(s, ex["vb"][4])
                rr_by.setdefault(kind, []).append(rr)
                rows.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "method": kind,
                        "params": json.dumps([round(float(x), 6) for x in w]),
                        "va_nll": nll,
                        "vb_mrr": float(rr.mean()),
                    }
                )
                print(ds, seed, kind, w.round(4), f"vb={rr.mean():.5f}", flush=True)
        avg = {k: np.mean(v, axis=0) for k, v in rr_by.items()}
        for cand in ("LOP2", "LOPA", "LIN"):
            for ref in ("HKPR", "TRACE"):
                t = paired(avg[cand], avg[ref])
                tests.append(
                    {
                        "dataset": ds,
                        "candidate": cand,
                        "reference": ref,
                        "cand_mrr": float(avg[cand].mean()),
                        "ref_mrr": float(avg[ref].mean()),
                        **t,
                    }
                )
        ref, thr = CRIT[ds]
        t = paired(avg["LOP2"], avg[ref])
        ok = t["delta"] >= thr and (ds == "mooc" or t["ci_lo"] > 0)
        decision["per_dataset"][ds] = {
            "reference": ref,
            "threshold": thr,
            **t,
            "pass": bool(ok),
            "LOP2": float(avg["LOP2"].mean()),
            "HKPR": float(avg["HKPR"].mean()),
            "TRACE": float(avg["TRACE"].mean()),
        }
    decision["promoted"] = all(v["pass"] for v in decision["per_dataset"].values())
    out = REPO / "results" / "phase8_hkpr"
    for name, data in (("pool_dev_runs.csv", rows), ("pool_dev_tests.csv", tests)):
        with (out / name).open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            wr.writeheader()
            wr.writerows(data)
    (out / "pool_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

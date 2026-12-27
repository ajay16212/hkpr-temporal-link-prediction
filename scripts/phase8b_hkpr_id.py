"""Phase 8b refinement: HKPR with an identity-match logit bias inside the partition (HKPR_ID).

The excitation becomes

.. math:: \\alpha(c, x_m) = \\exp\\big(s^{(l,h)}_m(c) + \\beta_{l,h}\\,\\mathbf 1[x_m = c]\\big),

so that :math:`\\phi_j + \\kappa_j = \\log\\big(\\sum_{m: x_m\\ne c} k_j(\\Delta_m) e^{s_m}
+ e^{\\beta}\\sum_{m: x_m=c} k_j(\\Delta_m) e^{s_m}\\big)` and, for large learned :math:`\\beta`,
approaches :math:`\\beta + \\log\\sum_{m:x_m=c} k_j(\\Delta_m)e^{s_m}`: an exactly reachable
decayed self-excitation (P3 at finite :math:`\\beta`).  :math:`\\beta` is initialized at 0, so
HKPR_ID equals HKPR at initialization.  The bias enters only the HKPR partition, never the
CRAFT-R attention softmax.  Extra trainable parameters: ``n_layers * H`` (= 4).

This file does not modify ``phase8_hkpr.py`` (which a live queue imports); it patches that
module's lookup names inside its own process only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import phase8_hkpr as p8  # noqa: E402

ARM = "HKPR_ID"
_orig_add = p8.add_hkpr_modules
_BaseData = p8.Phase8FastData


def add_modules(
    model: nn.Module, device: torch.device, init_taus: tuple[float, ...], arm: str
) -> int:
    added = _orig_add(model, device, init_taus, arm)
    if arm == ARM:
        meta = model.hkpr_meta
        model.hkpr_id_beta = nn.Parameter(
            torch.zeros(meta["n_layers"], meta["n_heads"], device=device)
        )
        added += meta["n_layers"] * meta["n_heads"]
    return added


def compute_model_features(model: nn.Module) -> torch.Tensor:
    ctx = model._hkpr_ctx
    if ctx is None:
        raise RuntimeError("HKPR context was not set before the CRAFT output MLP")
    arm = model._hkpr_arm
    if arm != ARM:
        age, valid = ctx[:2]
        tau = None if arm == "HKPR_NODECAY" else torch.exp(model.hkpr_log_tau)
        feats = p8.hkpr_features(
            p8.scores_from_cache(model),
            age,
            valid,
            tau,
            len(model.hkpr_log_tau),
            affinity=arm != "HKPR_KERNEL_ONLY",
        )
        model._hkpr_cache.clear()
        return feats
    age, valid, eq = ctx
    scores = p8.scores_from_cache(model)
    eqf = eq.to(scores[0].dtype)[:, None, :, :]  # (B,1,C,L)
    scores = [s + model.hkpr_id_beta[i].view(1, -1, 1, 1) * eqf for i, s in enumerate(scores)]
    feats = p8.hkpr_features(
        scores, age, valid, torch.exp(model.hkpr_log_tau), len(model.hkpr_log_tau)
    )
    model._hkpr_cache.clear()
    return feats


class IdData(_BaseData):
    def _forward(
        self, table: Any, lu: Any, ev: torch.Tensor, cand: torch.Tensor, pm_index: Any
    ) -> torch.Tensor:
        age, valid = self.context(table, ev)
        seq = table.seq[ev] - self.shift + 1
        cshift = cand - self.shift + 1
        eq = (seq[:, None, :] == cshift[:, :, None]) & valid[:, None, :]
        self.model._hkpr_ctx = (age, valid, eq)
        try:
            return self.model.forward(**self.kw(table, lu, ev, cand)).squeeze(-1)
        finally:
            self.model._hkpr_ctx = None
            self.model._hkpr_cache.clear()


def install() -> None:
    p8.add_hkpr_modules = add_modules
    p8.compute_model_features = compute_model_features
    p8.Phase8FastData = IdData
    if ARM not in p8.ARM_NAMES:
        p8.HKPR_ARMS = (*p8.HKPR_ARMS, ARM)
        p8.ARM_NAMES = (*p8.ARM_NAMES, ARM)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("uci", "mooc", "wikipedia", "reddit"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args()
    install()
    rep = p8.run(a.dataset, ARM, a.seed, confirm=a.confirm)
    run_root = p8.OUT_ROOT / ("runs_confirm" if a.confirm else "runs_screen")
    mp = run_root / rep["run_id"] / "metrics.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["phase8b_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    m["phase8_added_parameters"] = (m.get("phase7") or {}).get("added_trainable_parameters")
    mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: m.get(k)
                for k in (
                    "run_id",
                    "dataset",
                    "method",
                    "seed",
                    "screen_mrr",
                    "confirmation_mrr",
                    "phase8_added_parameters",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

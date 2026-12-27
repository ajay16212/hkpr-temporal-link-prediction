"""Phase 8: Hawkes-kernel partition readout (HKPR) for the CRAFT-R+A1 scorer.

Mathematical object
-------------------
For query ``(u, t)`` CRAFT-R attends from each candidate ``c`` to the source's last
``L`` historical destinations ``x_1..x_L`` at times ``tau_m < t``.  In layer ``l`` and
head ``h`` the pre-softmax logit is

.. math:: s^{(l,h)}_m(c) = \\langle W^{(l)}_Q q^{(l)}_c + b_Q,\\; W^{(l)}_K k_m + b_K\\rangle_h / \\sqrt{d_h}.

The attention readout depends on ``s`` only through ``softmax_m s_m(c)`` and is
therefore invariant to any shift ``s_m(c) -> s_m(c) + b(c)`` that is constant in ``m``.
HKPR returns what that normalization discards, at ``J`` learnable time scales
``theta_j``:

.. math::
    \\kappa_j(u,t) = \\log \\sum_m v_m e^{-(t-\\tau_m)/\\theta_j},\\qquad
    \\phi^{(l,h)}_j(c) = \\log \\sum_m \\pi_{j,m}\\, e^{s^{(l,h)}_m(c)},\\quad
    \\pi_{j,m} = \\frac{v_m e^{-(t-\\tau_m)/\\theta_j}}{\\sum_{m'} v_{m'} e^{-(t-\\tau_{m'})/\\theta_j}},

so that ``exp(phi + kappa) = sum_m v_m exp(-(t-tau_m)/theta_j) exp(s_m(c))``: an
exponential-kernel Hawkes intensity over the truncated source history with mark
excitation ``exp(s_m(c))`` and zero base rate.  ``phi`` is computed with a
``log_softmax`` of the log-kernel so it is numerically stable for very old histories.

The feature vector ``f = [phi (n_layers*H*J), clamp(kappa, -20) (J), 1[no history]]``
enters CRAFT-R's existing output MLP through a zero-initialized linear adapter,
exactly the same injection point as Phase 7.  The logits are those CRAFT-R already
computes; HKPR adds no new similarity function.

Arms
----
``HKPR``              full readout, learnable ``log theta_j`` initialized at ``{1,10,100}*Delta_fit``.
``HKPR_NODECAY``      ``theta = infinity`` (uniform kernel); isolates the time kernel.
``HKPR_KERNEL_ONLY``  ``phi := 0``; keeps ``kappa`` and the indicator; isolates candidate affinity.
``HKPR_PM``           HKPR plus the Phase 7 PARAM_MATCHED decayed bilinear block (two adapters).
``PARAM_MATCHED`` / ``IDENTITY_REMOVED``  Phase 7 arms, re-run unchanged under the Phase 8 campaign.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import phase7_repr as p7  # noqa: E402
from nl_fast import FastData as _FastData  # noqa: E402

SCALES = (1.0, 10.0, 100.0)
KAPPA_FLOOR = -20.0
HKPR_ARMS = ("HKPR", "HKPR_NODECAY", "HKPR_KERNEL_ONLY", "HKPR_PM")
PHASE7_ARMS = ("PARAM_MATCHED", "IDENTITY_REMOVED")
ARM_NAMES = HKPR_ARMS + PHASE7_ARMS
ACTIVE_ARM = "HKPR"
BASE_PHASE_TRAINER = None
CAMPAIGN = "phase8_hkpr_2026-12-19"
OUT_ROOT = REPO / "results" / "phase8_hkpr"


# ---------------------------------------------------------------------------
# Pure feature math
# ---------------------------------------------------------------------------
def log_kernel(age: torch.Tensor, valid: torch.Tensor, tau: torch.Tensor | None) -> torch.Tensor:
    """Masked log-kernel ``log k_j(t - tau_m)``; ``tau=None`` means the uniform kernel.

    Returns shape ``(J, B, L)``; invalid positions are ``-inf``.
    """
    if tau is None:
        out = torch.zeros((1, *age.shape), dtype=age.dtype, device=age.device)
    else:
        out = -age.unsqueeze(0) / tau.view(-1, 1, 1)
    return out.masked_fill(~valid.unsqueeze(0), float("-inf"))


def hkpr_features(
    scores: list[torch.Tensor],
    age: torch.Tensor,
    valid: torch.Tensor,
    tau: torch.Tensor | None,
    n_scales: int,
    *,
    affinity: bool = True,
) -> torch.Tensor:
    """HKPR features ``[phi, kappa, no_history]`` with shape ``(B, C, F)``.

    ``scores``: per layer, pre-softmax logits ``(B, H, C, L)``.  ``age``: ``t - tau_m``
    with shape ``(B, L)``.  ``valid``: real-history mask ``(B, L)``.
    ``F = n_layers * H * J + J + 1``.
    """
    b, l_len = age.shape
    has = valid.any(dim=1)  # (B,)
    # rows with no history get a dummy uniform kernel so log_softmax stays finite
    safe_valid = torch.where(has[:, None], valid, torch.ones_like(valid))
    logk = log_kernel(age, safe_valid, tau)  # (J or 1, B, L)
    if logk.shape[0] == 1 and n_scales > 1:
        logk = logk.expand(n_scales, -1, -1)
    kappa = torch.logsumexp(logk, dim=-1)  # (J, B)
    logpi = torch.log_softmax(logk, dim=-1)  # (J, B, L)
    c = scores[0].shape[2]
    phis = []
    for s in scores:
        if s.shape[0] != b or s.shape[-1] != l_len:
            raise RuntimeError(
                f"score shape {tuple(s.shape)} does not match history {tuple(age.shape)}"
            )
        for j in range(n_scales):
            if affinity:
                # (B,H,C,L) + (B,1,1,L) -> logsumexp over L -> (B,H,C)
                phi = torch.logsumexp(s + logpi[j][:, None, None, :], dim=-1)
            else:
                phi = torch.zeros(s.shape[:3], dtype=s.dtype, device=s.device)
            phis.append(phi.permute(0, 2, 1))  # (B,C,H)
    phi_all = torch.cat(phis, dim=-1)
    phi_all = phi_all * has[:, None, None].to(phi_all.dtype)
    kappa = torch.where(has[None, :], kappa, torch.full_like(kappa, KAPPA_FLOOR)).clamp_min(
        KAPPA_FLOOR
    )
    kappa_f = kappa.t()[:, None, :].expand(b, c, -1)
    none_f = (~has).to(phi_all.dtype)[:, None, None].expand(b, c, 1)
    return torch.cat([phi_all, kappa_f.to(phi_all.dtype), none_f], dim=-1)


def check_history_times(age64: torch.Tensor, valid: torch.Tensor, query_time: torch.Tensor) -> None:
    """Abort if any valid history event is later than its query beyond float32 resolution.

    The upstream CRAFT sampler selects history with float64 ``searchsorted`` (strictly earlier),
    but returns history times as float32.  For fractional timestamps (Reddit) a strictly
    earlier event can therefore round to ``>=`` the query time.  The tolerance is one float32
    ulp at the query time; such events get age 0 (clamped).  Anything later aborts the run.
    """
    q32 = query_time.to(torch.float32)
    ulp = (torch.nextafter(q32, torch.full_like(q32, float("inf"))) - q32).to(torch.float64)
    if bool(((age64 < -ulp[:, None]) & valid).any()):
        raise RuntimeError("HKPR causality violation: a history event is later than its query")


def feature_dim(n_layers: int, n_heads: int, n_scales: int = len(SCALES)) -> int:
    return n_layers * n_heads * n_scales + n_scales + 1


# ---------------------------------------------------------------------------
# Model surgery (no edits to upstream CRAFT)
# ---------------------------------------------------------------------------
def _attention_modules(model: nn.Module) -> list[nn.Module]:
    mods = [layer.multi_head_attention for layer in model.cross_attention.layer]
    for m in mods:
        if getattr(m, "rotary_emb", None) is not None:
            raise RuntimeError("HKPR assumes CRAFT-R without rotary embeddings")
    return mods


def add_hkpr_modules(
    model: nn.Module, device: torch.device, init_taus: tuple[float, ...], arm: str
) -> int:
    """Attach logit capture hooks, learnable log time scales and a zero-initialized adapter.

    Returns the number of *trainable* parameters added.
    """
    if hasattr(model, "hkpr_adapter"):
        raise RuntimeError("HKPR modules already attached")
    mods = _attention_modules(model)
    n_heads = int(mods[0].num_attention_heads)
    head_dim = int(mods[0].attention_head_size)
    f_dim = feature_dim(len(mods), n_heads, len(init_taus))
    model.hkpr_meta = {
        "n_layers": len(mods),
        "n_heads": n_heads,
        "head_dim": head_dim,
        "feature_dim": f_dim,
    }
    model._hkpr_cache = {}
    model._hkpr_ctx = None
    model._hkpr_arm = arm

    def _cap(idx: int, kind: str):
        def hook(_m: nn.Module, _i: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            model._hkpr_cache[(idx, kind)] = out

        return hook

    for idx, m in enumerate(mods):
        m.query.register_forward_hook(_cap(idx, "q"))
        m.key.register_forward_hook(_cap(idx, "k"))

    added = 0
    if arm != "HKPR_NODECAY":
        model.hkpr_log_tau = nn.Parameter(torch.log(torch.tensor(init_taus, dtype=torch.float32)))
        added += len(init_taus)
    else:
        model.register_buffer(
            "hkpr_log_tau", torch.log(torch.tensor(init_taus, dtype=torch.float32))
        )
    input_dim = int(model.output_layer.lins[0].in_features)
    model.hkpr_adapter = nn.Linear(f_dim, input_dim, bias=False)
    nn.init.zeros_(model.hkpr_adapter.weight)
    added += f_dim * input_dim
    model._hkpr_last_features = None

    def inject(_module: nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        x = args[0]
        feats = compute_model_features(model)
        flat = feats.reshape(-1, feats.shape[-1])
        if len(flat) != len(x):
            raise RuntimeError(f"HKPR feature/logit row mismatch: {len(flat)} versus {len(x)}")
        return (x + model.hkpr_adapter(flat), *args[1:])

    model.output_layer.register_forward_pre_hook(inject)
    model.to(device)
    return added


def scores_from_cache(model: nn.Module) -> list[torch.Tensor]:
    """Rebuild each layer's pre-softmax logits ``(B,H,C,L)`` from captured projections."""
    meta = model.hkpr_meta
    h, d = meta["n_heads"], meta["head_dim"]
    out = []
    for idx in range(meta["n_layers"]):
        q = model._hkpr_cache[(idx, "q")]
        k = model._hkpr_cache[(idx, "k")]
        q = q.view(q.shape[0], q.shape[1], h, d)
        k = k.view(k.shape[0], k.shape[1], h, d)
        out.append(torch.einsum("bchd,blhd->bhcl", q, k) / math.sqrt(d))
    return out


def compute_model_features(model: nn.Module) -> torch.Tensor:
    ctx = model._hkpr_ctx
    if ctx is None:
        raise RuntimeError("HKPR context was not set before the CRAFT output MLP")
    age, valid = ctx
    arm = model._hkpr_arm
    tau = None if arm == "HKPR_NODECAY" else torch.exp(model.hkpr_log_tau)
    feats = hkpr_features(
        scores_from_cache(model),
        age,
        valid,
        tau,
        len(model.hkpr_log_tau),
        affinity=arm != "HKPR_KERNEL_ONLY",
    )
    model._hkpr_cache.clear()
    model._hkpr_last_features = feats.detach() if not torch.is_grad_enabled() else None
    return feats


# ---------------------------------------------------------------------------
# Harness integration
# ---------------------------------------------------------------------------
class Phase8FastData(_FastData):
    """Sets the strict-past age/validity context before each CRAFT forward."""

    def __init__(self, existing: Any, arm: str, pm_data: Any | None) -> None:
        self.__dict__.update(existing.__dict__)
        self.arm = arm
        self.model = self.h.model
        self.pm_data = pm_data
        train = self.h.train_data
        self.median_gap = p7.Phase7FastData._fit_median_gap(
            np.asarray(train.node_interact_times, dtype=np.float64)
        )
        self.taus = tuple(float(self.median_gap * x) for x in SCALES)
        self.query_time_train = torch.as_tensor(
            np.asarray(train.node_interact_times, dtype=np.float64),
            dtype=torch.float64,
            device=self.dev,
        )
        self.query_time_val = torch.as_tensor(
            np.asarray(self.h.val_data.node_interact_times, dtype=np.float64),
            dtype=torch.float64,
            device=self.dev,
        )

    def context(self, table: Any, ev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq = table.seq[ev] - self.shift + 1
        valid = seq > 0
        qt = self.query_time_train if table is self.tr else self.query_time_val
        hist_t = table.seq_t[ev].to(torch.float64)
        age64 = qt[ev, None] - hist_t
        check_history_times(age64, valid, qt[ev])
        age = age64.clamp_min(0.0).to(torch.float32)
        return age, valid

    def _forward(
        self, table: Any, lu: Any, ev: torch.Tensor, cand: torch.Tensor, pm_index: Any
    ) -> torch.Tensor:
        self.model._hkpr_ctx = self.context(table, ev)
        if self.pm_data is not None:
            self.model._phase7_features = self.pm_data._features(table, pm_index, ev, cand)
        try:
            return self.model.forward(**self.kw(table, lu, ev, cand)).squeeze(-1)
        finally:
            self.model._hkpr_ctx = None
            self.model._hkpr_cache.clear()
            if self.pm_data is not None:
                self.model._phase7_features = None

    def logits_train(self, ev: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        idx = self.pm_data.incoming_train if self.pm_data is not None else None
        return self._forward(self.tr, self.lu_train, ev, cand, idx)

    def logits_val(self, ev: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        idx = self.pm_data.incoming_full if self.pm_data is not None else None
        return self._forward(self.vl, self.lu_full, ev, cand, idx)


class Phase8FastTrainer:
    """Wraps the existing full-listwise PhaseFastTrainer with HKPR (and optionally PM)."""

    def __new__(cls, args: argparse.Namespace, guard: Any):
        if BASE_PHASE_TRAINER is None:
            raise RuntimeError("base PhaseFastTrainer was not captured before Phase 8 launch")
        base_obj = BASE_PHASE_TRAINER(args, guard)
        model = base_obj.h.model
        arm = ACTIVE_ARM
        added = 0
        pm_data = None
        if arm == "HKPR_PM":
            added += p7.add_zero_initialized_adapter(model, base_obj.dev)
        old_fd = base_obj.fd
        if arm == "HKPR_PM":
            pm_data = p7.Phase7FastData(old_fd, "PARAM_MATCHED")
        fd = Phase8FastData(old_fd, arm, pm_data)
        added += add_hkpr_modules(model, base_obj.dev, fd.taus, arm)
        new_params = [p for n, p in model.named_parameters() if n.startswith(("hkpr_", "phase7_"))]
        base_obj.h.opt.add_param_group(
            {
                "params": new_params,
                "lr": base_obj.h.opt.param_groups[0]["lr"],
                "weight_decay": base_obj.h.opt.param_groups[0].get("weight_decay", 0.0),
            }
        )
        base_obj.h.n_params = sum(p.numel() for p in model.parameters())
        del old_fd
        base_obj.fd = fd
        base_obj.phase7_added_parameters = added
        base_obj.phase7_arm = arm
        base_obj.phase7_metadata = {
            "phase": 8,
            "arm": arm,
            "time_scale_multipliers": list(SCALES),
            "initial_taus": list(fd.taus),
            "fit_median_timestamp_gap": fd.median_gap,
            "hkpr_meta": model.hkpr_meta,
            "kappa_floor": KAPPA_FLOOR,
            "added_trainable_parameters": added,
            "role_code_seed": p7.ROLE_CODE_SEED,
            "role_code_sha256": getattr(pm_data, "role_code_sha256", None),
        }
        return base_obj


def _set_phase7_globals(arm: str, base_trainer: Any) -> None:
    p7.ACTIVE_ARM = arm
    p7.BASE_PHASE_TRAINER = base_trainer


def run(
    dataset: str,
    arm: str,
    seed: int = 0,
    *,
    confirm: bool = False,
    max_epochs: int = 100,
    run_max_seconds: float = 4 * 3600.0,
    cap_seconds: float = 40 * 3600.0,
    patience: int = 8,
) -> dict[str, Any]:
    """Run one arm under the unchanged Phase 5/7 runner.

    ``confirm=False``: select and score on inner validation-A (screen).
    ``confirm=True``: select on validation-A, score once on the inner confirmation block.
    """
    global ACTIVE_ARM, BASE_PHASE_TRAINER
    if arm not in ARM_NAMES:
        raise ValueError(f"unknown Phase 8 arm: {arm}")
    import run_matched_baseline_phase as runner

    stage = "confirm" if confirm else "screen"
    original_trainer = runner.PhaseFastTrainer
    saved_cfg = (runner.CAMPAIGN, runner.CAP_S, runner.GPU_ROOT, runner.RAW_ROOT)
    if arm in PHASE7_ARMS:
        _set_phase7_globals(arm, original_trainer)
        runner.PhaseFastTrainer = p7.Phase7FastTrainer
    else:
        ACTIVE_ARM = arm
        BASE_PHASE_TRAINER = original_trainer
        runner.PhaseFastTrainer = Phase8FastTrainer
    runner.CAMPAIGN = CAMPAIGN
    runner.CAP_S = cap_seconds
    runner.GPU_ROOT = OUT_ROOT / "gpu"
    run_root = OUT_ROOT / f"runs_{stage}"
    runner.RAW_ROOT = run_root
    try:
        report = runner.run_one(
            dataset=dataset,
            architecture="CRAFT-R",
            mode="full_listwise",
            seed=seed,
            max_epochs=max_epochs,
            run_max_seconds=run_max_seconds,
            screen_only=not confirm,
            patience=patience,
        )
    finally:
        runner.PhaseFastTrainer = original_trainer
        runner.CAMPAIGN, runner.CAP_S, runner.GPU_ROOT, runner.RAW_ROOT = saved_cfg
    metrics_path = run_root / str(report["run_id"]) / "metrics.json"
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    saved["method"] = arm
    saved["phase8_stage"] = stage
    saved["phase8_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    saved["phase8_added_parameters"] = (saved.get("phase7") or {}).get("added_trainable_parameters")
    if arm in PHASE7_ARMS:
        saved["phase8_added_parameters"] = 10_752
    metrics_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("uci", "mooc", "wikipedia", "reddit"), required=True)
    parser.add_argument("--arm", choices=ARM_NAMES, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=100)
    args = parser.parse_args()
    rep = run(args.dataset, args.arm, args.seed, confirm=args.confirm, max_epochs=args.max_epochs)
    keys = (
        "run_id",
        "dataset",
        "method",
        "seed",
        "screen_mrr",
        "confirmation_mrr",
        "phase8_added_parameters",
    )
    print(json.dumps({k: rep.get(k) for k in keys}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

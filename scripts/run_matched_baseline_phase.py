"""Run one budgeted, inner-split temporal link-prediction experiment.

Runs are serialized by :class:`GpuGuard` and written to a new immutable directory
under ``results/raw/matched_baseline_phase/<run_id>/``. The official validation and
test partitions are discarded by the inner harness before model construction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import nl_train as base  # noqa: E402
import nl_train_v2 as v2  # noqa: E402
import p2_mechaware_adapt as inner  # noqa: E402
from craft_baseline_config import VARIANTS  # noqa: E402
from gdb.cl.competing_risk import (  # noqa: E402
    source_competing_risk_loss,
    source_interevent_gaps,
)
from gdb.utils.gpu_guard import (  # noqa: E402
    BudgetExhausted,
    GpuBusy,
    GpuGuard,
    read_campaign,
    set_campaign,
)

CAMPAIGN = "matched_baseline_phase_2026-12-16"
CAP_S = 8 * 60 * 60
GPU_ROOT = REPO / "results" / "gpu_matched_baseline_phase"
RAW_ROOT = REPO / "results" / "raw" / "matched_baseline_phase"
ALPHA = {"uci": 2.0, "mooc": 2.0, "wikipedia": 1.0, "reddit": 2.0}


def _sha(path: Path) -> str:
    """Return the full SHA-256 for a source artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_recurrence_labels(src: np.ndarray, dst: np.ndarray, ts: np.ndarray) -> np.ndarray:
    r"""Label a query as repeat iff its directed pair appeared at an earlier time.

    For timestamp group :math:`G_t`, labels are computed against history strictly
    before :math:`t`; all pairs in the group are revealed only after every label in
    the group has been assigned.
    """
    labels = np.zeros(len(src), dtype=np.bool_)
    starts = np.r_[0, np.flatnonzero(ts[1:] != ts[:-1]) + 1]
    ends = np.r_[starts[1:], len(ts)]
    seen: set[tuple[int, int]] = set()
    for lo, hi in zip(starts, ends, strict=True):
        lo_i, hi_i = int(lo), int(hi)
        for i in range(lo_i, hi_i):
            labels[i] = (int(src[i]), int(dst[i])) in seen
        seen.update((int(src[i]), int(dst[i])) for i in range(lo_i, hi_i))
    return labels


class PhaseFastTrainer(v2.FastTrainer):
    """Fast CRAFT trainer with targeted objective controls and prior screened objectives."""

    def __init__(self, args: argparse.Namespace, guard: GpuGuard) -> None:
        super().__init__(args, guard)
        self.repeat_train_t = None
        self.repeat_train_rate = None
        self.source_gap_t = None
        self.source_prior_t = None
        self.source_gap_scale = None
        if args.mode == "balanced_listwise":
            torch = self.torch
            h = self.h
            labels = pair_recurrence_labels(
                np.asarray(h.train_data.src_node_ids),
                np.asarray(h.train_data.dst_node_ids),
                np.asarray(h.train_data.node_interact_times),
            )
            self.repeat_train_t = torch.as_tensor(labels, device=self.dev)
            self.repeat_train_rate = float(labels.mean())
        elif args.mode == "source_gap_competing_risk":
            torch = self.torch
            h = self.h
            gaps, prior, scale = source_interevent_gaps(
                np.asarray(h.train_data.src_node_ids),
                np.asarray(h.train_data.node_interact_times),
            )
            self.source_gap_t = torch.as_tensor(gaps, dtype=torch.float32, device=self.dev)
            self.source_prior_t = torch.as_tensor(prior, dtype=torch.bool, device=self.dev)
            self.source_gap_scale = scale

    def step(self, ev: np.ndarray) -> tuple[Any, int, dict[str, Any]]:
        """Apply the fixed 50:50 repeat/first-time listwise risk when requested."""
        if self.args_ns.mode == "sampled_listwise":
            torch, fd = self.torch, self.fd
            batch = torch.as_tensor(ev, device=self.dev, dtype=torch.long)
            positive_idx = self.dst_idx_t[batch]
            notpos = torch.ones(len(batch), self.C, dtype=torch.bool, device=self.dev)
            notpos[torch.arange(len(batch), device=self.dev), positive_idx] = False
            # The same uniform K=16 draw as SADV16; with the same seed, candidate
            # identities are exactly matched across the two controlled objectives.
            sampled = v2.draw_uniform(notpos, self.args_ns.k, self.gen)
            cand = fd.cat_train[torch.cat([positive_idx[:, None], sampled.idx], dim=1)]
            logits = fd.logits_train(batch, cand)
            targets = torch.zeros(len(batch), dtype=torch.long, device=self.dev)
            loss = torch.nn.functional.cross_entropy(logits, targets)
            return (
                loss,
                1 + sampled.idx.shape[1],
                {
                    "sampled_listwise_k": int(sampled.idx.shape[1]),
                    "uniform_candidate_exposure": True,
                },
            )
        if self.args_ns.mode == "source_gap_competing_risk":
            torch, fd = self.torch, self.fd
            batch = torch.as_tensor(ev, device=self.dev, dtype=torch.long)
            positive_idx = self.dst_idx_t[batch]
            candidates = fd.cat_train[None, :].expand(len(ev), -1)
            logits = fd.logits_train(batch, candidates)
            loss, info = source_competing_risk_loss(
                logits,
                positive_idx,
                self.source_gap_t[batch],
                self.source_prior_t[batch],
            )
            info["source_gap_median_scale"] = float(self.source_gap_scale)
            return loss, self.C, info
        if self.args_ns.mode != "balanced_listwise":
            if self.args_ns.mode == "soft_reciprocal_rank":
                torch, fd = self.torch, self.fd
                batch = torch.as_tensor(ev, device=self.dev, dtype=torch.long)
                positive_idx = self.dst_idx_t[batch]
                candidates = fd.cat_train[None, :].expand(len(ev), -1)
                logits = fd.logits_train(batch, candidates)
                positive = logits.gather(1, positive_idx[:, None])
                negative_mask = torch.ones_like(logits, dtype=torch.bool)
                negative_mask.scatter_(1, positive_idx[:, None], False)
                soft_rank = 1.0 + (
                    torch.sigmoid(logits - positive) * negative_mask.to(logits.dtype)
                ).sum(dim=1)
                # L = C * mean_i (1 - 1 / r~_i), with sigmoid comparisons
                # over fit-prefix candidates; C is a fixed positive dataset scale.
                loss = self.C * (1.0 - soft_rank.reciprocal()).mean()
                return loss, self.C, {"soft_rank_mean": float(soft_rank.mean().detach().cpu())}
            return super().step(ev)

        torch, h, fd = self.torch, self.h, self.fd
        batch = torch.as_tensor(ev, device=self.dev, dtype=torch.long)
        positive_idx = self.dst_idx_t[batch]
        candidates = fd.cat_train[None, :].expand(len(ev), -1)
        logits = fd.logits_train(batch, candidates)
        loss_i = torch.nn.functional.cross_entropy(logits, positive_idx, reduction="none")
        repeat = self.repeat_train_t[batch]
        p_repeat = float(self.repeat_train_rate)
        if p_repeat <= 0.0 or p_repeat >= 1.0:
            weights = torch.ones_like(loss_i)
        else:
            weights = torch.where(
                repeat,
                torch.full_like(loss_i, 0.5 / p_repeat),
                torch.full_like(loss_i, 0.5 / (1.0 - p_repeat)),
            )
        info = {"repeat_query_share": float(repeat.float().mean().detach().cpu())}
        return (loss_i * weights).mean(), self.C, info


def _objective_name(mode: str) -> str:
    return {
        "single": "craft_original_single_negative_bpr",
        "full_listwise": "full_catalogue_cross_entropy",
        "sampled_listwise": "uniform_sampled_listwise_cross_entropy_k16",
        "soft_reciprocal_rank": "sigmoid_soft_reciprocal_rank_tau_1",
        "selfadv": "self_adversarial_pairwise_bpr_16",
        "balanced_listwise": "equal_mass_repeat_first_time_listwise_cross_entropy",
        "source_gap_competing_risk": "source_gap_normalized_destination_competing_risk",
    }[mode]


def _write_config(path: Path, values: dict[str, Any]) -> None:
    """Write a flat, portable YAML run manifest without an extra dependency."""
    lines = []
    for key, value in values.items():
        if isinstance(value, bool):
            rendered = "true" if value else "false"
        elif isinstance(value, (int, float)):
            rendered = str(value)
        else:
            rendered = json.dumps(str(value), ensure_ascii=False)
        lines.append(f"{key}: {rendered}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _atomic_torch_save(torch: Any, value: Any, path: Path) -> None:
    """Write a torch checkpoint atomically so an interrupted write is never resumable."""
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def _write_prediction_trace(
    path: Path,
    dataset: str,
    architecture: str,
    mode: str,
    seed: int,
    h: Any,
    rr: np.ndarray,
    strata_masks: dict[str, np.ndarray],
    query_slice: slice | None = None,
    split_name: str = "inner_confirmation_70_15_15",
) -> dict[str, Any]:
    """Save split-specific predictions and the fixed candidate universe for audits."""
    query_slice = h.vb if query_slice is None else query_slice
    query_idx = np.arange(query_slice.start, query_slice.stop, dtype=np.int64)
    full_idx = h.inner_fit_end + query_idx
    data = h.val_data
    candidate_hash = hashlib.sha256(
        np.ascontiguousarray(np.sort(np.asarray(h.cat_full, dtype=np.int64))).tobytes()
    ).hexdigest()
    rank = np.divide(
        1.0,
        rr,
        out=np.full(len(rr), np.inf, dtype=np.float64),
        where=np.asarray(rr) > 0,
    )
    is_repeat = np.asarray(strata_masks["repeat"], dtype=np.bool_)
    is_new_known = np.asarray(strata_masks["new_known"], dtype=np.bool_)
    is_cold = np.asarray(strata_masks["cold"], dtype=np.bool_)
    if not np.all(is_repeat | is_new_known | is_cold) or np.any(
        (is_repeat.astype(int) + is_new_known.astype(int) + is_cold.astype(int)) != 1
    ):
        raise RuntimeError("historical interaction strata must partition confirmation queries")

    fields = [
        "dataset",
        "method",
        "objective",
        "seed",
        "split",
        "query_id",
        "event_id",
        "timestamp",
        "source",
        "true_destination",
        "rank",
        "reciprocal_rank",
        "candidate_count",
        "candidate_set_sha256",
        "repeat",
        "first_time",
        "cold_start",
        "stratum",
        "hits_at_1",
        "hits_at_5",
        "hits_at_10",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for j, event_i in enumerate(full_idx):
            label = "repeat" if is_repeat[j] else "first_time" if is_new_known[j] else "cold_start"
            edge_id = int(h.full_data.edge_ids[int(event_i)])
            writer.writerow(
                {
                    "dataset": dataset,
                    "method": architecture,
                    "objective": _objective_name(mode),
                    "seed": seed,
                    "split": split_name,
                    "query_id": f"{dataset}:official_train_event:{int(event_i)}",
                    "event_id": edge_id,
                    "timestamp": repr(float(data.node_interact_times[query_idx[j]])),
                    "source": int(data.src_node_ids[query_idx[j]]),
                    "true_destination": int(data.dst_node_ids[query_idx[j]]),
                    "rank": repr(float(rank[j])),
                    "reciprocal_rank": repr(float(rr[j])),
                    "candidate_count": int(len(h.cat_full)),
                    "candidate_set_sha256": candidate_hash,
                    "repeat": int(is_repeat[j]),
                    "first_time": int(is_new_known[j]),
                    "cold_start": int(is_cold[j]),
                    "stratum": label,
                    "hits_at_1": int(rank[j] <= 1),
                    "hits_at_5": int(rank[j] <= 5),
                    "hits_at_10": int(rank[j] <= 10),
                }
            )
    return {
        "path": path.name,
        "queries": int(len(rr)),
        "candidate_count": int(len(h.cat_full)),
        "candidate_set_sha256": candidate_hash,
        "event_id_field": "edge_ids from the official training stream",
        "query_id_field": "dataset plus official-training event index",
        "strata_information_cutoff": "strictly before query timestamp",
    }


def ensure_campaign() -> None:
    """Create the phase ledger once, preserving it if this script is resumed."""
    campaign_file = GPU_ROOT / "campaign.json"
    if campaign_file.exists():
        registered = read_campaign(GPU_ROOT)
        if registered.get("name") != CAMPAIGN or float(registered.get("cap_s", 0)) != CAP_S:
            raise RuntimeError(f"unexpected GPU campaign already registered: {registered}")
        return
    set_campaign(CAMPAIGN, CAP_S, root=GPU_ROOT)


def run_one(
    dataset: str,
    architecture: str,
    mode: str,
    seed: int,
    max_epochs: int,
    run_max_seconds: float,
    resume_checkpoint: Path | None = None,
    screen_only: bool = False,
    patience: int = 10,
) -> dict[str, Any]:
    """Train and score one run on the fixed 70/15/15 training-only split."""
    import torch

    if dataset not in ("uci", "mooc", "wikipedia", "reddit"):
        raise ValueError(f"unsupported dataset: {dataset}")
    if architecture not in ("CRAFT", "CRAFT-R"):
        raise ValueError(f"unsupported architecture: {architecture}")
    if mode not in (
        "single",
        "full_listwise",
        "sampled_listwise",
        "selfadv",
        "balanced_listwise",
        "soft_reciprocal_rank",
        "source_gap_competing_risk",
    ):
        raise ValueError(f"unsupported objective: {mode}")
    if max_epochs < 1 or run_max_seconds <= 0:
        raise ValueError("max_epochs and run_max_seconds must be positive")

    ensure_campaign()
    try:
        guard = GpuGuard(
            f"{CAMPAIGN}:{dataset}:{architecture}:{mode}:s{seed}",
            root=GPU_ROOT,
        ).acquire()
    except (GpuBusy, BudgetExhausted):
        raise

    run_id = guard.run_id
    out = RAW_ROOT / run_id
    out.mkdir(parents=True, exist_ok=False)
    status = "ok"
    original_harness = base.Harness
    original_variant = base.VARIANTS["CRAFT"]
    original_fast_eval = v2.fast_evaluate
    base.Harness = inner.InnerHarness
    base.VARIANTS["CRAFT"] = VARIANTS[architecture]

    args = argparse.Namespace(
        dataset=dataset,
        mode=mode,
        k=16,
        seed=seed,
        gpu=0,
        max_epochs=max_epochs,
        patience=patience,
        min_delta=5e-4,
        val_a_max=0,
        epoch_max_seconds=900.0,
        run_max_seconds=run_max_seconds,
        max_steps_per_epoch=0,
        infer_batch=64,
        alpha=ALPHA[dataset],
        rho=0.02,
        no_assert=True,
        skip_val_b=False,
        tag="_matched_baseline_phase",
    )

    timing = {"selection_eval_seconds": 0.0, "confirmation_eval_seconds": 0.0}
    phase3_artifacts = CAMPAIGN.startswith(("phase3", "phase4", "phase6", "phase7", "phase8"))

    def timed_eval(*eval_args: Any, **eval_kwargs: Any) -> np.ndarray | float:
        want_rr = bool(eval_kwargs.get("want_rr", eval_args[3] if len(eval_args) > 3 else False))
        start = time.perf_counter()
        result = original_fast_eval(*eval_args, **eval_kwargs)
        elapsed = time.perf_counter() - start
        key = (
            "selection_eval_seconds" if screen_only or not want_rr else "confirmation_eval_seconds"
        )
        timing[key] += elapsed
        return result

    v2.fast_evaluate = timed_eval
    start = time.time()
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        trainer = PhaseFastTrainer(args, guard)
        h = trainer.h
        selection_idx = np.arange(h.va.start, h.va.stop)
        confirmation_idx = (
            np.empty(0, dtype=np.int64) if screen_only else np.arange(h.vb.start, h.vb.stop)
        )
        best = -1.0
        best_state = None
        bad = 0
        stopped_by = "epoch_cap"
        epochs: list[dict[str, Any]] = []
        selection_trace: list[float] = []
        start_epoch = 0
        source_files = [
            Path(__file__).resolve(),
            REPO / "scripts" / "nl_train_v2.py",
            REPO / "scripts" / "p2_mechaware_adapt.py",
            REPO / "scripts" / "nl_fast.py",
            REPO / "src" / "gdb" / "cl" / "competing_risk.py",
        ]
        if CAMPAIGN.startswith(("phase7", "phase8")):
            source_files.append(REPO / "scripts" / "phase7_repr.py")
        if CAMPAIGN.startswith("phase8"):
            source_files.append(REPO / "scripts" / "phase8_hkpr.py")
        run_signature = {
            "dataset": dataset,
            "architecture": architecture,
            "mode": mode,
            "seed": seed,
            "max_epochs": max_epochs,
            "run_max_seconds": run_max_seconds,
            "protocol": "inner_validation_a_only_full_catalogue"
            if screen_only
            else "inner_70_15_15_full_catalogue",
            "phase7_arm": getattr(trainer, "phase7_arm", None),
            "phase7_metadata": getattr(trainer, "phase7_metadata", None),
            "fit_events": int(len(h.train_data.src_node_ids)),
            "selection_events": int(len(selection_idx)),
            "confirmation_events": int(len(confirmation_idx)),
            "candidate_count": int(len(h.cat_full)),
            "train_stream_sha256": hashlib.sha256(
                b"".join(
                    np.ascontiguousarray(np.asarray(getattr(h.full_data, name))).tobytes()
                    for name in ("src_node_ids", "dst_node_ids", "node_interact_times", "edge_ids")
                )
            ).hexdigest(),
            "source_sha256": {p.name: _sha(p) for p in source_files},
        }
        if resume_checkpoint is not None:
            if not phase3_artifacts:
                raise ValueError("checkpoint recovery is enabled only for Phase 3/4 campaigns")
            if not resume_checkpoint.is_file():
                raise FileNotFoundError(resume_checkpoint)
            resume = torch.load(resume_checkpoint, map_location="cpu", weights_only=False)
            if resume.get("run_signature") != run_signature:
                raise ValueError(
                    "recovery checkpoint does not match this run's code/config signature"
                )
            h.model.load_state_dict(resume["model_state"])
            h.opt.load_state_dict(resume["optimizer_state"])
            trainer.gen.set_state(resume["trainer_generator_state"])
            torch.set_rng_state(resume["torch_rng_state"])
            if torch.cuda.is_available() and resume.get("torch_cuda_rng_state") is not None:
                torch.cuda.set_rng_state_all(resume["torch_cuda_rng_state"])
            random.setstate(resume["python_rng_state"])
            np.random.set_state(resume["numpy_rng_state"])
            best = float(resume["best_selection_mrr"])
            best_state = resume["best_model_state"]
            bad = int(resume["bad_epochs"])
            start_epoch = int(resume["next_epoch"])
            epochs = list(resume["epochs"])
            selection_trace = list(resume["selection_trace"])
            timing.update(resume.get("timing", {}))
            print(f"RESUMING from {resume_checkpoint} at epoch {start_epoch}", flush=True)

        def save_recovery(next_epoch: int) -> None:
            if not phase3_artifacts:
                return
            payload = {
                "run_signature": run_signature,
                "next_epoch": next_epoch,
                "model_state": {
                    k: v.detach().cpu().clone() for k, v in h.model.state_dict().items()
                },
                "optimizer_state": h.opt.state_dict(),
                "trainer_generator_state": trainer.gen.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "torch_cuda_rng_state": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None,
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "best_selection_mrr": best,
                "best_model_state": best_state,
                "bad_epochs": bad,
                "epochs": epochs,
                "selection_trace": selection_trace,
                "timing": timing,
            }
            _atomic_torch_save(torch, payload, out / "checkpoint_recovery.pt")

        for epoch in range(start_epoch, max_epochs):
            reserve_s = 1800.0 if screen_only and dataset == "reddit" else 900.0
            elapsed_s = time.time() - start
            if guard.remaining_s() < reserve_s or elapsed_s >= run_max_seconds - reserve_s:
                stopped_by = "budget_or_time"
                break
            rec = trainer.epoch(epoch)
            if rec.get("budget_stop") or rec.get("time_stop"):
                stopped_by = "budget_or_time"
                break
            score = float(timed_eval(trainer.fd, selection_idx, infer_batch=64))
            guard.beat(force=True, epoch=epoch, selection_mrr=score)
            epochs.append(
                {
                    "epoch": epoch,
                    "train_loss": float(rec["train_loss"]),
                    "steps": int(rec.get("steps", 0)),
                    "train_seconds": float(rec.get("seconds", 0.0)),
                    "selection_mrr": score,
                }
            )
            selection_trace.append(score)
            improved = score > best + args.min_delta
            if score > best:
                best = score
                best_state = {k: v.detach().cpu().clone() for k, v in h.model.state_dict().items()}
                if phase3_artifacts:
                    _atomic_torch_save(torch, best_state, out / "checkpoint_best.pt")
            bad = 0 if improved else bad + 1
            if phase3_artifacts:
                save_recovery(epoch + 1)
            print(
                f"[{dataset} {architecture} {mode} s{seed}] ep={epoch} "
                f"loss={rec['train_loss']:.5f} selectMRR={score:.5f} "
                f"train_s={rec.get('seconds', 0.0):.1f}",
                flush=True,
            )
            if bad >= args.patience:
                stopped_by = "patience"
                break
        if best_state is None:
            raise RuntimeError("no complete epoch; no checkpoint can be scored")

        h.model.load_state_dict(best_state)
        scored_idx = selection_idx if screen_only else confirmation_idx
        scored_slice = h.va if screen_only else h.vb
        scored_rr = np.asarray(
            timed_eval(trainer.fd, scored_idx, infer_batch=64, want_rr=True),
            dtype=np.float64,
        )
        strata_masks = base.strata(h, scored_slice)
        ranks = np.divide(1.0, scored_rr, out=np.full_like(scored_rr, np.inf), where=scored_rr > 0)
        hits = {str(k): float(np.mean(ranks <= k)) for k in (1, 5, 10)}
        strata = {}
        for name, mask in strata_masks.items():
            mask = np.asarray(mask, dtype=np.bool_)
            rr_part = scored_rr[mask]
            ranks_part = ranks[mask]
            strata[name] = {
                "n": int(mask.sum()),
                "mrr": float(rr_part.mean()) if len(rr_part) else None,
                "hits_at_1": float(np.mean(ranks_part <= 1)) if len(rr_part) else None,
                "hits_at_5": float(np.mean(ranks_part <= 5)) if len(rr_part) else None,
                "hits_at_10": float(np.mean(ranks_part <= 10)) if len(rr_part) else None,
            }

        train_seconds = float(sum(row["train_seconds"] for row in epochs))
        convergence = base.convergence(selection_trace, args.patience, stopped_by, args.min_delta)
        report = {
            "run_id": run_id,
            "campaign": CAMPAIGN,
            "dataset": dataset,
            "architecture": architecture,
            "objective": _objective_name(mode),
            "mode": mode,
            "seed": seed,
            "protocol": "inner_validation_a_only_full_catalogue"
            if screen_only
            else "inner_70_15_15_full_catalogue",
            "split": "70/15/15 chronological timestamp-group boundaries within official training stream",
            "fit_events": int(len(h.train_data.src_node_ids)),
            "selection_events": int(len(selection_idx)),
            "confirmation_events": int(len(confirmation_idx)),
            "training_candidates": int(len(h.cat_train)),
            "evaluation_candidates": int(len(h.cat_full)),
            "selection_mrr_best": float(best),
            "validation_a_only": bool(screen_only),
            "screen_mrr": float(scored_rr.mean()) if screen_only else None,
            "confirmation_mrr": None if screen_only else float(scored_rr.mean()),
            "confirmation_block_ci95": None if screen_only else base.block_ci(scored_rr),
            "hits_at_1": hits["1"],
            "hits_at_5": hits["5"],
            "hits_at_10": hits["10"],
            "strata": strata,
            "convergence": convergence,
            "phase7": getattr(trainer, "phase7_metadata", None),
            "training": {
                "epochs": len(epochs),
                "stopped_by": stopped_by,
                "parameters": int(h.n_params),
                "train_seconds": train_seconds,
                "run_wall_seconds": round(time.time() - start, 2),
                "selection_eval_seconds": timing["selection_eval_seconds"],
                "confirmation_eval_seconds": timing["confirmation_eval_seconds"],
                "screen_score_eval_seconds": timing["selection_eval_seconds"]
                if screen_only
                else None,
                "confirmation_ms_per_query": (
                    None
                    if screen_only
                    else 1000.0 * timing["confirmation_eval_seconds"] / max(len(scored_rr), 1)
                ),
                "screen_ms_per_query": (
                    1000.0 * timing["selection_eval_seconds"] / max(len(scored_rr), 1)
                    if screen_only
                    else None
                ),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                "gpu_run_id": guard.run_id,
                "epochs_detail": epochs,
            },
            "balanced_objective": (
                {
                    "repeat_fit_share": trainer.repeat_train_rate,
                    "repeat_weight": 0.5 / trainer.repeat_train_rate
                    if trainer.repeat_train_rate
                    else None,
                    "first_time_weight": 0.5 / (1.0 - trainer.repeat_train_rate)
                    if trainer.repeat_train_rate < 1
                    else None,
                    "risk": "0.5 * mean CE over prior-repeat pairs + 0.5 * mean CE over first-time pairs",
                }
                if mode == "balanced_listwise"
                else None
            ),
            "source_gap_objective": (
                {
                    "median_positive_fit_gap": float(trainer.source_gap_scale),
                    "prior_source_fit_share": float(
                        trainer.source_prior_t.float().mean().detach().cpu()
                    ),
                    "first_source_event_loss": "full_catalogue_cross_entropy",
                    "repeat_source_event_loss": "log(C) - z_positive + normalized_gap * mean(exp(logits))",
                }
                if mode == "source_gap_competing_risk"
                else None
            ),
            "screen_only": bool(screen_only),
            "official_test_labels_used": False,
            "official_test_partition_scored": False,
            "official_test_partition_exposed_to_model": False,
            "official_validation_labels_used": False,
            "seed_setup": "set_random_seed(seed) in the CRAFT harness; CUDA deterministic settings follow upstream",
            "code_sha256": {
                "run_matched_baseline_phase.py": _sha(Path(__file__).resolve()),
                "nl_train_v2.py": _sha(REPO / "scripts" / "nl_train_v2.py"),
                "p2_mechaware_adapt.py": _sha(REPO / "scripts" / "p2_mechaware_adapt.py"),
                "competing_risk.py": _sha(REPO / "src" / "gdb" / "cl" / "competing_risk.py"),
            },
        }
        _write_config(
            out / "config.yaml",
            {
                "run_id": run_id,
                "campaign": CAMPAIGN,
                "dataset": dataset,
                "architecture": architecture,
                "objective": report["objective"],
                "phase7_arm": getattr(trainer, "phase7_arm", None),
                "phase7_role_code_seed": (
                    trainer.phase7_metadata["role_code_seed"]
                    if getattr(trainer, "phase7_metadata", None)
                    else None
                ),
                "phase7_role_code_sha256": (
                    trainer.phase7_metadata["role_code_sha256"]
                    if getattr(trainer, "phase7_metadata", None)
                    else None
                ),
                "phase7_fit_median_timestamp_gap": (
                    trainer.phase7_metadata["fit_median_timestamp_gap"]
                    if getattr(trainer, "phase7_metadata", None)
                    else None
                ),
                "seed": seed,
                "max_epochs": max_epochs,
                "patience": args.patience,
                "min_delta": args.min_delta,
                "alpha": args.alpha,
                "batch_size": 200,
                "num_neighbors": 30,
                "embedding_size": 64,
                "num_layers": 2,
                "candidate_scope": "fit-prefix destinations for training; all official-training destinations for evaluation",
                "screen_only": bool(screen_only),
                "source_gap_median_scale": (
                    float(trainer.source_gap_scale) if mode == "source_gap_competing_risk" else None
                ),
                "split": report["split"],
                "official_test_labels_used": False,
                "official_test_partition_scored": False,
                "official_test_partition_exposed_to_model": False,
                "model_input_scope": "official training stream only; inner harness discards official validation/test objects",
            },
        )
        rr_name = "validation_a_rr.npy" if screen_only else "confirmation_rr.npy"
        np.save(out / rr_name, scored_rr)
        torch.save(h.model.state_dict(), out / "checkpoint.pt")
        if phase3_artifacts:
            trace_name = "validation_a_predictions.csv" if screen_only else "prediction_trace.csv"
            report["prediction_trace"] = _write_prediction_trace(
                out / trace_name,
                dataset,
                architecture,
                mode,
                seed,
                h,
                scored_rr,
                strata_masks,
                query_slice=scored_slice,
                split_name="inner_validation_a_70_15_only"
                if screen_only
                else "inner_confirmation_70_15_15",
            )
            report["resume_source"] = str(resume_checkpoint) if resume_checkpoint else None
            report["run_signature"] = run_signature
        (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"DONE {run_id} {dataset} {architecture}+{mode} seed={seed} "
            f"MRR={report['screen_mrr'] if screen_only else report['confirmation_mrr']:.6f} "
            f"converged={convergence['converged']}",
            flush=True,
        )
        return report
    except BaseException as exc:
        status = f"error:{type(exc).__name__}"
        failure = {"run_id": run_id, "status": status, "error": repr(exc)}
        (out / "failure.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        raise
    finally:
        v2.fast_evaluate = original_fast_eval
        base.Harness = original_harness
        base.VARIANTS["CRAFT"] = original_variant
        guard.release(status, dataset=dataset, architecture=architecture, mode=mode, seed=seed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("uci", "mooc", "wikipedia", "reddit"), required=True)
    parser.add_argument("--architecture", choices=("CRAFT", "CRAFT-R"), default="CRAFT-R")
    parser.add_argument(
        "--mode",
        choices=(
            "single",
            "selfadv",
            "full_listwise",
            "sampled_listwise",
            "balanced_listwise",
            "soft_reciprocal_rank",
        ),
        required=True,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--run_max_seconds", type=float, default=7200)
    parser.add_argument("--resume_checkpoint", type=Path, default=None)
    args = parser.parse_args()
    run_one(
        args.dataset,
        args.architecture,
        args.mode,
        args.seed,
        args.max_epochs,
        args.run_max_seconds,
        args.resume_checkpoint,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

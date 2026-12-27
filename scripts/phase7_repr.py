"""Phase 7 role-aware temporal-history representations for the CRAFT-R+A1 scorer.

All arms retain the full-catalogue listwise objective.  New information enters before
CRAFT-R's existing output MLP, as a zero-initialized representation adapter.  This
module also supplies the frozen-seed-0 validation-A screen runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from nl_fast import FastData as _FastData

RANK = 16
ROLE_CODE_DIM = 32
SCALES = (1.0, 10.0, 100.0)
HISTORY_GROUPS = 8
ROLE_CODE_SEED = 701
ARM_NAMES = ("CTHM", "PTD", "MEANPOOL", "PARAM_MATCHED", "IDENTITY_REMOVED")
ACTIVE_ARM = "CTHM"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _role_codes_for_ids(source_ids: np.ndarray) -> np.ndarray:
    """Generate ID-stable Gaussian role sketches without fitting a future vocabulary."""
    ids = np.asarray(source_ids, dtype=np.int64)
    codes = np.empty((len(ids), ROLE_CODE_DIM), dtype=np.float32)
    for row, node_id in enumerate(ids):
        seed_bytes = hashlib.sha256(f"{ROLE_CODE_SEED}:{int(node_id)}".encode("ascii")).digest()[:8]
        local_seed = int.from_bytes(seed_bytes, byteorder="little", signed=False)
        codes[row] = (
            np.random.default_rng(local_seed)
            .normal(0.0, 1.0 / np.sqrt(ROLE_CODE_DIM), ROLE_CODE_DIM)
            .astype(np.float32)
        )
    return codes


def _group_history(
    src: np.ndarray,
    dst: np.ndarray,
    ts: np.ndarray,
    all_times: np.ndarray,
    source_ids: np.ndarray,
    role_codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Make one commutative, role-coded record per destination/timestamp group.

    Timestamp ties are aggregated before indexing.  For an event at time ``t``,
    callers retrieve only groups with time rank strictly less than ``rank(t)``.
    """
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    ts = np.asarray(ts, dtype=np.float64)
    if not (src.shape == dst.shape == ts.shape):
        raise ValueError("source, destination and timestamp arrays must align")
    time_rank = np.searchsorted(all_times, ts).astype(np.int64)
    if len(ts) and not np.array_equal(all_times[time_rank], ts):
        raise ValueError("every event timestamp must occur in the shared time table")
    src_pos = np.searchsorted(source_ids, src)
    if len(src) and (
        np.any(src_pos >= len(source_ids)) or not np.array_equal(source_ids[src_pos], src)
    ):
        raise ValueError("source id is absent from the fit/evaluation role vocabulary")
    keys = dst * int(len(all_times)) + time_rank
    order = np.argsort(keys, kind="stable")
    keys_sorted = keys[order]
    if not len(keys_sorted):
        return (
            np.empty(0, np.int64),
            np.empty((0, ROLE_CODE_DIM), np.float32),
            np.empty(0, np.float32),
            np.empty(0, np.float32),
        )
    starts = np.r_[0, np.flatnonzero(keys_sorted[1:] != keys_sorted[:-1]) + 1]
    ends = np.r_[starts[1:], len(order)]
    group_codes = np.empty((len(starts), ROLE_CODE_DIM), dtype=np.float32)
    group_counts = np.empty(len(starts), dtype=np.float32)
    for j, (lo, hi) in enumerate(zip(starts, ends, strict=True)):
        rows = order[int(lo) : int(hi)]
        group_codes[j] = role_codes[src_pos[rows]].mean(axis=0)
        group_counts[j] = float(len(rows))
    group_rank = (keys_sorted[starts] % len(all_times)).astype(np.int64)
    group_times = all_times[group_rank].astype(np.float64)
    return keys_sorted[starts], group_codes, group_counts, group_times


def _build_prefix_means(
    keys: np.ndarray, codes: np.ndarray, counts: np.ndarray, n_time: int
) -> np.ndarray:
    """Event-weighted group-prefix means for each destination, including current group."""
    out = np.zeros_like(codes, dtype=np.float32)
    if not len(keys):
        return out
    destinations = keys // int(n_time)
    start = 0
    while start < len(keys):
        end = start + 1
        while end < len(keys) and destinations[end] == destinations[start]:
            end += 1
        weights = counts[start:end, None]
        numerator = np.cumsum(codes[start:end] * weights, axis=0)
        denominator = np.cumsum(counts[start:end, None], axis=0)
        out[start:end] = numerator / denominator
        start = end
    return out


class IncomingHistoryIndex:
    """Timestamp-grouped incoming source-role sketches for strict-past queries."""

    def __init__(
        self,
        data: Any,
        all_times: np.ndarray,
        source_ids: np.ndarray,
        role_codes: np.ndarray,
        device: torch.device,
    ) -> None:
        keys, codes, counts, times = _group_history(
            data.src_node_ids,
            data.dst_node_ids,
            data.node_interact_times,
            all_times,
            source_ids,
            role_codes,
        )
        self.n_time = int(len(all_times))
        self.all_times = torch.as_tensor(all_times, dtype=torch.float32, device=device)
        self.keys = torch.as_tensor(keys, dtype=torch.long, device=device)
        self.codes = torch.as_tensor(codes, dtype=torch.float32, device=device)
        self.counts = torch.as_tensor(counts, dtype=torch.float32, device=device)
        self.times = torch.as_tensor(times, dtype=torch.float64, device=device)
        self.prefix_means = torch.as_tensor(
            _build_prefix_means(keys, codes, counts, self.n_time),
            dtype=torch.float32,
            device=device,
        )

    def positions(
        self, candidates: torch.Tensor, query_rank: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return latest strictly earlier group positions and their validity mask."""
        query_key = candidates.to(torch.long) * self.n_time + query_rank[:, None].to(torch.long)
        pos = (
            torch.searchsorted(self.keys, query_key.reshape(-1), right=False).reshape(
                query_key.shape
            )
            - 1
        )
        valid = pos >= 0
        safe = pos.clamp_min(0)
        if self.keys.numel():
            valid &= (self.keys[safe] // self.n_time) == candidates.to(torch.long)
        else:
            valid &= False
        return safe, valid

    def causal_contexts(
        self,
        candidates: torch.Tensor,
        query_rank: torch.Tensor,
        query_time: torch.Tensor,
        taus: tuple[float, ...],
        recent_groups: int = HISTORY_GROUPS,
        persistent: bool = False,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Return decay-weighted candidate histories, latest positions and validity.

        Output contexts have shape ``[B, C, ROLE_CODE_DIM]``.  Ties are averaged at
        index construction, so their source-row ordering cannot change the result.
        """
        pos, valid = self.positions(candidates, query_rank)
        b, c = candidates.shape
        contexts = [torch.zeros((b, c, ROLE_CODE_DIM), device=candidates.device) for _ in taus]
        denominators = [torch.zeros((b, c, 1), device=candidates.device) for _ in taus]
        group_count = self.keys.numel()
        if group_count:
            for offset in range(recent_groups):
                idx = pos - offset
                ok = valid & (idx >= 0)
                safe = idx.clamp(0, group_count - 1)
                ok &= (self.keys[safe] // self.n_time) == candidates.to(torch.long)
                age = (
                    (query_time.to(torch.float64)[:, None] - self.times[safe])
                    .clamp_min(0.0)
                    .to(torch.float32)
                )
                raw = self.codes[safe]
                count = self.counts[safe].unsqueeze(-1)
                for j, tau in enumerate(taus):
                    weight = count * torch.exp(-age.unsqueeze(-1) / max(float(tau), 1e-6))
                    weight = weight * ok.unsqueeze(-1).to(weight.dtype)
                    contexts[j] = contexts[j] + raw * weight
                    denominators[j] = denominators[j] + weight
            contexts = [x / d.clamp_min(1e-12) for x, d in zip(contexts, denominators, strict=True)]
            if persistent:
                pmean = self.prefix_means[pos]
                contexts[0] = torch.where(valid.unsqueeze(-1), pmean, torch.zeros_like(pmean))
        return contexts, pos, valid


class Phase7FastData(_FastData):
    """Adds causal incoming-history context to the verified GPU-resident CRAFT path."""

    def __init__(self, existing: Any, arm: str) -> None:
        self.__dict__.update(existing.__dict__)
        self.arm = arm
        self.model = self.h.model
        full = self.h.full_data
        train = self.h.train_data
        self.all_times_np = np.unique(np.asarray(full.node_interact_times, dtype=np.float64))
        self.fit_times_np = np.unique(np.asarray(train.node_interact_times, dtype=np.float64))
        self.median_gap = self._fit_median_gap(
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
        source_ids = np.unique(np.asarray(full.src_node_ids, dtype=np.int64))
        role_codes = _role_codes_for_ids(source_ids)
        self.role_code_sha256 = hashlib.sha256(role_codes.tobytes()).hexdigest()
        self.incoming_train = IncomingHistoryIndex(
            train, self.all_times_np, source_ids, role_codes, self.dev
        )
        self.incoming_full = IncomingHistoryIndex(
            full, self.all_times_np, source_ids, role_codes, self.dev
        )
        self._fixed_candidate_projection = self.model.phase7_fixed_candidate_projection

    @staticmethod
    def _fit_median_gap(ts: np.ndarray) -> float:
        """Median positive gap between distinct fit-prefix timestamps."""
        unique = np.unique(ts)
        gaps = np.diff(unique)
        positive = gaps[gaps > 0]
        return float(np.median(positive)) if len(positive) else 1.0

    def _query_context(self, table: Any, ev: torch.Tensor) -> list[torch.Tensor]:
        seq = table.seq[ev] - self.shift + 1
        valid = seq > 0
        seq_safe = seq.clamp_min(0)
        emb = self.model.node_embedding(seq_safe)
        query_times = self.query_time_train if table is self.tr else self.query_time_val
        age = (query_times[ev, None] - table.seq_t[ev]).clamp_min(0.0).to(torch.float32)
        valid_f = valid.unsqueeze(-1).to(emb.dtype)
        out = []
        for tau in self.taus:
            w = torch.exp(-age / max(tau, 1e-6)).unsqueeze(-1) * valid_f
            pooled = (emb * w).sum(dim=1) / w.sum(dim=1).clamp_min(1e-12)
            out.append(self.model.phase7_query_projection(pooled))
        return out

    def _features(
        self,
        table: Any,
        index: IncomingHistoryIndex,
        ev: torch.Tensor,
        cand: torch.Tensor,
    ) -> torch.Tensor:
        q = self._query_context(table, ev)
        query_time = self.query_time_train[ev] if table is self.tr else self.query_time_val[ev]
        qrank = table.qrank[ev]
        raw_contexts, pos, valid = index.causal_contexts(
            cand,
            qrank,
            query_time,
            self.taus,
            persistent=self.arm in ("PTD", "MEANPOOL"),
        )
        if self.arm == "PARAM_MATCHED":
            cshift = cand - self.shift + 1
            cshift = torch.where(cshift < 0, torch.zeros_like(cshift), cshift)
            emb = self.model.node_embedding(cshift)
            raw = torch.nn.functional.linear(emb, self._fixed_candidate_projection)
            raw_contexts = [raw, raw, raw]
        elif self.arm == "MEANPOOL":
            raw_contexts = [raw_contexts[0], raw_contexts[0], raw_contexts[0]]
        elif self.arm == "IDENTITY_REMOVED":
            raw_contexts = [torch.zeros_like(x) for x in raw_contexts]

        hproj = [self.model.phase7_history_projection(x) for x in raw_contexts]
        if self.arm == "PTD":
            persistent = hproj[0]
            transient = hproj[1]
            denom = persistent.square().sum(dim=-1, keepdim=True).clamp_min(1e-6)
            orthogonal_transient = transient - persistent * (
                (persistent * transient).sum(dim=-1, keepdim=True) / denom
            )
            hproj = [persistent, orthogonal_transient, hproj[2]]
        expanded_q = [x[:, None, :].expand(-1, cand.shape[1], -1) for x in q]
        feature = torch.cat([a * b for a, b in zip(expanded_q, hproj, strict=True)], dim=-1)
        if feature.shape != (cand.shape[0], cand.shape[1], 3 * RANK):
            raise RuntimeError(f"unexpected Phase 7 feature shape {tuple(feature.shape)}")
        return feature

    def _forward(
        self, table: Any, index: IncomingHistoryIndex, ev: torch.Tensor, cand: torch.Tensor
    ) -> torch.Tensor:
        self.model._phase7_features = self._features(table, index, ev, cand)
        try:
            return self.model.forward(
                **self.kw(table, self.lu_train if table is self.tr else self.lu_full, ev, cand)
            ).squeeze(-1)
        finally:
            self.model._phase7_features = None

    def logits_train(self, ev: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        return self._forward(self.tr, self.incoming_train, ev, cand)

    def logits_val(self, ev: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        return self._forward(self.vl, self.incoming_full, ev, cand)


def add_zero_initialized_adapter(model: nn.Module, device: torch.device) -> int:
    """Add equal-capacity history projections and an identity-preserving output adapter."""
    if hasattr(model, "phase7_adapter"):
        raise RuntimeError("Phase 7 representation modules are already attached")
    hidden = int(model.hidden_size)
    model.phase7_query_projection = nn.Linear(hidden, RANK, bias=False)
    model.phase7_history_projection = nn.Linear(ROLE_CODE_DIM, RANK, bias=False)
    fixed_projection = torch.randn(ROLE_CODE_DIM, hidden, device=device) / np.sqrt(float(hidden))
    model.register_buffer("phase7_fixed_candidate_projection", fixed_projection)
    input_dim = int(model.output_layer.lins[0].in_features)
    model.phase7_adapter = nn.Linear(3 * RANK, input_dim, bias=False)
    nn.init.zeros_(model.phase7_adapter.weight)
    model._phase7_features = None

    def inject(module: nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        x = args[0]
        feature = model._phase7_features
        if feature is None:
            raise RuntimeError("Phase 7 feature context was not set before CRAFT output MLP")
        flat = feature.reshape(-1, 3 * RANK)
        if len(flat) != len(x):
            raise RuntimeError(f"feature/logit row mismatch: {len(flat)} versus {len(x)}")
        return (x + model.phase7_adapter(flat), *args[1:])

    model.output_layer.register_forward_pre_hook(inject)
    model.to(device)
    return sum(
        p.numel()
        for layer in (
            model.phase7_query_projection,
            model.phase7_history_projection,
            model.phase7_adapter,
        )
        for p in layer.parameters()
    )


BASE_PHASE_TRAINER = None


class Phase7FastTrainer:
    """Adapter installed around the existing full-listwise PhaseFastTrainer."""

    def __new__(cls, args: argparse.Namespace, guard: Any):
        if BASE_PHASE_TRAINER is None:
            raise RuntimeError("base PhaseFastTrainer was not captured before Phase 7 launch")
        base_trainer = BASE_PHASE_TRAINER
        base_obj = base_trainer(args, guard)
        added = add_zero_initialized_adapter(base_obj.h.model, base_obj.dev)
        base_obj.h.opt.add_param_group(
            {
                "params": [
                    p
                    for name, p in base_obj.h.model.named_parameters()
                    if name.startswith("phase7_")
                ],
                "lr": base_obj.h.opt.param_groups[0]["lr"],
                "weight_decay": base_obj.h.opt.param_groups[0].get("weight_decay", 0.0),
            }
        )
        base_obj.h.n_params = sum(p.numel() for p in base_obj.h.model.parameters())
        old_fd = base_obj.fd
        fd = Phase7FastData(old_fd, ACTIVE_ARM)
        del old_fd
        base_obj.fd = fd
        base_obj.phase7_added_parameters = added
        base_obj.phase7_arm = ACTIVE_ARM
        base_obj.phase7_metadata = {
            "arm": ACTIVE_ARM,
            "role_code_seed": ROLE_CODE_SEED,
            "role_code_sha256": fd.role_code_sha256,
            "fixed_candidate_projection_sha256": hashlib.sha256(
                fd._fixed_candidate_projection.detach().cpu().numpy().tobytes()
            ).hexdigest(),
            "time_scale_multipliers": list(SCALES),
            "fit_median_timestamp_gap": fd.median_gap,
            "candidate_history_timestamp_groups": HISTORY_GROUPS,
            "matching_rank": RANK,
            "role_code_dimension": ROLE_CODE_DIM,
            "added_trainable_parameters": added,
        }
        return base_obj


def run_screen(
    dataset: str,
    arm: str,
    seed: int = 0,
    *,
    max_epochs: int = 50,
    run_max_seconds: float = 3_600.0,
    campaign: str = "phase7_representation_2026-12-19",
    cap_seconds: float = 12 * 60 * 60,
    gpu_root: Path | None = None,
    run_root: Path | None = None,
) -> dict[str, Any]:
    """Run the registered inner validation-A screen using the existing guarded runner."""
    global ACTIVE_ARM, BASE_PHASE_TRAINER
    if arm not in ARM_NAMES:
        raise ValueError(f"unknown Phase 7 arm: {arm}")
    import run_matched_baseline_phase as runner

    ACTIVE_ARM = arm
    original_trainer = runner.PhaseFastTrainer
    BASE_PHASE_TRAINER = original_trainer
    previous_runner_config = (
        runner.CAMPAIGN,
        runner.CAP_S,
        runner.GPU_ROOT,
        runner.RAW_ROOT,
    )
    runner.PhaseFastTrainer = Phase7FastTrainer
    runner.CAMPAIGN = campaign
    runner.CAP_S = cap_seconds
    runner.GPU_ROOT = gpu_root or (REPO / "results" / "phase7_final" / "gpu")
    runner.RAW_ROOT = run_root or (REPO / "results" / "phase7_final" / "runs")
    try:
        report = runner.run_one(
            dataset=dataset,
            architecture="CRAFT-R",
            mode="full_listwise",
            seed=seed,
            max_epochs=max_epochs,
            run_max_seconds=run_max_seconds,
            screen_only=True,
            patience=8,
        )
    finally:
        runner.PhaseFastTrainer = original_trainer
        (
            runner.CAMPAIGN,
            runner.CAP_S,
            runner.GPU_ROOT,
            runner.RAW_ROOT,
        ) = previous_runner_config
    report["method"] = arm
    report["phase7_added_parameters"] = 10_752
    report["representation"] = arm
    active_run_root = run_root or (REPO / "results" / "phase7_final" / "runs")
    run_dir = active_run_root / str(report["run_id"])
    metrics_path = run_dir / "metrics.json"
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    saved["method"] = arm
    saved["representation"] = arm
    saved["phase7_added_parameters"] = int(report.get("phase7_added_parameters", 10_752))
    metrics_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return saved


def run_smoke(dataset: str = "uci", arm: str = "CTHM") -> dict[str, Any]:
    """Run two fit-only full-catalogue steps; do not score any validation query."""
    global ACTIVE_ARM, BASE_PHASE_TRAINER
    import nl_train as base
    import nl_train_v2 as v2
    import p2_mechaware_adapt as inner
    import run_matched_baseline_phase as runner
    from craft_baseline_config import VARIANTS
    from gdb.utils.gpu_guard import GpuGuard

    if dataset not in ("uci", "mooc", "wikipedia", "reddit") or arm not in ARM_NAMES:
        raise ValueError("invalid Phase 7 smoke dataset or arm")
    ACTIVE_ARM = arm
    runner.CAMPAIGN = "phase7_representation_2026-12-19"
    runner.CAP_S = 12 * 60 * 60
    runner.GPU_ROOT = REPO / "results" / "phase7_final" / "gpu"
    runner.RAW_ROOT = REPO / "results" / "phase7_final" / "runs"
    runner.ensure_campaign()
    guard = GpuGuard("phase7_fit_only_smoke", root=runner.GPU_ROOT).acquire()
    original_harness = base.Harness
    original_variant = base.VARIANTS["CRAFT"]
    original_trainer = runner.PhaseFastTrainer
    original_fast = v2.FastTrainer
    status = "error"
    try:
        base.Harness = inner.InnerHarness
        base.VARIANTS["CRAFT"] = VARIANTS["CRAFT-R"]
        BASE_PHASE_TRAINER = original_trainer
        runner.PhaseFastTrainer = Phase7FastTrainer
        v2.FastTrainer = Phase7FastTrainer
        args = argparse.Namespace(
            dataset=dataset,
            mode="full_listwise",
            k=16,
            seed=0,
            gpu=0,
            max_epochs=1,
            patience=1,
            min_delta=0.0005,
            val_a_max=0,
            epoch_max_seconds=120.0,
            run_max_seconds=180.0,
            max_steps_per_epoch=0,
            infer_batch=16,
            alpha=1.0,
            rho=0.02,
            no_assert=True,
            skip_val_b=True,
            tag="_phase7_smoke",
        )
        trainer = Phase7FastTrainer(args, guard)
        h = trainer.h
        h.model.train()
        import time

        start = time.perf_counter()
        losses: list[float] = []
        query_batch = np.arange(min(2, len(h.train_data.src_node_ids)), dtype=np.int64)
        for _ in range(2):
            h.opt.zero_grad(set_to_none=True)
            loss, candidate_count, _ = trainer.step(query_batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite Phase 7 smoke loss")
            loss.backward()
            h.opt.step()
            losses.append(float(loss.detach().cpu()))
        elapsed = time.perf_counter() - start
        memory = float(torch.cuda.max_memory_allocated() / 2**20)
        if memory >= 7372.8:
            raise MemoryError(f"smoke peak {memory} MiB exceeds the 7.2 GiB limit")
        record = {
            "dataset": dataset,
            "arm": arm,
            "seed": 0,
            "fit_queries_used": len(query_batch),
            "fit_batches": 2,
            "validation_scored": False,
            "official_validation_or_test_exposed": False,
            "objective": "full-catalogue listwise cross-entropy",
            "candidate_count": int(candidate_count),
            "losses": losses,
            "loss_finite": True,
            "elapsed_seconds": elapsed,
            "peak_gpu_memory_mib": memory,
            "added_trainable_parameters": trainer.phase7_added_parameters,
            "phase7_metadata": trainer.phase7_metadata,
            "smoke_scope": "two optimizer steps on a tiny fit-prefix batch only; no validation or MRR calculated",
        }
        output = REPO / "results" / "phase7_final" / "smoke_smoke.json"
        output.write_text(json.dumps(record, indent=2), encoding="utf-8")
        guard.beat(force=True, smoke_batches=2, peak_memory_mib=memory)
        status = "ok"
        return record
    finally:
        runner.PhaseFastTrainer = original_trainer
        v2.FastTrainer = original_fast
        base.Harness = original_harness
        base.VARIANTS["CRAFT"] = original_variant
        guard.release(status, dataset=dataset, arm=arm)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("uci", "mooc", "wikipedia", "reddit"), default="uci")
    parser.add_argument("--arm", choices=ARM_NAMES, default="CTHM")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    report = (
        run_smoke(args.dataset, args.arm)
        if args.smoke_only
        else run_screen(args.dataset, args.arm, args.seed)
    )
    print(
        json.dumps(
            {
                k: report.get(k)
                for k in (
                    "run_id",
                    "dataset",
                    "method",
                    "screen_mrr",
                    "n_params",
                    "peak_gpu_memory_mib",
                    "converged",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

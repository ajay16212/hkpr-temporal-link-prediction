"""Matched Phase 4 baselines and protocol audits on official-training-only events.

The evaluation split is 70/15/15 by chronological timestamp groups inside the
official training partition.  The first 70% fits models, the first half of the
remaining 30% selects any validation-only settings, and the final half is the
sealed inner confirmation block.  The official validation and test labels are
never scored.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "results" / "phase4_external"
RAW = OUT / "runs"
GPU = OUT / "gpu"
DATASETS = ("uci", "mooc", "wikipedia", "reddit")
CAMPAIGN = "phase4_external_2026-12-17"
GPU_CAP_S = 18 * 60 * 60


def write_manifest() -> None:
    """Persist the Phase 4 budget and evaluation contract before any new training."""
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "phase4_manifest.json"
    if target.exists():
        return
    target.write_text(
        json.dumps(
            {
                "campaign": CAMPAIGN,
                "created_local_date": "2026-12-17",
                "coding_deadline": "2026-12-23",
                "manuscript_deadline": "2026-12-31",
                "gpu": "RTX 3070 8 GB",
                "gpu_process_budget_hours": 18,
                "planned_gpu_allocation_hours": {
                    "external_neural_baselines": 12,
                    "matched_objective_controls_and_method_pilot": 4,
                    "recovery_and_trace_generation": 2,
                },
                "execution": "serial; GpuGuard campaign lock and accounting",
                "datasets": list(DATASETS),
                "official_test_split_opened": False,
                "split": "chronological timestamp-group 70/15/15 within official training events only",
                "selection": "validation-A full-catalogue midrank MRR; final inner confirmation only after selection",
                "primary_candidate_assumption": "all destinations observed anywhere in the official training partition are known candidates",
                "candidate_availability_sensitivity": "also quantify strict historical availability, requiring destination identity to have appeared before the query timestamp",
                "candidate_metrics": "full-catalogue MRR, Hits@1/5/10, repeat, first-time and cold-start strata; midrank ties",
                "closed_objective_candidates": [
                    "balanced-listwise objective: closed after prior non-promotion",
                    "sigmoid soft reciprocal-rank: closed after failed predeclared Phase 3 validation-A gate",
                ],
                "preserve_phase3_three_seed_matrix": True,
                "do_not_run_five_seed_expansion": True,
                "model_selection_protocol": "validation-A only; no repeated confirmation tuning",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a saved artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def boundary(times: np.ndarray, desired: int) -> int:
    """Move an event-count split to the end of its timestamp group."""
    cut = min(max(int(desired), 1), len(times) - 1)
    while cut < len(times) and times[cut - 1] == times[cut]:
        cut += 1
    if cut == len(times):
        while cut > 1 and times[cut - 1] == times[cut - 2]:
            cut -= 1
    return cut


def load_official_training(dataset: str) -> dict[str, Any]:
    """Load only the official training stream through the established train-only harness.

    The CRAFT loader's official validation and test objects are replaced with empty objects
    before a learner or Phase 4 adapter can receive them.  Only ``train_data`` is retained.
    """
    if dataset not in DATASETS:
        raise ValueError(dataset)
    import score_craft_backend as score

    args = score.build_args(dataset, "CRAFT", 0, 0, ["--val_select_frac", "0.5"])
    cwd = score._in_craft_root()
    try:
        import utils.DataLoader as data_loader

        original_loader = data_loader.get_link_prediction_data

        def train_only_loader(*loader_args: Any, **loader_kwargs: Any):
            result = original_loader(*loader_args, **loader_kwargs)
            node_feat, edge_feat, _full, train, _val, _test, *tail = result
            empty = SimpleNamespace(
                src_node_ids=np.empty(0, dtype=np.int64),
                dst_node_ids=np.empty(0, dtype=np.int64),
                node_interact_times=np.empty(0, dtype=np.float64),
                edge_ids=np.empty(0, dtype=np.int64),
                labels=np.empty(0, dtype=np.float32),
            )
            # Discard the original val/test objects, including any combined val-test helper.
            return node_feat, edge_feat, train, train, empty, empty, None, None, empty

        data_loader.get_link_prediction_data = train_only_loader
        try:
            node_feat, edge_feat, _full, train, _val, _test, *_ = (
                data_loader.get_link_prediction_data(
                    dataset_name=dataset,
                    dataset_path=args.dataset_path,
                    use_edge_feat=args.use_edge_feat,
                    use_node_feat=args.use_node_feat,
                    logger=logging.getLogger("phase4"),
                )
            )
        finally:
            data_loader.get_link_prediction_data = original_loader
    finally:
        os.chdir(cwd)

    src = np.asarray(train.src_node_ids, dtype=np.int64)
    dst = np.asarray(train.dst_node_ids, dtype=np.int64)
    ts = np.asarray(train.node_interact_times, dtype=np.float64)
    edge_ids = np.asarray(train.edge_ids, dtype=np.int64)
    if not (len(src) == len(dst) == len(ts) == len(edge_ids)):
        raise RuntimeError("official training arrays have inconsistent lengths")
    if np.any(np.diff(ts) < 0):
        raise RuntimeError("official training events are not chronological")

    fit_end = boundary(ts, int(0.70 * len(ts)))
    validation_start = fit_end
    validation_end = boundary(ts[fit_end:], int(0.50 * (len(ts) - fit_end))) + fit_end
    cat_fit = np.unique(dst[:fit_end])
    cat_known = np.unique(dst)
    stream_hash = hashlib.sha256(
        b"".join(np.ascontiguousarray(a).tobytes() for a in (src, dst, ts, edge_ids))
    ).hexdigest()
    return {
        "dataset": dataset,
        "src": src,
        "dst": dst,
        "ts": ts,
        "edge_ids": edge_ids,
        "node_feat": np.asarray(node_feat),
        "edge_feat": np.asarray(edge_feat),
        "fit_end": fit_end,
        "selection_end": validation_end,
        "fit_slice": slice(0, fit_end),
        "selection_slice": slice(validation_start, validation_end),
        "confirmation_slice": slice(validation_end, len(src)),
        "cat_fit": cat_fit,
        "cat_known": cat_known,
        "stream_sha256": stream_hash,
        "official_validation_test_exposed": False,
        "split": "inner 70/15/15 timestamp-group chronological split of official training only",
    }


def midrank_rr(pos: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Midrank reciprocal rank, $1/(1+\#(s_j>s_+)+\#(s_j=s_+)/2)$."""
    x = np.asarray(candidates)
    p = np.asarray(pos).reshape(-1, 1)
    greater = (x > p).sum(axis=1)
    equal = (x == p).sum(axis=1) - 1
    return 1.0 / (1.0 + greater + 0.5 * equal)


def query_strata(data: dict[str, Any], sl: slice) -> dict[str, np.ndarray]:
    """Label repeat, all first-time pairs, and unseen-destination cold starts causally."""
    src, dst, ts = data["src"], data["dst"], data["ts"]
    start, stop = sl.start or 0, sl.stop or len(src)
    repeat = np.zeros(stop - start, dtype=bool)
    cold = np.zeros(stop - start, dtype=bool)
    seen_pairs: set[tuple[int, int]] = set()
    seen_destinations: set[int] = set()
    i = 0
    while i < stop:
        j = i + 1
        while j < stop and ts[j] == ts[i]:
            j += 1
        if j > start:
            a, b = max(i, start), min(j, stop)
            for q in range(a, b):
                repeat[q - start] = (int(src[q]), int(dst[q])) in seen_pairs
                cold[q - start] = int(dst[q]) not in seen_destinations
        seen_pairs.update((int(src[q]), int(dst[q])) for q in range(i, j))
        seen_destinations.update(int(dst[q]) for q in range(i, j))
        i = j
    return {"repeat": repeat, "first_time": ~repeat, "cold_start": cold}


def _trace_path(run_dir: Path) -> Path:
    return run_dir / "prediction_trace.csv"


def save_trace(
    path: Path,
    data: dict[str, Any],
    method: str,
    seed: int,
    rr: np.ndarray,
    sl: slice,
    candidate_count: int,
    candidate_hash: str,
    strata: dict[str, np.ndarray],
) -> None:
    """Write candidate-identity-bearing prediction rows for paired evaluation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    src, dst, ts, edge_ids = (data[k] for k in ("src", "dst", "ts", "edge_ids"))
    indices = np.arange(sl.start, sl.stop)
    rank = np.divide(1.0, rr, out=np.full(len(rr), np.inf), where=rr > 0)
    fields = (
        "dataset",
        "method",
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
        "hits_at_1",
        "hits_at_5",
        "hits_at_10",
    )
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for i, q in enumerate(indices):
            writer.writerow(
                {
                    "dataset": data["dataset"],
                    "method": method,
                    "seed": seed,
                    "split": "inner_confirmation_70_15_15",
                    "query_id": f"{data['dataset']}:official_train_event:{q}",
                    "event_id": int(edge_ids[q]),
                    "timestamp": repr(float(ts[q])),
                    "source": int(src[q]),
                    "true_destination": int(dst[q]),
                    "rank": repr(float(rank[i])),
                    "reciprocal_rank": repr(float(rr[i])),
                    "candidate_count": candidate_count,
                    "candidate_set_sha256": candidate_hash,
                    "repeat": int(strata["repeat"][i]),
                    "first_time": int(strata["first_time"][i]),
                    "cold_start": int(strata["cold_start"][i]),
                    "hits_at_1": int(rank[i] <= 1),
                    "hits_at_5": int(rank[i] <= 5),
                    "hits_at_10": int(rank[i] <= 10),
                }
            )


def candidate_availability_audit(data: dict[str, Any]) -> dict[str, Any]:
    """Quantify future destination identities in the known-catalogue evaluation set."""
    src, dst, ts = data["src"], data["dst"], data["ts"]
    first_seen: dict[int, float] = {}
    for v, t in zip(dst, ts, strict=True):
        first_seen.setdefault(int(v), float(t))
    cats = data["cat_known"]
    vals = np.fromiter((first_seen[int(v)] for v in cats), dtype=np.float64)
    confirmation = data["confirmation_slice"]
    lo, hi = confirmation.start, confirmation.stop
    qts = ts[lo:hi]
    starts = np.r_[0, np.flatnonzero(qts[1:] != qts[:-1]) + 1]
    ends = np.r_[starts[1:], len(qts)]
    unavailable = np.empty(len(qts), dtype=np.int64)
    available = np.empty(len(qts), dtype=np.int64)
    for a, b in zip(starts, ends, strict=True):
        # Strict historical availability excludes destination identities first appearing
        # at this timestamp, since every row at a tie is scored before reveal.
        n_available = int(np.sum(vals < qts[a]))
        available[a:b] = n_available
        unavailable[a:b] = len(cats) - n_available
    positive_available = np.fromiter(
        (first_seen[int(v)] < float(t) for v, t in zip(dst[lo:hi], qts, strict=True)),
        dtype=bool,
    )
    return {
        "dataset": data["dataset"],
        "known_catalogue_size": int(len(cats)),
        "strict_historical_candidate_count_mean": float(available.mean()),
        "strict_historical_candidate_count_min": int(available.min()),
        "known_catalogue_future_ids_mean": float(unavailable.mean()),
        "known_catalogue_future_share_mean": float(np.mean(unavailable / len(cats))),
        "known_catalogue_future_share_max": float(np.max(unavailable / len(cats))),
        "confirmation_queries": int(len(qts)),
        "positive_in_strict_historical_pool_share": float(positive_available.mean()),
        "known_catalogue_assumption": "all official-training destination identities are known from the start",
        "strict_historical_assumption": "candidate identity is available only after its first destination event at an earlier timestamp",
        "source_event_count": int(len(src)),
        "official_validation_test_exposed": False,
    }


def _evaluate_stream_scores(
    model: Any,
    data: dict[str, Any],
    sl: slice,
    candidates: np.ndarray,
    *,
    reveal: bool,
) -> np.ndarray:
    """Score full-catalogue queries by timestamp, then reveal each timestamp as a unit."""
    src, dst, ts = data["src"], data["dst"], data["ts"]
    lo, hi = sl.start, sl.stop
    out = np.empty(hi - lo, dtype=np.float64)
    local = 0
    while lo < hi:
        end = lo + 1
        while end < hi and ts[end] == ts[lo]:
            end += 1
        s = src[lo:end]
        y = dst[lo:end]
        t = ts[lo:end]
        cc = np.broadcast_to(candidates, (end - lo, len(candidates)))
        scores = model.score(s, cc)
        pos_idx = np.searchsorted(candidates, y)
        if np.any(candidates[pos_idx] != y):
            raise ValueError("positive destination missing from full known catalogue")
        out[local : local + len(s)] = midrank_rr(scores[np.arange(len(s)), pos_idx], scores)
        if reveal:
            model.update(s, y, t)
        lo, local = end, local + len(s)
    return out


def run_rule_baseline(dataset: str, method: str, seed: int = 0) -> dict[str, Any]:
    """Run one deterministic rule baseline with the matched inner full-catalogue protocol."""
    if method not in ("LocalGlobal", "EdgeBank"):
        raise ValueError(method)
    from gdb.models.recency_baselines import BoundedEdgeBank, LocalGlobalRecency

    data = load_official_training(dataset)
    candidates = data["cat_known"]
    candidate_hash = hashlib.sha256(np.ascontiguousarray(candidates).tobytes()).hexdigest()
    model: Any
    edge_capacity = None
    if method == "LocalGlobal":
        model = LocalGlobalRecency(len(data["src"]))
    else:
        edge_capacity = max(1, int(0.05 * data["fit_end"]))
        model = BoundedEdgeBank(edge_capacity)
    wall_start = time.perf_counter()
    fit = data["fit_slice"]
    fit_start = time.perf_counter()
    model.update(data["src"][fit], data["dst"][fit], data["ts"][fit])
    fit_state_seconds = time.perf_counter() - fit_start
    entries_after_fit = len(getattr(model, "pairs", ()))
    selection_start = time.perf_counter()
    selection = _evaluate_stream_scores(
        model, data, data["selection_slice"], candidates, reveal=True
    )
    selection_seconds = time.perf_counter() - selection_start
    confirmation_start = time.perf_counter()
    confirmation = _evaluate_stream_scores(
        model, data, data["confirmation_slice"], candidates, reveal=True
    )
    confirmation_seconds = time.perf_counter() - confirmation_start
    run_id = f"{dataset}_{method.lower()}_s{seed}_{int(time.time())}"
    run_dir = RAW / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    masks = query_strata(data, data["confirmation_slice"])
    trace_path = _trace_path(run_dir)
    save_trace(
        trace_path,
        data,
        method,
        seed,
        confirmation,
        data["confirmation_slice"],
        len(candidates),
        candidate_hash,
        masks,
    )
    repeat = masks["repeat"]
    first = masks["first_time"] | masks["cold_start"]
    metrics = {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "protocol": data["split"],
        "fit_events": data["fit_end"],
        "selection_events": int(data["selection_slice"].stop - data["selection_slice"].start),
        "confirmation_events": len(confirmation),
        "candidate_count": len(candidates),
        "candidate_set_sha256": candidate_hash,
        "selection_mrr": float(selection.mean()),
        "confirmation_mrr": float(confirmation.mean()),
        "hits_at_1": float(np.mean(1.0 / confirmation <= 1)),
        "hits_at_5": float(np.mean(1.0 / confirmation <= 5)),
        "hits_at_10": float(np.mean(1.0 / confirmation <= 10)),
        "repeat_mrr": float(confirmation[repeat].mean()) if repeat.any() else None,
        "first_time_mrr": float(confirmation[first].mean()) if first.any() else None,
        "cold_start_mrr": float(confirmation[masks["cold_start"]].mean())
        if masks["cold_start"].any()
        else None,
        "parameter_count": 0,
        "edge_memory_capacity": edge_capacity,
        "edge_memory_entries_after_fit": entries_after_fit,
        "train_seconds": 0.0,
        "fit_state_seconds": fit_state_seconds,
        "selection_seconds": selection_seconds,
        "inference_seconds": confirmation_seconds,
        "wall_seconds": time.perf_counter() - wall_start,
        "trace": trace_path.name,
        "trace_sha256": sha256_file(trace_path),
        "stream_sha256": data["stream_sha256"],
        "official_validation_test_exposed": False,
        "availability": candidate_availability_audit(data),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def run_trace(dataset: str, seed: int = 0) -> dict[str, Any]:
    """Run TRACE h1-link on the fixed known catalogue and inner timestamp split."""
    trace_path = Path(r"D:\R\external\trace-tgb\candidates\h1-link\cand.py")
    spec = importlib.util.spec_from_file_location("phase4_trace_h1", trace_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load TRACE module at {trace_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    data = load_official_training(dataset)
    candidates = data["cat_known"]
    candidate_hash = hashlib.sha256(np.ascontiguousarray(candidates).tobytes()).hexdigest()
    # Map actual item IDs to the dense candidate positions expected by h1-link.  This keeps
    # the candidate universe exact even when the official-training IDs contain gaps.
    dst_index = np.searchsorted(candidates, data["dst"])
    if not np.all(candidates[dst_index] == data["dst"]):
        raise ValueError("destination absent from the official-training catalogue")
    source_ids = np.unique(data["src"])
    src_index = np.searchsorted(source_ids, data["src"])
    local_candidates = np.arange(len(candidates), dtype=np.int64)
    # H1Link.score expects raw item IDs at least ``d0`` and subtracts ``d0``
    # internally.  Keep the output-column order aligned with the local catalogue
    # while passing the upstream scorer the corresponding offset item IDs.
    candidate_score_ids = local_candidates + len(source_ids)
    # h1-link uses min_dst both as the item offset and as a lower bound on source-state
    # allocation.  Offset local item IDs by the complete source vocabulary to size state
    # for sources first observed after the fit prefix.
    meta = {
        "min_dst": len(source_ids),
        "max_dst": len(source_ids) + len(candidates) - 1,
        "name": dataset,
    }
    # The upstream h1-link implementation uses a dense source-by-destination state.
    n_src = len(source_ids)
    if n_src * len(candidates) > 60_000_000:
        raise MemoryError("TRACE dense source-destination state exceeds its upstream guard")
    wall_start = time.perf_counter()
    learner = module.H1Link(meta, seed=seed)
    fit = data["fit_slice"]
    fit_start = time.perf_counter()
    learner.fit(
        {
            "src": src_index[fit],
            "dst": dst_index[fit] + len(source_ids),
            "t": data["ts"][fit],
            "w": np.ones(data["fit_end"], dtype=np.float32),
        },
        meta,
    )
    fit_seconds = time.perf_counter() - fit_start

    def score_range(sl: slice) -> np.ndarray:
        lo, hi = sl.start, sl.stop
        rr = np.empty(hi - lo, dtype=np.float64)
        local = 0
        while lo < hi:
            end = lo + 1
            while end < hi and data["ts"][end] == data["ts"][lo]:
                end += 1
            s = src_index[lo:end]
            y = data["dst"][lo:end]
            t = data["ts"][lo:end]
            c = np.broadcast_to(candidate_score_ids, (end - lo, len(candidate_score_ids)))
            scores = learner.score(s, t, c)
            pos_idx = dst_index[lo:end]
            rr[local : local + len(s)] = midrank_rr(scores[np.arange(len(s)), pos_idx], scores)
            learner.update(s, dst_index[lo:end] + len(source_ids), t, None)
            lo, local = end, local + len(s)
        return rr

    selection_start = time.perf_counter()
    selection = score_range(data["selection_slice"])
    selection_seconds = time.perf_counter() - selection_start
    confirmation_start = time.perf_counter()
    confirmation = score_range(data["confirmation_slice"])
    confirmation_seconds = time.perf_counter() - confirmation_start
    run_dir = RAW / f"{dataset}_trace_s{seed}_{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=False)
    masks = query_strata(data, data["confirmation_slice"])
    trace_file = _trace_path(run_dir)
    save_trace(
        trace_file,
        data,
        "TRACE",
        seed,
        confirmation,
        data["confirmation_slice"],
        len(candidates),
        candidate_hash,
        masks,
    )
    repeat = masks["repeat"]
    first = masks["first_time"] | masks["cold_start"]
    metrics = {
        "dataset": dataset,
        "method": "TRACE",
        "seed": seed,
        "protocol": data["split"],
        "fit_events": data["fit_end"],
        "selection_events": len(selection),
        "confirmation_events": len(confirmation),
        "candidate_count": len(candidates),
        "candidate_set_sha256": candidate_hash,
        "candidate_id_offset": int(len(source_ids)),
        "adapter_code_sha256": sha256_file(Path(__file__)),
        "selection_mrr": float(selection.mean()),
        "confirmation_mrr": float(confirmation.mean()),
        "hits_at_1": float(np.mean(1.0 / confirmation <= 1)),
        "hits_at_5": float(np.mean(1.0 / confirmation <= 5)),
        "hits_at_10": float(np.mean(1.0 / confirmation <= 10)),
        "repeat_mrr": float(confirmation[repeat].mean()) if repeat.any() else None,
        "first_time_mrr": float(confirmation[first].mean()) if first.any() else None,
        "cold_start_mrr": float(confirmation[masks["cold_start"]].mean())
        if masks["cold_start"].any()
        else None,
        "parameter_count": int(len(learner.w)),
        "fit_queries": learner.n_train_rows // len(candidates),
        "fit_loss": learner.fit_loss,
        "train_seconds": fit_seconds,
        "selection_seconds": selection_seconds,
        "inference_seconds": confirmation_seconds,
        "wall_seconds": time.perf_counter() - wall_start,
        "trace": trace_file.name,
        "trace_sha256": sha256_file(trace_file),
        "stream_sha256": data["stream_sha256"],
        "feature_code_sha256": sha256_file(trace_path),
        "official_validation_test_exposed": False,
        "availability": candidate_availability_audit(data),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.save(run_dir / "confirmation_rr.npy", confirmation)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("rule", "trace", "audit-availability"), required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--method", choices=("LocalGlobal", "EdgeBank"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    write_manifest()
    if args.action == "rule":
        if not args.method:
            parser.error("--method is required for --action rule")
        result = run_rule_baseline(args.dataset, args.method, args.seed)
    elif args.action == "trace":
        result = run_trace(args.dataset, args.seed)
    else:
        data = load_official_training(args.dataset)
        result = candidate_availability_audit(data)
        target = OUT / "candidate_availability.csv"
        exists = target.exists()
        with target.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(result))
            if not exists:
                writer.writeheader()
            writer.writerow(result)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

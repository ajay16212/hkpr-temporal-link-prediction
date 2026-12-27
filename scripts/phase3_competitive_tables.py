"""Generate Phase 3 matched tables from saved CSV and run-result artifacts."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3_competitive"
PHASE2 = ROOT / "results" / "phase2_baselines"
RAW = OUT / "runs"
HIST = ROOT / "results" / "pnfi" / "craft_baseline"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    for row in rows[1:]:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def truth(value: Any) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def phase3_run_rows() -> list[dict[str, Any]]:
    mode_names = {
        "edgebank": "EdgeBank",
        "full_listwise": "A1",
        "single": "original_BPR",
        "soft_reciprocal_rank": "softRR",
        "selfadv": "SADV16",
        "balanced_listwise": "Balanced-A1",
    }
    paths = sorted(RAW.glob("*/metrics.json"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    reports_by_id = {str(report["run_id"]): report for report in reports}
    source_run_id: dict[str, str] = {}
    resumed_by: dict[str, str] = {}
    for report in reports:
        source = str(report.get("resume_source") or "").replace("\\", "/")
        parts = [part for part in source.split("/") if part]
        if len(parts) >= 2:
            run_id = str(report["run_id"])
            parent_id = parts[-2]
            source_run_id[run_id] = parent_id
            resumed_by[parent_id] = run_id

    ledger_wall_by_id: dict[str, float] = {}
    ledger_path = OUT / "gpu" / "gpu_accounting.jsonl"
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("campaign") == "phase3_competitive_2026-12-16":
                ledger_wall_by_id[str(entry["run_id"])] = float(entry.get("wall_s", 0.0))

    def cumulative_wall(run_id: str, seen: set[str] | None = None) -> float:
        seen = set() if seen is None else seen
        if run_id in seen:
            raise ValueError(f"cyclic resume lineage at run {run_id}")
        report = reports_by_id.get(run_id)
        current = ledger_wall_by_id.get(
            run_id,
            float(report["training"]["run_wall_seconds"]) if report else 0.0,
        )
        parent_id = source_run_id.get(run_id)
        if parent_id:
            return current + cumulative_wall(parent_id, seen | {run_id})
        return current

    rows = []
    for path, r in zip(paths, reports, strict=True):
        tr = r["training"]
        st = r["strata"]
        new, cold = st.get("new_known", {}), st.get("cold", {})
        first_n = int(new.get("n") or 0) + int(cold.get("n") or 0)
        first_rr = int(new.get("n") or 0) * float(new.get("mrr") or 0.0)
        first_rr += int(cold.get("n") or 0) * float(cold.get("mrr") or 0.0)
        objective = mode_names[r["mode"]]
        model_name = (
            "EdgeBank" if r["architecture"] == "EdgeBank" else f"{r['architecture']}+{objective}"
        )
        rows.append(
            {
                "dataset": r["dataset"],
                "model": model_name,
                "architecture": r["architecture"],
                "objective": objective,
                "seed": int(r["seed"]),
                "protocol": "inner_70_15_15_full_catalogue",
                "confirmation_queries": int(r["confirmation_events"]),
                "evaluation_candidates": int(r["evaluation_candidates"]),
                "mrr": float(r["confirmation_mrr"]),
                "hits_at_1": float(r["hits_at_1"]),
                "hits_at_5": float(r["hits_at_5"]),
                "hits_at_10": float(r["hits_at_10"]),
                "repeat_mrr": st.get("repeat", {}).get("mrr"),
                "new_known_mrr": new.get("mrr"),
                "cold_mrr": cold.get("mrr"),
                "first_time_mrr": first_rr / first_n if first_n else None,
                "parameters": int(tr["parameters"]),
                "train_seconds": float(tr["train_seconds"]),
                "inference_seconds": float(tr["confirmation_eval_seconds"]),
                "run_wall_seconds": cumulative_wall(str(r["run_id"])),
                "session_wall_seconds": float(tr["run_wall_seconds"]),
                "peak_vram_mib": float(tr["peak_vram_mib"]),
                "epochs": int(tr["epochs"]),
                "converged": bool(r["convergence"]["converged"]),
                "stopped_by": r["convergence"]["stopped_by"],
                "run_id": r["run_id"],
                "resume_source": r.get("resume_source"),
                "resume_source_run_id": source_run_id.get(str(r["run_id"])),
                "resumed_by_run_id": resumed_by.get(str(r["run_id"])),
                "source": str(path.relative_to(ROOT)).replace("\\", "/"),
                "prediction_trace": r.get("prediction_trace", {}).get("path", ""),
            }
        )
    return rows


def normalize_prediction_traces() -> list[dict[str, Any]]:
    """Make first_time inclusive of new-known and cold-start while preserving new_known."""
    index = []
    metrics_paths = sorted(RAW.glob("*/metrics.json"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in metrics_paths]
    resumed_by = {}
    for report in reports:
        source = str(report.get("resume_source") or "").replace("\\", "/")
        parts = [part for part in source.split("/") if part]
        if len(parts) >= 2:
            resumed_by[parts[-2]] = report["run_id"]
    for metrics_path, report in zip(metrics_paths, reports, strict=True):
        trace_meta = report.get("prediction_trace")
        if not trace_meta:
            continue
        trace_path = metrics_path.parent / trace_meta["path"]
        temp_path = trace_path.with_suffix(".csv.tmp")
        normalize = False
        with trace_path.open(newline="", encoding="utf-8") as src:
            reader = csv.DictReader(src)
            fields = list(reader.fieldnames or [])
            if "new_known" not in fields:
                normalize = True
                fields.append("new_known")
                with temp_path.open("w", newline="", encoding="utf-8") as dst:
                    writer = csv.DictWriter(dst, fieldnames=fields)
                    writer.writeheader()
                    for row in reader:
                        row["new_known"] = row.get("first_time", "0")
                        row["first_time"] = str(int(row.get("repeat", "0") != "1"))
                        writer.writerow(row)
        if normalize:
            os.replace(temp_path, trace_path)
        index.append(
            {
                "dataset": report["dataset"],
                "method": report["architecture"],
                "objective": report["objective"],
                "seed": report["seed"],
                "run_id": report["run_id"],
                "converged": report["convergence"]["converged"],
                "stopped_by": report["convergence"]["stopped_by"],
                "resume_source": report.get("resume_source"),
                "resumed_by_run_id": resumed_by.get(report["run_id"]),
                "trace_path": str(trace_path.relative_to(ROOT)).replace("\\", "/"),
                "queries": trace_meta["queries"],
                "candidate_count": trace_meta["candidate_count"],
                "candidate_set_sha256": trace_meta["candidate_set_sha256"],
                "first_time_definition": "not repeat; includes new-known and cold-start",
                "cold_start_definition": "destination has no strictly historical interaction before the query timestamp",
            }
        )
    return index


def consolidate() -> list[dict[str, Any]]:
    old = read_csv(PHASE2 / "matched_inner_runs.csv")
    rows: list[dict[str, Any]] = []
    for row in old:
        converted: dict[str, Any] = dict(row)
        for key in (
            "seed",
            "confirmation_queries",
            "evaluation_candidates",
            "mrr",
            "hits_at_1",
            "hits_at_5",
            "hits_at_10",
            "parameters",
            "train_seconds",
            "inference_seconds",
            "run_wall_seconds",
            "peak_vram_mib",
            "epochs",
        ):
            if converted.get(key, "") not in (None, ""):
                converted[key] = (
                    float(converted[key])
                    if key
                    in {
                        "mrr",
                        "hits_at_1",
                        "hits_at_5",
                        "hits_at_10",
                        "train_seconds",
                        "inference_seconds",
                        "run_wall_seconds",
                        "peak_vram_mib",
                    }
                    else int(float(converted[key]))
                )
        converted["converged"] = truth(converted.get("converged"))
        rows.append(converted)
    rows.extend(phase3_run_rows())
    unique: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in rows:
        key = (str(row["dataset"]), str(row["model"]), int(row["seed"]))
        if key in unique and unique[key].get("source") != row.get("source"):
            if not str(row.get("source", "")).startswith("results/phase3_competitive/"):
                raise ValueError(
                    f"duplicate run key {key}: {unique[key].get('source')} and {row.get('source')}"
                )
        unique[key] = row
    return sorted(
        unique.values(), key=lambda r: (str(r["dataset"]), str(r["model"]), int(r["seed"]))
    )


def summaries(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["dataset"]), str(row["model"])), []).append(row)
    metrics = (
        "mrr",
        "hits_at_1",
        "hits_at_5",
        "hits_at_10",
        "repeat_mrr",
        "first_time_mrr",
        "parameters",
        "train_seconds",
        "inference_seconds",
        "run_wall_seconds",
        "peak_vram_mib",
    )
    summary_rows = []
    for (dataset, model), run_rows in sorted(groups.items()):
        converged = [r for r in run_rows if truth(r.get("converged"))]
        s: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "observed_seeds": ";".join(
                str(r["seed"]) for r in sorted(run_rows, key=lambda x: int(x["seed"]))
            ),
            "converged_seeds": ";".join(
                str(r["seed"]) for r in sorted(converged, key=lambda x: int(x["seed"]))
            ),
            "n_runs": len(run_rows),
            "n_converged": len(converged),
            "n_confirmation_queries": run_rows[0]["confirmation_queries"],
            "evaluation_candidates": run_rows[0]["evaluation_candidates"],
            "protocol": "inner 70/15/15; train-prefix destination candidates; full official-training destination catalogue at confirmation",
        }
        for metric in metrics:
            values = [float(r[metric]) for r in converged if r.get(metric) not in (None, "")]
            s[f"{metric}_mean"] = statistics.mean(values) if values else None
            s[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else None
            s[f"{metric}_n"] = len(values)
        summary_rows.append(s)
    ranked_rows = []
    for dataset in sorted({r["dataset"] for r in summary_rows}):
        eligible = [r for r in summary_rows if r["dataset"] == dataset and r["n_converged"] > 0]
        eligible.sort(key=lambda r: float(r["mrr_mean"]), reverse=True)
        for rank, row in enumerate(eligible, 1):
            ranked_rows.append(
                {
                    "dataset": dataset,
                    "rank_by_observed_mrr": rank,
                    "model": row["model"],
                    "converged_seeds": row["converged_seeds"],
                    "n_converged": row["n_converged"],
                    "mrr_mean": row["mrr_mean"],
                    "mrr_sd": row["mrr_sd"],
                    "hits_at_1_mean": row["hits_at_1_mean"],
                    "hits_at_5_mean": row["hits_at_5_mean"],
                    "hits_at_10_mean": row["hits_at_10_mean"],
                    "repeat_mrr_mean": row["repeat_mrr_mean"],
                    "repeat_mrr_sd": row["repeat_mrr_sd"],
                    "repeat_mrr_n": row["repeat_mrr_n"],
                    "first_time_mrr_mean": row["first_time_mrr_mean"],
                    "first_time_mrr_sd": row["first_time_mrr_sd"],
                    "first_time_mrr_n": row["first_time_mrr_n"],
                    "parameters_mean": row["parameters_mean"],
                    "train_seconds_mean": row["train_seconds_mean"],
                    "train_seconds_n": row["train_seconds_n"],
                    "inference_seconds_mean": row["inference_seconds_mean"],
                    "inference_seconds_n": row["inference_seconds_n"],
                    "peak_vram_mib_mean": row["peak_vram_mib_mean"],
                    "ranking_note": "descriptive; seed coverage may differ",
                }
            )
    return summary_rows, ranked_rows


def paired_rows(
    rows: list[dict[str, Any]], left: str, right: str, label: str
) -> list[dict[str, Any]]:
    by_key = {(r["dataset"], r["model"], int(r["seed"])): r for r in rows}
    output = []
    for dataset in ("uci", "mooc", "wikipedia", "reddit"):
        seeds = sorted(
            seed
            for ds, model, seed in by_key
            if ds == dataset
            and model == left
            and (dataset, right, seed) in by_key
            and truth(by_key[(dataset, left, seed)].get("converged"))
            and truth(by_key[(dataset, right, seed)].get("converged"))
        )
        deltas = [
            float(by_key[(dataset, right, seed)]["mrr"])
            - float(by_key[(dataset, left, seed)]["mrr"])
            for seed in seeds
        ]
        output.append(
            {
                "comparison": label,
                "dataset": dataset,
                "left_model": left,
                "right_model": right,
                "paired_seeds": ";".join(map(str, seeds)),
                "n_pairs": len(seeds),
                "delta_definition": f"{right} minus {left}",
                "mean_delta_mrr": statistics.mean(deltas) if deltas else None,
                "right_model_wins": sum(d > 0 for d in deltas),
                "ties": sum(d == 0 for d in deltas),
                "left_model_wins": sum(d < 0 for d in deltas),
                "per_seed_deltas": ";".join(
                    f"s{s}:{d:.9f}" for s, d in zip(seeds, deltas, strict=True)
                ),
            }
        )
    return output


def objective_screen() -> list[dict[str, Any]]:
    pilot_paths = sorted(RAW.glob("*/metrics.json"))
    pilot = {}
    for path in pilot_paths:
        r = json.loads(path.read_text(encoding="utf-8"))
        if (
            r["mode"] == "soft_reciprocal_rank"
            and r["architecture"] == "CRAFT-R"
            and r["seed"] == 0
        ):
            pilot[r["dataset"]] = r
    a1 = {}
    for path in (ROOT / "results" / "raw" / "matched_baseline_phase").glob("*/metrics.json"):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r["mode"] == "full_listwise" and r["architecture"] == "CRAFT-R" and r["seed"] == 0:
            a1[r["dataset"]] = r
    if not pilot:
        return []
    raw = []
    for dataset, r in sorted(pilot.items()):
        ref = a1.get(dataset)
        delta = float(r["selection_mrr_best"]) - float(ref["selection_mrr_best"]) if ref else None
        raw.append(
            {
                "dataset": dataset,
                "seed": 0,
                "candidate_best_validation_a_mrr": r["selection_mrr_best"],
                "reference_craftr_a1_best_validation_a_mrr": ref["selection_mrr_best"]
                if ref
                else None,
                "delta_validation_a_mrr": delta,
                "candidate_confirmation_mrr": r["confirmation_mrr"],
                "candidate_converged": r["convergence"]["converged"],
                "candidate_run_id": r["run_id"],
            }
        )
    complete = len(raw) == 4 and all(r["delta_validation_a_mrr"] is not None for r in raw)
    mean_delta = (
        statistics.mean(float(r["delta_validation_a_mrr"]) for r in raw) if complete else None
    )
    min_delta = min(float(r["delta_validation_a_mrr"]) for r in raw) if complete else None
    passed = bool(
        complete
        and mean_delta >= 0.003
        and min_delta >= -0.010
        and all(r["candidate_converged"] for r in raw)
    )
    for row in raw:
        row["complete_four_dataset_gate"] = complete
        row["gate_mean_delta_threshold"] = 0.003
        row["gate_worst_dataset_threshold"] = -0.010
        row["gate_mean_delta_validation_a"] = mean_delta
        row["gate_worst_dataset_delta_validation_a"] = min_delta
        row["gate_passed"] = passed
        row["expansion_allowed_by_predeclared_gate"] = passed
        row["novelty_claim"] = "not established; sigmoid soft-rank approximations have prior art"
    return raw


def remaining_run_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """List the missing seed IDs for the project five-seed final matrix."""
    targets = ("CRAFT+A1", "CRAFT+SADV16", "CRAFT-R+A1")
    output = []
    for dataset in ("uci", "mooc", "wikipedia", "reddit"):
        for model in targets:
            done = sorted(
                {
                    int(r["seed"])
                    for r in rows
                    if r["dataset"] == dataset and r["model"] == model and truth(r.get("converged"))
                }
            )
            missing = sorted(set(range(5)) - set(done))
            observed_wall = [
                float(r["run_wall_seconds"])
                for r in rows
                if r["dataset"] == dataset
                and r["model"] == model
                and truth(r.get("converged"))
                and r.get("run_wall_seconds") not in (None, "")
            ]
            mean_wall = statistics.mean(observed_wall) if observed_wall else None
            output.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "converged_seed_ids": ";".join(map(str, done)),
                    "missing_seed_ids_for_five_seed_matrix": ";".join(map(str, missing)),
                    "remaining_run_count": len(missing),
                    "target_seed_count": 5,
                    "observed_mean_run_wall_seconds": mean_wall,
                    "estimated_remaining_gpu_hours": len(missing) * mean_wall / 3600
                    if mean_wall is not None
                    else None,
                }
            )
    return output


def reproducibility_manifest() -> dict[str, Any]:
    """Collect source fingerprints and environment metadata for the saved campaign."""
    source_files = (
        ROOT / "scripts" / "run_phase3_competitive.py",
        ROOT / "scripts" / "run_edgebank_inner.py",
        ROOT / "scripts" / "run_matched_baseline_phase.py",
        ROOT / "scripts" / "phase3_competitive_tables.py",
        ROOT / "scripts" / "nl_train_v2.py",
        ROOT / "scripts" / "nl_train.py",
        ROOT / "scripts" / "nl_fast.py",
        ROOT / "scripts" / "p2_mechaware_adapt.py",
        ROOT / "scripts" / "csx_train.py",
    )
    hashes = {
        str(path.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in source_files
        if path.exists()
    }
    try:
        torch_package = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_package = None
    run_records = []
    for path in sorted(RAW.glob("*/metrics.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        run_records.append(
            {
                "run_id": r["run_id"],
                "dataset": r["dataset"],
                "architecture": r["architecture"],
                "mode": r["mode"],
                "seed": r["seed"],
                "seed_setup": r["seed_setup"],
                "run_signature": r.get("run_signature"),
                "code_sha256": r.get("code_sha256"),
                "prediction_trace": r.get("prediction_trace"),
            }
        )
    return {
        "campaign": "phase3_competitive_2026-12-16",
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_package_version": torch_package,
        "gpu": "NVIDIA RTX 3070, 8 GB; single-GPU serial execution",
        "test_partition_opened": False,
        "source_sha256": hashes,
        "runs": run_records,
    }


def gpu_budget_summary() -> dict[str, Any]:
    ledger = OUT / "gpu" / "gpu_accounting.jsonl"
    entries = (
        [
            json.loads(line)
            for line in ledger.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if ledger.exists()
        else []
    )
    entries = [r for r in entries if r.get("campaign") == "phase3_competitive_2026-12-16"]
    used_s = sum(float(r.get("wall_s", 0.0)) for r in entries)
    by_status: dict[str, float] = {}
    for row in entries:
        by_status[row["status"]] = by_status.get(row["status"], 0.0) + float(row.get("wall_s", 0.0))
    return {
        "campaign": "phase3_competitive_2026-12-16",
        "cap_hours": 12.0,
        "recorded_process_hours": used_s / 3600.0,
        "ledger_remaining_hours": max(0.0, 12.0 - used_s / 3600.0),
        "process_count": len(entries),
        "interrupted_lower_bound_count": sum(
            r.get("status") == "killed_unreleased" for r in entries
        ),
        "by_status_seconds": by_status,
        "source": "results/phase3_competitive/gpu/gpu_accounting.jsonl",
    }


def external_rows() -> list[dict[str, Any]]:
    rows = []
    per_seed = HIST / "per_seed.csv"
    if per_seed.exists():
        for r in read_csv(per_seed):
            if r.get("protocol") != "full_catalogue" or r.get("stratum") != "overall":
                continue
            rows.append(
                {
                    "method": r["variant"],
                    "dataset": r["dataset"],
                    "seed": r["seed"],
                    "metric": "MRR",
                    "value": r["mrr"],
                    "n_queries": r["n"],
                    "candidate_count": r["n_candidates_per_query"],
                    "protocol": "official validation-B full catalogue; differs from inner 70/15/15 split and selection",
                    "source": "results/pnfi/craft_baseline/per_seed.csv",
                    "eligible_for_inner_ranking": False,
                }
            )
    for path in sorted(
        (ROOT / "results" / "pnfi" / "craft_baseline").glob("score_*DyGFormer_s*.json")
    ):
        r = json.loads(path.read_text(encoding="utf-8"))
        full = r.get("protocols", {}).get("full_catalogue", {})
        if not full:
            continue
        rows.append(
            {
                "method": "DyGFormer",
                "dataset": r.get("dataset", "uci"),
                "seed": r.get("seed", ""),
                "metric": "MRR",
                "value": full.get("mrr", {}).get("value"),
                "n_queries": full.get("n") or r.get("n_scored_val_B"),
                "candidate_count": full.get("n_candidates_per_query"),
                "protocol": "official validation-B full catalogue; differs from inner 70/15/15 split and selection",
                "source": str(path.relative_to(ROOT)).replace("\\", "/"),
                "eligible_for_inner_ranking": False,
            }
        )
    for path in sorted((ROOT / "results" / "trace_diag").glob("*_full.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        data = str(r.get("data", ""))
        if not data:
            continue
        rows.append(
            {
                "method": "TRACE",
                "dataset": data,
                "seed": r.get("seed", ""),
                "metric": "MRR",
                "value": r.get("mrr"),
                "n_queries": r.get("n_val"),
                "candidate_count": r.get("n_dst"),
                "protocol": "per-timestamp validation with streaming feedback; separate from static inner full-catalogue split",
                "source": str(path.relative_to(ROOT)).replace("\\", "/"),
                "eligible_for_inner_ranking": False,
            }
        )
    tpnet = ROOT / "results" / "trace_diag" / "tgbl-wiki_tpnet_complement.json"
    if tpnet.exists():
        r = json.loads(tpnet.read_text(encoding="utf-8"))
        for method, key in (("TRACE", "trace_mrr"), ("TPNet", "tpnet_mrr")):
            rows.append(
                {
                    "method": method,
                    "dataset": "tgbl-wiki",
                    "seed": "subset",
                    "metric": "MRR",
                    "value": r.get(key),
                    "n_queries": r.get("n_sample"),
                    "candidate_count": "top-candidate diagnostic subset",
                    "protocol": "shared 5,906-query complement diagnostic; not a benchmark result",
                    "source": "results/trace_diag/tgbl-wiki_tpnet_complement.json",
                    "eligible_for_inner_ranking": False,
                }
            )
    local = (
        ROOT
        / "results"
        / "causal_v1"
        / "stage2"
        / "baselines"
        / "localglobal_official_tgbl-wiki.json"
    )
    if local.exists():
        r = json.loads(local.read_text(encoding="utf-8"))
        rows.append(
            {
                "method": "LocalGlobal",
                "dataset": r.get("Dataset"),
                "seed": "official",
                "metric": "MRR",
                "value": r.get("val", {}).get("TGB MRR"),
                "n_queries": "official validation queries",
                "candidate_count": "TGB sampled negatives",
                "protocol": "official TGB validation sampled-negative protocol",
                "source": str(local.relative_to(ROOT)).replace("\\", "/"),
                "eligible_for_inner_ranking": False,
            }
        )
    step5 = ROOT / "results" / "step5" / "summary.json"
    if step5.exists():
        d = json.loads(step5.read_text(encoding="utf-8"))
        b = (
            d.get("streams", {})
            .get("tgbl-wiki", {})
            .get("budgets", {})
            .get("0.02", {})
            .get("table", {})
            .get("edgebank", {})
            .get("prequential_mrr", {})
        )
        if b:
            rows.append(
                {
                    "method": "EdgeBank",
                    "dataset": "tgbl-wiki drift stream",
                    "seed": "40 stream runs",
                    "metric": "prequential MRR",
                    "value": b.get("mean"),
                    "n_queries": b.get("n"),
                    "candidate_count": "stream protocol",
                    "protocol": "continual drift-stream evaluation at memory budget 0.02; different target and temporal updates",
                    "source": "results/step5/summary.json",
                    "eligible_for_inner_ranking": False,
                }
            )
    return rows


def fmt(mean: Any, sd: Any = None, digits: int = 4) -> str:
    if mean in (None, ""):
        return "n/a"
    value = f"{float(mean):.{digits}f}"
    return f"{value} ± {float(sd):.{digits}f}" if sd not in (None, "") else value


def write_report(
    summary: list[dict[str, Any]],
    rankings: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    screen_rows: list[dict[str, Any]],
    ext_rows: list[dict[str, Any]],
    run_rows: list[dict[str, Any]],
    remaining_rows: list[dict[str, Any]],
) -> None:
    """Render the final human-readable report exclusively from generated records."""
    lines = [
        "# Phase 3 competitive performance and methodological finalization",
        "",
        "Generated by `scripts/make_tables.py --phase3-competitive` from the Phase 2 source CSVs, Phase 3 run metrics, and the separate external-protocol artifacts.",
        "Inner-split entries use the training-only chronological 70/15/15 split, fit-prefix destination candidates for training, and the full official-training destination catalogue for confirmation. The official validation and test partitions were not scored or exposed to the learner.",
        "Mean ± sample SD uses converged runs only; seed counts and all per-run statuses are listed in the CSV files. The dataset rank is descriptive when model seed coverage differs.",
        "",
        "## Matched inner-split ranking",
        "",
        "| Dataset | Rank | Method | Converged seeds | MRR | Hits@1 | Hits@5 | Hits@10 | Repeat MRR | First-time MRR | Parameters | Train s (n) | Inference s (n) | Peak GPU MiB |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rankings:
        lines.append(
            f"| {row['dataset']} | {row['rank_by_observed_mrr']} | {row['model']} | {row['converged_seeds']} | "
            f"{fmt(row['mrr_mean'], row['mrr_sd'])} (n={row['n_converged']}) | "
            f"{fmt(row['hits_at_1_mean'])} | {fmt(row['hits_at_5_mean'])} | {fmt(row['hits_at_10_mean'])} | "
            f"{fmt(row['repeat_mrr_mean'], row['repeat_mrr_sd'])} (n={row['repeat_mrr_n']}) | "
            f"{fmt(row['first_time_mrr_mean'], row['first_time_mrr_sd'])} (n={row['first_time_mrr_n']}) | "
            f"{fmt(row['parameters_mean'], digits=0)} | {fmt(row['train_seconds_mean'], digits=1)} (n={row['train_seconds_n']}) | "
            f"{fmt(row['inference_seconds_mean'], digits=1)} (n={row['inference_seconds_n']}) | {fmt(row['peak_vram_mib_mean'], digits=1)} |"
        )
    lines += [
        "",
        "## Paired CRAFT and CRAFT-R comparison",
        "",
        "Positive delta favors the right-hand method. Only shared converged seeds are paired.",
        "",
        "| Comparison | Dataset | Paired seeds | Pairs | Mean ΔMRR | Wins for right | Wins for left | Per-seed ΔMRR |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in comparisons:
        lines.append(
            f"| {row['comparison']} | {row['dataset']} | {row['paired_seeds']} | {row['n_pairs']} | "
            f"{fmt(row['mean_delta_mrr'])} | {row['right_model_wins']} | {row['left_model_wins']} | {row['per_seed_deltas']} |"
        )
    lines += [
        "",
        "Existing EdgeBank results use continual drift-stream protocols and do not satisfy the shared backbone and memory-budget comparison contract, so they remain separate from the inner rankings.",
        "",
        "## External baseline results kept protocol-separated",
        "",
        "These values describe existing runs and are not ranked against the inner full-catalogue rows. Candidate protocol, split and temporal feedback differ; see `external_protocol_results.csv` for seed-level source entries.",
        "",
        "| Method | Dataset | Protocol | MRR or prequential MRR | Runs |",
        "|---|---|---|---:|---:|",
    ]
    ext_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in ext_rows:
        value = row.get("value")
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        ext_groups.setdefault(
            (str(row["method"]), str(row["dataset"]), str(row["protocol"])), []
        ).append({**row, "numeric_value": numeric})
    for (method, dataset, protocol), group in sorted(ext_groups.items()):
        vals = [r["numeric_value"] for r in group]
        m = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else None
        lines.append(f"| {method} | {dataset} | {protocol} | {fmt(m, sd)} | {len(vals)} |")
    lines += [
        "",
        "## Baseline compatibility audit",
        "",
        "Only the methods above share the exact inner evaluation contract. Methods with official sampled negatives, prequential feedback, top-candidate subsets or injected drift streams are reported for context and cannot be ranked against the custom full-catalogue runs.",
        "",
        "| Method | Existing coverage | Comparison status |",
        "|---|---|---|",
    ]
    inventory = read_csv(OUT / "baseline_inventory.csv")
    for row in inventory:
        if row["method"] in {
            "DyGFormer",
            "GraphMixer",
            "TRACE",
            "TPNet",
            "LocalGlobal",
            "TGN",
            "EdgeBank",
            "CRAFT",
            "CRAFT-R",
            "SADV16",
            "CRAFT+A1",
        }:
            lines.append(f"| {row['method']} | {row['coverage']} | {row['assessment']} |")
    lines += [
        "",
        "## Objective separation and focused screen",
        "",
        "The matched CRAFT-R original-objective rows use CRAFT's single-negative BPR update under the same inner split; compare them with CRAFT-R+A1 in `paired_comparisons.csv` to separate the repeat-count architecture from the listwise objective.",
        "",
        "The screened smooth reciprocal-rank loss uses `r_tilde_i = 1 + sum_{j != +} sigmoid((s_ij - s_i+)/1)` and `L = C * mean_i[1 - 1/r_tilde_i]`, where C is the fit-prefix candidate count. It has the same O(B*C) full-catalogue scoring cost as cross entropy, with an additional O(B*C) sigmoid/reduction. The fixed temperature is 1. The screen gate was predeclared before candidate training and is evaluated on validation-A only; confirmation metrics do not decide expansion.",
        "The sigmoid rank approximation has close prior art in differentiable ranking, including [SmoothI (AAAI 2022)](https://doi.org/10.1609/AAAI.V36I8.20826). The screen is therefore not a claim of mathematical novelty. Its practical hypothesis is that optimizing a smooth reciprocal-rank surrogate improves validation-A MRR over CRAFT-R+A1 by at least 0.003 on average across all four seed-0 datasets, with no dataset below −0.010.",
        "",
    ]
    if screen_rows:
        gate = screen_rows[0]
        lines.append(
            f"Observed gate: {gate['gate_passed']}; mean validation-A change={fmt(gate['gate_mean_delta_validation_a'])}; "
            f"worst dataset change={fmt(gate['gate_worst_dataset_delta_validation_a'])}. "
            "Confirmation results are reported in `objective_screen.csv` but are not used by the gate."
        )
    else:
        lines.append(
            "The four-dataset seed-0 screen is incomplete; no gate outcome is reported yet."
        )
    lines += [
        "",
        "## Convergence, traces and GPU budget",
        "",
        f"Phase 3 has {len(run_rows)} result sessions, with {sum(truth(r.get('converged')) for r in run_rows)} converged sessions. `convergence.csv` records the consolidated final status for each dataset/model/seed; `run_sessions.csv` retains all Phase 3 sessions, including non-converged attempts and resume lineage. Prediction-level traces are saved per run under `results/phase3_competitive/runs/<run_id>/prediction_trace.csv`; `first_time` is the complement of repeat (new-known plus cold-start), and `cold_start` is separately flagged. Each trace includes historical labels, query/event IDs, rank, reciprocal rank, Hits flags, and candidate-set hash.",
    ]
    ledger = OUT / "gpu" / "gpu_accounting.jsonl"
    if ledger.exists():
        entries = [
            json.loads(line)
            for line in ledger.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        campaign = "phase3_competitive_2026-12-16"
        entries = [r for r in entries if r.get("campaign") == campaign]
        used_s = sum(float(r.get("wall_s", 0.0)) for r in entries)
        killed = [r for r in entries if r.get("status") == "killed_unreleased"]
        lower = sum(float(r.get("wall_s", 0.0)) for r in killed)
        lines.append(
            f"The GPU ledger records {used_s / 3600:.3f} / 12.000 process hours ({max(0, 12 - used_s / 3600):.3f} remaining); "
            f"{len(killed)} interrupted run(s) account for {lower / 3600:.3f} lower-bound hours."
        )
    architecture_pairs = [
        r
        for r in comparisons
        if r["comparison"] == "CRAFT architecture effect under A1" and int(r["n_pairs"]) >= 3
    ]
    craftr_wins = sum(float(r["mean_delta_mrr"]) > 0 for r in architecture_pairs)
    if len(architecture_pairs) == 4 and craftr_wins >= 3:
        recommendation = (
            f"Recommend CRAFT-R+A1 as the strongest current matched methodology on {craftr_wins}/4 datasets, "
            "with CRAFT+A1 retained on any dataset where its paired MRR is higher. This is an internal descriptive comparison, not an external state-of-the-art claim."
        )
    elif len(architecture_pairs) == 4:
        recommendation = (
            f"Recommend CRAFT+A1 as the safer cross-dataset choice: CRAFT-R+A1 leads on only {craftr_wins}/4 datasets under three paired seeds. "
            "Use dataset-specific selection only if fixed by validation-A before confirmation."
        )
    else:
        recommendation = "No complete four-dataset, three-pair result is available; treat the leaderboard as provisional and avoid a universal winner claim."
    required_count = sum(int(r["remaining_run_count"]) for r in remaining_rows)
    remaining_hours = sum(float(r["estimated_remaining_gpu_hours"] or 0.0) for r in remaining_rows)
    remaining_detail = [
        f"  - {r['dataset']} {r['model']}: seeds {r['missing_seed_ids_for_five_seed_matrix']}"
        for r in remaining_rows
        if r["missing_seed_ids_for_five_seed_matrix"]
    ]
    if screen_rows and all(r.get("complete_four_dataset_gate") for r in screen_rows):
        screen_next = (
            "3. The predeclared smooth reciprocal-rank screen passed; replicate it on two additional seeds on the qualifying dataset."
            if truth(screen_rows[0].get("gate_passed"))
            else "3. Close the smooth reciprocal-rank candidate: its predeclared four-dataset validation-A gate failed, so do not expand it to more seeds."
        )
    else:
        screen_next = "3. Complete the predeclared four-dataset smooth reciprocal-rank screen before deciding whether to expand it."
    lines += [
        "",
        "## Remaining work before manuscript submission",
        "",
        f"1. Complete the current five-seed matrix: {required_count} converged run cells remain across CRAFT+A1, CRAFT+SADV16 and CRAFT-R+A1. Measured Phase 2/3 mean run wall times imply about {remaining_hours:.2f} GPU-process hours; this is a planning estimate, not a booking. Exact dataset/model/seed IDs and per-row estimates are in `remaining_runs.csv`.",
        *remaining_detail,
        "2. Add GraphMixer and a faithful inner-split DyGFormer adapter, then evaluate only if candidate universes, event windows, temporal information and convergence can be matched. Current DyGFormer, TRACE, TPNet, LocalGlobal, TGN and EdgeBank records do not meet that comparison contract; keep their tables separate. TPNet's local repository has no identified license.",
        screen_next,
        "4. Keep the official test split sealed until protocol and checkpoint selection are locked. Complete a temporal-block paired bootstrap from the saved prediction traces and then perform the final held-out evaluation once.",
        "",
        "## Recommendation",
        "",
        recommendation,
        "The defensible current contribution is the matched evaluation of full-catalogue listwise training and repeat-count representation under temporal drift, with repeat versus first-time performance reported separately. The smooth-rank pilot is a standard surrogate screen, not an originality claim. No state-of-the-art claim is supported because the strongest external baselines are not yet protocol-matched.",
        "",
        "CSV sources: `matched_inner_runs.csv`, `matched_inner_summary.csv`, `dataset_rankings.csv`, `paired_comparisons.csv`, `objective_screen.csv`, `external_protocol_results.csv`, `convergence.csv`, `run_sessions.csv`, and `prediction_trace_index.csv`.",
    ]
    (OUT / "PHASE3_COMPETITIVE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main(*, generate_report: bool = True) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = consolidate()
    summary, rankings = summaries(rows)
    comparisons = paired_rows(rows, "CRAFT+A1", "CRAFT-R+A1", "CRAFT architecture effect under A1")
    comparisons += paired_rows(rows, "CRAFT+SADV16", "CRAFT+A1", "CRAFT+A1 versus CRAFT+SADV16")
    comparisons += paired_rows(
        rows, "CRAFT-R+original_BPR", "CRAFT-R+A1", "CRAFT-R objective effect"
    )
    write_csv(OUT / "matched_inner_runs.csv", rows)
    write_csv(OUT / "matched_inner_summary.csv", summary)
    write_csv(OUT / "dataset_rankings.csv", rankings)
    write_csv(OUT / "paired_comparisons.csv", comparisons)
    inventory = read_csv(PHASE2 / "baseline_inventory.csv")
    current_craftr = [r for r in rows if r["model"] == "CRAFT-R+A1" and truth(r.get("converged"))]
    coverage = "; ".join(
        f"{dataset}: seeds "
        + ",".join(
            str(r["seed"])
            for r in sorted(current_craftr, key=lambda x: int(x["seed"]))
            if r["dataset"] == dataset
        )
        for dataset in ("uci", "mooc", "wikipedia", "reddit")
    )
    for row in inventory:
        if row["method"] == "CRAFT-R":
            row["coverage"] = coverage
            row["assessment"] = (
                "inner CRAFT-R+A1 runs share the exact 70/15/15 protocol with CRAFT+A1; official full-catalogue validation-B records are separate"
            )
    write_csv(OUT / "baseline_inventory.csv", inventory)
    write_csv(
        OUT / "convergence.csv",
        [
            {
                k: r.get(k)
                for k in (
                    "dataset",
                    "model",
                    "seed",
                    "converged",
                    "stopped_by",
                    "epochs",
                    "run_id",
                    "source",
                )
            }
            for r in rows
        ],
    )
    phase3_sessions = phase3_run_rows()
    write_csv(
        OUT / "run_sessions.csv",
        [
            {
                k: r.get(k)
                for k in (
                    "dataset",
                    "model",
                    "seed",
                    "run_id",
                    "converged",
                    "stopped_by",
                    "epochs",
                    "session_wall_seconds",
                    "run_wall_seconds",
                    "resume_source_run_id",
                    "resume_source",
                    "resumed_by_run_id",
                    "source",
                )
            }
            for r in phase3_sessions
        ],
    )
    screen_rows = objective_screen()
    ext_rows = external_rows()
    remaining = remaining_run_rows(rows)
    trace_index = normalize_prediction_traces()
    write_csv(OUT / "objective_screen.csv", screen_rows)
    write_csv(OUT / "external_protocol_results.csv", ext_rows)
    write_csv(OUT / "remaining_runs.csv", remaining)
    write_csv(OUT / "prediction_trace_index.csv", trace_index)
    (OUT / "reproducibility_manifest.json").write_text(
        json.dumps(reproducibility_manifest(), indent=2), encoding="utf-8"
    )
    (OUT / "gpu_budget_summary.json").write_text(
        json.dumps(gpu_budget_summary(), indent=2), encoding="utf-8"
    )
    if generate_report:
        write_report(
            summary, rankings, comparisons, screen_rows, ext_rows, phase3_sessions, remaining
        )
    print(f"Wrote Phase 3 tables to {OUT}")


if __name__ == "__main__":
    main()

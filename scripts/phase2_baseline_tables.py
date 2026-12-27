"""Build CSV-backed tables for the matched performance-finalization phase.

Invoke through ``python scripts/make_tables.py --phase2-baselines``. Inner-split and
historical full-catalogue protocols are written to separate CSVs and Markdown sections.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase2_baselines"
RAW = ROOT / "results" / "raw" / "matched_baseline_phase"
OBJECTIVE = ROOT / "results" / "objective_replication_2026-12-15"
HIST = ROOT / "results" / "pnfi" / "craft_baseline"
GPU_LEDGER = ROOT / "results" / "gpu_matched_baseline_phase" / "gpu_accounting.jsonl"
GPU_CAMPAIGN = "matched_baseline_phase_2026-12-16"
GPU_CAP_HOURS = 8.0


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _number(row: dict[str, str], key: str) -> float | None:
    raw = row.get(key, "")
    if raw in (None, "", "nan", "NaN", "None"):
        return None
    return float(raw)


def _truth(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _objective_per_seed() -> list[dict[str, Any]]:
    metrics = _csv_rows(OBJECTIVE / "objective_replication_metrics.csv")
    strata_rows = _csv_rows(OBJECTIVE / "objective_replication_strata.csv")
    strata: dict[tuple[str, str, str], dict[str, dict[str, str]]] = {}
    for row in strata_rows:
        key = (row["dataset"], row["seed"], row["arm"])
        strata.setdefault(key, {})[row["stratum"]] = row

    out: list[dict[str, Any]] = []
    for row in metrics:
        ds, seed, arm = row["dataset"], row["seed"], row["arm"]
        by_stratum = strata.get((ds, seed, arm), {})
        repeat = by_stratum.get("repeat", {})
        new = by_stratum.get("new_known", {})
        cold = by_stratum.get("cold", {})
        new_n = sum(int(s.get("n", 0) or 0) for s in (new, cold))
        first_rr = sum(int(s.get("n", 0) or 0) * (_number(s, "mrr") or 0.0) for s in (new, cold))
        mode = "A1" if arm == "A1" else "SADV16"
        out.append(
            {
                "dataset": ds,
                "model": "CRAFT+A1" if mode == "A1" else "CRAFT+SADV16",
                "architecture": "CRAFT",
                "objective": mode,
                "seed": int(seed),
                "protocol": "inner_70_15_15_full_catalogue",
                "confirmation_queries": int(row["n"]),
                "evaluation_candidates": int(row["evaluation_candidates"]),
                "mrr": float(row["mrr"]),
                "hits_at_1": float(row["hits_at_1"]),
                "hits_at_5": float(row["hits_at_5"]),
                "hits_at_10": float(row["hits_at_10"]),
                "repeat_mrr": _number(repeat, "mrr"),
                "new_known_mrr": _number(new, "mrr"),
                "cold_mrr": _number(cold, "mrr"),
                "first_time_mrr": first_rr / new_n if new_n else None,
                "parameters": int(row["parameters"]),
                "train_seconds": None,
                "inference_seconds": None,
                "run_wall_seconds": float(row["script_reported_wall_seconds"]),
                "peak_vram_mib": float(row["peak_vram_mib"]),
                "epochs": int(row["epochs"]),
                "converged": _truth(row["converged"]),
                "stopped_by": row["stopped_by"],
                "run_id": "",
                "source": "results/objective_replication_2026-12-15/objective_replication_metrics.csv",
            }
        )
    return out


def _new_per_seed() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in sorted(RAW.glob("*/metrics.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        strata = r["strata"]
        new = strata.get("new_known") or {}
        cold = strata.get("cold") or {}
        new_n = int(new.get("n") or 0) + int(cold.get("n") or 0)
        first_rr = int(new.get("n") or 0) * float(new.get("mrr") or 0) + int(
            cold.get("n") or 0
        ) * float(cold.get("mrr") or 0)
        objective = {
            "full_listwise": "A1",
            "selfadv": "SADV16",
            "balanced_listwise": "Balanced-A1",
        }[r["mode"]]
        protocol_source = r.get("protocol") or r.get("split", "")
        if protocol_source != "inner_70_15_15_full_catalogue" and "70/15/15" not in protocol_source:
            raise ValueError(f"unexpected phase protocol in {path}: {protocol_source!r}")
        train = r["training"]
        out.append(
            {
                "dataset": r["dataset"],
                "model": f"{r['architecture']}+{objective}",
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
                "repeat_mrr": (
                    float(strata["repeat"]["mrr"])
                    if strata.get("repeat", {}).get("mrr") is not None
                    else None
                ),
                "new_known_mrr": (float(new["mrr"]) if new.get("mrr") is not None else None),
                "cold_mrr": (float(cold["mrr"]) if cold.get("mrr") is not None else None),
                "first_time_mrr": first_rr / new_n if new_n else None,
                "parameters": int(train["parameters"]),
                "train_seconds": float(train["train_seconds"]),
                "inference_seconds": float(train["confirmation_eval_seconds"]),
                "run_wall_seconds": float(train["run_wall_seconds"]),
                "peak_vram_mib": float(train["peak_vram_mib"]),
                "epochs": int(train["epochs"]),
                "converged": _truth(r["convergence"]["converged"]),
                "stopped_by": r["convergence"]["stopped_by"],
                "run_id": r["run_id"],
                "source": f"results/raw/matched_baseline_phase/{r['run_id']}/metrics.json",
            }
        )
    return out


def _finalized_per_seed() -> list[dict[str, Any]]:
    """Use completed reruns to replace capped rows while preserving source files."""
    original = _objective_per_seed()
    reruns = _new_per_seed()
    replacement_keys = {
        (row["dataset"], row["model"], row["seed"])
        for row in reruns
        if row["model"] in {"CRAFT+A1", "CRAFT+SADV16"} and row["converged"]
    }
    retained = [
        row
        for row in original
        if (row["dataset"], row["model"], row["seed"]) not in replacement_keys
    ]
    return retained + reruns


def _paired_win_note(per_seed: list[dict[str, Any]]) -> str:
    """Report wins from finalized CRAFT objective rows, paired by seed."""
    values: dict[tuple[str, str, int], float] = {}
    for row in per_seed:
        if row["model"] in {"CRAFT+A1", "CRAFT+SADV16"}:
            values[(row["dataset"], row["model"], row["seed"])] = float(row["mrr"])
    total_wins = total_pairs = 0
    details = []
    for dataset in ("uci", "mooc", "wikipedia", "reddit"):
        seeds = sorted(
            seed
            for ds, model, seed in values
            if ds == dataset and model == "CRAFT+A1" and (dataset, "CRAFT+SADV16", seed) in values
        )
        wins = sum(
            values[(dataset, "CRAFT+A1", seed)] > values[(dataset, "CRAFT+SADV16", seed)]
            for seed in seeds
        )
        total_wins += wins
        total_pairs += len(seeds)
        details.append(f"{dataset} {wins}/{len(seeds)}")
    return (
        f"After these substitutions, CRAFT+A1 won {total_wins}/{total_pairs} paired seeds against "
        f"CRAFT+SADV16 ({'; '.join(details)})."
    )


def _performance_gap_rows(per_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build explicit pairwise and stratum gaps from finalized run records."""
    by_key = {(row["dataset"], row["model"], row["seed"]): row for row in per_seed}
    out = []
    for dataset in ("uci", "mooc", "wikipedia", "reddit"):
        a1 = [row for row in per_seed if row["dataset"] == dataset and row["model"] == "CRAFT+A1"]
        adv = [
            row for row in per_seed if row["dataset"] == dataset and row["model"] == "CRAFT+SADV16"
        ]
        paired = sorted(set(row["seed"] for row in a1) & set(row["seed"] for row in adv))
        deltas = [
            float(by_key[(dataset, "CRAFT+A1", seed)]["mrr"])
            - float(by_key[(dataset, "CRAFT+SADV16", seed)]["mrr"])
            for seed in paired
        ]
        craft_r_rows = [
            row for row in per_seed if row["dataset"] == dataset and row["model"] == "CRAFT-R+A1"
        ]
        craft_r_seeds = {row["seed"] for row in craft_r_rows}
        a1_seeds = {row["seed"] for row in a1}
        craft_r_paired = sorted(craft_r_seeds & a1_seeds)
        a1_craftr_deltas = [
            float(by_key[(dataset, "CRAFT+A1", seed)]["mrr"])
            - float(by_key[(dataset, "CRAFT-R+A1", seed)]["mrr"])
            for seed in craft_r_paired
        ]
        a1_seed0 = by_key.get((dataset, "CRAFT+A1", 0))
        balanced = by_key.get((dataset, "CRAFT+Balanced-A1", 0))
        strata_a1 = [
            row
            for row in a1
            if row.get("repeat_mrr") is not None and row.get("first_time_mrr") is not None
        ]
        repeat_gap = (
            statistics.mean(
                float(row["repeat_mrr"]) - float(row["first_time_mrr"]) for row in strata_a1
            )
            if strata_a1
            else None
        )
        strata_reference = [
            row for row in a1 if row["seed"] != 0 and row.get("first_time_mrr") is not None
        ]
        balanced_first_time_delta = (
            float(balanced["first_time_mrr"])
            - statistics.mean(float(row["first_time_mrr"]) for row in strata_reference)
            if balanced and balanced.get("first_time_mrr") is not None and strata_reference
            else None
        )
        out.append(
            {
                "dataset": dataset,
                "a1_minus_sadv16_mean_mrr": statistics.mean(deltas) if deltas else None,
                "a1_paired_wins": sum(delta > 0 for delta in deltas),
                "n_paired_seeds": len(deltas),
                "a1_minus_craftr_mean_mrr": statistics.mean(a1_craftr_deltas)
                if a1_craftr_deltas
                else None,
                "a1_craftr_paired_wins": sum(delta > 0 for delta in a1_craftr_deltas),
                "a1_craftr_n_paired": len(a1_craftr_deltas),
                "balanced_minus_a1_seed0_mrr": (
                    float(balanced["mrr"]) - float(a1_seed0["mrr"])
                    if balanced and a1_seed0
                    else None
                ),
                "balanced_first_time_minus_a1_seed12_mean": balanced_first_time_delta,
                "a1_repeat_minus_first_time_mean": repeat_gap,
                "balanced_converged": balanced["converged"] if balanced else None,
                "a1_strata_seeds": ";".join(
                    str(row["seed"]) for row in sorted(strata_a1, key=lambda x: x["seed"])
                ),
                "balanced_first_time_reference_seeds": ";".join(
                    str(row["seed"]) for row in sorted(strata_reference, key=lambda x: x["seed"])
                ),
            }
        )
    return out


def _summary(per_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in per_seed:
        if row["protocol"] != "inner_70_15_15_full_catalogue" and "70/15/15" not in row["protocol"]:
            continue
        groups.setdefault((row["dataset"], row["model"]), []).append(row)

    metric_names = (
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
    out = []
    for (dataset, model), rows in sorted(groups.items()):
        strata_rows = [
            row
            for row in rows
            if row.get("repeat_mrr") is not None and row.get("first_time_mrr") is not None
        ]
        summary: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "n_seeds": len(rows),
            "seeds": ";".join(str(row["seed"]) for row in sorted(rows, key=lambda x: x["seed"])),
            "strata_seeds": ";".join(
                str(row["seed"]) for row in sorted(strata_rows, key=lambda x: x["seed"])
            ),
            "confirmation_queries": rows[0]["confirmation_queries"],
            "evaluation_candidates": rows[0]["evaluation_candidates"],
            "converged_runs": sum(bool(row["converged"]) for row in rows),
            "all_converged": all(bool(row["converged"]) for row in rows),
            "protocol": "inner 70/15/15, fit-vocabulary training candidates, full official-training destination catalogue at evaluation",
        }
        for metric in metric_names:
            values = [float(row[metric]) for row in rows if row.get(metric) not in (None, "")]
            summary[f"{metric}_mean"] = statistics.mean(values) if values else None
            summary[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else None
            summary[f"{metric}_n"] = len(values)
        out.append(summary)
    return out


def _historical_full_catalogue() -> list[dict[str, Any]]:
    path = HIST / "per_seed.csv"
    if not path.exists():
        return []
    rows = _csv_rows(path)
    train_matrix = json.loads((HIST / "matrix_train.json").read_text(encoding="utf-8"))["runs"]
    by_run: dict[tuple[str, str, str, str], dict[str, dict[str, str]]] = {}
    for row in rows:
        key = (row["dataset"], row["variant"], row["seed"], row["protocol"])
        by_run.setdefault(key, {})[row["stratum"]] = row
    selected = []
    for row in rows:
        if row.get("protocol") != "full_catalogue" or row.get("stratum") != "overall":
            continue
        dataset, variant, seed = row["dataset"], row["variant"], row["seed"]
        strata = by_run[(dataset, variant, seed, "full_catalogue")]
        train = train_matrix.get(f"{dataset}/{variant}/s{seed}", {})
        rr_path = HIST / f"rr_{dataset}_{variant}_s{seed}_full_catalogue.npy"
        rr = np.load(rr_path, allow_pickle=False)
        if len(rr) != int(row["n"]):
            raise ValueError(
                f"historical RR count mismatch for {dataset}/{variant}/s{seed}: {len(rr)} != {row['n']}"
            )
        first_time_row = strata.get("novel_combined") or strata.get("new_known") or {}
        repeat_row = strata.get("repeat") or {}
        selected.append(
            {
                "dataset": dataset,
                "model": variant,
                "seed": int(seed),
                "mrr": float(row["mrr"]),
                "hits_at_1": float(np.mean(rr >= 1.0)),
                "hits_at_5": float(np.mean(rr >= 0.2)),
                "hits_at_10": float(np.mean(rr >= 0.1)),
                "repeat_mrr": _number(repeat_row, "mrr"),
                "first_time_mrr": _number(first_time_row, "mrr"),
                "queries": int(row["n"]),
                "candidates_per_query": int(row["n_candidates_per_query"]),
                "parameters": int(train["n_parameters"])
                if train.get("n_parameters") is not None
                else "",
                "training_seconds": float(train["train_wall_seconds"])
                if train.get("train_wall_seconds") is not None
                else "",
                "inference_seconds": float(row["scoring_seconds"]),
                "peak_vram_gib": float(row["peak_cuda_reserved_GiB"]),
                "epochs": int(row["epochs_run"]),
                "converged": _truth(row["converged"]),
                "protocol": "official full-catalogue validation B; separate from 70/15/15 inner comparison",
                "source": "results/pnfi/craft_baseline/per_seed.csv",
            }
        )
    return selected


def _inventory_rows() -> list[dict[str, str]]:
    return [
        {
            "method": "TRACE",
            "artifacts": "results/trace_diag/{jodie-mooc,jodie-reddit,tgbl-wiki}_*.json; results/pnfi/p1_parity_mooc.csv",
            "coverage": "MOOC, Reddit, Wikipedia",
            "assessment": "prequential/timestamp-primary and top-candidate diagnostics; different information and candidate protocol",
        },
        {
            "method": "TPNet",
            "artifacts": "results/trace_diag/tgbl-wiki_tpnet_complement.json; results/vr_tpnet/stage0/; results/causal_v1/stage2/",
            "coverage": "Wikipedia/TGB and drift screens",
            "assessment": "TGB sampled-negative or prequential protocol; not matched to inner full-catalogue rows",
        },
        {
            "method": "DyGFormer",
            "artifacts": "results/pnfi/craft_baseline/score_uci_DyGFormer_s*.json and rr_uci_DyGFormer_s*.npy",
            "coverage": "UCI seeds 0-1; MOOC timing probe only",
            "assessment": "official-split context; not the 70/15/15 inner split",
        },
        {
            "method": "CRAFT",
            "artifacts": "results/pnfi/craft_baseline/matrix_train.json, score_*.json, rr_*.npy; checkpoints under D:/R/CRAFT/saved_models",
            "coverage": "UCI and MOOC seeds 0-4",
            "assessment": "official full-catalogue validation B; CRAFT AP checkpoint selection differs from inner MRR selection",
        },
        {
            "method": "CRAFT-R",
            "artifacts": "results/pnfi/craft_baseline/matrix_train.json, score_*.json, rr_*.npy; checkpoints under D:/R/CRAFT/saved_models; new phase raw runs",
            "coverage": "historical UCI/MOOC seeds 0-4; new inner A1 seeds 0-1 on UCI/MOOC and seed 0 on Wikipedia/Reddit",
            "assessment": "historical rows are separate protocol; new inner A1 rows directly match CRAFT+A1, with two paired seeds on UCI/MOOC and one on Wikipedia/Reddit",
        },
        {
            "method": "LocalGlobal",
            "artifacts": "results/causal_v1/stage2/baselines/localglobal_official_tgbl-wiki.json and provenance",
            "coverage": "Wikipedia/TGB",
            "assessment": "official TGB candidate/evaluation protocol; no matching four-dataset inner run",
        },
        {
            "method": "TGN",
            "artifacts": "results/step5/ and results/causal_v1/stage2/",
            "coverage": "injected/prequential streams",
            "assessment": "continual-learning metrics and stream protocols; no matching natural-stream full-catalogue run",
        },
        {
            "method": "GraphMixer",
            "artifacts": "none found in local results/checkpoints",
            "coverage": "none",
            "assessment": "missing; a valid comparison requires a new matched implementation/run",
        },
        {
            "method": "EdgeBank",
            "artifacts": "results/step5/ and results/causal_v1/stage2/screen/*edgebank*.json",
            "coverage": "TGB/drift-stream screens",
            "assessment": "different update and candidate protocols; not matched to inner rows",
        },
        {
            "method": "SADV16",
            "artifacts": "results/objective_replication_2026-12-15/ plus prior results/nl/",
            "coverage": "UCI, MOOC, Wikipedia, Reddit; matched three-seed inner runs",
            "assessment": "directly matched CRAFT objective baseline",
        },
        {
            "method": "CRAFT+A1",
            "artifacts": "results/objective_replication_2026-12-15/ plus results/p2_mechaware/",
            "coverage": "UCI, MOOC, Wikipedia, Reddit; matched three-seed inner runs",
            "assessment": "directly matched current reference",
        },
    ]


def _budget_rows() -> list[dict[str, Any]]:
    """Summarize the phase GPU process-time ledger, including interrupted work."""
    entries = [
        json.loads(line)
        for line in GPU_LEDGER.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    entries = [row for row in entries if row.get("campaign") == GPU_CAMPAIGN]
    if not entries:
        raise ValueError(f"no GPU accounting rows for {GPU_CAMPAIGN}")
    total_seconds = sum(float(row["wall_s"]) for row in entries)
    lower_bound_rows = [row for row in entries if row.get("status") == "killed_unreleased"]
    lower_bound_seconds = sum(float(row["wall_s"]) for row in lower_bound_rows)
    total_hours = total_seconds / 3600.0
    return [
        {
            "campaign": GPU_CAMPAIGN,
            "recorded_process_hours": total_hours,
            "cap_hours": GPU_CAP_HOURS,
            "ledger_remaining_hours": max(0.0, GPU_CAP_HOURS - total_hours),
            "process_rows": len(entries),
            "lower_bound_run_count": len(lower_bound_rows),
            "lower_bound_recorded_hours": lower_bound_seconds / 3600.0,
        }
    ]


def _fmt(mean: Any, sd: Any, digits: int = 4) -> str:
    if mean in (None, ""):
        return "n/a"
    if sd in (None, ""):
        return f"{float(mean):.{digits}f}"
    return f"{float(mean):.{digits}f} ± {float(sd):.{digits}f}"


def _fmt_n(mean: Any, sd: Any, n: Any, digits: int = 1) -> str:
    """Format a measured mean and its observed sample count."""
    if int(n or 0) == 0:
        return "n/a"
    return f"{_fmt(mean, sd, digits)} (n={int(n)})"


def main(*, generate_markdown: bool = True) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    per_seed = _finalized_per_seed()
    inner_runs = [
        row
        for row in per_seed
        if "70/15/15" in str(row["protocol"]) or row["protocol"] == "inner_70_15_15_full_catalogue"
    ]
    summary = _summary(inner_runs)
    gap_rows = _performance_gap_rows(inner_runs)
    for dataset in {row["dataset"] for row in summary}:
        ranked = sorted(
            (row for row in summary if row["dataset"] == dataset),
            key=lambda row: float(row["mrr_mean"]),
            reverse=True,
        )
        for rank, row in enumerate(ranked, start=1):
            row["observed_mrr_rank"] = rank
    _write_csv(OUT / "matched_inner_runs.csv", inner_runs)
    _write_csv(OUT / "matched_inner_summary.csv", summary)
    _write_csv(OUT / "performance_gaps.csv", gap_rows)
    budget_rows = _budget_rows()
    _write_csv(OUT / "campaign_budget.csv", budget_rows)
    _write_csv(OUT / "baseline_inventory.csv", _inventory_rows())

    historical = _historical_full_catalogue()
    if historical:
        _write_csv(OUT / "historical_full_catalogue_runs.csv", historical)
        historical = _csv_rows(OUT / "historical_full_catalogue_runs.csv")

    if not generate_markdown:
        print(OUT / "matched_inner_runs.csv")
        print(OUT / "matched_inner_summary.csv")
        print(OUT / "performance_gaps.csv")
        print(OUT / "campaign_budget.csv")
        print(OUT / "baseline_inventory.csv")
        if historical:
            print(OUT / "historical_full_catalogue_runs.csv")
        return

    with (OUT / "matched_inner_summary.csv").open(newline="", encoding="utf-8") as stream:
        summary_rows = list(csv.DictReader(stream))
    gap_csv_rows = _csv_rows(OUT / "performance_gaps.csv")
    budget_csv_row = _csv_rows(OUT / "campaign_budget.csv")[0]
    by_dataset: dict[str, list[dict[str, str]]] = {}
    for row in summary_rows:
        by_dataset.setdefault(row["dataset"], []).append(row)

    lines = [
        "# Matched baseline comparison and performance finalization",
        "",
        "Generated by `scripts/make_tables.py --phase2-baselines`; numeric entries are formatted from the generated CSV files in this directory.",
        "All rows below use the inner chronological 70/15/15 split, fit-prefix destination vocabulary for training, full official-training destination catalogue for evaluation, and no official validation or test labels.",
        "Completed reruns replace only the previously capped seed records: MOOC SADV16 seed 1, MOOC A1 seed 2, and Reddit A1 seed 2. The original campaign CSVs remain unchanged under `results/objective_replication_2026-12-15/`.",
        _paired_win_note(per_seed),
        "",
        "## Directly comparable inner-split results",
        "",
        "MRR and Hits@k use the Seeds column; repeat and first-time-pair MRR use the listed Strata seeds because the original seed-0 artifacts lack those breakdowns. Values are mean ± sample SD over the available seeds; for one seed, SD is not estimated. Rank is descriptive by observed MRR mean; models with different seed coverage do not have an inferential ranking. Training and inference time means use only runs where those times were separately instrumented; each value includes its measured-run count. `run wall` is recorded for every matched seed.",
        "Within each dataset, CRAFT+A1 and CRAFT+SADV16 share the CRAFT scorer, temporal history, candidate pool, split, and selection/confirmation windows; the objective is the intended change. CRAFT-R+A1 changes architecture while retaining that inner protocol.",
        "",
        "| Dataset | Confirmation queries | Candidates per query |",
        "|---|---:|---:|",
    ]
    for dataset in ("uci", "mooc", "wikipedia", "reddit"):
        rows = by_dataset.get(dataset, [])
        if rows:
            counts = {(row["confirmation_queries"], row["evaluation_candidates"]) for row in rows}
            if len(counts) != 1:
                raise ValueError(f"inconsistent matched protocol counts for {dataset}: {counts}")
            queries, candidates = next(iter(counts))
            lines.append(f"| {dataset} | {queries} | {candidates} |")
    lines += [
        "",
        "| Dataset | Rank | Model | Seeds | Strata seeds | MRR | Hits@1 | Hits@5 | Hits@10 | Repeat MRR | First-time MRR | Parameters | Train s (n) | Inference s (n) | Run wall s | Peak VRAM MiB | Converged |",
        "|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in ("uci", "mooc", "wikipedia", "reddit"):
        rows = sorted(by_dataset.get(dataset, []), key=lambda r: (r["model"], r["seeds"]))
        for row in rows:
            converged = f"{row['converged_runs']}/{row['n_seeds']}"
            lines.append(
                f"| {dataset} | {row['observed_mrr_rank']} | {row['model']} | {row['seeds']} | {row['strata_seeds']} | "
                f"{_fmt(row['mrr_mean'], row['mrr_sd'])} | "
                f"{_fmt(row['hits_at_1_mean'], row['hits_at_1_sd'])} | "
                f"{_fmt(row['hits_at_5_mean'], row['hits_at_5_sd'])} | "
                f"{_fmt(row['hits_at_10_mean'], row['hits_at_10_sd'])} | "
                f"{_fmt(row['repeat_mrr_mean'], row['repeat_mrr_sd'])} | "
                f"{_fmt(row['first_time_mrr_mean'], row['first_time_mrr_sd'])} | "
                f"{_fmt(row['parameters_mean'], row['parameters_sd'], 0)} | "
                f"{_fmt_n(row['train_seconds_mean'], row['train_seconds_sd'], row['train_seconds_n'], 1)} | "
                f"{_fmt_n(row['inference_seconds_mean'], row['inference_seconds_sd'], row['inference_seconds_n'], 1)} | "
                f"{_fmt(row['run_wall_seconds_mean'], row['run_wall_seconds_sd'], 1)} | "
                f"{_fmt(row['peak_vram_mib_mean'], row['peak_vram_mib_sd'], 1)} | {converged} |"
            )

    lines += [
        "",
        "## Explicit performance gaps",
        "",
        "Positive `A1−SADV16` or `A1−CRAFT-R` favors A1. The CRAFT-R comparison uses only seeds shared by the two models; its pair count is shown. Balanced-A1 overall MRR is compared to same-seed A1; its first-time MRR change uses the available A1 seed-1/2 mean because the original A1 seed-0 artifact has no stratum record. Positive repeat-minus-first-time is the remaining novelty gap.",
        "",
        "| Dataset | A1−SADV16 mean MRR | A1 wins / pairs | A1−CRAFT-R mean MRR | A1 wins / CRAFT-R pairs | Balanced−A1 seed 0 MRR | Balanced first-time Δ vs A1 seeds 1–2 | A1 repeat−first-time MRR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in gap_csv_rows:
        balanced_delta = row["balanced_first_time_minus_a1_seed12_mean"]
        if balanced_delta not in (None, ""):
            balanced_delta = float(balanced_delta)
        wins = f"{row['a1_paired_wins']}/{row['n_paired_seeds']}"
        craftr_wins = f"{row['a1_craftr_paired_wins']}/{row['a1_craftr_n_paired']}"
        lines.append(
            f"| {row['dataset']} | {_fmt(row['a1_minus_sadv16_mean_mrr'], None)} | {wins} | "
            f"{_fmt(row['a1_minus_craftr_mean_mrr'], None)} | {craftr_wins} | "
            f"{_fmt(row['balanced_minus_a1_seed0_mrr'], None)} | "
            f"{_fmt(balanced_delta, None)} | {_fmt(row['a1_repeat_minus_first_time_mean'], None)} |"
        )
    pilot_evidence = []
    for row in gap_csv_rows:
        agg_delta = row["balanced_minus_a1_seed0_mrr"]
        first_delta = row["balanced_first_time_minus_a1_seed12_mean"]
        if agg_delta not in (None, "") and first_delta not in (None, ""):
            agg_delta, first_delta = float(agg_delta), float(first_delta)
            criterion = (
                "met the predeclared screen"
                if agg_delta >= -0.003 and first_delta > 0
                else "did not meet the predeclared screen"
            )
            pilot_evidence.append(
                f"The {row['dataset'].capitalize()} seed-0 pilot {criterion}: aggregate MRR change "
                f"{agg_delta:+.4f}; first-time MRR change {first_delta:+.4f} versus the available A1 "
                f"seed-1/2 mean. This is a one-seed exploratory result, and the first-time comparison is unpaired."
            )

    lines += [
        "",
        "The matched CRAFT+A1 and CRAFT+SADV16 rows come from three seeds after replacing only the capped cells with converged reruns. New CRAFT-R+A1 rows use seeds 0–1 on UCI/MOOC and seed 0 on Wikipedia/Reddit under the exact same inner split and selection/confirmation windows. They are exploratory and do not replace five-seed comparisons.",
        "",
        "## Historical full-catalogue validation results (separate protocol)",
        "",
        "These rows are not pooled with inner-split results. They use the earlier official validation-B window and CRAFT's AP-based selection; the A1 runs used MRR selection and, on MOOC, subsampled selection queries. Hits@k are derived from the saved reciprocal-rank arrays; repeat and first-time MRR use the historical per-seed strata CSV. Training time and parameter count come from the training matrix record.",
        "",
    ]
    if historical:
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in historical:
            groups.setdefault((row["dataset"], row["model"]), []).append(row)
        lines += [
            "| Dataset | Model | Seeds | Queries | Candidates | MRR | Hits@1 | Hits@5 | Hits@10 | Repeat MRR | First-time MRR | Parameters | Train s | Inference s | Peak VRAM GiB | Converged |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for (dataset, model), rows in sorted(groups.items()):
            metric_cols = (
                ("mrr", 4),
                ("hits_at_1", 4),
                ("hits_at_5", 4),
                ("hits_at_10", 4),
                ("repeat_mrr", 4),
                ("first_time_mrr", 4),
                ("parameters", 0),
                ("training_seconds", 1),
                ("inference_seconds", 1),
                ("peak_vram_gib", 3),
            )
            formatted = []
            for column, digits in metric_cols:
                vals = [float(row[column]) for row in rows if row.get(column) not in (None, "")]
                mean = statistics.mean(vals) if vals else None
                sd = statistics.stdev(vals) if len(vals) > 1 else None
                formatted.append(_fmt(mean, sd, digits))
            lines.append(
                f"| {dataset} | {model} | {','.join(str(r['seed']) for r in rows)} | "
                f"{rows[0]['queries']} | {rows[0]['candidates_per_query']} | {' | '.join(formatted)} | "
                f"{sum(_truth(r['converged']) for r in rows)}/{len(rows)} |"
            )
    else:
        lines.append(
            "Historical scorer summary CSV is not available; run `scripts/summarise_craft_baseline.py` first."
        )

    lines += [
        "",
        "## Baseline coverage and comparability",
        "",
        "| Method | Existing artifacts | Coverage | Comparison status |",
        "|---|---|---|---|",
    ]
    for row in _inventory_rows():
        lines.append(
            f"| {row['method']} | {row['artifacts']} | {row['coverage']} | {row['assessment']} |"
        )
    lines += [
        "",
        "## Candidate focused improvement: repeat-balanced listwise risk",
        "",
        "For each fit event, define `R_i=1` when the directed pair appeared before the query timestamp and `R_i=0` otherwise. With timestamp groups revealed only after scoring, the pilot objective is `L_RB = 0.5 E[CE_i | R_i=1] + 0.5 E[CE_i | R_i=0]`. This changes event weighting while leaving the CRAFT scorer, candidate catalogue, and inference procedure fixed. The falsifiable pilot hypothesis is improved first-time-pair MRR with aggregate MRR regression no worse than 0.003. Closest precedents include listwise temporal link ranking in [TGRank (WWW 2023)](https://doi.org/10.1145/3543507.3583476), interaction heterogeneity and link-history modeling in [TAMI (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/aa963ac256590bb7ad5fc26c68229a3a-Abstract-Conference.html), and recurrence-aware evaluation with EdgeBank in [NeurIPS 2022](https://doi.org/10.52202/068431-2386). This reweighting is not claimed as novel; a wider prior-art review and multi-seed replication would be required before any originality claim.",
        *pilot_evidence,
        "",
        "## Budget and test policy",
        "",
        f"The ledger records {float(budget_csv_row['recorded_process_hours']):.3f} of {float(budget_csv_row['cap_hours']):.3f} GPU-process hours, with {float(budget_csv_row['ledger_remaining_hours']):.3f} hours remaining on the ledger. It includes {int(budget_csv_row['lower_bound_run_count'])} interrupted run recorded for {float(budget_csv_row['lower_bound_recorded_hours']):.3f} hours as a lower bound. Source: `results/gpu_matched_baseline_phase/gpu_accounting.jsonl` and `campaign_budget.csv`. The official test split was not opened.",
        "",
        "## Exact remaining experiments before submission",
        "",
        "1. Complete seeds 3–4 for CRAFT+A1 and CRAFT+SADV16 on all four datasets (16 runs) to satisfy the project seed policy; retain the completed three-seed comparison as interim evidence.",
        "2. Complete CRAFT-R+A1 seeds 0–4 under the inner split: seeds 2–4 on UCI/MOOC and seeds 1–4 on Wikipedia/Reddit remain (14 runs); current depth is two seeds on UCI/MOOC and one seed on Wikipedia/Reddit.",
        "3. Add GraphMixer under the inner protocol (4 datasets × seeds 0–4 = 20 runs) and extend DyGFormer from its UCI official-split runs/MOOC probe to the same 20-run inner matrix. For TRACE, TPNet, LocalGlobal, TGN, and EdgeBank, run four datasets × five seeds only where a faithful adapter can preserve the same candidate roster and temporal information; otherwise keep each in a separate official-protocol table and do not rank it against the inner rows.",
        "4. Drop the current balanced-listwise improvement claim: the Reddit pilot improved the first-time-pair reference but exceeded the allowed aggregate-MRR regression. Retain it as a one-seed exploratory trade-off; do not claim a contribution from it.",
        "5. Keep the official test split untouched until the final protocol and model-selection decisions are locked; report no state-of-the-art or novelty claim from this phase.",
        "",
    ]
    (OUT / "BASELINE_COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT / "matched_inner_runs.csv")
    print(OUT / "matched_inner_summary.csv")
    print(OUT / "performance_gaps.csv")
    print(OUT / "campaign_budget.csv")
    print(OUT / "baseline_inventory.csv")
    if historical:
        print(OUT / "historical_full_catalogue_runs.csv")
    print(OUT / "BASELINE_COMPARISON.md")


if __name__ == "__main__":
    main()

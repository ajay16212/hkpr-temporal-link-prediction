"""Serial Phase 3 matched runs with a separate 12 GPU-hour campaign ledger."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_matched_baseline_phase as phase2  # noqa: E402

PHASE3 = REPO / "results" / "phase3_competitive"
PHASE3.mkdir(parents=True, exist_ok=True)
phase2.CAMPAIGN = "phase3_competitive_2026-12-16"
phase2.CAP_S = 12 * 60 * 60
phase2.GPU_ROOT = PHASE3 / "gpu"
phase2.RAW_ROOT = PHASE3 / "runs"

MISSING = [
    ("uci", 2),
    ("mooc", 2),
    ("wikipedia", 1),
    ("wikipedia", 2),
    ("reddit", 1),
    ("reddit", 2),
]
DATASET_RUN_SECONDS = {"uci": 1200.0, "mooc": 1800.0, "wikipedia": 3600.0, "reddit": 7200.0}
DATASET_MAX_EPOCHS = {"uci": 100, "mooc": 120, "wikipedia": 100, "reddit": 100}


def write_initial_plans() -> None:
    """Persist the budget, missing-seed list and predeclared objective gate."""
    manifest = PHASE3 / "campaign_manifest.json"
    if not manifest.exists():
        manifest.write_text(
            json.dumps(
                {
                    "campaign": phase2.CAMPAIGN,
                    "gpu_process_budget_seconds": phase2.CAP_S,
                    "gpu_process_budget_hours": 12,
                    "gpu": "NVIDIA RTX 3070 8 GB",
                    "execution": "serial; GpuGuard-enforced campaign cap",
                    "test_split_opened": False,
                    "datasets": ["uci", "mooc", "wikipedia", "reddit"],
                    "required_missing_craft_r_a1_runs": [
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "architecture": "CRAFT-R",
                            "mode": "full_listwise",
                        }
                        for dataset, seed in MISSING
                    ],
                    "interrupted_reddit_phase2_run": {
                        "run_id": "a4c6294191e6",
                        "status": "killed_unreleased",
                        "recoverable_checkpoint": False,
                        "evidence": "no results/raw/matched_baseline_phase/a4c6294191e6 directory or checkpoint; successful same-seed retry exists as 004d0a45ce4e",
                    },
                    "phase2_results_preserved": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    screen = PHASE3 / "screening_plan.json"
    if not screen.exists():
        screen.write_text(
            json.dumps(
                {
                    "candidate": "CRAFT-R with sigmoid soft reciprocal-rank loss",
                    "status": "predeclared before the soft reciprocal-rank screen; revised gradient scaling before candidate training",
                    "fit_objective": "L = C * mean_i[1 - 1/r_tilde_i], r_tilde_i = 1 + sum_{j != positive} sigmoid((s_ij - s_i+)/1), C = fit-prefix candidate count; this positive per-dataset scale changes gradient magnitude but not the minimizer",
                    "assumptions": [
                        "each training query has one positive destination",
                        "the fit-prefix candidate universe is fixed and contains each positive destination",
                        "all pairwise comparisons use only fit-prefix destinations",
                        "the temperature is fixed to 1 and is not tuned",
                    ],
                    "computational_complexity": "same O(B*C) candidate scoring as full-catalogue cross entropy, plus O(B*C) sigmoid and reduction",
                    "screen": "seed 0 on all four datasets, CRAFT-R backbone, same chronological 70/15/15 split and full official-training candidate universe",
                    "gate": {
                        "primary": "mean across four datasets of (best validation-A MRR for soft reciprocal-rank minus the existing matched CRAFT-R+A1 seed-0 validation-A MRR) must be at least +0.003",
                        "regression_guard": "no dataset validation-A MRR change below -0.010",
                        "expansion": "if and only if both gates pass, expand to two additional seeds on the strongest qualifying dataset; do not use inner-confirmation scores to decide expansion",
                    },
                    "confirmation_policy": "inner-confirmation metrics are reported after checkpoint selection and are not used to tune the objective or to decide this screen's expansion gate",
                    "novelty_claim": "none before targeted prior-art verification and independent multi-seed evidence",
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def cells(
    task: str, dataset: str | None, seed: int | None, mode: str | None
) -> list[tuple[str, str, int]]:
    if task == "missing":
        return [(d, "full_listwise", s) for d, s in MISSING]
    if task == "original_controls":
        return [(d, "single", 0) for d in ("uci", "mooc", "wikipedia", "reddit")]
    if task == "softrr_screen":
        return [(d, "soft_reciprocal_rank", 0) for d in ("uci", "mooc", "wikipedia", "reddit")]
    if dataset is None:
        raise ValueError("--dataset is required for --task one")
    return [(dataset, mode or "full_listwise", 0 if seed is None else seed)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=("missing", "original_controls", "softrr_screen", "one"), required=True
    )
    parser.add_argument("--dataset", choices=("uci", "mooc", "wikipedia", "reddit"))
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--mode",
        choices=("single", "selfadv", "full_listwise", "balanced_listwise", "soft_reciprocal_rank"),
    )
    parser.add_argument("--architecture", choices=("CRAFT", "CRAFT-R"), default="CRAFT-R")
    parser.add_argument("--resume_checkpoint", type=Path)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    write_initial_plans()
    todo = cells(args.task, args.dataset, args.seed, args.mode)
    if args.dry_run:
        print(
            json.dumps({"campaign": phase2.CAMPAIGN, "cap_s": phase2.CAP_S, "runs": todo}, indent=2)
        )
        return 0

    queue_path = PHASE3 / "queue_status.jsonl"
    failures = 0
    for dataset, mode, seed in todo:
        architecture = args.architecture
        run_start = time.time()
        status = "ok"
        error = None
        try:
            result = phase2.run_one(
                dataset=dataset,
                architecture=architecture,
                mode=mode,
                seed=seed,
                max_epochs=DATASET_MAX_EPOCHS[dataset],
                run_max_seconds=DATASET_RUN_SECONDS[dataset],
                resume_checkpoint=args.resume_checkpoint,
            )
            print(
                f"PHASE3_CELL {dataset} {architecture} {mode} seed={seed} "
                f"mrr={result['confirmation_mrr']:.6f} converged={result['convergence']['converged']}",
                flush=True,
            )
        except Exception as exc:  # record and continue to the next high-priority cell
            failures += 1
            status = f"error:{type(exc).__name__}"
            error = repr(exc)
            print(
                f"PHASE3_CELL_FAILED {dataset} {architecture} {mode} seed={seed}: {error}",
                flush=True,
            )
        append_jsonl(
            queue_path,
            {
                "dataset": dataset,
                "architecture": architecture,
                "mode": mode,
                "seed": seed,
                "status": status,
                "error": error,
                "wall_seconds": round(time.time() - run_start, 2),
                "recorded_utc_epoch": time.time(),
            },
        )
        args.resume_checkpoint = None
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

# Phase 8 reproducibility guide

## Environment
- Windows 11, native (no WSL). Conda env `gdb`: Python 3.11.18, torch 2.7.1+cu118 (CUDA 11.8), numpy 2.4.6.
- GPU: one NVIDIA GeForce RTX 3070 (8 GB), driver 610.60. Jobs run one at a time through the queues; the GPU lock is `src/gdb/utils/gpu_guard.py`.
- Upstream code, unmodified except for the documented GDB hooks in its loader and trainer:
  - CRAFT reference implementation at `D:\R\CRAFT`;
  - TRACE h1-link at `D:\R\external\trace-tgb\candidates\h1-link\cand.py`.
- Datasets: the CRAFT loader's processed `uci`, `wikipedia`, `mooc` and `reddit`.
- Seeds: 0, 1, 2 (preregistered); 3 and 4 are an inner-block extension. Seeding is `set_random_seed(seed)` in the CRAFT harness.

## Binding records (sha256)
- `PREREGISTRATION.md` / `PREREGISTRATION.sha256`: Phase 8 Stage S and Stage C.
- `RXM_PREREGISTRATION.md` / `.sha256`: the exploratory repeat–explore screen.
- `official/FREEZE.json` / `.sha256`: frozen sources and configuration, written before any official held-out access. `official/FREEZE_RXM.json` exists only if HKPR_RXM was promoted.
- `official/PROTOCOL.md` / `.sha256`: the official evaluation protocol.
- `official/negatives/*_test_negs_seed2.npy`: the CRAFT reference test negatives. Their hashes are in every official `metrics.json`.

## Pipeline (each step reads only the outputs of earlier steps)

| Step | Command | Output |
|---|---|---|
| Unit tests | `pytest -q tests/test_phase8_hkpr.py tests/test_phase8b_hkpr_id.py tests/test_phase8c_rxm.py` | |
| Stage S screen (inner selection block) | `python scripts/phase8_hkpr.py --dataset D --arm A --seed 0` | `runs_screen/` |
| Stage C confirmation (inner confirmation block) | `python scripts/phase8_hkpr.py --dataset D --arm A --seed S --confirm`; CRAFT-R+A1: `scripts/phase8_craft_ref.py` | `runs_confirm/` |
| Inner analysis | `python scripts/phase8_finalize.py` (summarize, confirm_stats, inspect, selfmatch, make_tables, report, buckets, figures) | `stageS_*`, `stageC_*`, `tables/`, `figures/`, `PHASE8_REPORT.md` |
| Exploratory screen | `python scripts/phase8c_rxm.py --dataset D --arm {HKPR_RXM,HKPR_RXM_FIXED}`, then `python scripts/phase8c_rxm_decide.py` | `rxm_screen.csv`, `rxm_decision.json` |
| Official evaluation | `python scripts/phase8_official.py --dataset D --method M --seed S` | `official/runs_confirm/`, `official/runs_heuristic/`, `official/official_results.csv` |
| Official analysis | `python scripts/phase8_official_finalize.py` (official_stats, buckets, make_tables, figures, official_report) | `official/official_summary.csv`, `official_paired_tests.csv`, `OFFICIAL_REPORT.md` |

## Queues and ledgers
- Queues: `scripts/phase8_queue.py` (inner) and `scripts/phase8_queue2.py` (official, with a 2026-12-22 18:00 cutoff).
- Job files: `jobs_*.json` and `official/jobs_official.json`.
- Ledgers: `queue_ledger.jsonl` and `official/queue2_ledger.jsonl`. Failed or skipped jobs stay in the ledgers.
- GPU accounting: `gpu/gpu_accounting.jsonl` and `official/gpu/gpu_accounting.jsonl`.

## Integrity rules enforced in code
- **Causality:**
  - history is strictly before each query (`check_history_times`, with one-float32-ulp tolerance, see D2);
  - `PairLastRank` and `source_gate_features` see strictly earlier timestamps only.
- **Official test:** scored at most once per run, in full and in order. This is a runtime guard in `official_fast_evaluate`.
- **Freeze:** every official job verifies the sha256 digests in `FREEZE.json`.
- **Metrics:** every reported number comes from a CSV written by a script. Tables come from `scripts/make_tables.py --phase8`, figures from `scripts/phase8_figures.py`.

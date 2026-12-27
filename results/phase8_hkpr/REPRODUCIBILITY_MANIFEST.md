# Phase 8 (HKPR) reproducibility manifest (2026-12-23)

This manifest records how every reported number, table and figure was produced.
- Nothing here re-runs training or re-scores test data.
- The regeneration commands in §4 only re-read saved results.
- Per-file digests of the final deliverables are in `ARTIFACT_HASHES.csv`, written by `scripts/phase8_artifact_hashes.py`.

## 1. Environment

| Item | Value |
|---|---|
| OS / shell | Windows 11 Pro (native; no WSL), PowerShell |
| Python | 3.11.18 (conda env `gdb`: `C:\Users\Amma\anaconda3\envs\gdb\python.exe`) |
| torch / CUDA | 2.7.1+cu118 / 11.8 |
| numpy / matplotlib | 2.4.6 / 3.11.2 |
| GPU | 1 × RTX 3070, 8 GB |
| draw.io desktop (figure export only) | 32.8.0 |
| Data | TGB/CRAFT datasets in `D:\R\tgb_data`; CRAFT code in `D:\R\CRAFT`; TRACE candidate in `D:\R\external\trace-tgb` |
| Excluded packages | torch_scatter, torch_sparse, pyg_lib, torch_cluster (not installed, not imported) |
| DataLoader | `num_workers=0` throughout |

## 2. Frozen state (binding)

| Record | Digest |
|---|---|
| `official/FREEZE.json` | sha256 `c35a531c83bf34f56bd9e9651b303e3a4ca937370aafef9e902ca51b587f1993` |
| `official/PROTOCOL.md` | sha256 `5d22c76cb70ad33cff38713f3279bb13172c0274c6690e1aa81c02f4769843fe` |

- FREEZE.json was frozen at 2026-12-20T15:34:38 UTC, with `official_heldout_opened_before_freeze = false`.
- It lists 21 files with sha256 digests. Its git head is `e0cf0fc`, and its note reads: "working tree has uncommitted changes; the per-file sha256 digests are the binding record".
- `scripts/phase8_final_report.py` re-hashes all 21 files at generation time (FINAL_REPORT §6: 0 mismatches).
- The official runner `scripts/phase8_official.py` is **not** in the freeze set (DEVIATIONS D8.1).

## 3. Execution order (as run; do not repeat for reproduction of the reported numbers)

1. **Development (inner split of the official training prefix).**
   - `phase8_hkpr.py` runs Stages S and C via `phase8_queue.py` / `phase8_queue2.py`.
   - Other development scripts: `phase8_craft_ref.py`, `phase8_confirm_stats.py`, `phase8_summarize.py`, `phase8_report.py`, `phase8_selfmatch.py`, `phase8_inspect.py`.
   - Refinement and exploratory screens: `phase8b_hkpr_id.py`, `phase8c_rxm.py` with `phase8c_rxm_decide.py`, `phase8d_dev_scores.py` with `phase8d_pool.py`, and `phase8e_resid.py` with `phase8e_verify.py` and `phase8e_decide.py`.
2. **Freeze.** `phase8_official_freeze.py` writes `official/FREEZE.json`, then `PROTOCOL.md`, then the reference negatives.
3. **Official runs.**
   - `phase8_official.py`: jobs from `official/jobs_official.json` (ledger `queue2_ledger.jsonl`) and `official/jobs_official_s34.json` (ledger `queue_s34_ledger.jsonl`).
   - The 16 heuristic seed-0–2 runs were started directly on CPU, without a ledger (DEVIATIONS_AND_LIMITATIONS_CONSOLIDATED §C.3).
   - `phase8_runner_equivalence.py` performed the validation-only replay.
4. **Finalize.** `phase8_official_finalize.py` runs the §4 chain.

## 4. Regeneration of all reported outputs (read-only over saved results)

Run from `D:\R\graphdriftbench`, with Python `C:\Users\Amma\anaconda3\envs\gdb\python.exe`:

| # | Command | Outputs |
|---|---|---|
| 1 | `scripts/phase8_config_reconciliation.py` | `official/config_reconciliation.csv`, `official/training_budgets.csv`. Run before step 10, because Fig. 6 reads the budgets. |
| 2 | `scripts/phase8_official_stats.py` | `official/official_summary.csv`, `official_paired_tests.csv` (seeds 0–2, primary) |
| 3 | `scripts/phase8_official_stats.py --extension` | `official/*_s5.csv` (seeds 0–4) |
| 4 | `scripts/phase8_robustness.py` | `official/robustness.csv`, `robustness_time_blocks.csv` |
| 5 | `scripts/phase8_robustness.py --extension` | `official/robustness*_s5.csv` |
| 6 | `scripts/phase8_screens_csv.py` | `exploratory_screens.csv` |
| 7 | `scripts/phase8_buckets.py --scope official` | official recency buckets (seeds 0–2) |
| 8 | `scripts/phase8_buckets.py --scope inner` | development recency buckets |
| 9 | `scripts/make_tables.py --phase8` | `tables/*.tex` (9 files) |
| 10 | `scripts/phase8_figures.py` | `figures/main/fig3–fig8`, `figures/appendix/figA1–figA4` (PDF, SVG, PNG at 600 dpi) |
| 11 | `scripts/phase8_fig1_drawio.py`, `scripts/phase8_fig2_drawio.py` | `figures/architecture_src/fig1_hkpr_architecture.drawio`, `fig2_hkpr_mechanism.drawio` |
| 12 | `scripts/phase8_export_drawio.py` | `figures/main/fig1_*`, `fig2_*` (draw.io CLI: PDF, SVG, PNG 4296 px wide, set to 600 dpi) |
| 13 | `scripts/phase8_official_report.py`, `scripts/phase8_report.py` | `official/OFFICIAL_REPORT.md`, `REPORT.md` |
| 14 | `scripts/phase8_final_report.py` | `FINAL_REPORT.md` (re-hashes the freeze; audits all 84 official runs) |
| 15 | `scripts/phase8_artifact_hashes.py` | `ARTIFACT_HASHES.csv` |

- The §4 chain is deterministic.
  - The bootstrap uses `numpy.random.default_rng(0)` with 2,000 resamples.
  - The audit found the tables byte-identical on regeneration (AUDIT_FINAL.md).
- Figure files are not guaranteed byte-identical across regenerations: PDF/SVG writers may embed metadata. Compare figures visually, or compare their source CSVs, not their file hashes.

## 5. Statistical procedure (reference)

- **Paired comparison.** Per-query reciprocal rank is averaged over seeds, then a paired contiguous-block bootstrap is applied (`phase8_confirm_stats.paired`):
  - the stream-ordered queries are split with `np.array_split` into 10 contiguous blocks;
  - each of 2,000 resamples draws 10 blocks with replacement;
  - the CI is the 95% percentile interval;
  - p = 2·min(tail share), floored at 1/2000;
  - Holm correction is applied within each test family.
- **Verdict.** "Significant" means the CI excludes 0 and p_Holm < 0.05.
- **Time blocks** (Fig. 8, `phase8_robustness.py`): test queries in chronological order, split with `np.array_split` into 10 near-equal-count contiguous blocks.

## 6. Artefact locations

- Main figures: `results/phase8_hkpr/figures/main/fig1…fig8.{pdf,svg,png}`.
- Appendix figures: `results/phase8_hkpr/figures/appendix/figA1…figA4.{pdf,svg,png}`.
- Editable sources: `results/phase8_hkpr/figures/architecture_src/*.drawio`.
- Superseded figures: `results/phase8_hkpr/figures/archive/{2026-12-23_pre_redesign, 2026-12-23_pre_final, 2026-12-23_intermediate_supplementary, 2026-12-23_pre_closure}/`.
- Tables: `results/phase8_hkpr/tables/*.tex`.
- Run records: `results/phase8_hkpr/official/runs_confirm/<run_id>/` (neural) and `official/runs_heuristic/<name>/`.
  - Checkpoints `*.pt` are git-ignored: 420 files, about 781 MB.
  - Per-query RR `*.npy`: 384 files, about 1.57 GB.
  - Prediction traces: 117 files, about 1.01 GB.


## Closure addendum (2026-12-23)

- **New scripts:** `scripts/phase8_large_file_checksums.py` writes `results/phase8_hkpr/LARGE_FILES.sha256`. It covers `*.pt`, `*.npy`, `prediction_trace.csv` and any other file ≥ 2 MB outside `figures/`: 937 files, 3.63 GB. Verify a copy with `sha256sum -c results/phase8_hkpr/LARGE_FILES.sha256` from the repo root.
- **Regeneration order after any documentation change:**
  1. `make_tables.py --phase8`;
  2. `phase8_figures.py`;
  3. `phase8_fig1_drawio.py`, `phase8_fig2_drawio.py`, then `phase8_export_drawio.py`;
  4. `phase8_final_report.py`;
  5. `phase8_large_file_checksums.py`;
  6. `phase8_artifact_hashes.py` (always last).
- **Not deterministic byte-for-byte:** draw.io PDF and SVG exports and matplotlib PDFs embed creation metadata, so re-exporting changes their hashes even when the drawing is identical. Compare figures visually or by PNG content, not by PDF hash.
- **External frozen files** (CRAFT, TRACE `cand.py`) and the datasets are outside this repository. Their digests are in `official/FREEZE.json` (GIT_SNAPSHOT_PLAN Step 4).
- **Statistics:** construction and limits are in `MANUSCRIPT_CONSISTENCY_ERRATA.md` §7 and FINAL_REPORT §8.

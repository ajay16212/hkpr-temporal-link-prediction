# Git snapshot plan for Phase 8 (plan only; nothing has been committed, tagged or pushed)

Status on 2026-12-23 (closure):
- Branch: `vr-tpnet-stage0`; HEAD: `e0cf0fc1e0fb3b8156490489c690666295d291f2`, the same commit recorded in `official/FREEZE.json`.
- `results/phase8_hkpr/` is entirely untracked. No path in it is git-ignored, except that `*.pt` is ignored by `.gitignore:3`.
- The working tree also has unrelated modified files from earlier phases (TPNet, causal_v1 and others; see `git status`). They are **excluded** from this snapshot.
- The freeze relies on per-file SHA-256 digests (21 files, re-verified 2026-12-23: 0 mismatches), not on a commit. A snapshot makes the code state recoverable; it does not replace the freeze record.

**Every command below needs explicit approval by the authors.** The project rule is to commit only on request. Nothing here installs Git LFS, pushes, or changes a remote. Stage paths explicitly; never use `git add -A` or `git add .`.

## Step 1: dedicated branch

```
git switch -c phase8-hkpr-final        # from HEAD e0cf0fc; vr-tpnet-stage0 is left untouched
```

## Step 2: commit A (code needed to reproduce Phase 8)

Exact inventory (untracked `??` unless marked M = modified, T = tracked and unchanged):

- **Phase 8 scripts (36):**
  - `scripts/phase8_artifact_hashes.py`, `phase8_buckets.py`, `phase8_config_reconciliation.py`, `phase8_confirm_stats.py`, `phase8_craft_ref.py`;
  - `phase8_export_drawio.py`, `phase8_fig1_drawio.py`, `phase8_fig2_drawio.py`, `phase8_figures.py`;
  - `phase8_final_report.py`, `phase8_finalize.py`, `phase8_hkpr.py` (frozen), `phase8_inspect.py`, `phase8_large_file_checksums.py`;
  - `phase8_official.py` (runner; outside the freeze), `phase8_official_finalize.py`, `phase8_official_freeze.py`, `phase8_official_report.py`, `phase8_official_stats.py`;
  - `phase8_queue.py`, `phase8_queue2.py`, `phase8_report.py`, `phase8_robustness.py`, `phase8_runner_equivalence.py`;
  - `phase8_screens_csv.py`, `phase8_selfmatch.py`, `phase8_summarize.py`;
  - `phase8b_hkpr_id.py`, `phase8c_rxm.py`, `phase8c_rxm_decide.py`, `phase8d_dev_scores.py`, `phase8d_pool.py`;
  - `phase8e_decide.py`, `phase8e_official.py`, `phase8e_resid.py`, `phase8e_verify.py`.
- **Frozen dependencies in this repo (FREEZE.json):**
  - `scripts/phase7_repr.py`, `run_matched_baseline_phase.py`, `nl_fast.py`, `nl_train.py`, `nl_train_v2.py`, `p2_mechaware_adapt.py`, `csx_train.py`, `craft_baseline_config.py`, `score_craft_backend.py`, `phase4_external.py`;
  - `src/gdb/cl/competing_risk.py`, `src/gdb/cl/neg_sampling.py`;
  - `src/gdb/models/recency_baselines.py` (T; already committed and unchanged).
- **Other imported dependencies:**
  - `scripts/csx_model.py`, `scripts/phase2_baseline_tables.py`, `scripts/phase3_competitive_tables.py`;
  - `src/gdb/cl/mrr_objectives.py`, `src/gdb/cl/neg_siap.py`, `src/gdb/utils/gpu_guard.py`;
  - `scripts/score_step3b.py` (T).
- **Tables generator:** `scripts/make_tables.py` (M). Its diff also holds earlier-phase edits. Review `git diff scripts/make_tables.py` before staging, or stage a reviewed patch with `git apply --cached` (interactive `git add -p` is not available here).
- **Tests:** `tests/test_phase8_hkpr.py`, `tests/test_phase8b_hkpr_id.py`, `tests/test_phase8c_rxm.py`, `tests/test_phase8e_resid.py`, `tests/test_phase7_repr.py`.

Pre-commit check: for every path in `official/FREEZE.json` → `files`, `sha256(file)` must equal the recorded digest (FINAL_REPORT §6 recomputes this; 0 mismatches).

```
git add scripts/phase8*.py scripts/phase7_repr.py scripts/run_matched_baseline_phase.py scripts/nl_fast.py scripts/nl_train.py scripts/nl_train_v2.py scripts/p2_mechaware_adapt.py scripts/csx_train.py scripts/csx_model.py scripts/craft_baseline_config.py scripts/score_craft_backend.py scripts/phase4_external.py scripts/phase2_baseline_tables.py scripts/phase3_competitive_tables.py src/gdb/cl/competing_risk.py src/gdb/cl/neg_sampling.py src/gdb/cl/mrr_objectives.py src/gdb/cl/neg_siap.py src/gdb/utils/gpu_guard.py tests/test_phase8_hkpr.py tests/test_phase8b_hkpr_id.py tests/test_phase8c_rxm.py tests/test_phase8e_resid.py tests/test_phase7_repr.py
# make_tables.py: only after reviewing its diff
git commit -m "Phase 8 HKPR: frozen method, official runner, analysis, figure and table generators"
```

## Step 3: commit B (records, small results, figures, documents)

- **Scope:** every file under `results/phase8_hkpr/` **not** listed in `LARGE_FILES.sha256`. On 2026-12-23 that was 766 files, 59 MB, plus the closure files written afterwards: `MANUSCRIPT_CONSISTENCY_ERRATA.md`, `LARGE_FILES.sha256`, and the regenerated `ARTIFACT_HASHES.csv`.
- **Breakdown:**
  - `logs/` 176;
  - `official/` 170: FREEZE, PROTOCOL, ledgers, CSVs, per-run `config.yaml` and `metrics.json`, `heuristic.log`;
  - `figures/` 165, including 124 archived superseded versions;
  - `runs_confirm/` 109; `runs_screen/` 53; `dev_pool/` 12; `phase8e/` 11; `tables/` 9; `gpu/` 4;
  - the top-level CSV, JSON and Markdown records.
- **Command** (Git Bash). It builds the list from the large-file manifest, so no large binary is staged:

```
LC_ALL=C; find results/phase8_hkpr -type f | sort > /tmp/p8_all.txt
awk '{print $2}' results/phase8_hkpr/LARGE_FILES.sha256 | sort > /tmp/p8_large.txt
comm -23 /tmp/p8_all.txt /tmp/p8_large.txt > /tmp/p8_small.txt
git add --pathspec-from-file=/tmp/p8_small.txt
git commit -m "Phase 8 HKPR: official records, figures, tables, reports and checksums"
```

## Step 4: large binaries (not in plain Git; checksummed)

`results/phase8_hkpr/LARGE_FILES.sha256` (written by `scripts/phase8_large_file_checksums.py`; 937 files, 3.63 GB):

| Kind | Files | Size | Role |
|---|---|---|---|
| `*.pt` checkpoints | 420 | 819 MB | trained weights (already git-ignored) |
| `*.npy` | 384 | 1,644 MB | per-query RR used for every CI, STD negatives, score dumps |
| `prediction_trace.csv` | 117 | 1,060 MB | per-query traces |
| `validation_a_predictions.csv` | 16 | 107 MB | Stage S screen predictions |

- **Retrieval:** the bytes stay on the local disk (`D:\R\graphdriftbench\results\phase8_hkpr\…`) until the authors choose an archive: an institutional store, Zenodo or similar. **Retrieval location: to be provided by the authors.** Verify any copy with `sha256sum -c results/phase8_hkpr/LARGE_FILES.sha256` from the repo root.
- **External frozen files outside this repository** (hashes in FREEZE.json):
  - `D:\R\CRAFT\models\CRAFT.py`, `D:\R\CRAFT\utils\DataLoader.py`, `D:\R\CRAFT\utils\utils.py`, `D:\R\CRAFT\utils\load_configs.py`;
  - `D:\R\external\trace-tgb\candidates\h1-link\cand.py`.
  - They must be archived with the binaries, or retrieved from their upstream sources and checked against the FREEZE digests.
  - The datasets are loaded by the CRAFT loader from its dataset path. TGB data lives in `D:\R\tgb_data` and is not part of the snapshot.
- Git LFS would be a package install and needs separate approval. It is not proposed by default.

## Step 5: tag (and push only on request)

```
git tag -a phase8-hkpr-final-2026-12-23 -m "Phase 8 HKPR final: frozen official evaluation, figures, tables, docs (closure)"
```

Pushing, and the remote's visibility, are the authors' decision.

## Commit-message attribution

Both commits end with the attribution line required by the session instructions.

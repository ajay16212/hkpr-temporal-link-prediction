# Phase 8 final independent audit: completed campaign (2026-12-23, ~16:35 IST)

- **Who:** a separate read-only auditor. It ran in-project, so this is not an external review. It used the CPU only, changed no repository file, and kept its scratch scripts outside the repository. The lead session then re-checked one claim, the sigmoid/logit equality, by itself.
- **Scope:** all 84 official runs.
  - Primary: seeds 0–2.
  - Supplementary robustness extension: seeds 0–4.
  - Also covered: tables, figures, causality, mathematics and parameters, provenance, and `FINAL_REPORT.md`.
- **Verdict:**
  - All official numbers reproduce exactly.
  - The only failing check was that `FINAL_REPORT.md` was out of date with its generator and that a newly added limitation was factually wrong. Both are now fixed, and the report was regenerated at 16:36.
  - No blocking issue remains.

## 1. Results by check

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Run completeness | PASS | See the completeness list below. |
| 2 | Convergence | PASS | The stopping rule (`run_matched_baseline_phase.py:537-554`) was re-simulated from `epochs_detail`. All 60 neural runs stop at the recorded epoch, and the selected epoch is the argmax of validation MRR. None hit the epoch cap. Epoch ranges: HKPR 11–69 and PARAM_MATCHED 17–82 (patience 8); CRAFT-R+A1 17–113 (patience 10; the 113 is mooc seed 1, cap 120). |
| 3 | Freeze | PASS | All 21 FREEZE.json files re-hash correctly (0 mismatches). FREEZE.json and PROTOCOL.md match their `.sha256` files. All 84 runs carry one freeze hash. There is one negatives hash per dataset, and each matches its `.npy` on disk. |
| 4 | Statistics | PASS | See the statistics list below. |
| 5 | Tables | PASS | Re-running `make_tables.phase8_tables()` on copied CSVs gives 9/9 `.tex` files byte-identical to `results/phase8_hkpr/tables/`. 480 cells were compared, with 0 mismatches. The tables are newer than every CSV they read. |
| 6 | Figures | PASS | See the figures list below. |
| 7 | Causality and leakage | PASS | See the causality list below. |
| 8 | Mathematics and parameters | PASS | See the parameters list below. |
| 9 | Reproducibility | PASS for every official number; NOTE for the rest | Every result CSV has a generator in `scripts/`. Four auxiliary files have none (§2, item 3). |
| 10 | FINAL_REPORT.md | FAIL, then **fixed** | See the report list below. |

**Check 1, run completeness.**
- `official_results.csv` has 84 rows: HKPR, CRAFT-R+A1, PARAM_MATCHED and TRACE with seeds 0–4 on 4 datasets, plus LocalGlobal seed 0 on each.
- No duplicates, and no orphaned run directories.
- The CSV agrees with `metrics.json` on every field (0 mismatches). `official_test_scored_times = 1` for all 84 runs.
- Every entry in `queue2_ledger.jsonl` (36) and `queue_s34_ledger.jsonl` (32) has returncode 0. `gpu_accounting.jsonl` has 60 ok entries, mapped 1:1 to runs.
- There are no tracebacks in the 70 official logs.

**Check 4, statistics.**
- The block bootstrap and Holm correction were implemented independently and run on the per-query `.npy` arrays, recomputing all 32 primary rows and all 32 five-seed rows.
- Δ, p and p_Holm match exactly, and the largest CI difference is 5.6e-17.
- Summary CSVs: 80 rows, 0 mismatches. `robustness.csv`: 32 rows, 0 mismatches.
- Exactly one verdict changes from 3 to 5 seeds: wikipedia STD vs PARAM_MATCHED, from HKPR lower to not significant (p_Holm 0.074).

**Check 6, figures.**
- `phase8_figures.py` reads CSVs only; no hard-coded values were found.
- The figures are newer than their CSVs.
- Fig. 3: all 32 points and their fill states match.
- Fig. 6(a): 3,075 / 3,072 / 3,075 / 10,752.
- Fig. 6(b): all 12 bars equal the 5-seed mean ± SD (ddof = 1).
- Fig. S3: the dodged points match, including the one verdict change.

**Check 7, causality and leakage.**
- The sampler uses left `searchsorted` (`CRAFT/utils/utils.py:264`).
- Last-update times are strictly earlier (`nl_fast.py:49-56`).
- `check_history_times` runs on every forward pass (`phase8_hkpr.py:133-144, 289`).
- Training uses official train only, and selection uses validation only.
- The best checkpoint is reloaded before a single guarded test call (`phase8_official.py:240-248`).
- Heuristics score each timestamp group before revealing it.
- Neural and heuristic runs share the same catalogue and query counts.

**Check 8, mathematics and parameters.**
- f ∈ ℝ¹⁶ = 2·2·3 + 3 + 1.
- The adapter is `Linear(16, 192, bias=False)`, zero-initialised. Adding 3 log θ gives 3,075, the value recorded in all 20 HKPR runs.
- PARAM_MATCHED records 10,752 in all 20 runs, and total parameters minus CRAFT-R+A1 confirm both values independently.
- κ floor −20. Initial θ / gap = (1, 10, 100). The median gap was checked by reading the code; it was not recomputed from raw data.

**Check 10, FINAL_REPORT.md.**
- The report on disk was older than its edited generator.
- The new generator contained a false limitation: "sigmoid vs logit STD unverified; no logit dumps". In fact `test_std_logit_rr.npy` exists for 60/60 neural runs and is bit-identical to `test_std_rr.npy`; the lead session re-checked this.
- **Fixed:**
  - the limitation is now computed at generation time (identical in 60/60);
  - the D9.7 timing disclosure was added;
  - the loss limitations are generated from the verdict tally, so every significant loss is listed, including LocalGlobal and wikipedia STD vs PARAM_MATCHED;
  - the five-seed section is labelled supplementary robustness evidence;
  - ablation, cost and artefact sections were added;
  - the report was regenerated.

## 2. Open items (disclosed, not blocking)

1. **The runner is outside the freeze.** `scripts/phase8_official.py` has three recorded hashes across runs (DEVIATIONS D8), and all neural and all seed 3–4 runs use the current one. The paper must state this.
2. **Heuristic seed 0–2 provenance.** The 16 heuristic runs for seeds 0–2 (TRACE and LocalGlobal) have no ledger returncode and no per-run log. Their only record is `official/heuristic.log`, and their `metrics.json` and CSV rows are consistent.
3. **Files without a generator:** `official/heuristic.log`, `stageS_decision.json`, `stageC_decision.json` and `refinement_decision.json`. They look like inline writes from hand-run steps. No reported number depends on them.
4. **Stale `config.yaml` text.** All 60 neural `config.yaml` files carry stale inner-harness text ("official_test_partition_scored: false"; "all official-training destinations for evaluation"). The text contradicts `metrics.json` and the code, which are authoritative. It was not edited, because the run artefacts are kept as written.
5. **Git.** All of `results/phase8_hkpr/` and the Phase 8 scripts are untracked in git. Commit before submission to keep the provenance.
6. **Sign flips.** Three comparisons change sign between 3 and 5 seeds but stay not significant in both: wikipedia FC vs LocalGlobal, uci STD vs CRAFT-R+A1, and uci STD vs PARAM_MATCHED.
7. **Uncertainty scope.** The CIs do not propagate seed variance; seed-level signs are reported alongside.

## 3. Claim scope (unchanged by the five-seed extension)

The primary verdicts are those of `FINAL_REPORT.md` §1 (seeds 0–2). The five-seed extension is supplementary robustness evidence and changes one verdict, as listed above.

---
# Superseded: first audit (2026-12-22, ~14:00 IST; seeds 0–2 only)

- **Who:** a separate read-only auditor (in-project; not an external review). It did not modify any file, used the CPU only, and wrote its scratch scripts outside the repository.
- **Scope:** the official evaluation, seeds 0–2.
- **Verdict:** no blocking failure. The table below gives the result of each check. Section 2 lists the follow-up actions.

### 1. Results by check

| Check | Result | Evidence (file:line as reported) |
|---|---|---|
| Causality, TRACE/LocalGlobal | PASS | `phase8_official.py:396-408`: each timestamp group is scored before it is revealed. TRACE is fitted on official train only (`:447-455`). In `cand.py`, `update` changes state only, and the weights are set once in `fit`. |
| Causality, neural path | PASS | The neighbour sampler uses `searchsorted` left (`CRAFT/utils/utils.py:262-264`). Last-update times are strictly earlier (`nl_fast.py:51-56`). `check_history_times` aborts on any later event (`phase8_hkpr.py:133-144`); its 1-ulp float32 tolerance is disclosed as D2. |
| Selection on validation only | PASS | Per-epoch scoring uses `h.va` = official validation. The best checkpoint is reloaded before the single test call (`run_matched_baseline_phase.py:416,525,558-563`). |
| Test scored once | PASS (minor) | Neural runs: a runtime guard (`phase8_official.py:240-248, 344-345`). There are 36 GPU accounting entries, mapped one-to-one to run directories, with no orphans. **Minor:** the heuristic path writes `official_test_scored_times: 1` as a constant (`:495`) instead of counting it. The code does stream the test split once (`:473`). Disclosed here, not changed, because the runner is in use by a live queue. |
| Statistics re-derived | PASS | 4 summary rows and 4 paired rows, re-derived from the npy files, match exactly. Holm was recomputed over all families with 0 differences. FC and STD are never compared with each other. Per-query array lengths and negatives hashes are identical within each dataset. |
| Seeds 3–4 excluded from primary | PASS | `phase8_official_stats.py` filters to seeds 0–2. |
| STD family label | **Fixed** | PROTOCOL.md:43 calls STD a *secondary* family, but the CSV labelled it `primary`. `phase8_official_stats.py` now labels HKPR under STD as `secondary`. Holm was already separate per protocol, so no number changes. |
| Table/report numbers vs CSV | PASS | 144 cells checked; 0 mismatches; no hand-typed numbers. The tables were stale relative to `robustness.csv`. **Fixed:** the finalize step now regenerates everything, and the waiter re-runs it after the seeds 3–4 queue. |
| Fair comparison | PASS (disclosed asymmetry) | Same backbone, negatives, candidate set, event counts and `min_delta` for all methods. Parameters: HKPR = CRAFT-R+A1 + 3,075; PARAM_MATCHED = +10,752. CRAFT-R+A1 has the larger budget (patience 10 and up to 120 epochs on mooc, against 8/100), which favours the baseline. All 36 neural runs stopped by patience. |
| LocalGlobal seed count | **Fixed** | The table captions now state that it is deterministic and has one run. |
| Freeze integrity | PASS | FREEZE.json, PROTOCOL.md and all 21 frozen files match their sha256. The runner is outside the freeze set and has 3 recorded hashes, covered by the D8 AST check and the bit-identical validation replay. **Must be stated in the paper.** |
| Hidden or failed runs | PASS | 47 ledger jobs, all with returncode 0; no duplicates; no tracebacks in the official logs. |
| Exploratory-direction timing | Disclose | The pool and HKPR_R directions were chosen after official seed-0 results had been seen (D9.7). Neither was promoted or run on the official test. |

### 2. Follow-up actions

#### 2.1 Unverified items
- **STD sigmoid vs raw-logit ranks.** The two give bit-identical per-query RR in all 36 neural runs. This is expected, because a monotone map preserves ranks unless saturation creates ties. It is not confirmed, because no logit dumps exist. Under the project rule that an exact zero needs proof, it stays marked **unverified**, and the paper reports STD from the sigmoid scores only. **Superseded on 2026-12-23:** `test_std_logit_rr.npy` exists for all 60 neural runs and is bit-identical to `test_std_rr.npy`, so the equality is now verified.
- **Bootstrap CIs.** They resample test-query blocks only. They do not include between-seed variance. Seed-level signs and leave-one-seed-out ranges (`official/robustness.csv`) are reported alongside, and the paper must state this.

#### 2.2 Stale statement
D10.3 gives the row count at the time it was written. Seeds 3–4 append to the same `official_results.csv`. The current counts are recomputed in `FINAL_REPORT.md` §4.

### 3. Claim scope required by the audit
- **FC:** HKPR beats CRAFT-R+A1 and PARAM_MATCHED on all four datasets. It beats TRACE on MOOC and Reddit and loses to TRACE on UCI and Wikipedia.
- **STD:** HKPR does not beat the CRAFT-family baselines on UCI or Wikipedia.

The claims must be scoped to exactly this. `FINAL_REPORT.md` §1 gives the mechanical tally.


## Final closure: 2026-12-23 (figure reorganisation, documentation, no new experiments)

**Scope.**
- No training, tuning, test-data access or new experiment took place.
- All inputs are saved results. All outputs are regenerated reports, figures and documents.
- No original record was modified: `DEVIATIONS.md`, `config.yaml`, `metrics.json`, ledgers, `FREEZE.json` and `PROTOCOL.md` are unchanged.

### C1. Figures
- The manuscript has one main text and an appendix.
  - Main: Figs. 1–8. The former S3 is now Fig. 7 and the former S4 is Fig. 8.
  - Appendix: Figs. A1–A4 (the former S1, S2, S5 and S6).
- Superseded versions are archived under `figures/archive/`.
- The former active `supplementary/` folder differed by hash from its pre-final archive copy, so it was **moved**, not deleted, to `archive/2026-12-23_intermediate_supplementary/`.
- The preregistered three-seed analysis stays primary: Fig. 3 and FINAL_REPORT §1. Fig. 7 is labelled secondary inside the figure.
- Corrections are listed in `figures/FIGURE_QUALITY_AUDIT.md` §I.4:
  - Fig. 2 mathematics: the θ→0 limit is the LME over tied nearest events; clipping is stated as an iff, with necessary and sufficient conditions; the identity's scope is stated; adapter gradients are "permit, not guarantee".
  - narrow-CI visibility and axis-scale notes;
  - near-zero vs empty buckets, and small-n labels;
  - development banners;
  - the efficiency note, generated from `official/training_budgets.csv`;
  - PARAM_MATCHED shown as +10,752, not matched to +3,075;
  - the chronological block definition;
  - the D9.7 disclosure in Fig. A3.
- IEEE graphics guidance was checked (Author Center pages cited in §I.2).
  - All matplotlib PDFs are now at most 7.16 in wide.
  - Residual: text is below 9–10 pt in Fig. 1 (about 5.9–8.1 pt) and in the matplotlib ticks and notes (7–8 pt).

### C2. Configuration reconciliation
- `scripts/phase8_config_reconciliation.py` (read-only) writes `official/config_reconciliation.csv` and `official/training_budgets.csv`.
- In all 60 neural runs, six `config.yaml` fields carry stale inner-harness text. `metrics.json` holds the effective official values; 0 violations.
- See `CONFIG_RECONCILIATION.md`.

### C3. Records found incomplete (disclosed, cannot be repaired after the fact)
- The 16 heuristic seed-0–2 runs have no queue-ledger entry or stdout log. Per-run `metrics.json`, the RR arrays and `official/heuristic.log` remain.
- The runner is outside the freeze set and has three recorded hashes on heuristic rows (D8.1, with the AST and replay equivalence checks).
- Reddit mechanism ablations were never run.
- The external baseline set is incomplete.
- Training budgets are unequal and favour the baseline.
- CIs are conditional on the evaluated seeds.
- All of the above is consolidated in `DEVIATIONS_AND_LIMITATIONS_CONSOLIDATED.md`, and the matching lines in FINAL_REPORT §8 are generated from the data.

### C4. New documents
- `CONFIG_RECONCILIATION.md`;
- `DEVIATIONS_AND_LIMITATIONS_CONSOLIDATED.md`;
- `REPRODUCIBILITY_MANIFEST.md`;
- `GIT_SNAPSHOT_PLAN.md` (a plan only; no commit made);
- `MANUSCRIPT_READINESS_CHECKLIST.md`;
- `ARTIFACT_HASHES.csv`, from `scripts/phase8_artifact_hashes.py`.

### C5. Re-verification at closure
- FINAL_REPORT.md was regenerated:
  - FREEZE re-hash: 21 files, 0 mismatches;
  - 84 official runs, each test-scored once;
  - one freeze record; one negatives hash per dataset;
  - 0 disagreements between the RR files and the CSV.
- Verdicts are unchanged: FC 12 higher / 1 n.s. / 3 lower; STD 7 higher / 4 n.s. / 5 lower. One verdict changes with five seeds.
## Manuscript-readiness closure addendum (2026-12-23)

This addendum supersedes the terminology in the sections above where they differ. Those sections are kept as the historical record.
- "Supplementary robustness extension" is now **"secondary five-seed robustness extension"**. Seeds 0–4 contain seeds 0–2, so it is not an independent replication.
- "Budgets favour the baseline" is now **"CRAFT-R+A1 had the more generous budget; not evidence that it helped"**.
- "Never run on official test" (exploratory candidates) is now **"no formal official evaluation; one scratch HKPR_R smoke scored the test split in memory, not printed, deleted"** (`MANUSCRIPT_CONSISTENCY_ERRATA.md` E-P1).

**Re-verified at closure (no training, tuning, launching, test scoring or replay):**
- FREEZE.json: 21/21 file hashes unchanged.
- PREREGISTRATION, PROTOCOL and FREEZE checksum files match.
- 84/84 official runs have `official_test_scored_times = 1`, one freeze record and one negatives hash per dataset. 0 per-query RR files disagree with the CSV.
- Verdicts unchanged:
  - FC 12 higher / 1 n.s. / 3 lower;
  - STD 7 / 4 / 5;
  - five-seed extension: 1 change (Wikipedia STD vs PARAM_MATCHED becomes n.s., p_Holm 0.074).
- Tables regenerated: 0 numeric changes against the pre-closure files. Format changes only: no −0.0000; six decimals below 5e-5. Sig. columns and development labels were added.
- IDENTITY_REMOVED shows 10,752 = instantiated (zero-fed) modules. That is correct; only the caption was clarified.

**Corrections made at closure:**
- Figs. 1–8 and A1–A4 regenerated with larger type, and long notes moved to the captions.
- Fig. 2 mathematics (𝒱-restricted argmin, LME definition, raw vs clipped κ, the conditions of the zero-adapter equivalence, Hawkes-kernel-inspired wording).
- Fig. 6 labels and caption (parameter count vs runtime; training loop only; budgets; accurate heuristic exclusion).
- TRACE bar hatch, for grayscale.
- Captions rewritten.
- FINAL_REPORT generator: statistics documentation, UCI/Wikipedia associations, smoke-test qualification, larger-capacity wording.
- New `MANUSCRIPT_CONSISTENCY_ERRATA.md` (chronology, provenance classes, catalogue and negatives, errata E-M1–E-M8 and E-N1–E-N4, statistics) and `LARGE_FILES.sha256`.
- `ARTIFACT_HASHES.csv` regenerated last.

**Open items are all non-scientific:**
- author drafting;
- bibliography verification ([verify] items);
- approval for the Git snapshot;
- an external archive location for the 3.63 GB of binaries.

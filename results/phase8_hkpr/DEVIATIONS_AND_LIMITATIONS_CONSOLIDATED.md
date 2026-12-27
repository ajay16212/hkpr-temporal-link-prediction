# Phase 8: consolidated protocol deviations and limitations (2026-12-23)

This is a summary index. The binding records are unchanged:
- `DEVIATIONS.md` (D1–D11, each logged when it occurred);
- `official/PROTOCOL.md`, `official/FREEZE.json` and `PREREGISTRATION.md`;
- the per-run `metrics.json`.

Numbers below are quoted from those files, from `FINAL_REPORT.md` (generated) or from the named CSVs. Where this file and a source record disagree, the source record wins.

## A. Evidence classes (kept distinct everywhere)

| Class | Data | Seeds | Role | Figures / tables |
|---|---|---|---|---|
| Primary (preregistered) | official test, FC and STD | 0–2 | the verdicts of the paper | Fig. 3, 4, 8; `phase8_official_fc/std/paired.tex` |
| Five-seed extension | official test | 0–4 (Reddit included; LocalGlobal deterministic, 1 run) | secondary robustness only; never overrides the primary verdicts | Fig. 7; `phase8_official_paired_s5.tex` |
| Development | inner blocks of the official training prefix | 0–2 (screens: seed 0 or 0–2) | ablations, diagnosis, exploratory screens; no official test data | Fig. 5, A1–A4; `phase8_stageC_*.tex`, `phase8_exploratory_screens.tex` |

Fig. 7 is placed in the main text, but its evidence class is unchanged: it is secondary to the three-seed analysis of Fig. 3.

## B. Protocol deviations (from DEVIATIONS.md)

| ID | Date (IST) | What | Effect on results |
|---|---|---|---|
| D1 | 12-20 | single preregistered refinement HKPR_ID, with a promotion rule | not promoted; reported as a refinement |
| D2 | 12-20 | history-time guard allows one float32 ulp at the query time (Reddit fractional timestamps) | uci, wikipedia, mooc unaffected; the failed Reddit run is kept and was re-run |
| D3 | 12-20 | queue reorder; one run has no ledger line (`metrics.json` is authoritative) | scheduling only |
| D4 | 12-20 | confirmation-grade ablations added (separate Holm family) | additive; development data |
| D5 / D11.1 | 12-20 / 12-22 | seeds 3–4 added for all stochastic methods | additive extension; primary files restricted to seeds 0–2 |
| D6 | 12-20 | official evaluation approved; freeze written before held-out access; fixed implementation choices listed; 8 h wall-clock cap | none (fixed before access) |
| D7 / D8.2 | 12-20/21 | HKPR_RXM preregistered and screened | negative; not promoted; no official run |
| D8.1 | 12-21 | official runner outside the freeze set; three runner hashes on heuristic rows | AST-identical heuristic path; validation replay bit-identical (`official/runner_equivalence_val_replay.json`) |
| D9 | 12-21 | deadline extension; development-only exploration (pool, reciprocity, HKPR_R) | negative or not applicable; none promoted |
| D9.7 | 12-21 | **timing disclosure**: LOP2 and HKPR_R were chosen after official seed-0 test results had been seen | neither passed; neither was run on the official test; no hyperparameter set from official results |
| D10 | 12-22 | HKPR_R negative; queue complete (47/47 returncode 0) | preserved negative finding |
| D11 | 12-22 | five-seed extension, robustness analysis, novelty correction (CRAFT is NeurIPS 2025, doi:10.52202/085713-0084) | claim boundary narrowed |

## C. Record-keeping issues found at closure (2026-12-23)

1. **Stale `config.yaml` text.** In all 60 neural official runs, six fields carry inner-harness text. `metrics.json` records the effective official settings; there are 0 violations. The originals are preserved. See `CONFIG_RECONCILIATION.md` and `official/config_reconciliation.csv`.
2. **Runner versions.**
   - `scripts/phase8_official.py` is not in the 21-file freeze set, and is untracked in git.
   - The heuristic rows record three runner hashes (D8.1). The heuristic path is AST-identical across them, and the validation replay is bit-identical.
   - All neural rows share one runner hash.
3. **Missing heuristic logs.**
   - There are 24 heuristic run folders (TRACE seeds 0–4 and LocalGlobal seed 0, on 4 datasets).
   - The 8 TRACE seed-3/4 runs have entries in `official/queue_s34_ledger.jsonl`.
   - The 16 seed-0–2 runs were launched directly on CPU. They have no queue-ledger entry and no stdout/stderr log.
   - Their surviving records are, per run, `metrics.json`, `confirmation_rr.npy` and `test_std_rr.npy`, plus `official/heuristic.log` (16 JSON summary lines).
   - The integrity check confirms that their RR files agree with the CSV (FINAL_REPORT §6).
4. **Constant field.** The heuristic path writes `official_test_scored_times = 1` as a constant, not as a counter. The code streams the test split once.
5. **Hash differences in archived figures.**
   - `figures/archive/2026-12-23_pre_final/supplementary/` and `figures/archive/2026-12-23_intermediate_supplementary/` hold two renderings of the former S1–S6. Both are kept.
   - Neither is used by the manuscript.

## D. Limitations (to be stated in the manuscript)

1. **Unfavourable results.** These are preserved, not softened. They are copied from the mechanical tally in FINAL_REPORT §1 (seeds 0–2).
   - **Significant losses for HKPR:**
     - FC (3): uci vs TRACE, uci vs LocalGlobal, wikipedia vs TRACE.
     - STD (5): uci vs TRACE, uci vs LocalGlobal, wikipedia vs PARAM_MATCHED, wikipedia vs TRACE, wikipedia vs LocalGlobal.
   - **No significant difference:**
     - FC (1): wikipedia vs LocalGlobal.
     - STD (4): reddit vs TRACE, uci vs CRAFT-R+A1, uci vs PARAM_MATCHED, wikipedia vs CRAFT-R+A1.
   - TRACE is a non-neural conditional-logit ranker over causal count features.
2. **Failed exploratory candidates.**
   - Three preregistered attempts to close the TRACE gap failed: HKPR_RXM, LOP2 and HKPR_R.
   - HKPR_ID was not promoted.
   - LOP2 and HKPR_R were chosen after seeing official seed-0 results (D9.7).
3. **Uncertainty is conditional on the evaluated seeds.**
   - Paired CIs come from a 10-block contiguous bootstrap, resampling chronological blocks of the seed-averaged per-query RR.
   - They do not propagate seed-to-seed training variance. Seed-level signs and leave-one-seed-out results are reported in `official/robustness.csv`.
   - Five seeds at most; Reddit's extension includes seeds 3–4.
4. **Training budgets differ.**
   - CRAFT-R+A1: patience 10; max 100 epochs, 120 on MOOC.
   - HKPR and PARAM_MATCHED: patience 8, max 100 epochs.
   - All runs stopped by patience. CRAFT-R+A1 therefore had the more generous budget; this is not evidence that the extra budget helped it (`official/training_budgets.csv`).
5. **Capacity control is not exactly parameter-matched.**
   - PARAM_MATCHED adds 10,752 parameters, against 3,075 for HKPR.
   - It is a capacity control: more parameters, without the kernel structure.
6. **Ablations.**
   - HKPR_NODECAY and HKPR_KERNEL_ONLY were run on development data (inner confirmation, seeds 0–2) for UCI, Wikipedia and MOOC only.
   - **No Reddit ablation exists.** There is no official-test ablation.
7. **Incomplete external baselines.**
   - Only CRAFT-R+A1, PARAM_MATCHED, TRACE and LocalGlobal ran under this protocol.
   - Other temporal-graph models (for example TGN, DyGFormer, TPNet) were not run under the official FC/STD protocol, and their published numbers are not copied (project rule).
8. **Scope.** Four datasets. Real streams only: no injected drift and no continual-learning segment boundaries in Phase 8.
9. **Timing scope.** Training-loop seconds exclude validation scoring, checkpoint selection and test scoring. Measured on one RTX 3070 (8 GB).
10. **Figure typography.**
    - Fig. 1 text is about 5.9–8.1 pt at 7.16 in print width, and Figs. 3–8 and A1–A4 use 8–8.5 pt with 7–7.5 pt notes.
    - Both are below the 9–10 pt that IEEE graphics guidance asks for (see `figures/FIGURE_QUALITY_AUDIT.md`).
    - Fig. 2 meets about 8.6–10 pt.
11. **Novelty boundary.** Hawkes intensities for temporal links, repeat consumption and attention-parameterised intensities are prior work (`NOVELTY_VERIFICATION.md`). The claim is restricted to the diagnosis and readout for the CRAFT-R ranker.


## Closure addendum (2026-12-23, manuscript-readiness closure)

No experiment was trained, tuned, launched, scored or replayed. No frozen file, configuration, checkpoint, metric or prediction changed (21/21 freeze hashes and 84/84 official runs re-verified by FINAL_REPORT §6).

1. **Smoke-test provenance (wording correction E-P1).** Statements that exploratory variants were "never run on official test" are replaced by: no exploratory candidate had a formal official evaluation, and no official result exists for any of them. The D6 smokes (HKPR, PARAM_MATCHED) and the D9.4 HKPR_R-wrapper smoke ran the official code path on CPU in scratch directories and scored the official test split in memory. Scores were not printed, outputs were deleted, and they are not reconstructed. Provenance classes A–D: `MANUSCRIPT_CONSISTENCY_ERRATA.md` §2. The D9.7 disclosure stands.
2. **Chronology** verified from file times and checksums (errata §1): PREREGISTRATION and MATHEMATICAL_FORMULATION (2026-12-19), FREEZE.json (2026-12-20 15:34 UTC), PROTOCOL.md (16:13 UTC; not in the freeze set), first official run (16:14:36 UTC).
3. **Catalogue and negatives (disclosed protocol limitation, not changed).**
   - Closed-world catalogue: all destination IDs of the full stream are candidates.
   - Destinations unseen in training keep their random N(0, 0.02) embeddings. They form the cold bucket, ≤ 1.8% of test queries.
   - STD negatives come from full-stream destinations with same-time collision removal.
   - Both properties are shared by all methods; neither gives a model a future-dependent input. Errata §3.
4. **Errata to frozen and historical documents** (MATHEMATICAL_FORMULATION E-M1–E-M8; NOVELTY_VERIFICATION E-N1–E-N4) are recorded in `MANUSCRIPT_CONSISTENCY_ERRATA.md`; the originals are not edited.
5. **Test-scoring counters:** the neural guard counts calls; the heuristic value is a constant; neither records scratch smokes.
6. **Budgets:** CRAFT-R+A1 has the more generous budget (patience 10, up to 120 epochs). This is not evidence that the extra budget helped it. Per epoch, HKPR is slower than CRAFT-R+A1 on every dataset (Fig. 6c).
7. **Large binaries:** `LARGE_FILES.sha256` (937 files, 3.63 GB). Retrieval location to be provided by the authors.

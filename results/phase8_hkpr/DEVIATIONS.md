# Phase 8 deviations and refinements (logged before execution)

## D1 — 2026-12-20 ~02:00 IST — single allowed refinement: HKPR_ID

**Evidence that motivates it** (Stage S, validation-A, seed 0, from `stageS_results.csv`):
- The UCI gain of HKPR over IDENTITY_REMOVED is concentrated in the repeat stratum: M3 = +0.058.
- P3 says HKPR reaches the decayed repeat count only in the limit of a large self-match logit margin.
- TRACE, whose decayed recency counts this mirrors, still leads on UCI and Wikipedia (Phase 5 confirmation).

**Change:** HKPR_ID adds a learnable identity-match bias β_{l,h}·1[x_m = c] to the logits used **only inside the
HKPR partition**. It is not added to the attention softmax.
- It costs 4 trainable parameters (n_layers·H) and is initialized at β = 0, so it equals HKPR at initialization.
- Code is in `scripts/phase8b_hkpr_id.py`; `phase8_hkpr.py` is unchanged.
- Tests are in `tests/test_phase8b_hkpr_id.py`.

**Order of execution:**
1. Run after the frozen-HKPR Stage C queue finishes. The confirmation block is never used for this decision.
2. Screen on validation-A, seed 0, on uci, wikipedia and mooc. Compare against the same frozen controls
   (PARAM_MATCHED, IDENTITY_REMOVED) and against HKPR's Stage S rows.

**Rule for replacing HKPR as the primary method.** All three must hold:
- (a) HKPR_ID passes G-A, G-B and G-C.
- (b) HKPR_ID − HKPR ≥ +0.003 on ≥ 2 of 3 datasets.
- (c) No dataset has HKPR_ID − HKPR < −0.003.

If the rule passes, HKPR_ID receives its own Stage C (3 seeds × 4 datasets) and both methods are reported.
Otherwise HKPR stays primary and HKPR_ID is reported as a non-promoted refinement.

## Other notes

- Phase 5 CRAFT-R+A1 confirmation references were trained with patience 10, max 100–120 epochs. Phase 8 uses
  patience 8, max 100. The reference budget was the same or more generous.
- `tests/test_tpnet_stream.py` failures ("I/O operation on closed file") were already present in the uncommitted
  TPNet changes before Phase 8. They are unrelated to the Phase 8 code. Every other fast test passes.

## D2 — 2026-12-20 ~08:00 IST — history-time guard tolerance (Reddit)

The run `confirm_reddit_HKPR_s0` aborted on the HKPR strict-past guard. The cause is numerical, not a leak:
- CRAFT's sampler selects history with float64 `searchsorted` and excludes same-time events, but returns history
  times as float32 (`D:\R\CRAFT\utils\utils.py:380`).
- Reddit timestamps are fractional: 99.9% are non-integer and the smallest same-source gap is 0.001 s. CPU check:
  39 strictly-earlier events round to a time at or after their query in float32; 97 exact ties are correctly
  excluded. Wikipedia: 0 and 7 respectively.

The guard now allows one float32 ulp at the query time; such events get age 0, as before. Any later event still
aborts the run (`check_history_times`, tested). For uci, wikipedia and mooc the guard never fired and ages were
already clamped at 0, so completed runs are numerically unaffected. The failed run is kept as a logged failure,
and Reddit HKPR seed 0 is re-run.

## D3 — 2026-12-20 08:40 IST — queue reorder (scheduling only)

Reddit epochs take ~4.7 min, so six Reddit confirmation runs would take ~18 h. The queue parents were stopped; the running child, confirm_reddit_PARAM_MATCHED_s0, continued untouched. The remaining jobs were re-queued in this order: HKPR_ID screens (validation-A), Reddit HKPR seeds 0-2, Reddit PARAM_MATCHED seeds 1-2. No protocol change. The run of confirm_reddit_PARAM_MATCHED_s0 has no queue_ledger line because its parent was stopped; its metrics.json is authoritative.


## D4 — 2026-12-20 10:30 IST — added confirmation-grade ablations (additive)

HKPR_KERNEL_ONLY and HKPR_NODECAY are run on the confirmation block with seeds 0-2 on uci, wikipedia and mooc, after the preregistered Stage C. They form a separate ablation test family (HKPR minus ablation), with its own Holm correction. They are not used for any promotion decision. They upgrade M1/M2 from single-seed validation-A evidence to confirmation-block evidence.


## D5 — 2026-12-20 10:55 IST — seeds 3-4 (additive)

The project rule calls for seeds 0-4. HKPR, PARAM_MATCHED and CRAFT-R+A1 are extended to seeds 3 and 4 on uci, wikipedia and mooc. CRAFT-R+A1 uses exactly the Phase 5 settings (scripts/phase8_craft_ref.py: patience 10; max 100 epochs, 120 on MOOC). TRACE is effectively deterministic (seed sd <= 6e-4) and keeps its 3 Phase 5 seeds. Reddit stays at 3 seeds because each run takes ~2.5 h. The 3-seed preregistered Stage C result is reported first and unchanged. The 5-seed result is a robustness extension.



## D6 — 2026-12-20 21:30–22:40 IST — official held-out evaluation (approved)

Official validation/test evaluation was approved on 2026-12-20. The order of events:
1. `official/FREEZE.json` was written (sha256 c35a531c…) before any held-out access.
2. `official/PROTOCOL.md` was written and hashed.
3. The CRAFT reference test negatives were generated.

Implementation details that are fixed choices, not tuning:
- The HKPR initial time scales use the median timestamp gap of the **official** training split, under the frozen rule "scales × fit median gap".
- Selection uses full-catalogue MRR on the whole official validation split.
- The per-run wall-clock cap is raised to 8 h so that Reddit is not truncated. This is a resource limit, not a model setting.
- Trace query IDs keep the inherited label `official_train_event:<i>`. In official runs `<i>` is the full-stream event index.
- The STD protocol mirrors CRAFT's `evaluate_model_link_prediction_multi_negs`.

Smoke tests of the runner on CPU, with 1 epoch and a few steps, used a scratch directory. Their test scores were neither printed nor kept. They found two plumbing bugs, both fixed before any official GPU job: a missing trace offset and a result-path computation.


## D7 — 2026-12-20 22:00 IST — exploratory HKPR_RXM (approved, capped)

HKPR_RXM (`scripts/phase8c_rxm.py`) was preregistered in `RXM_PREREGISTRATION.md` before any run. The diagnosis behind it used inner-confirmation traces, so that block cannot be used for promoting it (see the disclosure in that file). HKPR stays the primary method.


## D8 — 2026-12-21 08:10 IST — audit notes after official seed 0

1. **The runner hash varies across heuristic rows.** `scripts/phase8_official.py` is the evaluation harness. It is not in the FREEZE set, and it is untracked in git. It was edited while the CPU heuristic runs (TRACE, LocalGlobal) were in progress. Their `metrics.json` files record three runner hashes: `a2268f9f…` (all uci rows, wikipedia LocalGlobal and wikipedia TRACE s0–s1), `8ce33017…` (wikipedia TRACE s2, mooc LocalGlobal, mooc TRACE s0) and `77bf7cc1…` (all later rows and every neural row). The edits were plumbing fixes on the neural path: the trace offset attributes and the relative result path (D6). They do not touch the heuristic scoring code. Within each dataset, the TRACE seeds agree across runner versions to the level of seed noise (uci sd < 6e-4). Equivalence check, 2026-12-21: (a) at AST level, every function on the heuristic path (`run_heuristic`, `_stream`, `midrank`, `standard_negatives`, `load_official`, `_check_split`, `verify_freeze`) is identical in all edit-reconstructed versions since 16:13 UTC, before the first heuristic run at 16:14:36 UTC. Only the CSV path string in `_append_result` changed later. (b) `scripts/phase8_runner_equivalence.py` re-streamed the official **validation** split only (test is never re-scored) with the current runner, for rows under each recorded hash (uci LG/TRACE s0, wiki TRACE/LG s0, mooc TRACE s0/s1). All six `val_fc_mrr` values were bit-identical to the recorded ones (`official/runner_equivalence_val_replay.json`). All rows share the same FREEZE hash and the same negatives hashes.
2. **HKPR_RXM is not promoted** (`rxm_decision.json`, 2026-12-21 03:46 IST). The selection-block deltas against HKPR were uci +0.0117 (threshold +0.020) and wikipedia +0.0016 (threshold +0.005). MOOC passed (+0.0017 ≥ −0.003). The fixed-weight control would not pass either: uci +0.0139, wikipedia +0.0008, mooc −0.0587. No RXM official job was queued. This is recorded as a negative finding: on the selection block, the learned repeat–explore gate recovers about the LocalGlobal level on UCI (0.451 vs LG 0.454), but does not exceed it.


## D9 — 2026-12-21 08:10–09:15 IST — deadline extension and exploratory work on development data (approved)

The deadline was extended to 2026-12-23 23:59 IST, and a stronger, mathematically justified alternative to HKPR_RXM was investigated, using development data only and no official test results. All work below uses the inner 70/15/15 split of official train. Official validation/test were not used, except where noted in item 5.

1. **Score dump** (`scripts/phase8d_dev_scores.py`, CPU, no training). The HKPR Stage C checkpoints were re-scored on the inner selection/confirmation blocks. All 18 recomputed MRRs (3 datasets × 3 seeds × 2 blocks) equal the recorded values bit-for-bit (`dev_pool/dump_log_*.jsonl`). TRACE was fitted on the inner fit block and streamed over the same blocks.
2. **Log-opinion pool of HKPR and TRACE: NEGATIVE.** Preregistered in `POOL_PREREGISTRATION.md` (sha256 453582ce…); scored by `scripts/phase8d_pool.py`; results in `pool_decision.json`. LOP2 vs TRACE: uci +0.0027 (threshold +0.005) and wikipedia +0.0007 (threshold +0.002), so it failed. The pool beats the better expert on all three datasets (CI > 0), but only marginally. The per-query errors of HKPR and TRACE correlate at 0.87 on uci and 0.93 on wikipedia.
3. **Reciprocity: not applicable.** The CRAFT loader gives sources and destinations disjoint ids on uci (0 of 1074 sources is also a destination). Reverse-edge excitation is therefore unavailable without changing the dataset encoding, which would be a protocol change. Not pursued.
4. **HKPR_R** (`scripts/phase8e_resid.py`): HKPR trained jointly on a causal TRACE offset, z = z_HKPR + β·o_TRACE, with 1 added parameter. Preregistered in `RESID_PREREGISTRATION.md` (sha256 3e46df76…), with a two-stage inner-confirmation screen. It does not modify any frozen file or any script the live queue imports. Checks:
   - 5 unit tests: nesting, the β-gradient identity and strict offset causality.
   - Integration check on the real uci harness (`phase8e/verify_uci.json`): the in-job offsets are bit-identical to the independent TRACE stream, and β = 0 reproduces HKPR logits exactly. Exactness needed the same CPU thread count; a thread-count mismatch had produced a 3.6e-6 float difference.
   - Two CPU smoke runs (1 epoch × 5 steps; scratch outputs deleted; the official smoke's test scores were not printed).

   The decision script `scripts/phase8e_decide.py` applies the criteria. On a pass, it writes `official/FREEZE_RESID.json` before any official HKPR_R job. Official HKPR_R jobs use `scripts/phase8e_official.py`, a wrapper that reuses the frozen runner's single-use test guard.
5. **Queue.** Stage 1 HKPR_R screen jobs (uci, wikipedia, mooc, seed 0) were inserted after `official_reddit_HKPR_s0`. This adds about 2.3 h before the remaining primary official jobs, and about 4.7 h more if Stage 1 passes. A follow-on queue (same jobs file and ledger, `--after-pid` of the original queue, cutoff 2026-12-23T17:30) runs any job that the original queue skips at its 2026-12-22T18:00 cutoff. A final finalize runs after it (`logs/official_finalize_final.log`). The 6-hour reserve before 2026-12-23 23:59 is kept. The original queue's own finalize waiter still runs when the original queue exits; its outputs are interim and are overwritten by the final finalize.
6. **Reporting scripts** were extended for a possible HKPR_R. `phase8_official_stats.py` gets the separate family "exploratory_R"; `phase8_official_report.py`, `make_tables.py` and `phase8_figures.py` get the exploratory label, palette slot 8, and sections for the pool and HKPR_R decisions. The report's ledger summary now treats a cutoff skip that later ran successfully as a success.
7. **Timing disclosure.** These directions were chosen after official seed-0 test results for HKPR and baselines had been seen. The choice was motivated by the inner gap diagnosis, which predates the official runs. The official seed-0 runs only confirmed that diagnosis. No hyperparameter of HKPR, HKPR_R or any baseline is set from official results.

## D10 — 2026-12-22 13:50 IST — HKPR_R negative; queue complete

1. **HKPR_R is not promoted** (`resid_decision_stage1.json`, decided 2026-12-21 10:25 IST; seed 0, inner confirmation block). Against TRACE: uci −0.0005, 95% CI [−0.0010, +0.0001] (threshold +0.005); wikipedia +0.0013, CI [+0.0005, +0.0021] (threshold +0.002). Both fail. mooc passes: +0.0130 over HKPR. HKPR_R beats HKPR on all three datasets (uci +0.029, wikipedia +0.015, mooc +0.013, all CI > 0). On uci and wikipedia it ends essentially at TRACE's level, with learned β ≈ 0.99. On mooc, β is 0.45. Stage 2 did not run. No FREEZE_RESID.json was written, and no official HKPR_R job ran. This is a preserved negative finding.
2. **Queue finished.** All 47 jobs in `official/jobs_official.json` have returncode 0 in `queue2_ledger.jsonl`. The last job ended 2026-12-22 13:21 IST; no cutoff skips. The final finalize ran at 13:22–13:23 IST.
3. **Integrity re-check (52 official rows, at the time).** Every row has `official_test_scored_times` = 1, a single `freeze_sha256` (FREEZE.json c35a531c…), and one `standard_negatives_sha256` per dataset (13 rows each).

## D11 — 2026-12-22 13:50–15:00 IST — five-seed extension, robustness, novelty correction (approved)

1. **Seeds 3–4 (extension).** PROTOCOL.md already allowed seeds 3 and 4 "if time allows". They were run for every stochastic method: HKPR, CRAFT-R+A1, PARAM_MATCHED and TRACE. LocalGlobal is deterministic and has one run.
   - They use the frozen runner and FREEZE.json unchanged: no hyperparameter changes and no new code on the run path.
   - Queue: `official/jobs_official_s34.json` with ledger `official/queue_s34_ledger.jsonl`; cutoff 2026-12-23T17:30 IST. Jobs run seed by seed and are ordered uci → wikipedia → mooc → reddit, so a cutoff can only drop the last seed-4 Reddit jobs.
   - A waiter re-runs `phase8_official_finalize.py` when the queue exits.
2. **Primary vs extension separation.** `phase8_official_stats.py` now restricts the primary files (`official_summary.csv`, `official_paired_tests.csv`) to seeds 0–2. `--extension` writes `*_s5.csv` for seeds 0–4. `phase8_buckets.py --scope official` also uses seeds 0–2.
   - Before the first seed-3 row existed, the new primary output was byte-identical to the previous files (diff count 0).
3. **Robustness analysis** (`scripts/phase8_robustness.py` → `official/robustness*.csv`). It covers block-count sensitivity (K = 5/10/20/50), 10 chronological time blocks, per-seed signs and leave-one-seed-out. It reads only saved per-query RR, with no re-scoring.
   - At K = 10 it reproduces the primary deltas exactly and the CIs to 6e-17.
   - One sign is not stable over K: wikipedia STD, HKPR − CRAFT-R+A1, where the CI upper bound is about 0.
4. **Reporting additions:**
   - `scripts/phase8_screens_csv.py` (exploratory screens → CSV);
   - new tables `phase8_official_robustness.tex`, `phase8_exploratory_screens.tex` and `phase8_official_paired_s5.tex`;
   - figures `fig_time_blocks_official`, `fig_exploratory_screens` and `fig_seed_extension`;
   - `scripts/phase8_final_report.py` → `FINAL_REPORT.md`, which re-hashes the freeze and audits every official run at generation time.
   - The architecture figure is now opt-in (`--architecture`), because architecture diagrams were deferred at that stage. The earlier `fig_architecture_hkpr.*` files remain on disk (not deleted) and are not referenced by the final report.
5. **Novelty correction.** `NOVELTY_VERIFICATION.md` claimed (2026-12-20) that no peer-reviewed record of CRAFT exists. That was wrong. CRAFT is NeurIPS 2025, doi:10.52202/085713-0084 (Crossref-verified today), consistent with the Phase 7 record. The novelty check was extended to SLRC, Chorus, M2DNE, Know-Evolve, DyRep, THP and SAHP, and the claim boundary was narrowed accordingly.

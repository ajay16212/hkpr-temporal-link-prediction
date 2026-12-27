# Phase 8 final report — HKPR (Hawkes-kernel partition readout)

Generated 2026-12-23T17:53 by `scripts/phase8_final_report.py` from `official/official_summary.csv`, `official_paired_tests.csv`, `robustness.csv`, `official_paired_tests_s5.csv` and `exploratory_screens.csv`. Every number is read from those files. Protocol: `official/PROTOCOL.md`. Deviations: `DEVIATIONS.md`. Novelty: `NOVELTY_VERIFICATION.md`. Audit: `AUDIT_FINAL.md`.

**Evidence hierarchy.**
1. *Primary, preregistered:* official test, seeds 0–2, FC and STD reported separately.
2. *Secondary five-seed robustness extension:* seeds 0–4, run after the primary analysis was fixed and reported separately. Seeds 0–4 contain seeds 0–2, so it is not an independent replication. It never replaces the primary verdicts.
3. *Development-only:* inner blocks of the official training prefix (ablations, exploratory screens). No exploratory candidate had a formal official evaluation; a scratch smoke test is disclosed in §8.

FC = full-catalogue MRR (every destination a candidate, mid-rank ties). STD = CRAFT reference protocol (100 shared negatives). **FC and STD are never compared with each other.**

## 1. Primary result: official test, seeds 0–2

### FC: mean test MRR ± SD over seeds

| Dataset | HKPR | CRAFT-R+A1 | PARAM_MATCHED | TRACE | LocalGlobal |
|---|---:|---:|---:|---:|---:|
| uci | 0.4402 ± 0.0050 (n=3) | 0.3704 ± 0.0141 (n=3) | 0.3670 ± 0.0143 (n=3) | 0.4767 ± 0.0006 (n=3) | 0.4728 (n=1) |
| wikipedia | 0.8201 ± 0.0005 (n=3) | 0.8126 ± 0.0018 (n=3) | 0.8146 ± 0.0005 (n=3) | 0.8330 ± 0.0002 (n=3) | 0.8206 (n=1) |
| mooc | 0.6731 ± 0.0016 (n=3) | 0.6199 ± 0.0049 (n=3) | 0.6507 ± 0.0024 (n=3) | 0.5082 ± 0.0011 (n=3) | 0.3253 (n=1) |
| reddit | 0.7633 ± 0.0004 (n=3) | 0.7564 ± 0.0001 (n=3) | 0.7608 ± 0.0006 (n=3) | 0.7547 ± 0.0006 (n=3) | 0.7173 (n=1) |

### STD: mean test MRR ± SD over seeds

| Dataset | HKPR | CRAFT-R+A1 | PARAM_MATCHED | TRACE | LocalGlobal |
|---|---:|---:|---:|---:|---:|
| uci | 0.6467 ± 0.0044 (n=3) | 0.6494 ± 0.0056 (n=3) | 0.6487 ± 0.0069 (n=3) | 0.7326 ± 0.0004 (n=3) | 0.7195 (n=1) |
| wikipedia | 0.8881 ± 0.0019 (n=3) | 0.8891 ± 0.0017 (n=3) | 0.8904 ± 0.0002 (n=3) | 0.9060 ± 0.0001 (n=3) | 0.8922 (n=1) |
| mooc | 0.7101 ± 0.0012 (n=3) | 0.6622 ± 0.0048 (n=3) | 0.6898 ± 0.0023 (n=3) | 0.5559 ± 0.0012 (n=3) | 0.3506 (n=1) |
| reddit | 0.9007 ± 0.0002 (n=3) | 0.8979 ± 0.0004 (n=3) | 0.8994 ± 0.0002 (n=3) | 0.9006 ± 0.0001 (n=3) | 0.8778 (n=1) |

### Paired comparisons: HKPR − baseline

Seed-averaged per-query RR; contiguous 10-block bootstrap with 2000 resamples; Holm within dataset × protocol.

| Dataset | Protocol | Baseline | ΔMRR | 95% CI | p Holm | Verdict | Robust over K∈{5,10,20,50} | Time blocks > 0 | Seeds > 0 |
|---|---|---|---:|---|---:|---|---|---:|---:|
| mooc | FC | CRAFT-R+A1 | 0.0533 | [0.0502, 0.0563] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| mooc | FC | PARAM_MATCHED | 0.0224 | [0.0207, 0.0243] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| mooc | FC | TRACE | 0.1649 | [0.1355, 0.1936] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| mooc | FC | LocalGlobal | 0.3478 | [0.3142, 0.3797] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| mooc | STD | CRAFT-R+A1 | 0.0480 | [0.0444, 0.0514] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| mooc | STD | PARAM_MATCHED | 0.0203 | [0.0183, 0.0224] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| mooc | STD | TRACE | 0.1542 | [0.1235, 0.1835] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| mooc | STD | LocalGlobal | 0.3595 | [0.3243, 0.3926] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| reddit | FC | CRAFT-R+A1 | 0.0069 | [0.0062, 0.0076] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| reddit | FC | PARAM_MATCHED | 0.0025 | [0.0018, 0.0030] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| reddit | FC | TRACE | 0.0086 | [0.0075, 0.0098] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| reddit | FC | LocalGlobal | 0.0460 | [0.0442, 0.0481] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| reddit | STD | CRAFT-R+A1 | 0.0028 | [0.0023, 0.0034] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| reddit | STD | PARAM_MATCHED | 0.0013 | [0.0009, 0.0018] | 0.0020 | HKPR higher | True | 9/10 | 3/3 |
| reddit | STD | TRACE | 0.0001 | [-0.0008, 0.0009] | 0.8840 | no significant difference | True | 5/10 | 2/3 |
| reddit | STD | LocalGlobal | 0.0229 | [0.0207, 0.0251] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| uci | FC | CRAFT-R+A1 | 0.0698 | [0.0592, 0.0793] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| uci | FC | PARAM_MATCHED | 0.0733 | [0.0629, 0.0818] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| uci | FC | TRACE | -0.0365 | [-0.0396, -0.0332] | 0.0020 | HKPR lower | True | 0/10 | 0/3 |
| uci | FC | LocalGlobal | -0.0325 | [-0.0365, -0.0284] | 0.0020 | HKPR lower | True | 0/10 | 0/3 |
| uci | STD | CRAFT-R+A1 | -0.0027 | [-0.0068, 0.0010] | 0.3040 | no significant difference | True | 3/10 | 1/3 |
| uci | STD | PARAM_MATCHED | -0.0020 | [-0.0059, 0.0015] | 0.3040 | no significant difference | True | 4/10 | 1/3 |
| uci | STD | TRACE | -0.0859 | [-0.0917, -0.0810] | 0.0020 | HKPR lower | True | 0/10 | 0/3 |
| uci | STD | LocalGlobal | -0.0728 | [-0.0772, -0.0686] | 0.0020 | HKPR lower | True | 0/10 | 0/3 |
| wikipedia | FC | CRAFT-R+A1 | 0.0075 | [0.0056, 0.0090] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| wikipedia | FC | PARAM_MATCHED | 0.0054 | [0.0040, 0.0068] | 0.0020 | HKPR higher | True | 10/10 | 3/3 |
| wikipedia | FC | TRACE | -0.0130 | [-0.0149, -0.0110] | 0.0020 | HKPR lower | True | 0/10 | 0/3 |
| wikipedia | FC | LocalGlobal | -0.0006 | [-0.0021, 0.0009] | 0.4180 | no significant difference | True | 4/10 | 1/3 |
| wikipedia | STD | CRAFT-R+A1 | -0.0010 | [-0.0020, 0.0001] | 0.0690 | no significant difference | False | 3/10 | 1/3 |
| wikipedia | STD | PARAM_MATCHED | -0.0023 | [-0.0035, -0.0012] | 0.0020 | HKPR lower | True | 1/10 | 0/3 |
| wikipedia | STD | TRACE | -0.0178 | [-0.0200, -0.0156] | 0.0020 | HKPR lower | True | 0/10 | 0/3 |
| wikipedia | STD | LocalGlobal | -0.0041 | [-0.0066, -0.0018] | 0.0020 | HKPR lower | True | 0/10 | 0/3 |

### Verdict tally (mechanical)

- **FC, HKPR higher** (12): mooc vs CRAFT-R+A1, mooc vs PARAM_MATCHED, mooc vs TRACE, mooc vs LocalGlobal, reddit vs CRAFT-R+A1, reddit vs PARAM_MATCHED, reddit vs TRACE, reddit vs LocalGlobal, uci vs CRAFT-R+A1, uci vs PARAM_MATCHED, wikipedia vs CRAFT-R+A1, wikipedia vs PARAM_MATCHED
- **FC, no significant difference** (1): wikipedia vs LocalGlobal
- **FC, HKPR lower** (3): uci vs TRACE, uci vs LocalGlobal, wikipedia vs TRACE
- **STD, HKPR higher** (7): mooc vs CRAFT-R+A1, mooc vs PARAM_MATCHED, mooc vs TRACE, mooc vs LocalGlobal, reddit vs CRAFT-R+A1, reddit vs PARAM_MATCHED, reddit vs LocalGlobal
- **STD, no significant difference** (4): reddit vs TRACE, uci vs CRAFT-R+A1, uci vs PARAM_MATCHED, wikipedia vs CRAFT-R+A1
- **STD, HKPR lower** (5): uci vs TRACE, uci vs LocalGlobal, wikipedia vs PARAM_MATCHED, wikipedia vs TRACE, wikipedia vs LocalGlobal

## 2. Five-seed extension (seeds 0–4): secondary robustness evidence (Fig. 7)

This is not the primary analysis. The preregistered verdicts are those of §1.

Changes of verdict relative to the three-seed primary analysis are listed. Seed counts (a/b) show what was available at generation time.

| Dataset | Protocol | Baseline | Seeds (a/b) | ΔMRR (5-seed) | 95% CI | p Holm | Verdict (5-seed) | Verdict (3-seed) |
|---|---|---|---|---:|---|---:|---|---|
| mooc | FC | CRAFT-R+A1 | 5/5 | 0.0552 | [0.0523, 0.0578] | 0.0020 | HKPR higher | HKPR higher |
| mooc | FC | PARAM_MATCHED | 5/5 | 0.0230 | [0.0215, 0.0247] | 0.0020 | HKPR higher | HKPR higher |
| mooc | FC | TRACE | 5/5 | 0.1667 | [0.1379, 0.1948] | 0.0020 | HKPR higher | HKPR higher |
| mooc | FC | LocalGlobal | 5/1 | 0.3494 | [0.3167, 0.3806] | 0.0020 | HKPR higher | HKPR higher |
| mooc | STD | CRAFT-R+A1 | 5/5 | 0.0498 | [0.0464, 0.0528] | 0.0020 | HKPR higher | HKPR higher |
| mooc | STD | PARAM_MATCHED | 5/5 | 0.0207 | [0.0190, 0.0225] | 0.0020 | HKPR higher | HKPR higher |
| mooc | STD | TRACE | 5/5 | 0.1559 | [0.1258, 0.1847] | 0.0020 | HKPR higher | HKPR higher |
| mooc | STD | LocalGlobal | 5/1 | 0.3610 | [0.3267, 0.3935] | 0.0020 | HKPR higher | HKPR higher |
| reddit | FC | CRAFT-R+A1 | 5/5 | 0.0068 | [0.0061, 0.0076] | 0.0020 | HKPR higher | HKPR higher |
| reddit | FC | PARAM_MATCHED | 5/5 | 0.0024 | [0.0020, 0.0027] | 0.0020 | HKPR higher | HKPR higher |
| reddit | FC | TRACE | 5/5 | 0.0086 | [0.0075, 0.0098] | 0.0020 | HKPR higher | HKPR higher |
| reddit | FC | LocalGlobal | 5/1 | 0.0461 | [0.0442, 0.0482] | 0.0020 | HKPR higher | HKPR higher |
| reddit | STD | CRAFT-R+A1 | 5/5 | 0.0027 | [0.0022, 0.0033] | 0.0020 | HKPR higher | HKPR higher |
| reddit | STD | PARAM_MATCHED | 5/5 | 0.0013 | [0.0010, 0.0016] | 0.0020 | HKPR higher | HKPR higher |
| reddit | STD | TRACE | 5/5 | 0.0001 | [-0.0006, 0.0009] | 0.7210 | no significant difference | no significant difference |
| reddit | STD | LocalGlobal | 5/1 | 0.0230 | [0.0209, 0.0251] | 0.0020 | HKPR higher | HKPR higher |
| uci | FC | CRAFT-R+A1 | 5/5 | 0.0758 | [0.0656, 0.0849] | 0.0020 | HKPR higher | HKPR higher |
| uci | FC | PARAM_MATCHED | 5/5 | 0.0777 | [0.0680, 0.0862] | 0.0020 | HKPR higher | HKPR higher |
| uci | FC | TRACE | 5/5 | -0.0363 | [-0.0392, -0.0333] | 0.0020 | HKPR lower | HKPR lower |
| uci | FC | LocalGlobal | 5/1 | -0.0320 | [-0.0359, -0.0275] | 0.0020 | HKPR lower | HKPR lower |
| uci | STD | CRAFT-R+A1 | 5/5 | 0.0000 | [-0.0033, 0.0030] | 0.9810 | no significant difference | no significant difference |
| uci | STD | PARAM_MATCHED | 5/5 | 0.0019 | [-0.0013, 0.0047] | 0.4960 | no significant difference | no significant difference |
| uci | STD | TRACE | 5/5 | -0.0852 | [-0.0914, -0.0803] | 0.0020 | HKPR lower | HKPR lower |
| uci | STD | LocalGlobal | 5/1 | -0.0716 | [-0.0765, -0.0666] | 0.0020 | HKPR lower | HKPR lower |
| wikipedia | FC | CRAFT-R+A1 | 5/5 | 0.0074 | [0.0056, 0.0090] | 0.0020 | HKPR higher | HKPR higher |
| wikipedia | FC | PARAM_MATCHED | 5/5 | 0.0058 | [0.0043, 0.0070] | 0.0020 | HKPR higher | HKPR higher |
| wikipedia | FC | TRACE | 5/5 | -0.0120 | [-0.0140, -0.0102] | 0.0020 | HKPR lower | HKPR lower |
| wikipedia | FC | LocalGlobal | 5/1 | 0.0003 | [-0.0012, 0.0017] | 0.7390 | no significant difference | no significant difference |
| wikipedia | STD | CRAFT-R+A1 | 5/5 | -0.0004 | [-0.0013, 0.0006] | 0.4300 | no significant difference | no significant difference |
| wikipedia | STD | PARAM_MATCHED | 5/5 | -0.0012 | [-0.0022, -0.0001] | 0.0740 | no significant difference | HKPR lower |
| wikipedia | STD | TRACE | 5/5 | -0.0166 | [-0.0188, -0.0143] | 0.0020 | HKPR lower | HKPR lower |
| wikipedia | STD | LocalGlobal | 5/1 | -0.0028 | [-0.0055, -0.0005] | 0.0300 | HKPR lower | HKPR lower |

Verdicts that differ between the 3-seed and the 5-seed analysis: 1.

## 3. Mechanism ablation: development data (inner confirmation, FC, seeds 0–2)

HKPR_NODECAY uses a uniform kernel and has no θ. HKPR_KERNEL_ONLY sets φ = 0, keeping κ and the indicator. Not run on Reddit.

| Dataset | HKPR − ablation | ΔMRR | 95% CI | p Holm | Verdict |
|---|---|---:|---|---:|---|
| uci | HKPR_KERNEL_ONLY | 0.0408 | [0.0333, 0.0487] | 0.0030 | HKPR higher |
| uci | HKPR_NODECAY | 0.0222 | [0.0153, 0.0291] | 0.0030 | HKPR higher |
| wikipedia | HKPR_KERNEL_ONLY | 0.0132 | [0.0117, 0.0145] | 0.0030 | HKPR higher |
| wikipedia | HKPR_NODECAY | 0.0141 | [0.0123, 0.0162] | 0.0030 | HKPR higher |
| mooc | HKPR_KERNEL_ONLY | 0.0056 | [0.0044, 0.0067] | 0.0030 | HKPR higher |
| mooc | HKPR_NODECAY | 0.0663 | [0.0599, 0.0721] | 0.0030 | HKPR higher |

## 4. Model size and training cost (official runs, seeds 0–4)

Added parameters are relative to CRAFT-R+A1 on the same dataset. The training time is the training loop only (`train_seconds`): it excludes validation-based selection and the test scoring. Values are mean ± SD over seeds. TRACE and LocalGlobal have no gradient training.

| Dataset | Method | Added parameters | Seeds | Epochs | Training time (s) | Seconds / epoch |
|---|---|---:|---:|---:|---:|---:|
| uci | CRAFT-R+A1 | 0 | 5 | 20.4 ± 1.1 | 680 ± 38 | 33.3 ± 0.0 |
| uci | PARAM_MATCHED | 10,752 | 5 | 18.2 ± 1.3 | 709 ± 52 | 39.0 ± 0.1 |
| uci | HKPR | 3,075 | 5 | 14.4 ± 1.3 | 583 ± 54 | 40.5 ± 0.0 |
| wikipedia | CRAFT-R+A1 | 0 | 5 | 21.8 ± 4.9 | 1310 ± 293 | 60.1 ± 0.0 |
| wikipedia | PARAM_MATCHED | 10,752 | 5 | 24.4 ± 4.7 | 1725 ± 331 | 70.7 ± 0.2 |
| wikipedia | HKPR | 3,075 | 5 | 13.8 ± 2.3 | 1002 ± 164 | 72.6 ± 0.1 |
| mooc | CRAFT-R+A1 | 0 | 5 | 73.2 ± 23.4 | 1618 ± 516 | 22.1 ± 0.0 |
| mooc | PARAM_MATCHED | 10,752 | 5 | 72.2 ± 7.7 | 2765 ± 286 | 38.3 ± 0.4 |
| mooc | HKPR | 3,075 | 5 | 54.8 ± 8.2 | 1600 ± 262 | 29.2 ± 0.4 |
| reddit | CRAFT-R+A1 | 0 | 5 | 34.2 ± 7.4 | 8850 ± 1872 | 258.9 ± 1.0 |
| reddit | PARAM_MATCHED | 10,752 | 5 | 29.4 ± 4.6 | 8993 ± 1409 | 305.9 ± 0.2 |
| reddit | HKPR | 3,075 | 5 | 19.8 ± 0.8 | 6228 ± 264 | 314.6 ± 0.5 |

## 5. Exploratory refinements: development data only, none promoted

| Candidate | Block | Dataset | Reference | ΔMRR | 95% CI | Threshold | Met |
|---|---|---|---|---:|---|---:|---|
| HKPR_RXM | inner selection, seed 0 | uci | HKPR | 0.0117 | — | 0.0200 | no |
| HKPR_RXM | inner selection, seed 0 | wikipedia | HKPR | 0.0016 | — | 0.0050 | no |
| HKPR_RXM | inner selection, seed 0 | mooc | HKPR | 0.0017 | — | -0.0030 | yes |
| LOP2 | inner confirmation, seeds 0-2 | uci | TRACE | 0.0027 | [0.0022, 0.0033] | 0.0050 | no |
| LOP2 | inner confirmation, seeds 0-2 | wikipedia | TRACE | 0.0007 | [0.0002, 0.0013] | 0.0020 | no |
| LOP2 | inner confirmation, seeds 0-2 | mooc | HKPR | 0.0046 | [0.0011, 0.0092] | -0.0030 | yes |
| HKPR_R | inner confirmation, seed 0 | uci | TRACE | -0.0005 | [-0.0010, 0.0001] | 0.0050 | no |
| HKPR_R | inner confirmation, seed 0 | wikipedia | TRACE | 0.0013 | [0.0005, 0.0021] | 0.0020 | no |
| HKPR_R | inner confirmation, seed 0 | mooc | HKPR | 0.0130 | [0.0024, 0.0275] | -0.0030 | yes |

Each candidate needed every dataset to meet its criterion. None did, so none was frozen or formally evaluated on the official test, and no official result exists for any of them. These are preserved negative findings (DEVIATIONS D7–D10).

## 6. Integrity checks (recomputed at generation time)

- FREEZE.json: 21 frozen files re-hashed now; mismatches: 0.
- Official runs: 84; test-scored-times distribution {1: 84}; distinct freeze records 1; negatives hashes per dataset {'mooc': 1, 'reddit': 1, 'uci': 1, 'wikipedia': 1}; per-query RR files disagreeing with the CSV: 0.
- Learner isolation: no injection times or types, and no segment boundaries. Phase 8 uses real streams only, with no injected drift.

## 7. Claim boundary and novelty

See `NOVELTY_VERIFICATION.md` (updated 2026-12-22). CRAFT is a peer-reviewed NeurIPS 2025 paper (doi:10.52202/085713-0084). Hawkes intensities for temporal links (HTNE, M2DNE, Know-Evolve, DyRep), repeat consumption (SLRC), attention-parameterised intensities (THP, SAHP) and unnormalised target attention (DIN) are prior work. The claim is restricted to the specific diagnosis and readout for the CRAFT-R ranker, with the evidence in §1.

## 8. Limitations (stated in the manuscript)

- The verdict tally in §1 is the result; no wording elsewhere may be stronger.
- TRACE, a non-neural conditional-logit ranker over causal count features, is stronger than HKPR on the datasets listed as 'HKPR lower' vs TRACE in §1. Three preregistered attempts to close that gap failed (§5).
- Significant primary losses (HKPR lower, seeds 0–2), from the tally: FC: uci vs TRACE, uci vs LocalGlobal, wikipedia vs TRACE; STD: uci vs TRACE, uci vs LocalGlobal, wikipedia vs PARAM_MATCHED, wikipedia vs TRACE, wikipedia vs LocalGlobal. Not significantly different: FC: wikipedia vs LocalGlobal; STD: reddit vs TRACE, uci vs CRAFT-R+A1, uci vs PARAM_MATCHED, wikipedia vs CRAFT-R+A1.
- LocalGlobal is deterministic and has one run; its seed column pairs that run with each HKPR seed.
- Statistics: paired per-query RR difference after seed averaging; contiguous 10-block bootstrap (`np.array_split`, 2000 resamples, `default_rng(0)`), percentile 95% CI; two-sided p = 2·min(tail share), floored at 1/2000; Holm within dataset × protocol (official; FC primary, STD secondary) and across 4 datasets × 3 comparisons (development Stage C). Significant = CI excludes 0 and p_Holm < 0.05. Not significant does not mean equivalent.
- Bootstrap CIs resample time blocks of seed-averaged per-query RR. They condition on the trained seeds and do not propagate seed variance; seed-level signs are reported alongside.
- UCI and Wikipedia gaps (associations, not causes), from `bucket_decomposition_official.csv` and `robustness.csv`:
  - uci FC vs TRACE: bucket contributions sum to -0.0365. The most negative is *rank1_4* (share 0.235; MRR HKPR 0.3302 vs TRACE 0.4421; contribution -0.0263); the most positive is *rank5+* (0.0011). Time blocks with HKPR ahead: 0/10.
  - uci FC vs LocalGlobal: bucket contributions sum to -0.0325. The most negative is *rank1_4* (share 0.235; MRR HKPR 0.3302 vs LocalGlobal 0.3974; contribution -0.0158); the most positive is *rank5+* (0.0009). Time blocks with HKPR ahead: 0/10.
  - wikipedia FC vs TRACE: bucket contributions sum to -0.0130. The most negative is *rank1_4* (share 0.088; MRR HKPR 0.4715 vs TRACE 0.5479; contribution -0.0067); the most positive is *cold* (0.0000). Time blocks with HKPR ahead: 0/10.
- Four datasets. The baseline set is incomplete: CRAFT-R+A1, TRACE, LocalGlobal and PARAM_MATCHED, a larger-capacity control (+10,752 vs +3,075 parameters), not an exactly parameter-matched one. No universal superiority or state-of-the-art claim is made.
- The mechanism ablations (§3) were run on development data for UCI, Wikipedia and MOOC only; Reddit was not run.
- Training budgets are not identical: CRAFT-R+A1 uses its published patience and epoch cap, which are larger on MOOC (patience 10 and up to 120 epochs, against 8 and 100). The baseline therefore had a more generous budget; this is not evidence that the extra budget helped it (AUDIT_FINAL.md).
- The official runner is outside the 21-file freeze set. It is covered by an AST check and a bit-identical validation replay (DEVIATIONS D8).
- Test-scoring counters: the neural path counts and guards calls (`STATE['test_scored']`); the heuristic path writes `official_test_scored_times = 1` as a constant (the code streams the test split once). Neither records scratch smoke runs.
- Scratch smoke tests (DEVIATIONS D6, D9.4): CPU runs of the official code path (HKPR and PARAM_MATCHED before their formal runs; the HKPR_R wrapper) scored the official test split in memory. Scores were not printed and outputs were deleted; they cannot be reconstructed and are not used (`MANUSCRIPT_CONSISTENCY_ERRATA.md` §2).
- STD from sigmoid scores vs raw logits: per-query RR identical in 60 of 60 runs with logit RR files (recomputed now).
- Timing of exploratory directions: the log-opinion pool and HKPR_R were chosen after official seed-0 test results had been seen (DEVIATIONS D9.7). Neither was promoted or formally evaluated on the official test (one scratch HKPR_R smoke, above).

- Training budgets differ (from `official/training_budgets.csv`): mooc CRAFT-R+A1: patience 10, max 120, epochs 55–113 (patience); mooc HKPR: patience 8, max 100, epochs 48–69 (patience); mooc PARAM_MATCHED: patience 8, max 100, epochs 66–82 (patience); reddit CRAFT-R+A1: patience 10, max 100, epochs 28–47 (patience); reddit HKPR: patience 8, max 100, epochs 19–21 (patience); reddit PARAM_MATCHED: patience 8, max 100, epochs 23–33 (patience); uci CRAFT-R+A1: patience 10, max 100, epochs 19–22 (patience); uci HKPR: patience 8, max 100, epochs 13–16 (patience); uci PARAM_MATCHED: patience 8, max 100, epochs 17–20 (patience); wikipedia CRAFT-R+A1: patience 10, max 100, epochs 17–29 (patience); wikipedia HKPR: patience 8, max 100, epochs 11–16 (patience); wikipedia PARAM_MATCHED: patience 8, max 100, epochs 19–31 (patience).
- Run configuration records: 60 of 60 neural runs have stale config.yaml text in 6 fields (candidate_scope, model_input_scope, official_test_labels_used, official_test_partition_exposed_to_model, official_test_partition_scored, split); effective values come from metrics.json; violations: 0. Originals are unmodified; see `CONFIG_RECONCILIATION.md`.
- Heuristic run records: 24 heuristic run folders; 8 have a queue-ledger entry; the other 16 (CPU, run directly) have no ledger entry or stdout log. Their records are metrics.json and the saved RR arrays per run, plus heuristic.log (16 summary lines).
- Not run: Reddit mechanism ablations; external neural baselines beyond CRAFT-R+A1 and PARAM_MATCHED (e.g. TGN, DyGFormer, TPNet) under this protocol. These gaps are reported, not filled.
- All deviations and limitations are consolidated in `DEVIATIONS_AND_LIMITATIONS_CONSOLIDATED.md` (the original `DEVIATIONS.md` is unchanged).

## 9. Artefacts

- Tables (generated by `scripts/make_tables.py --phase8`): `results/phase8_hkpr/tables/`.
- Figures (generated by `scripts/phase8_figures.py`, `phase8_fig1_drawio.py`, `phase8_fig2_drawio.py`, exported by `phase8_export_drawio.py`). Main manuscript: `results/phase8_hkpr/figures/main/` (Figs. 1–8; Fig. 7 is the five-seed extension, secondary to the preregistered three-seed analysis of Fig. 3). Appendix: `figures/appendix/` (Figs. A1–A4, development data only). Editable draw.io sources: `figures/architecture_src/`. Superseded versions: `figures/archive/`. See `figures/FIGURE_MANIFEST.md`, `FIGURE_CAPTIONS.md` and `FIGURE_QUALITY_AUDIT.md`.
- Reproducibility: `REPRODUCIBILITY_MANIFEST.md`; Git snapshot plan: `GIT_SNAPSHOT_PLAN.md`; manuscript checklist: `MANUSCRIPT_READINESS_CHECKLIST.md`.


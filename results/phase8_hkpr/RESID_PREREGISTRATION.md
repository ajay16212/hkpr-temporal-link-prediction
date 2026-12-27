# Phase 8e — HKPR trained jointly on a causal TRACE offset (HKPR_R; exploratory)

Written 2026-12-21 and hashed at 09:13 IST, before any HKPR_R training. The only exception is two CPU smoke runs of 1 epoch × 5 steps, written to a scratch directory that was then deleted. Their selection/test scores were not printed or used. User instruction of 2026-12-21: investigate a stronger, mathematically justified alternative to the failed HKPR_RXM using development data only, aiming to outperform TRACE while preserving HKPR's strengths. HKPR stays the primary method. HKPR_R is reported as exploratory.

## Evidence that motivated it (development data; inner confirmation block, 3 seeds)
- The post-hoc log-opinion pool of HKPR and TRACE (POOL_PREREGISTRATION.md) **failed**: uci +0.0027 and wikipedia +0.0007 over TRACE, against thresholds of +0.005 and +0.002. Its fitted HKPR weight on uci was only 0.06–0.15.
- The two experts' per-query errors are strongly correlated: Pearson r of per-query RR is 0.87 on uci and 0.93 on wikipedia (0.39 on mooc). On uci, all of TRACE's lead lies in repeat-pair queries (70% of queries: HKPR 0.632, TRACE 0.673). New-pair queries score about 0.02 for both.
- Reciprocity (reverse-edge excitation) cannot be used: the CRAFT loader gives sources and destinations disjoint ids (0 of 1074 uci sources is also a destination).

## Method (scripts/phase8e_resid.py; frozen at the sha256 recorded in the decision file)
z(c) = z_HKPR(c) + β·o(c). Here o is TRACE's standardised linear score, fitted on the harness's training split. It is replayed causally from an empty state, and each timestamp group is scored before reveal (tests/test_phase8e_resid.py). The training objective, candidate set, selection rule, epochs, patience, seeds and all HKPR hyperparameters are unchanged from frozen HKPR. β is initialised to 1 and is the only added parameter. Verification (`phase8e/verify_uci.json`): the in-job offsets are bit-identical to the independently streamed TRACE scores, and β = 0 reproduces HKPR's logits exactly.

## Protocol
Inner 70/15/15 split of official train. Fit on the inner fit block, select on the selection block (va) by full-catalogue MRR, and score once on the inner confirmation block (vb). vb was already used for diagnosis and for the pool probe; this is disclosed. Official validation and test are not used.

## Criteria
References: frozen HKPR Stage C runs and TRACE scored on vb with the same seed (`dev_pool/`).

**Stage 1 (seed 0).** Continue to Stage 2 only if all of the following hold:
- uci: HKPR_R − TRACE ≥ +0.005
- wikipedia: HKPR_R − TRACE ≥ +0.002
- mooc: HKPR_R − HKPR ≥ −0.003

**Stage 2 (seeds 0, 1, 2).** On seed-averaged per-query RR, with the paired contiguous 10-block bootstrap (2000 resamples):
- uci: mean Δ vs TRACE ≥ +0.005, with CI lower bound > 0
- wikipedia: mean Δ vs TRACE ≥ +0.002, with CI lower bound > 0
- mooc: mean Δ vs HKPR ≥ −0.003

Secondary, reported but not gating: HKPR_R vs the post-hoc pool LOP2.

## If promoted
`official/FREEZE_RESID.json` is written first. Official jobs follow for HKPR_R, seeds 0–2, on uci, wikipedia, mooc and reddit, with the identical official protocol (train on official train, select on official validation, score test once, FC and STD separately). They are reported separately as **HKPR_R (exploratory)**, in a separate exploratory test family. If HKPR_R is not promoted, it is a negative finding. No novelty is claimed for the product-of-experts or offset form.

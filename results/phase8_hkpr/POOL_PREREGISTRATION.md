# Phase 8d — logarithmic opinion pool of HKPR and TRACE (exploratory, development data only)

Written 2026-12-21, 08:16 IST. At this time only the HKPR and TRACE per-block MRRs were known, and no pool score existed. The user approved investigating a stronger alternative to the failed HKPR_RXM on development data only, with an extended deadline of 2026-12-23 23:59 IST. HKPR stays the primary method.

## Why the mixture failed (diagnosis, inner data)
HKPR_RXM used an *arithmetic* mixture whose repeat expert ranked by recency only, which is LocalGlobal's local order. A mixture's ranking of the history set can be no better than its best expert there. Its UCI ceiling was therefore about LocalGlobal's (0.454 on the selection block), and it reached 0.451. TRACE's advantage on ranks 1–4 (UCI 0.496 vs HKPR 0.391) comes from *additional causal statistics*, not from the mixing form. TRACE is a conditional-logit (softmax over the full catalogue) linear model of 31 strictly causal history features: decayed counts at 4 scales, share, transitions, co-occurrence and global popularity.

## Method (frozen before any pool result)
For a query (s, t) with candidate set C (the full catalogue), let ℓ_H(c) = log softmax_C(z_HKPR)(c), and let ℓ_T(c) = log softmax_C(s_TRACE)(c). Both are normalised conditional logits.

**Primary: LOP2 (2 parameters).**
p(c) ∝ exp(a·ℓ_H(c) + b·ℓ_T(c)).
This is the logarithmic opinion pool. For fixed weights it is the distribution that minimises Σ_k w_k KL(p‖p_k) over p (Heskes 1998, NIPS 10 [verify-text]). It is a conditional exponential family, and its negative log-likelihood is convex in (a, b): it is a softmax of a function linear in (a, b). The gradient is the moment mismatch ∂NLL/∂a = E_p[ℓ_H] − ℓ_H(c+), which is non-zero at initialisation. So it does not suffer the zero-init gradient starvation that sank HKPR_ID. It nests HKPR (b = 0, a = 1) and TRACE (a = 0, b = 1).

**Secondary (exploratory only, not eligible for promotion): LOP-A (6 parameters).**
a = a0 + a1·η_H + a2·η_T and b = b0 + b1·η_H + b2·η_T, where η_k = entropy(p_k)/log|C| is each expert's own normalised predictive entropy. These are causal: they are functions of the experts' predictions for this query.

**Control: LIN (1 parameter).** p = g·p_H + (1−g)·p_T, the linear opinion pool, i.e. the mixture form of RXM applied to the same experts.

## Protocol
- Experts are fitted on the inner fit block only. HKPR comes from the existing Stage C checkpoints (seeds 0, 1, 2; checkpoint selected on the selection block). TRACE is fitted on the inner fit block with the same seed.
- Pool weights are fitted by full-catalogue NLL (L-BFGS) on the **selection block** (va) only, per dataset and seed.
- The pool is evaluated once on the **inner confirmation block** (vb). vb was previously used for the gap diagnosis, which is disclosed. No official validation/test data is used.
- Metric: full-catalogue MRR with mid-rank ties. Paired contiguous 10-block bootstrap (2000 resamples, seed 0) on seed-averaged per-query RR.

## Promotion criteria for LOP2 (all must hold on vb, 3-seed mean)
1. uci: LOP2 − TRACE ≥ +0.005, with the bootstrap 95% CI lower bound > 0.
2. wikipedia: LOP2 − TRACE ≥ +0.002, with the bootstrap 95% CI lower bound > 0.
3. mooc: LOP2 − HKPR ≥ −0.003. This preserves HKPR's strength; TRACE is far below on mooc.

If LOP2 passes, the official deployment is frozen (FREEZE_POOL.json) **before** any official pool score. Per official seed: HKPR's official checkpoint (already selected on official validation) and TRACE fitted on official train provide logits on official validation and test. (a, b) are fitted on official validation, and test is scored once. The pool is reported as **HKPR+TRACE LOP (exploratory)**, separately from HKPR. No novelty is claimed for logarithmic opinion pooling or for the product-of-experts form (Hinton 2002, Neural Computation 14(8), doi:10.1162/089976602760128018 [verify]). The claim is empirical complementarity of the Hawkes log-partition representation and causal count statistics.

If LOP2 fails, the result is recorded as a negative finding.

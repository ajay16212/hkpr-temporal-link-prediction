# Phase 8 — paper positioning (qualitative; all numbers live in PHASE8_REPORT.md / CSVs)

## One-sentence contribution

Target-aware softmax cross-attention over a source's history (CRAFT-class temporal link predictors) cannot see
**how much** of that history a candidate matches. HKPR restores this lost statistic as a multi-scale,
exponentially decayed log-partition of the model's own attention logits. The statistic is an exact Hawkes
intensity, costs J+1 extra statistics per head and layer, and adds a few thousand parameters.

## Claims the evidence supports (Stage C, inner confirmation block, selection on validation-A only)

1. **HKPR vs CRAFT-R+A1 (its own backbone).** HKPR improves the backbone on all four datasets (uci, wikipedia,
   mooc, reddit). The improvement is Holm-significant under a paired query-block bootstrap on seed-averaged
   reciprocal ranks.
2. **HKPR vs PARAM_MATCHED** (the strongest matched control: a decayed multi-scale bilinear readout with 3.5× more
   added parameters). HKPR is better on uci, wikipedia and mooc. Reddit is pending until all seeds finish.
   Adding PM's block on top of HKPR (HKPR_PM) gives no further gain in Stage S, so HKPR accounts for the Phase 7
   PARAM_MATCHED effect.
3. **HKPR vs TRACE** (strongest external reference). HKPR is better on mooc and reddit and worse on uci and
   wikipedia. Report this per dataset; do not average.
4. **Mechanism (2×2 ablation).** On uci and wikipedia, neither candidate affinity alone (NODECAY) nor the time
   kernel alone (KERNEL_ONLY) helps; only their product, the Hawkes form, does. On mooc most of the gain comes
   from the source-side temporal intensity κ. Affinity adds a smaller increment there, but removing the time
   kernel removes nearly all of the gain. Stage S is single-seed; D4 adds 3-seed confirmation ablations.
5. **Stability and cost.** HKPR has fewer added parameters than PARAM_MATCHED, and less training time and peak
   memory on MOOC (efficiency table). Across seeds on MOOC it is unusually stable.

## What must NOT be claimed

- **"State of the art":** HKPR loses to TRACE on uci and wikipedia, and there is no evaluation on official held-out
  test data yet. TGB-leaderboard numbers are not comparable to this protocol.
- **That trained models count repeats:** P3 is a containment in the limit. Measured layer-1 self-match logit
  margins are small, and negative on wikipedia (`selfmatch_margins.csv`). HKPR works in a soft-affinity regime.
  The HKPR_ID refinement (an explicit identity bias) was not promoted.
- **Point-process estimation:** the Hawkes identity is a property of the features. Training is listwise
  cross-entropy, not a Hawkes likelihood.
- **Novelty, until a systematic peer-reviewed prior-art search is done.** DIN (unnormalized attention
  intensity, CTR prediction) and TiSASRec (interval-aware attention) are the closest known work [verify DOIs].
  The distinguishing elements are:
  - (i) keeping the softmax readout and adding its log-partition as a separate statistic;
  - (ii) the exact kernel-weighted Hawkes identity with learnable multi-scale decay;
  - (iii) the shift-invariance blind spot formalized for target-aware temporal link prediction, including the
    concrete per-candidate bias term that CRAFT computes and discards.

## Limitations to state

- One backbone (CRAFT-R). Transfer to other target-aware architectures is untested.
- Four DyGLib datasets and the inner protocol (70/15/15 within official training). No official test yet;
  this needs explicit authorization.
- The zero-initialized adapter starves gradients to θ and β early in training. The learned scales move little,
  except on mooc. A better parameterization is future work, not something tested here.
- TPNet and DyGFormer baselines remain non-converged (Phase 5 carry-over). They are reported as descriptive only.
- The CRAFT sampler returns float32 history times. On reddit, 39 strictly-earlier events tie with their query in
  float32 (D2). They are handled identically for every method.

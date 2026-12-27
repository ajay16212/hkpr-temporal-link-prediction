# Phase 8 figure captions (IEEE Access; single manuscript with appendix), closure revision 2026-12-23

- The captions define terms, data scope and the long explanatory notes that were removed from the figure canvases at closure (axis-range notes, bucket notes, budget notes and disclosures). Every plotted number is read from a CSV by `scripts/phase8_figures.py`. The few numbers stated in captions are named with their source, and FINAL_REPORT.md regenerates them.
- The previous caption set is archived at `archive/2026-12-23_pre_closure/FIGURE_CAPTIONS.md`.
- **Evidence classes are kept distinct regardless of placement:**
  - primary = official test, seeds 0–2, preregistered;
  - secondary five-seed robustness extension = official test, seeds 0–4. It contains the three primary seeds, so it is not an independent replication;
  - development = inner blocks of the official training prefix, no official validation or test data.

**Abbreviations, used throughout.**
- **HKPR:** Hawkes-kernel partition readout, the proposed method. It is a Hawkes-kernel-inspired, kernel-weighted log-partition readout, not a fitted Hawkes point process.
- **CRAFT-R+A1:** the CRAFT-R backbone with the A1 configuration; the direct baseline.
- **PARAM_MATCHED:** CRAFT-R+A1 with a larger scorer. It is a larger-capacity control that adds 10,752 parameters, against HKPR's 3,075, so it is *not* exactly parameter-matched.
- **TRACE:** a 31-parameter recency/frequency heuristic, a conditional-logit ranker over causal count features. Its weights are fitted on the training stream by its own routine.
- **LocalGlobal:** a deterministic local/global popularity heuristic with no fitted parameters.
- **MRR:** mean reciprocal rank of the true destination.
- **FC:** full-catalogue ranking against every destination ID in the dataset (the primary protocol).
- **STD:** ranking against 100 shared sampled negatives (the secondary protocol). FC and STD are never compared with each other.
- **Official:** the official train/validation/test split, with the test split scored once per formal run.
- **Inner (development):** blocks carved from the official training prefix, used for development and screening; no official validation or test data.

**Uncertainty.** This applies wherever CIs are shown, unless a caption says otherwise.
- Intervals are 95% paired block-bootstrap CIs on the per-query reciprocal-rank difference, after averaging over seeds.
- The stream-ordered (chronological) queries are split into 10 contiguous blocks of near-equal size. Each of 2,000 resamples draws 10 blocks with replacement, and the CI is the percentile interval.
- p is two-sided: twice the smaller tail share of the bootstrap distribution, floored at 1/2,000.
- The CIs capture query-level variability, conditional on the evaluated seeds. They do **not** capture between-seed training variability.
- p-values are Holm-adjusted within each family. Official test (PROTOCOL.md): one family per dataset and protocol (FC primary, STD secondary). Development Stage C (PREREGISTRATION.md): one family over 4 datasets × 3 comparisons, with the ablations as a separate family. The exploratory screens use their own preregistered criteria.
- A comparison is called significant only if the CI excludes 0 **and** p_Holm < 0.05. Filled markers are significant; open markers are not. Not significant does not mean equivalent.
- Dark end ticks mark the CI limits, so a CI narrower than its marker remains visible.
- **Each forest panel has its own x-axis range.** Compare panels by the values on their axes, not by bar length.

**Accessibility.** The categorical palette is Okabe–Ito. Every method also has its own marker (forests, line plots) or hatch (bars), so identity never depends on colour alone (validator and grayscale check: FIGURE_QUALITY_AUDIT.md Part I).

---

## Main text

**Fig. 1. Overall architecture.** Schematic; dropout is not drawn.
- (a) A temporal interaction graph and a query (u, ?, t). Every candidate c in the catalogue 𝒞 is ranked using the L = 30 most recent events x_1 … x_L of u strictly before t, at times τ_m, with event ages Δ_m = t − τ_m.
- (b) The existing CRAFT-R backbone (blue), trained jointly with HKPR.
  - History keys K = LN(E[x_m] + P_m) ∈ ℝ^{L×64} (shared by both layers) and candidate queries Q⁽⁰⁾ = LN(E[c]) ∈ ℝ^{|𝒞|×64} enter two target-aware cross-attention layers, each with h = 2 heads and d_h = 32.
  - Each layer has:
    - biased 64×64 projections W_Q, W_K, W_V;
    - logits S^(ℓ,h) = Q̃K̃ᵀ/√d_h, plus the additive padding mask M (0 on valid positions, −10⁴ on padding), then softmax over m;
    - the value read-out aᵀṼ, heads concatenated, then W_O and LN, **then** the residual add of q_c^(ℓ−1) (the order in the code);
    - the FFN 64→256→64 (GELU), then LN, then its own residual.
  - Layer ℓ maps q_c^(ℓ−1) to q_c^(ℓ).
  - The scorer input is x_c = [q_c^(2) ‖ time ‖ repeat] ∈ ℝ¹⁹².
    - The time feature is Linear(1→64) then LN applied to t − t^lu_c, where t^lu_c is the last event involving c (as source or destination) strictly before t. The input is −10⁵ if c has no prior event.
    - The repeat feature is Linear(1→64) then LN applied to n_c = Σ_m 𝟙[x_m = c], the number of occurrences of c in the history window.
- (c) The proposed HKPR readout (orange).
  - Forward hooks (orange dots) capture the outputs Q̃_ℓ, K̃_ℓ of W_Q and W_K, bias included, and HKPR recomputes the logits without the mask.
  - Padded positions m ∉ 𝒱 are excluded from the kernel normalisation by setting log π_{j,m} = −∞.
  - Three exponential kernels e^{−Δ/θ_j} with learned scales θ_j yield:
    - 12 log-partition features φ (2 layers × 2 heads × 3 scales);
    - 3 clipped kernel masses κ_j (Fig. 2c, e);
    - a no-history indicator 𝟙[𝒱 = ∅].
  - Together these give f_c ∈ ℝ¹⁶. With an empty history, φ = 0, κ_j = −20 and the indicator is 1.
  - A bias-free, zero-initialised adapter A ∈ ℝ^{192×16} (3,072 weights) maps f_c into the scorer input. With the three θ_j, that makes the recorded 3,075 added parameters.
- (d) Scoring: z_c = MLP(x_c + A f_c), with MLP = Linear(192→192), PReLU, Linear(192→1) and no skip connection; trained with listwise cross-entropy over 𝒞.
  - Because A₀ = 0, the model produces the same outputs as CRAFT-R at initialisation, **given identical backbone weights and execution conditions**. Separately trained runs of the two models are not identical.

**Fig. 2. HKPR mechanism.** All panels are schematic; the curves and bars are illustrative, not data. Notation: 𝒱 = {m : x_m ≠ 0} is the set of valid (non-padded) history positions; s_m(c) are the recomputed logits; LSE is log-sum-exp; LME_S(s) = log(|S|⁻¹ Σ_{m∈S} e^{s_m}) is the log-mean-exp over a nonempty set S.
- (a) **Standard properties, not claimed as contributions.** Softmax is invariant to a candidate-specific logit shift b_c, so CRAFT-R's attention read-out Σ_m a_m ṽ_m discards the logit level. Log-sum-exp keeps it: LSE(s + b_c) = LSE(s) + b_c.
- (b) HKPR recomputes s_m^(ℓ,h)(c) = q̃_c · k̃_m / √d_h from the hooked projections, for both layers and both heads.
  - CRAFT's mask M is not added, and the backbone forward pass is unchanged.
  - The cache is not detached, so HKPR gradients reach W_Q and W_K.
- (c) Masked multi-scale kernels:
  - log k_j(Δ_m) = −Δ_m/θ_j on 𝒱, and −∞ on padding;
  - π_j = softmax over 𝒱 of log k_j;
  - the **raw** log kernel mass is κ_j^raw = log Σ_{m∈𝒱} k_j(Δ_m) = LSE_𝒱(−Δ/θ_j);
  - θ_j = exp(ϑ_j) is learned, initialised at (1, 10, 100) × the median positive gap between distinct timestamps of the official training split (DEVIATIONS D6; the preregistration's wording says fit prefix).
- (d) The kernel-weighted log-partition φ_j = LSE_{m∈𝒱}(s_m + log π_{j,m}) = log Σ_{m∈𝒱} π_{j,m} e^{s_m}. It is shift-equivariant.
  - **Limits**, for fixed logits s and a nonempty 𝒱 (π_j does not depend on s):
    - as θ_j → ∞, π_j becomes uniform on 𝒱, so φ_j → LME_𝒱(s) = LSE_𝒱(s) − log|𝒱|;
    - as θ_j → 0, π_j becomes uniform on the set of tied nearest events 𝒯 = argmin_{m∈𝒱} Δ_m, so φ_j → LME_𝒯(s). This equals the logit of the most recent event when it is unique.
  - **Identity**, for nonempty 𝒱 and the raw mass: e^{φ_j + κ_j^raw} = Σ_{m∈𝒱} e^{−Δ_m/θ_j} e^{s_m}.
    - It holds for the clipped κ_j (panel e) only when the clip does not bind. When it binds, κ_j > κ_j^raw and e^{φ_j+κ_j} exceeds the sum.
    - It has the form of an exponential-kernel intensity over the truncated history, with zero base rate. HKPR is **Hawkes-kernel-inspired**: no likelihood or compensator is fitted, so it is not a fitted Hawkes point process.
- (e) The feature vector f_c ∈ ℝ¹⁶. φ (12 entries) depends on the candidate; κ (3) and the indicator (1) are per query.
  - The model uses the **clipped** mass κ_j = max(κ_j^raw, −20). The clip binds if and only if Σ_{m∈𝒱} e^{−Δ_m/θ_j} < e^{−20}.
    - A necessary condition is min_{m∈𝒱} Δ_m > 20θ_j.
    - A sufficient condition is min_{m∈𝒱} Δ_m > θ_j(20 + log|𝒱|).
  - With an empty history, every slot is treated as valid so that log π stays finite; then φ := 0, κ_j := −20 and the indicator := 1.
- (f) The residual adapter x̃_c = x_c + A f_c with A₀ = 0:
  - at step 0 the model produces the same outputs as CRAFT-R, given identical backbone weights and execution conditions;
  - ∂L/∂A = Σ_c g_c f_cᵀ is generally non-zero at step 0;
  - ∂L/∂ϑ = 0 while A = 0;
  - A ≠ 0 *permits*, but does not guarantee, a non-zero time-scale gradient;
  - added parameters: 192·16 + 3 = 3,075.

**Fig. 3. Official test results: primary, preregistered analysis (seeds 0–2).**
- Shown: ΔMRR = HKPR − baseline with 95% paired block-bootstrap CIs, for each dataset (rows), under FC (left, primary family) and STD (right, secondary family).
- Neural methods and TRACE are averaged over seeds 0–2. LocalGlobal is deterministic (one run) and is paired with the seed-averaged HKPR.
- Unfavourable results are shown as measured: a point left of zero means HKPR is worse. Under FC, HKPR is higher in 12 comparisons, not significantly different in 1 (Wikipedia vs LocalGlobal) and lower in 3 (UCI vs TRACE, UCI vs LocalGlobal, Wikipedia vs TRACE).
- Panels have independent x-axis ranges; dark ticks mark CI ends.
- Source: `official/official_paired_tests.csv`.

**Fig. 4. Official FC MRR by recency bucket (primary; seeds 0–2 averaged).**
- Each test query is assigned to a bucket by the recency rank of its true destination among the source's previously seen distinct destinations, ordered by last-interaction time over the full causal past:
  - *last* (rank 0);
  - *rank 1–4*;
  - *rank ≥ 5*;
  - *new pair*: destination seen before, but never with this source;
  - *cold*: destination never seen before.
- Tick labels give each bucket's share of all test queries, plus n when n < 1,000. Small buckets (for example cold, n = 2–165) give imprecise MRRs.
- A measured MRR below 0.02 carries a marker just above its bar, so a near-zero bar is visible.
- An empty bucket would be labelled "n = 0", with "no queries" in the plot area and no bars; it is not an MRR of 0. No official bucket is empty.
- Source: `bucket_decomposition_official.csv`.

**Fig. 5. Mechanism ablation. Development data only: inner confirmation block, FC, seeds 0–2; no official validation or test data.**
- Shown: ΔMRR = HKPR − ablation with 95% paired block-bootstrap CIs (Holm, separate ablation family).
  - HKPR_NODECAY replaces the exponential kernels with a uniform kernel and has no θ (3,072 added parameters).
  - HKPR_KERNEL_ONLY keeps κ and the indicator but sets φ = 0, which removes the logit term (3,075 added parameters).
- The ablations were run on UCI, Wikipedia and MOOC only. The Reddit panel reads "ablations not run on Reddit (no data; not a zero effect)". There is no official-test ablation.
- Panels have independent x-axis ranges.
- Source: `stageC_ablation_tests.csv`.

**Fig. 6. Parameter count and training-loop runtime (official runs; not a computational-superiority claim).**
- (a) **Parameter count:** trainable parameters added relative to CRAFT-R+A1.
  - HKPR and PARAM_MATCHED values come from the official runs. Ablations marked "(dev.)" come from development runs.
  - Values are identical on all datasets; the script stops if they are not.
  - \*PARAM_MATCHED adds 10,752 parameters. It is a larger-capacity control, not exactly parameter-matched to HKPR (+3,075).
- (b) **Mean runtime** per run and (c) per epoch: bars are means and error bars ±1 SD over seeds 0–4, on one RTX 3070.
  - Times cover the **recorded gradient-training loop only**. They exclude per-epoch validation scoring, checkpoint selection and the final test scoring.
- **Training budgets differ** (`official/training_budgets.csv`). CRAFT-R+A1 keeps its reference settings, a more generous budget: patience 10, and a maximum of 120 epochs on MOOC and 100 elsewhere. HKPR and PARAM_MATCHED use patience 8 and a maximum of 100. Every run stopped by patience (min_delta 0.0005), so (b) mixes cost per epoch with epoch count, and the unequal patience may contribute to the differences in (b); a shorter total time in (b) is not evidence of lower cost. Per epoch (c), HKPR takes longer than CRAFT-R+A1 on every dataset.
- TRACE (31 weights, fitted by its own routine on the training stream) and LocalGlobal (no fitted parameters) have no gradient-training loop. Their run records contain only an end-to-end wall time (fit plus validation and test streaming), which is not comparable with (b)–(c). They are therefore not drawn and are not shown as zero.
- Sources: `official/official_results.csv`, `stageC_runs.csv`, `official/training_budgets.csv`.

**Fig. 7. Secondary five-seed robustness extension (official test).**
- Each comparison of Fig. 3 is shown twice:
  - black circles: the preregistered primary analysis (seeds 0–2), which remains the primary evidence;
  - grey diamonds: the secondary five-seed robustness extension (seeds 0–4; LocalGlobal has one run).
- Seeds 0–4 contain seeds 0–2, so the extension is **not an independent replication**. It was run after the primary analysis was fixed and does not replace it; the verdicts of the paper are those of Fig. 3.
- Exactly one verdict differs between the two (FINAL_REPORT §2): Wikipedia STD vs PARAM_MATCHED is significant (HKPR lower) with three seeds and not significant with five (p_Holm 0.074). Not significant does not mean equivalent.
- Panels have independent x-axis ranges.
- Sources: `official/official_paired_tests.csv`, `official/official_paired_tests_s5.csv`.

**Fig. 8. Stability over test time (official test; primary seeds 0–2).**
- Shown: ΔMRR = HKPR − baseline in each of 10 chronological test blocks, under FC (top) and STD (bottom).
- Blocks are built by taking the test queries in stream (time) order and splitting them into 10 contiguous blocks of near-equal query count (`np.array_split`); block 1 is the earliest.
- Each panel has its own y-axis range; compare panels by the values on their axes.
- Points are block means without CIs. They describe temporal stability and are not separate significance tests.
- Source: `official/robustness_time_blocks.csv`.

## Appendix

**Fig. A1. Development-data comparison (inner confirmation block, FC, seeds 0–2; no official validation or test data).**
- The layout follows Fig. 3: HKPR against CRAFT-R+A1, PARAM_MATCHED and TRACE on the inner confirmation block carved from the training prefix.
- This is the pre-test evidence on which HKPR was frozen.
- Panels have independent x-axis ranges.
- Source: `stageC_paired_tests.csv`.

**Fig. A2. Development-data FC MRR by recency bucket (inner confirmation block, seeds 0–2).**
- Bucket definitions, shares, n labels and markers are as in Fig. 4.
- Reddit's cold bucket is empty in this block. It is labelled n = 0 and "no queries", which is distinct from a measured MRR near 0.
- Source: `bucket_decomposition_inner.csv`.

**Fig. A3. Failed exploratory screens (development data only; none promoted).**
- Three post-freeze candidates were screened against preregistered thresholds (dark vertical bars):
  - HKPR_RXM, a repeat/explore mixture: inner selection block, seed 0, point estimates only;
  - LOP2, a log-opinion pool of HKPR and TRACE: inner confirmation block, seeds 0–2, 95% CIs;
  - HKPR_R, a residual on a TRACE offset: inner confirmation block, seed 0, 95% CIs.
- Filled markers meet the per-dataset criterion. **No candidate met all its criteria.** No candidate had a formal official evaluation, and no official result exists for any of them.
- One scratch CPU smoke test (1 epoch × 5 steps, UCI, seed 0) exercised the HKPR_R wrapper of the official runner. It scored the official test split in memory; the scores were not printed and the scratch outputs were deleted (DEVIATIONS D9.4; MANUSCRIPT_CONSISTENCY_ERRATA.md E-P1).
- **Disclosure:** LOP2 and HKPR_R were chosen after official seed-0 test results for HKPR and the baselines had been seen (DEVIATIONS D9.7). No hyperparameter of any method was set from official results.
- Panels have independent x-axis ranges.
- Source: `exploratory_screens.csv`.

**Fig. A4. Repeat/explore screen detail (development data, inner selection block, seed 0).**
- Shown: MRR of HKPR, HKPR_RXM, HKPR_RXM_FIXED (a fixed mixture weight) and LocalGlobal.
- The screen covered UCI, Wikipedia and MOOC. Reddit was not screened; the figure marks it as "no data, not zero". Bars carry their values.
- The candidate was not promoted (DEVIATIONS D8.2).
- Source: `rxm_screen.csv`.

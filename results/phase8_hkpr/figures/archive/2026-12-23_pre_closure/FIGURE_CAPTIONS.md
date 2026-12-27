# Phase 8 figure captions (IEEE Access; single manuscript with appendix), final 2026-12-23

- The captions define terms and data scope. Every plotted number is read from a CSV by `scripts/phase8_figures.py`. The few numbers stated in captions are named with their source, and FINAL_REPORT.md regenerates them.
- **Evidence classes are kept distinct regardless of placement:**
  - primary = official test, seeds 0–2, preregistered;
  - five-seed extension = official test, seeds 0–4, secondary;
  - development = inner blocks of the official training prefix, no official test data.

**Abbreviations, used throughout.**
- **HKPR:** Hawkes-kernel partition readout, the proposed method. It is a kernel-weighted log-partition readout, not a fitted Hawkes process.
- **CRAFT-R+A1:** the CRAFT-R backbone with the A1 configuration; the direct baseline.
- **PARAM_MATCHED:** CRAFT-R+A1 with a larger scorer. It is a capacity control that adds 10,752 parameters, against HKPR's 3,075, so it is *not* exactly parameter-matched.
- **TRACE:** a 31-parameter recency/frequency heuristic, a conditional-logit ranker over causal count features.
- **LocalGlobal:** a deterministic local/global popularity heuristic.
- **MRR:** mean reciprocal rank of the true destination.
- **FC:** full-catalogue ranking against every destination (the primary protocol).
- **STD:** ranking against 100 shared sampled negatives (the secondary protocol). FC and STD are never compared with each other.
- **Official:** the official train/validation/test split, with the test split scored once per run.
- **Inner (development):** blocks carved from the official training prefix, used for development and screening; no official test data.

**Uncertainty.** This applies wherever CIs are shown, unless a caption says otherwise.
- Intervals are 95% paired block-bootstrap CIs on the per-query reciprocal-rank difference, after averaging over seeds.
- The stream-ordered (chronological) queries are split into 10 contiguous blocks of near-equal size. Each of 2,000 resamples draws 10 blocks with replacement, and the CI is the percentile interval.
- The CIs capture query-level variability, conditional on the evaluated seeds. They do **not** capture between-seed training variability.
- p-values are Holm-adjusted within each test family.
- A comparison is called significant only if the CI excludes 0 **and** p_Holm < 0.05. Filled markers are significant; open markers are not.
- Dark end ticks mark the CI limits, so a CI narrower than its marker remains visible.
- **Each forest panel has its own x-axis range.** Compare panels by the values on their axes, not by bar length.

---

## Main text

**Fig. 1. Overall architecture.**
- (a) A temporal interaction graph and a query (u, ?, t). Every candidate c in the catalogue 𝒞 is ranked using the L = 30 most recent events of u before t, with event ages Δ_m = t − τ_m.
- (b) The existing CRAFT-R backbone (blue), trained jointly with HKPR.
  - History keys K = LN(E[x_m] + P_m) and candidate queries Q⁽⁰⁾ = LN(E[c]) pass through two target-aware cross-attention layers, each with h = 2 heads and d_h = 32.
  - Layer ℓ maps q_c^(ℓ−1) to q_c^(ℓ), and h_c^(2) = q_c^(2).
  - Each layer has:
    - biased projections W_Q, W_K, W_V;
    - scaled dot-product logits plus the padding mask M ∈ {0, −10⁴}, then softmax;
    - LN(W_O ·) with a residual;
    - the FFN 64→256→64 (GELU) with LN and a residual.
  - Dropout is not drawn.
  - The scorer input is x_c = [h_c^(2) ‖ time ‖ repeat] ∈ ℝ¹⁹².
    - The time feature uses t − t^lu_c, where t^lu_c is the last event involving c (as source or destination) strictly before t. The input is −10⁵ if c has no prior event.
    - The repeat feature uses n_c, the number of occurrences of c in the L = 30 history window.
- (c) The proposed HKPR readout (orange, +3,075 parameters).
  - Forward hooks (orange dots) read the outputs of W_Q and W_K, bias included, and HKPR recomputes the logits without the mask.
  - Padded positions m ∉ 𝒱 are excluded from the kernel normalisation by setting log π_{j,m} = −∞.
  - Three exponential kernels with learnable scales θ_j yield:
    - 12 log-partition features φ (2 layers × 2 heads × 3 scales);
    - 3 kernel masses κ_j, clipped at −20;
    - a no-history indicator.
  - Together these give f_c ∈ ℝ¹⁶. With an empty history (𝒱 = ∅), φ = 0, κ_j = −20 and the indicator is 1.
  - A bias-free, zero-initialised adapter A ∈ ℝ^{192×16} (3,072 weights) maps f_c into the scorer input. With the three θ_j, that makes 3,075 parameters.
- (d) Scoring: z_c = MLP(x_c + A f_c), trained with listwise cross-entropy over 𝒞. Because A₀ = 0, the model computes the same function as CRAFT-R at initialisation.

**Fig. 2. HKPR mechanism.** All panels are schematic; the curves and bars are illustrative, not data.
- (a) Softmax is invariant to a candidate-specific logit shift b_c, so CRAFT-R's attention read-out Σ_m a_m ṽ_m discards the logit level. Log-sum-exp keeps it: LSE(s + b_c) = LSE(s) + b_c.
- (b) HKPR recomputes s_m^(ℓ,h)(c) = q̃_c · k̃_m / √d_h from the hooked projections, for both layers and both heads.
  - CRAFT's mask M is not added, and the backbone forward pass is unchanged.
  - The cache is not detached, so HKPR gradients reach W_Q and W_K.
- (c) Masked multi-scale kernels:
  - log k_j(Δ_m) = −Δ_m/θ_j on the valid set 𝒱 = {m : x_m ≠ 0}, and −∞ on padding;
  - π_j = softmax over 𝒱 of log k_j, and κ_j = LSE_𝒱(−Δ/θ_j) is the log kernel mass;
  - θ_j = exp(ϑ_j) is learned, initialised at (1, 10, 100) × the median positive gap between distinct training timestamps.
- (d) The kernel-weighted log-partition φ_j = LSE_{m∈𝒱}(s_m + log π_{j,m}) = log Σ_{m∈𝒱} π_{j,m} e^{s_m}. It is shift-equivariant.
  - **Limits**, for fixed valid logits and a nonempty 𝒱:
    - as θ_j → ∞, φ_j tends to the log-mean-exp of the logits over 𝒱, that is LSE_𝒱(s) − log|𝒱|;
    - as θ_j → 0, φ_j tends to the log-mean-exp over the tied nearest events 𝒯 = argmin_{m∈𝒱} Δ_m. This equals the logit of the most recent event when it is unique.
  - **Identity:** e^{φ_j + κ_j} = Σ_{m∈𝒱} e^{−Δ_m/θ_j} e^{s_m}.
    - It is exact only when 𝒱 ≠ ∅ and κ_j is not clipped.
    - It is an exponential-kernel intensity form over the truncated history, with zero base rate.
    - No likelihood or compensator is fitted, so HKPR is not a fitted Hawkes process.
- (e) The feature vector f_c ∈ ℝ¹⁶. φ (12 entries) depends on the candidate; κ (3) and the indicator (1) are per query.
  - Clipping κ_j ← max(κ_j, −20) binds if and only if Σ_{m∈𝒱} e^{−Δ_m/θ_j} < e^{−20}.
    - A necessary condition is min_m Δ_m > 20θ_j.
    - A sufficient condition is min_m Δ_m > θ_j(20 + log|𝒱|).
    - When the clip binds, the identity in (d) does not hold.
  - With an empty history, every slot is treated as valid so that log π stays finite; then φ := 0, κ_j := −20 and the indicator := 1.
- (f) The residual adapter x̃_c = x_c + A f_c with A₀ = 0:
  - at step 0 the model is CRAFT-R;
  - ∂L/∂A = Σ_c g_c f_cᵀ is generally non-zero at step 0;
  - ∂L/∂ϑ = 0 while A = 0;
  - A ≠ 0 *permits*, but does not guarantee, a non-zero time-scale gradient;
  - added parameters: 192·16 + 3 = 3,075.

**Fig. 3. Official test results (primary, preregistered analysis; seeds 0–2).**
- Shown: ΔMRR = HKPR − baseline with 95% paired block-bootstrap CIs, for each dataset (rows), under FC (left, primary) and STD (right, secondary).
- Neural methods and TRACE are averaged over seeds 0–2. LocalGlobal is deterministic (one run) and is paired with the seed-averaged HKPR.
- Unfavourable results are shown as measured: a point left of zero means HKPR is worse.
- Panels have independent x-axis ranges.
- Source: `official/official_paired_tests.csv`.

**Fig. 4. Official FC MRR by recency bucket (primary; seeds 0–2 averaged).**
- Each test query is assigned to a bucket by the recency rank of its true destination among the source's previously seen distinct destinations, ordered by last-interaction time over the full causal past:
  - *last* (rank 0);
  - *rank 1–4*;
  - *rank ≥ 5*;
  - *new pair*: destination seen before, but never with this source;
  - *cold*: destination never seen before.
- Tick labels give each bucket's share of test queries, plus n when n < 1,000. Small buckets (for example cold, n = 2–165) give imprecise MRRs.
- A measured MRR below 0.02 carries a marker just above its bar, so a near-zero bar is visible.
- An empty bucket (no queries) is labelled "n = 0", with "no queries" written in the plot area. It has no bars and is not an MRR of 0.
- Source: `bucket_decomposition_official.csv`.

**Fig. 5. Mechanism ablation. Development evidence only: inner confirmation block, FC, seeds 0–2; no official test data.**
- Shown: ΔMRR = HKPR − ablation with 95% paired block-bootstrap CIs (Holm, separate ablation family).
  - HKPR_NODECAY replaces the exponential kernels with a uniform kernel and has no θ (3,072 added parameters).
  - HKPR_KERNEL_ONLY keeps κ and the indicator but sets φ = 0, which removes the logit term (3,075 added parameters).
- The ablations were run on UCI, Wikipedia and MOOC only. The Reddit panel says "ablations not run on Reddit (no data; not a zero effect)".
- Panels have independent x-axis ranges.
- Source: `stageC_ablation_tests.csv`.

**Fig. 6. Model size and training cost (official runs).**
- (a) Trainable parameters added relative to CRAFT-R+A1.
  - HKPR and PARAM_MATCHED values come from the official runs. Ablations marked "(dev.)" come from development runs.
  - Values are identical on all datasets; the script stops if they are not.
  - \*PARAM_MATCHED adds 10,752 parameters. It is a capacity control, not exactly parameter-matched to HKPR (+3,075).
- (b) Training-loop wall time per run, and (c) per epoch.
  - Bars are means; error bars are ±1 SD over seeds 0–4, on one RTX 3070.
  - Times cover the gradient-training loop only. They exclude per-epoch validation scoring, checkpoint selection and the final test scoring.
- **Training budgets differ** (`official/training_budgets.csv`):
  - CRAFT-R+A1 keeps its reference settings: patience 10; max 120 epochs on MOOC and 100 elsewhere.
  - HKPR and PARAM_MATCHED use patience 8 and max 100.
  - Every run stopped by patience, so (b) reflects both cost per epoch and epoch count.
- TRACE and LocalGlobal have no gradient training. (b) and (c) do not apply to them, and they are not drawn as zero.
- Sources: `official/official_results.csv`, `stageC_runs.csv`, `official/training_budgets.csv`.

**Fig. 7. Five-seed robustness extension (official test; secondary evidence).**
- Each comparison of Fig. 3 is shown twice:
  - black circles: the preregistered primary analysis (seeds 0–2);
  - grey diamonds: the five-seed extension (seeds 0–4; LocalGlobal has one run).
- The extension was run after the primary analysis was fixed. It does not replace the primary analysis, and the verdicts of the paper are those of Fig. 3.
- Exactly one verdict differs between the two (FINAL_REPORT §2): Wikipedia STD vs PARAM_MATCHED is significant (HKPR lower) with three seeds and not significant with five.
- Panels have independent x-axis ranges.
- Sources: `official/official_paired_tests.csv`, `official/official_paired_tests_s5.csv`.

**Fig. 8. Stability over test time (official test; primary seeds 0–2).**
- Shown: ΔMRR = HKPR − baseline in each of 10 chronological test blocks, under FC (top) and STD (bottom).
- Blocks are built by taking the test queries in stream (time) order and splitting them into 10 contiguous blocks of near-equal query count (`np.array_split`); block 1 is the earliest.
- Each panel has its own y-axis range.
- Points are block means without CIs. They describe temporal stability and are not separate significance tests.
- Source: `official/robustness_time_blocks.csv`.

## Appendix

**Fig. A1. Development-data comparison (inner confirmation block, FC, seeds 0–2; no official test data).**
- The layout follows Fig. 3: HKPR against CRAFT-R+A1, PARAM_MATCHED and TRACE on the inner confirmation block carved from the training prefix.
- This is the pre-test evidence on which HKPR was frozen.
- Source: `stageC_paired_tests.csv`.

**Fig. A2. Development-data FC MRR by recency bucket (inner confirmation block, seeds 0–2).**
- Bucket definitions and markers are as in Fig. 4.
- Reddit's cold bucket is empty in this block. It is labelled n = 0 and "no queries", which is distinct from a measured MRR near 0.
- Source: `bucket_decomposition_inner.csv`.

**Fig. A3. Failed exploratory screens (development data only; none promoted).**
- Three post-freeze candidates were screened against preregistered thresholds (dark vertical bars):
  - HKPR_RXM, a repeat/explore mixture: inner selection block, seed 0, point estimates only;
  - LOP2, a log-opinion pool of HKPR and TRACE: inner confirmation block, seeds 0–2, 95% CIs;
  - HKPR_R, a residual on a TRACE offset: inner confirmation block, seed 0, 95% CIs.
- Filled markers meet the per-dataset criterion. **No candidate met all its criteria, and none was run on official test data.**
- **Disclosure:** LOP2 and HKPR_R were chosen after official seed-0 test results for HKPR and the baselines had been seen (DEVIATIONS.md D9.7). No hyperparameter of any method was set from official results.
- Panels have independent x-axis ranges.
- Source: `exploratory_screens.csv`.

**Fig. A4. Repeat/explore screen detail (development data, inner selection block, seed 0).**
- Shown: MRR of HKPR, HKPR_RXM, HKPR_RXM_FIXED (a fixed mixture weight) and LocalGlobal.
- The screen covered UCI, Wikipedia and MOOC. Reddit was not screened and does not appear. Bars carry their values.
- The candidate was not promoted (DEVIATIONS D8.2).
- Source: `rxm_screen.csv`.

# Phase 8 figure captions (IEEE Access)

The captions define terms and data scope only. Every plotted number is read from a CSV by `scripts/phase8_figures.py`; the captions repeat no results, so they cannot drift from the data.

**Abbreviations, used throughout.**
- **HKPR:** Hawkes-kernel partition readout (proposed; a kernel-weighted log-partition readout, not a fitted Hawkes process).
- **CRAFT-R+A1:** the CRAFT-R backbone with the A1 configuration; the direct baseline.
- **PARAM_MATCHED:** CRAFT-R+A1 with a larger scorer, so that its added parameters are at least those of HKPR.
- **TRACE:** a 31-parameter recency/frequency heuristic.
- **LocalGlobal:** a deterministic local/global popularity heuristic.
- **MRR:** mean reciprocal rank of the true destination.
- **FC:** full-catalogue ranking against every destination in the catalogue (primary protocol).
- **STD:** ranking against 100 shared sampled negatives (secondary protocol). FC and STD are never compared with each other.
- **Official:** the official train/validation/test split, with the test split scored once per run.
- **Inner (development):** blocks carved from the official training prefix and used for development and screening; no official test data.

**Uncertainty.**
- Unless a caption says otherwise, intervals are 95% paired block-bootstrap confidence intervals: 10 contiguous time blocks of test queries, 2000 resamples.
- They are computed on the per-query reciprocal-rank difference after averaging over seeds.
- They capture query-level variability, **not** between-seed variability.
- p-values are Holm-adjusted within each protocol family.
- A comparison is called significant only if the CI excludes 0 **and** p_Holm < 0.05. Filled markers are significant; open markers are not.

---

## Main text

**Fig. 1. Overall architecture.**
- (a) A temporal interaction graph and a query (u, ?, t): every candidate c in the catalogue 𝒞 is ranked using the L = 30 most recent events of u before t, with event ages Δ_m = t − τ_m.
- (b) The existing CRAFT-R backbone (blue), trained jointly with HKPR. History keys K = LN(E[x_m] + P_m) and candidate queries Q⁽⁰⁾ = LN(E[c]) pass through two target-aware cross-attention layers, each with two heads and d_h = 32. A layer ℓ maps q_c^(ℓ−1) to q_c^(ℓ), and h_c^(2) = q_c^(2).
  - Each layer: biased projections W_Q, W_K, W_V; scaled dot-product logits plus the padding mask M ∈ {0, −10⁴}; softmax; LN(W_O ·) with a residual; then the FFN 64→256→64 (GELU) with LN and a residual. Dropout is not drawn.
  - The scorer input is x_c = [h_c^(2) ‖ time ‖ repeat] ∈ ℝ¹⁹². The time feature uses t − t^lu_c, where t^lu_c is the last event involving c (as source or destination) strictly before t; the input is −10⁵ if c has no prior event. The repeat feature uses n_c, the number of occurrences of c in the L = 30 history window.
- (c) The proposed HKPR readout (orange, +3,075 parameters).
  - Forward hooks (orange dots) read the outputs of W_Q and W_K, bias included, and HKPR recomputes the logits without the mask.
  - Padded positions m ∉ 𝒱 are excluded from the kernel normalisation by log π_{j,m} = −∞.
  - Three exponential kernels with learnable scales θ_j yield 12 log-partition features φ, three kernel masses κ_j (clipped at −20) and a no-history indicator, giving f_c ∈ ℝ¹⁶. With an empty history (𝒱 = ∅): φ = 0, κ_j = −20 and the indicator is 1.
  - A bias-free, zero-initialised adapter A ∈ ℝ^{192×16} (3,072 weights) maps f_c into the scorer input. Together with the three θ_j this gives the 3,075 parameters.
- (d) Scoring: z_c = MLP(x_c + A f_c), trained with listwise cross-entropy over 𝒞. Because A₀ = 0, the model computes the same function as CRAFT-R at initialisation.

**Fig. 2. HKPR mechanism.** All panels are schematic; the curves and bars are illustrative, not data.
- (a) Softmax is invariant to a candidate-specific logit shift b_c, so CRAFT-R's attention read-out Σ_m a_m ṽ_m discards the logit level. The log-sum-exp keeps it: LSE(s + b_c) = LSE(s) + b_c.
- (b) HKPR recomputes s_m^(ℓ,h)(c) = q̃_c · k̃_m / √d_h from the hooked projections for both layers and both heads. CRAFT's mask M is not added, and the backbone forward pass is unchanged. The cache is not detached, so HKPR gradients reach W_Q and W_K.
- (c) Masked multi-scale kernels:
  - log k_j(Δ_m) = −Δ_m/θ_j on the valid set 𝒱 = {m : x_m ≠ 0}, and −∞ on padding;
  - π_j is normalised over 𝒱, and κ_j is the log kernel mass;
  - θ_j = exp(ϑ_j) is learned, initialised at (1, 10, 100) × the median positive gap between distinct training timestamps.
- (d) The kernel-weighted log-partition φ_j = log Σ_{m∈𝒱} π_{j,m} e^{s_m}:
  - it is shift-equivariant;
  - as θ_j → ∞ it tends to the uniform LSE minus log|𝒱|, and as θ_j → 0 to the logit of the most recent event;
  - with unclipped κ_j, e^{φ_j + κ_j} = Σ_{m∈𝒱} e^{−Δ_m/θ_j} e^{s_m}. This is an exponential-kernel intensity form over the truncated history with zero base rate. No likelihood or compensator is fitted, so HKPR is not a fitted Hawkes process.
- (e) The feature vector f_c ∈ ℝ¹⁶: φ (12) depends on the candidate; κ (3) and the indicator (1) are per query.
  - Clipping κ_j ← max(κ_j, −20) can bind only when every event is older than 20θ_j; the identity in (d) is then inexact.
  - With an empty history, every slot is treated as valid so that log π stays finite, and then φ := 0, κ_j := −20 and the indicator := 1.
- (f) The residual adapter x̃_c = x_c + A f_c with A₀ = 0:
  - ∂L/∂A = Σ_c g_c f_cᵀ is generally non-zero at step 0;
  - ∂L/∂ϑ = 0 until A ≠ 0;
  - added parameters 192·16 + 3 = 3,075.

**Fig. 3. Official test results (primary analysis, seeds 0–2).**
- Shown: ΔMRR = HKPR − baseline with 95% paired block-bootstrap CIs, for each dataset (rows) under FC (left, primary) and STD (right, secondary).
- Seed averaging: neural methods and TRACE use seeds 0–2. LocalGlobal is deterministic (one run), paired with the seed-averaged HKPR.
- Filled markers are significant (CI excludes 0 and Holm p < 0.05).
- Unfavourable results are shown as measured: points left of zero mean HKPR is worse.
- Source: `official/official_paired_tests.csv`.

**Fig. 4. Official FC MRR by recency bucket (seeds 0–2 averaged).**
- Each test query is assigned by the recency rank of its true destination among the source's previously seen distinct destinations, ordered by last-interaction time over the full causal past:
  - *last* (rank 0);
  - *rank 1–4*;
  - *rank ≥ 5*;
  - *new pair* (destination seen before, but never with this source);
  - *cold* (destination never seen before).
- Tick labels give the share of test queries, and n when it is below 100. An empty bucket is labelled "n = 0" and has no bars.
- Cold-bucket MRRs are close to 0 but measured; they are not missing.
- Source: `bucket_decomposition_official.csv`.

**Fig. 5. Mechanism ablation (development data: inner confirmation block, FC, seeds 0–2).**
- Shown: ΔMRR = HKPR − ablation with 95% paired block-bootstrap CIs (Holm).
  - HKPR_NODECAY replaces the exponential kernels with a uniform kernel and has no θ (3,072 added parameters).
  - HKPR_KERNEL_ONLY keeps κ and the indicator but sets φ = 0, removing the logit term (3,075 added parameters).
- The ablations were run on UCI, Wikipedia and MOOC only; the Reddit panel is labelled "ablations not run on Reddit" and contains no data.
- Source: `stageC_ablation_tests.csv`.

**Fig. 6. Model size and training cost (official runs).**
- (a) Trainable parameters added relative to CRAFT-R+A1. HKPR and PARAM_MATCHED values come from the official runs; ablations marked "(dev.)" come from development runs. Values are identical on all datasets; the script stops if they are not.
- (b) Training-loop wall time per run and (c) per epoch, as mean ± SD over seeds 0–4 on the RTX 3070.
  - "Training time" covers the gradient-training loop only. It excludes per-epoch validation scoring for model selection and the final test scoring.
  - Runs stop by early-stopping patience, so (b) varies with epoch count.
- TRACE and LocalGlobal have no gradient training, so (b) and (c) do not apply to them; they are not drawn as zero.
- Source: `official/official_results.csv`, `stageC_runs.csv`.

## Supplementary

**Fig. S1. Development-data comparison (inner confirmation block, FC, seeds 0–2).**
- Same layout as Fig. 3: HKPR against CRAFT-R+A1, PARAM_MATCHED and TRACE on the inner confirmation block carved from the training prefix.
- This is the pre-test evidence on which HKPR was frozen. No official test data are involved.
- Source: `stageC_paired_tests.csv`.

**Fig. S2. Development-data FC MRR by recency bucket.**
- Bucket definitions as in Fig. 4, on the inner confirmation block, seeds 0–2.
- Reddit's cold bucket is empty in this block (n = 0).
- Source: `bucket_decomposition_inner.csv`.

**Fig. S3. Five-seed robustness extension (supplementary).**
- Each comparison of Fig. 3 is shown twice:
  - black circles: the preregistered primary analysis (seeds 0–2);
  - grey diamonds: the five-seed extension (seeds 0–4).
- The extension was run after the primary analysis was fixed and does not replace it.
- Exactly one verdict differs between the two: Wikipedia STD vs PARAM_MATCHED is significant (HKPR lower) with three seeds and not significant with five.
- Sources: `official/official_paired_tests.csv`, `official/official_paired_tests_s5.csv`.

**Fig. S4. Stability over test time (official, seeds 0–2).**
- Shown: ΔMRR = HKPR − baseline in each of the 10 contiguous test time blocks, under FC (top) and STD (bottom).
- The y-scales differ between panels.
- Source: `official/robustness_time_blocks.csv`.

**Fig. S5. Exploratory screens on development data (none promoted).**
- Three post-freeze variants were screened against preregistered thresholds (vertical bars):
  - HKPR_RXM, a repeat/explore mixture: inner selection block, seed 0, point estimates only;
  - LOP2, a log-opinion pool of HKPR and TRACE: inner confirmation block, seeds 0–2, 95% CIs;
  - HKPR_R, a residual on a TRACE offset: inner confirmation block, seed 0, 95% CIs.
- Filled markers meet the per-dataset criterion. No variant met all its criteria, so none was run on official test data.
- Source: `exploratory_screens.csv`.

**Fig. S6. Repeat/explore screen detail (development data, inner selection block, seed 0).**
- Shown: MRR of HKPR, HKPR_RXM, HKPR_RXM_FIXED (fixed mixture weight) and LocalGlobal.
- The screen covered UCI, Wikipedia and MOOC; Reddit was not screened, so it does not appear. Bars carry their values.
- Source: `rxm_screen.csv`.

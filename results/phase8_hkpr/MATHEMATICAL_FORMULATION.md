# Phase 8 — Hawkes-kernel partition readout (HKPR): formulation, statements and scope

## Setting

The official-training stream is e_i = (u_i, v_i, t_i). For a query (u, t), CRAFT-R reads the source's last L = 30
strictly-prior destinations x_1..x_L, with times τ_m < t and validity v_m ∈ {0,1} (padding has v_m = 0).
Write Δ_m = t − τ_m > 0. Strictness is asserted at run time: any valid Δ_m ≤ 0 aborts the run.

In cross-attention layer l ∈ {1,2} and head h ∈ {1..H}, with candidate-side input q_c^{(l)} and history-side
input k_m = LN(e(x_m) + p_m), the pre-softmax logit is

  s_m^{(l,h)}(c) = ⟨(W_Q^{(l)} q_c^{(l)} + b_Q^{(l)})_h , (W_K^{(l)} k_m + b_K^{(l)})_h⟩ / √d_h.

CRAFT-R uses a_m = softmax_m(s_m + M_m) with mask M_m ∈ {0, −10⁴}, and the readout r(c) = Σ_m a_m V k_m.
Its output-MLP input is x_{i,c} = [LN(dense(r)) + q_c ‖ time-since-last-update(c) ‖ repeat-count(c)] ∈ ℝ^{D_in}.

## HKPR features

For learnable scales θ_j > 0 (j = 1..J):

  κ_j = log Σ_m v_m e^{−Δ_m/θ_j},     π_{j,m} = v_m e^{−Δ_m/θ_j} / Σ_{m'} v_{m'} e^{−Δ_{m'}/θ_j},
  φ_j^{(l,h)}(c) = log Σ_m π_{j,m} e^{s_m^{(l,h)}(c)}.

φ is computed as logsumexp_m(s_m + log_softmax_m(−Δ_m/θ_j)), which is stable for arbitrarily old
histories. The feature vector is f_{i,c} = [φ (n_layers·H·J) ‖ max(κ, −20) (J) ‖ 1[no valid history]].
The scorer is z_{i,c} = g_CRAFT-R(x_{i,c} + A f_{i,c}), with A ∈ ℝ^{D_in×F} initialized to zero. So
z ≡ CRAFT-R at initialization, and this holds only at initialization.

**Parameter overhead (exact).** F = n_layers·H·J + J + 1. The added trainable parameters are F·D_in + J for the
J log-scales; HKPR_NODECAY has no learnable scale. The run metadata records the exact count: see
`phase8_results.csv` and the `added_trainable_parameters` column.

## Statements

**P1 (shift invariance of the readout; scope).** Fix a query, a candidate c, a layer and a head. For any
b ∈ ℝ, softmax_m(s_m + b + M_m) = softmax_m(s_m + M_m). Hence r(c), and every quantity CRAFT-R computes from
it, is invariant to adding a candidate-specific constant to all of that candidate's logits.
*Proof:* e^{b} cancels between the numerator and denominator.
*Scope:*
- (i) It covers shifts that are constant over history positions m. It does not cover shifts that vary with m.
- (ii) It does not say CRAFT-R's score is independent of affinity. The candidate still enters through the residual
  q_c, the LayerNorm and the repeat/last-update features. It says that the level ℓ = log Σ_m e^{s_m}, which is the
  absolute affinity mass, is not an input to the scorer. It can only be approximated indirectly by the MLP from the
  sum LN(dense(r)) + q_c.
- (iii) Concrete instance inside CRAFT-R: expanding the bilinear form, the term ⟨(W_Q q_c + b_Q)_h, (b_K)_h⟩/√d_h
  depends on c but not on m. CRAFT-R computes this per-candidate prior in every layer and head, and softmax
  discards it completely.
- (iv) Degenerate case: with one valid history item, a_m = 1 for every candidate, so r is the same for all
  candidates.
  (Tests: `test_p1_*`.)

**P2 (exact Hawkes-intensity form).** e^{φ_j(c) + κ_j} = Σ_m v_m e^{−Δ_m/θ_j} e^{s_m(c)} =: λ_j(c | u, t). This is
the conditional intensity of a marked exponential-kernel Hawkes process with zero base rate, mark-dependent
non-negative excitation α(c, x_m) = e^{s_m(c)}, and decay θ_j, restricted to the source's truncated last-L history.
*Scope:*
- It is an identity of the features. The model is trained with listwise cross-entropy, not with a Hawkes
  likelihood, so nothing is claimed about point-process estimation.
- The identity is exact while κ_j > −20. Below that, κ is clamped, φ remains exact, and the product is a lower
  bound on information.
  (Tests: `test_p2_*`, float64, rtol 1e-10.)

**P3 (repeat-count nesting as a limit).** Suppose s_m(c) = s_0 + β·1[x_m = c].
- With the uniform kernel (θ → ∞), ℓ(c) = log((n_v − n_c)e^{s_0} + n_c e^{s_0+β}), so ℓ − s_0 − β → log n_c as
  β → ∞ for n_c ≥ 1. Here n_c is CRAFT-R's repeat count over the same L-window.
- With finite θ, ℓ − s_0 − β → log Σ_{m: x_m=c} e^{−Δ_m/θ}, a decayed (self-exciting) repeat count.
*Scope:* this is a containment of functional forms in a limit. Whether trained logits separate self-matches by
a large margin β is an empirical question and is not guaranteed. (Tests: `test_p3_*`.)

**P4 (cost).** The extra work is O(B·C·L·n_layers·H·J) on logits that CRAFT-R already materializes. The
attention itself costs O(B·C·L·n_layers·H·d_h), so HKPR's extra work is smaller by a factor of d_h/J. There is
no new similarity function and no new history index.

## Properties checked by tests

- Zero-init identity on a real CRAFT module.
- Candidate permutation equivariance.
- Padded positions are ignored, both their logits and their ages.
- Empty histories give finite values and are flagged by the indicator.
- Exact parameter counts for each arm.
- Strict-past history is asserted at run time.

## Relation to prior work (narrow; peer-reviewed only; each item [verify])

- **Target-aware cross-attention over source history:** CRAFT (Yi et al., NeurIPS 2025, DOI 10.52202/085713-0084).
  HKPR keeps its logits and adds the discarded partition.
- **Unnormalized attention weights that keep the intensity of a user's interest:** DIN (Zhou et al., KDD 2018,
  DOI 10.1145/3219819.3219823) [verify]. DIN replaces softmax. HKPR keeps the softmax readout and adds its
  multi-scale log-partition as a separate statistic, with an exact Hawkes identity.
- **Time-interval-aware self-attention:** TiSASRec (Li et al., WSDM 2020, DOI 10.1145/3336191.3371786) [verify].
  It uses interval embeddings inside the attention, not a kernel-weighted partition.

Novelty is a claim to be decided only after Stage C. A systematic search for prior work on attention
log-partition readouts is still required.

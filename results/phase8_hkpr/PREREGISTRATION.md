# Phase 8 preregistration — Hawkes-kernel partition readout (HKPR)

Frozen 2026-12-19 ~22:45 IST, before any Phase 8 run produced a score. SHA-256 is in
`PREREGISTRATION.sha256`. Any later deviation is logged in `DEVIATIONS.md` with a reason.

## Motivation (from Phase 7 evidence, validation-A, seed 0, descriptive)

On MOOC, PARAM_MATCHED (a rank-16 Hadamard match between multi-scale exponentially decayed
source-history embeddings and the candidate's learned embedding) scored 0.6841 versus 0.6415 for
IDENTITY_REMOVED, which is CRAFT-R retrained in the same harness. On UCI all arms were within 0.001.
Hypothesis: CRAFT-R's softmax cross-attention discards the candidate–history affinity mass (log-partition), and
it has no continuous-time decay. HKPR restores both using CRAFT-R's own logits.

## Method (code: `scripts/phase8_hkpr.py`; tests: `tests/test_phase8_hkpr.py`)

The features for layer l, head h and scale j are φ_j^{(l,h)}(c) = log Σ_m π_{j,m} exp(s_m^{(l,h)}(c)), with
π_{j,m} ∝ v_m exp(−(t−τ_m)/θ_j). The other features are κ_j = log Σ_m v_m exp(−(t−τ_m)/θ_j), floored at −20,
and an indicator for an empty history. They enter CRAFT-R's output MLP through a zero-initialized linear adapter.
θ_j is learnable, initialized at {1,10,100}× the median positive fit-prefix timestamp gap, the same values as Phase 7.
Added trainable parameters are F·D_in + J, where F = n_layers·H·J + J + 1 and D_in is the MLP input width. The
exact count comes from the run metadata.

Formal statements (proved in `MATHEMATICAL_FORMULATION.md`, unit-tested):
P1 CRAFT-R's attention readout is invariant to any per-(query, candidate, layer, head) logit shift that is constant
over history positions. P2 exp(φ_j+κ_j) equals the exponential-kernel Hawkes sum Σ_m v_m e^{−Δ_m/θ_j} e^{s_m(c)} exactly
while κ_j is above its floor. P3 the log repeat count, and its decayed version, is a limit of that log-partition.

## Protocol (unchanged from Phases 5 and 7)

The CRAFT-R+A1 backbone is unchanged, with full-catalogue listwise CE, batch 200, L=30, d=64 and 2 layers. Settings are
max 100 epochs, patience 8 and min_delta 5e-4, with selection on inner validation-A. The 70/15/15 chronological split
lies within the official training stream. Official validation and test data are never loaded; access requires the
user's explicit authorization. GPU runs are serial under GpuGuard. The total Phase 8 GPU cap is 40 h.

## Stage S — screen (inner validation-A, seed 0)

Datasets D3 = {uci, wikipedia, mooc}, run in that order.

| Arm | Purpose |
|---|---|
| HKPR | candidate |
| HKPR_PM | candidate: HKPR + the PARAM_MATCHED block (two zero-init adapters) |
| HKPR_NODECAY | θ=∞; isolates the time kernel |
| HKPR_KERNEL_ONLY | φ:=0; isolates candidate affinity |
| PARAM_MATCHED, IDENTITY_REMOVED | strongest matched control and in-harness CRAFT-R. Re-run on wikipedia; the Phase 7 frozen rows are reused on uci and mooc because the code path and settings are identical. |

Promotion gates for a candidate X ∈ {HKPR, HKPR_PM}, all on validation-A seed 0:
- G-A: X − IDENTITY_REMOVED ≥ +0.005 on ≥ 2 of 3 datasets, and no dataset below −0.003.
- G-B: X ≥ PARAM_MATCHED − 0.002 on all 3 datasets, and X > PARAM_MATCHED on ≥ 2 of 3.
- G-C (MOOC safeguard): X_mooc ≥ PARAM_MATCHED_mooc − 0.005.

Selection: among candidates passing G-A..C, promote the higher mean MRR over D3. If the two differ by < 0.002,
promote HKPR (fewer parameters).
Fallback 1: if no candidate passes G-B but one passes G-A, promote the best of {HKPR_PM, PARAM_MATCHED} by mean
D3 MRR. The paper is then framed as the decayed-bilinear/partition readout with limited novelty, and this is stated.
Fallback 2: if nothing passes G-A, stop the method claim. Report a negative result.

Mechanism attribution is reported and not required for promotion. It is required for any mechanism claim:
- M1 (affinity): HKPR − HKPR_KERNEL_ONLY ≥ +0.003 on ≥ 2 of 3.
- M2 (time kernel): HKPR − HKPR_NODECAY > 0 on ≥ 2 of 3.
- M3 (Hawkes repeat prediction): UCI repeat-stratum MRR, HKPR − IDENTITY_REMOVED ≥ +0.005.

## Stage C — confirmation (inner confirmation block; selection on validation-A; seeds 0, 1, 2)

The datasets are uci, wikipedia, mooc and reddit. The promoted method and PARAM_MATCHED each get 3 seeds.
References are CRAFT-R+A1 and TRACE, each with 3 seeds from Phase 5 on the same confirmation block. They are
reused only if the query identities and candidate-set hashes match; otherwise CRAFT-R+A1 is re-run.
Statistics: seed-mean MRR ± sd. Paired per-query differences on the seed-averaged reciprocal rank use a
query-block bootstrap (95% CI). Holm correction is applied across 4 datasets × 3 comparisons.
Claim criteria:
- "improves CRAFT-R+A1": Holm-significant positive on ≥ 3 of 4 datasets and no significant loss.
- "beats the matched control": the same against PARAM_MATCHED.
- "competitive with TRACE": reported per dataset without pooling.
If time runs out, Reddit seeds are dropped first and this is reported as incomplete.

## Refinement allowance

One evidence-driven refinement per candidate is allowed after Stage S, for example scale initialization or
feature normalization. It must be logged in `DEVIATIONS.md` before it runs. The refined arm is compared against
the same frozen controls and must still pass G-A..C. No refinement may use the confirmation block.

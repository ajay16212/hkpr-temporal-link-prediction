# HKPR_RXM (repeat–explore mixture): preregistration of the exploratory screen

Written 2026-12-20, before any HKPR_RXM run. Approved by the user under a capped budget. HKPR stays the primary method, and HKPR_RXM is always labelled **exploratory**.

## Why this is exploratory (disclosure)
The motivating diagnosis used:
- per-query traces from the **inner confirmation block** (the HKPR vs TRACE breakdown by history bucket);
- training-free probes on the inner selection block.

The inner confirmation block is therefore *not* an unbiased test for HKPR_RXM and will not be used to promote it. Promotion uses the selection-block screen below. The only unbiased evidence will be the official test, scored after a separate freeze (`official/FREEZE_RXM.json`).

## Arms (seed 0, inner selection block (validation-A), the frozen HKPR training recipe unchanged)
- `HKPR_RXM`: learned gate (3 causal source statistics plus a bias) and learned ρ; 5 added parameters.
- `HKPR_RXM_FIXED` (control): fixed gate g = 1/2 and ρ = 1; no added parameters.
- Controls with no new runs:
  - HKPR selection-block MRR from `stageS_results.csv` (frozen);
  - LocalGlobal selection-block MRR from the Phase 4 runs (`selection_mrr`).

## Promotion criteria (all three required; HKPR_RXM against frozen HKPR, selection-block MRR)
- UCI: Δ ≥ +0.020.
- Wikipedia: Δ ≥ +0.005.
- MOOC: Δ ≥ −0.003.

Reddit is not screened, because of the budget. If HKPR_RXM is promoted, it is evaluated officially on UCI, Wikipedia and MOOC only. Reddit is reported as not evaluated.

The fixed-weight control is reported next to it. If HKPR_RXM_FIXED passes and HKPR_RXM does not, the learned gate is not credited, and no fixed-weight variant is promoted after the fact.

## After the screen
- **Pass:** write `official/FREEZE_RXM.json` (sha256 of `phase8c_rxm.py` and every frozen file) **before** any HKPR_RXM official job. Evaluate seeds 0–2 on official test for UCI, Wikipedia and MOOC under `official/PROTOCOL.md`. Report it separately from the primary HKPR results and label it exploratory.
- **Fail:** record the result as a negative finding. Nothing about HKPR_RXM is tuned or rerun.

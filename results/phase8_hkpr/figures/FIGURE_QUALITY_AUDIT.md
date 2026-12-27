# Figure quality audit — Part 0: manuscript-readiness closure revision (2026-12-23)

Pre-closure files are archived in `archive/2026-12-23_pre_closure/` (41 files). No plotted value changed: every figure is regenerated from the same CSVs by the same scripts. Only fonts, layout, labels, one hatch and the text placement changed.

## 0.1 Type size at placement (IEEE: about 9–10 pt where practical; Helvetica/Arial)

- **Fig. 1** (draw.io, 960 px canvas = 7.16 in, 1 px = 0.537 pt). Body and labels went from 11–15 px (5.9–8.1 pt) to 16 px (8.6 pt). Panel titles are 18 px bold (9.7 pt) and the container title is 17 px (9.1 pt). History and catalogue node labels are 15 px (8.1 pt).
  - **Not fully at 9 pt:** body text is 8.6 pt. MathJax sub- and superscripts render smaller, as in any typeset formula.
  - The canvas height grew from 488 to 548 px (4.02 in at placement).
- **Fig. 2** is unchanged in size: body 13 px (9.3 pt), smallest 12 px (8.6 pt), titles 14 px (10 pt).
- **Figs. 3–8 and A1–A4** (matplotlib, Arial). Base, axis labels and panel titles went from 8.5 to 9 pt; ticks and legends from 8 to 8.5 pt; notes and banners from 7.5 to 8 pt; small labels from 7 to 7.5 pt.
  - **Below 8 pt:** the bucket tick labels in Figs. 4/A2 (7.5 pt, three-line labels), the bar value labels in Figs. 6/A4 and the rotated "n/a" or "no queries" markers (7.5 pt).
  - The PDFs are ≤ 7.16 in wide, so placement at column width leaves these sizes unchanged or enlarges them (FIGURE_MANIFEST.md, placement table).

## 0.2 Annotation density: long notes moved to captions

| Figure | Removed from the canvas | Now in |
|---|---|---|
| 3, 7, 5, A1 | two-line axis-range / CI-tick note | Uncertainty block of FIGURE_CAPTIONS.md |
| 4, A2 | share / n / "no queries" note | Fig. 4 caption (in-plot "no queries" and "n = 0" markers kept) |
| 6 | five-line budget, timing and PARAM_MATCHED note | Fig. 6 caption (generator still prints the generated text for checking) |
| 8 | block-definition note | Fig. 8 caption |
| A3 | three-line failed-candidate / D9.7 note | Fig. A3 caption, with the corrected smoke-test wording (E-P1) |
| A4 | "Exploratory screen; not promoted" | caption. The in-figure text is now "Reddit not screened (no data, not zero)" |
| 1 | S ∈ ℝ^{C×L}, mask values, projection biases, 64×64, FFN dimensions, Linear(1→64), MLP dimensions, L = 30, "A₀ = 0 ⇒ CRAFT-R at init.", the four-line kernel formula block | Fig. 1 caption |

Kept on canvas: the development-data banners, the missing-data markers ("ablations not run on Reddit (no data; not a zero effect)", "no queries", "n/a", "Reddit not screened"), the markers for MRR < 0.02, the CI end ticks, and the PARAM_MATCHED asterisk.

## 0.3 Fig. 1 code consistency (re-checked against `D:/R/CRAFT/models/modules.py`, `CRAFT.py`, `scripts/phase8_hkpr.py`)

- **Attention:**
  - biased W_Q, W_K, W_V (64×64);
  - logits QKᵀ/√32 + M, with M = 0 where `src_neighb_seq != 0` and −10⁴ elsewhere;
  - softmax, then dropout, then ·V;
  - heads concatenated, then W_O, then dropout, then **LN, then + query**. The figure draws "W_O, LN" before the "+" with q^(ℓ−1).
- **FFN:** dense 64→256, GELU, dense 256→64, dropout, then **LN, then + input**. The figure draws "FFN, LN" before its "+".
- **Inputs:** keys are shared across layers and the query chains from layer to layer. History input is LN(E[x] + P); candidates are LN(E[c]). No rotary embedding. Padding index 0 is excluded.
- **HKPR:** hooks on the `query`/`key` outputs; logits recomputed without the mask; log π = −∞ on padding.
- **Value read-out:** relabelled from Σ_m a_m ṽ_m to the equivalent aᵀṼ to fit the larger type.
- **Panel (a):** the title "Temporal graph" became "Input graph" to fit the larger type.

## 0.4 Fig. 2 mathematical corrections

- Minima and argmin are restricted to 𝒱: 𝒯 = argmin_{m∈𝒱} Δ_m, and min_{m∈𝒱} Δ_m in the clip conditions.
- LME_S(s) = log(|S|⁻¹Σ_{m∈S} e^{s_m}) is defined, and the limits are stated "for fixed logits s, 𝒱 ≠ ∅".
- θ → 0 limit, verified: π_j → uniform on all tied nearest events, so φ_j → LME_𝒯(s).
- Raw and clipped mass are distinguished: κ_j^raw (panel c), κ_j = max(κ_j^raw, −20) (panel e).
- The identity is written with κ_j^raw and the condition 𝒱 ≠ ∅; it equals κ_j when unclipped.
- Panel (d) box now reads "Hawkes-kernel-inspired; not a fitted Hawkes process".
- Panel (f) now reads "A₀ = 0 ⇒ same outputs as CRAFT-R, given identical backbone weights and execution".
- Panel (a) is titled "Standard: …". The caption says the softmax-invariance and LSE identities are standard properties, not contributions.

## 0.5 Fig. 6 and Fig. 7 wording

- **Fig. 6:**
  - panel titles "(a) parameter count", "(b) runtime, mean ± SD", "(c) runtime per epoch";
  - axis titles "added trainable parameters (count, vs CRAFT-R+A1)" and "mean training-loop time per run / per epoch (s)".
  - The caption states:
    - the recorded training loop only;
    - the unequal patience and epoch caps, with CRAFT-R+A1 having the more generous budget;
    - that a shorter total time is not evidence of lower cost, and that per epoch HKPR is slower on every dataset (verified from `official_results.csv`);
    - that PARAM_MATCHED is a larger-capacity control;
    - the exact heuristic exclusion: TRACE fits 31 weights by its own routine, LocalGlobal has none, and only end-to-end wall time is recorded for them.
- **Fig. 7:**
  - the header reads "Primary evidence: seeds 0–2 (preregistered). Secondary five-seed robustness extension: seeds 0–4 (contains seeds 0–2; not an independent replication)";
  - the legend reads "seeds 0–4 (secondary five-seed robustness extension)".

## 0.6 Accessibility (colour vision and grayscale)

- **Validator** (dataviz `validate_palette.js`, light mode) on the five main slots #D55E00, #0072B2, #56B4E9, #009E73, #CC79A7: no check fails, two warnings.
  - (i) Deutan ΔE 7.6 for #CC79A7 ↔ #009E73 (LocalGlobal ↔ TRACE). This is in the 6–8 band, legal only with secondary encoding. Present: marker ▼ vs ▲ in forests and line plots; LocalGlobal bars hatched "////", TRACE bars now hatched "\\\\".
  - (ii) #56B4E9 (PARAM_MATCHED) is below 3:1 contrast on white. Relief: dark marker edges, the dot hatch, and the direct row labels in forests.
- **Grayscale** (relative luminance → gray level): HKPR 129, CRAFT-R+A1 108, PARAM_MATCHED 169, TRACE 137, LocalGlobal 146, NODECAY 171, KERNEL_ONLY 126, LOP2 147, HKPR_R 76.
  - HKPR and TRACE were near-identical solid bars. **Fix:** TRACE bars now carry a backslash hatch (the only style change).
  - A grayscale render of Fig. 4 was inspected: all bar types are distinguishable by hatch except HKPR vs CRAFT-R+A1. Both are solid, but they differ in gray level (129 vs 108), keep a fixed order and have a legend. **Disclosed limitation.**
  - Forests and time-block plots carry marker shapes and text row labels, so identity never depends on colour.

## 0.7 Inspection

Every regenerated PNG was opened at full width and checked for label collisions and clipping. Fixes made during inspection:
- **Fig. 1:** the panel (a) title was wrapping; the panel (b) title collided with the layer container; a wire crossed the panel (c) title (now placed right of the hook wire); the query text overlapped the timeline; boxes overflowed after the font increase.
- **Fig. 2:** the "standard" note collided with the softmax label (moved into the title); "(all ties)" wrapped (moved to the caption).
- **Fig. 5 and A1:** the one-row legend exceeded 7.16 in (now three columns).
- **Fig. 6:** the (b) y-label collided with the "10,752" label (wspace raised, width reduced).
- **Fig. 7 and 3:** empty space above the legend (legend raised).
- **Fig. A1:** the Wikipedia tick labels ran together (MaxNLocator(4)).
- **Fig. A3:** y-labels overlapped the neighbouring panels' CIs (two-line labels, wspace 0.95).

---

# Figure quality audit: final corrections and closure (2026-12-23)

**Status: closed.**
- Part I (this section) records the final publication corrections and the reorganisation into one manuscript with an appendix.
- Part II is the earlier audit record, kept unchanged for traceability. Its figure numbers and folders (S1–S6, `supplementary/`) are superseded; the mapping is in §I.1.

## I.1 Organisation (single manuscript + appendix)

| Final | File | Former | Evidence class |
|---|---|---|---|
| Fig. 1 | `main/fig1_hkpr_architecture` | Fig. 1 | schematic |
| Fig. 2 | `main/fig2_hkpr_mechanism` | Fig. 2 | schematic |
| Fig. 3 | `main/fig3_official_forest` | Fig. 3 | **primary**: official test, seeds 0–2 |
| Fig. 4 | `main/fig4_official_recency_buckets` | Fig. 4 | primary (seeds 0–2) |
| Fig. 5 | `main/fig5_mechanism_ablation` | Fig. 5 | development only (banner in figure) |
| Fig. 6 | `main/fig6_efficiency` | Fig. 6 | official runs, descriptive (seeds 0–4) |
| Fig. 7 | `main/fig7_five_seed_extension` | S3 | five-seed extension: **secondary** to Fig. 3 |
| Fig. 8 | `main/fig8_time_blocks` | S4 | primary (seeds 0–2), descriptive |
| Fig. A1 | `appendix/figA1_inner_forest` | S1 | development only |
| Fig. A2 | `appendix/figA2_inner_recency_buckets` | S2 | development only |
| Fig. A3 | `appendix/figA3_exploratory_screens` | S5 | development only; failed candidates |
| Fig. A4 | `appendix/figA4_repeat_explore_screen` | S6 | development only |

- Fig. 7's header in the figure reads: "Primary evidence = seeds 0–2 (preregistered); seeds 0–4 = secondary five-seed robustness extension".
- Superseded versions are archived and nothing was deleted:
  - `archive/2026-12-23_pre_redesign/` (24 files);
  - `archive/2026-12-23_pre_final/` (main, supplementary, sources and docs before these corrections; copies hash-verified);
  - `archive/2026-12-23_intermediate_supplementary/` (18 files). This holds the former active `supplementary/` folder. Its files differed from the pre-final copies, so the folder was moved rather than deleted.

## I.2 IEEE graphics guidance (checked 2026-12-23)

Sources (IEEE Author Center, "Create graphics for your article"):
[File formatting](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/file-formatting/) and
[Resolution and size](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/).

What the guidance says:
- Type should appear at about 9–10 pt when viewed at full size. Typefaces and sizes should be consistent across graphics.
- Fonts: Helvetica, Times New Roman, Arial, Cambria or Symbol; fonts embedded in PDF.
- Widths: 3.5 in for one column, 7.16 in for two columns; maximum 7.16 × 8.8 in.
- Resolution: at least 300 dpi for colour or greyscale, at least 600 dpi for line art.
- Formats: PS, EPS, PDF, PNG or TIFF.

These are the general IEEE journal pages. An IEEE Access-specific override was not found [verify with the journal's submission system at upload].

## I.3 Measured compliance (final files)

| Figure | PDF size (in) | Text size at print width | Meets 9–10 pt? |
|---|---|---|---|
| Fig. 1 | designed for 7.16 in width (960 px canvas) | about 5.9–8.1 pt (11–15 px; 1 px ≈ 0.54 pt) | **no** (residual; see I.6) |
| Fig. 2 | 7.14 × 6.10 | about 8.6–10 pt (12–14 px at 720 px = 7.16 in) | mostly; smallest labels about 8.6 pt |
| Figs. 3–8, A1–A4 | all ≤ 7.16 wide, ≤ 7.7 tall | 8.5 pt labels and titles, 8 pt ticks, 7–7.5 pt notes, at 100% (no downscaling) | **no** for ticks and notes (residual) |

- Every PDF is at most 7.16 in wide, so no figure is shrunk on placement. The PDFs measured as: Fig. 3 6.77, Fig. 4 6.07, Fig. 5 7.05, Fig. 6 7.08, Fig. 7 6.77 × 7.69, Fig. 8 6.54, A1 6.99, A2 6.07, A3 6.89 and A4 3.37 in wide.
- Before the final reflow, Figs. 3, 5, 6, A1 and A3 were 7.2–8.1 in wide. That would have scaled their fonts down by up to 11%. Wrapping the long notes and adjusting margins fixed it.
- Height is within the 8.8 in maximum for every figure. The tallest is Fig. 7, at 7.69 in.
- Resolution: PNGs are 600 dpi; PDF and SVG are vector.
- Font: Arial/Helvetica family throughout.

## I.4 Corrections applied (per request)

| Request | Resolution | Where |
|---|---|---|
| Small annotations in Figs. 1–2 at print width | Fig. 2 rebuilt at a 720 px = 7.16 in canvas (fonts 12–14 px ≈ 8.6–10 pt), with text density reduced. Fig. 1 fonts raised by 1 px throughout (≈ 5.9–8.1 pt); the t^lu_c, n_c and "GELU; dropout omitted" annotations moved to the caption. | `phase8_fig1_drawio.py`, `phase8_fig2_drawio.py` |
| θ → 0 limit with tied minimum ages | Now "→ LME over 𝒯 = argmin Δ (tied nearest events)", stated for fixed valid logits and nonempty 𝒱. θ → ∞ gives the LME over 𝒱. | Fig. 2(d), caption |
| Adapter-gradient wording | "∂L/∂ϑ = 0 while A = 0; A ≠ 0 permits, but does not guarantee, ∂L/∂ϑ ≠ 0" | Fig. 2(f), caption |
| Clipping conditions and identity scope | "clip binds ⇔ Σ_𝒱 e^{−Δ/θ_j} < e^{−20}"; necessary min Δ > 20θ_j; sufficient min Δ > θ_j(20 + log|𝒱|). Identity box: "if 𝒱 ≠ ∅ and κ_j unclipped … intensity form; not a fitted Hawkes process" | Fig. 2(d, e), caption |
| Narrow-CI visibility (values unchanged) | CI line width 1.6, dark end caps drawn above the marker; marker size 3.6. The same numbers are read from CSV. | Figs. 3, 5, 7, A1 |
| Independent axis scales | In-figure note on every forest ("Each panel has its own x-axis range …") and on Fig. 8 (y-axis); also in captions | Figs. 3, 5, 7, 8, A1, A3 |
| Missing vs measured near-zero buckets; small n | n shown when n < 1,000. Markers above bars for measured MRR < 0.02. "no queries" text plus "n = 0" for empty buckets. In-figure legend entry and note. | Figs. 4, A2 |
| Development-only labelling | Orange banner "Development data only (inner blocks of the official training prefix); no official test data" | Figs. 5, A1–A4 |
| Efficiency error bars, timing scope, budgets | In-figure note, generated from `official/training_budgets.csv`: ±1 SD over 5 seeds; training loop only; patience 10 vs 8; CRAFT-R+A1 max epochs 120 on MOOC; all stopped by patience | Fig. 6 |
| PARAM_MATCHED not exactly matched | Label "PARAM_MATCHED\*". Note: "adds 10,752 parameters: a capacity control, not exactly parameter-matched to HKPR (+3,075)" (numbers computed from `official_results.csv`) | Fig. 6, captions |
| Chronological block construction | Fig. 8 note and caption: test queries in time order, 10 contiguous near-equal-count blocks (`np.array_split`), block 1 earliest | Fig. 8 |
| Failed exploratory candidates; post-exposure choice | Fig. A3 note: "Failed exploratory candidates … none was run on the official test. LOP2 and HKPR_R were chosen after official seed-0 test results had been seen (DEVIATIONS.md D9.7)" | Fig. A3, caption |
| Preserve unfavourable results | No point, bar or panel removed; all losses and n.s. results drawn as measured | all |

Each figure was rendered and inspected as a 600-dpi PNG after its last change: no overlaps, no clipped text, and banners clear of legends.

## I.5 Palette

The palette is unchanged from Part II §7. No FAIL. The two WARN results (the deutan pair #CC79A7/#009E73 at ΔE 7.6, and the low contrast of #56B4E9) are mitigated by markers, hatches and legends.

## I.6 Residual issues (disclosed, not fixed)

1. **Font size below 9–10 pt.**
   - Fig. 1 is at about 5.9–8.1 pt. Full compliance needs a split into two figures or a redesign, which was not requested ("do not redesign satisfactory figures unnecessarily").
   - Matplotlib figures use 8–8.5 pt with 7–7.5 pt notes. Raising them to 9 pt would require taller figures, or moving the notes into the captions.
2. **draw.io PDF text layer.** The invisible, selectable text layer of the Fig. 1–2 PDFs holds the TeX label source; the rendering is correct. If the publisher's checker objects, use the SVG or the 600-dpi PNG.
3. **Uncertainty scope.** CIs are conditional on the evaluated seeds (query-level variability only). This is stated in the captions.
4. **Fig. 2 schematics** are illustrative, not data. The caption says so.

---

# Part II: earlier audit record (unchanged; numbering superseded by §I.1)
# Figure quality audit: source audit, architecture figures, experimental figures

Date: 2026-12-23. Status: **complete.** Stage 1 (sections 1–4) covered the source audit and Figure 1, and the author approved Figure 1's design. Stage 2 (sections 5–8) finalised Figure 1, added Figure 2, regenerated every experimental figure, and cleaned up the folder.

## 1. Source and data verification

### 1.1 Five-seed extension

The five-seed extension is **complete**. All 32 seed-3/4 jobs exited with return code 0 (`official/queue_s34_ledger.jsonl`). Finalize ran at 14:50 on 2026-12-23.

`official_summary_s5.csv` has n = 5 for every stochastic method × dataset × protocol cell. LocalGlobal is deterministic and has n = 1.

`FINAL_REPORT.md` integrity:
- 84 official runs (52 primary + 32 extension), each test set scored exactly once.
- FREEZE re-hash: 21 files, 0 mismatches.
- One freeze record, and one negatives hash per dataset.
- 0 disagreements between the per-query RR files and the CSV.

One verdict changes between the three-seed and five-seed analyses: wikipedia STD vs PARAM_MATCHED. It is "HKPR lower" with three seeds and "no significant difference" with five (p_Holm 0.074). The three-seed result stays the primary evidence.

### 1.2 Architecture, checked against code and official checkpoints

Sources: CRAFT.py, modules.py, phase8_hkpr.py, and the `checkpoint_best.pt` of one HKPR run per dataset.

| Item | Verified value |
|---|---|
| History | last L = 30 destinations with τ_m < t; ages Δ_m = t − τ_m (float64, clamped ≥ 0 within one float32 ulp, otherwise abort) |
| Keys | K = LN(E[x_m] + P_m) ∈ ℝ^{30×64}, shared by both layers |
| Queries | Q⁽⁰⁾ = LN(E[c]); each layer's output is the next layer's query |
| Projections | W_Q, W_K, W_V: 64×64 each, **with bias** (checkpoint shapes (64,64) + (64,)) |
| Logits | s = q̃·k̃/√32 + M, where M = 0 for real history and −10⁴ for padding (additive, from x_m ≠ 0) |
| Attention block | softmax_m → attention dropout → Σ_m a_m ṽ_m → W_O (dense) → dropout → LN → **+ q** (residual) |
| FFN | Linear 64→256 → GELU → Linear 256→64 → dropout → LN → **+ input** (residual) |
| Layers and heads | 2 layers, H = 2 heads, d_h = 32 (`hkpr_meta`) |
| Time feature | t − t^lu_c → **Linear(1→64)** → LN (`MLP(num_layers=1)` is a single Linear with no activation) |
| Repeat feature | n_c = Σ_m 1[x_m = c] → Linear(1→64) → LN |
| Scorer input | x_c = [h_c⁽²⁾ ‖ time ‖ repeat] ∈ ℝ¹⁹² on all four datasets |
| Output MLP | Linear 192→192 → PReLU → Linear 192→1, no skip connection |
| HKPR logits | **Recomputed, not captured.** Forward hooks store the W_Q and W_K Linear outputs (bias included), and HKPR rebuilds S = Q̃K̃ᵀ/√d_h without M. Padding is excluded through log π = −∞. HKPR's mask (seq > 0) selects the same positions as CRAFT's (clamped seq ≠ 0). The cache is not detached, so HKPR's gradients reach W_Q, W_K and the embeddings. |
| Kernel | log π_j = log_softmax_m(−Δ_m/θ_j); κ_j = LSE_m(−Δ_m/θ_j), clipped at ≥ −20; θ_j = exp(log θ_j), initialised at {1, 10, 100} × median gap |
| φ | φ_j^{(ℓ,h)}(c) = LSE_m(s + log π_{j,m}); 2 × 2 × 3 = 12 features |
| Empty history | every slot is temporarily treated as valid so that log π stays finite; then φ := 0 (multiplied by `has`), κ := −20, indicator := 1. The code comment calls this a "dummy uniform kernel", but with learned θ the temporary kernel is −Δ/θ over all slots. It is overwritten in either case. |
| Adapter | A ∈ ℝ^{192×16}, no bias, zero-initialised; added to the output-MLP input by a pre-forward hook |
| Parameters | 3,072 (A) + 3 (log θ) = **3,075**, matching the recorded `added_trainable_parameters` on all datasets |
| Loss | `full_catalogue_cross_entropy`: softmax CE over the training catalogue (e.g. 1,459 destinations on UCI). `alpha` is unused by this objective. |

### 1.3 Errors found in the previous Figure 1 (now archived)

1. It showed HKPR reading the "pre-softmax logits through a hook". In the code, the hooks capture Q̃ and K̃ and HKPR recomputes the logits without the mask.
2. The W_V, b_V projection was missing, and so was the additive mask M.
3. The time and repeat features were labelled "MLP"; each is a single Linear(1→64).
4. The FFN, its GELU, and both residual connections were not shown explicitly.
5. The 3,075 parameters were not broken down into 3,072 + 3.

## 2. Defects in the existing experimental figures (to be fixed in stage 2)

| Figure | Defects |
|---|---|
| fig_forest_official | The MOOC–LocalGlobal CI of the FC panel overlaps the STD row labels. Row labels are repeated in both panels. Dataset order is alphabetical (MOOC, Reddit, UCI, Wikipedia), unlike the tables (UCI, Wikipedia, MOOC, Reddit). No method legend. Tiny CIs are invisible. |
| fig_forest_inner | Dataset order differs again (UCI, Wikipedia, MOOC, Reddit, by method). Baselines and ablations are mixed in one list. No legend. |
| fig_buckets_official / _inner | The suptitle overlaps the panel titles. The tick labels "rank 5+" and "new pair" collide. The cold bucket is shown only for UCI, and its MRR (≈ 0.001) looks like a missing bar. The bucket definitions are not stated in the figure. The legend sits inside the plot. |
| fig_seed_extension | The seeds 0–4 colour (orange) is the same as TRACE's colour elsewhere. The panels are very tall, with repeated labels. |
| fig_time_blocks_official | The CRAFT-R+A1 amber and the TRACE orange are hard to tell apart under colour-vision deficiency. Panels have independent y-scales (disclosed only in the title). Dataset order is not the canonical one. |
| fig_exploratory_screens | The x-axis title repeats on every panel. The title uses colour as the only cue for "criterion met". |
| fig_rxm_screen | The legend overlaps the bars. The title contains a filename (RXM_PREREGISTRATION.md). HKPR_RXM green and LocalGlobal teal are confusable. |
| fig_efficiency | **Missing Reddit ablation runs are plotted as 0 s** (`... if v else 0`). The time plotted is `train_seconds` (training loop only; selection and confirmation evaluation are excluded), and the axis does not say so. |
| Mechanism and ablation | No dedicated figure exists; the ablations appear only inside fig_forest_inner. |

Bucket definitions, verified in `phase8_buckets.py`:
- recency rank of the positive among the source's previously seen destinations, ordered by last-interaction time and computed over the full causal past (not only the 30-event window);
- buckets: rank 0 ("last"), 1–4, 5 and above, new pair with a known destination, and cold (destination never seen);
- shares sum to 1 per dataset and scope.

The cold bucket holds 1.8% of queries on UCI and under 0.07% on Wikipedia, MOOC and Reddit.

## 3. Organisation

- `figures/archive/2026-12-23_pre_redesign/` holds all 24 earlier files. Each copy was hash-verified against its original. After stage 2, all 24 root files were re-checked as hash-identical to their archive copies and then removed from the active root.
- `figures/architecture_src/` holds the editable draw.io sources.
- `figures/main/` and `figures/supplementary/` are the manuscript outputs.

## 4. Figure 1 (stage 1 deliverable)

Generator: `scripts/phase8_fig1_drawio.py`.

Files:
- source: `architecture_src/fig1_hkpr_architecture.drawio` (313 native cells, MathJax labels);
- exports: `main/fig1_hkpr_architecture.{pdf,svg,png}`. The PNG is 4296 × 2148 px, which is 600 DPI at 7.16 in (IEEE double column).

Visual checks (PNG and PDF inspected):
- no wire crossings;
- no text overlaps;
- all math is rendered (0 raw `\(` strings in the SVG).

Known limitation: the draw.io PDF keeps the TeX label source as its invisible, selectable text layer.

## 5. Figure 1 finalisation (stage 2)

Each change below was checked against `phase8_hkpr.py`, `nl_fast.py` (GpuLastUpdate) and CRAFT. The approved layout was kept.

| Request | Change |
|---|---|
| Padding excluded from kernel normalisation | The kernel box now states π_j = softmax over m ∈ 𝒱, and "padded m ∉ 𝒱: log π_{j,m} = −∞". This matches `log_kernel` (`masked_fill(~valid, -inf)`). |
| Layer indexing | The input to layer ℓ is labelled q_c^(ℓ−1) on both the W_Q wire and the residual stub. The output is labelled "→ q_c^(ℓ); h_c^(2) = q_c^(2)". The earlier mixed q^(ℓ)/q^(ℓ+1) labels are gone. |
| t^lu_c | Annotated as the last event of c, as source or destination, strictly before t, with input −10⁵ if c has no prior event. This matches GpuLastUpdate and CRAFT's NO_HISTORY handling. |
| n_c | Annotated as a count over the L = 30 history window. This matches `Σ_m 1[x_m = c]` over the truncated window. |
| Clipping | Changed to κ_j = max(LSE_{m∈𝒱}(−Δ_m/θ_j), −20) (`clamp_min(KAPPA_FLOOR)`). |
| Empty history | Kernel box: "𝒱 = ∅: φ = 0, κ_j = −20, 𝟙 = 1". |
| Print readability | At 7.16 in, the 960 px canvas gives 10 px ≈ 5.4 pt (smallest: annotations and subscripts), 11 px ≈ 5.9 pt and 13 px ≈ 7 pt (panel titles). All text was read in a 600-dpi crop; nothing is clipped or overlapping. See §8 for the residual font-size risk. |

The figure has 315 cells. It was re-exported to PDF, SVG and PNG (4296 × 2148 px, tagged 600 dpi), and the PDF render was inspected with pdftoppm.

## 6. Figure 2 (new)

Generator: `scripts/phase8_fig2_drawio.py`, which reuses Figure 1's draw.io helpers.
- Source: `architecture_src/fig2_hkpr_mechanism.drawio` (99 cells).
- Exports: `main/fig2_hkpr_mechanism.{pdf,svg,png}` (4296 × 1915 px, 600 dpi).
- Layout: six panels in a 3 × 2 grid. Figure 1 shows *where* HKPR attaches; Figure 2 shows *what* it computes, so the two do not duplicate each other.

| Panel | Content, and the code that confirms it |
|---|---|
| (a) | Softmax shift invariance against LSE shift equivariance. The bars are schematic. The claim is limited to "the attention read-out is invariant to a candidate-specific shift; no logit-level term reaches the scorer". |
| (b) | Logits recomputed from the hooked W_Q/W_K outputs, bias included, without M; four maps (ℓ, h ∈ {1, 2}); the cache is not detached (`scores_from_cache`, `_attention_modules`). |
| (c) | Masked multi-scale kernels: log k = −Δ/θ on 𝒱 and −∞ otherwise; π and κ; θ = exp(ϑ), initialised at (1, 10, 100) × the median positive gap between distinct training timestamps (`phase7_repr._fit_median_gap`, `SCALES`). |
| (d) | φ = LSE(s + log π) = log Σ π e^s; shift equivariance; the θ → ∞ and θ → 0 limits. The identity e^{φ+κ} = Σ e^{−Δ/θ} e^s is stated as an intensity *form*: unclipped κ only, truncated history, zero base rate, explicitly "not a fitted Hawkes process". |
| (e) | f_c ∈ ℝ¹⁶ = 12 φ + 3 κ + 1 indicator. κ and the indicator are per query, broadcast to every c (`kappa_f ... expand(b, c, -1)`). The clipping condition is necessary but not sufficient (LSE ≥ max ⇒ clipping requires min Δ > 20θ). The empty-history rule follows the code, not its comment (see §1.2). |
| (f) | Zero-initialised adapter: ∂L/∂A = Σ g fᵀ, generally ≠ 0 at step 0; ∂L/∂ϑ = 0 while A = 0, because ∂L/∂f = Aᵀg; 192·16 + 3 = 3,075. |

All panels were inspected in the 600-dpi PNG and in the PDF render. There are no overlaps, all math is rendered, and the SVG contains 0 raw `\(` strings.

## 7. Experimental figures (regenerated by `scripts/phase8_figures.py`)

Fixes applied to every figure:
- Data comes only from the CSVs, with no hand-typed values.
- Dataset order is fixed: UCI, Wikipedia, MOOC, Reddit.
- Each method keeps a fixed Okabe–Ito colour, plus its own marker and, for bars, its own hatch.
- Text is Arial at 7 pt base. Backgrounds are white. Legends sit outside the axes.
- Titles contain no filenames.
- FC and STD are always in separate panels.
- Significance is shown by fill: filled = CI excludes 0 and Holm p < 0.05.
- Missing data is labelled "not run" or "n/a" and never drawn as 0.
- Unfavourable results are kept.

Palette check (`validate_palette.js`): no FAIL. There are two WARN results:
- the deutan pair #CC79A7 / #009E73 (ΔE 7.6);
- the low contrast of #56B4E9 (2.31).

Both are mitigated by secondary encoding: distinct markers, hatches on PARAM_MATCHED and LocalGlobal, and legends.

| Figure | Previous defect → resolution | Inspected |
|---|---|---|
| Fig. 3 official forest | Overlapping CI and labels, alphabetical order, no legend → 4 × 2 grid (datasets × FC/STD), left-aligned panel titles, column headers, shared legend below, hspace 0.78 | yes |
| Fig. 4 official buckets | Suptitle and tick collisions, cold bucket looked missing, definitions absent → 2 × 2 grid, all five buckets, share and (n) in the tick labels, "n = 0" for empty buckets, legend on top; definitions in the caption | yes |
| Fig. 5 mechanism ablation | No dedicated figure → new 2 × 2 figure with HKPR_NODECAY and HKPR_KERNEL_ONLY rows; the Reddit panel reads "ablations not run on Reddit" | yes |
| Fig. 6 efficiency | **Missing Reddit ablations drawn as 0 s**; runtime undefined → (a) added parameters (ablations marked "dev."); (b, c) official runs, mean ± SD over seeds 0–4; the runtime definition is in the caption; a note that (b, c) do not apply to TRACE and LocalGlobal | yes |
| Fig. S1 inner forest | Baselines and ablations mixed → baselines only (ablations moved to Fig. 5) | yes |
| Fig. S2 inner buckets | Same as Fig. 4; the Reddit "cold n = 0" label was clipped → xlim widened to (−0.6, 4.6) | yes (after fix) |
| Fig. S3 seed extension | Orange clashed with TRACE; very tall → dodged black circle (seeds 0–2, primary) and grey diamond (seeds 0–4, extension) in the Fig. 3 grid | yes |
| Fig. S4 time blocks | Amber/orange CVD clash; order → method colours and markers, canonical order, independent y-scales stated in the caption | yes |
| Fig. S5 screens | **`sharey` overwrote the HKPR_RXM row labels with the next panel's labels ("vs TRACE" instead of "vs HKPR")** → sharey removed, so each panel carries its own reference labels (checked against `exploratory_screens.csv`); fewer ticks; legend moved below the x-labels | yes (after fix) |
| Fig. S6 RXM screen | Legend over the bars, filename in the title, green/teal confusion → legend outside the axes, value labels, HKPR_RXM orange family with a hatch for the fixed-weight variant | yes |

Verified definitions:
- **Buckets:** see §2. Cold-bucket MRRs (UCI n = 113, MRR ≈ 0.001) are real measurements.
- **Runtime:** `train_seconds` covers the training loop only; selection and confirmation evaluation are excluded. For example, wall time ≈ train + selection + confirmation, so 1511 + 340 + 6.7 ≈ 1866 s for one run.
- **Seeds:** Figs. 3, 4 and S4 use seeds 0–2, the preregistered primary. Fig. 6(b, c) uses seeds 0–4 because timing is descriptive. Fig. S3 shows both analyses side by side.

## 8. Residual issues (not fixed; disclosed)

1. **Font size at print scale.** Matplotlib figures use a 7 pt base, with 5.5–6 pt for value, "n/a" and tick labels. The draw.io figures reach about 5.4 pt for their smallest annotations. If IEEE Access enforces an 8 pt minimum for figure text [verify against the current IEEE Author Center graphics guidance], Figs. 1–2 would need to run at full page width or have their annotations moved into the caption, and the matplotlib base size would need to rise.
2. **draw.io PDF text layer.** The invisible, selectable text layer contains the TeX source of the labels. The rendering itself is correct. If the publisher's PDF check complains, use the SVG or the 600-dpi PNG.
3. **Uncertainty scope.** The CIs reflect query-level variability with seed-averaged scores, not between-seed variance. This is stated in the captions; seed-level signs are in `official/robustness*.csv`.
4. **Fig. 2 schematics.** The bars and curves in (a) and (c) are illustrative, not data. The caption says so.

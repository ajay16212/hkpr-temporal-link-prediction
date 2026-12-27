# Phase 8 figure manifest (2026-12-23)

Root: `results/phase8_hkpr/figures/`

| Folder | Contents |
|---|---|
| `main/` | Main-text figures 1–6, each as PDF, SVG and 600-dpi PNG. |
| `supplementary/` | Supplementary figures S1–S6, same three formats. |
| `architecture_src/` | Editable draw.io sources for Figs. 1–2. |
| `archive/2026-12-23_pre_redesign/` | The 24 superseded figure files, kept as hash-verified copies. They were removed from the active root after verification. |

Documentation:
- `FIGURE_CAPTIONS.md`: captions.
- `FIGURE_QUALITY_AUDIT.md`: defects found and fixed.
- This file: what each figure is and where it comes from.

## Regeneration
All commands run from the repository root with the `gdb` environment. No figure contains a hand-typed result value.

| Figures | Command |
|---|---|
| 3–6 and S1–S6 | `python scripts/phase8_figures.py` (reads CSVs only; also called by `scripts/phase8_official_finalize.py`) |
| Fig. 1 source | `python scripts/phase8_fig1_drawio.py` → `architecture_src/fig1_hkpr_architecture.drawio` |
| Fig. 2 source | `python scripts/phase8_fig2_drawio.py` → `architecture_src/fig2_hkpr_mechanism.drawio` |

Exports of Figs. 1–2, using draw.io 32.8.0 (`draw.io.exe`):
```
draw.io.exe --export --format png --crop --border 6 --width 4296 --output main/<name>.png architecture_src/<name>.drawio
draw.io.exe --export --format svg --crop --border 6 --output main/<name>.svg architecture_src/<name>.drawio
draw.io.exe --export --format pdf --crop --border 6 --output main/<name>.pdf architecture_src/<name>.drawio
```
After export, the PNG is re-tagged with 600-dpi metadata (Pillow `save(dpi=(600, 600))`; pixels unchanged), so that 4296 px = 7.16 in. The PDF page measures 9.5 in wide; place it with `width=\textwidth`.

## Figures

**Recommendation:** six main-text figures, with everything else in the supplement. Figs. 1–2 explain the method. Fig. 3 is the preregistered primary result, including its unfavourable cells. Fig. 4 shows where the gains come from. Fig. 5 supports the mechanism claim. Fig. 6 shows the cost of the 3,075 added parameters. The development, extension, stability and screening evidence (S1–S6) supports the claims but is not needed to state them.

| # | Files (`main/` or `supplementary/`) | Data | Source CSV(s) | Generator | Width |
|---|---|---|---|---|---|
| 1 | `fig1_hkpr_architecture` | architecture (code-verified) | none | `phase8_fig1_drawio.py` | 7.16 in |
| 2 | `fig2_hkpr_mechanism` | mathematical mechanism (schematic) | none | `phase8_fig2_drawio.py` | 7.16 in |
| 3 | `fig3_official_forest` | **official test, seeds 0–2 (primary)**, FC and STD in separate columns | `official/official_paired_tests.csv` | `phase8_figures.py::fig_official_forest` | 6.55 in |
| 4 | `fig4_official_recency_buckets` | official test, FC, seeds 0–2 | `bucket_decomposition_official.csv` (from `phase8_buckets.py --scope official`) | `fig_buckets` | 5.96 in |
| 5 | `fig5_mechanism_ablation` | **development data** (inner confirmation), FC, seeds 0–2; Reddit not run | `stageC_ablation_tests.csv` | `fig_mechanism_ablation` | 6.70 in |
| 6 | `fig6_efficiency` | official runs: parameters; training time, seeds 0–4 mean ± SD | `official/official_results.csv`, `stageC_runs.csv` | `fig_efficiency` | 6.83 in |
| S1 | `figS1_inner_forest` | development data, FC, seeds 0–2 | `stageC_paired_tests.csv` | `fig_inner_forest` | 6.55 in |
| S2 | `figS2_inner_recency_buckets` | development data, FC, seeds 0–2 | `bucket_decomposition_inner.csv` | `fig_buckets` | 5.96 in |
| S3 | `figS3_seed_extension` | official test: seeds 0–2 (primary) vs seeds 0–4 (**supplementary extension**) | `official/official_paired_tests.csv`, `official/official_paired_tests_s5.csv` | `fig_seed_extension` | 6.55 in |
| S4 | `figS4_time_blocks` | official test, seeds 0–2, 10 time blocks | `official/robustness_time_blocks.csv` (from `phase8_robustness.py`) | `fig_time_blocks` | 6.11 in |
| S5 | `figS5_exploratory_screens` | development data, three non-promoted screens | `exploratory_screens.csv` (from `phase8_screens_csv.py`) | `fig_screens` | 6.53 in |
| S6 | `figS6_repeat_explore_screen` | development data, inner selection block, seed 0 | `rxm_screen.csv` | `fig_rxm` | 3.24 in (single column) |

Widths are at 600 dpi as exported. All figures fit the 7.16 in double column. S6 fits the 3.5 in single column.

The five-seed results appear in Fig. 6(b, c), where timing uses all five seeds, and in Fig. S3, where the comparison is explicitly labelled. The primary inferential figures (3, 4, S4) stay on seeds 0–2, as preregistered. The five-seed robustness and time-block results exist as CSVs (`official/robustness_s5.csv`, `official/robustness_time_blocks_s5.csv`) and are not plotted. The bucket decomposition was computed for seeds 0–2 only.

## File inventory at delivery (sha256, first 12 hex characters)

| File | KB | sha256[:12] |
|---|---|---|
| main/fig1_hkpr_architecture.pdf / .png / .svg | 228 / 1796 / 1181 | 448ea4d2ba74 / f0cad4d68291 / 4a7d0998790c |
| main/fig2_hkpr_mechanism.pdf / .png / .svg | 208 / 2090 / 1407 | 4226b51a6787 / d4b85e58927f / 985627e190e3 |
| main/fig3_official_forest.pdf / .png / .svg | 63 / 392 / 72 | 3860cbd89bc0 / 196b36ef1393 / a8d769b7e7a5 |
| main/fig4_official_recency_buckets.pdf / .png / .svg | 96 / 277 / 310 | 28c164bef65f / 9eb8a80ad3af / a061f73f928a |
| main/fig5_mechanism_ablation.pdf / .png / .svg | 63 / 205 / 30 | c6b8c6cfc8dc / 87629337e2c3 / 6cf064842513 |
| main/fig6_efficiency.pdf / .png / .svg | 97 / 259 / 297 | b399757a4146 / 289fa4452d6a / 099b32dc910e |
| supplementary/figS1_inner_forest.pdf / .png / .svg | 53 / 204 / 36 | fbbd40f78d23 / aded4051f071 / 7816a9172179 |
| supplementary/figS2_inner_recency_buckets.pdf / .png / .svg | 96 / 275 / 308 | 22f082be1163 / e2cb2903302d / 9e37df826a07 |
| supplementary/figS3_seed_extension.pdf / .png / .svg | 69 / 408 / 96 | fa6dd1ac58af / 0c0373145389 / 40d7024a5966 |
| supplementary/figS4_time_blocks.pdf / .png / .svg | 63 / 540 / 112 | 696b9dfde3bf / bac8a509b25e / 2291f75d6b8b |
| supplementary/figS5_exploratory_screens.pdf / .png / .svg | 40 / 216 / 25 | a7ab0c9f834e / 6e891260818b / 6dfe77708d97 |
| supplementary/figS6_repeat_explore_screen.pdf / .png / .svg | 31 / 146 / 15 | e43e386be422 / 9871b47c35c4 / f2005e616c28 |
| architecture_src/fig1_hkpr_architecture.drawio | 81 | 907765d3c686 |
| architecture_src/fig2_hkpr_mechanism.drawio | 30 | 13737e3bcd7b |

The matplotlib PDF and SVG files embed creation metadata, so regenerating them changes their hashes even when the plotted content is identical.

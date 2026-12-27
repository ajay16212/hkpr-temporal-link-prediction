# Phase 8 figure manifest: final, closure revision (2026-12-23)

This is one manuscript with an appendix.
- Paths are relative to `results/phase8_hkpr/figures/`.
- Every file comes in PDF and SVG (vector) and PNG (600 dpi).
- SHA-256 digests of every listed file are in `../ARTIFACT_HASHES.csv` (`scripts/phase8_artifact_hashes.py`).

## Main manuscript

| Fig. | Files (`main/`) | Generator | Data source | Evidence class |
|---|---|---|---|---|
| 1 | `fig1_hkpr_architecture.{pdf,svg,png}` | `phase8_fig1_drawio.py` → `architecture_src/fig1_hkpr_architecture.drawio` → `phase8_export_drawio.py` | code and checkpoints (schematic) | schematic |
| 2 | `fig2_hkpr_mechanism.{pdf,svg,png}` | `phase8_fig2_drawio.py` → `architecture_src/fig2_hkpr_mechanism.drawio` → `phase8_export_drawio.py` | mathematics (schematic) | schematic |
| 3 | `fig3_official_forest.*` | `phase8_figures.py` | `official/official_paired_tests.csv` | **primary**: official test, seeds 0–2 |
| 4 | `fig4_official_recency_buckets.*` | `phase8_figures.py` | `bucket_decomposition_official.csv` | primary, seeds 0–2 |
| 5 | `fig5_mechanism_ablation.*` | `phase8_figures.py` | `stageC_ablation_tests.csv` | development only |
| 6 | `fig6_efficiency.*` | `phase8_figures.py` | `official/official_results.csv`, `stageC_runs.csv`, `official/training_budgets.csv` | official runs, seeds 0–4 (descriptive) |
| 7 | `fig7_five_seed_extension.*` | `phase8_figures.py` | `official/official_paired_tests.csv`, `official/official_paired_tests_s5.csv` | five-seed extension: **secondary** |
| 8 | `fig8_time_blocks.*` | `phase8_figures.py` | `official/robustness_time_blocks.csv` | primary, seeds 0–2 (descriptive) |

## Appendix

| Fig. | Files (`appendix/`) | Generator | Data source | Evidence class |
|---|---|---|---|---|
| A1 | `figA1_inner_forest.*` | `phase8_figures.py` | `stageC_paired_tests.csv` | development only |
| A2 | `figA2_inner_recency_buckets.*` | `phase8_figures.py` | `bucket_decomposition_inner.csv` | development only |
| A3 | `figA3_exploratory_screens.*` | `phase8_figures.py` | `exploratory_screens.csv` | development only (failed candidates) |
| A4 | `figA4_repeat_explore_screen.*` | `phase8_figures.py` | `rxm_screen.csv` | development only |

## Editable sources

- `architecture_src/fig1_hkpr_architecture.drawio`
- `architecture_src/fig2_hkpr_mechanism.drawio`

These are native draw.io cells with MathJax labels. Do not hand-edit them: change the generator and regenerate.

## Captions and audit

- `FIGURE_CAPTIONS.md`: final captions with Figs. 1–8 and A1–A4.
- `FIGURE_QUALITY_AUDIT.md`: Part 0 is the closure revision (fonts, notes moved to captions, Fig. 2 mathematics, accessibility); Part I covers the earlier final corrections; Part II is the earlier record.

## Archive (superseded; not for the manuscript)

| Folder | Contents |
|---|---|
| `archive/2026-12-23_pre_redesign/` | first-generation figures (24 files) |
| `archive/2026-12-23_pre_final/` | main/, supplementary/, architecture_src/ and FIGURE_*.md before the final corrections |
| `archive/2026-12-23_intermediate_supplementary/` | the former active `supplementary/` (S1–S6; 18 files) |
| `archive/2026-12-23_pre_closure/` | main/, appendix/, architecture_src/ and FIGURE_*.md immediately before the closure revision (41 files) |

## Placement sizes and type (closure revision)

Measured from the PDF MediaBox (`--crop`/`bbox_inches="tight"` exports). "Placement" assumes the IEEE double-column width of 7.16 in (A4: single column, 3.5 in).

| Fig. | PDF width × height (in) | Placement | Height at placement (in) | Smallest / body / title type at placement |
|---|---|---|---|---|
| 1 | 9.50 × 5.33 | 7.16 (scale 0.754) | 4.02 | 8.1 / 8.6 / 9.7 pt (MathJax sub/superscripts smaller) |
| 2 | 7.14 × 6.28 | 7.16 (≈1.0) | 6.30 | 8.6 / 9.3 / 10.0 pt |
| 3 | 6.84 × 6.15 | 6.84–7.16 | ≤ 6.44 | 8.5 / 9 / 9 pt |
| 4 | 6.09 × 4.64 | 6.09–7.16 | ≤ 5.46 | 7.5 (bucket tick labels) / 9 / 9 pt |
| 5 | 7.03 × 3.52 | 7.03–7.16 | ≤ 3.59 | 8 (banner) / 9 / 9 pt |
| 6 | 7.11 × 2.89 | 7.11–7.16 | ≤ 2.91 | 7.5 (bar value labels) / 9 / 9 pt |
| 7 | 6.98 × 7.15 | 6.98–7.16 | ≤ 7.33 | 8 (header) / 9 / 9 pt |
| 8 | 6.17 × 3.99 | 6.17–7.16 | ≤ 4.63 | 8.5 / 9 / 9 pt |
| A1 | 6.85 × 4.00 | 6.85–7.16 | ≤ 4.18 | 8 (banner) / 9 / 9 pt |
| A2 | 6.09 × 4.85 | 6.09–7.16 | ≤ 5.70 | 7.5 / 9 / 9 pt |
| A3 | 6.51 × 3.02 | 6.51–7.16 | ≤ 3.32 | 8 (banner) / 9 / 8.5 pt |
| A4 | 3.48 × 3.27 | 3.5 (single column) | 3.29 | 7.5 (bar values) / 9 / 8.5 pt |

All widths are ≤ 7.16 in at placement and all heights ≤ 8.8 in. PNGs are 600 dpi.

## Figure 1 PDF hash check (2026-12-23)

Before the closure re-export, the active `main/fig1_hkpr_architecture.pdf` had SHA-256 `5580def2…cf553`, which matched the then-recorded `ARTIFACT_HASHES.csv` entry. The other Fig. 1 PDFs on disk are the superseded archive copies: `archive/2026-12-23_pre_final/main/` (`448ea4d2…`) and `archive/2026-12-23_pre_redesign/` (`a37df0fc…`). A shared PDF whose hash differs from the recorded active hash is therefore one of those superseded versions (or a re-export, since draw.io PDF exports embed creation metadata). The closure revision re-exported Fig. 1, so the active hash changed; the new value is in `../ARTIFACT_HASHES.csv` (regenerated last), and the pre-closure file is preserved as `archive/2026-12-23_pre_closure/main/fig1_hkpr_architecture.pdf` (`5580def2…`).

## Regenerate

From `D:\R\graphdriftbench`:

```
python scripts\phase8_config_reconciliation.py   # writes training_budgets.csv used by Fig. 6
python scripts\phase8_figures.py                 # Figs. 3–8, A1–A4
python scripts\phase8_fig1_drawio.py
python scripts\phase8_fig2_drawio.py
python scripts\phase8_export_drawio.py           # Figs. 1–2 via the draw.io desktop CLI
python scripts\phase8_artifact_hashes.py
```

Use the `gdb` environment Python.

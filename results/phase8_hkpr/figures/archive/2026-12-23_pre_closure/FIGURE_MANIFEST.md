# Phase 8 figure manifest: final (2026-12-23)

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
- `FIGURE_QUALITY_AUDIT.md`: Part I covers the final corrections, the IEEE checks and the residual issues; Part II is the earlier record.

## Archive (superseded; not for the manuscript)

| Folder | Contents |
|---|---|
| `archive/2026-12-23_pre_redesign/` | first-generation figures (24 files) |
| `archive/2026-12-23_pre_final/` | main/, supplementary/, architecture_src/ and FIGURE_*.md before the final corrections |
| `archive/2026-12-23_intermediate_supplementary/` | the former active `supplementary/` (S1–S6; 18 files) |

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

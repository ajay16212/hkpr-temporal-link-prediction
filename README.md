# HKPR: Hawkes-Inspired Kernel Partition Readout for Target-Aware Temporal Link Prediction

Code, frozen protocol records and results for the paper

> **Ajay M and Suthir Sriram**, "Hawkes-Inspired Kernel Partition Readout for Target-Aware Temporal Link Prediction," submitted to *IEEE Access*.
>
> Department of Computer Science and Engineering, Amrita School of Computing, Amrita Vishwa Vidyapeetham, Chennai, India.
> Corresponding author: Suthir Sriram (s_suthir@ch.amrita.edu).

## Overview

Target-aware cross-attention rankers such as CRAFT score every candidate destination against the recent history of the source node. Softmax normalization makes the attention readout invariant to a common offset of one candidate's logits, so the candidate's log-partition never reaches the scorer. **HKPR** exposes temporally weighted versions of this level:

1. It recomputes the pre-softmax logits of both attention layers from hooked query/key projections.
2. It forms **12 masked, multiscale, kernel-weighted log-partitions** with three learnable time scales.
3. It adds **3 clipped query-level kernel log-masses** and an **empty-history indicator**.
4. It feeds the 16 statistics to the scorer through a **zero-initialized residual adapter with 3,075 parameters**.

The backbone is not changed. The features satisfy an exponential-kernel (Hawkes-type) sum identity, but no point-process likelihood is fitted.

## Main results (official split, full-catalogue ranking, seeds 0–2)

| | |
|---|---|
| Gain over the CRAFT-R backbone | +0.0069 to +0.0698 MRR, significant on all four datasets |
| FC comparisons (16) | 12 higher, 1 not significant, 3 lower |
| STD comparisons, 100 sampled negatives (16) | 7 higher, 4 not significant, 5 lower |
| Losses | to TRACE on UCI and Wikipedia, to LocalGlobal on UCI |

Paired 10-block bootstrap (2,000 replicates), Holm correction within each dataset and protocol. Full tables, seed-level values, the five-seed extension, recency buckets, development ablations and every failed refinement are reported in the paper. HKPR is a lightweight extension of one target-aware ranker, not a state-of-the-art claim.

## Repository layout

```
scripts/                     experiment, statistics, table and figure scripts
  phase8_hkpr.py             HKPR model (hooks, kernels, features, adapter)
  phase8_official.py         official held-out evaluation (one run per dataset/method/seed)
  phase8_official_stats.py   paired block bootstrap + Holm
  phase8_robustness.py       seed, block-count and time-block robustness
  phase8_buckets.py          recency-bucket decomposition
  phase8_manuscript_*.py     table, figure and draw.io generation scripts
  make_tables.py             table entry point (--phase8-manuscript)
src/gdb/                     shared library code (samplers, recency baselines, GPU guard)
tests/                       unit tests (test_phase8_*.py)
external/craft/              patch against upstream CRAFT and its licence
results/phase8_hkpr/
  official/                  frozen protocol, freeze record, per-run metrics, paired tests, robustness
  runs_confirm/, runs_screen/, phase8e/, dev_pool/   development-data runs (metrics and logs)
  figures/                   figures (PDF, SVG, PNG) and draw.io sources
  PREREGISTRATION.md, *_PREREGISTRATION.md, DEVIATIONS.md, FINAL_REPORT.md, ...
```

## Requirements

Tested on Windows 11 with an RTX 3070 (8 GB):
- Python 3.11, PyTorch with CUDA 11.8, PyTorch Geometric (built-in modules only);
- see `environment.yml` (conda) and `requirements-freeze.txt` (exact versions);
- `torch_scatter`, `torch_sparse`, `pyg_lib` and `torch_cluster` are **not** required.

```bash
conda env create -f environment.yml
conda activate gdb
```

## External code

- **CRAFT backbone** (MIT licence, `external/craft/LICENSE_CRAFT`):
  ```bash
  git clone https://github.com/luyi256/CRAFT
  cd CRAFT && git checkout 81590a7
  git apply ../hkpr-temporal-link-prediction/external/craft/craft_hkpr.patch
  cp ../hkpr-temporal-link-prediction/external/craft/craft_r_score_dump*.py .
  ```
- **TRACE** heuristic ranker (MIT licence): `https://github.com/KenWuqianghao/trace-tgb` at commit `1a49df3`.

Set the local paths in `scripts/score_craft_backend.py` (`CRAFT_ROOT`) and `scripts/phase8_official.py` (TRACE `cand.py`). The scripts were run with absolute Windows paths under `D:\R\`.

## Data

The four public interaction streams are not redistributed here:
- **Wikipedia, Reddit, MOOC:** released with JODIE; Reddit and MOOC were loaded from the CRAFT/DyGLib data files.
- **UCI and Wikipedia:** converted from the `tgbl-uci` and `tgbl-wiki` files of the Temporal Graph Benchmark (TGB).

Only destination identifiers and timestamps are used. Place the files where the CRAFT loader expects them (`CRAFT/data/<dataset>/`).

## Reproducing the results

```bash
# one official run (neural: HKPR, PARAM_MATCHED, CRAFT-R+A1; heuristic: TRACE, LocalGlobal)
python scripts/phase8_official.py --dataset uci --method HKPR --seed 0

# statistics, robustness and recency buckets (read stored per-query reciprocal ranks only)
python scripts/phase8_official_stats.py
python scripts/phase8_robustness.py
python scripts/phase8_buckets.py --scope official

# tables and figures
python scripts/make_tables.py --phase8-manuscript
python scripts/phase8_manuscript_figures.py

# tests
pytest -q tests/test_phase8_hkpr.py
```

Every number in the tables and figures is read from the CSV/JSON files under `results/phase8_hkpr/`; nothing is typed in by hand. The evaluation protocol (`official/PROTOCOL.md`) and the method configuration (`official/FREEZE.json`) were frozen internally, with SHA-256 digests, before any official validation or test event was read. All deviations are listed in `results/phase8_hkpr/DEVIATIONS.md`.

## Large files and integrity records

Model checkpoints, per-query reciprocal-rank arrays (`*.npy`), negative arrays and other binaries (about 3.6 GB) are not stored in this repository because of GitHub's size limits. Their SHA-256 digests are listed in `results/phase8_hkpr/LARGE_FILES.sha256`; the files are available from the authors on request.

- `results/phase8_hkpr/ARTIFACT_HASHES.csv` lists the digests of the deliverables. A few documentation files were lightly edited for this public release, and their rows were recomputed. Rows for the LaTeX and manuscript files refer to files that are not part of this repository.
- The frozen records are byte-identical to the originals: `FREEZE.json`, `PROTOCOL.md`, the preregistration documents and all result files.

## Contact

Suthir Sriram (s_suthir@ch.amrita.edu), Ajay M (m_ajay@ch.students.amrita.edu).

No licence is granted for this repository at present; please contact the authors before reusing the code. The CRAFT patch remains under CRAFT's MIT licence.

r"""Manuscript versions of the Phase 8 result figures (presentation only; revision 2026-12-23).

    python scripts/phase8_manuscript_figures.py

The data, statistics and drawing code are those of ``scripts/phase8_figures.py``, imported
unchanged. This wrapper changes presentation only:

* outputs go to ``results/phase8_hkpr/manuscript/figures/{main,appendix}``; the archived figures in
  ``results/phase8_hkpr/figures`` (listed in ``ARTIFACT_HASHES.csv``) are never overwritten;
* the yellow "development data" banners become a short grey label;
* "preregistered" labels become "pre-specified"/"primary" (the freeze was internal);
* the artifact ID ``PARAM_MATCHED`` is displayed as ``LBC`` (Larger Bilinear Control) and the
  undefined asterisk after it is removed;
* every figure is exported as PDF, SVG and 600-dpi PNG.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import phase8_figures as pf  # noqa: E402

OUT = REPO / "results" / "phase8_hkpr" / "manuscript" / "figures"
pf.MAIN, pf.APPX = OUT / "main", OUT / "appendix"
DEV_LABEL = "Development data only"
_orig_save = pf.save


def _relabel(s: str) -> str:
    s = s.replace("PARAM_MATCHED*", "LBC").replace("PARAM_MATCHED", "LBC")
    s = s.replace(  # the protocol was frozen internally, not deposited in a public registry
        "Official test. Primary evidence: seeds 0–2 (preregistered). Secondary five-seed robustness "
        "extension: seeds 0–4\n(contains seeds 0–2; not an independent replication)",
        "Official test: primary seeds 0–2 and secondary extension seeds 0–4\n"
        "(seeds 0–4 contain seeds 0–2; not an independent replication)",
    )
    s = s.replace("(preregistered primary)", "(primary)")
    return s.replace("preregistered threshold", "pre-specified threshold")


def _clean_text(t) -> None:
    s = t.get_text()
    if s.startswith("Development data only"):
        t.set_text(DEV_LABEL)
        t.set_bbox(None)
        t.set_fontweight("normal")
        t.set_fontstyle("italic")
        t.set_color(pf.TEXT2)
        t.set_fontsize(pf.SMALL_FS)
    elif "PARAM_MATCHED" in s or "preregistered" in s:
        t.set_text(_relabel(s))


def save(fig, folder: Path, name: str) -> None:
    fig.canvas.draw()
    for t in fig.texts:
        _clean_text(t)
    for leg in list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend()]:
        for t in leg.get_texts():
            t.set_text(_relabel(t.get_text()))
    for ax in fig.axes:
        for t in ax.texts:
            _clean_text(t)
        for t in (ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label):
            t.set_text(_relabel(t.get_text()))
        for axis in (ax.xaxis, ax.yaxis):
            labels = [lab.get_text() for lab in axis.get_ticklabels()]
            if any("PARAM_MATCHED" in s for s in labels):
                axis.set_ticks(axis.get_ticklocs())
                axis.set_ticklabels([_relabel(s) for s in labels])
    _orig_save(fig, folder, name)


pf.save = save


def main() -> int:
    pf.fig_official_forest()
    pf.fig_buckets("official", pf.MAIN, "fig4_official_recency_buckets")
    pf.fig_mechanism_ablation()
    pf.fig_efficiency()
    pf.fig_inner_forest()
    pf.fig_buckets("inner", pf.APPX, "figA2_inner_recency_buckets")
    pf.fig_seed_extension()
    pf.fig_time_blocks()
    pf.fig_screens()
    pf.fig_rxm()
    plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

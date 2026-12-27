r"""Publication figures for Phase 8, drawn only from saved results CSVs under ``results/phase8_hkpr``.

Every value plotted is read from a CSV written by a script in ``scripts/``; nothing is typed in by hand.
Missing measurements are labelled in the figure ("not run", "n/a"), never drawn as zero.

Outputs (PDF + SVG vector, PNG at 600 dpi), one manuscript with an appendix:

* ``figures/main/``: fig3_official_forest, fig4_official_recency_buckets, fig5_mechanism_ablation,
  fig6_efficiency, fig7_five_seed_extension, fig8_time_blocks (figs 1-2 are the draw.io diagrams).
* ``figures/appendix/``: figA1_inner_forest, figA2_inner_recency_buckets,
  figA3_exploratory_screens, figA4_repeat_explore_screen.

Evidence classes stay distinct in every figure: *official test, seeds 0-2* (preregistered primary),
*official test, seeds 0-4* (five-seed extension, supplementary robustness evidence) and
*development data* (inner blocks carved from the official training prefix; banner on the figure).

Verdict rule (identical to ``phase8_final_report.py``): a comparison is significant when the 95% paired
block-bootstrap CI excludes 0 **and** the Holm-adjusted p < 0.05. Significant = filled marker,
not significant = open marker.

Style: IEEE double column 7.16 in, single column 3.5 in, Arial 8.5 pt body and 8 pt ticks, with
7-7.5 pt for in-plot notes (IEEE Author Center asks for about 9-10 pt; see FIGURE_QUALITY_AUDIT.md). Okabe-Ito categorical colours in a fixed
order per method (colour follows the method in every figure); each method also has its own marker
shape and, for bars, a hatch where two weak-contrast colours meet (secondary encoding for CVD).
Canonical dataset order: UCI, Wikipedia, MOOC, Reddit.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "phase8_hkpr"
OFF = RES / "official"
FIG = RES / "figures"
MAIN, APPX = FIG / "main", FIG / "appendix"
NOTE_FS, SMALL_FS = 8.0, 7.5
DEV_BANNER = (
    "Development data only (inner blocks of the official training prefix); no official test data"
)

DS = ("uci", "wikipedia", "mooc", "reddit")
DS_LABEL = {"uci": "UCI", "wikipedia": "Wikipedia", "mooc": "MOOC", "reddit": "Reddit"}
# method -> (colour, marker, hatch); fixed for every figure
STYLE = {
    "HKPR": ("#D55E00", "o", ""),
    "CRAFT-R+A1": ("#0072B2", "s", ""),
    "PARAM_MATCHED": ("#56B4E9", "D", "...."),
    "TRACE": ("#009E73", "^", "\\\\\\\\"),
    "LocalGlobal": ("#CC79A7", "v", "////"),
    "HKPR_NODECAY": ("#E69F00", "P", ""),
    "HKPR_KERNEL_ONLY": ("#7F7F7F", "X", ""),
    "HKPR_RXM": ("#E69F00", "P", ""),
    "HKPR_RXM_FIXED": ("#E69F00", "P", "////"),
    "LOP2": ("#999933", "h", ""),
    "HKPR_R": ("#882255", "*", ""),
}
BASELINES = ("CRAFT-R+A1", "PARAM_MATCHED", "TRACE", "LocalGlobal")
TEXT, TEXT2, GRID, EDGE = "#1A1A1A", "#555555", "#E6E6E6", "#333333"
W2, W1 = 7.16, 3.5

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.edgecolor": TEXT2,
        "axes.linewidth": 0.6,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "hatch.linewidth": 0.5,
    }
)


def rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(
            folder / f"{name}.{ext}",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor="white",
        )
    plt.close(fig)
    print("wrote", folder.name, name)


def significant(r: dict[str, str]) -> bool:
    """CI excludes zero and Holm-adjusted p < 0.05 (same rule as the final report)."""
    lo, hi, p = float(r["ci_lo"]), float(r["ci_hi"]), float(r["p_holm"])
    return (lo > 0 or hi < 0) and p < 0.05


def other(comp: str) -> str:
    return comp.split(" - ")[1]


def point(ax, x, y, lo, hi, method, filled, ms=3.6, color=None, marker=None):
    """Point estimate with its CI.

    The CI end caps are drawn in dark ink *above* the marker, so a CI narrower than the marker
    stays visible as two dark ticks; the interval values themselves are unchanged.
    """
    c, mk, _ = STYLE.get(method, (TEXT2, "o", ""))
    c = color or c
    mk = marker or mk
    if lo is not None:
        ax.plot([lo, hi], [y, y], color=c, lw=1.6, solid_capstyle="butt", zorder=2)
        for e in (lo, hi):
            ax.plot([e, e], [y - 0.17, y + 0.17], color=TEXT, lw=0.9, zorder=4)
    ax.plot(
        [x],
        [y],
        mk,
        ms=ms,
        mfc=c if filled else "white",
        mec=EDGE if filled else c,
        mew=0.7 if filled else 1.0,
        zorder=3,
    )


def pad_xlim(ax, lo, hi):
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    span = hi - lo or 1e-3
    ax.set_xlim(lo - 0.08 * span, hi + 0.08 * span)


def zero_line(ax):
    ax.axvline(0, color=TEXT2, lw=0.7, ls=(0, (3, 2)), zorder=1)


def fig_note(fig, text, y=-0.02, x=0.5, ha="center"):
    """Figure-level note below the axes (scale, data class, timing scope ...)."""
    fig.text(x, y, text, ha=ha, va="top", fontsize=NOTE_FS, style="italic", color=TEXT2)


def dev_banner(fig, y=1.025):
    fig.text(
        0.5,
        y,
        DEV_BANNER,
        ha="center",
        va="bottom",
        fontsize=NOTE_FS,
        fontweight="bold",
        color="#7A4A00",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#FFF4E0", "ec": "#E69F00", "lw": 0.6},
    )


def method_handles(methods, label_map=None):
    return [
        Line2D(
            [],
            [],
            marker=STYLE[m][1],
            color=STYLE[m][0],
            mfc=STYLE[m][0],
            mec=EDGE,
            mew=0.6,
            ms=4.5,
            lw=1.2,
            label=(label_map or {}).get(m, m),
        )
        for m in methods
    ]


def sig_handles():
    return [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc="#777777",
            mec=EDGE,
            ms=4.5,
            label="significant (CI excludes 0, Holm p < 0.05)",
        ),
        Line2D(
            [], [], marker="o", ls="", mfc="white", mec="#777777", ms=4.5, label="not significant"
        ),
    ]


# ---------------------------------------------------------------------------- forests
def forest_grid(tests, protocols, folder, name, *, dodge=None, height=4.9):
    """Rows = datasets, columns = protocols; within a panel one row per baseline.

    ``dodge``: optional list of (label, tests, marker, colour, offset) to overlay several analyses.
    """
    dss = [d for d in DS if any(t["dataset"] == d for t in tests)]
    fig, axes = plt.subplots(
        len(dss), len(protocols), figsize=(W2, height), squeeze=False, sharey=True
    )
    for i, d in enumerate(dss):
        for j, proto in enumerate(protocols):
            ax = axes[i][j]
            series = dodge or [(None, tests, None, None, 0.0)]
            lo_all, hi_all = [], []
            for _, ts, mk, col, off in series:
                for t in ts:
                    if t["dataset"] != d or t.get("protocol", proto) != proto:
                        continue
                    b = other(t["comparison"])
                    y = len(BASELINES) - 1 - BASELINES.index(b) + off
                    lo, hi = float(t["ci_lo"]), float(t["ci_hi"])
                    point(ax, float(t["delta"]), y, lo, hi, b, significant(t), color=col, marker=mk)
                    lo_all.append(lo)
                    hi_all.append(hi)
            if lo_all:
                pad_xlim(ax, min(lo_all), max(hi_all))
            zero_line(ax)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.set_yticks(range(len(BASELINES)))
            ax.set_yticklabels([f"vs {b}" for b in BASELINES[::-1]])
            ax.set_ylim(-0.6, len(BASELINES) - 0.4)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
            ax.set_title(
                f"{DS_LABEL[d]} · {proto}",
                fontsize=9,
                fontweight="bold",
                color=TEXT,
                loc="left",
                pad=3,
            )
            if i == 0:
                ax.text(
                    0.5,
                    1.34,
                    protocols[proto],
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color=TEXT,
                )
            if i == len(dss) - 1:
                ax.set_xlabel("ΔMRR = HKPR − baseline (95% CI)")
    return fig, axes


def fig_official_forest() -> None:
    tests = rows(OFF / "official_paired_tests.csv")
    if not tests:
        return
    protos = {
        "FC": "FC: full catalogue (primary)",
        "STD": "STD: 100 shared negatives (secondary)",
    }
    fig, _ = forest_grid(tests, protos, MAIN, "fig3_official_forest", height=6.2)
    fig.legend(
        handles=method_handles(BASELINES) + sig_handles(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.055),
        handletextpad=0.4,
        columnspacing=1.2,
    )
    fig.subplots_adjust(hspace=0.8, wspace=0.12)
    save(fig, MAIN, "fig3_official_forest")


AXES_NOTE_X = (
    "Each panel has its own x-axis range, scaled to its CIs; compare panels by value, not by length.\n"
    "Dark ticks mark CI ends (visible even when a CI is narrower than its marker)."
)


def fig_seed_extension() -> None:
    p3 = rows(OFF / "official_paired_tests.csv")
    p5 = rows(OFF / "official_paired_tests_s5.csv")
    if not p3 or not p5:
        return
    protos = {"FC": "FC: full catalogue", "STD": "STD: 100 shared negatives"}
    dodge = [
        ("seeds 0–2 (preregistered primary)", p3, "o", "#1A1A1A", 0.17),
        ("seeds 0–4 (secondary extension)", p5, "D", "#8C8C8C", -0.17),
    ]
    fig, _ = forest_grid(p3 + p5, protos, MAIN, "fig7_five_seed_extension", dodge=dodge, height=6.6)
    fig.text(
        0.5,
        1.0,
        "Official test. Primary evidence: seeds 0–2 (preregistered). Secondary five-seed robustness "
        "extension: seeds 0–4\n(contains seeds 0–2; not an independent replication)",
        ha="center",
        va="bottom",
        fontsize=NOTE_FS,
        fontweight="bold",
        color=TEXT,
    )
    hs = [
        Line2D(
            [],
            [],
            marker="o",
            color="#1A1A1A",
            mfc="#1A1A1A",
            mec=EDGE,
            ms=4.5,
            lw=1.2,
            label="seeds 0–2 (preregistered primary)",
        ),
        Line2D(
            [],
            [],
            marker="D",
            color="#8C8C8C",
            mfc="#8C8C8C",
            mec=EDGE,
            ms=4.0,
            lw=1.2,
            label="seeds 0–4 (secondary five-seed robustness extension)",
        ),
    ] + sig_handles()
    fig.legend(handles=hs, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    fig.subplots_adjust(hspace=0.8, wspace=0.12)
    save(fig, MAIN, "fig7_five_seed_extension")


def _small_forest(tests, rows_order, folder, name, missing_note=None, height=3.6, dev=True):
    """2x2 grid of datasets; one row per comparison in ``rows_order`` (development data)."""
    fig, axes = plt.subplots(2, 2, figsize=(W2, height), sharey=True)
    for ax, d in zip(axes.flat, DS, strict=True):
        sub = [t for t in tests if t["dataset"] == d]
        ax.set_yticks(range(len(rows_order)))
        ax.set_yticklabels([f"vs {b}" for b in rows_order[::-1]])
        ax.set_ylim(-0.6, len(rows_order) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(DS_LABEL[d], fontsize=9, fontweight="bold", color=TEXT, loc="left", pad=3)
        if not sub:
            ax.text(
                0.5,
                0.5,
                missing_note or "not run",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8.5,
                color=TEXT2,
                style="italic",
            )
            ax.set_xticks([])
            zero_line(ax)
            continue
        for t in sub:
            b = other(t["comparison"])
            y = len(rows_order) - 1 - rows_order.index(b)
            point(ax, float(t["delta"]), y, float(t["ci_lo"]), float(t["ci_hi"]), b, significant(t))
        pad_xlim(ax, min(float(t["ci_lo"]) for t in sub), max(float(t["ci_hi"]) for t in sub))
        zero_line(ax)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    for ax in axes[1]:
        ax.set_xlabel("ΔMRR = HKPR − comparator (95% CI)")
    fig.legend(
        handles=method_handles(rows_order) + sig_handles(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.94),
        columnspacing=0.7,
        handlelength=1.4,
        handletextpad=0.4,
    )
    if dev:
        dev_banner(fig, y=1.075)
    fig.subplots_adjust(hspace=0.62, wspace=0.12, top=0.86)
    save(fig, folder, name)


def fig_inner_forest() -> None:
    tests = rows(RES / "stageC_paired_tests.csv")
    if tests:
        _small_forest(
            tests,
            ("CRAFT-R+A1", "PARAM_MATCHED", "TRACE"),
            APPX,
            "figA1_inner_forest",
            missing_note="not run",
        )


def fig_mechanism_ablation() -> None:
    tests = rows(RES / "stageC_ablation_tests.csv")
    if tests:
        _small_forest(
            tests,
            ("HKPR_NODECAY", "HKPR_KERNEL_ONLY"),
            MAIN,
            "fig5_mechanism_ablation",
            missing_note="ablations not run on Reddit\n(no data; not a zero effect)",
            height=3.1,
        )


# ---------------------------------------------------------------------------- recency buckets
B_ORDER = ("rank0", "rank1_4", "rank5+", "unseen_known_dst", "cold")
B_LABEL = {
    "rank0": "last",
    "rank1_4": "rank 1–4",
    "rank5+": "rank ≥ 5",
    "unseen_known_dst": "new pair",
    "cold": "cold",
}


SMALL_N, TINY_MRR = 1000, 0.02


def _share(sh: float) -> str:
    return f"{100 * sh:.1f}%" if sh >= 0.001 else "<0.1%"


def fig_buckets(scope: str, folder: Path, name: str) -> None:
    data = rows(RES / f"bucket_decomposition_{scope}.csv")
    if not data:
        return
    methods = [m for m in ("HKPR",) + BASELINES if f"mrr_{m}" in data[0]]
    fig, axes = plt.subplots(2, 2, figsize=(W2, 4.8), sharey=True)
    w = 0.82 / len(methods)
    for ax, d in zip(axes.flat, DS, strict=True):
        sub = {r["bucket"]: r for r in data if r["dataset"] == d}
        ax.set_title(DS_LABEL[d], fontsize=9, fontweight="bold", color=TEXT, loc="left", pad=3)
        if not sub:
            ax.text(0.5, 0.5, "not available", transform=ax.transAxes, ha="center", color=TEXT2)
            continue
        ticks = []
        for i, b in enumerate(B_ORDER):
            r = sub.get(b)
            n = int(float(r["n"])) if r else 0
            ticks.append(
                f"{B_LABEL[b]}\n{_share(float(r['share']))}" + (f"\nn={n}" if n < SMALL_N else "")
                if r and n > 0
                else f"{B_LABEL[b]}\nn = 0"
            )
            if not r or n == 0:
                # missing bucket: no queries at all, so nothing was measured (not an MRR of 0)
                ax.text(
                    i,
                    0.04,
                    "no queries",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=SMALL_FS,
                    color=TEXT2,
                    style="italic",
                )
                continue
            for k, m in enumerate(methods):
                v = r.get(f"mrr_{m}")
                if v in (None, ""):
                    continue
                c, _, h = STYLE[m]
                x = i - 0.41 + w * (k + 0.5)
                ax.bar(
                    x,
                    float(v),
                    width=w * 0.9,
                    color=c,
                    hatch=h,
                    edgecolor="white" if not h else EDGE,
                    linewidth=0.3 if h else 0.4,
                )
                if float(v) < TINY_MRR:
                    # measured but too short to see: a marker at the value keeps it visible
                    ax.plot(
                        [x], [float(v) + 0.018], "o", ms=2.2, mfc=c, mec=EDGE, mew=0.3, zorder=3
                    )
        ax.set_xticks(range(len(B_ORDER)))
        ax.set_xlim(-0.6, len(B_ORDER) - 0.4)
        ax.set_xticklabels(ticks, fontsize=7.5)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("MRR within bucket (FC)")
    hs = [
        Patch(
            facecolor=STYLE[m][0],
            hatch=STYLE[m][2],
            edgecolor=EDGE if STYLE[m][2] else "white",
            linewidth=0.3,
            label=m,
        )
        for m in methods
    ]
    hs.append(
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=3,
            mfc="#BBBBBB",
            mec=EDGE,
            mew=0.3,
            label=f"measured MRR < {TINY_MRR} (marker above bar)",
        )
    )
    fig.legend(handles=hs, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    if scope == "inner":
        dev_banner(fig, y=1.01)
    fig.subplots_adjust(top=0.86, hspace=0.75, wspace=0.08)
    save(fig, folder, name)


# ---------------------------------------------------------------------------- time blocks
def fig_time_blocks() -> None:
    data = rows(OFF / "robustness_time_blocks.csv")
    if not data:
        return
    fig, axes = plt.subplots(2, 4, figsize=(W2, 3.9))
    for j, d in enumerate(DS):
        for i, proto in enumerate(("FC", "STD")):
            ax = axes[i][j]
            sub = [r for r in data if r["dataset"] == d and r["protocol"] == proto]
            for b in BASELINES:
                pts = sorted(
                    (int(r["time_block"]), float(r["delta"]))
                    for r in sub
                    if other(r["comparison"]) == b
                )
                if not pts:
                    continue
                c, mk, _ = STYLE[b]
                ax.plot(
                    [p[0] + 1 for p in pts],
                    [p[1] for p in pts],
                    color=c,
                    lw=1.0,
                    marker=mk,
                    ms=2.8,
                    mec=EDGE,
                    mew=0.3,
                )
            ax.axhline(0, color=TEXT2, lw=0.7, ls=(0, (3, 2)))
            ax.set_xticks([1, 5, 10])
            ax.set_xlim(0.5, 10.5)
            ax.set_title(
                f"{DS_LABEL[d]} · {proto}", fontsize=9, fontweight="bold", color=TEXT, pad=3
            )
            if j == 0:
                ax.set_ylabel("ΔMRR (HKPR − baseline)")
            if i == 1:
                ax.set_xlabel("test time block")
    fig.legend(
        handles=method_handles(BASELINES, {b: f"vs {b}" for b in BASELINES}),
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.04),
    )
    fig.subplots_adjust(hspace=0.6, wspace=0.5)
    save(fig, MAIN, "fig8_time_blocks")


# ---------------------------------------------------------------------------- screens
def fig_screens() -> None:
    data = rows(RES / "exploratory_screens.csv")
    if not data:
        return
    screens = list(dict.fromkeys(r["screen"] for r in data))
    fig, axes = plt.subplots(1, len(screens), figsize=(W2, 2.6), squeeze=False)
    dss = [d for d in DS if any(r["dataset"] == d for r in data)]
    for ax, s in zip(axes[0], screens, strict=True):
        sub = {r["dataset"]: r for r in data if r["screen"] == s}
        cand = next(iter(sub.values()))["candidate"]
        c, mk, _ = STYLE.get(cand, (TEXT2, "o", ""))
        lo_all, hi_all = [], []
        for d in dss:
            r = sub.get(d)
            if r is None:
                continue
            y = len(dss) - 1 - dss.index(d)
            lo = float(r["ci_lo"]) if r["ci_lo"] else None
            hi = float(r["ci_hi"]) if r["ci_hi"] else None
            point(ax, float(r["delta"]), y, lo, hi, cand, r["pass"] == "True", ms=4.5)
            th = float(r["threshold"])
            ax.plot([th, th], [y - 0.3, y + 0.3], color=TEXT, lw=1.4, zorder=4)
            lo_all += [float(r["delta"]), th] + ([lo] if lo is not None else [])
            hi_all += [float(r["delta"]), th] + ([hi] if hi is not None else [])
        pad_xlim(ax, min(lo_all), max(hi_all))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        zero_line(ax)
        ax.set_yticks(range(len(dss)))
        ax.set_yticklabels(
            [
                f"{DS_LABEL[d]}\n(vs {sub[d]['reference']})" if d in sub else DS_LABEL[d]
                for d in dss[::-1]
            ]
        )
        ax.set_ylim(-0.6, len(dss) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        name, desc = s.split(" (", 1)
        ax.set_title(
            f"{name} ({desc}\n{next(iter(sub.values()))['block']}", fontsize=8.5, color=TEXT, pad=3
        )
        ax.set_xlabel("ΔMRR = candidate − reference")
    hs = [
        Line2D(
            [], [], color=TEXT, lw=1.4, marker="|", ms=7, ls="", label="preregistered threshold"
        ),
        Line2D([], [], marker="o", ls="", mfc="#777777", mec=EDGE, ms=4.5, label="criterion met"),
        Line2D(
            [], [], marker="o", ls="", mfc="white", mec="#777777", ms=4.5, label="criterion not met"
        ),
    ]
    fig.legend(handles=hs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.2))
    dev_banner(fig, y=0.93)
    fig.subplots_adjust(wspace=0.95, top=0.78)
    save(fig, APPX, "figA3_exploratory_screens")


def fig_rxm() -> None:
    data = rows(RES / "rxm_screen.csv")
    if not data:
        return
    methods = ["HKPR", "HKPR_RXM", "HKPR_RXM_FIXED", "LocalGlobal"]
    dss = [d for d in DS if any(r["dataset"] == d for r in data)]
    fig, ax = plt.subplots(figsize=(W1, 2.7))
    w = 0.82 / len(methods)
    for k, m in enumerate(methods):
        c, _, h = STYLE[m]
        for i, d in enumerate(dss):
            v = next(
                (r["selection_mrr"] for r in data if r["dataset"] == d and r["method"] == m), ""
            )
            x = i - 0.41 + w * (k + 0.5)
            if v == "":
                ax.text(
                    x,
                    0.02,
                    "n/a",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=SMALL_FS,
                    color=TEXT2,
                )
                continue
            ax.bar(
                x,
                float(v),
                width=w * 0.9,
                color=c,
                hatch=h,
                edgecolor=EDGE if h else "white",
                linewidth=0.3 if h else 0.4,
            )
            ax.text(
                x,
                float(v) + 0.012,
                f"{float(v):.3f}",
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=SMALL_FS,
                color=TEXT,
            )
    ax.set_xticks(range(len(dss)))
    ax.set_xticklabels([DS_LABEL[d] for d in dss])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("MRR, inner selection block\n(development data, seed 0)")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    hs = [
        Patch(
            facecolor=STYLE[m][0],
            hatch=STYLE[m][2],
            edgecolor=EDGE if STYLE[m][2] else "white",
            linewidth=0.3,
            label=m,
        )
        for m in methods
    ]
    fig.legend(handles=hs, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.08))
    fig.text(
        0.55,
        1.1,
        "Development data only (no official test data)",
        ha="center",
        fontsize=NOTE_FS,
        fontweight="bold",
        color=TEXT,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#FFF1E0", "ec": "#D55E00", "lw": 0.6},
    )
    fig.text(
        0.55,
        -0.06,
        "Reddit not screened (no data, not zero).",
        ha="center",
        fontsize=SMALL_FS,
        style="italic",
        color=TEXT2,
    )
    save(fig, APPX, "figA4_repeat_explore_screen")


# ---------------------------------------------------------------------------- efficiency
def _mean_sd(v: list[float]) -> tuple[float, float]:
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0
    return m, sd


def _budget_note(added: dict[str, set[int]]) -> str:
    """Caption-style note on timing scope and training budgets, read from training_budgets.csv."""
    b = rows(OFF / "training_budgets.csv")
    pat = {
        m: sorted({r["patience"] for r in b if r["method"] == m}) for m in ("CRAFT-R+A1", "HKPR")
    }
    cap = sorted({(r["dataset"], r["max_epochs"]) for r in b if r["method"] == "CRAFT-R+A1"})
    cap_s = ", ".join(f"{DS_LABEL[d]} {e}" for d, e in cap)
    stop = sorted({r["stopped_by"] for r in b})
    n_runs = sorted({r["n_runs"] for r in b})
    other_cap = sorted({r["max_epochs"] for r in b if r["method"] != "CRAFT-R+A1"})
    pm, hk = next(iter(added["PARAM_MATCHED"])), next(iter(added["HKPR"]))
    return (
        f"Bars: mean; error bars: ±1 SD over {'/'.join(n_runs)} seeds. Time = training loop only (excludes validation "
        "scoring,\ncheckpoint selection and test scoring). Budgets differ: patience "
        f"{'/'.join(pat['CRAFT-R+A1'])} (CRAFT-R+A1) vs {'/'.join(pat['HKPR'])} (HKPR, PARAM_MATCHED);\n"
        f"CRAFT-R+A1 max epochs {cap_s}; HKPR, PARAM_MATCHED {'/'.join(other_cap)}; all runs stopped by {'/'.join(stop)}. "
        f"\n*PARAM_MATCHED adds {pm:,} parameters: a capacity control, not exactly parameter-matched to "
        f"HKPR (+{hk:,}).\nTRACE and LocalGlobal have no gradient training: (b), (c) do not apply."
    )


def fig_efficiency() -> None:
    off = rows(OFF / "official_results.csv")
    dev = rows(RES / "stageC_runs.csv")
    if not off:
        return
    neural = ("CRAFT-R+A1", "PARAM_MATCHED", "HKPR")
    fig, (a1, a2, a3) = plt.subplots(
        1, 3, figsize=(W2 - 0.22, 2.7), gridspec_kw={"width_ratios": [1.0, 1.25, 1.25]}
    )
    # (a) added trainable parameters relative to CRAFT-R+A1 (official runs; ablations from dev runs)
    base = {r["dataset"]: int(float(r["parameters"])) for r in off if r["method"] == "CRAFT-R+A1"}
    added: dict[str, set[int]] = {}
    for r in off:
        if r["method"] in ("HKPR", "PARAM_MATCHED"):
            added.setdefault(r["method"], set()).add(
                int(float(r["parameters"])) - base[r["dataset"]]
            )
    for r in dev:
        if r["method"] in ("HKPR_NODECAY", "HKPR_KERNEL_ONLY") and r["added_trainable_parameters"]:
            added.setdefault(r["method"], set()).add(int(float(r["added_trainable_parameters"])))
    order = [m for m in ("HKPR", "HKPR_NODECAY", "HKPR_KERNEL_ONLY", "PARAM_MATCHED") if m in added]
    for i, m in enumerate(order):
        vals = sorted(added[m])
        if len(vals) != 1:
            raise RuntimeError(f"{m}: added parameters differ across datasets: {vals}")
        c, _, h = STYLE[m]
        a1.barh(
            i,
            vals[0],
            color=c,
            hatch=h,
            edgecolor=EDGE if h else "white",
            linewidth=0.3,
            height=0.62,
        )
        a1.text(vals[0], i, f" {vals[0]:,}", va="center", fontsize=SMALL_FS, color=TEXT)
    a1.set_yticks(range(len(order)))
    a1.set_yticklabels(
        [
            m + (" (dev.)" if m.startswith("HKPR_") else "") + ("*" if m == "PARAM_MATCHED" else "")
            for m in order
        ]
    )
    a1.invert_yaxis()
    a1.set_xlim(0, 1.45 * max(next(iter(added[m])) for m in order))
    a1.set_xlabel("added trainable parameters\n(count, vs CRAFT-R+A1)")
    a1.grid(axis="y", visible=False)
    a1.tick_params(axis="y", length=0)
    a1.set_title("(a) parameter count", loc="left", fontsize=9, fontweight="bold", pad=3)
    # (b) total training-loop seconds and (c) seconds per epoch, official runs, mean +- SD over seeds
    w = 0.8 / len(neural)
    for ax, key, lab, tag in (
        (a2, "total", "mean training-loop time\nper run (s)", "(b) runtime, mean ± SD"),
        (a3, "epoch", "mean training-loop time\nper epoch (s)", "(c) runtime per epoch"),
    ):
        for k, m in enumerate(neural):
            c, _, h = STYLE[m]
            for i, d in enumerate(DS):
                rs = [
                    r for r in off if r["dataset"] == d and r["method"] == m and r["train_seconds"]
                ]
                if not rs:
                    ax.text(
                        i - 0.4 + w * (k + 0.5),
                        0,
                        "n/a",
                        rotation=90,
                        fontsize=SMALL_FS,
                        color=TEXT2,
                        ha="center",
                        va="bottom",
                    )
                    continue
                v = [
                    float(r["train_seconds"]) / (float(r["epochs"]) if key == "epoch" else 1.0)
                    for r in rs
                ]
                mu, sd = _mean_sd(v)
                ax.bar(
                    i - 0.4 + w * (k + 0.5),
                    mu,
                    width=w * 0.9,
                    color=c,
                    hatch=h,
                    edgecolor=EDGE if h else "white",
                    linewidth=0.3,
                    yerr=sd,
                    error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": EDGE},
                )
        ax.set_xticks(range(len(DS)))
        ax.set_xticklabels(
            [DS_LABEL[d] for d in DS], rotation=25, ha="right", rotation_mode="anchor"
        )
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        ax.set_title(tag, loc="left", fontsize=9, fontweight="bold", pad=3)
    hs = [
        Patch(
            facecolor=STYLE[m][0],
            hatch=STYLE[m][2],
            edgecolor=EDGE if STYLE[m][2] else "white",
            linewidth=0.3,
            label=m,
        )
        for m in neural
    ]
    fig.legend(handles=hs, loc="upper center", ncol=3, bbox_to_anchor=(0.66, 1.08))
    fig.subplots_adjust(wspace=0.85, bottom=0.2, left=0.2, right=0.98)
    print("fig6 caption note:", _budget_note(added).replace("\n", " "))
    save(fig, MAIN, "fig6_efficiency")


def main() -> int:
    fig_official_forest()
    fig_buckets("official", MAIN, "fig4_official_recency_buckets")
    fig_mechanism_ablation()
    fig_efficiency()
    fig_inner_forest()
    fig_buckets("inner", APPX, "figA2_inner_recency_buckets")
    fig_seed_extension()
    fig_time_blocks()
    fig_screens()
    fig_rxm()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

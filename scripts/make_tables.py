r"""LaTeX tables for Step 5 (read-only on scored results; project rule: tables come from this script).

    python scripts/score_step5.py      # first: writes summary.json, efficiency.csv
    python scripts/make_tables.py      # -> results/step5/tables/*.tex

Inputs: ``results/step5/summary.json``, ``results/step5/efficiency.csv`` (both written by
``score_step5.py``) and ``results/step5/calibration/selected.json`` (``calibrate_step5.py``).
No number is typed in here; values are only formatted (fixed decimals for means/std, two
significant figures for p-values). Tables need booktabs, amssymb and graphicx; the main, stats
and efficiency tables are full width (table*), H2 and calibration are scaled to the column.

Outputs (one per stream with results; the submission has tgbl-wiki only):

* ``step5_main_<stream>_<budget>.tex``: mean $\pm$ std (ddof 1, over blocks) of AA, AF, BWT,
  prequential MRR and the Friedman average ranks (AA, AF) per method for one memory budget.
* ``step5_stats_<stream>.tex``: Friedman $\chi^2_F$, $p$, $k$, $N$, Nemenyi CD per budget/metric,
  and CSEE vs the best eligible baseline (paired Wilcoxon).
* ``step5_h2_<stream>.tex``: the pre-registered H2 test per budget and baseline.
* ``step5_efficiency_<stream>.tex``: run cost per budget (caption carries the concurrency caveat).
* ``step5_calibration.tex``: dev calibration grid, selection rule and selected settings.

Synthetic benchmark and Gate G2 (from ``score_step3b.py`` / ``score_g2.py`` outputs):

* ``results/step3b/tables/step3b_detector.tex``: stationary false alarms, ARL and type macro-F1
  of the locked detector per preset, with the pre-registered criteria.
* ``results/step3b/tables/step3b_cells.tex``: recall, precision, median delay and typing per
  injected (type, eps) cell at tolerance 5.
* ``results/step3b/tables/step3b_confusion.tex``: type confusion over the gating cells.
* ``results/g2/tables/g2_gate.tex``: CSEE vs type-agnostic control per drift type and the verdict.
* ``results/g2/tables/g2_finetune.tex``: both G2 arms and the fine-tune reference (pairs.csv).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "step5"
OUT = BASE / "tables"
PHASE4 = ROOT / "results" / "phase4_external"
PHASE5 = ROOT / "results" / "phase5_final"
PHASE7 = ROOT / "results" / "phase7_final"

# display names; "-style" = our adaptation of the method to TGN + edge streams (Blueprint 7.3)
LABEL = {
    "finetune": "Fine-tune",
    "joint_replay": "Joint replay (unbounded)",
    "online_ewc": "Online EWC (default)",
    "online_ewc_cal": "Online EWC",
    "lwf": "LwF (default)",
    "lwf_cal": "LwF",
    "reservoir_er": "Reservoir ER",
    "ergnn_style": "ER-GNN-style",
    "loss_triggered_er": "Loss-triggered ER (default)",
    "loss_triggered_er_cal": "Loss-triggered ER",
    "ssm_style": "SSM-style",
    "tem_style": "TEM-style",
    "twp_style": "TWP-style (default)",
    "twp_style_cal": "TWP-style",
    "continualgnn_style": "ContinualGNN-style",
    "csee": r"\textbf{CSEE (ours)}",
    "csee_agnostic": "CSEE, type-agnostic (A2)",
    "edgebank": "EdgeBank (memorisation ref.)",
}
# row groups, in table order
GROUPS = [
    ("Reference", ["finetune", "joint_replay"]),
    ("Regularisation", ["online_ewc_cal", "lwf_cal", "twp_style_cal"]),
    (
        "Replay",
        [
            "reservoir_er",
            "loss_triggered_er_cal",
            "ergnn_style",
            "ssm_style",
            "tem_style",
            "continualgnn_style",
        ],
    ),  # fmt: skip
    ("Ours", ["csee", "csee_agnostic"]),
    ("Not ranked", ["edgebank", "online_ewc", "lwf", "twp_style", "loss_triggered_er"]),
]
NOT_BOLD = {"joint_replay", "edgebank", "csee_agnostic"}  # bold = best eligible competitor or CSEE
METRIC_COLS = [("AA", True), ("AF", False), ("BWT", True), ("prequential_mrr", True)]


def label(m: str) -> str:
    return LABEL.get(m, m.replace("_", r"\_"))


def fnum(x: float, d: int = 4) -> str:
    s = f"{x:.{d}f}"
    return "$-$" + s[1:] if s.startswith("-") else s


def fp(p: float | None) -> str:
    r"""p-value with two significant figures, e.g. $8.4\times10^{-76}$."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    if p >= 1e-3:
        return f"{p:.2g}" if p < 0.995 else "1.0"
    m, e = f"{p:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def pct(b: str) -> str:
    return f"{float(b) * 100:g}\\%"


def esc(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%")


def a2_note(s: dict) -> str:
    """Caption sentence on ablation A2, from ``summary['csee_vs_agnostic']`` (paired, two-sided)."""
    a2 = s.get("csee_vs_agnostic") or {}
    if "AF" not in a2 or "AA" not in a2:
        return ""
    af, aa = a2["AF"], a2["AA"]
    sig = any(x["p_two_sided"] < 0.05 for x in (af, aa))
    lower = "CSEE" if af["mean_csee"] < af["mean_agnostic"] else "A2"
    verdict = (
        "differs significantly from CSEE"
        if sig
        else "shows no statistically significant difference from CSEE in AF or AA"
    )
    return (
        r" A2 (type-agnostic control: same detector, $k$-core memory and budget as CSEE, one "
        rf"fixed refresh action for every alarm) {verdict}: mean AF {fnum(af['mean_csee'])} "
        rf"(CSEE) vs {fnum(af['mean_agnostic'])} (A2; {lower} lower), paired two-sided Wilcoxon "
        rf"$p={af['p_two_sided']:.2f}$; mean AA {fnum(aa['mean_csee'])} vs "
        rf"{fnum(aa['mean_agnostic'])}, $p={aa['p_two_sided']:.2f}$; $N={af['n_pairs']}$ pairs."
        + (
            ""
            if sig
            else r" This matches Gate~G2 (Table~\ref{tab:g2}): conditioning the refresh on the "
            r"drift type does not measurably change forgetting."
        )
    )


def main_table(stream: str, bud: str, s: dict) -> str:
    t, fr = s["table"], s["friedman"]
    ranked = set(fr["AA"]["methods"]) if "AA" in fr else set()
    present = [m for _, ms in GROUPS for m in ms if m in t]
    best = {}
    for k, hb in METRIC_COLS:
        cand = [m for m in present if m in ranked and m not in NOT_BOLD]
        if cand:
            best[k] = (max if hb else min)(cand, key=lambda m: t[m][k]["mean"])
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{Step~5 on \texttt{{{esc(stream)}}}, memory budget {pct(bud)} of the stream. "
        r"Mean $\pm$ std over $N$ blocks (4 drift types $\times$ 2 $\varepsilon$ $\times$ 5 seeds). "
        r"AA, BWT, prequential MRR: higher is better; AF: lower is better. "
        r"$\bar R$: Friedman average rank (1 = best) among the ranked methods. Bold: best value "
        r"among the ranked methods other than joint replay (unbounded memory) and our A2 control. "
        r"Online EWC, LwF, TWP-style and loss-triggered ER use the dev-calibrated "
        r"hyper-parameters (Table~\ref{tab:step5-calib}); their uncalibrated defaults (where run) "
        r"and EdgeBank, a non-parametric memorisation reference, are listed but not ranked. "
        rf"``-style'': our adaptation to TGN on edge streams.{a2_note(s)}}}",
        rf"\label{{tab:step5-{esc(stream).replace(chr(92), '')}-{bud}}}",
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r"Method & AA $\uparrow$ & AF $\downarrow$ & BWT $\uparrow$ & Preq.\ MRR $\uparrow$ & "
        r"$\bar R_{\mathrm{AA}}$ & $\bar R_{\mathrm{AF}}$ \\",
    ]  # fmt: skip
    for gname, ms in GROUPS:
        ms = [m for m in ms if m in t]
        if not ms:
            continue
        lines += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\emph{{{gname}}}}} \\"]
        for m in ms:
            cells = [label(m)]
            for k, _ in METRIC_COLS:
                v = t[m][k]
                c = fnum(v["mean"]) + (
                    rf" {{\scriptsize$\pm${fnum(v['std'])}}}" if v["std"] else ""
                )
                if best.get(k) == m:
                    c = rf"\textbf{{{fnum(v['mean'])}}}" + c[len(fnum(v["mean"])) :]
                cells.append(c)
            for k in ("AA", "AF"):
                r = fr.get(k, {}).get("avg_rank", {}).get(m)
                cells.append(f"{r:.2f}" if r is not None else "--")
            lines.append(" & ".join(cells) + r" \\")
    n = fr.get("AA", {}).get("n_blocks")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if n:
        lines.append(rf"\\[2pt]{{\scriptsize $N={n}$ blocks; $k={len(ranked)}$ ranked methods.}}")
    lines.append(r"\end{table*}")
    return "\n".join(lines) + "\n"


def stats_table(stream: str, ss: dict) -> str:
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\footnotesize",
        rf"\caption{{Step~5 significance tests on \texttt{{{esc(stream)}}}. Friedman test over "
        r"the ranked methods with Nemenyi critical difference (CD, $\alpha=0.05$; two methods "
        r"differ if their average ranks differ by more than CD). CSEE vs best: paired two-sided "
        r"Wilcoxon signed-rank test against the best eligible equal-budget or budget-free "
        r"baseline (highest mean AA; lowest mean AF), $\Delta$ = CSEE $-$ baseline.}",
        rf"\label{{tab:step5-stats-{esc(stream).replace(chr(92), '')}}}",
        r"\begin{tabular}{llcccccll}", r"\toprule",
        r"Budget & Metric & $k$ & $N$ & $\chi^2_F$ & $p$ & CD & Best baseline & "
        r"$\Delta$ ($p$) \\", r"\midrule",
    ]  # fmt: skip
    for bud, s in ss["budgets"].items():
        for k in ("AA", "AF"):
            f, vb = s["friedman"].get(k), s["csee_vs_best"].get(k)
            if not f:
                continue
            vbs = (
                f"{label(vb['best_baseline'])} & "
                f"${vb['mean_diff_csee_minus_best']:+.4f}$ ({fp(vb['p_two_sided'])})"
                if vb else "-- & --"
            )  # fmt: skip
            lines.append(
                f"{pct(bud) if k == 'AA' else ''} & {k} & {len(f['methods'])} & {f['n_blocks']} & "
                f"{f['chi2']:.1f} & {fp(f['p'])} & {f['nemenyi_cd']:.3f} & {vbs} \\\\"
            )
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def h2_table(stream: str, ss: dict) -> str:
    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize",
        rf"\caption{{Pre-registered hypothesis H2 on \texttt{{{esc(stream)}}}: CSEE has lower AF "
        r"than each equal-budget replay baseline (one-sided paired Wilcoxon, $p<0.05$) "
        r"\emph{and} AA not lower (mean paired $\Delta$AA $\ge -0.01$). $\Delta$ = CSEE $-$ "
        r"baseline over $N$ paired blocks.}",
        rf"\label{{tab:step5-h2-{esc(stream).replace(chr(92), '')}}}",
        r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{llccccc}", r"\toprule",
        r"Budget & Baseline & $N$ & $\Delta$AF & $p$ (AF lower) & $\Delta$AA & H2 holds \\",
        r"\midrule",
    ]  # fmt: skip
    for bud, s in ss["budgets"].items():
        first = True
        for base, h in s["h2"].items():
            if "n_pairs" not in h:
                lines.append(
                    f"{pct(bud) if first else ''} & {label(base)} & \\multicolumn{{5}}{{l}}{{{esc(h['status'])}}} \\\\"
                )
            else:
                lines.append(
                    f"{pct(bud) if first else ''} & {label(base)} & {h['n_pairs']} & "
                    f"${h['mean_dAF']:+.4f}$ & {fp(h['p_AF_lower'])} & ${h['mean_dAA']:+.4f}$ & "
                    f"{'yes' if h['holds'] else 'no'} \\\\"
                )
            first = False
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def efficiency_table(stream: str, rows: list[dict], caption: str) -> str:
    rows = [r for r in rows if r["stream"] == stream]
    order = [m for _, ms in GROUPS for m in ms]
    free = [r for r in rows if not r["budget"]]
    buds = sorted({r["budget"] for r in rows if r["budget"]}, key=float)
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\footnotesize",
        rf"\caption{{Run cost on \texttt{{{esc(stream)}}}. {esc(caption.strip())} "
        r"Budget-free methods are listed once.}",
        rf"\label{{tab:step5-eff-{esc(stream).replace(chr(92), '')}}}",
        r"\begin{tabular}{llrrrrr}", r"\toprule",
        r"Budget & Method & $n$ & Wall s (median) & Wall s (max) & Replay steps & Peak GPU GB \\",
    ]  # fmt: skip

    def block(name: str, rs: list[dict]) -> None:
        rs = sorted(rs, key=lambda r: order.index(r["method"]) if r["method"] in order else 99)
        lines.append(r"\midrule")
        for i, r in enumerate(rs):
            lines.append(
                f"{name if i == 0 else ''} & {label(r['method'])} & {r['n']} & "
                f"{float(r['wall_s_median']):.0f} & {float(r['wall_s_max']):.0f} & "
                f"{float(r['replay_steps_median']):.0f} & {float(r['peak_gpu_gb_max']):.2f} \\\\"
            )

    if free:
        block("none", free)
    for b in buds:
        block(pct(b), [r for r in rows if r["budget"] == b])
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def calibration_table(sel: dict) -> str:
    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize",
        r"\caption{Dev calibration of the regularisation and loss-triggered baselines "
        rf"(dev seeds {', '.join(map(str, sel['seeds']))}; cells "
        + ", ".join(f"{esc(d)}/$\\varepsilon={e:g}$" for d, e in sel["cells"])
        + r"). Rule fixed before any run: highest mean AA; a setting with a failed run is "
        r"ineligible; ties go to the weaker setting. Official seeds 0--4 were not used.}",
        r"\label{tab:step5-calib}",
        r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{llcc}", r"\toprule",
        r"Method & Setting & Mean AA (dev) & Selected \\",
    ]  # fmt: skip
    for m, v in sel.items():
        if not isinstance(v, dict) or "table" not in v:
            continue
        lines.append(r"\midrule")
        for i, row in enumerate(v["table"]):
            hp = ", ".join(f"{esc(k)}={x:g}" for k, x in row["hparams"].items())
            aa = fnum(row["mean_AA"]) if row["mean_AA"] is not None else "--"
            if not row["eligible"]:
                aa += " (inel.)"
            tick = r"$\checkmark$" if row["hparams"] == v["hparams"] else ""
            name = label(f"{m}_cal") if i == 0 else ""
            lines.append(f"{name} & {hp} & {aa} & {tick} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# Step 3b (locked detector F10_r45) and Gate G2: synthetic benchmark + G2 streams.
# Inputs: results/step3b/<preset>_summary.json (score_step3b.py), results/g2/summary.json and
# results/g2/pairs.csv (score_g2.py). Thresholds are imported from the scorers, not retyped.
# ---------------------------------------------------------------------------------------------

S3B = ROOT / "results" / "step3b"
G2D = ROOT / "results" / "g2"
PRESETS = ("wiki_like", "small_bipartite")
TYPES = ("alpha", "beta", "gamma", "delta")
TYPE_TEX = {
    "alpha": r"$\alpha$ (features)", "beta": r"$\beta$ (topology)",
    "gamma": r"$\gamma$ (node turnover)", "delta": r"$\delta$ (link rule)",
    "mixed": "mixed", "none": "none",
}  # fmt: skip
TYPE_SYM = {"alpha": r"$\alpha$", "beta": r"$\beta$", "gamma": r"$\gamma$", "delta": r"$\delta$",
            "mixed": "mix", "none": "none"}  # fmt: skip


def _yn(b: bool) -> str:
    return "pass" if b else r"\textbf{fail}"


def _opt(x, d: int = 2) -> str:
    return "--" if x is None else f"{x:.{d}f}"


def cell_key(c: str) -> tuple:
    t, e = c.split("@")
    return (TYPES.index(t) if t in TYPES else len(TYPES), t, float(e))


def cell_tex(c: str) -> str:
    t, e = c.split("@")
    if t == "delta_permute":
        return r"$\delta$, permuted link rule"
    return rf"{TYPE_SYM[t]}, $\varepsilon={float(e):g}$"


def step3b_summary_table(summ: dict[str, dict], f1_min: float) -> str:
    v = {p: s["variants"][s["gating_variant"]] for p, s in summ.items()}
    st = {p: v[p]["stationary"] for p in v}
    gate_eps = v[PRESETS[0]]["drift"]["tol5"]["gate_eps_min"]
    rows = [
        ("Stationary streams", lambda p: f"{st[p]['n_streams']}"),
        ("Monitored windows", lambda p: f"{st[p]['monitor_windows']:,}".replace(",", "{,}")),
        ("False alarms (streams with $\\ge$1)",
         lambda p: f"{st[p]['false_alarms']} ({st[p]['streams_with_false_alarm']})"),
        ("FA per $10^5$ monitored events [95\\% CI]",
         lambda p: f"{st[p]['fa_per_1e5_monitored_events']:.3f} "
                   f"[{st[p]['fa_per_1e5_monitored_events_ci95'][0]:.3f}, "
                   f"{st[p]['fa_per_1e5_monitored_events_ci95'][1]:.3f}]"),
        ("Target FA per $10^5$ events ($\\le$)", lambda p: f"{st[p]['target_fa_per_1e5_events']:.3f}"),
        ("Empirical ARL$_0$ (windows); target", lambda p: f"{st[p]['empirical_arl_windows']:.1f}; "
                                                  f"{st[p]['target_arl0_windows']:.0f}"),
        ("Stationary criterion", lambda p: _yn(v[p]["pass_stationary"])),
        (rf"Type macro-F1, $\varepsilon\ge{gate_eps:g}$, tol 5 ($\ge{f1_min:g}$)",
         lambda p: f"{v[p]['drift']['tol5']['type_macro_f1_gate']:.3f}"),
        (r"\quad tol 2 / tol 10", lambda p: f"{v[p]['drift']['tol2']['type_macro_f1_gate']:.3f} / "
                                          f"{v[p]['drift']['tol10']['type_macro_f1_gate']:.3f}"),
        ("Type macro-F1, all $\\varepsilon$, tol 5",
         lambda p: f"{v[p]['drift']['tol5']['type_macro_f1_all']:.3f}"),
        ("Typing criterion", lambda p: _yn(v[p]["pass_type_f1"])),
        ("Step 3b gate", lambda p: _yn(v[p]["pass"])),
    ]  # fmt: skip
    ps = [p for p in PRESETS if p in summ]
    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize",
        r"\caption{Locked typed drift detector (F10\_r45) on the synthetic presets. Stationary "
        r"streams carry no injection; false alarms (FA) are counted in monitored windows only "
        r"(reference and cooldown windows excluded). Type macro-F1: an injection counts as "
        r"detected if an alarm falls within the tolerance (in windows) after onset, and is typed "
        r"correctly if the alarm's type matches. Criteria pre-registered with the re-lock.}",
        r"\label{tab:step3b}",
        r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{l" + "c" * len(ps) + "}", r"\toprule",
        " & ".join([""] + [rf"\texttt{{{esc(p)}}}" for p in ps]) + r" \\", r"\midrule",
    ]  # fmt: skip
    for name, fn in rows:
        lines.append(" & ".join([name] + [fn(p) for p in ps]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def step3b_cells_table(summ: dict[str, dict]) -> str:
    ps = [p for p in PRESETS if p in summ]
    cells = {
        p: summ[p]["variants"][summ[p]["gating_variant"]]["drift"]["tol5"]["cells"] for p in ps
    }
    keys = sorted(set().union(*[set(c) for c in cells.values()]), key=cell_key)
    n = {p: {c["n_streams"] for c in cells[p].values()} for p in ps}
    head = (
        " & ".join([""] + [rf"\multicolumn{{4}}{{c}}{{\texttt{{{esc(p)}}}}}" for p in ps]) + r" \\"
    )
    rule = "".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(ps)))
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\footnotesize",
        r"\caption{Detection and typing per injected drift cell (tolerance 5 windows). Recall: "
        r"share of streams whose injection is detected; precision: share of alarms that are "
        r"detections; delay: median windows from onset to the detecting alarm; typed: share of "
        r"detections with the correct type. Streams per cell: "
        + "; ".join(f"\\texttt{{{esc(p)}}} {', '.join(map(str, sorted(n[p])))}" for p in ps)
        + r". Cells with $\varepsilon<0.2$ are reported but do not gate.}",
        r"\label{tab:step3b-cells}",
        r"\begin{tabular}{l" + "cccc" * len(ps) + "}", r"\toprule", head, rule,
        " & ".join(["Cell"] + ["Recall", "Prec.", "Delay", "Typed"] * len(ps)) + r" \\",
        r"\midrule",
    ]  # fmt: skip
    prev = None
    for k in keys:
        t = k.split("@")[0]
        if prev is not None and t != prev:
            lines.append(r"\addlinespace")
        prev = t
        row = [cell_tex(k)]
        for p in ps:
            c = cells[p].get(k)
            if c is None:
                row += ["--"] * 4
                continue
            row += [f"{c['recall']:.2f}", f"{c['precision']:.2f}",
                    _opt(c["median_delay_windows"], 1), _opt(c["type_correct_of_detected"])]  # fmt: skip
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def step3b_confusion_table(summ: dict[str, dict]) -> str:
    ps = [p for p in PRESETS if p in summ]
    pred = ("alpha", "beta", "gamma", "delta", "mixed", "none")
    gate_eps = summ[ps[0]]["variants"][summ[ps[0]]["gating_variant"]]["drift"]["tol5"][
        "gate_eps_min"
    ]
    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{Type confusion of the locked detector over the gating cells "
        rf"($\varepsilon\ge{gate_eps:g}$, tolerance 5 windows); rows: injected type, columns: "
        r"type of the first alarm within tolerance (none: not detected). Counts are streams.}",
        r"\label{tab:step3b-confusion}",
        r"\begin{tabular}{ll" + "c" * len(pred) + "}", r"\toprule",
        " & ".join(["Preset", "Injected"] + [TYPE_SYM[x] for x in pred]) + r" \\",
    ]  # fmt: skip
    for p in ps:
        cm = summ[p]["variants"][summ[p]["gating_variant"]]["drift"]["tol5"]["confusion_gate"]
        lines.append(r"\midrule")
        for i, t in enumerate(TYPES):
            row = [rf"\texttt{{{esc(p)}}}" if i == 0 else "", TYPE_SYM[t]]
            row += [rf"\textbf{{{cm[t][x]}}}" if x == t else str(cm[t][x]) for x in pred]
            lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def g2_table(g: dict) -> str:
    rule = g["rule"]
    streams = sorted({s for t in TYPES for s in g["per_type"][t]["by_stream"]})
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\footnotesize",
        r"\caption{Gate G2: type-conditioned CSEE vs its type-agnostic control (same detector, "
        r"$k$-core memory, budget and adaptation steps; one fixed refresh action for every alarm). "
        rf"Pairs share stream, injection, negatives and initialisation. A type has lower AF if "
        rf"the mean paired $\Delta$AF $<0$ and the one-sided Wilcoxon test gives "
        rf"$p<{rule['p_max']:g}$; the gate requires $\ge{rule['min_types']}$ of 4 types with lower "
        rf"AF and mean $\Delta$AA $\ge{rule['aa_margin']:g}$ over all pairs. "
        r"$\Delta$ = CSEE $-$ control.}",
        r"\label{tab:g2}",
        r"\begin{tabular}{lcccccc" + "c" * len(streams) + "}", r"\toprule",
        r"Drift type & $N$ & AF CSEE & AF control & $\Delta$AF & $p$ (CSEE lower) & $\Delta$AA & "
        + " & ".join(rf"$\Delta$AF \texttt{{{esc(s)}}}" for s in streams) + r" \\",
        r"\midrule",
    ]  # fmt: skip
    for t in TYPES:
        r = g["per_type"][t]
        row = [TYPE_TEX[t], str(r["n_pairs"]), fnum(r["mean_AF_csee"]), fnum(r["mean_AF_agnostic"]),
               f"${r['mean_dAF']:+.4f}$", fp(r["wilcoxon_p_less"]), f"${r['mean_dAA']:+.4f}$"]  # fmt: skip
        row += [
            f"${r['by_stream'][s]['mean_dAF']:+.4f}$ ({r['by_stream'][s]['n']})"
            if s in r["by_stream"] else "--"
            for s in streams
        ]  # fmt: skip
        lines.append(" & ".join(row) + r" \\")
    ncol = 7 + len(streams)
    lines += [
        r"\midrule",
        rf"\multicolumn{{{ncol}}}{{l}}{{Types with lower AF: {g['n_types_lower_AF']} of 4 "
        rf"(need $\ge{rule['min_types']}$); mean $\Delta$AA over all {g['n_pairs']} pairs: "
        rf"${g['mean_dAA_all']:+.4f}$ (AA not lower: {'yes' if g['AA_not_lower'] else 'no'}). "
        rf"Gate G2: {_yn(g['g2_pass'])}.}} \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table*}",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def g2_reference_table(pairs: list[dict]) -> str:
    """Mean AA / AF per stream and eps for both G2 arms and the fine-tune reference (pairs.csv)."""
    groups: dict[tuple, list[dict]] = {}
    for r in pairs:
        groups.setdefault((r["stream"], float(r["eps"])), []).append(r)
    cols = [("AA_csee", "AA_agn", "AA_finetune"), ("AF_csee", "AF_agn", "AF_finetune")]
    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize",
        r"\caption{Gate G2 arms against the fine-tune reference (no strategy, same learner and "
        r"negatives): mean over the 4 drift types $\times$ 5 seeds of each stream and "
        r"$\varepsilon$; $n$ = paired runs.}",
        r"\label{tab:g2-finetune}",
        r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lccccccc}", r"\toprule",
        r" & & \multicolumn{3}{c}{AA $\uparrow$} & \multicolumn{3}{c}{AF $\downarrow$} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Stream, $\varepsilon$ & $n$ & CSEE & control & fine-tune & CSEE & control & fine-tune \\",
        r"\midrule",
    ]  # fmt: skip
    for (s, e), rs in sorted(groups.items()):
        vals = [fnum(sum(float(r[c]) for r in rs) / len(rs)) for grp in cols for c in grp]
        lines.append(" & ".join([rf"\texttt{{{esc(s)}}}, {e:g}", str(len(rs))] + vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def step3b_muting_table(mut: dict[str, dict]) -> str:
    """Outcome of every gating-cell drift: correct / muted by a pre-onset alarm / unmuted miss
    (``analyze_step3b_muting.py``); unmuted misses broken down by the predicted label."""
    ps = [p for p in PRESETS if p in mut]
    m0 = mut[ps[0]]
    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{Why gating-cell drifts are missed or mistyped (tolerance {m0['tol']} "
        rf"windows, $\varepsilon\ge{m0['gate_eps_min']:g}$). Muted: the injected type was still "
        r"acknowledged by a pre-onset false alarm of the same type throughout the tolerance "
        rf"window (acknowledgements clear only after $r={m0['r']}$ post-alarm windows; streams "
        rf"have {'/'.join(map(str, m0['n_windows']))} windows, onset at window "
        rf"{'/'.join(map(str, m0['onset_window']))}). Unmuted: missed or mistyped although the "
        r"type could fire; predicted label in parentheses. Correct counts equal the diagonal of "
        r"Table~\ref{tab:step3b-confusion}.}",
        r"\label{tab:step3b-muting}",
        r"\begin{tabular}{llcccl}", r"\toprule",
        r"Preset & Type & $n$ & Correct & Muted & Unmuted miss \\",
    ]  # fmt: skip
    for p in ps:
        lines.append(r"\midrule")
        for i, t in enumerate(TYPES):
            b = mut[p]["by_type"][t]
            preds: dict[str, int] = {}
            for s in mut[p]["streams"]:
                if s["true"] == t and s["outcome"] == "unmuted_miss":
                    preds[s["pred"]] = preds.get(s["pred"], 0) + 1
            um = str(b["unmuted_miss"])
            if preds:
                um += " (" + ", ".join(f"{TYPE_SYM[k]} {v}" for k, v in sorted(preds.items())) + ")"
            name = rf"\texttt{{{esc(p)}}}" if i == 0 else ""
            lines.append(
                f"{name} & {TYPE_SYM[t]} & {b['n']} & {b['correct']} & {b['muted']} & {um} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def synthetic_tables() -> list[Path]:
    """Step 3b and G2 tables; returns the files written (skips what has no scorer output)."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from score_step3b import MACRO_F1_MIN

    written = []
    summ = {p: json.loads((S3B / f"{p}_summary.json").read_text())
            for p in PRESETS if (S3B / f"{p}_summary.json").exists()}  # fmt: skip
    for p, x in summ.items():
        if not x.get("complete"):
            raise SystemExit(f"results/step3b/{p}_summary.json is incomplete; not tabling it")
    if summ:
        out = S3B / "tables"
        out.mkdir(parents=True, exist_ok=True)
        for name, text in (("step3b_detector", step3b_summary_table(summ, MACRO_F1_MIN)),
                           ("step3b_cells", step3b_cells_table(summ)),
                           ("step3b_confusion", step3b_confusion_table(summ))):  # fmt: skip
            (out / f"{name}.tex").write_text(text, encoding="utf-8")
            written.append(out / f"{name}.tex")
        mut = {p: json.loads((S3B / f"{p}_muting.json").read_text())
               for p in PRESETS if (S3B / f"{p}_muting.json").exists()}  # fmt: skip
        if mut:
            (out / "step3b_muting.tex").write_text(step3b_muting_table(mut), encoding="utf-8")
            written.append(out / "step3b_muting.tex")
    if (G2D / "summary.json").exists():
        g = json.loads((G2D / "summary.json").read_text())
        if not g.get("complete"):
            raise SystemExit("results/g2/summary.json is incomplete; not tabling an unscored gate")
        out = G2D / "tables"
        out.mkdir(parents=True, exist_ok=True)
        (out / "g2_gate.tex").write_text(g2_table(g), encoding="utf-8")
        written.append(out / "g2_gate.tex")
        with open(G2D / "pairs.csv", newline="") as fh:
            pairs = list(csv.DictReader(fh))
        (out / "g2_finetune.tex").write_text(g2_reference_table(pairs), encoding="utf-8")
        written.append(out / "g2_finetune.tex")
    return written


def objective_replication_tables() -> Path:
    """Format the matched A1/SADV16 campaign CSVs without touching Step 5 outputs."""
    base = ROOT / "results" / "objective_replication_2026-12-15"
    with (base / "objective_replication_metrics.csv").open(newline="", encoding="utf-8") as stream:
        metrics = list(csv.DictReader(stream))
    with (base / "objective_replication_decision.csv").open(newline="", encoding="utf-8") as stream:
        decisions = {row["dataset"]: row for row in csv.DictReader(stream)}
    with (base / "objective_replication_paired_effects.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        paired_effects = list(csv.DictReader(stream))
    with (base / "objective_replication_strata.csv").open(newline="", encoding="utf-8") as stream:
        strata = list(csv.DictReader(stream))

    datasets = ("uci", "mooc", "wikipedia", "reddit")
    groups = {
        (dataset, arm): [row for row in metrics if row["dataset"] == dataset and row["arm"] == arm]
        for dataset in datasets
        for arm in ("SADV16", "A1")
    }

    def mean_sd(rows: list[dict], key: str) -> str:
        values = [float(row[key]) for row in rows]
        mean = statistics.mean(values)
        sd = statistics.stdev(values) if len(values) > 1 else float("nan")
        return f"{mean:.6f} ± {sd:.6f}"

    def converged(rows: list[dict]) -> str:
        return f"{sum(row['converged'].lower() == 'true' for row in rows)}/{len(rows)}"

    lines = [
        "# Objective replication tables",
        "",
        "Generated by `scripts/make_tables.py --objective-replication` from the campaign CSVs.",
        "MRR and Hits entries are equal-seed means ± sample SD; confidence intervals are copied",
        "from the preregistered paired block and hierarchical bootstrap summaries.",
        "",
        "## Inner confirmation performance",
        "",
        "| Dataset | SADV16 MRR | A1 MRR | SADV16 Hits@1 / 5 / 10 | A1 Hits@1 / 5 / 10 | Converged SADV / A1 | Δ mean ± seed SD | Paired block 95% CI | Hierarchical 95% CI | Gain gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset in datasets:
        static_rows = groups[(dataset, "SADV16")]
        a1_rows = groups[(dataset, "A1")]
        decision = decisions[dataset]
        static_hits = " / ".join(
            mean_sd(static_rows, key) for key in ("hits_at_1", "hits_at_5", "hits_at_10")
        )
        a1_hits = " / ".join(
            mean_sd(a1_rows, key) for key in ("hits_at_1", "hits_at_5", "hits_at_10")
        )
        block_ci = (
            f"[{float(decision['equal_seed_paired_block_ci95_lo']):.6f}, "
            f"{float(decision['equal_seed_paired_block_ci95_hi']):.6f}]"
        )
        hierarchical_ci = (
            f"[{float(decision['hierarchical_seed_block_ci95_lo']):.6f}, "
            f"{float(decision['hierarchical_seed_block_ci95_hi']):.6f}]"
        )
        lines.append(
            "| "
            + " | ".join(
                (
                    dataset,
                    mean_sd(static_rows, "mrr"),
                    mean_sd(a1_rows, "mrr"),
                    static_hits,
                    a1_hits,
                    f"{converged(static_rows)} / {converged(a1_rows)}",
                    f"{float(decision['mean_delta_mrr']):+.6f} ± {float(decision['seed_sd_delta_mrr']):.6f}",
                    block_ci,
                    hierarchical_ci,
                    "pass" if decision["qualifies_as_gain"].lower() == "true" else "fail",
                )
            )
            + " |"
        )

    lines += [
        "",
        "## Seed-level paired effects",
        "",
        "| Dataset | Seed | A1 − SADV16 MRR | Paired temporal-block 95% CI | A1 converged | SADV16 converged |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in paired_effects:
        lines.append(
            f"| {row['dataset']} | {row['seed']} | {float(row['effect_a1_minus_sadv_mrr']):+.6f} | "
            f"[{float(row['paired_temporal_block_ci95_lo']):+.6f}, "
            f"{float(row['paired_temporal_block_ci95_hi']):+.6f}] | "
            f"{row['a1_converged']} | {row['sadv_converged']} |"
        )

    lines += [
        "",
        "## Logged process cost and model size",
        "",
        "The SADV16 wrapper's reported duration includes post-fit scoring of additional adaptation",
        "controls, while A1 scores only its own arm. These durations and peak allocations are",
        "provenance, not a fair per-method speed comparison. Inference cost is not separately timed.",
        "",
        "| Dataset | Fit / evaluation candidates | SADV16 reported process seconds | A1 reported process seconds | Peak reported VRAM MiB SADV / A1 | Parameters |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset in datasets:
        static_rows = groups[(dataset, "SADV16")]
        a1_rows = groups[(dataset, "A1")]
        example = a1_rows[0]
        lines.append(
            f"| {dataset} | {example['training_candidates']} / {example['evaluation_candidates']} | "
            f"{mean_sd(static_rows, 'script_reported_wall_seconds')} | "
            f"{mean_sd(a1_rows, 'script_reported_wall_seconds')} | "
            f"{max(float(row['peak_vram_mib']) for row in static_rows):.1f} / "
            f"{max(float(row['peak_vram_mib']) for row in a1_rows):.1f} | {example['parameters']} |"
        )

    lines += [
        "",
        "## Repeat / new-known / cold MRR and error decomposition",
        "",
        "Equal-seed mean across seeds 1 and 2 using cached prediction-time strata for both arms.",
        "Seed 0 is excluded for both arms because A1's legacy reciprocal-rank trace did not save masks.",
        "For stratum g, its additive contribution to stream reciprocal-rank error is (N_g / N) × (1 − MRR_g).",
        "",
        "| Dataset | Arm | Stratum | MRR (SD) | Query share | 1−MRR (SD) | Weighted error contribution (SD) | Events/seed | Seeds |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset in datasets:
        for arm in ("SADV16", "A1"):
            for stratum in ("repeat", "new_known", "cold"):
                rows = [
                    row
                    for row in strata
                    if row["dataset"] == dataset and row["arm"] == arm and row["stratum"] == stratum
                ]
                if not rows:
                    lines.append(
                        f"| {dataset} | {arm} | {stratum} | — | 0.000000 | — | 0.000000 | — | 0 |"
                    )
                    continue
                counts = [int(row["n"]) for row in rows]
                values = [float(row["mrr"]) for row in rows if row["mrr"]]
                shares = [float(row["query_share"]) for row in rows]
                errors = [
                    float(row["rr_error_1_minus_mrr"])
                    for row in rows
                    if row["rr_error_1_minus_mrr"]
                ]
                contributions = [float(row["query_weighted_error_contribution"]) for row in rows]
                if not values:
                    lines.append(
                        f"| {dataset} | {arm} | {stratum} | — | {statistics.mean(shares):.6f} | — | "
                        f"{statistics.mean(contributions):.6f} (SD {statistics.stdev(contributions):.6f}) | "
                        f"{statistics.mean(counts):.1f} | {len(rows)} |"
                    )
                    continue
                lines.append(
                    f"| {dataset} | {arm} | {stratum} | {statistics.mean(values):.6f} "
                    f"(SD {statistics.stdev(values):.6f}) | {statistics.mean(shares):.6f} | "
                    f"{statistics.mean(errors):.6f} (SD {statistics.stdev(errors):.6f}) | "
                    f"{statistics.mean(contributions):.6f} (SD {statistics.stdev(contributions):.6f}) | "
                    f"{statistics.mean(counts):.1f} | {len(rows)} |"
                )

    lines += [
        "",
        "Hits@k use the reciprocal-rank midrank rule; all MRRs and Hits derive from the",
        "saved confirmation reciprocal-rank traces. Strata are label-free descriptions",
        "computed from history strictly before each timestamp; they were not supplied to the predictor.",
        "",
    ]
    output = base / "OBJECTIVE_REPLICATION_TABLES.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    historical = historical_baseline_table()
    (base / "HISTORICAL_OFFICIAL_BASELINE_TABLE.md").write_text(historical, encoding="utf-8")
    fixed_share = fixed_share_table()
    (base / "UTILITY_FIXED_SHARE_TABLE.md").write_text(fixed_share, encoding="utf-8")
    assemble_final_report(base, lines, historical, fixed_share, decisions, metrics)
    print(output.relative_to(ROOT))
    return output


def assemble_final_report(
    base: Path,
    table_lines: list[str],
    historical: str,
    fixed_share: str,
    decisions: dict[str, dict],
    metrics: list[dict],
) -> None:
    """Insert CSV-derived tables and promotion verdict into the consolidated report template."""
    report_path = ROOT / "FINAL_RESEARCH_DIRECTION_REPORT_2026-12-15.md"
    report = report_path.read_text(encoding="utf-8")
    campaign_start = table_lines.index("## Inner confirmation performance")
    campaign_body = "\n".join(table_lines[campaign_start:]).strip()
    historical_body = historical[historical.index("| Dataset") :].strip()
    fixed_share_body = fixed_share[fixed_share.index("| Dataset") :].strip()

    overall = decisions["__overall__"]["overall_screen_passed"].lower() == "true"
    promoted = [
        dataset
        for dataset in ("uci", "mooc", "wikipedia", "reddit")
        if decisions[dataset]["qualifies_as_gain"].lower() == "true"
    ]
    regressions = [
        dataset
        for dataset in ("uci", "mooc", "wikipedia", "reddit")
        if decisions[dataset]["no_regression_gt_0.003"].lower() != "true"
    ]
    verdict = "passed" if overall else "failed"
    promoted_text = ", ".join(promoted) if promoted else "none"
    regression_text = ", ".join(regressions) if regressions else "none"
    decision_text = (
        f"**Preregistered performance screen: {verdict}.** A1 qualifies on {promoted_text}; "
        f"dataset-mean regressions exceeding 0.003 occur on {regression_text}. This gate is an "
        "inner-training performance decision only. It does not establish novelty, rank-one performance, "
        "or official-test generalization."
    )

    capped = [
        f"{row['dataset']} seed {row['seed']} {row['arm']}"
        for row in metrics
        if row["converged"].lower() != "true"
    ]
    nonconverged_text = ", ".join(capped) if capped else "none"
    decision_detail = (
        f"**Run convergence audit:** non-converged arm/seed records are {nonconverged_text}. "
        "All seed-level effects, per-seed temporal-block intervals, equal-seed intervals, and the "
        "seed/block hierarchical interval are shown in the generated tables. The no-regression clause "
        "uses the equal-seed dataset mean; the promoted-dataset sign rule uses each seed mean."
    )

    replacements = {
        "<!-- GENERATED_HISTORICAL_BASELINE_TABLE -->": historical_body,
        "<!-- GENERATED_CAMPAIGN_TABLES -->": campaign_body,
        "<!-- GENERATED_FIXED_SHARE_TABLE -->": fixed_share_body,
        "<!-- REPLICATION_DECISION -->": decision_text,
        "<!-- REPLICATION_DECISION_DETAIL -->": decision_detail,
    }
    for marker, replacement in replacements.items():
        if marker not in report:
            raise ValueError(f"missing report marker: {marker}")
        report = report.replace(marker, replacement, 1)
    report_path.write_text(report, encoding="utf-8")


def fixed_share_table() -> str:
    """Format the utility-screen alternatives and paired contrasts from saved CSVs."""
    root = ROOT / "results" / "utility_fixed_share"
    with (root / "screen_summary.csv").open(newline="", encoding="utf-8") as stream:
        summaries = {row["dataset"]: row for row in csv.DictReader(stream)}
    with (root / "paired_contrasts.csv").open(newline="", encoding="utf-8") as stream:
        contrasts = list(csv.DictReader(stream))
    contrast_lookup = {(row["dataset"], row["method"], row["reference"]): row for row in contrasts}

    lines = [
        "# Utility-verified fixed-share results",
        "",
        "Generated by `scripts/make_tables.py --objective-replication` from the saved utility-screen CSVs.",
        "Single seed (seed 0), official validation-B stream with timestamp-group selection/confirmation; CPU-only post-processing.",
        "The per-query specialist oracle is hindsight and is shown only as an optimistic headroom bound.",
        "",
        "| Dataset | Static SADV16 | Exact A1 / selected fixed | Standard fixed-share | Drift-conditioned | Shuffled drift | Per-query oracle (headroom, 95% CI) | Drift − best fixed (95% CI) | Drift − standard (95% CI) | Static convergence SADV16 / A1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for dataset in ("uci", "mooc", "wikipedia", "reddit"):
        row = summaries[dataset]
        best = float(row["confirmation_best_fixed_mrr"])
        headroom = float(row["oracle_headroom_over_selected_fixed"])
        oracle = float(row["confirmation_oracle_mrr"])
        delta_best = contrast_lookup[
            (dataset, "drift_conditioned_fixed_share", "best_fixed_specialist")
        ]
        delta_standard = contrast_lookup[
            (dataset, "drift_conditioned_fixed_share", "standard_fixed_share")
        ]
        oracle_delta = contrast_lookup[
            (dataset, "oracle_per_query_specialist", "best_fixed_specialist")
        ]
        best_ci = f"[{float(delta_best['ci95_low']):+.6f}, {float(delta_best['ci95_high']):+.6f}]"
        standard_ci = (
            f"[{float(delta_standard['ci95_low']):+.6f}, {float(delta_standard['ci95_high']):+.6f}]"
        )
        oracle_ci = (
            f"[{float(oracle_delta['ci95_low']):.6f}, {float(oracle_delta['ci95_high']):.6f}]"
        )
        convergence = (
            f"{'yes' if row['sadv_converged'].lower() == 'true' else 'no'} / "
            f"{'yes' if row['a1_converged'].lower() == 'true' else 'no'}"
        )
        lines.append(
            f"| {dataset} | {float(row['confirmation_static_SADV16_mrr']):.6f} | {best:.6f} (A1) | "
            f"{float(row['confirmation_standard_fixed_share_mrr']):.6f} | "
            f"{float(row['confirmation_drift_fixed_share_mrr']):.6f} | "
            f"{float(row['confirmation_shuffled_drift_mrr']):.6f} | "
            f"{oracle:.6f}; +{headroom:.6f} {oracle_ci} | "
            f"{float(delta_best['delta_mrr']):+.6f} {best_ci} | "
            f"{float(delta_standard['delta_mrr']):+.6f} {standard_ci} | {convergence} |"
        )
    lines += [
        "",
        "The drift-conditioned selector fails the +0.003 promotion threshold versus the best fixed specialist on all four datasets. Its contrast with standard fixed-share is near zero or negative; shuffled-drift scores are nearly unchanged. The fixed specialist is selected using only the chronological selection half, while confirmation labels are revealed only for final scoring.",
        "",
    ]
    return "\n".join(lines)


def historical_baseline_table() -> str:
    """Format every stored objective-matrix validation-B row plus saved A1 rows."""
    base = ROOT / "results"
    with (base / "nl2" / "table_main.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with (base / "utility_fixed_share" / "static_baseline_strata.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        saved_a1 = list(csv.DictReader(stream))

    lines = [
        "# Historical official-split objective baseline table",
        "",
        "Generated by `scripts/make_tables.py --objective-replication` from `results/nl2/table_main.csv`",
        "and saved A1 official-split run JSONs. These validation-B rows are separate from the new inner-training results.",
        "",
        "| Dataset | Stored objective/configuration | Validation-B MRR | Seeds | Converged |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    ordered_datasets = ("uci", "mooc", "wikipedia", "reddit")
    for dataset in ordered_datasets:
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        has_a1 = any(row["arm"].startswith("A1") for row in dataset_rows)
        if not has_a1:
            result = next(
                row
                for row in saved_a1
                if row["dataset"] == dataset
                and row["arm"] == "A1"
                and row["seed"] == "0"
                and row["stratum"] == "repeat"
            )
            dataset_rows.append(
                {
                    "dataset": dataset,
                    "arm": "A1 (full-cat. listwise)",
                    "config": "A1 seed-0 saved run",
                    "val_b_mrr_mean": result["overall_val_b_mrr"],
                    "val_b_mrr_sd": "",
                    "n_seeds": "1",
                    "converged": "1/1" if result["converged"].lower() == "true" else "0/1",
                }
            )
        for row in dataset_rows:
            mean = float(row["val_b_mrr_mean"])
            sd_text = row.get("val_b_mrr_sd", "")
            metric = f"{mean:.6f} ± {float(sd_text):.6f}" if sd_text else f"{mean:.6f}"
            configuration = f"{row['arm']} [{row['config']}]"
            lines.append(
                f"| {dataset} | {configuration} | {metric} | {row['n_seeds']} | {row['converged']} |"
            )
    lines += [
        "",
        "Mean ± SD is shown where multiple seeds were stored. These prior validation-B rows have uneven seed coverage; they are descriptive, protocol-separated history and were not used to select the inner-training comparison.",
        "",
    ]
    return "\n".join(lines)


def phase4_external_tables() -> list[Path]:
    """Generate paper-ready Phase 4 tables from the script-produced CSVs."""
    table_dir = PHASE4 / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    dataset_order = {name: i for i, name in enumerate(("uci", "mooc", "wikipedia", "reddit"))}
    written: list[Path] = []

    summary_path = PHASE4 / "phase4_model_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError("Run scripts/phase4_report.py first to create Phase 4 CSV inputs.")
    with summary_path.open(newline="", encoding="utf-8") as stream:
        summaries = list(csv.DictReader(stream))
    summaries.sort(
        key=lambda r: (
            dataset_order.get(r["dataset"], 99),
            int(r["seed0_rank"]) if r.get("seed0_rank") else 999,
        )
    )

    def cell(row: dict[str, str], key: str) -> str:
        value = row.get(key, "")
        return "--" if value in (None, "") else str(value)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrrrrrrr}",
        r"\toprule",
        r"Dataset & Model & Rank$_{s0}$ & Seeds & MRR mean $\pm$ SD & H@1 & H@5 & H@10 & Repeat & First-time & Cold-start & Parameters & Train s & Infer s & Peak GPU MiB & Converged seeds \\",
        r"\midrule",
    ]
    previous_dataset = None
    for row in summaries:
        dataset = row["dataset"]
        if previous_dataset is not None and dataset != previous_dataset:
            lines.append(r"\midrule")
        mrr_sd = cell(row, "mrr_sd")
        mrr = cell(row, "mrr_mean") + (rf" $\pm$ {mrr_sd}" if mrr_sd != "--" else "")
        seed_count = cell(row, "seed_count")
        conv = f"{cell(row, 'converged_seed_count')}/{seed_count}"
        model = esc(row["model"])
        values = [
            dataset,
            model,
            cell(row, "seed0_rank"),
            seed_count,
            mrr,
            cell(row, "hits_at_1_mean"),
            cell(row, "hits_at_5_mean"),
            cell(row, "hits_at_10_mean"),
            cell(row, "repeat_mrr_mean"),
            cell(row, "first_time_mrr_mean"),
            cell(row, "cold_start_mrr_mean"),
            cell(row, "parameter_count_mean"),
            cell(row, "train_seconds_mean"),
            cell(row, "inference_seconds_mean"),
            cell(row, "peak_gpu_memory_mib_mean"),
            conv,
        ]
        lines.append(" & ".join(values) + r" \\")
        previous_dataset = dataset
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}}",
            r"\caption{Phase 4 full-catalogue confirmation results on inner chronological splits of official training data. Means and MRR SD use the available trained seeds; external methods are seed 0 only. Rank is based on seed-0 MRR and is descriptive where neural baselines did not converge. Candidate hashes and comparability notes are in the accompanying CSV.}",
            r"\label{tab:phase4-external}",
            r"\end{table*}",
        ]
    )
    target = table_dir / "phase4_external_rankings.tex"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(target)

    controls_path = PHASE4 / "objective_control_paired_bootstrap.csv"
    if controls_path.exists():
        with controls_path.open(newline="", encoding="utf-8") as stream:
            controls = list(csv.DictReader(stream))
        if controls:
            control_lines = [
                r"\begin{table*}[t]",
                r"\centering",
                r"\scriptsize",
                r"\setlength{\tabcolsep}{4pt}",
                r"\begin{tabular}{llrrrrrr}",
                r"\toprule",
                r"Dataset & Contrast ($\Delta$ = right $-$ left) & MRR $\Delta$ & Query-block 95\% CI & Repeat $\Delta$ & First-time $\Delta$ & Cold-start $\Delta$ & Queries \\",
                r"\midrule",
            ]
            for row in controls:
                contrast = f"{esc(row['left_method'])} $\\to$ {esc(row['right_method'])}"
                ci = f"[{row['query_block_ci95_low']}, {row['query_block_ci95_high']}]"
                control_lines.append(
                    " & ".join(
                        [
                            row["dataset"],
                            contrast,
                            row["delta_mrr_right_minus_left"],
                            ci,
                            row["repeat_delta_mrr"] or "--",
                            row["first_time_delta_mrr"] or "--",
                            row["cold_start_delta_mrr"] or "--",
                            row["queries"],
                        ]
                    )
                    + r" \\"
                )
            control_lines.extend(
                [
                    r"\bottomrule",
                    r"\end{tabular}",
                    r"\caption{Paired objective controls on identical confirmation queries and candidate sets. Confidence intervals resample temporal query blocks and condition on one trained seed per arm; they do not estimate seed uncertainty.}",
                    r"\label{tab:phase4-objective-controls}",
                    r"\end{table*}",
                ]
            )
            target = table_dir / "phase4_objective_controls.tex"
            target.write_text("\n".join(control_lines) + "\n", encoding="utf-8")
            written.append(target)

    availability_path = PHASE4 / "candidate_availability.csv"
    if availability_path.exists():
        with availability_path.open(newline="", encoding="utf-8") as stream:
            availability = list(csv.DictReader(stream))
        candidate_lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lrrr}",
            r"\toprule",
            r"Dataset & Known candidates & Mean future-ID share & Positives historically available \\",
            r"\midrule",
        ]
        for row in availability:
            candidate_lines.append(
                " & ".join(
                    [
                        row["dataset"],
                        row["known_catalogue_size"],
                        row["known_catalogue_future_share_mean"],
                        row["positive_in_strict_historical_pool_share"],
                    ]
                )
                + r" \\"
            )
        candidate_lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\caption{Known-catalogue future identities and strict historical candidate availability.}",
                r"\label{tab:phase4-candidates}",
                r"\end{table}",
            ]
        )
        target = table_dir / "phase4_candidate_availability.tex"
        target.write_text("\n".join(candidate_lines) + "\n", encoding="utf-8")
        written.append(target)
    return written


def phase5_final_tables() -> list[Path]:
    """Format Phase 5 tables from the result CSVs generated by ``phase5_finalize.py``."""
    table_dir = PHASE5 / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    def read_rows(name: str) -> list[dict[str, str]]:
        with (PHASE5 / name).open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    def cell(row: dict[str, str], key: str, digits: int = 4) -> str:
        value = row.get(key, "")
        if value in (None, "", "nan", "NaN"):
            return "--"
        try:
            return fnum(float(value), digits)
        except (TypeError, ValueError):
            return esc(str(value))

    written: list[Path] = []
    summary = read_rows("external_baseline_summary.csv")
    order = {name: i for i, name in enumerate(("uci", "mooc", "wikipedia", "reddit"))}
    methods = ("CRAFT-R+A1", "TRACE", "LocalGlobal", "DyGFormer", "TPNet")
    summary.sort(
        key=lambda r: (
            order.get(r["dataset"], 99),
            methods.index(r["method"]) if r["method"] in methods else 99,
        )
    )
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrrrrrrr}",
        r"\toprule",
        r"Dataset & Method & Obs. rank & Seeds & MRR mean $\pm$ SD & H@1 & H@5 & H@10 & Repeat & First-time & Cold-start & Params & Train s & Select s & Infer s & Peak MiB \\",
        r"\midrule",
    ]
    previous = None
    for row in summary:
        if row.get("n_seeds") in (None, "", "0"):
            continue
        d = row["dataset"]
        if previous is not None and d != previous:
            lines.append(r"\midrule")
        eligible = row.get("definitive_comparison_eligible", "").lower() == "true"
        method = esc(row["method"]) + ("" if eligible else r"$^\dagger$")
        mrr = cell(row, "mean_mrr")
        sd = cell(row, "sample_sd_mrr")
        if sd != "--":
            mrr += rf" $\pm$ {sd}"
        vals = [
            d,
            method,
            row.get("observed_rank", "--") or "--",
            row.get("n_seeds", "--"),
            mrr,
            cell(row, "mean_hits_at_1"),
            cell(row, "mean_hits_at_5"),
            cell(row, "mean_hits_at_10"),
            cell(row, "mean_repeat_mrr"),
            cell(row, "mean_first_time_mrr"),
            cell(row, "mean_cold_start_mrr"),
            cell(row, "mean_parameter_count", 1),
            cell(row, "mean_train_seconds", 1),
            cell(row, "mean_selection_seconds", 1),
            cell(row, "mean_inference_seconds", 1),
            cell(row, "max_peak_gpu_memory_mib", 1),
        ]
        lines.append(" & ".join(vals) + r" \\")
        previous = d
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Matched inner confirmation results. MRR mean and sample SD use available seeds. "
        r"$^\dagger$ denotes fewer than three stochastic seeds, incomplete convergence, or an identity/protocol audit failure; such rows are descriptive and cannot support definitive superiority claims. TRACE uses the recorded sampled fit-query protocol.}",
        r"\label{tab:phase5-external}",
        r"\end{table*}",
    ]
    target = table_dir / "external_baseline_summary.tex"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(target)

    screen = read_rows("method_screening_results.csv")
    by = {(r["dataset"], r["method"]): r for r in screen}
    methods_screen = (
        "M0_CRAFT_R_A1",
        "M1_pair_count",
        "M1_TRACE",
        "M2_static_fusion",
        "M3_learned_fusion",
        "M4_posterior_lift",
    )
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Dataset & M0 CRAFT-R+A1 & M1 pair count & M1 TRACE & M2 static & M3 learned & M4 posterior lift & M4 $\Delta$ vs M0 \\",
        r"\midrule",
    ]
    for dataset in ("uci", "mooc", "wikipedia", "reddit"):
        m0 = float(by[(dataset, "M0_CRAFT_R_A1")]["mrr"])
        vals = [dataset] + [cell(by[(dataset, m)], "mrr") for m in methods_screen]
        vals.append(f"{float(by[(dataset, 'M4_posterior_lift')]['mrr']) - m0:+.4f}")
        lines.append(" & ".join(vals) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Single-seed development screen on validation-A inside official training. "
        r"The predeclared M4 promotion gate failed; M4 is not a final model.}",
        r"\label{tab:phase5-screen}",
        r"\end{table*}",
    ]
    target = table_dir / "method_screen_summary.tex"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(target)

    controls = [
        r
        for r in read_rows("external_baseline_results.csv")
        if r.get("scope") == "matched_objective_control"
    ]
    if controls:
        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\scriptsize",
            r"\begin{tabular}{llrrrrrrrr}",
            r"\toprule",
            r"Dataset & Matched CRAFT objective control & Seed & MRR & H@1 & H@5 & H@10 & Params & Train s & Converged \\",
            r"\midrule",
        ]
        controls.sort(key=lambda r: (order.get(r["dataset"], 99), r["method"], int(r["seed"] or 0)))
        for r in controls:
            conv = r.get("converged", "")
            lines.append(
                " & ".join(
                    [
                        r["dataset"],
                        esc(r["method"]),
                        r.get("seed", "--"),
                        cell(r, "mrr"),
                        cell(r, "hits_at_1"),
                        cell(r, "hits_at_5"),
                        cell(r, "hits_at_10"),
                        cell(r, "parameter_count", 1),
                        cell(r, "train_seconds", 1),
                        "yes"
                        if conv.lower() == "true"
                        else ("no" if conv.lower() == "false" else "n/a"),
                    ]
                )
                + r" \\"
            )
        lines += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Matched CRAFT and CRAFT-R objective controls retained as supplementary evidence.}",
            r"\label{tab:phase5-objective-controls}",
            r"\end{table*}",
        ]
        target = table_dir / "external_objective_controls.tex"
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(target)
    return written


def phase7_final_tables() -> list[Path]:
    """Generate Phase 7 tables exclusively from its finalized result CSVs.

    Numeric strings are carried through without rounding. Phase 5 inner-confirmation
    summaries are shown in a separate table and are never joined to the Phase 7 screen.
    """
    table_dir = PHASE7 / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    def read_rows(name: str) -> list[dict[str, str]]:
        with (PHASE7 / name).open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    def value(row: dict[str, str], key: str) -> str:
        raw = row.get(key, "")
        return esc(str(raw)) if raw not in (None, "", "nan", "NaN") else "--"

    written: list[Path] = []
    ranking = read_rows("dataset_wise_performance_ranking.csv")
    screen_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrrrrrr}",
        r"\toprule",
        r"Dataset & Rank & Method & MRR & Hits@1 & Hits@5 & Hits@10 & Repeat MRR & First-time MRR & Cold-start MRR \\",
        r"\midrule",
    ]
    for row in ranking:
        screen_lines.append(
            " & ".join(
                [
                    value(row, "dataset"),
                    value(row, "observed_rank"),
                    value(row, "method"),
                    value(row, "mrr"),
                    value(row, "hits_at_1"),
                    value(row, "hits_at_5"),
                    value(row, "hits_at_10"),
                    value(row, "repeat_mrr"),
                    value(row, "first_time_mrr"),
                    value(row, "cold_start_mrr"),
                ]
            )
            + r" \\"
        )
    screen_lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Observed ranking of methods with saved rows. Phase 7 candidate methods were screened only on UCI and MOOC; Wikipedia and Reddit show frozen Phase 5 validation-A references only. Phase 7 validation-A was used for checkpoint selection and reporting, so these are descriptive single-seed values with no across-seed standard deviation. \texttt{--} marks a metric unavailable in its saved reference row. Numeric strings are copied without rounding from the generated CSV.}",
        r"\label{tab:phase7-screen}",
        r"\end{table*}",
    ]
    target = table_dir / "phase7_final_screen.tex"
    target.write_text("\n".join(screen_lines) + "\n", encoding="utf-8")
    written.append(target)

    efficiency = read_rows("efficiency_results.csv")
    efficiency_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Dataset & Method & Parameters & Added parameters & Train s & Inference s & Peak MiB & Epochs & Converged \\",
        r"\midrule",
    ]
    order = {dataset: i for i, dataset in enumerate(("uci", "mooc", "wikipedia", "reddit"))}
    efficiency.sort(key=lambda row: (order.get(row.get("dataset", ""), 99), row.get("method", "")))
    for row in efficiency:
        efficiency_lines.append(
            " & ".join(
                [
                    value(row, "dataset"),
                    value(row, "method"),
                    value(row, "parameter_count"),
                    value(row, "added_parameter_count"),
                    value(row, "training_seconds"),
                    value(row, "inference_seconds"),
                    value(row, "peak_gpu_memory_mib"),
                    value(row, "epochs"),
                    value(row, "converged"),
                ]
            )
            + r" \\"
        )
    efficiency_lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Parameters, training and inference time, peak allocated GPU memory, and convergence status from the efficiency results CSV. Blank frozen-reference fields were unavailable in the saved Phase 5 source rows; they are not zero.}",
        r"\label{tab:phase7-efficiency}",
        r"\end{table*}",
    ]
    target = table_dir / "phase7_final_efficiency.tex"
    target.write_text("\n".join(efficiency_lines) + "\n", encoding="utf-8")
    written.append(target)

    ablations = read_rows("ablation_results.csv")
    ablation_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        r"Dataset & Candidate & Control & Candidate MRR & Control MRR & $\Delta$ MRR & Candidate first-time & Control first-time & $\Delta$ first-time \\",
        r"\midrule",
    ]
    ablations.sort(
        key=lambda row: (
            order.get(row.get("dataset", ""), 99),
            row.get("candidate", ""),
            row.get("control", ""),
        )
    )
    for row in ablations:
        ablation_lines.append(
            " & ".join(
                [
                    value(row, "dataset"),
                    value(row, "candidate"),
                    value(row, "control"),
                    value(row, "candidate_mrr"),
                    value(row, "control_mrr"),
                    value(row, "delta_mrr_candidate_minus_control"),
                    value(row, "candidate_first_time_mrr"),
                    value(row, "control_first_time_mrr"),
                    value(row, "delta_first_time_mrr_candidate_minus_control"),
                ]
            )
            + r" \\"
        )
    ablation_lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Matched single-seed validation-A ablations. The same block selected checkpoints; deltas are descriptive, and no inferential claim is made.}",
        r"\label{tab:phase7-attribution}",
        r"\end{table*}",
    ]
    target = table_dir / "phase7_attribution.tex"
    target.write_text("\n".join(ablation_lines) + "\n", encoding="utf-8")
    written.append(target)

    external = read_rows("external_baseline_summary.csv")
    external.sort(key=lambda row: (order.get(row.get("dataset", ""), 99), row.get("method", "")))
    external_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"Dataset & Method & Seeds & MRR mean & MRR sample SD & Hits@1 & Hits@5 & Hits@10 & Repeat MRR & First-time MRR \\",
        r"\midrule",
    ]
    for row in external:
        eligible = row.get("definitive_comparison_eligible", "").lower() == "true"
        method = esc(row.get("method", "")) + ("" if eligible else r"$^\dagger$")
        external_lines.append(
            " & ".join(
                [
                    value(row, "dataset"),
                    method,
                    value(row, "n_seeds"),
                    value(row, "mean_mrr"),
                    value(row, "sample_sd_mrr"),
                    value(row, "mean_hits_at_1"),
                    value(row, "mean_hits_at_5"),
                    value(row, "mean_hits_at_10"),
                    value(row, "mean_repeat_mrr"),
                    value(row, "mean_first_time_mrr"),
                ]
            )
            + r" \\"
        )
    external_lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Phase 5 inner-confirmation baseline summary, reproduced as a separate protocol. These means and sample standard deviations are not pooled or ranked with the Phase 7 seed-0 validation-A screen. \texttt{--} marks an unavailable field in the Phase 5 source CSV. $^\dagger$ marks fewer than three stochastic seeds, incomplete convergence, or an identity/protocol audit failure; such rows are descriptive and cannot support definitive superiority claims.}",
        r"\label{tab:phase7-phase5-confirmation}",
        r"\end{table*}",
    ]
    target = table_dir / "phase7_phase5_inner_summary.tex"
    target.write_text("\n".join(external_lines) + "\n", encoding="utf-8")
    written.append(target)

    return written


def phase8_tables() -> list[Path]:
    """Phase 8 (HKPR) tables, generated only from ``results/phase8_hkpr/*.csv``.

    Values are formatted to four decimals by this script; the CSVs keep full precision.
    Stage S (validation-A, seed 0, also the selection block) and Stage C (inner
    confirmation block, selection on validation-A) are kept in separate tables.
    """
    p8 = ROOT / "results" / "phase8_hkpr"
    table_dir = p8 / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    def rows(name: str) -> list[dict[str, str]]:
        path = p8 / name
        if not path.is_file():
            return []
        with path.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def f4(x: str | None) -> str:
        """Four decimals; a non-zero value that would print as 0.0000 or -0.0000 gets more digits.

        The CSV value is unchanged; only its display precision grows (6 decimals, else 2
        significant digits in scientific notation). An exact zero prints as 0.
        """
        if x in (None, "", "None", "nan"):
            return "--"
        v = float(x)
        if v == 0.0:
            return "0"
        if abs(v) >= 5e-5:
            return f"{v:.4f}"
        if abs(v) >= 5e-7:
            return f"{v:.6f}"
        m, e = f"{v:.1e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$"

    def verdict(r: dict[str, str]) -> str:
        """Significance rule shared with the figures and FINAL_REPORT: CI excludes 0 and p_Holm < 0.05."""
        lo, hi, ph = float(r["ci_lo"]), float(r["ci_hi"]), float(r["p_holm"])
        if ph < 0.05 and lo > 0:
            return "higher"
        if ph < 0.05 and hi < 0:
            return "lower"
        return "n.s."

    dev = r"\textbf{Development data only} (inner blocks of the official training prefix; no official validation or test data). "
    boot = (
        r"Paired contiguous-block bootstrap on per-query reciprocal ranks averaged over seeds: the stream-ordered "
        r"queries form 10 blocks, 2{,}000 resamples, percentile 95\% CI; two-sided $p$ floored at $1/2000$. "
        r"CIs are conditional on the evaluated seeds and do not capture between-seed training variability. "
        r"Sig.: CI excludes 0 and $p_{\mathrm{Holm}}<0.05$; n.s.\ is not evidence of equivalence. "
    )

    written: list[Path] = []
    order = [
        "IDENTITY_REMOVED",
        "PARAM_MATCHED",
        "HKPR_KERNEL_ONLY",
        "HKPR_NODECAY",
        "HKPR",
        "HKPR_PM",
        "HKPR_ID",
    ]
    screen = rows("stageS_results.csv")
    if screen:
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\begin{tabular}{llrrrrr}",
            r"\toprule",
            r"Dataset & Arm & MRR & Repeat MRR & First-time MRR & Added params & Epochs \\",
            r"\midrule",
        ]
        for d in ("uci", "wikipedia", "mooc"):
            for arm in order:
                for r in screen:
                    if r["dataset"] == d and r["method"] == arm:
                        lines.append(
                            " & ".join(
                                [
                                    d,
                                    esc(arm),
                                    f4(r["mrr"]),
                                    f4(r["repeat_mrr"]),
                                    f4(r["first_time_mrr"]),
                                    esc(r["added_trainable_parameters"]),
                                    esc(r["epochs"]),
                                ]
                            )
                            + r" \\"
                        )
            lines.append(r"\midrule")
        lines[-1] = r"\bottomrule"
        lines += [
            r"\end{tabular}",
            dev
            + r"Stage S mechanism screen: inner validation-A, seed 0. The same block selected the checkpoint, so values are descriptive, not tests. Added params counts the trainable parameters \emph{instantiated} on top of CRAFT-R, as recorded in each run. IDENTITY\_REMOVED and PARAM\_MATCHED both attach the same three Phase 7 modules (10{,}752 parameters); IDENTITY\_REMOVED sets their history input to zero, so the adapter input is identically 0, these parameters receive no gradient, and the model computes the CRAFT-R function (CRAFT-R retrained in the same harness). UCI/MOOC control rows are frozen Phase 7 runs with identical code paths.}",
            r"\label{tab:phase8-screen}",
            r"\end{table}",
        ]
        t = table_dir / "phase8_stageS_screen.tex"
        t.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(t)
    summ = rows("stageC_summary.csv")
    if summ:
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\begin{tabular}{llrrr}",
            r"\toprule",
            r"Dataset & Method & Seeds & Mean MRR & SD \\",
            r"\midrule",
        ]
        for d in ("uci", "wikipedia", "mooc", "reddit"):
            for r in summ:
                if r["dataset"] == d:
                    lines.append(
                        " & ".join(
                            [
                                d,
                                esc(r["method"]),
                                esc(r["n_seeds"]),
                                f4(r["mean_mrr"]),
                                f4(r["sd_mrr"]),
                            ]
                        )
                        + r" \\"
                    )
            lines.append(r"\midrule")
        lines[-1] = r"\bottomrule"
        lines += [
            r"\end{tabular}",
            dev
            + r"Stage C: inner confirmation block (70/15/15 within official training; selection on validation-A only); full-catalogue MRR, mean and SD over seeds 0--2. CRAFT-R+A1 and TRACE rows are Phase 5 runs on identical query and candidate sets.}",
            r"\label{tab:phase8-confirm}",
            r"\end{table}",
        ]
        t = table_dir / "phase8_stageC_summary.tex"
        t.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(t)
    tests = rows("stageC_paired_tests.csv")
    if tests:
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\begin{tabular}{llrrrrl}",
            r"\toprule",
            r"Dataset & Comparison & $\Delta$MRR & 95\% CI & $p$ & $p_{\mathrm{Holm}}$ & Sig. \\",
            r"\midrule",
        ]
        for r in tests:
            lines.append(
                " & ".join(
                    [
                        r["dataset"],
                        esc(r["comparison"]),
                        f4(r["delta"]),
                        f"[{f4(r['ci_lo'])}, {f4(r['ci_hi'])}]",
                        f4(r["p_boot"]),
                        f4(r["p_holm"]),
                        verdict(r),
                    ]
                )
                + r" \\"
            )
        lines += [
            r"\bottomrule",
            r"\end{tabular}",
            dev
            + r"Stage C: inner confirmation block, full catalogue, seeds 0--2. "
            + boot
            + r"Holm across all listed comparisons.}",
            r"\label{tab:phase8-paired}",
            r"\end{table}",
        ]
        t = table_dir / "phase8_stageC_paired.tex"
        t.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(t)
    # ---- official held-out test (FC and STD in separate tables; never compared) ----
    osum = rows("official/official_summary.csv")
    otests = rows("official/official_paired_tests.csv")
    for proto, cap in (
        ("FC", "full-catalogue MRR (every destination is a candidate; mid-rank ties)"),
        (
            "STD",
            "CRAFT reference protocol: 100 collision-checked random negatives (seed 2), identical for every method",
        ),
    ):
        sub = [r for r in osum if r["protocol"] == proto]
        if not sub:
            continue
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\begin{tabular}{llrrrr}",
            r"\toprule",
            r"Dataset & Method & Seeds & Test MRR & SD & Val.\ FC MRR \\",
            r"\midrule",
        ]
        for d in ("uci", "wikipedia", "mooc", "reddit"):
            drows = [r for r in sub if r["dataset"] == d]
            if not drows:
                continue
            for r in sorted(drows, key=lambda r: -float(r["mean_mrr"])):
                label = esc(r["method"]) + (
                    r" (exploratory)" if r["method"] in ("HKPR_RXM", "HKPR_R") else ""
                )
                lines.append(
                    " & ".join(
                        [
                            d,
                            label,
                            esc(r["n_seeds"]),
                            f4(r["mean_mrr"]),
                            f4(r["sd_mrr"]),
                            f4(r["mean_val_fc_mrr"]),
                        ]
                    )
                    + r" \\"
                )
            lines.append(r"\midrule")
        lines[-1] = r"\bottomrule"
        lines += [
            r"\end{tabular}",
            rf"\caption{{\textbf{{Primary evidence: official test, seeds 0--2 (preregistered).}} {cap}. Train on official train, checkpoint selected on official validation (FC), test scored once per run. Frozen configurations (FREEZE.json). LocalGlobal is deterministic: it has one run, so its SD is undefined (--). Mean $\pm$ SD over the listed seeds; SD describes seed spread, not a confidence interval.}}",
            rf"\label{{tab:phase8-official-{proto.lower()}}}",
            r"\end{table}",
        ]
        t = table_dir / f"phase8_official_{proto.lower()}.tex"
        t.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(t)
    if otests:
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\begin{tabular}{lllrrrrl}",
            r"\toprule",
            r"Dataset & Protocol & Comparison & $\Delta$MRR & 95\% CI & $p$ & $p_{\mathrm{Holm}}$ & Sig. \\",
            r"\midrule",
        ]
        for r in otests:
            lines.append(
                " & ".join(
                    [
                        r["dataset"],
                        r["protocol"],
                        esc(r["comparison"]),
                        f4(r["delta"]),
                        f"[{f4(r['ci_lo'])}, {f4(r['ci_hi'])}]",
                        f4(r["p_boot"]),
                        f4(r["p_holm"]),
                        verdict(r),
                    ]
                )
                + r" \\"
            )
        lines += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{\textbf{Primary evidence: official test, seeds 0--2 (preregistered).} $\Delta$MRR = HKPR $-$ baseline. "
            + boot
            + r"Holm within each dataset and protocol: FC is the primary family, STD the secondary family (PROTOCOL.md). LocalGlobal is deterministic; its single run is paired with the seed-averaged HKPR. FC and STD are separate protocols and are never compared with each other.}",
            r"\label{tab:phase8-official-paired}",
            r"\end{table}",
        ]
        t = table_dir / "phase8_official_paired.tex"
        t.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(t)
    # ---- robustness of the primary (seeds 0-2) comparisons ----
    rob = rows("official/robustness.csv")
    if rob:
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\begin{tabular}{lllrrrrcc}",
            r"\toprule",
            r"Dataset & Prot. & Comparison & $\Delta$MRR & CI$_{K=5}$ & CI$_{K=50}$ & LOSO range & Blocks $>0$ & Seeds $>0$ \\",
            r"\midrule",
        ]
        for r in rob:
            lines.append(
                " & ".join(
                    [
                        r["dataset"],
                        r["protocol"],
                        esc(r["comparison"]),
                        f4(r["delta"]),
                        f"[{f4(r['ci_lo_K5'])}, {f4(r['ci_hi_K5'])}]",
                        f"[{f4(r['ci_lo_K50'])}, {f4(r['ci_hi_K50'])}]",
                        f"[{f4(r['loso_delta_min'])}, {f4(r['loso_delta_max'])}]",
                        f"{r['time_blocks_positive_of_10']}/10",
                        esc(r["seeds_positive"]),
                    ]
                )
                + r" \\"
            )
        lines += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Sensitivity of the primary official comparisons (official test, seeds 0--2; not new hypotheses). CI$_{K}$: paired contiguous $K$-block bootstrap (2000 resamples; the preregistered analysis uses $K=10$). LOSO: $\Delta$ with one seed left out. Blocks $>0$: of 10 equal chronological test blocks. Seeds $>0$: per-seed MRR differences (LocalGlobal is deterministic; its single run is paired with each HKPR seed). Sensitivity checks, not new hypotheses; no multiplicity correction.}",
            r"\label{tab:phase8-robustness}",
            r"\end{table}",
        ]
        t = table_dir / "phase8_official_robustness.tex"
        t.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(t)
    # ---- exploratory development screens (all negative) ----
    scr = rows("exploratory_screens.csv")
    if scr:
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\begin{tabular}{llllrrrrc}",
            r"\toprule",
            r"Screen & Block & Dataset & Ref. & MRR & MRR$_{\mathrm{ref}}$ & $\Delta$ & Threshold & Met \\",
            r"\midrule",
        ]
        for r in scr:
            lines.append(
                " & ".join(
                    [
                        esc(r["candidate"]),
                        esc(r["block"]),
                        r["dataset"],
                        esc(r["reference"]),
                        f4(r["mrr_candidate"]),
                        f4(r["mrr_reference"]),
                        f4(r["delta"]),
                        f4(r["threshold"]),
                        "yes" if r["pass"] == "True" else "no",
                    ]
                )
                + r" \\"
            )
        lines += [
            r"\bottomrule",
            r"\end{tabular}",
            dev
            + r"Preregistered exploratory refinements (failed candidates). A refinement is promoted only if every dataset meets its criterion; none was promoted, and none received a formal official evaluation. Scratch CPU smoke runs of the official code path (HKPR\_R: UCI, seed 0, 1 epoch $\times$ 5 steps) computed test scores in memory that were neither printed nor retained (DEVIATIONS D9.4). LOP2 and HKPR\_R were chosen after official seed-0 test results had been seen (D9.7). HKPR\_RXM rows: seed 0, point estimates only.}",
            r"\label{tab:phase8-screens}",
            r"\end{table}",
        ]
        t = table_dir / "phase8_exploratory_screens.tex"
        t.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(t)
    # ---- five-seed extension (reported separately from the preregistered 3-seed evidence) ----
    s5 = rows("official/official_summary_s5.csv")
    t5 = [
        r
        for r in rows("official/official_paired_tests_s5.csv")
        if r["family"] in ("primary", "secondary")
    ]
    if s5 and t5:
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\scriptsize",
            r"\begin{tabular}{lllrrrrrl}",
            r"\toprule",
            r"Dataset & Prot. & Comparison & Seeds (A/B) & MRR$_{\mathrm{HKPR}}$ & $\Delta$MRR & 95\% CI & $p_{\mathrm{Holm}}$ & Sig. \\",
            r"\midrule",
        ]
        mean = {(r["dataset"], r["method"], r["protocol"]): r for r in s5}
        for r in t5:
            h = mean[(r["dataset"], "HKPR", r["protocol"])]
            lines.append(
                " & ".join(
                    [
                        r["dataset"],
                        r["protocol"],
                        esc(r["comparison"]),
                        f"{r['n_seeds_a']}/{r['n_seeds_b']}",
                        f4(h["mean_mrr"]),
                        f4(r["delta"]),
                        f"[{f4(r['ci_lo'])}, {f4(r['ci_hi'])}]",
                        f4(r["p_holm"]),
                        verdict(r),
                    ]
                )
                + r" \\"
            )
        lines += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{\textbf{Secondary five-seed robustness extension} (official test, seeds 0--4; same frozen configuration and protocol). Seeds 0--4 contain the three primary seeds, so this is not an independent replication; the preregistered primary evidence is Table~\ref{tab:phase8-official-paired}. Seeds (A/B): seed counts for HKPR and the baseline (LocalGlobal: one deterministic run). "
            + boot
            + r"Holm within each dataset and protocol.}",
            r"\label{tab:phase8-official-s5}",
            r"\end{table}",
        ]
        t = table_dir / "phase8_official_paired_s5.tex"
        t.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(t)
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--objective-replication",
        action="store_true",
        help="format only the A1/SADV16 campaign CSVs; leave Step 5 outputs untouched",
    )
    parser.add_argument(
        "--phase2-baselines",
        action="store_true",
        help="generate the protocol-separated matched baseline tables from saved result records",
    )
    parser.add_argument(
        "--phase2-baselines-csv",
        action="store_true",
        help="write phase-2 source CSVs only, before final table audit",
    )
    parser.add_argument(
        "--phase3-competitive",
        action="store_true",
        help="generate Phase 3 matched comparison tables and report from saved result records",
    )
    parser.add_argument(
        "--phase3-competitive-csv",
        action="store_true",
        help="generate Phase 3 audit CSVs without writing the final report tables",
    )
    parser.add_argument(
        "--phase4-external",
        action="store_true",
        help="generate paper-ready Phase 4 external baseline tables from the Phase 4 CSV outputs",
    )
    parser.add_argument(
        "--phase5-final",
        action="store_true",
        help="generate Phase 5 final tables from the audited Phase 5 result CSVs",
    )
    parser.add_argument(
        "--phase7-final",
        action="store_true",
        help="generate Phase 7 screening, attribution, efficiency, and separated baseline tables from result CSVs",
    )
    parser.add_argument(
        "--phase8",
        action="store_true",
        help="generate Phase 8 HKPR screen, confirmation and paired-test tables from results/phase8_hkpr CSVs",
    )
    parser.add_argument(
        "--phase8-manuscript",
        action="store_true",
        help="generate the IEEE Access manuscript tables for Phase 8 (results/phase8_hkpr/manuscript/tables)",
    )
    args = parser.parse_args()
    if args.phase8_manuscript:
        from phase8_manuscript_tables import main as phase8_manuscript_main

        for path in phase8_manuscript_main():
            print(path.relative_to(ROOT))
        return
    if args.objective_replication:
        objective_replication_tables()
        return
    if args.phase2_baselines or args.phase2_baselines_csv:
        from phase2_baseline_tables import main as phase2_baseline_main

        phase2_baseline_main(generate_markdown=args.phase2_baselines)
        return
    if args.phase3_competitive:
        from phase3_competitive_tables import main as phase3_competitive_main

        phase3_competitive_main()
        return
    if args.phase3_competitive_csv:
        from phase3_competitive_tables import main as phase3_competitive_main

        phase3_competitive_main(generate_report=False)
        return
    if args.phase4_external:
        for path in phase4_external_tables():
            print(path.relative_to(ROOT))
        return
    if args.phase5_final:
        for path in phase5_final_tables():
            print(path.relative_to(ROOT))
        return
    if args.phase7_final:
        for path in phase7_final_tables():
            print(path.relative_to(ROOT))
        return
    if args.phase8:
        for path in phase8_tables():
            print(path.relative_to(ROOT))
        return
    summ = json.loads((BASE / "summary.json").read_text())
    with open(BASE / "efficiency.csv", newline="") as fh:
        eff = list(csv.DictReader(fh))
    caption = (BASE / "efficiency_caption.md").read_text(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    written = []
    for stream, ss in summ["streams"].items():
        if not ss["budgets"]:
            continue
        for bud, s in ss["budgets"].items():
            f = OUT / f"step5_main_{stream}_{bud}.tex"
            f.write_text(main_table(stream, bud, s), encoding="utf-8")
            written.append(f)
        for name, fn in (("stats", stats_table), ("h2", h2_table)):
            f = OUT / f"step5_{name}_{stream}.tex"
            f.write_text(fn(stream, ss), encoding="utf-8")
            written.append(f)
        f = OUT / f"step5_efficiency_{stream}.tex"
        f.write_text(efficiency_table(stream, eff, caption), encoding="utf-8")
        written.append(f)
    cal = BASE / "calibration" / "selected.json"
    if cal.exists():
        f = OUT / "step5_calibration.tex"
        f.write_text(calibration_table(json.loads(cal.read_text())), encoding="utf-8")
        written.append(f)
    written += synthetic_tables()
    for f in written:
        print(f.relative_to(ROOT))


if __name__ == "__main__":
    main()

r"""IEEE Access manuscript tables for Phase 8 (HKPR), generated only from result files.

Called by ``python scripts/make_tables.py --phase8-manuscript`` (project rule: tables come
from make_tables.py).  Every number is read from ``results/phase8_hkpr`` CSV/JSON files and
only formatted here (four decimals; a minus sign is typeset as ``$-$``).  Nothing is typed in.

Inputs
------
* ``official/official_summary.csv``, ``official/official_paired_tests.csv``,
  ``official/official_paired_tests_s5.csv``, ``official/robustness.csv``,
  ``official/official_results.csv``, ``official/training_budgets.csv``,
  ``official/runs_confirm/*/metrics.json`` (split sizes and candidate counts).
* ``bucket_decomposition_official.csv`` (recency-bucket shares).
* ``stageC_ablation_tests.csv`` and ``exploratory_screens.csv`` (development data only).

Outputs (``results/phase8_hkpr/manuscript/tables/``)
---------------------------------------------------
``tab_datasets.tex``, ``tab_official_mrr.tex``, ``tab_official_paired.tex``,
``tab_ablation.tex``, ``tab_efficiency.tex``, ``tab_robustness.tex``,
``tab_block_sensitivity.tex``, ``tab_screens.tex``, ``tab_hyper.tex``, ``tab_audit.tex``,
``tab_buckets.tex``, ``tab_scales.tex`` and ``tab_keybias.tex`` (no appendix: all in the main text).

Significance rule (shared with FINAL_REPORT and the figures): a comparison is significant
iff the 95\% CI excludes 0 and $p_{\mathrm{Holm}} < 0.05$.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P8 = ROOT / "results" / "phase8_hkpr"
OUT = P8 / "manuscript" / "tables"

DATASETS = ("uci", "wikipedia", "mooc", "reddit")
DNAME = {"uci": "UCI", "wikipedia": "Wikipedia", "mooc": "MOOC", "reddit": "Reddit"}
BASELINES = ("CRAFT-R+A1", "PARAM_MATCHED", "TRACE", "LocalGlobal")
METHODS = ("HKPR", *BASELINES)


DISPLAY = {"PARAM_MATCHED": "LBC"}  # manuscript name: Larger Bilinear Control (artifact ID kept)
REV = P8 / "manuscript" / "revision"  # read-only analyses of scripts/phase8_revision_analysis.py
ROUNDING = " Differences are computed before rounding."


def esc(s: str) -> str:
    s = DISPLAY.get(s, s)
    return s.replace("_", r"\_").replace("%", r"\%")


def rev(name: str) -> list[dict[str, str]]:
    with (REV / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f4(x: str | float | None, d: int = 4) -> str:
    """Fixed decimals with a typeset minus; tiny non-zero values keep more digits."""
    if x in (None, "", "None", "nan"):
        return "--"
    v = float(x)
    if v == 0.0:
        return "0"
    if abs(v) < 0.5 * 10**-d:  # tiny non-zero value: scientific notation, never a false 0.0000
        mant, ex = f"{abs(v):.1e}".split("e")
        return rf"${'-' if v < 0 else ''}{mant}\times10^{{{int(ex)}}}$"
    s = f"{v:.{d}f}"
    return "$-$" + s[1:] if s.startswith("-") else s


def rows(name: str) -> list[dict[str, str]]:
    path = P8 / name
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def verdict(r: dict[str, str]) -> str:
    lo, hi, ph = float(r["ci_lo"]), float(r["ci_hi"]), float(r["p_holm"])
    if ph < 0.05 and lo > 0:
        return "higher"
    if ph < 0.05 and hi < 0:
        return "lower"
    return "n.s."


def ci(lo: str, hi: str) -> str:
    return f"[{f4(lo)}, {f4(hi)}]"


def write(name: str, lines: list[str]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
def tab_datasets() -> Path:
    """Split sizes and candidate counts (official runs) and test recency-bucket shares."""
    meta: dict[str, set[tuple[int, ...]]] = {}
    for f in sorted((P8 / "official" / "runs_confirm").glob("*/metrics.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        key = (
            int(d["fit_events"]),
            int(d["selection_events"]),
            int(d["confirmation_events"]),
            int(d["training_candidates"]),
            int(d["evaluation_candidates"]),
        )
        meta.setdefault(d["dataset"], set()).add(key)
    for ds, v in meta.items():
        if len(v) != 1:
            raise RuntimeError(f"split metadata differ across runs for {ds}: {v}")
    share: dict[tuple[str, str], tuple[float, int]] = {}
    for r in rows("bucket_decomposition_official.csv"):
        share[(r["dataset"], r["bucket"])] = (float(r["share"]), int(r["n"]))
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Datasets, official chronological splits and test-query composition (identical across the 84 official runs). Train: destinations of the training split; FC cat.: all destination IDs of the stream. Recency buckets: rank of the true destination among the destinations previously seen with the source (rank 0 is the most recent); new pair: destination seen before, but never with this source; cold: destination never seen before the query.}",
        r"\label{tab:datasets}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Events (70/15/15)} & \multicolumn{2}{c}{Destinations} & \multicolumn{5}{c}{Share of test queries by recency bucket} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-12}",
        r"Dataset & Events & Train & Val. & Test & Train & FC cat. & Rank 0 & Rank 1--4 & Rank $\geq$5 & New pair & Cold \\",
        r"\midrule",
    ]
    for ds in DATASETS:
        (tr, va, te, ctr, cev) = next(iter(meta[ds]))
        total = tr + va + te
        if share[(ds, "all")][1] != te:
            raise RuntimeError(f"bucket total {share[(ds, 'all')][1]} != test events {te} for {ds}")
        cells = [
            DNAME[ds],
            f"{total:,}",
            f"{tr:,}",
            f"{va:,}",
            f"{te:,}",
            f"{ctr:,}",
            f"{cev:,}",
        ]
        for b in ("rank0", "rank1_4", "rank5+", "unseen_known_dst", "cold"):
            s, n = share[(ds, b)]
            if s >= 0.001:
                cells.append(f"{100 * s:.1f}\\%")
            elif s >= 0.0001:
                cells.append(f"{100 * s:.2f}\\% ($n{{=}}{n}$)")
            else:  # never print a populated bucket as 0.00%
                cells.append(f"$<$0.01\\% ($n{{=}}{n}$)")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return write("tab_datasets.tex", lines)


def tab_official_mrr() -> Path:
    """Official test MRR: primary mean +- SD (seeds 0--2) and every individual run (seeds 0--4)."""
    summ = {
        (r["dataset"], r["method"], r["protocol"]): r for r in rows("official/official_summary.csv")
    }
    res = rows("official/official_results.csv")
    key = {"FC": "test_fc_mrr", "STD": "test_std_mrr"}
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Official test MRR. Primary: mean $\pm$ sample SD over seeds 0--2 (analysis specified before test access); s0--s4: individual runs, where s3 and s4 form the secondary extension. FC: full-catalogue ranking (primary protocol); STD: 100 shared sampled negatives (secondary protocol); the protocols are never compared with each other. LocalGlobal is deterministic (one run). Bold: highest primary mean per dataset and protocol, a descriptive maximum and not a significance result (Table~\ref{tab:paired}).}",
        r"\label{tab:mrr}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{llcrrrrrcrrrrr}",
        r"\toprule",
        r" & & \multicolumn{6}{c}{FC (primary protocol)} & \multicolumn{6}{c}{STD (secondary protocol)} \\",
        r"\cmidrule(lr){3-8}\cmidrule(lr){9-14}",
        r"Dataset & Method & Primary & s0 & s1 & s2 & s3 & s4 & Primary & s0 & s1 & s2 & s3 & s4 \\",
        r"\midrule",
    ]
    for d in DATASETS:
        best = {p: max(float(summ[(d, m, p)]["mean_mrr"]) for m in METHODS) for p in ("FC", "STD")}
        for i, m in enumerate(METHODS):
            by = {int(r["seed"]): r for r in res if r["dataset"] == d and r["method"] == m}
            cells = [DNAME[d] if i == 0 else "", esc(m)]
            for proto in ("FC", "STD"):
                r = summ[(d, m, proto)]
                n = 1 if m == "LocalGlobal" else 3
                if int(r["n_seeds"]) != n:
                    raise RuntimeError(f"unexpected seed count {r['n_seeds']} for {d} {m} {proto}")
                prim = [float(by[k][key[proto]]) for k in range(n)]
                if abs(statistics.mean(prim) - float(r["mean_mrr"])) > 1e-12:
                    raise RuntimeError(f"per-run values do not reproduce the summary: {d} {m}")
                val = f4(r["mean_mrr"])
                if float(r["mean_mrr"]) == best[proto]:
                    val = rf"\textbf{{{val}}}"
                sd = "" if m == "LocalGlobal" else rf" $\pm$ {f4(r['sd_mrr'])}"
                cells.append(val + sd)
                cells += [f4(by[k][key[proto]]) if k in by else "--" for k in range(5)]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return write("tab_official_mrr.tex", lines)


def tab_official_paired() -> Path:
    t = {
        (r["dataset"], r["protocol"], r["comparison"]): r
        for r in rows("official/official_paired_tests.csv")
    }
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Paired official test comparisons (primary analysis; seeds 0--2). $\Delta$MRR $=$ HKPR $-$ baseline on seed-averaged per-query reciprocal ranks, with the 10-block bootstrap CI and $p_{\mathrm{Holm}}$ within dataset and protocol (Section~\ref{sec:baselines}). Higher/lower: CI excludes 0 and $p_{\mathrm{Holm}}<0.05$; n.s. (not significant) is not evidence of equivalence."
        + ROUNDING
        + r"}",
        r"\label{tab:paired}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrcrlrcrl}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{FC (primary family)} & \multicolumn{4}{c}{STD (secondary family)} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        r"Dataset & Baseline & $\Delta$MRR & 95\% CI & $p_{\mathrm{Holm}}$ & Verdict & $\Delta$MRR & 95\% CI & $p_{\mathrm{Holm}}$ & Verdict \\",
        r"\midrule",
    ]
    for d in DATASETS:
        for i, b in enumerate(BASELINES):
            cells = [DNAME[d] if i == 0 else "", esc(b)]
            for proto in ("FC", "STD"):
                r = t[(d, proto, f"HKPR - {b}")]
                if (r["n_seeds_a"], r["n_seeds_b"]) != ("3", "1" if b == "LocalGlobal" else "3"):
                    raise RuntimeError(f"seed counts differ from the primary design: {r}")
                cells += [f4(r["delta"]), ci(r["ci_lo"], r["ci_hi"]), f4(r["p_holm"]), verdict(r)]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return write("tab_official_paired.tex", lines)


def tab_ablation() -> Path:
    """Development evidence: absolute MRR and paired differences of the Stage C and ablation families."""
    stage_c = {(r["dataset"], r["comparison"]): r for r in rows("stageC_paired_tests.csv")}
    abl = {(r["dataset"], r["comparison"]): r for r in rows("stageC_ablation_tests.csv")}
    absr = {(r["dataset"], r["method"]): r for r in rev("dev_ablation_absolute.csv")}
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Development evidence (\emph{development data only}: inner confirmation block carved from the official training prefix; full catalogue; seeds 0--2, mean $\pm$ sample SD; no official validation or test data). $\Delta$MRR $=$ HKPR $-$ row, with the paired block-bootstrap CI and $p_{\mathrm{Holm}}$ within its family (Fam.): C, the Stage C family of 12 comparisons; A, the ablation family of 6. NODECAY: uniform kernel; KERNEL\_ONLY: $\phi=0$, only $\kappa$ and the empty-history indicator. Gain kept $=(\mathrm{MRR}_{\mathrm{row}}-\mathrm{MRR}_{\CR})/(\mathrm{MRR}_{\mathrm{HKPR}}-\mathrm{MRR}_{\CR})$, descriptive and not a causal decomposition. Ablations were not run on Reddit."
        + ROUNDING
        + r"}",
        r"\label{tab:ablation}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llcrcrclr}",
        r"\toprule",
        r"Dataset & Model & MRR & $\Delta$MRR & 95\% CI & $p_{\mathrm{Holm}}$ & Fam. & Verdict & Gain kept \\",
        r"\midrule",
    ]
    order = ("HKPR", "CRAFT-R+A1", "PARAM_MATCHED", "TRACE", "HKPR_NODECAY", "HKPR_KERNEL_ONLY")
    short = {"HKPR_NODECAY": "NODECAY", "HKPR_KERNEL_ONLY": "KERNEL_ONLY"}
    for d in DATASETS:
        present = [m for m in order if (d, m) in absr]
        h = float(absr[(d, "HKPR")]["mean_mrr"])
        for i, m in enumerate(present):
            a = absr[(d, m)]
            if a["n_seeds"] != "3":
                raise RuntimeError(f"expected 3 development seeds for {d} {m}")
            cells = [
                DNAME[d] if i == 0 else "",
                esc(short.get(m, m)),
                f"{f4(a['mean_mrr'])} $\\pm$ {f4(a['sd_mrr'])}",
            ]
            comp = f"HKPR - {m}"
            t, fam = (
                (stage_c.get((d, comp)), "C") if (d, comp) in stage_c else (abl.get((d, comp)), "A")
            )
            if t is None:
                cells += ["--"] * 6
            else:
                if abs(float(t["delta"]) - (h - float(a["mean_mrr"]))) > 1e-9:
                    raise RuntimeError(f"paired delta disagrees with absolute means: {d} {m}")
                cells += [
                    f4(t["delta"]),
                    ci(t["ci_lo"], t["ci_hi"]),
                    f4(t["p_holm"]),
                    fam,
                    verdict(t),
                    f4(100 * float(a["share_of_HKPR_gain_retained"]), 1) + r"\%"
                    if fam == "A"
                    else "--",
                ]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return write("tab_ablation.tex", lines)


def tab_efficiency() -> Path:
    res = rows("official/official_results.csv")
    bud = {(r["dataset"], r["method"]): r for r in rows("official/training_budgets.csv")}
    cost = {(r["dataset"], r["method"]): r for r in rev("cost.csv")}
    neural = ("CRAFT-R+A1", "PARAM_MATCHED", "HKPR")
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Added parameters and recorded cost of the official neural runs (seeds 0--4, mean $\pm$ sample SD; one RTX 3070). Time: gradient-training loop only. Budgets differ and every run stopped by patience, so totals mix per-epoch cost and epoch count. Peak GPU: maximum allocated memory (identical over seeds). Test ms/q: recorded test-scoring wall time per query (batch 200, all candidates), not a controlled latency benchmark.}",
        r"\label{tab:efficiency}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{llrcrrrrr}",
        r"\toprule",
        r"Dataset & Method & Added & Pat./max & Epochs & Time (s) & s/epoch & Peak GPU (MiB) & Test ms/q \\",
        r"\midrule",
    ]
    for d in DATASETS:
        base_params = {
            int(r["parameters"]) for r in res if r["dataset"] == d and r["method"] == "CRAFT-R+A1"
        }
        if len(base_params) != 1:
            raise RuntimeError(f"CRAFT-R+A1 parameter count varies on {d}")
        (bp,) = base_params
        for i, m in enumerate(neural):
            rs = [r for r in res if r["dataset"] == d and r["method"] == m]
            if len(rs) != 5:
                raise RuntimeError(f"expected 5 seeds for {d} {m}, found {len(rs)}")
            added = {int(r["parameters"]) - bp for r in rs}
            if len(added) != 1:
                raise RuntimeError(f"added parameters vary on {d} {m}")
            ep = [float(r["epochs"]) for r in rs]
            ts = [float(r["train_seconds"]) for r in rs]
            spe = [t / e for t, e in zip(ts, ep, strict=True)]
            b = bud[(d, m)]
            c = cost[(d, m)]
            vram = {float(r["peak_vram_mib"]) for r in rs}
            if {float(c["peak_vram_mib_mean"])} != vram:
                raise RuntimeError(f"peak VRAM differs across seeds or from cost.csv for {d} {m}")
            lines.append(
                " & ".join(
                    [
                        DNAME[d] if i == 0 else "",
                        esc(m),
                        f"{next(iter(added)):,}",
                        f"{b['patience']}/{b['max_epochs']}",
                        f"{statistics.mean(ep):.1f} $\\pm$ {statistics.stdev(ep):.1f}",
                        f"{statistics.mean(ts):.0f} $\\pm$ {statistics.stdev(ts):.0f}",
                        f"{statistics.mean(spe):.1f} $\\pm$ {statistics.stdev(spe):.1f}",
                        f"{next(iter(vram)):.1f}",
                        f"{float(c['test_ms_per_query_mean']):.3f} $\\pm$ {float(c['test_ms_per_query_sd']):.3f}",
                    ]
                )
                + r" \\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return write("tab_efficiency.tex", lines)


def tab_robustness() -> Path:
    t3 = {
        (r["dataset"], r["protocol"], r["comparison"]): r
        for r in rows("official/official_paired_tests.csv")
    }
    t5 = {
        (r["dataset"], r["protocol"], r["comparison"]): r
        for r in rows("official/official_paired_tests_s5.csv")
        if r["family"] in ("primary", "secondary")
    }
    rob = {
        (r["dataset"], r["protocol"], r["comparison"]): r for r in rows("official/robustness.csv")
    }
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Consistency over seeds and test time. Left: secondary five-seed extension (seeds 0--4, which contain the primary seeds; not an independent replication). Right, primary analysis: test blocks (of 10) and seeds (of 3) in which HKPR is ahead, and the leave-one-seed-out (LOSO) range of $\Delta$MRR. $^{\dagger}$: verdict changed."
        + ROUNDING
        + r"}",
        r"\label{tab:robust}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lllrcrllccc}",
        r"\toprule",
        r" & & & \multicolumn{5}{c}{Five-seed extension (secondary)} & \multicolumn{3}{c}{Primary three-seed analysis} \\",
        r"\cmidrule(lr){4-8}\cmidrule(lr){9-11}",
        r"Dataset & Prot. & Baseline & $\Delta$MRR & 95\% CI & $p_{\mathrm{Holm}}$ & 5-seed & 3-seed & Blocks $>0$ & Seeds $>0$ & LOSO range \\",
        r"\midrule",
    ]
    for d in DATASETS:
        first = True
        for proto in ("FC", "STD"):
            for b in BASELINES:
                k = (d, proto, f"HKPR - {b}")
                r5, r3, rb = t5[k], t3[k], rob[k]
                v5, v3 = verdict(r5), verdict(r3)
                mark = r"$^{\dagger}$" if v5 != v3 else ""
                lines.append(
                    " & ".join(
                        [
                            DNAME[d] if first else "",
                            proto,
                            esc(b),
                            f4(r5["delta"]),
                            ci(r5["ci_lo"], r5["ci_hi"]),
                            f4(r5["p_holm"]),
                            v5 + mark,
                            v3,
                            f"{rb['time_blocks_positive_of_10']}/10",
                            esc(rb["seeds_positive"]),
                            ci(rb["loso_delta_min"], rb["loso_delta_max"]),
                        ]
                    )
                    + r" \\"
                )
                first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return write("tab_robustness.tex", lines)


def tab_block_sensitivity() -> Path:
    """CI sign per bootstrap block count K and Holm verdicts per K and under a global family."""
    rob = rows("official/robustness.csv")
    hs = rev("holm_sensitivity.csv")
    sym = {1: "{+}", 0: "0", -1: "{-}"}  # ordinary atoms: equal spacing in math mode

    def holm_v(analysis: str, d: str, proto: str, comp: str) -> tuple[str, bool]:
        (r,) = [
            x
            for x in hs
            if x["analysis"] == analysis
            and x["dataset"] == d
            and x["protocol"] == proto
            and x["comparison"] == comp
        ]
        changed = r["verdict"] != r["primary_verdict"]
        return sym[int(r["verdict"])] + (r"^{\dagger}" if changed else ""), changed

    analyses = [f"K={k}, Holm within dataset x protocol" for k in (5, 10, 20, 50)]
    analyses.append("K=10, global Holm over 16 comparisons")
    if set(analyses) != {r["analysis"] for r in hs}:
        raise RuntimeError("holm_sensitivity.csv analyses differ from the expected five")
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Sensitivity of the primary official comparisons (seeds 0--2) to the number of bootstrap blocks $K$ (primary: $K=10$) and to the Holm family. CI$_K$: 95\% percentile CI of $\Delta$MRR (the point estimates are those of Table~\ref{tab:paired}). Stable: CI sign identical for all $K$. Verdicts: $+$ higher, 0 n.s., $-$ lower, with Holm within dataset and protocol for $K=5,10,20,50$ (in this order), and with one global Holm family over the 16 comparisons of a protocol ($K=10$); $^{\dagger}$: differs from the primary verdict. Sensitivity checks, not new hypotheses."
        + ROUNDING
        + r"}",
        r"\label{tab:ksens}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.3pt}",
        r"\begin{tabular}{lllccccccc}",
        r"\toprule",
        r" & & & \multicolumn{4}{c}{95\% CI by block count} & & \multicolumn{2}{c}{Verdicts} \\",
        r"\cmidrule(lr){4-7}\cmidrule(lr){9-10}",
        r"Dataset & Prot. & Baseline & CI$_{K=5}$ & CI$_{K=10}$ & CI$_{K=20}$ & CI$_{K=50}$ & Stable & Per $K$ & Global \\",
        r"\midrule",
    ]
    for d in DATASETS:
        first = True
        for proto in ("FC", "STD"):
            for b in BASELINES:
                comp = f"HKPR - {b}"
                r = next(
                    x
                    for x in rob
                    if x["dataset"] == d and x["protocol"] == proto and x["comparison"] == comp
                )
                vs = [holm_v(a, d, proto, comp)[0] for a in analyses]
                lines.append(
                    " & ".join(
                        [
                            DNAME[d] if first else "",
                            proto,
                            esc(b),
                            *[ci(r[f"ci_lo_K{k}"], r[f"ci_hi_K{k}"]) for k in (5, 10, 20, 50)],
                            "yes" if r["sign_stable_over_K"] == "True" else "no",
                            "$" + r"\;".join(vs[:4]) + "$",
                            "$" + vs[4] + "$",
                        ]
                    )
                    + r" \\"
                )
                first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return write("tab_block_sensitivity.tex", lines)


def tab_screens() -> Path:
    """Failed exploratory refinements with their exact promotion rules (development data only)."""
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Failed exploratory refinements (\emph{development data only}; none promoted; Reddit not screened). Each rule was written in an internal, non-public specification before the candidate was run. HKPR\_ID: replace HKPR only if $\Delta\geq0.003$ on at least two datasets, none below $-0.003$, and the selection gates still pass. HKPR\_RXM: all three point-estimate thresholds; HKPR\_RXM\_FIXED is a control that was not eligible for promotion (its would-be result is in parentheses), and LocalGlobal is a reference. LOP2: all three thresholds on the three-seed mean, and on UCI and Wikipedia also a CI lower bound $>0$. HKPR\_R: all three stage-1 point estimates (CIs computed but not gating). LOP2 and HKPR\_R were chosen after the official seed-0 test results had been seen; one HKPR\_R smoke test of the official code path scored the test split in memory, and its scores were neither printed nor kept."
        + ROUNDING
        + r"}",
        r"\label{tab:screens}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lllcrrrcrc}",
        r"\toprule",
        r"Candidate & Block & Dataset & Reference & MRR & MRR$_{\mathrm{ref}}$ & $\Delta$ & 95\% CI & Threshold & Met \\",
        r"\midrule",
    ]
    block = {
        "inner selection, seed 0": "inner sel., s0",
        "inner confirmation, seeds 0-2": "inner conf., s0--2",
        "inner confirmation, seed 0": "inner conf., s0",
    }

    def row(cand: str, blk: str, d: str, ref: str, a, b, delta, cil, thr, met: str) -> None:
        lines.append(
            " & ".join([cand, blk, DNAME[d], ref, f4(a), f4(b), f4(delta), cil, thr, met]) + r" \\"
        )

    # HKPR_ID (DEVIATIONS.md D1): the single refinement allowed after Stage S, screened on the inner
    # validation-A block, seed 0; numbers from refinement_decision.json and stageS_results.csv
    dec = json.loads((P8 / "refinement_decision.json").read_text(encoding="utf-8"))
    stage_s = {(r["dataset"], r["method"]): r for r in rows("stageS_results.csv")}
    for d in ("uci", "wikipedia", "mooc"):
        a, b = float(stage_s[(d, "HKPR_ID")]["mrr"]), float(stage_s[(d, "HKPR")]["mrr"])
        delta = float(dec["delta_HKPR_ID_minus_HKPR"][d])
        if abs((a - b) - delta) > 1e-12:
            raise RuntimeError(f"HKPR_ID delta mismatch on {d}")
        row(
            "HKPR\\_ID",
            "inner sel., s0",
            d,
            "HKPR",
            a,
            b,
            delta,
            "--",
            f4(0.003),
            "yes" if delta >= 0.003 else "no",
        )
    lines.append(r"\midrule")
    scr = rows("exploratory_screens.csv")
    rxm = json.loads((P8 / "rxm_decision.json").read_text(encoding="utf-8"))
    for d in ("uci", "wikipedia", "mooc"):
        pd = rxm["per_dataset"][d]
        (r,) = [x for x in scr if x["candidate"] == "HKPR_RXM" and x["dataset"] == d]
        if (
            abs(float(r["delta"]) - pd["delta_RXM"]) > 1e-12
            or float(r["threshold"]) != pd["threshold"]
        ):
            raise RuntimeError(f"exploratory_screens.csv disagrees with rxm_decision.json on {d}")
        thr = pd["threshold"]
        row(
            "HKPR\\_RXM",
            block[r["block"]],
            d,
            "HKPR",
            pd["HKPR_RXM"],
            pd["HKPR"],
            pd["delta_RXM"],
            "--",
            f4(thr),
            "yes" if pd["delta_RXM"] >= thr else "no",
        )
        row(
            "HKPR\\_RXM\\_FIXED",
            block[r["block"]],
            d,
            "HKPR",
            pd["HKPR_RXM_FIXED"],
            pd["HKPR"],
            pd["delta_FIXED"],
            "--",
            f4(thr),
            "(yes)" if pd["delta_FIXED"] >= thr else "(no)",
        )
        row(
            "LocalGlobal",
            block[r["block"]],
            d,
            "HKPR",
            pd["LocalGlobal"],
            pd["HKPR"],
            pd["LocalGlobal"] - pd["HKPR"],
            "--",
            "--",
            "--",
        )
    for cand in ("LOP2", "HKPR_R"):
        lines.append(r"\midrule")
        for r in [x for x in scr if x["candidate"] == cand]:
            if (float(r["delta"]) >= float(r["threshold"])) != (r["pass"] == "True"):
                raise RuntimeError(f"pass flag disagrees with the point estimate: {r}")
            row(
                esc(cand),
                block[r["block"]],
                r["dataset"],
                esc(r["reference"]),
                r["mrr_candidate"],
                r["mrr_reference"],
                r["delta"],
                ci(r["ci_lo"], r["ci_hi"]) if r["ci_lo"] else "--",
                f4(r["threshold"]),
                "yes" if r["pass"] == "True" else "no",
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return write("tab_screens.tex", lines)


def tab_hyper() -> Path:
    """Shared training configuration, read from the CRAFT flags, CRAFT defaults and run records."""
    import re
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from craft_baseline_config import _CRAFT_BASE  # the flags every CRAFT-R run used

    flags = dict(zip(_CRAFT_BASE[::2], _CRAFT_BASE[1::2], strict=False))
    flag = {k: v for k, v in flags.items() if not v.startswith("--")}
    src = (Path(r"D:\R\CRAFT\utils\load_configs.py")).read_text(encoding="utf-8")

    def default(name: str) -> str:
        m = re.search(rf"'--{name}', type=\w+, default=([^,]+),", src)
        if not m:
            raise RuntimeError(f"default of --{name} not found")
        return m.group(1).strip("'")

    cfg = (P8 / "official" / "runs_confirm" / "897c1d700a58" / "config.yaml").read_text(
        encoding="utf-8"
    )
    meta = json.loads(
        (P8 / "official" / "runs_confirm" / "897c1d700a58" / "metrics.json").read_text(
            encoding="utf-8"
        )
    )
    hm = meta["phase7"]["hkpr_meta"]
    bud = rows("official/training_budgets.csv")
    pat = {
        m: sorted({r["patience"] for r in bud if r["method"] == m})
        for m in ("CRAFT-R+A1", "HKPR", "PARAM_MATCHED")
    }
    mind = sorted({r["min_delta"] for r in bud})
    caps = sorted({(r["method"], r["dataset"], r["max_epochs"]) for r in bud})
    cr_caps = ", ".join(f"{DNAME[d]} {e}" for m, d, e in caps if m == "CRAFT-R+A1")
    other = sorted({e for m, _, e in caps if m != "CRAFT-R+A1"})
    if "batch_size: 200" not in cfg or "num_neighbors: 30" not in cfg:
        raise RuntimeError("run config disagrees with the CRAFT flags")
    items = [
        (
            "Backbone",
            f"CRAFT-R, {flags['--num_layers']} cross-attention layers, {hm['n_heads']} heads of width {hm['head_dim']}, embedding {flags['--embedding_size']}, positional embedding, history length $L={flags['--num_neighbors']}$ (most recent)",
        ),
        (
            "Scorer",
            f"input 192 (cross-attention output, time-interval and repeat-count encodings), {flags['--num_output_layer']}-layer MLP 192--192--1 with PReLU",
        ),
        (
            "Dropout",
            f"hidden {flag['--hidden_dropout']}, attention {flag['--attn_dropout_prob']}, embedding {flag['--emb_dropout_prob']}",
        ),
        (
            "Optimizer",
            f"{default('optimizer')}, learning rate {default('learning_rate')}, weight decay {default('weight_decay')} (CRAFT defaults; HKPR and LBC parameters in the same group)",
        ),
        ("Batch / order", f"{flags['--batch_size']} training events per batch, shuffled batches"),
        (
            "Objective",
            "listwise cross-entropy over the training destinations $\\mathcal{C}_{\\mathrm{tr}}$ (configuration A1) for all neural models",
        ),
        (
            "Selection",
            f"checkpoint with the highest full-catalogue validation MRR; an epoch counts as an improvement if it exceeds the best by at least {mind[0]}",
        ),
        (
            "Stopping",
            f"patience {pat['CRAFT-R+A1'][0]} for CRAFT-R+A1 (max.\\ epochs {cr_caps}); patience {pat['HKPR'][0]} for HKPR and LBC (max.\\ {other[0]}); all 60 neural runs stopped by patience",
        ),
        (
            "HKPR",
            f"$J=3$ scales initialized at $(1,10,100)\\times$ the median positive gap between distinct training timestamps; $\\kappa$ floor ${int(meta['phase7']['kappa_floor'])}$; adapter $192\\times{hm['feature_dim']}$, zero-initialized",
        ),
        ("Seeds", "0--2 primary, 3--4 secondary extension; one RTX 3070 (8 GB)"),
    ]
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Training configuration shared by the neural models, read from the CRAFT command-line flags and defaults and from the official run records. No setting was tuned on official validation or test data.}",
        r"\label{tab:hyper}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lp{0.74\columnwidth}@{}}",
        r"\toprule",
        r"Item & Setting \\",
        r"\midrule",
    ]
    lines += [f"{k} & {v} \\\\" for k, v in items]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return write("tab_hyper.tex", lines)


def tab_catalogue() -> Path:
    """Catalogue taxonomy, STD sampler audit, ties and history statistics (official test)."""
    neg = {r["dataset"]: r for r in rev("std_negatives_audit.csv")}
    ties = {r["dataset"]: r for r in rev("split_and_ties.csv")}
    hist = {r["dataset"]: r for r in rev("history_stats.csv")}
    cross = rev("cold_crosstab.csv")
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Read-only audit of the official test inputs. Train-unseen: destination IDs never seen in the training split, with the test queries whose true destination is train-unseen split by query category (cold: destination never observed before the query). STD: distinct negatives per query (drawn with replacement on MOOC) and positives among them. Tied ev.: events sharing a timestamp; Dup.: repeated $(u,v,t)$ events. History: test queries with an empty history and with a full window ($|\mathcal{V}|=30$).}",
        r"\label{tab:audit}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{lrrrrrcrrrrr}",
        r"\toprule",
        r" & \multicolumn{5}{c}{Catalogue (test queries)} & \multicolumn{2}{c}{STD negatives} & \multicolumn{2}{c}{Stream} & \multicolumn{2}{c}{History} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}",
        r"Dataset & FC cat. & Train-unseen & Repeat & New pair & Cold & Unique/row & Pos.\ in & Tied ev. & Dup. & Empty & $|\mathcal{V}|=30$ \\",
        r"\midrule",
    ]
    for d in DATASETS:
        n, t, h = neg[d], ties[d], hist[d]
        c = {
            r["query_category"]: int(r["n"])
            for r in cross
            if r["dataset"] == d and r["destination_unseen_in_training"] == "True"
        }
        uniq = (
            n["unique_per_row_mean"]
            if n["unique_per_row_min"] == n["unique_per_row_max"]
            else f"{n['unique_per_row_min']}--{n['unique_per_row_max']} (mean {n['unique_per_row_mean']})"
        )
        lines.append(
            " & ".join(
                [
                    DNAME[d],
                    f"{int(n['catalogue_size']):,}",
                    f"{int(next(r['train_unseen_destination_ids'] for r in cross if r['dataset'] == d)):,}",
                    f"{c['repeat_pair']:,}",
                    f"{c['new_pair_known_dst']:,}",
                    f"{c['query_cold']:,}",
                    uniq.replace(".0", "")
                    if n["unique_per_row_min"] == n["unique_per_row_max"]
                    else uniq,
                    n["positive_in_negatives"],
                    f"{int(t['events_in_tied_groups']):,}",
                    t["duplicate_src_dst_t_events"],
                    f"{100 * float(h['empty_history_share']):.2f}\\%",
                    f"{100 * float(h['full_window_share']):.1f}\\%",
                ]
            )
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return write("tab_audit.tex", lines)


def tab_buckets() -> Path:
    """Exact bucket counts and signed weighted contributions (official FC, seeds 0--2)."""
    bk = rev("bucket_contrib.csv")
    names = {
        "rank0": "Rank 0",
        "rank1_4": "Rank 1--4",
        "rank5+": "Rank $\\geq$5",
        "unseen_known_dst": "New pair",
        "cold": "Cold",
        "all": "All",
    }
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Official FC MRR by recency bucket (seeds 0--2; LocalGlobal one run) with exact counts and signed contributions $(n_b/N)(\mathrm{MRR}_{\mathrm{HKPR},b}-\mathrm{MRR}_{\mathrm{baseline},b})$, which sum to the overall $\Delta$MRR. Descriptive; no bucket-level test was specified."
        + ROUNDING
        + r"}",
        r"\label{tab:buckets}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{llrrrrrrrrrr}",
        r"\toprule",
        r" & & & \multicolumn{5}{c}{MRR} & \multicolumn{4}{c}{Contribution of HKPR $-$ baseline} \\",
        r"\cmidrule(lr){4-8}\cmidrule(lr){9-12}",
        r"Dataset & Bucket & $n$ & HKPR & CRAFT-R+A1 & LBC & TRACE & LocalGlobal & CRAFT-R+A1 & LBC & TRACE & LocalGlobal \\",
        r"\midrule",
    ]
    for d in DATASETS:
        sub = {r["bucket"]: r for r in bk if r["dataset"] == d}
        parts = [b for b in ("rank0", "rank1_4", "rank5+", "unseen_known_dst", "cold") if b in sub]
        for b in BASELINES:
            tot = sum(float(sub[x][f"contrib_vs_{b}"]) for x in parts)
            if abs(tot - float(sub["all"][f"contrib_vs_{b}"])) > 1e-9:
                raise RuntimeError(f"bucket contributions do not sum to the total on {d} {b}")
        for i, bname in enumerate([*parts, "all"]):
            r = sub[bname]
            lines.append(
                " & ".join(
                    [DNAME[d] if i == 0 else "", names[bname], f"{int(r['n']):,}"]
                    + [f4(r[f"mrr_{m}"]) for m in METHODS]
                    + [f4(r[f"contrib_vs_{b}"]) for b in BASELINES]
                )
                + r" \\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return write("tab_buckets.tex", lines)


def tab_scales() -> Path:
    """Learned time scales of the official HKPR runs, effective kernel sizes and clipping shares."""
    sc = rev("learned_scales_official.csv")
    hist = {r["dataset"]: r for r in rev("history_stats.csv")}
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Time scales of the 20 official HKPR runs (seeds 0--4), read from the checkpoints. $\bar g$: median positive gap between distinct training timestamps (s); initialization $(1,10,100)\,\bar g$. Learned $\theta_j/\bar g$: min--max over seeds. Effective kernel size $1/\sum_m\pi_{j,m}^2$ and clipped share ($\kappa_j^{\mathrm{raw}}<-20$) over non-empty test histories, means over seeds. Fitted parameters, not physical time constants.}",
        r"\label{tab:scales}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrcccrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Learned $\theta_j/\bar g$ (min--max)} & \multicolumn{3}{c}{Effective kernel size} & \multicolumn{3}{c}{Clipped share} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        r"Dataset & $\bar g$ (s) & $j=1$ & $j=2$ & $j=3$ & $j=1$ & $j=2$ & $j=3$ & $j=1$ & $j=2$ & $j=3$ \\",
        r"\midrule",
    ]
    for d in DATASETS:
        rs = [r for r in sc if r["dataset"] == d]
        if len(rs) != 5:
            raise RuntimeError(f"expected 5 HKPR checkpoints for {d}")
        gap = {r["median_gap_seconds"] for r in rs}
        if len(gap) != 1:
            raise RuntimeError(f"median gap differs across seeds on {d}")
        cells = [DNAME[d], f"{float(next(iter(gap))):.3g}"]
        for j in (1, 2, 3):
            v = [float(r[f"theta{j}_gaps"]) for r in rs]
            cells.append(f"{min(v):.3g}--{max(v):.3g}")
        h = hist[d]
        cells += [f"{float(h[f'eff_kernel_size_theta{j}_mean']):.2f}" for j in (1, 2, 3)]
        cells += [f"{100 * float(h[f'clip_share_theta{j}_mean']):.1f}\\%" for j in (1, 2, 3)]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return write("tab_scales.tex", lines)


def tab_keybias() -> Path:
    """Key-projection biases of the official checkpoints (all initialized at zero)."""
    kb = rev("key_bias.csv")
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Largest absolute key bias $\max_i|(b_K^{(\ell)})_i|$ in the official checkpoints (min--max over seeds 0--4; all initialized at 0). In \CR\ and LBC, $b_K$ enters only the attention logits, where its gradient is zero (Proposition~\ref{prop:gauge}); in HKPR it also enters $\phi$.}",
        r"\label{tab:keybias}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\begin{tabular}{@{}llcc@{}}",
        r"\toprule",
        r"Dataset & Method & Layer 1 & Layer 2 \\",
        r"\midrule",
    ]
    for d in DATASETS:
        for i, m in enumerate(("CRAFT-R+A1", "PARAM_MATCHED", "HKPR")):
            rs = [r for r in kb if r["dataset"] == d and r["method"] == m]
            if len(rs) != 5:
                raise RuntimeError(f"expected 5 checkpoints for {d} {m}")
            cells = [DNAME[d] if i == 0 else "", esc(m)]
            for layer in (1, 2):
                v = [float(r[f"layer{layer}_max_abs_bK"]) for r in rs]
                cells.append(f"{sci(min(v))}--{sci(max(v))}")
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return write("tab_keybias.tex", lines)


def sci(v: float) -> str:
    mant, ex = f"{v:.1e}".split("e")
    return rf"${mant}{{\times}}10^{{{int(ex)}}}$"


def main() -> list[Path]:
    return [
        tab_datasets(),
        tab_official_mrr(),
        tab_official_paired(),
        tab_ablation(),
        tab_efficiency(),
        tab_robustness(),
        tab_block_sensitivity(),
        tab_screens(),
        tab_hyper(),
        tab_catalogue(),
        tab_buckets(),
        tab_scales(),
        tab_keybias(),
    ]


if __name__ == "__main__":
    for p in main():
        print(p.relative_to(ROOT))

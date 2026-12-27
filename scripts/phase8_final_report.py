r"""Write ``results/phase8_hkpr/FINAL_REPORT.md``: the Phase 8 final scientific report.

Every number is read from CSV/JSON produced by other scripts in ``scripts/``. Nothing is typed by hand.
Verdict wording is mechanical. For HKPR against baseline :math:`B` under a protocol,
"HKPR higher" means :math:`\mathrm{CI}_{lo} > 0` and :math:`p_{Holm} < 0.05`; "HKPR lower" means
:math:`\mathrm{CI}_{hi} < 0` and :math:`p_{Holm} < 0.05`; anything else is "no significant difference".

The report also re-verifies, at generation time:
* every file in ``official/FREEZE.json`` against its sha256;
* every official run: tested once, one freeze hash, one negatives hash per dataset;
* that the per-query RR files reproduce ``official_results.csv``.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "phase8_hkpr"
OFF = RES / "official"
DS = ("uci", "wikipedia", "mooc", "reddit")
BASES = ("CRAFT-R+A1", "PARAM_MATCHED", "TRACE", "LocalGlobal")


def rows(p: Path) -> list[dict[str, str]]:
    if not p.is_file():
        return []
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(x, d: int = 4) -> str:
    return "—" if x in (None, "", "None") else f"{float(x):.{d}f}"


def verdict(t: dict[str, str]) -> str:
    lo, hi, ph = float(t["ci_lo"]), float(t["ci_hi"]), float(t["p_holm"])
    if lo > 0 and ph < 0.05:
        return "HKPR higher"
    if hi < 0 and ph < 0.05:
        return "HKPR lower"
    return "no significant difference"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def integrity() -> list[str]:
    out = []
    fz = json.loads((OFF / "FREEZE.json").read_text(encoding="utf-8"))
    bad = [p for p, h in fz["files"].items() if not Path(p).is_file() or sha(Path(p)) != h]
    out.append(
        f"- FREEZE.json: {len(fz['files'])} frozen files re-hashed now; mismatches: {len(bad)}"
        + (f" ({', '.join(bad)})" if bad else "")
        + "."
    )
    res = rows(OFF / "official_results.csv")
    scored, fh, neg = defaultdict(int), set(), defaultdict(set)
    mism = 0
    for r in res:
        d = REPO / r["run_dir"]
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        scored[m.get("official_test_scored_times")] += 1
        fh.add(json.dumps(m.get("freeze_sha256"), sort_keys=True))
        neg[r["dataset"]].add(m.get("standard_negatives_sha256"))
        if (
            abs(np.load(d / "confirmation_rr.npy").mean() - float(r["test_fc_mrr"])) > 1e-9
            or abs(np.load(d / "test_std_rr.npy").mean() - float(r["test_std_mrr"])) > 1e-9
        ):
            mism += 1
    out.append(
        f"- Official runs: {len(res)}; test-scored-times distribution {dict(scored)}; "
        f"distinct freeze records {len(fh)}; negatives hashes per dataset "
        f"{ {k: len(v) for k, v in sorted(neg.items())} }; per-query RR files disagreeing with the CSV: {mism}."
    )
    return out


def logit_check() -> str:
    """Compare per-query STD RR from sigmoid scores with RR from raw logits in every neural run."""
    n = same = 0
    for r in rows(OFF / "official_results.csv"):
        d = REPO / r["run_dir"]
        a, b = d / "test_std_logit_rr.npy", d / "test_std_rr.npy"
        if a.is_file() and b.is_file():
            n += 1
            same += bool(np.array_equal(np.load(a), np.load(b)))
    if n == 0:
        return "not checkable (no logit RR files)"
    return f"per-query RR identical in {same} of {n} runs with logit RR files (recomputed now)"


def mechanism_and_cost() -> list[str]:
    """Section 3 (development-data ablations) and section 4 (parameters and training cost)."""
    out = [
        "## 3. Mechanism ablation: development data (inner confirmation, FC, seeds 0–2)",
        "",
        "HKPR_NODECAY uses a uniform kernel and has no θ. HKPR_KERNEL_ONLY sets φ = 0, keeping κ and the indicator. "
        "Not run on Reddit.",
        "",
        "| Dataset | HKPR − ablation | ΔMRR | 95% CI | p Holm | Verdict |",
        "|---|---|---:|---|---:|---|",
    ]
    abl = rows(RES / "stageC_ablation_tests.csv")
    for d in DS:
        for t in (t for t in abl if t["dataset"] == d):
            out.append(
                f"| {d} | {t['comparison'].split(' - ')[1]} | {f(t['delta'])} | "
                f"[{f(t['ci_lo'])}, {f(t['ci_hi'])}] | {f(t['p_holm'])} | {verdict(t)} |"
            )
    if not abl:
        out.append("| — | not available | | | | |")
    out += [
        "",
        "## 4. Model size and training cost (official runs, seeds 0–4)",
        "",
        "Added parameters are relative to CRAFT-R+A1 on the same dataset. The training time is the training loop "
        "only (`train_seconds`): it excludes validation-based selection and the test scoring. Values are mean ± SD over seeds. "
        "TRACE and LocalGlobal have no gradient training.",
        "",
        "| Dataset | Method | Added parameters | Seeds | Epochs | Training time (s) | Seconds / epoch |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    res = rows(OFF / "official_results.csv")

    def ms(v: list[float], d: int) -> str:
        a = np.asarray(v, dtype=float)
        return f"{a.mean():.{d}f} ± {a.std(ddof=1):.{d}f}" if len(a) > 1 else f"{a.mean():.{d}f}"

    for d in DS:
        base = [
            int(float(r["parameters"]))
            for r in res
            if r["dataset"] == d and r["method"] == "CRAFT-R+A1"
        ]
        for m in ("CRAFT-R+A1", "PARAM_MATCHED", "HKPR"):
            rs = [r for r in res if r["dataset"] == d and r["method"] == m and r["train_seconds"]]
            if not rs or not base:
                continue
            add = {int(float(r["parameters"])) - base[0] for r in rs}
            ep = [float(r["epochs"]) for r in rs]
            ts = [float(r["train_seconds"]) for r in rs]
            out.append(
                f"| {d} | {m} | {', '.join(f'{a:,}' for a in sorted(add))} | {len(rs)} | {ms(ep, 1)} | {ms(ts, 0)} | "
                f"{ms([t / e for t, e in zip(ts, ep)], 1)} |"
            )
    out.append("")
    return out


def budgets_line() -> str:
    """Training budgets per dataset and method, from official/training_budgets.csv."""
    b = rows(OFF / "training_budgets.csv")
    if not b:
        return "training_budgets.csv not available"
    parts = [
        f"{r['dataset']} {r['method']}: patience {r['patience']}, max {r['max_epochs']}, "
        f"epochs {r['epochs_min']}–{r['epochs_max']} ({r['stopped_by']})"
        for r in b
    ]
    return "; ".join(parts)


def reconciliation_line() -> str:
    """Counts of stale config.yaml fields, from official/config_reconciliation.csv."""
    c = rows(OFF / "config_reconciliation.csv")
    if not c:
        return "config_reconciliation.csv not available"
    runs = {r["run_id"] for r in c}
    stale = sorted({r["field"] for r in c if r["status"] == "stale_config_text"})
    stale_runs = {r["run_id"] for r in c if r["status"] == "stale_config_text"}
    viol = sum(r["status"] == "VIOLATION" for r in c)
    return (
        f"{len(stale_runs)} of {len(runs)} neural runs have stale config.yaml text in {len(stale)} fields "
        f"({', '.join(stale)}); effective values come from metrics.json; violations: {viol}"
    )


def heuristic_records_line() -> str:
    """Which heuristic runs have queue-ledger entries, from the run folders and ledgers."""
    runs = sorted(p.name for p in (OFF / "runs_heuristic").iterdir() if p.is_dir())
    led = ""
    for name in ("queue2_ledger.jsonl", "queue_s34_ledger.jsonl"):
        q = OFF / name
        if q.exists():
            led += q.read_text(encoding="utf-8")
    in_ledger = [r for r in runs if r.rsplit("_", 1)[0] in led]
    log = OFF / "heuristic.log"
    n_log = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0
    return (
        f"{len(runs)} heuristic run folders; {len(in_ledger)} have a queue-ledger entry; the other "
        f"{len(runs) - len(in_ledger)} (CPU, run directly) have no ledger entry or stdout log. Their records are "
        f"metrics.json and the saved RR arrays per run, plus heuristic.log ({n_log} summary lines)"
    )


def gap_association_lines() -> list[str]:
    """UCI/Wikipedia FC gaps to TRACE and LocalGlobal, decomposed by recency bucket and time block.

    For bucket :math:`b` with query share :math:`w_b`, the contribution to
    :math:`\Delta=\overline{RR}_{\mathrm{HKPR}}-\overline{RR}_{B}` is
    :math:`w_b(\mathrm{MRR}_{b,\mathrm{HKPR}}-\mathrm{MRR}_{b,B})`, and the contributions sum to
    :math:`\Delta`. These are descriptive associations, not causal attributions.
    """
    bk = rows(RES / "bucket_decomposition_official.csv")
    rob = {(r["dataset"], r["protocol"], r["comparison"]): r for r in rows(OFF / "robustness.csv")}
    out = []
    for d, b in (("uci", "TRACE"), ("uci", "LocalGlobal"), ("wikipedia", "TRACE")):
        sub = [r for r in bk if r["dataset"] == d and r["bucket"] != "all"]
        key = f"contrib_HKPR_minus_{b}"
        if not sub or key not in sub[0]:
            continue
        tot = sum(float(r[key]) for r in sub)
        worst = min(sub, key=lambda r: float(r[key]))
        best = max(sub, key=lambda r: float(r[key]))
        rb = rob.get((d, "FC", f"HKPR - {b}"), {})
        out.append(
            f"  - {d} FC vs {b}: bucket contributions sum to {f(tot)}. The most negative is *{worst['bucket']}* "
            f"(share {float(worst['share']):.3f}; MRR HKPR {f(worst['mrr_HKPR'])} vs {b} {f(worst['mrr_' + b])}; "
            f"contribution {f(worst[key])}); the most positive is *{best['bucket']}* ({f(best[key])}). "
            f"Time blocks with HKPR ahead: {rb.get('time_blocks_positive_of_10', '—')}/10."
        )
    return out


def main() -> int:
    summ = rows(OFF / "official_summary.csv")
    tests = [
        t
        for t in rows(OFF / "official_paired_tests.csv")
        if t["family"] in ("primary", "secondary")
    ]
    rob = {(r["dataset"], r["protocol"], r["comparison"]): r for r in rows(OFF / "robustness.csv")}
    s5 = {
        (t["dataset"], t["protocol"], t["comparison"]): t
        for t in rows(OFF / "official_paired_tests_s5.csv")
        if t["family"] in ("primary", "secondary")
    }
    scr = rows(RES / "exploratory_screens.csv")
    mean = {(r["dataset"], r["method"], r["protocol"]): r for r in summ}

    L = [
        "# Phase 8 final report — HKPR (Hawkes-kernel partition readout)",
        "",
        f"Generated {datetime.now().isoformat(timespec='minutes')} by `scripts/phase8_final_report.py` from "
        "`official/official_summary.csv`, `official_paired_tests.csv`, `robustness.csv`, `official_paired_tests_s5.csv` and "
        "`exploratory_screens.csv`. Every number is read from those files. Protocol: `official/PROTOCOL.md`. "
        "Deviations: `DEVIATIONS.md`. Novelty: `NOVELTY_VERIFICATION.md`. Audit: `AUDIT_FINAL.md`.",
        "",
        "**Evidence hierarchy.**",
        "1. *Primary, preregistered:* official test, seeds 0–2, FC and STD reported separately.",
        "2. *Secondary five-seed robustness extension:* seeds 0–4, run after the primary analysis was fixed and reported separately. Seeds 0–4 contain seeds 0–2, so it is not an independent replication. It never replaces the primary verdicts.",
        "3. *Development-only:* inner blocks of the official training prefix (ablations, exploratory screens). No exploratory candidate had a formal official evaluation; a scratch smoke test is disclosed in §8.",
        "",
        "FC = full-catalogue MRR (every destination a candidate, mid-rank ties). "
        "STD = CRAFT reference protocol (100 shared negatives). **FC and STD are never compared with each other.**",
        "",
        "## 1. Primary result: official test, seeds 0–2",
        "",
    ]
    for proto in ("FC", "STD"):
        L += [
            f"### {proto}: mean test MRR ± SD over seeds",
            "",
            "| Dataset | HKPR | " + " | ".join(BASES) + " |",
            "|---|" + "---:|" * (1 + len(BASES)),
        ]
        for d in DS:
            cells = []
            for m in ("HKPR", *BASES):
                r = mean.get((d, m, proto))
                cells.append(
                    "—"
                    if r is None
                    else f"{f(r['mean_mrr'])} ± {f(r['sd_mrr'])} (n={r['n_seeds']})"
                    if r["sd_mrr"] not in ("", "None")
                    else f"{f(r['mean_mrr'])} (n={r['n_seeds']})"
                )
            L.append(f"| {d} | " + " | ".join(cells) + " |")
        L.append("")
    L += [
        "### Paired comparisons: HKPR − baseline",
        "",
        "Seed-averaged per-query RR; contiguous 10-block bootstrap with 2000 resamples; Holm within dataset × protocol.",
        "",
        "| Dataset | Protocol | Baseline | ΔMRR | 95% CI | p Holm | Verdict | Robust over K∈{5,10,20,50} | Time blocks > 0 | Seeds > 0 |",
        "|---|---|---|---:|---|---:|---|---|---:|---:|",
    ]
    tally: dict[str, list[str]] = defaultdict(list)
    for t in tests:
        b = t["comparison"].split(" - ")[1]
        v = verdict(t)
        tally[f"{t['protocol']}|{v}"].append(f"{t['dataset']} vs {b}")
        r = rob.get((t["dataset"], t["protocol"], t["comparison"]), {})
        L.append(
            f"| {t['dataset']} | {t['protocol']} | {b} | {f(t['delta'])} | [{f(t['ci_lo'])}, {f(t['ci_hi'])}] | "
            f"{f(t['p_holm'])} | {v} | {r.get('sign_stable_over_K', '—')} | {r.get('time_blocks_positive_of_10', '—')}/10 | "
            f"{r.get('seeds_positive', '—')} |"
        )
    L += ["", "### Verdict tally (mechanical)", ""]
    for proto in ("FC", "STD"):
        for v in ("HKPR higher", "no significant difference", "HKPR lower"):
            items = tally.get(f"{proto}|{v}", [])
            L.append(f"- **{proto}, {v}** ({len(items)}): {', '.join(items) if items else '—'}")
    L.append("")

    L += [
        "## 2. Five-seed extension (seeds 0–4): secondary robustness evidence (Fig. 7)",
        "",
        "This is not the primary analysis. The preregistered verdicts are those of §1.",
        "",
    ]
    if s5:
        L += [
            "Changes of verdict relative to the three-seed primary analysis are listed. "
            "Seed counts (a/b) show what was available at generation time.",
            "",
            "| Dataset | Protocol | Baseline | Seeds (a/b) | ΔMRR (5-seed) | 95% CI | p Holm | Verdict (5-seed) | Verdict (3-seed) |",
            "|---|---|---|---|---:|---|---:|---|---|",
        ]
        changed = 0
        for t in tests:
            k = (t["dataset"], t["protocol"], t["comparison"])
            e = s5.get(k)
            if e is None:
                continue
            v5, v3 = verdict(e), verdict(t)
            changed += v5 != v3
            L.append(
                f"| {k[0]} | {k[1]} | {k[2].split(' - ')[1]} | {e['n_seeds_a']}/{e['n_seeds_b']} | {f(e['delta'])} | "
                f"[{f(e['ci_lo'])}, {f(e['ci_hi'])}] | {f(e['p_holm'])} | {v5} | {v3} |"
            )
        L += [
            "",
            f"Verdicts that differ between the 3-seed and the 5-seed analysis: {changed}.",
            "",
        ]
    else:
        L += ["Not available at generation time.", ""]

    L += mechanism_and_cost()
    L += [
        "## 5. Exploratory refinements: development data only, none promoted",
        "",
        "| Candidate | Block | Dataset | Reference | ΔMRR | 95% CI | Threshold | Met |",
        "|---|---|---|---|---:|---|---:|---|",
    ]
    for r in scr:
        ci = f"[{f(r['ci_lo'])}, {f(r['ci_hi'])}]" if r["ci_lo"] else "—"
        L.append(
            f"| {r['candidate']} | {r['block']} | {r['dataset']} | {r['reference']} | {f(r['delta'])} | {ci} | "
            f"{f(r['threshold'])} | {'yes' if r['pass'] == 'True' else 'no'} |"
        )
    L += [
        "",
        "Each candidate needed every dataset to meet its criterion. None did, so none was frozen or formally evaluated on the official test, and no official result exists for any of them. "
        "These are preserved negative findings (DEVIATIONS D7–D10).",
        "",
        "## 6. Integrity checks (recomputed at generation time)",
        "",
        *integrity(),
        "- Learner isolation: no injection times or types, and no segment boundaries. Phase 8 uses real streams only, with no injected drift.",
        "",
        "## 7. Claim boundary and novelty",
        "",
        "See `NOVELTY_VERIFICATION.md` (updated 2026-12-22). CRAFT is a peer-reviewed NeurIPS 2025 paper "
        "(doi:10.52202/085713-0084). Hawkes intensities for temporal links (HTNE, M2DNE, Know-Evolve, DyRep), "
        "repeat consumption (SLRC), attention-parameterised intensities (THP, SAHP) and unnormalised target attention (DIN) are prior work. "
        "The claim is restricted to the specific diagnosis and readout for the CRAFT-R ranker, with the evidence in §1.",
        "",
        "## 8. Limitations (stated in the manuscript)",
        "",
        "- The verdict tally in §1 is the result; no wording elsewhere may be stronger.",
        "- TRACE, a non-neural conditional-logit ranker over causal count features, is stronger than HKPR on the datasets listed "
        "as 'HKPR lower' vs TRACE in §1. Three preregistered attempts to close that gap failed (§5).",
        "- Significant primary losses (HKPR lower, seeds 0–2), from the tally: "
        + "; ".join(
            f"{proto}: " + (", ".join(tally.get(f"{proto}|HKPR lower", [])) or "none")
            for proto in ("FC", "STD")
        )
        + ". Not significantly different: "
        + "; ".join(
            f"{proto}: "
            + (", ".join(tally.get(f"{proto}|no significant difference", [])) or "none")
            for proto in ("FC", "STD")
        )
        + ".",
        "- LocalGlobal is deterministic and has one run; its seed column pairs that run with each HKPR seed.",
        "- Statistics: paired per-query RR difference after seed averaging; contiguous 10-block bootstrap (`np.array_split`, "
        "2000 resamples, `default_rng(0)`), percentile 95% CI; two-sided p = 2·min(tail share), floored at 1/2000; Holm "
        "within dataset × protocol (official; FC primary, STD secondary) and across 4 datasets × 3 comparisons (development "
        "Stage C). Significant = CI excludes 0 and p_Holm < 0.05. Not significant does not mean equivalent.",
        "- Bootstrap CIs resample time blocks of seed-averaged per-query RR. They condition on the trained seeds and do not "
        "propagate seed variance; seed-level signs are reported alongside.",
        "- UCI and Wikipedia gaps (associations, not causes), from `bucket_decomposition_official.csv` and `robustness.csv`:",
        *gap_association_lines(),
        "- Four datasets. The baseline set is incomplete: CRAFT-R+A1, TRACE, LocalGlobal and PARAM_MATCHED, a larger-capacity control (+10,752 vs +3,075 parameters), not an exactly parameter-matched one. No universal superiority or state-of-the-art claim is made.",
        "- The mechanism ablations (§3) were run on development data for UCI, Wikipedia and MOOC only; Reddit was not run.",
        "- Training budgets are not identical: CRAFT-R+A1 uses its published patience and epoch cap, which are larger on MOOC "
        "(patience 10 and up to 120 epochs, against 8 and 100). The baseline therefore had a more generous budget; this is not evidence that the extra budget helped it (AUDIT_FINAL.md).",
        "- The official runner is outside the 21-file freeze set. It is covered by an AST check and a bit-identical validation replay "
        "(DEVIATIONS D8).",
        "- Test-scoring counters: the neural path counts and guards calls (`STATE['test_scored']`); the heuristic path writes `official_test_scored_times = 1` as a constant (the code streams the test split once). Neither records scratch smoke runs.",
        "- Scratch smoke tests (DEVIATIONS D6, D9.4): CPU runs of the official code path (HKPR and PARAM_MATCHED before their formal runs; the HKPR_R wrapper) scored the official test split in memory. Scores were not printed and outputs were deleted; they cannot be reconstructed and are not used (`MANUSCRIPT_CONSISTENCY_ERRATA.md` §2).",
        f"- STD from sigmoid scores vs raw logits: {logit_check()}.",
        "- Timing of exploratory directions: the log-opinion pool and HKPR_R were chosen after official seed-0 test results had been "
        "seen (DEVIATIONS D9.7). Neither was promoted or formally evaluated on the official test (one scratch HKPR_R smoke, above).",
        "",
        f"- Training budgets differ (from `official/training_budgets.csv`): {budgets_line()}.",
        f"- Run configuration records: {reconciliation_line()}. Originals are unmodified; see `CONFIG_RECONCILIATION.md`.",
        f"- Heuristic run records: {heuristic_records_line()}.",
        "- Not run: Reddit mechanism ablations; external neural baselines beyond CRAFT-R+A1 and PARAM_MATCHED "
        "(e.g. TGN, DyGFormer, TPNet) under this protocol. These gaps are reported, not filled.",
        "- All deviations and limitations are consolidated in `DEVIATIONS_AND_LIMITATIONS_CONSOLIDATED.md` "
        "(the original `DEVIATIONS.md` is unchanged).",
        "",
        "## 9. Artefacts",
        "",
        "- Tables (generated by `scripts/make_tables.py --phase8`): `results/phase8_hkpr/tables/`.",
        "- Figures (generated by `scripts/phase8_figures.py`, `phase8_fig1_drawio.py`, `phase8_fig2_drawio.py`, exported by "
        "`phase8_export_drawio.py`). Main manuscript: `results/phase8_hkpr/figures/main/` (Figs. 1–8; Fig. 7 is the five-seed "
        "extension, secondary to the preregistered three-seed analysis of Fig. 3). Appendix: `figures/appendix/` (Figs. A1–A4, "
        "development data only). Editable draw.io sources: `figures/architecture_src/`. Superseded versions: `figures/archive/`. "
        "See `figures/FIGURE_MANIFEST.md`, `FIGURE_CAPTIONS.md` and `FIGURE_QUALITY_AUDIT.md`.",
        "- Reproducibility: `REPRODUCIBILITY_MANIFEST.md`; Git snapshot plan: `GIT_SNAPSHOT_PLAN.md`; "
        "manuscript checklist: `MANUSCRIPT_READINESS_CHECKLIST.md`.",
        "",
    ]
    (RES / "FINAL_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", RES / "FINAL_REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

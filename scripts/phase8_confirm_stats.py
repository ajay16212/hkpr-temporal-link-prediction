r"""Stage C statistics on the inner confirmation block (selection on validation-A only).

For a method X and a reference R, each with seeds S, the paired statistic is computed on
seed-averaged reciprocal ranks

.. math:: \bar r^X_q = \frac1{|S_X|}\sum_{s} r^{X,s}_q,\qquad d_q = \bar r^X_q - \bar r^R_q,

with a contiguous-block bootstrap (10 blocks in query order, 2000 resamples) for the 95% CI
of :math:`\bar d`. The two-sided bootstrap p-value is
:math:`p = \min(1, 2\min(\Pr^*[\bar d^*\le 0], \Pr^*[\bar d^*\ge 0]))`, floored at :math:`1/2000`.
Holm correction is applied across the full family of (dataset, comparison) tests.
All inputs are saved per-query reciprocal ranks; query identity is verified by ``query_id``
where traces exist, and by count and order equality with a verified trace otherwise.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "phase8_hkpr"
DATASETS = ("uci", "wikipedia", "mooc", "reddit")
N_BLOCKS, N_BOOT = 10, 2000


def _trace_rr(path: Path) -> tuple[np.ndarray, list[str]]:
    rr, qid = [], []
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rr.append(float(row["reciprocal_rank"]))
            qid.append(row["query_id"])
    return np.asarray(rr), qid


def reference_runs() -> dict[tuple[str, str], list[dict]]:
    """Phase 5 CRAFT-R+A1 and TRACE confirmation rows (3 seeds each)."""
    out: dict[tuple[str, str], list[dict]] = {}
    with (REPO / "results" / "phase5_final" / "external_baseline_results.csv").open(
        encoding="utf-8"
    ) as fh:
        for row in csv.DictReader(fh):
            if row["method"] not in ("CRAFT-R+A1", "TRACE"):
                continue
            trace = row["prediction_trace_path"]
            src_dir = (REPO / row["source"]).parent if row["source"] else None
            if trace:
                rr, qid = _trace_rr(REPO / trace)
            elif src_dir is not None and (src_dir / "confirmation_rr.npy").is_file():
                rr, qid = np.load(src_dir / "confirmation_rr.npy"), None
            else:
                raise FileNotFoundError(
                    f"no per-query RR for {row['dataset']} {row['method']} s{row['seed']}"
                )
            if abs(rr.mean() - float(row["mrr"])) > 1e-9:
                raise ValueError(
                    f"saved RR mean != recorded MRR for {row['dataset']} {row['method']} s{row['seed']}"
                )
            out.setdefault((row["dataset"], row["method"]), []).append(
                {
                    "seed": int(row["seed"]),
                    "rr": rr,
                    "qid": qid,
                    "query_identity_sha256": row["query_identity_sha256"],
                    "candidate_set_sha256": row["candidate_set_sha256"],
                }
            )
    return out


def _strata(anchor: dict, dataset: str) -> dict[str, np.ndarray]:
    """Repeat / first-time / cold-start masks from the anchor (TRACE seed 0) trace, in query order."""
    trace = next(
        REPO / r["prediction_trace_path"]
        for r in csv.DictReader(
            (REPO / "results" / "phase5_final" / "external_baseline_results.csv").open(
                encoding="utf-8"
            )
        )
        if r["dataset"] == dataset and r["method"] == "TRACE" and int(r["seed"]) == anchor["seed"]
    )
    cols: dict[str, list[bool]] = {"repeat": [], "first_time": [], "cold_start": []}
    with trace.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for k in cols:
                cols[k].append(row[k] in ("1", "True", "true"))
    return {k: np.asarray(v) for k, v in cols.items()}


def phase8_runs() -> dict[tuple[str, str], list[dict]]:
    out: dict[tuple[str, str], list[dict]] = {}
    for p in sorted((OUT / "runs_confirm").glob("*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if "method" not in m or m.get("confirmation_mrr") is None:
            continue
        trace = p.parent / "prediction_trace.csv"
        rr, qid = _trace_rr(trace)
        if abs(rr.mean() - m["confirmation_mrr"]) > 1e-9:
            raise ValueError(f"trace mean != metrics for {p}")
        cand = None
        with trace.open(encoding="utf-8") as fh:
            cand = next(csv.DictReader(fh))["candidate_set_sha256"]
        out.setdefault((m["dataset"], m["method"]), []).append(
            {
                "seed": int(m["seed"]),
                "rr": rr,
                "qid": qid,
                "candidate_set_sha256": cand,
                "run_id": m["run_id"],
                "converged": m["convergence"]["converged"],
            }
        )
    return out


def _align(runs: list[dict], ref_qid: list[str]) -> np.ndarray:
    mats = []
    for r in runs:
        if r["qid"] is not None:
            if r["qid"] != ref_qid:
                raise ValueError("query identity/order mismatch")
        elif len(r["rr"]) != len(ref_qid):
            raise ValueError("query count mismatch for an untraced run")
        mats.append(r["rr"])
    return np.vstack(mats).mean(axis=0)


def paired(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict:
    d = a - b
    blocks = np.array_split(np.arange(len(d)), N_BLOCKS)
    rng = np.random.default_rng(seed)
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ix = np.concatenate([blocks[k] for k in rng.integers(0, N_BLOCKS, N_BLOCKS)])
        boot[i] = d[ix].mean()
    p = 2.0 * min((boot <= 0).mean(), (boot >= 0).mean())
    return {
        "delta": float(d.mean()),
        "ci_lo": float(np.quantile(boot, 0.025)),
        "ci_hi": float(np.quantile(boot, 0.975)),
        "p_boot": float(min(1.0, max(p, 1.0 / N_BOOT))),
    }


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj.tolist()


def main(
    candidate: str = "HKPR", seeds: tuple[int, ...] | None = (0, 1, 2), suffix: str = ""
) -> int:
    """``seeds=(0,1,2)`` reproduces the preregistered Stage C; ``seeds=None`` uses all saved seeds."""
    refs = reference_runs()
    ours = phase8_runs()
    if seeds is not None:
        ours = {k: [r for r in v if r["seed"] in seeds] for k, v in ours.items()}
        ours = {k: v for k, v in ours.items() if v}
    summary, tests, strata_rows, abl_tests = [], [], [], []
    for d in DATASETS:
        anchor = refs[(d, "TRACE")][0]
        qid = anchor["qid"]
        extra_ref = ours.get((d, "CRAFT-R+A1"), [])
        if any(r["candidate_set_sha256"] != anchor["candidate_set_sha256"] for r in extra_ref):
            raise ValueError(f"candidate-set mismatch for extra CRAFT-R+A1 seeds on {d}")
        groups = {"CRAFT-R+A1": refs[(d, "CRAFT-R+A1")] + extra_ref, "TRACE": refs[(d, "TRACE")]}
        for meth in (
            candidate,
            "PARAM_MATCHED",
            "IDENTITY_REMOVED",
            "HKPR_KERNEL_ONLY",
            "HKPR_NODECAY",
            "HKPR_PM",
        ):
            if (d, meth) in ours and meth not in groups:
                runs = ours[(d, meth)]
                if any(r["candidate_set_sha256"] != anchor["candidate_set_sha256"] for r in runs):
                    raise ValueError(f"candidate-set mismatch for {d} {meth}")
                groups[meth] = runs
        means = {}
        for meth, runs in groups.items():
            mrrs = [float(r["rr"].mean()) for r in runs]
            means[meth] = _align(runs, qid)
            summary.append(
                {
                    "dataset": d,
                    "method": meth,
                    "n_seeds": len(runs),
                    "seeds": ";".join(
                        str(r["seed"]) for r in sorted(runs, key=lambda r: r["seed"])
                    ),
                    "mean_mrr": float(np.mean(mrrs)),
                    "sd_mrr": float(np.std(mrrs, ddof=1)) if len(mrrs) > 1 else None,
                    "queries": len(qid),
                }
            )
        if candidate in means:
            for ref in ("CRAFT-R+A1", "TRACE", "PARAM_MATCHED"):
                if ref in means:
                    t = paired(means[candidate], means[ref])
                    tests.append(
                        {
                            "dataset": d,
                            "comparison": f"{candidate} - {ref}",
                            "n_seeds_candidate": len(groups[candidate]),
                            "n_seeds_reference": len(groups[ref]),
                            **t,
                        }
                    )
            for abl in ("HKPR_KERNEL_ONLY", "HKPR_NODECAY"):
                if abl in means:
                    t = paired(means[candidate], means[abl])
                    abl_tests.append(
                        {
                            "dataset": d,
                            "comparison": f"{candidate} - {abl}",
                            "n_seeds_candidate": len(groups[candidate]),
                            "n_seeds_reference": len(groups[abl]),
                            **t,
                        }
                    )
        strata_masks = _strata(refs[(d, "TRACE")][0], d)
        for meth, vec in means.items():
            for sname, mask in strata_masks.items():
                strata_rows.append(
                    {
                        "dataset": d,
                        "method": meth,
                        "stratum": sname,
                        "n": int(mask.sum()),
                        "seed_mean_mrr": float(vec[mask].mean()) if mask.any() else None,
                    }
                )
    if strata_rows:
        with (OUT / f"stageC_strata{suffix}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(strata_rows[0].keys()))
            w.writeheader()
            w.writerows(strata_rows)
    if tests:
        for t, a in zip(tests, holm([t["p_boot"] for t in tests]), strict=True):
            t["p_holm"] = a
    if abl_tests:
        for t, a in zip(abl_tests, holm([t["p_boot"] for t in abl_tests]), strict=True):
            t["p_holm"] = a
    for name, rows in (
        (f"stageC_summary{suffix}.csv", summary),
        (f"stageC_paired_tests{suffix}.csv", tests),
        (f"stageC_ablation_tests{suffix}.csv", abl_tests),
    ):
        if rows:
            with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    for r in summary:
        print(r)
    for t in tests:
        print(t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or main(seeds=None, suffix="_5seed"))

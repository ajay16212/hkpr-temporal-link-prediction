r"""Read-only analyses requested by the manuscript reviews (Phase 8 HKPR revision, 2026-12-23).

    python scripts/phase8_revision_analysis.py

Nothing is trained, tuned, replayed or scored. Inputs are the frozen official stream (through the
unchanged CRAFT loader), the stored STD negative arrays, the stored per-query reciprocal ranks
(``confirmation_rr.npy``, ``test_std_rr.npy``, ``test_std_logit_rr.npy``), ``metrics.json`` records,
the existing summary CSVs and parameter tensors read from saved checkpoints with ``torch.load``.
Outputs go to ``results/phase8_hkpr/manuscript/revision/`` only.

Analyses
--------
* ``std_negatives_audit.csv``: shape, hash, unique negatives per row, positives among negatives.
* ``std_sigmoid_vs_logit.csv``: per-query STD RR with sigmoid scores vs raw logits.
* ``split_and_ties.csv``: timestamp groups, split boundaries, duplicate events.
* ``history_stats.csv``: valid-history length of official test queries (last :math:`L=30` events of the
  source strictly before :math:`t`, reconstructed from the stream) and, at each official run's learned
  scales :math:`\theta_j`, the share of queries whose raw mass :math:`\kappa^{raw}_j=\log\sum_{m\in V}
  e^{-\Delta_m/\theta_j}` is below the floor :math:`-20`, and the mean effective kernel size
  :math:`1/\sum_m\pi_{j,m}^2`.
* ``learned_scales_official.csv``: :math:`\theta_j` of every official HKPR checkpoint.
* ``key_bias.csv``: :math:`\max|b_K|` and :math:`\|b_K\|_2` per layer from the official checkpoints
  (CRAFT initializes every bias at 0).
* ``cold_crosstab.csv``: query-time recency category versus "destination unseen in the training
  split", with counts and seed-averaged FC MRR (seeds 0-2).
* ``bucket_contrib.csv``: exact bucket counts and signed weighted contributions
  :math:`(n_b/N)(\mathrm{MRR}_{H,b}-\mathrm{MRR}_{B,b})` for every baseline.
* ``holm_sensitivity.csv``: Holm-adjusted verdicts at :math:`K\in\{5,10,20,50\}` blocks (within the
  preregistered dataset-by-protocol families) and a global 16-comparison Holm per protocol.
* ``cost.csv``: peak allocated GPU memory, per-epoch time and recorded test-scoring time per query.
* ``dev_ablation_absolute.csv``: absolute development MRR (inner confirmation block, seeds 0-2).
* ``per_seed_official.csv``: per-seed official FC and STD MRR of every run.
* ``window_split.csv``: repeat queries whose destination is / is not among the last L source events.
* ``tie_lower_bound.csv``: share of queries with an odd number of score ties with the positive.
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
P8 = REPO / "results" / "phase8_hkpr"
OFF = P8 / "official"
OUT = P8 / "manuscript" / "revision"
DS = ("uci", "wikipedia", "mooc", "reddit")
BASE = ("CRAFT-R+A1", "PARAM_MATCHED", "TRACE", "LocalGlobal")
NEURAL = ("CRAFT-R+A1", "PARAM_MATCHED", "HKPR")
L_HIST, FLOOR = 30, -20.0


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(name: str, data: list[dict[str, object]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in data:
        keys += [k for k in r if k not in keys]
    with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(data)
    print("wrote", name, len(data))


def sig(lo: float, hi: float, p: float) -> int:
    if p < 0.05 and lo > 0:
        return 1
    if p < 0.05 and hi < 0:
        return -1
    return 0


def holm(ps: list[float]) -> list[float]:
    """Step-down Holm adjustment, identical to ``phase8_confirm_stats.holm``."""
    order = np.argsort(ps)
    m, running, adj = len(ps), 0.0, np.empty(len(ps))
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj.tolist()


def official_runs() -> list[dict[str, str]]:
    return rows(OFF / "official_results.csv")


# ---------------------------------------------------------------------------
def stream_analyses(results: list[dict[str, str]]) -> None:
    import phase8_buckets as pb
    import phase8_official as po

    neg_rows, tie_rows, hist_rows, cross_rows, win_rows = [], [], [], [], []
    for ds in DS:
        d = po.load_official(ds)
        full, train, val, test = d["full"], d["train"], d["val"], d["test"]
        src = np.asarray(full.src_node_ids)
        dst = np.asarray(full.dst_node_ids)
        ts = np.asarray(full.node_interact_times, dtype=np.float64)
        n_tr, n_va, _n_te = len(train.src_node_ids), len(val.src_node_ids), len(test.src_node_ids)
        cand = np.unique(dst)
        tr_dst = set(np.unique(np.asarray(train.dst_node_ids)).tolist())

        # --- STD negatives
        p = OFF / "negatives" / f"{ds}_test_negs_seed2.npy"
        negs = np.load(p)
        tsrc, tdst, tts = src[n_tr + n_va :], dst[n_tr + n_va :], ts[n_tr + n_va :]
        uniq = np.array([len(np.unique(r)) for r in negs])
        same_t = defaultdict(set)
        for s, y, t in zip(tsrc, tdst, tts, strict=True):
            same_t[(s, t)].add(y)
        neg_rows.append(
            {
                "dataset": ds,
                "shape": f"{negs.shape[0]}x{negs.shape[1]}",
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "catalogue_size": len(cand),
                "unique_per_row_min": int(uniq.min()),
                "unique_per_row_mean": round(float(uniq.mean()), 2),
                "unique_per_row_max": int(uniq.max()),
                "rows_with_duplicates": int((uniq < negs.shape[1]).sum()),
                "positive_in_negatives": int((negs == tdst[:, None]).any(1).sum()),
                "same_time_positive_in_negatives": sum(
                    1
                    for i, (s, t) in enumerate(zip(tsrc, tts, strict=True))
                    if set(negs[i].tolist()) & same_t[(s, t)]
                ),
                "source_dest_id_overlap": len(set(np.unique(src).tolist()) & set(cand.tolist())),
            }
        )

        # --- timestamps, splits, duplicates
        _, counts = np.unique(ts, return_counts=True)
        trip = np.stack([src, dst, ts.view(np.int64)], 1)
        dup = len(trip) - len(np.unique(trip, axis=0))
        tie_rows.append(
            {
                "dataset": ds,
                "events": len(ts),
                "distinct_timestamps": len(counts),
                "events_in_tied_groups": int(counts[counts > 1].sum()),
                "largest_group": int(counts.max()),
                "train_val_boundary_shares_timestamp": bool(ts[n_tr - 1] == ts[n_tr]),
                "val_test_boundary_shares_timestamp": bool(ts[n_tr + n_va - 1] == ts[n_tr + n_va]),
                # heuristics stream val then test as separate passes, so a validation event that
                # shares the first test timestamp updates their state before that test group
                "test_queries_scored_after_same_time_val_update": int(
                    (ts[n_tr + n_va :] == ts[n_tr + n_va - 1]).sum()
                )
                if ts[n_tr + n_va - 1] == ts[n_tr + n_va]
                else 0,
                "duplicate_src_dst_t_events": int(dup),
                "fractional_timestamps": bool(np.any(ts != np.floor(ts))),
            }
        )

        # --- history of each test query (last L events of the source strictly before t)
        by_src: dict[int, list[int]] = defaultdict(list)
        for i, s in enumerate(src.tolist()):
            by_src[s].append(i)
        ages, valid = [], []
        for q in range(n_tr + n_va, len(src)):
            idx = by_src[int(src[q])]
            t = ts[q]
            times = ts[idx]
            k = int(np.searchsorted(times, t, side="left"))  # strictly before t
            prev = times[max(0, k - L_HIST) : k]
            a = np.full(L_HIST, np.nan)
            a[: len(prev)] = t - prev
            ages.append(a)
            valid.append(len(prev))
        ages_arr, nvalid = np.array(ages), np.array(valid)
        hkpr_runs = [r for r in results if r["dataset"] == ds and r["method"] == "HKPR"]
        clip = defaultdict(list)
        eff = defaultdict(list)
        import torch

        for r in hkpr_runs:
            sd = torch.load(REPO / r["run_dir"] / "checkpoint_best.pt", map_location="cpu")
            theta = torch.exp(sd["hkpr_log_tau"]).double().numpy()
            for j, th in enumerate(theta):
                lk = -ages_arr / th
                lk = np.where(np.isnan(lk), -np.inf, lk)
                has = nvalid > 0
                mx = lk[has].max(1, keepdims=True)
                kraw = mx[:, 0] + np.log(np.exp(lk[has] - mx).sum(1))
                pi = np.exp(lk[has] - kraw[:, None])
                clip[j].append(float((kraw < FLOOR).mean()))
                eff[j].append(float((1.0 / (pi**2).sum(1)).mean()))
        row = {
            "dataset": ds,
            "test_queries": len(nvalid),
            "empty_history_share": float((nvalid == 0).mean()),
            "singleton_history_share": float((nvalid == 1).mean()),
            "full_window_share": float((nvalid == L_HIST).mean()),
            "mean_valid_length": float(nvalid.mean()),
            "zero_age_share_of_valid_positions": float(np.nanmean(ages_arr == 0.0)),
            "n_hkpr_runs": len(hkpr_runs),
        }
        for j in range(3):
            row[f"clip_share_theta{j + 1}_mean"] = statistics.mean(clip[j])
            row[f"clip_share_theta{j + 1}_max"] = max(clip[j])
            row[f"eff_kernel_size_theta{j + 1}_mean"] = statistics.mean(eff[j])
        hist_rows.append(row)

        # --- cold cross-tab: query-time category x train-unseen destination
        qidx = np.arange(n_tr + n_va, len(src))
        rk, kn = pb.recency_rank(src, dst, ts, qidx)
        cat = np.where(rk >= 0, "repeat_pair", np.where(kn, "new_pair_known_dst", "query_cold"))
        unseen = np.array([int(c) not in tr_dst for c in tdst])
        rr: dict[str, np.ndarray] = {}
        for m in ("HKPR", "CRAFT-R+A1", "PARAM_MATCHED", "TRACE", "LocalGlobal"):
            arrs = [
                np.load(REPO / r["run_dir"] / "confirmation_rr.npy")
                for r in results
                if r["dataset"] == ds and r["method"] == m and int(r["seed"]) in (0, 1, 2)
            ]
            rr[m] = np.vstack(arrs).mean(0)
        # repeat inside vs outside the model's L-event window (window = last L source events < t)
        inwin = np.zeros(len(qidx), dtype=bool)
        for k, q in enumerate(qidx):
            idx = by_src[int(src[q])]
            j = int(np.searchsorted(ts[idx], ts[q], side="left"))
            inwin[k] = int(dst[q]) in set(dst[idx[max(0, j - L_HIST) : j]].tolist())
        for name, msk in (
            ("repeat_in_window", (cat == "repeat_pair") & inwin),
            ("repeat_outside_window", (cat == "repeat_pair") & ~inwin),
        ):
            row = {"dataset": ds, "split": name, "n": int(msk.sum())}
            for m, v in rr.items():
                row[f"mrr_{m}"] = float(v[msk].mean()) if msk.any() else ""
            win_rows.append(row)
        for c in ("repeat_pair", "new_pair_known_dst", "query_cold"):
            for u in (False, True):
                msk = (cat == c) & (unseen == u)
                out = {
                    "dataset": ds,
                    "query_category": c,
                    "destination_unseen_in_training": u,
                    "n": int(msk.sum()),
                    "train_unseen_destination_ids": len(set(cand.tolist()) - tr_dst),
                }
                for m, v in rr.items():
                    out[f"mrr_{m}"] = float(v[msk].mean()) if msk.any() else ""
                cross_rows.append(out)
    write("std_negatives_audit.csv", neg_rows)
    write("split_and_ties.csv", tie_rows)
    write("history_stats.csv", hist_rows)
    write("cold_crosstab.csv", cross_rows)
    write("window_split.csv", win_rows)


def checkpoint_analyses(results: list[dict[str, str]]) -> None:
    import torch

    kb, sc = [], []
    for r in results:
        if r["method"] not in NEURAL:
            continue
        sd = torch.load(REPO / r["run_dir"] / "checkpoint_best.pt", map_location="cpu")
        row = {"dataset": r["dataset"], "method": r["method"], "seed": r["seed"]}
        for layer in (0, 1):
            b = sd[f"cross_attention.layer.{layer}.multi_head_attention.key.bias"].double()
            row[f"layer{layer + 1}_max_abs_bK"] = float(b.abs().max())
            row[f"layer{layer + 1}_l2_bK"] = float(b.norm())
        kb.append(row)
        if r["method"] == "HKPR":
            m = json.loads((REPO / r["run_dir"] / "metrics.json").read_text(encoding="utf-8"))
            gap = float(m["phase7"]["fit_median_timestamp_gap"])
            th = torch.exp(sd["hkpr_log_tau"]).double().tolist()
            sc.append(
                {
                    "dataset": r["dataset"],
                    "seed": r["seed"],
                    "median_gap_seconds": gap,
                    **{f"theta{j + 1}_seconds": th[j] for j in range(3)},
                    **{f"theta{j + 1}_gaps": th[j] / gap for j in range(3)},
                }
            )
    write("key_bias.csv", kb)
    write("learned_scales_official.csv", sc)


def tie_bounds(results: list[dict[str, str]]) -> None:
    r"""Lower bound on tied ranks: with midrank RR :math:`1/(1+g+e/2)`, :math:`1/\mathrm{RR}` is
    non-integer exactly when the number :math:`e` of other candidates tied with the positive is odd."""
    out = []
    for r in results:
        rd = REPO / r["run_dir"]
        for proto, f in (("FC", "confirmation_rr.npy"), ("STD", "test_std_rr.npy")):
            inv = 1.0 / np.load(rd / f)
            odd = np.abs(inv - np.round(inv)) > 1e-6
            out.append(
                {
                    "dataset": r["dataset"],
                    "method": r["method"],
                    "seed": r["seed"],
                    "protocol": proto,
                    "share_odd_tie_count": float(odd.mean()),
                }
            )
    write("tie_lower_bound.csv", out)


def std_conventions(results: list[dict[str, str]]) -> None:
    out = []
    for r in results:
        rd = REPO / r["run_dir"]
        b = rd / "test_std_logit_rr.npy"
        if not b.exists():
            continue
        x, y = np.load(rd / "test_std_rr.npy"), np.load(b)
        out.append(
            {
                "dataset": r["dataset"],
                "method": r["method"],
                "seed": r["seed"],
                "queries": len(x),
                "differing_queries": int((x != y).sum()),
                "mrr_sigmoid": float(x.mean()),
                "mrr_logit": float(y.mean()),
            }
        )
    write("std_sigmoid_vs_logit.csv", out)


def table_analyses(results: list[dict[str, str]]) -> None:
    # bucket counts and signed weighted contributions
    bk = rows(P8 / "bucket_decomposition_official.csv")
    tot = {r["dataset"]: int(r["n"]) for r in bk if r["bucket"] == "all"}
    out = []
    for r in bk:
        row = {
            "dataset": r["dataset"],
            "bucket": r["bucket"],
            "n": int(r["n"]),
            "share": float(r["share"]),
        }
        for m in ("HKPR",) + BASE:
            row[f"mrr_{m}"] = float(r[f"mrr_{m}"])
        for b in BASE:
            row[f"contrib_vs_{b}"] = (
                int(r["n"]) / tot[r["dataset"]] * (float(r["mrr_HKPR"]) - float(r[f"mrr_{b}"]))
            )
        out.append(row)
    write("bucket_contrib.csv", out)

    # Holm sensitivity
    rob = rows(OFF / "robustness.csv")
    t3 = {
        (r["dataset"], r["protocol"], r["comparison"]): r
        for r in rows(OFF / "official_paired_tests.csv")
    }
    hs = []
    for k in (5, 10, 20, 50):
        for ds in DS:
            for proto in ("FC", "STD"):
                fam = [r for r in rob if r["dataset"] == ds and r["protocol"] == proto]
                adj = holm([float(r[f"p_K{k}"]) for r in fam])
                for r, a in zip(fam, adj, strict=True):
                    hs.append(
                        {
                            "analysis": f"K={k}, Holm within dataset x protocol",
                            "dataset": ds,
                            "protocol": proto,
                            "comparison": r["comparison"],
                            "p_holm": a,
                            "verdict": sig(float(r[f"ci_lo_K{k}"]), float(r[f"ci_hi_K{k}"]), a),
                            "primary_verdict": sig(
                                *(
                                    float(t3[(ds, proto, r["comparison"])][x])
                                    for x in ("ci_lo", "ci_hi", "p_holm")
                                )
                            ),
                        }
                    )
    for proto in ("FC", "STD"):
        fam = [r for (d, p, c), r in t3.items() if p == proto and c.startswith("HKPR - ")]
        adj = holm([float(r["p_boot"]) for r in fam])
        for r, a in zip(fam, adj, strict=True):
            hs.append(
                {
                    "analysis": "K=10, global Holm over 16 comparisons",
                    "dataset": r["dataset"],
                    "protocol": proto,
                    "comparison": r["comparison"],
                    "p_holm": a,
                    "verdict": sig(float(r["ci_lo"]), float(r["ci_hi"]), a),
                    "primary_verdict": sig(
                        float(r["ci_lo"]), float(r["ci_hi"]), float(r["p_holm"])
                    ),
                }
            )
    write("holm_sensitivity.csv", hs)

    # cost
    cost = []
    for ds in DS:
        for m in NEURAL:
            rs = [r for r in results if r["dataset"] == ds and r["method"] == m]
            mets = [
                json.loads((REPO / r["run_dir"] / "metrics.json").read_text(encoding="utf-8"))
                for r in rs
            ]
            vram = [float(r["peak_vram_mib"]) for r in rs]
            spe = [float(r["train_seconds"]) / float(r["epochs"]) for r in rs]
            msq = [float(x["training"]["confirmation_ms_per_query"]) for x in mets]
            cost.append(
                {
                    "dataset": ds,
                    "method": m,
                    "runs": len(rs),
                    "peak_vram_mib_mean": statistics.mean(vram),
                    "peak_vram_mib_sd": statistics.stdev(vram),
                    "sec_per_epoch_mean": statistics.mean(spe),
                    "sec_per_epoch_sd": statistics.stdev(spe),
                    "test_ms_per_query_mean": statistics.mean(msq),
                    "test_ms_per_query_sd": statistics.stdev(msq),
                }
            )
    write("cost.csv", cost)

    # development ablations, absolute
    sm = rows(P8 / "stageC_summary.csv")
    dev = []
    for ds in ("uci", "wikipedia", "mooc", "reddit"):
        g = {r["method"]: r for r in sm if r["dataset"] == ds}
        base, full = float(g["CRAFT-R+A1"]["mean_mrr"]), float(g["HKPR"]["mean_mrr"])
        for m, r in g.items():
            row = {
                "dataset": ds,
                "method": m,
                "n_seeds": r["n_seeds"],
                "queries": r["queries"],
                "mean_mrr": float(r["mean_mrr"]),
                "sd_mrr": float(r["sd_mrr"]),
                "minus_CRAFT_R_A1": float(r["mean_mrr"]) - base,
            }
            if m in ("HKPR_KERNEL_ONLY", "HKPR_NODECAY"):
                row["share_of_HKPR_gain_retained"] = (float(r["mean_mrr"]) - base) / (full - base)
            dev.append(row)
    write("dev_ablation_absolute.csv", dev)

    write(
        "per_seed_official.csv",
        [
            {
                k: r[k]
                for k in (
                    "dataset",
                    "method",
                    "seed",
                    "test_fc_mrr",
                    "test_std_mrr",
                    "epochs",
                    "train_seconds",
                    "peak_vram_mib",
                    "parameters",
                )
            }
            for r in results
        ],
    )


def main() -> int:
    results = official_runs()
    if len(results) != 84:
        raise RuntimeError(f"expected 84 official runs, found {len(results)}")
    table_analyses(results)
    std_conventions(results)
    tie_bounds(results)
    checkpoint_analyses(results)
    stream_analyses(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

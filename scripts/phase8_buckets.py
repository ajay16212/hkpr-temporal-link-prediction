r"""Local-recency bucket decomposition of per-query reciprocal ranks (Phase 8 diagnosis).

For a query :math:`(s, c^+, t)`, let :math:`r` be the ordinal recency of :math:`c^+` among the distinct
destinations that :math:`s` linked to at strictly earlier timestamps (0 = most recent, -1 = never).
Buckets: ``rank0``, ``rank1_4``, ``rank5+``, ``unseen_known_dst`` (pair new, destination seen globally)
and ``cold`` (destination never seen). For each method: bucket share, bucket MRR, and the contribution
:math:`\frac{1}{n}\sum_{i\in b}(RR^{A}_i-RR^{B}_i)` to a pairwise gap.

``inner``: inner confirmation block (training stream only; Phase 5/7/8 traces).
``official``: official test (official stream; only after the official runs exist).
Output: ``results/phase8_hkpr/bucket_decomposition_{scope}.csv``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
OUT = REPO / "results" / "phase8_hkpr"
LG_INNER = {
    "uci": "uci_localglobal_s0",
    "wikipedia": "wikipedia_localglobal_s0_1797503656",
    "mooc": "mooc_localglobal_s0",
    "reddit": "reddit_localglobal_s0_1797503702",
}


def recency_rank(src, dst, ts, query_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ordinal local recency of the positive and whether its destination was seen globally (causal)."""
    want = set(query_idx.tolist())
    last: dict[int, dict[int, float]] = defaultdict(dict)
    seen_dst: set[int] = set()
    rank, known = {}, {}
    n, i = len(src), 0
    while i < n:
        j = i
        while j < n and ts[j] == ts[i]:
            j += 1
        for q in range(i, j):
            if q in want:
                s, c = int(src[q]), int(dst[q])
                dl = last[s]
                rank[q] = sum(1 for x in dl.values() if x > dl[c]) if c in dl else -1
                known[q] = c in seen_dst
        for q in range(i, j):
            last[int(src[q])][int(dst[q])] = float(ts[q])
            seen_dst.add(int(dst[q]))
        i = j
    return np.array([rank[q] for q in query_idx]), np.array([known[q] for q in query_idx])


def buckets(rk: np.ndarray, kn: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "rank0": rk == 0,
        "rank1_4": (rk >= 1) & (rk <= 4),
        "rank5+": rk >= 5,
        "unseen_known_dst": (rk < 0) & kn,
        "cold": (rk < 0) & ~kn,
    }


def inner_inputs() -> tuple[dict, dict]:
    import phase4_external as p4
    import phase8_confirm_stats as cs

    ref, p8 = cs.reference_runs(), cs.phase8_runs()
    per_ds = {}
    for ds in ("uci", "wikipedia", "mooc", "reddit"):
        qid = ref[(ds, "TRACE")][0]["qid"]
        rr = {
            "TRACE": cs._align(ref[(ds, "TRACE")], qid),
            "CRAFT-R+A1": cs._align(ref[(ds, "CRAFT-R+A1")], qid),
        }
        for m in ("HKPR", "PARAM_MATCHED"):
            runs = [r for r in p8.get((ds, m), []) if r["seed"] in (0, 1, 2)]
            if runs:
                rr[m] = cs._align(runs, qid)
        lg, lq = cs._trace_rr(
            REPO / "results/phase4_external/runs" / LG_INNER[ds] / "prediction_trace.csv"
        )
        if lq != qid:
            raise ValueError("LocalGlobal query mismatch")
        rr["LocalGlobal"] = lg
        d = p4.load_official_training(ds)
        ev = np.array([int(q.rsplit(":", 1)[1]) for q in qid])
        per_ds[ds] = (rr, recency_rank(d["src"], d["dst"], d["ts"], ev))
    return per_ds, {}


def official_inputs() -> dict:
    import phase8_official as off

    runs: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    with (off.OUT / "official_results.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if int(r["seed"]) not in (0, 1, 2):  # preregistered primary seeds only
                continue
            runs[(r["dataset"], r["method"])].append(
                np.load(REPO / r["run_dir"] / "confirmation_rr.npy")
            )
    per_ds = {}
    for ds in sorted({d for d, _ in runs}):
        d = off.load_official(ds)
        full = d["full"]
        src, dst, ts = (
            np.asarray(getattr(full, n))
            for n in ("src_node_ids", "dst_node_ids", "node_interact_times")
        )
        n_test = len(d["test"].src_node_ids)
        q = np.arange(len(src) - n_test, len(src))
        rr = {m: np.vstack(v).mean(0) for (dd, m), v in runs.items() if dd == ds}
        per_ds[ds] = (rr, recency_rank(src, dst, ts, q))
    return per_ds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=("inner", "official"), required=True)
    a = ap.parse_args()
    per_ds = inner_inputs()[0] if a.scope == "inner" else official_inputs()
    rows = []
    for ds, (rr, (rk, kn)) in per_ds.items():
        n = len(rk)
        for b, m in {"all": np.ones(n, bool), **buckets(rk, kn)}.items():
            if not m.any():
                continue
            row = {
                "scope": a.scope,
                "dataset": ds,
                "bucket": b,
                "share": float(m.mean()),
                "n": int(m.sum()),
            }
            for meth, v in rr.items():
                if len(v) != n:
                    raise ValueError(f"length mismatch {ds} {meth}")
                row[f"mrr_{meth}"] = float(v[m].mean())
            if "HKPR" in rr and "TRACE" in rr:
                row["contrib_HKPR_minus_TRACE"] = float((rr["HKPR"][m] - rr["TRACE"][m]).sum() / n)
            if "HKPR" in rr and "LocalGlobal" in rr:
                row["contrib_HKPR_minus_LocalGlobal"] = float(
                    (rr["HKPR"][m] - rr["LocalGlobal"][m]).sum() / n
                )
            rows.append(row)
    keys = sorted(
        {k for r in rows for k in r},
        key=lambda k: (k not in ("scope", "dataset", "bucket", "share", "n"), k),
    )
    path = OUT / f"bucket_decomposition_{a.scope}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

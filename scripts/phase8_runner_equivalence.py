"""Runner-version equivalence check: replay the VALIDATION stream only with the current runner
and compare with the recorded val_fc_mrr_best of rows scored by older runner versions.
The test partition is never scored, ranked or read by this script beyond what load_official
loads into memory (it is not passed to any scorer)."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"d:/R/graphdriftbench")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
import phase8_official as po  # noqa: E402

ROWS = [
    ("uci", "LocalGlobal", 0),
    ("uci", "TRACE", 0),
    ("wikipedia", "TRACE", 0),
    ("wikipedia", "LocalGlobal", 0),
    ("mooc", "TRACE", 0),
    ("mooc", "TRACE", 1),
]


def replay(dataset: str, method: str, seed: int) -> float:
    d = po.load_official(dataset)
    full = d["full"]
    cand = np.unique(po._arr(full, "dst_node_ids"))
    tr = d["train"]
    tr_src, tr_dst, tr_t = (
        po._arr(tr, n) for n in ("src_node_ids", "dst_node_ids", "node_interact_times")
    )
    if method == "LocalGlobal":
        from gdb.models.recency_baselines import LocalGlobalRecency

        model = LocalGlobalRecency(len(po._arr(full, "src_node_ids")))
        model.update(tr_src, tr_dst, tr_t)
        scorer = lambda s, _t: model.score(s, np.broadcast_to(cand, (len(s), len(cand))))  # noqa: E731
        updater = lambda s, y, t: model.update(s, y, t)  # noqa: E731
    else:
        tp = Path(r"D:\R\external\trace-tgb\candidates\h1-link\cand.py")
        spec = importlib.util.spec_from_file_location("official_trace_h1", tp)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        source_ids = np.unique(po._arr(full, "src_node_ids"))
        off = len(source_ids)
        meta = {"min_dst": off, "max_dst": off + len(cand) - 1, "name": dataset}
        learner = module.H1Link(meta, seed=seed)
        learner.fit(
            {
                "src": np.searchsorted(source_ids, tr_src),
                "dst": np.searchsorted(cand, tr_dst) + off,
                "t": tr_t,
                "w": np.ones(len(tr_src), dtype=np.float32),
            },
            meta,
        )
        score_ids = np.arange(len(cand), dtype=np.int64) + off
        scorer = lambda s, t: learner.score(  # noqa: E731
            np.searchsorted(source_ids, s), t, np.broadcast_to(score_ids, (len(s), len(cand)))
        )
        updater = lambda s, y, t: learner.update(  # noqa: E731
            np.searchsorted(source_ids, s), np.searchsorted(cand, y) + off, t, None
        )
    val_rr, _ = po._stream(d, scorer, updater, "val", cand, None)
    return float(val_rr.mean())


def main() -> None:
    rec = {
        (r["dataset"], r["method"], int(r["seed"])): r
        for r in csv.DictReader(open(po.OUT / "official_results.csv"))
    }
    out = []
    for ds, m, s in ROWS:
        r = rec[(ds, m, s)]
        meta = json.loads((REPO / r["run_dir"] / "metrics.json").read_text())
        v = replay(ds, m, s)
        old = float(r["val_fc_mrr_best"])
        row = {
            "dataset": ds,
            "method": m,
            "seed": s,
            "recorded_runner_sha": meta["official_runner_sha256"][:8],
            "recorded_val_fc": old,
            "replayed_val_fc": v,
            "abs_diff": abs(v - old),
            "bit_identical": v == old,
        }
        print(json.dumps(row), flush=True)
        out.append(row)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Official held-out evaluation of the exploratory HKPR_R (only after official/FREEZE_RESID.json).

This mirrors ``phase8_official.run_neural``'s HKPR path line by line. It uses the runner's own
helpers: the official harness, the single-use test guard ``official_fast_evaluate``, the shared
standard negatives and ``_append_result``. It does not modify ``phase8_official.py``, which the live
queue imports. Protocol: train on official train, select on official validation by full-catalogue
MRR, and score official test once. FC and STD are reported separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
import phase8_official as po  # noqa: E402

FREEZE_RESID = po.OUT / "FREEZE_RESID.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(dataset: str, seed: int) -> dict:
    if not FREEZE_RESID.is_file():
        raise RuntimeError("HKPR_R is not frozen (official/FREEZE_RESID.json missing)")
    freeze = po.verify_freeze(FREEZE_RESID)
    import nl_train_v2 as v2
    import p2_mechaware_adapt as inner
    import phase8_hkpr as p8
    import phase8e_resid as res

    negs, neg_sha = po.standard_negatives(dataset)
    po.STATE.update(test_scored=0, std_rr=None, std_rr_logit=None, negs=negs)
    official_harness = po._make_official_harness()
    saved = (inner.InnerHarness, v2.fast_evaluate, p8.CAMPAIGN, p8.OUT_ROOT)
    inner.InnerHarness = official_harness
    v2.fast_evaluate = po.official_fast_evaluate
    p8.CAMPAIGN, p8.OUT_ROOT = po.CAMPAIGN, po.OUT
    t0 = time.time()
    try:
        res.install(dataset, seed)
        rep = p8.run(
            dataset,
            "HKPR_R",
            seed,
            confirm=True,
            cap_seconds=60 * 3600.0,
            run_max_seconds=8 * 3600.0,
        )
        run_dir = po.OUT / "runs_confirm" / rep["run_id"]
    finally:
        inner.InnerHarness, v2.fast_evaluate, p8.CAMPAIGN, p8.OUT_ROOT = saved
    if po.STATE["test_scored"] != 1 or po.STATE["std_rr"] is None:
        raise RuntimeError("official test was not scored exactly once")
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    fc_rr = np.load(run_dir / "confirmation_rr.npy")
    std_rr = po.STATE["std_rr"]
    np.save(run_dir / "test_std_rr.npy", std_rr)
    np.save(run_dir / "test_std_logit_rr.npy", po.STATE["std_rr_logit"])
    m.update(
        {
            "method": "HKPR_R",
            "exploratory": True,
            "protocol": "official_70_15_15_train_select_on_val_test_once",
            "split": "official CRAFT loader chronological 70/15/15 event-count split",
            "official_test_labels_used": True,
            "official_test_partition_scored": True,
            "official_test_scored_times": po.STATE["test_scored"],
            "official_validation_labels_used": True,
            "official_validation_role": "checkpoint selection only",
            "official_test_partition_exposed_to_model": "only as revealed history strictly before each query",
            "official_note": "selection_* fields refer to the official validation split; confirmation_* fields to the official test split",
            "test_fc_mrr": float(fc_rr.mean()),
            "test_std_mrr": float(std_rr.mean()),
            "test_std_logit_mrr": float(po.STATE["std_rr_logit"].mean()),
            "val_fc_mrr_best": m.get("selection_mrr_best"),
            "standard_negatives_sha256": neg_sha,
            "freeze_sha256": freeze,
            "official_runner_sha256": _sha(Path(po.__file__)),
            "phase8e_official_sha256": _sha(Path(__file__)),
            "phase8e_source_sha256": _sha(Path(res.__file__)),
            "wall_seconds_total": time.time() - t0,
        }
    )
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    po._append_result(m, run_dir)
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=("uci", "wikipedia", "mooc", "reddit"))
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    m = run(a.dataset, a.seed)
    print(
        json.dumps(
            {
                k: m.get(k)
                for k in (
                    "dataset",
                    "method",
                    "seed",
                    "test_fc_mrr",
                    "test_std_mrr",
                    "val_fc_mrr_best",
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

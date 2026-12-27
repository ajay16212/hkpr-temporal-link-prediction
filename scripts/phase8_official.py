r"""Official held-out evaluation of the frozen Phase 8 methods (approved 2026-12-20).

Protocol (fixed before any official validation/test event is read; see official/PROTOCOL.md):

* Split: the CRAFT loader's official chronological 70/15/15 event-count split.
* Neural methods train on official train only, select the checkpoint by full-catalogue MRR on the
  whole official validation split (same early-stopping rule as the frozen configuration), and the
  official test split is scored **exactly once**, after training, with the selected checkpoint.
  A guard in :func:`official_fast_evaluate` raises if test is touched twice or before selection ends.
* History for scoring a query at time :math:`t` is every event of the official stream strictly before
  :math:`t` (standard streaming evaluation; true labels of earlier events are revealed).
* Two metrics from the *same* scores, never mixed in one comparison:

  - **FC (full catalogue)**: candidates = every destination identity in the dataset (transductive node
    vocabulary, as CRAFT's own negative sampler); mid-rank reciprocal rank
    :math:`1/(1+\#\{s_c>s_+\}+\tfrac12\#\{c\neq +: s_c=s_+\})`.
  - **STD (CRAFT reference benchmark)**: 100 negatives per test event drawn exactly as CRAFT's
    ``evaluate_model_link_prediction_multi_negs`` (``NegativeEdgeSampler(full, seed=2)``, reset, time-
    collision check with the full neighbour sampler); scores are ``sigmoid`` of float32 logits, as in
    ``CRAFT.predict``; the same mid-rank rule as ``tgb_seq`` ``Evaluator``.  Negatives are precomputed
    once per dataset and are identical for every method.

The frozen sources are verified against ``official/FREEZE.json`` before anything is loaded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

OUT = REPO / "results" / "phase8_hkpr" / "official"
CAMPAIGN = "phase8_official_2026-12-21"
NUM_NEGS = 100
DATASETS = ("uci", "wikipedia", "mooc", "reddit")
NEURAL = ("HKPR", "PARAM_MATCHED", "CRAFT-R+A1", "HKPR_RXM")
HEURISTIC = ("TRACE", "LocalGlobal")

STATE: dict[str, Any] = {"test_scored": 0, "std_rr": None, "std_rr_logit": None, "negs": None}


# ---------------------------------------------------------------------------
# Freeze verification
# ---------------------------------------------------------------------------
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_freeze(extra_freeze: Path | None = None) -> dict[str, str]:
    """Abort unless every frozen file matches its recorded sha256 (and the freeze file is intact)."""
    out = {}
    for fz in [OUT / "FREEZE.json"] + ([extra_freeze] if extra_freeze else []):
        digest_file = fz.with_suffix(".sha256")
        want = digest_file.read_text(encoding="utf-8").split()[0]
        if _sha(fz) != want:
            raise RuntimeError(f"{fz.name} was modified after it was written")
        rec = json.loads(fz.read_text(encoding="utf-8"))
        bad = [f for f, h in rec["files"].items() if not Path(f).is_file() or _sha(Path(f)) != h]
        if bad:
            raise RuntimeError(f"frozen sources changed since {fz.name}: {bad}")
        out[fz.name] = want
    return out


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_official(dataset: str) -> dict[str, Any]:
    """Official full/train/val/test arrays through the unchanged CRAFT loader."""
    import score_craft_backend as score

    args = score.build_args(dataset, "CRAFT", 0, 0, [])
    cwd = score._in_craft_root()
    try:
        from utils.DataLoader import get_link_prediction_data
        from utils.utils import NegativeEdgeSampler, get_neighbor_sampler

        _nf, _ef, full, train, val, test, *_ = get_link_prediction_data(
            dataset_name=dataset,
            dataset_path=args.dataset_path,
            use_edge_feat=args.use_edge_feat,
            use_node_feat=args.use_node_feat,
            logger=logging.getLogger("official"),
        )
        sampler = get_neighbor_sampler(
            data=full,
            sample_neighbor_strategy=args.sample_neighbor_strategy,
            time_scaling_factor=args.time_scaling_factor,
            seed=1,
        )
    finally:
        os.chdir(cwd)
    d = {"dataset": dataset, "full": full, "train": train, "val": val, "test": test}
    d["sampler"] = sampler
    d["NegativeEdgeSampler"] = NegativeEdgeSampler
    _check_split(d)
    return d


def _arr(data: Any, name: str) -> np.ndarray:
    return np.asarray(getattr(data, name))


def _check_split(d: dict[str, Any]) -> None:
    full, parts = d["full"], (d["train"], d["val"], d["test"])
    for name in ("src_node_ids", "dst_node_ids", "node_interact_times", "edge_ids"):
        cat = np.concatenate([_arr(p, name) for p in parts])
        if not np.array_equal(cat, _arr(full, name)):
            raise RuntimeError(f"official splits do not partition the full stream ({name})")
    t = [_arr(p, "node_interact_times") for p in parts]
    if not (t[0].max() <= t[1].min() and t[1].max() <= t[2].min()):
        raise RuntimeError("official splits are not chronological")
    if np.any(np.diff(_arr(full, "node_interact_times")) < 0):
        raise RuntimeError("full stream is not time-ordered")


def standard_negatives(dataset: str, d: dict[str, Any] | None = None) -> tuple[np.ndarray, str]:
    """CRAFT reference test negatives ``(n_test, 100)`` node ids; cached and hashed."""
    neg_dir = OUT / "negatives"
    neg_dir.mkdir(parents=True, exist_ok=True)
    path = neg_dir / f"{dataset}_test_negs_seed2.npy"
    if path.is_file():
        negs = np.load(path)
        return negs, _sha(path)
    d = d or load_official(dataset)
    full, test = d["full"], d["test"]
    ns = d["NegativeEdgeSampler"](
        src_node_ids=_arr(full, "src_node_ids"), dst_node_ids=_arr(full, "dst_node_ids"), seed=2
    )
    ns.reset_random_state()
    negs = ns.sample_with_time_collision_check(
        NUM_NEGS, _arr(test, "src_node_ids"), _arr(test, "node_interact_times"), d["sampler"]
    )
    negs = np.asarray(negs, dtype=np.int64)
    if negs.shape != (len(_arr(test, "src_node_ids")), NUM_NEGS):
        raise RuntimeError(f"unexpected negative shape {negs.shape}")
    np.save(path, negs)
    return negs, _sha(path)


def midrank(pos: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Mid-rank reciprocal rank of ``pos`` (B,) against ``cand`` (B, K) that EXCLUDES the positive."""
    p = np.asarray(pos).reshape(-1, 1)
    gt = (cand > p).sum(1)
    ge = (cand >= p).sum(1)
    return 1.0 / (0.5 * (gt + ge) + 1.0)


# ---------------------------------------------------------------------------
# Neural methods: harness + single-use test evaluator
# ---------------------------------------------------------------------------
def _make_official_harness():
    import nl_train as base
    from csx_train import Harness as OriginalHarness

    class OfficialHarness(OriginalHarness):
        """Official train for fitting, official validation for selection, official test scored once."""

        def __init__(
            self, dataset, arm, seed, gpu, args_extra, max_seconds, exch_heads, n_neg_sample=0
        ):
            captured: dict[str, Any] = {}
            cwd = base._in_craft_root()
            try:
                import utils.DataLoader as data_loader

                original_loader = data_loader.get_link_prediction_data

                def capturing_loader(*a, **k):
                    out = original_loader(*a, **k)
                    captured["test"] = out[5]
                    return out

                data_loader.get_link_prediction_data = capturing_loader
                try:
                    super().__init__(
                        dataset, arm, seed, gpu, args_extra, max_seconds, exch_heads, n_neg_sample
                    )
                finally:
                    data_loader.get_link_prediction_data = original_loader
                from utils.DataLoader import Data

                val, test = self.val_data, captured["test"]
                _check_split(
                    {"full": self.full_data, "train": self.train_data, "val": val, "test": test}
                )
                cat = {
                    n: np.concatenate([_arr(val, n), _arr(test, n)])
                    for n in (
                        "src_node_ids",
                        "dst_node_ids",
                        "node_interact_times",
                        "edge_ids",
                        "labels",
                    )
                }
                self.val_data = Data(
                    src_node_ids=cat["src_node_ids"],
                    dst_node_ids=cat["dst_node_ids"],
                    node_interact_times=cat["node_interact_times"],
                    edge_ids=cat["edge_ids"],
                    labels=cat["labels"],
                )
            finally:
                os.chdir(cwd)
            n_val, n_test = len(_arr(val, "src_node_ids")), len(_arr(test, "src_node_ids"))
            self.official_n_val, self.official_n_test = n_val, n_test
            # offset of val_data inside full_data (used by the trace writer for full-stream indices;
            # in traces the inherited label "official_train_event:<i>" therefore means full-stream event i)
            self.inner_fit_end = len(_arr(self.train_data, "src_node_ids"))
            self.inner_select_end = n_val
            self.va = slice(0, n_val)
            self.vb = slice(n_val, n_val + n_test)
            self.cat_train = np.unique(_arr(self.train_data, "dst_node_ids"))
            self.cat_full = np.unique(_arr(self.full_data, "dst_node_ids"))
            self.cat_index = {int(c): i for i, c in enumerate(self.cat_train)}

    return OfficialHarness


def official_fast_evaluate(fd, sel, infer_batch: int = 64, want_rr: bool = False):
    """``nl_fast.fast_evaluate`` (FC, mid-rank) plus a single-use guard and the STD metric on test."""
    import torch

    h = fd.h
    sel = np.asarray(sel)
    on_test = bool(sel.size) and int(sel.max()) >= h.vb.start
    if on_test:
        if int(sel.min()) < h.vb.start:
            raise RuntimeError("an evaluation call mixed validation and test queries")
        if not want_rr or STATE["test_scored"] > 0:
            raise RuntimeError("official test may be scored exactly once, after selection")
        if len(sel) != h.vb.stop - h.vb.start or int(sel[0]) != h.vb.start:
            raise RuntimeError("official test must be scored in full and in order")
        STATE["test_scored"] += 1
        negs = STATE["negs"]
        if negs is None or len(negs) != len(sel):
            raise RuntimeError("standard negatives missing or misaligned")
        neg_idx_all = np.searchsorted(h.cat_full, negs)
        if np.any(h.cat_full[np.minimum(neg_idx_all, len(h.cat_full) - 1)] != negs):
            raise RuntimeError("a standard negative is outside the full catalogue")
        neg_idx_all = torch.from_numpy(neg_idx_all).to(fd.dev)
        std = np.empty(len(sel), np.float64)
        std_logit = np.empty(len(sel), np.float64)
    vd = h.val_data
    dst = np.asarray(vd.dst_node_ids)[sel]
    ti_all = torch.from_numpy(np.searchsorted(h.cat_full, dst)).to(fd.dev)
    sel_t = torch.from_numpy(sel.astype(np.int64)).to(fd.dev)
    h.model.eval()
    rr = np.empty(len(sel), np.float64)
    with torch.no_grad():
        for s in range(0, len(sel), infer_batch):
            e = min(s + infer_batch, len(sel))
            ev = sel_t[s:e]
            cand = fd.cat_full[None, :].expand(e - s, -1)
            z = fd.logits_val(ev, cand)
            ti = ti_all[s:e]
            p = z.gather(1, ti[:, None])
            gt = (z > p).sum(1).double()
            eq = (z == p).sum(1).double() - 1.0
            rr[s:e] = (1.0 / (1.0 + gt + 0.5 * eq)).cpu().numpy()
            if on_test:
                zn = z.gather(1, neg_idx_all[s:e])
                pr, nr = torch.sigmoid(p.float()), torch.sigmoid(zn.float())
                std[s:e] = midrank(pr.cpu().numpy()[:, 0], nr.cpu().numpy())
                std_logit[s:e] = midrank(p.cpu().numpy()[:, 0], zn.cpu().numpy())
    if on_test:
        STATE["std_rr"], STATE["std_rr_logit"] = std, std_logit
    return rr if want_rr else float(rr.mean())


def run_neural(dataset: str, method: str, seed: int) -> dict[str, Any]:
    freeze = verify_freeze(OUT / "FREEZE_RXM.json" if method == "HKPR_RXM" else None)
    import nl_train as base
    import nl_train_v2 as v2
    import p2_mechaware_adapt as inner
    import phase8_hkpr as p8
    import run_matched_baseline_phase as runner

    negs, neg_sha = standard_negatives(dataset)
    STATE.update(test_scored=0, std_rr=None, std_rr_logit=None, negs=negs)
    official_harness = _make_official_harness()
    saved = (inner.InnerHarness, v2.fast_evaluate, p8.CAMPAIGN, p8.OUT_ROOT)
    inner.InnerHarness = official_harness
    v2.fast_evaluate = official_fast_evaluate
    p8.CAMPAIGN, p8.OUT_ROOT = CAMPAIGN, OUT
    t0 = time.time()
    try:
        if method in ("HKPR", "PARAM_MATCHED"):
            rep = p8.run(
                dataset,
                method,
                seed,
                confirm=True,
                cap_seconds=60 * 3600.0,
                run_max_seconds=8 * 3600.0,
            )
            run_dir = OUT / "runs_confirm" / rep["run_id"]
        elif method == "HKPR_RXM":
            import phase8c_rxm as rxm

            rxm.install()
            rep = p8.run(
                dataset,
                "HKPR_RXM",
                seed,
                confirm=True,
                cap_seconds=60 * 3600.0,
                run_max_seconds=8 * 3600.0,
            )
            run_dir = OUT / "runs_confirm" / rep["run_id"]
        elif method == "CRAFT-R+A1":
            runner.CAMPAIGN, runner.CAP_S = CAMPAIGN, 60 * 3600.0
            runner.GPU_ROOT, runner.RAW_ROOT = OUT / "gpu", OUT / "runs_confirm"
            rep = runner.run_one(
                dataset=dataset,
                architecture="CRAFT-R",
                mode="full_listwise",
                seed=seed,
                max_epochs=120 if dataset == "mooc" else 100,
                run_max_seconds=8 * 3600.0,
                screen_only=False,
                patience=10,
            )
            run_dir = OUT / "runs_confirm" / rep["run_id"]
        else:
            raise ValueError(method)
    finally:
        inner.InnerHarness, v2.fast_evaluate, p8.CAMPAIGN, p8.OUT_ROOT = saved
        _ = base
    if STATE["test_scored"] != 1 or STATE["std_rr"] is None:
        raise RuntimeError("official test was not scored exactly once")
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    fc_rr = np.load(run_dir / "confirmation_rr.npy")
    std_rr = STATE["std_rr"]
    np.save(run_dir / "test_std_rr.npy", std_rr)
    np.save(run_dir / "test_std_logit_rr.npy", STATE["std_rr_logit"])
    m.update(
        {
            "method": method,
            "protocol": "official_70_15_15_train_select_on_val_test_once",
            "split": "official CRAFT loader chronological 70/15/15 event-count split",
            "official_test_labels_used": True,
            "official_test_partition_scored": True,
            "official_test_scored_times": STATE["test_scored"],
            "official_validation_labels_used": True,
            "official_validation_role": "checkpoint selection only",
            "official_test_partition_exposed_to_model": "only as revealed history strictly before each query",
            "official_note": "selection_* fields refer to the official validation split; confirmation_* fields to the official test split",
            "test_fc_mrr": float(fc_rr.mean()),
            "test_std_mrr": float(std_rr.mean()),
            "test_std_logit_mrr": float(STATE["std_rr_logit"].mean()),
            "val_fc_mrr_best": m.get("selection_mrr_best"),
            "standard_negatives_sha256": neg_sha,
            "freeze_sha256": freeze,
            "official_runner_sha256": _sha(Path(__file__)),
            "wall_seconds_total": time.time() - t0,
        }
    )
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    _append_result(m, run_dir)
    return m


# ---------------------------------------------------------------------------
# Heuristic methods (CPU)
# ---------------------------------------------------------------------------
def _stream(
    d: dict[str, Any], scorer, updater, part: str, cand: np.ndarray, neg_idx: np.ndarray | None
):
    """Score each timestamp group of ``part`` against ``cand`` before revealing it.

    Returns FC reciprocal ranks and, when ``neg_idx`` (catalogue indices, ``(n, 100)``) is given,
    the STD reciprocal ranks computed from the same score rows.
    """
    data = d[part]
    src, dst, ts = (_arr(data, n) for n in ("src_node_ids", "dst_node_ids", "node_interact_times"))
    pos_idx = np.searchsorted(cand, dst)
    if np.any(cand[pos_idx] != dst):
        raise RuntimeError("positive missing from the full catalogue")
    rr = np.empty(len(src))
    std = np.empty(len(src)) if neg_idx is not None else None
    lo = 0
    while lo < len(src):
        hi = lo + 1
        while hi < len(src) and ts[hi] == ts[lo]:
            hi += 1
        sc = scorer(src[lo:hi], ts[lo:hi])
        rows = np.arange(hi - lo)
        p = sc[rows, pos_idx[lo:hi]]
        rr[lo:hi] = 1.0 / (1.0 + (sc > p[:, None]).sum(1) + 0.5 * ((sc == p[:, None]).sum(1) - 1))
        if std is not None:
            std[lo:hi] = midrank(p, sc[rows[:, None], neg_idx[lo:hi]])
        updater(src[lo:hi], dst[lo:hi], ts[lo:hi])
        lo = hi
    return rr, std


def run_heuristic(dataset: str, method: str, seed: int) -> dict[str, Any]:
    freeze = verify_freeze()
    d = load_official(dataset)
    negs, neg_sha = standard_negatives(dataset, d)
    full = d["full"]
    cand = np.unique(_arr(full, "dst_node_ids"))
    t0 = time.time()
    tr = d["train"]
    tr_src, tr_dst, tr_t = (
        _arr(tr, n) for n in ("src_node_ids", "dst_node_ids", "node_interact_times")
    )
    if method == "LocalGlobal":
        from gdb.models.recency_baselines import LocalGlobalRecency

        model = LocalGlobalRecency(len(_arr(full, "src_node_ids")))
        model.update(tr_src, tr_dst, tr_t)

        def scorer(s, _t):
            return model.score(s, np.broadcast_to(cand, (len(s), len(cand))))

        def updater(s, y, t):
            model.update(s, y, t)

        n_params = 0
    elif method == "TRACE":
        import importlib.util

        tp = Path(r"D:\R\external\trace-tgb\candidates\h1-link\cand.py")
        spec = importlib.util.spec_from_file_location("official_trace_h1", tp)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        source_ids = np.unique(_arr(full, "src_node_ids"))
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

        def scorer(s, t):
            return learner.score(
                np.searchsorted(source_ids, s), t, np.broadcast_to(score_ids, (len(s), len(cand)))
            )

        def updater(s, y, t):
            learner.update(np.searchsorted(source_ids, s), np.searchsorted(cand, y) + off, t, None)

        n_params = int(len(learner.w))
    else:
        raise ValueError(method)
    neg_idx = np.searchsorted(cand, negs)
    if np.any(cand[np.minimum(neg_idx, len(cand) - 1)] != negs):
        raise RuntimeError("a standard negative is outside the full catalogue")
    val_rr, _ = _stream(d, scorer, updater, "val", cand, None)
    test_rr, std_rr = _stream(d, scorer, updater, "test", cand, neg_idx)
    run_dir = OUT / "runs_heuristic" / f"{dataset}_{method}_s{seed}_{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=False)
    np.save(run_dir / "confirmation_rr.npy", test_rr)
    np.save(run_dir / "test_std_rr.npy", std_rr)
    m = {
        "run_id": run_dir.name,
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "protocol": "official_70_15_15_fit_on_train_stream_val_then_test",
        "selection": "none (no hyperparameters selected); validation streamed for state only",
        "val_fc_mrr_best": float(val_rr.mean()),
        "test_fc_mrr": float(test_rr.mean()),
        "test_std_mrr": float(std_rr.mean()),
        "candidate_count": int(len(cand)),
        "test_queries": int(len(test_rr)),
        "parameter_count": n_params,
        "wall_seconds_total": time.time() - t0,
        "standard_negatives_sha256": neg_sha,
        "freeze_sha256": freeze,
        "official_runner_sha256": _sha(Path(__file__)),
        "official_test_scored_times": 1,
    }
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    _append_result(m, run_dir)
    return m


# ---------------------------------------------------------------------------
def _append_result(m: dict[str, Any], run_dir: Path) -> None:
    path = OUT / "official_results.csv"
    tr = m.get("training", {}) or {}
    row = {
        "dataset": m["dataset"],
        "method": m["method"],
        "seed": m["seed"],
        "test_fc_mrr": m["test_fc_mrr"],
        "test_std_mrr": m["test_std_mrr"],
        "val_fc_mrr_best": m.get("val_fc_mrr_best"),
        "epochs": tr.get("epochs"),
        "stopped_by": tr.get("stopped_by"),
        "converged": (m.get("convergence") or {}).get("converged"),
        "train_seconds": tr.get("train_seconds"),
        "peak_vram_mib": tr.get("peak_vram_mib"),
        "parameters": tr.get("parameters", m.get("parameter_count")),
        "run_dir": str(run_dir.relative_to(REPO)) if run_dir.is_relative_to(REPO) else str(run_dir),
    }
    new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--method", required=True, choices=NEURAL + HEURISTIC + ("NEGATIVES",))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.method == "NEGATIVES":
        verify_freeze()
        negs, h = standard_negatives(a.dataset)
        print(json.dumps({"dataset": a.dataset, "shape": list(negs.shape), "sha256": h}))
        return 0
    fn = run_heuristic if a.method in HEURISTIC else run_neural
    m = fn(a.dataset, a.method, a.seed)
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

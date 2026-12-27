r"""Development-only score dump for the Phase 8d opinion-pool probe (CPU; no training).

Loads the inner-protocol HKPR checkpoints (fit on the inner fit block, selected on the
selection block, ``results/phase8_hkpr/runs_confirm``) and writes full-catalogue logits on the
inner **selection** (``va``) and **confirmation** (``vb``) blocks. It also fits TRACE (h1-link) on
the inner fit block and streams the same two blocks with per-timestamp-group reveal, writing its
linear scores.

Data scope: the inner harness holds only the official *train* split (inner 70/15/15). Official
validation/test are never loaded. The GPU is not used (``CUDA_VISIBLE_DEVICES=-1``), and no GPU
lock is taken, so the running official queue is unaffected.

Sanity checks: the HKPR rr recomputed from the dumped logits on ``vb`` must match the recorded
``confirmation_mrr`` (CPU and GPU float noise is reported, not hidden). TRACE uses the same
full-catalogue mid-rank rule.

Rank rule (both): :math:`\mathrm{rank}=1+\#\{c:s_c>s_{c^+}\}+\tfrac12(\#\{c:s_c=s_{c^+}\}-1)`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import phase8_hkpr as p8  # noqa: E402
import run_matched_baseline_phase as runner  # noqa: E402

RUNS = REPO / "results" / "phase8_hkpr" / "runs_confirm"
OUT = REPO / "results" / "phase8_hkpr" / "dev_pool"
TRACE_PATH = Path(r"D:\R\external\trace-tgb\candidates\h1-link\cand.py")


class _StubGuard:
    run_id = "phase8d_dev_scores_cpu"

    def beat(self, *a, **k) -> None:  # inference only: never called
        pass

    def remaining_s(self) -> float:
        return 1e9


def find_run(dataset: str, method: str, seed: int) -> Path:
    hits = []
    for d in RUNS.iterdir():
        p = d / "metrics.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        if (m.get("dataset"), m.get("method"), m.get("seed")) == (dataset, method, seed):
            hits.append(d)
    if len(hits) != 1:
        raise RuntimeError(f"expected one run for {dataset}/{method}/s{seed}, found {hits}")
    return hits[0]


def build_trainer(dataset: str, seed: int, arm: str = "HKPR"):
    """Construct the exact Phase 8 trainer (inner harness, CRAFT-R, HKPR) without training."""
    runner.base.Harness = runner.inner.InnerHarness
    runner.base.VARIANTS["CRAFT"] = runner.VARIANTS["CRAFT-R"]
    runner.CAMPAIGN = p8.CAMPAIGN
    p8.ACTIVE_ARM = arm
    p8.BASE_PHASE_TRAINER = runner.PhaseFastTrainer
    args = argparse.Namespace(
        dataset=dataset,
        mode="full_listwise",
        k=16,
        seed=seed,
        gpu=0,
        max_epochs=1,
        patience=8,
        min_delta=5e-4,
        val_a_max=0,
        epoch_max_seconds=900.0,
        run_max_seconds=3600.0,
        max_steps_per_epoch=0,
        infer_batch=64,
        alpha=runner.ALPHA[dataset],
        rho=0.02,
        no_assert=True,
        skip_val_b=False,
        tag="_phase8d_dev_scores",
    )
    return p8.Phase8FastTrainer(args, _StubGuard())


def midrank_rr(scores: np.ndarray, pos: np.ndarray) -> np.ndarray:
    p = scores[np.arange(len(pos)), pos][:, None]
    gt = (scores > p).sum(1)
    eq = (scores == p).sum(1) - 1
    return 1.0 / (1.0 + gt + 0.5 * eq)


def hkpr_logits(tr, sl: slice, batch: int = 64) -> np.ndarray:
    fd, h = tr.fd, tr.h
    h.model.eval()
    out = np.empty((sl.stop - sl.start, len(h.cat_full)), np.float32)
    with torch.no_grad():
        for s in range(sl.start, sl.stop, batch):
            e = min(s + batch, sl.stop)
            ev = torch.arange(s, e, dtype=torch.long)
            cand = fd.cat_full[None, :].expand(e - s, -1)
            out[s - sl.start : e - sl.start] = fd.logits_val(ev, cand).float().cpu().numpy()
    return out


def trace_scores(h, seed: int, dataset: str) -> dict[str, np.ndarray]:
    """Fit TRACE on the inner fit block; stream va then vb with per-timestamp reveal."""
    spec = importlib.util.spec_from_file_location("phase8d_trace_h1", TRACE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    full, tr, vd = h.full_data, h.train_data, h.val_data
    cand = np.asarray(h.cat_full, np.int64)
    source_ids = np.unique(np.asarray(full.src_node_ids))
    off = len(source_ids)
    meta = {"min_dst": off, "max_dst": off + len(cand) - 1, "name": dataset}
    learner = module.H1Link(meta, seed=seed)
    learner.fit(
        {
            "src": np.searchsorted(source_ids, np.asarray(tr.src_node_ids)),
            "dst": np.searchsorted(cand, np.asarray(tr.dst_node_ids)) + off,
            "t": np.asarray(tr.node_interact_times, np.float64),
            "w": np.ones(len(tr.src_node_ids), np.float32),
        },
        meta,
    )
    score_ids = np.arange(len(cand), dtype=np.int64) + off
    src = np.asarray(vd.src_node_ids)
    dst = np.asarray(vd.dst_node_ids)
    ts = np.asarray(vd.node_interact_times, np.float64)
    out = {}
    for name, sl in (("va", h.va), ("vb", h.vb)):
        S = np.empty((sl.stop - sl.start, len(cand)), np.float32)
        lo = sl.start
        while lo < sl.stop:
            hi = lo + 1
            while hi < sl.stop and ts[hi] == ts[lo]:
                hi += 1
            s_idx = np.searchsorted(source_ids, src[lo:hi])
            S[lo - sl.start : hi - sl.start] = learner.score(
                s_idx, ts[lo:hi], np.broadcast_to(score_ids, (hi - lo, len(cand)))
            )
            learner.update(s_idx, np.searchsorted(cand, dst[lo:hi]) + off, ts[lo:hi], None)
            lo = hi
        out[name] = S
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=("uci", "wikipedia", "mooc", "reddit"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    for seed in a.seeds:
        run = find_run(a.dataset, "HKPR", seed)
        rec = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        tr = build_trainer(a.dataset, seed)
        h = tr.h
        state = torch.load(run / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        h.model.load_state_dict(state)
        vd_dst = np.asarray(h.val_data.dst_node_ids)
        pos = np.searchsorted(np.asarray(h.cat_full), vd_dst)
        assert np.all(np.asarray(h.cat_full)[pos] == vd_dst)
        stem = OUT / f"{a.dataset}_s{seed}"
        np.save(f"{stem}_pos_va.npy", pos[h.va])
        np.save(f"{stem}_pos_vb.npy", pos[h.vb])
        np.save(f"{stem}_src_va.npy", np.asarray(h.val_data.src_node_ids)[h.va])
        np.save(f"{stem}_src_vb.npy", np.asarray(h.val_data.src_node_ids)[h.vb])
        for name, sl in (("va", h.va), ("vb", h.vb)):
            z = hkpr_logits(tr, sl)
            np.save(f"{stem}_HKPR_{name}.npy", z)
            rr = midrank_rr(z, pos[sl])
            log.append(
                {
                    "dataset": a.dataset,
                    "seed": seed,
                    "method": "HKPR",
                    "block": name,
                    "mrr_cpu": float(rr.mean()),
                    "recorded": rec["selection_mrr_best"]
                    if name == "va"
                    else rec["confirmation_mrr"],
                    "run_id": run.name,
                }
            )
            print(json.dumps(log[-1]), flush=True)
        tsc = trace_scores(h, seed, a.dataset)
        for name, sl in (("va", h.va), ("vb", h.vb)):
            np.save(f"{stem}_TRACE_{name}.npy", tsc[name])
            rr = midrank_rr(tsc[name], pos[sl])
            log.append(
                {
                    "dataset": a.dataset,
                    "seed": seed,
                    "method": "TRACE",
                    "block": name,
                    "mrr_cpu": float(rr.mean()),
                    "recorded": None,
                    "run_id": None,
                }
            )
            print(json.dumps(log[-1]), flush=True)
        meta = {
            "n_va": h.va.stop - h.va.start,
            "n_vb": h.vb.stop - h.vb.start,
            "n_cand": int(len(h.cat_full)),
            "va": [h.va.start, h.va.stop],
            "vb": [h.vb.start, h.vb.stop],
        }
        Path(f"{stem}_meta.json").write_text(json.dumps(meta))
        del tr, h, state
    p = OUT / f"dump_log_{a.dataset}.jsonl"
    with p.open("a", encoding="utf-8") as f:
        for r in log:
            f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

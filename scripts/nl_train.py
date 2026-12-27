r"""Negative-learning trainer: one code path for every arm, under the GPU lock and a hard budget.

Modes (all pairwise BPR on the faithful CRAFT architecture unless noted):

======== ====================================================================== ==========================
mode     negatives per query                                                    role
======== ====================================================================== ==========================
single   1, CRAFT's own sampler                                                 A0, CRAFT as published
uniform  K uniform without replacement                                          multi-negative baseline
selfadv  K uniform, weights softmax(alpha*s)                                    hard negative (score based)
histmix  K/2 from the source's history + K/2 uniform, unweighted (biased)       hard negative (temporal)
csnis    K causal-stratified, Neyman allocation, unbiased weights               proposed
full_bpr all |C|-1                                                              A0b, full-catalogue BPR
full_listwise all |C|, softmax cross-entropy                                    A1
======== ====================================================================== ==========================

Protocol: chronological; val-A (first ``val_select_frac`` of validation) selects the epoch, val-B (the rest)
is reported and never selected on; **the test split is never opened**. val-A selection may use a deterministic
stride subsample (``--val_a_max``) when val-A is large; val-B is always the full set.

Convergence (ledger L78). Patience counts epochs without a val-A gain of ``min_delta``. A run is
``converged`` iff it stopped on patience; runs stopped by the epoch cap, the time cap or the campaign budget
are flagged ``converged = false`` and are excluded from promotion contrasts by ``nl_summary.py``.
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
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from craft_baseline_config import VARIANTS  # noqa: E402
from csx_train import Harness, block_ci, evaluate, strata  # noqa: E402
from gdb.cl.neg_sampling import (  # noqa: E402
    OnlineStratumScale,
    causal_strata,
    draw_history_mix,
    draw_stratified,
    draw_uniform,
    history_bitmap,
    neyman_allocation,
    popularity_snapshots,
    snapshot_ids,
    weighted_bpr,
)
from gdb.utils.gpu_guard import BudgetExhausted, GpuBusy, GpuGuard  # noqa: E402
from score_craft_backend import _in_craft_root  # noqa: E402

OUT = REPO / "results" / "nl"
MODES = ("single", "uniform", "selfadv", "histmix", "csnis", "full_bpr", "full_listwise")
SHORT = {
    "single": "A0",
    "full_bpr": "A0b",
    "full_listwise": "A1",
    "uniform": "UNI",
    "selfadv": "SADV",
    "histmix": "HIST",
    "csnis": "CSNIS",
}
SAMPLED = ("uniform", "selfadv", "histmix", "csnis")
# recorded CRAFT parameter counts (results/sota/comparison_matrix.csv); other datasets have no record
RECORDED_PARAMS = {"mooc": 125314, "uci": 362178}
CHUNK, WINDOW = 256, 4096


def arm_name(mode: str, k: int) -> str:
    return SHORT[mode] + (str(k) if mode in SAMPLED else "")


def file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def convergence(val_a: list[float], patience: int, stopped_by: str, min_delta: float) -> dict:
    """Convergence diagnostics from the val-A trace (see module docstring)."""
    n = len(val_a)
    best = int(np.argmax(val_a)) if n else -1
    tail = val_a[-min(10, n) :] if n else []
    slope = float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) >= 3 else None
    return {
        "converged": stopped_by == "patience",
        "stopped_by": stopped_by,
        "n_epochs": n,
        "best_epoch": best,
        "epochs_since_best": (n - 1 - best) if n else None,
        "val_a_slope_last10_per_epoch": slope,
        "patience": patience,
        "min_delta": min_delta,
    }


class Trainer:
    """Wraps a :class:`csx_train.Harness` (faithful CRAFT) with the arm-specific negative learning."""

    def __init__(self, args: argparse.Namespace, guard: GpuGuard) -> None:
        import torch

        self.torch = torch
        self.args_ns = args
        self.guard = guard
        extra = [*VARIANTS["CRAFT"].arch_flags(), "--val_select_frac", "0.5"]
        self.h = Harness(args.dataset, "A0_bpr", args.seed, args.gpu, extra, 1e9, 2, 0)
        h = self.h
        self.dev = h.args.device
        if args.dataset in RECORDED_PARAMS and not args.no_assert:
            assert h.n_params == RECORDED_PARAMS[args.dataset], (
                f"NOT FAITHFUL: {h.n_params} params vs recorded CRAFT {RECORDED_PARAMS[args.dataset]}"
            )
        self.C = int(h.cat_train.size)
        td = h.train_data
        self.dst_idx = np.searchsorted(h.cat_train, td.dst_node_ids)
        assert np.all(h.cat_train[self.dst_idx] == td.dst_node_ids)
        assert np.all(np.diff(td.node_interact_times) >= 0), "train events must be chronological"
        self.gen = torch.Generator(device=self.dev).manual_seed(args.seed * 7919 + 13)
        self.Hbit = self.pop = self.snap = None
        self.scale: OnlineStratumScale | None = None
        t0 = time.time()
        if args.mode in ("histmix", "csnis"):
            self.Hbit = history_bitmap(
                td.src_node_ids, self.dst_idx, td.node_interact_times, self.C
            )
        if args.mode == "csnis":
            top_m = max(8, round(0.05 * self.C))
            self.pop = popularity_snapshots(self.dst_idx, self.C, CHUNK, WINDOW, top_m)
            self.snap = snapshot_ids(td.node_interact_times, CHUNK)
            self.scale = OnlineStratumScale(3, rho=args.rho, device=self.dev)
        self.precompute_s = time.time() - t0

    # ---------------------------------------------------------------- one optimisation step
    def step(self, ev: np.ndarray) -> tuple:
        torch, h, a = self.torch, self.h, self.args_ns
        td = h.train_data
        src, dst, ts = td.src_node_ids[ev], td.dst_node_ids[ev], td.node_interact_times[ev]
        pos_i = self.dst_idx[ev]
        B = len(ev)
        mode = a.mode
        info: dict = {}
        if mode == "single":
            if h.collision:
                neg = h.neg_sampler.sample_with_time_collision_check(
                    num_negs=1,
                    batch_src_node_ids=src,
                    batch_node_interact_times=ts,
                    neighbor_sampler=h.train_sampler,
                ).flatten()
            else:
                _, neg = h.neg_sampler.sample(size=len(src))
            logits, _ = h._logits(src, ts, np.stack([dst, neg], axis=1), h.train_sampler)
            loss = -torch.log(1e-10 + torch.sigmoid(logits[:, 0] - logits[:, 1])).mean()
            return loss, 2, info
        if mode in ("full_bpr", "full_listwise"):
            cand = np.broadcast_to(h.cat_train[None, :], (B, self.C))
            logits, _ = h._logits(src, ts, cand, h.train_sampler)
            ti = torch.from_numpy(pos_i).to(logits.device)
            if mode == "full_listwise":
                return torch.nn.functional.cross_entropy(logits, ti), self.C, info
            pos = logits.gather(1, ti[:, None])
            mask = torch.ones_like(logits, dtype=torch.bool)
            mask.scatter_(1, ti[:, None], False)
            diff = (pos - logits)[mask].view(B, -1)
            return -torch.log(1e-10 + torch.sigmoid(diff)).mean(), self.C, info

        pos_t = torch.from_numpy(pos_i).to(self.dev)
        notpos = torch.ones(B, self.C, dtype=torch.bool, device=self.dev)
        notpos[torch.arange(B, device=self.dev), pos_t] = False
        Hm = None
        if self.Hbit is not None:
            Hm = torch.from_numpy(self.Hbit[ev]).to(self.dev, non_blocking=True)
        if mode in ("uniform", "selfadv"):
            d = draw_uniform(notpos, a.k, self.gen)
        elif mode == "histmix":
            d = draw_history_mix(Hm, pos_t, a.k, self.gen)
        else:  # csnis
            Pm = torch.from_numpy(self.pop[self.snap[ev]]).to(self.dev, non_blocking=True)
            st = causal_strata(Hm, Pm, pos_t)
            alloc = neyman_allocation(st.sum(2), self.scale.sd, a.k)
            d = draw_stratified(st, alloc, self.gen, weighted=True)
        cand_idx = torch.cat([pos_t[:, None], d.idx], dim=1).cpu().numpy()
        logits, _ = h._logits(src, ts, h.cat_train[cand_idx], h.train_sampler)
        s_pos, s_neg = logits[:, 0], logits[:, 1:]
        w = d.w
        if mode == "selfadv":
            w = torch.softmax(a.alpha * s_neg.detach().masked_fill(~d.valid, float("-inf")), dim=1)
        loss = weighted_bpr(s_pos, s_neg, w * d.valid.float())
        if mode == "csnis":
            g = torch.sigmoid(s_neg.detach() - s_pos.detach()[:, None])
            self.scale.update(g, d)
            info["alloc"] = d.alloc.float().mean(0)
            info["sizes"] = d.sizes.float().mean(0)
        return loss, 1 + d.idx.shape[1], info

    # ---------------------------------------------------------------- one epoch
    def epoch(self, ep: int) -> dict:
        torch, h, a = self.torch, self.h, self.args_ns
        n = len(h.train_data.src_node_ids)
        order = np.random.default_rng(1000 * a.seed + ep).permutation(n)
        h.model.train()
        t0 = time.time()
        tot = torch.zeros((), device=self.dev)
        steps, cands = 0, 0
        alloc_sum = size_sum = None
        for s in range(0, n, h.args.batch_size):
            if a.max_steps_per_epoch and steps >= a.max_steps_per_epoch:
                break
            ev = order[s : s + h.args.batch_size]
            loss, ncand, info = self.step(ev)
            h.opt.zero_grad()
            loss.backward()
            h.opt.step()
            tot += loss.detach()
            steps += 1
            cands += ncand * len(ev)
            if "alloc" in info:
                alloc_sum = info["alloc"] if alloc_sum is None else alloc_sum + info["alloc"]
                size_sum = info["sizes"] if size_sum is None else size_sum + info["sizes"]
            self.guard.beat()
            if steps % 50 == 0 and self.guard.remaining_s() < 45:
                return {"epoch": ep, "budget_stop": True, "steps": steps}
            if time.time() - t0 > a.epoch_max_seconds:
                return {"epoch": ep, "time_stop": True, "steps": steps}
        rec = {
            "epoch": ep,
            "steps": steps,
            "train_loss": float(tot.item() / max(steps, 1)),
            "seconds": round(time.time() - t0, 1),
            "candidates_per_query": cands
            / max(n if not a.max_steps_per_epoch else steps * h.args.batch_size, 1),
        }
        if alloc_sum is not None:
            rec["mean_alloc_HPN"] = [round(x, 3) for x in (alloc_sum / steps).tolist()]
            rec["mean_size_HPN"] = [round(x, 3) for x in (size_sum / steps).tolist()]
            rec["neyman_sd_HPN"] = [round(x, 4) for x in self.scale.sd.tolist()]
        return rec


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", required=True, choices=["mooc", "uci", "wikipedia", "reddit"])
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--k", type=int, default=16, help="negatives per query for sampled modes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max_epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min_delta", type=float, default=5e-4)
    ap.add_argument(
        "--val_a_max",
        type=int,
        default=0,
        help="stride-subsample val-A selection to this many queries",
    )
    ap.add_argument("--epoch_max_seconds", type=float, default=900.0)
    ap.add_argument("--run_max_seconds", type=float, default=5400.0)
    ap.add_argument("--max_steps_per_epoch", type=int, default=0)
    ap.add_argument("--infer_batch", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=1.0, help="self-adversarial temperature")
    ap.add_argument("--rho", type=float, default=0.02, help="EMA rate of the Neyman scale")
    ap.add_argument("--no_assert", action="store_true")
    ap.add_argument(
        "--skip_val_b", action="store_true", help="timing probes only; no val-B, no artifacts"
    )
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    name = arm_name(a.mode, a.k)
    stem = f"{a.dataset}_{name}_s{a.seed}{a.tag}"
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        guard = GpuGuard(f"nl:{stem}").acquire()
    except GpuBusy as e:
        print(f"GPU_BUSY {e}", flush=True)
        return 3
    except BudgetExhausted as e:
        print(f"BUDGET_EXHAUSTED {e}", flush=True)
        return 4
    status, rep = "ok", {}
    try:
        t_start = time.time()
        tr = Trainer(a, guard)
        h = tr.h
        torch = tr.torch
        va_idx = np.arange(h.va.start, h.va.stop)
        if a.val_a_max and len(va_idx) > a.val_a_max:
            va_idx = va_idx[np.linspace(0, len(va_idx) - 1, a.val_a_max).astype(int)]
        rep = {
            "dataset": a.dataset,
            "mode": a.mode,
            "arm": name,
            "k": a.k if a.mode in SAMPLED else None,
            "seed": a.seed,
            "n_params": h.n_params,
            "recorded_params": RECORDED_PARAMS.get(a.dataset),
            "faithful_flags": VARIANTS["CRAFT"].arch_flags(),
            "batch_size": h.args.batch_size,
            "num_neighbors": h.args.num_neighbors,
            "catalogue_train": int(h.cat_train.size),
            "catalogue_full": int(h.cat_full.size),
            "n_train_events": int(len(h.train_data.src_node_ids)),
            "n_val_a_total": h.va.stop - h.va.start,
            "n_val_a_used": int(len(va_idx)),
            "n_val_b": h.vb.stop - h.vb.start,
            "test_data_opened": False,
            "selection": "val-A full-catalogue MRR (stride subsample if val_a_max)",
            "code_sha": {
                "nl_train.py": file_hash(Path(__file__)),
                "neg_sampling.py": file_hash(REPO / "src/gdb/cl/neg_sampling.py"),
                "csx_train.py": file_hash(REPO / "scripts/csx_train.py"),
            },
            "hyper": {
                "k": a.k,
                "alpha": a.alpha,
                "rho": a.rho,
                "chunk": CHUNK,
                "window": WINDOW,
                "patience": a.patience,
                "min_delta": a.min_delta,
            },
            "precompute_s": round(tr.precompute_s, 1),
            "epochs": [],
            "gpu_run_id": guard.run_id,
        }
        best, best_state, bad, stopped = -1.0, None, 0, "cap"
        val_trace: list[float] = []
        for ep in range(a.max_epochs):
            if time.time() - t_start > a.run_max_seconds:
                stopped = "time"
                break
            rec = tr.epoch(ep)
            if rec.get("budget_stop"):
                stopped, status = "budget", "budget_stop"
                break
            if rec.get("time_stop"):
                stopped = "time"
                break
            va = evaluate(h, va_idx, a.infer_batch)
            guard.beat(force=True, epoch=ep, val_a=va)
            rec["val_a_mrr"] = va
            rep["epochs"].append(rec)
            val_trace.append(va)
            print(
                f"  [{name} {a.dataset} s{a.seed}] ep{ep} loss={rec['train_loss']:.5f} valA={va:.5f} "
                f"{rec['seconds']}s"
                + (f" alloc={rec.get('mean_alloc_HPN')}" if "mean_alloc_HPN" in rec else ""),
                flush=True,
            )
            if va > best:
                best_state = {k: v.detach().cpu().clone() for k, v in h.model.state_dict().items()}
            if va > best + a.min_delta:
                bad = 0
            else:
                bad += 1
            best = max(best, va)
            if bad >= a.patience:
                stopped = "patience"
                break
        rep["convergence"] = convergence(val_trace, a.patience, stopped, a.min_delta)
        if best_state is not None:
            h.model.load_state_dict(best_state)
        rep["best_val_a_mrr"] = best
        if a.skip_val_b:
            rep["val_b_skipped"] = True
            rep["wall_seconds"] = round(time.time() - t_start, 1)
            rep["s_per_epoch_train"] = (
                float(np.mean([e["seconds"] for e in rep["epochs"]])) if rep["epochs"] else None
            )
            rep["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            ep0 = rep["epochs"][0] if rep["epochs"] else {}
            print(
                f"PROBE {stem} steps={ep0.get('steps')} train_s={ep0.get('seconds')} "
                f"ms/step={1000 * ep0.get('seconds', 0) / max(ep0.get('steps', 1), 1):.1f} "
                f"cand/q={ep0.get('candidates_per_query'):.1f} init_s={rep['precompute_s']} "
                f"vram={rep['peak_vram_mib']}MiB n_train={rep['n_train_events']}",
                flush=True,
            )
            return 0
        cwd = _in_craft_root()
        try:
            rr = evaluate(h, h.vb, a.infer_batch, want_rr=True)
            st = strata(h, h.vb)
        finally:
            import os

            os.chdir(cwd)
        rep["val_b_mrr"] = float(rr.mean())
        rep["val_b_mrr_ci"] = block_ci(rr)
        rep["val_b_strata"] = {
            k: {"n": int(m.sum()), "mrr": (float(rr[m].mean()) if m.any() else None)}
            for k, m in st.items()
        }
        rep["wall_seconds"] = round(time.time() - t_start, 1)
        rep["s_per_epoch_train"] = (
            float(np.mean([e["seconds"] for e in rep["epochs"]])) if rep["epochs"] else None
        )
        rep["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        np.save(OUT / f"rr_{stem}.npy", rr)
        torch.save(h.model.state_dict(), OUT / f"ckpt_{stem}.pt")
        rep["gpu_status"] = status
        (OUT / f"run_{stem}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        c = rep["convergence"]
        print(
            f"DONE {stem} valB={rep['val_b_mrr']:.5f} "
            f"[{rep['val_b_mrr_ci']['lo']:.5f},{rep['val_b_mrr_ci']['hi']:.5f}] "
            f"epochs={c['n_epochs']} stop={c['stopped_by']} converged={c['converged']} "
            f"wall={rep['wall_seconds']}s vram={rep['peak_vram_mib']}MiB",
            flush=True,
        )
        return 0
    except BaseException as exc:  # noqa: BLE001 - book the failure before re-raising
        status = f"error:{type(exc).__name__}"
        raise
    finally:
        guard.release(status, stem=stem)


if __name__ == "__main__":
    raise SystemExit(main())

r"""``nl_train`` with the GPU-resident input pipeline (``nl_fast``); otherwise identical protocol.

Subclasses the frozen legacy :class:`nl_train.Trainer`; only the data plumbing differs. ``verify_nl_fast.py``
proves the model inputs, logits and MRR are bit-identical to the legacy path (ledger L79), so a run here is
statistically interchangeable with a legacy run. Every report records ``"path": "fast"``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import nl_train as base  # noqa: E402
from csx_train import block_ci, strata  # noqa: E402
from gdb.cl.neg_sampling import (  # noqa: E402
    causal_strata,
    draw_history_mix,
    draw_stratified,
    draw_uniform,
    neyman_allocation,
    weighted_bpr,
)
from gdb.utils.gpu_guard import BudgetExhausted, GpuBusy, GpuGuard  # noqa: E402
from nl_fast import FastData, fast_evaluate  # noqa: E402
from score_craft_backend import _in_craft_root  # noqa: E402


class FastTrainer(base.Trainer):
    def __init__(self, args: argparse.Namespace, guard: GpuGuard) -> None:
        super().__init__(args, guard)
        import torch

        t0 = time.time()
        self.fd = FastData(self.h, self.dev)
        self.dst_idx_t = torch.from_numpy(self.dst_idx).to(self.dev)
        self.Hbit_t = torch.from_numpy(self.Hbit).to(self.dev) if self.Hbit is not None else None
        self.pop_t = torch.from_numpy(self.pop).to(self.dev) if self.pop is not None else None
        self.snap_t = torch.from_numpy(self.snap).to(self.dev) if self.snap is not None else None
        self.Hbit = self.pop = self.snap = None  # free host copies
        self.precompute_s += time.time() - t0

    def step(self, ev: np.ndarray) -> tuple:
        torch, h, a, fd = self.torch, self.h, self.args_ns, self.fd
        td = h.train_data
        B = len(ev)
        evt = torch.from_numpy(ev).to(self.dev)
        mode = a.mode
        info: dict = {}
        if mode == "single":  # CRAFT's own (CPU) negative sampler, unchanged
            src, dst, ts = td.src_node_ids[ev], td.dst_node_ids[ev], td.node_interact_times[ev]
            if h.collision:
                neg = h.neg_sampler.sample_with_time_collision_check(
                    num_negs=1,
                    batch_src_node_ids=src,
                    batch_node_interact_times=ts,
                    neighbor_sampler=h.train_sampler,
                ).flatten()
            else:
                _, neg = h.neg_sampler.sample(size=len(src))
            cand = torch.from_numpy(np.stack([dst, neg], axis=1).astype(np.int64)).to(self.dev)
            logits = fd.logits_train(evt, cand)
            return -torch.log(1e-10 + torch.sigmoid(logits[:, 0] - logits[:, 1])).mean(), 2, info
        pos_t = self.dst_idx_t[evt]
        if mode in ("full_bpr", "full_listwise"):
            logits = fd.logits_train(evt, fd.cat_train[None, :].expand(B, -1))
            if mode == "full_listwise":
                return torch.nn.functional.cross_entropy(logits, pos_t), self.C, info
            pos = logits.gather(1, pos_t[:, None])
            mask = torch.ones_like(logits, dtype=torch.bool)
            mask.scatter_(1, pos_t[:, None], False)
            diff = (pos - logits)[mask].view(B, -1)
            return -torch.log(1e-10 + torch.sigmoid(diff)).mean(), self.C, info

        notpos = torch.ones(B, self.C, dtype=torch.bool, device=self.dev)
        notpos[torch.arange(B, device=self.dev), pos_t] = False
        Hm = self.Hbit_t[evt] if self.Hbit_t is not None else None
        if mode in ("uniform", "selfadv"):
            d = draw_uniform(notpos, a.k, self.gen)
        elif mode == "histmix":
            d = draw_history_mix(Hm, pos_t, a.k, self.gen)
        else:  # csnis
            st = causal_strata(Hm, self.pop_t[self.snap_t[evt]], pos_t)
            d = draw_stratified(
                st, neyman_allocation(st.sum(2), self.scale.sd, a.k), self.gen, weighted=True
            )
        cand = fd.cat_train[torch.cat([pos_t[:, None], d.idx], dim=1)]
        logits = fd.logits_train(evt, cand)
        s_pos, s_neg = logits[:, 0], logits[:, 1:]
        w = d.w
        if mode == "selfadv":
            w = torch.softmax(a.alpha * s_neg.detach().masked_fill(~d.valid, float("-inf")), dim=1)
        loss = weighted_bpr(s_pos, s_neg, w * d.valid.float())
        if mode == "csnis":
            self.scale.update(torch.sigmoid(s_neg.detach() - s_pos.detach()[:, None]), d)
            info["alloc"] = d.alloc.float().mean(0)
            info["sizes"] = d.sizes.float().mean(0)
        return loss, 1 + d.idx.shape[1], info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["mooc", "uci", "wikipedia", "reddit"])
    ap.add_argument("--mode", required=True, choices=base.MODES)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max_epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min_delta", type=float, default=5e-4)
    ap.add_argument("--val_a_max", type=int, default=0)
    ap.add_argument("--epoch_max_seconds", type=float, default=900.0)
    ap.add_argument("--run_max_seconds", type=float, default=5400.0)
    ap.add_argument("--max_steps_per_epoch", type=int, default=0)
    ap.add_argument("--infer_batch", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=0.02)
    ap.add_argument("--no_assert", action="store_true")
    ap.add_argument("--skip_val_b", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    name = base.arm_name(a.mode, a.k)
    stem = f"{a.dataset}_{name}_s{a.seed}{a.tag}"
    base.OUT.mkdir(parents=True, exist_ok=True)
    try:
        guard = GpuGuard(f"nl2:{stem}").acquire()
    except GpuBusy as e:
        print(f"GPU_BUSY {e}", flush=True)
        return 3
    except BudgetExhausted as e:
        print(f"BUDGET_EXHAUSTED {e}", flush=True)
        return 4
    status = "ok"
    try:
        t_start = time.time()
        tr = FastTrainer(a, guard)
        h, torch = tr.h, tr.torch
        va_idx = np.arange(h.va.start, h.va.stop)
        if a.val_a_max and len(va_idx) > a.val_a_max:
            va_idx = va_idx[np.linspace(0, len(va_idx) - 1, a.val_a_max).astype(int)]
        rep = {
            "dataset": a.dataset,
            "mode": a.mode,
            "arm": name,
            "path": "fast",
            "k": a.k if a.mode in base.SAMPLED else None,
            "seed": a.seed,
            "n_params": h.n_params,
            "recorded_params": base.RECORDED_PARAMS.get(a.dataset),
            "faithful_flags": base.VARIANTS["CRAFT"].arch_flags(),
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
                "nl_train_v2.py": base.file_hash(Path(__file__)),
                "nl_train.py": base.file_hash(REPO / "scripts/nl_train.py"),
                "nl_fast.py": base.file_hash(REPO / "scripts/nl_fast.py"),
                "neg_sampling.py": base.file_hash(REPO / "src/gdb/cl/neg_sampling.py"),
            },
            "hyper": {
                "k": a.k,
                "alpha": a.alpha,
                "rho": a.rho,
                "chunk": base.CHUNK,
                "window": base.WINDOW,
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
            va = fast_evaluate(tr.fd, va_idx, a.infer_batch)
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
            bad = 0 if va > best + a.min_delta else bad + 1
            best = max(best, va)
            if bad >= a.patience:
                stopped = "patience"
                break
        rep["convergence"] = base.convergence(val_trace, a.patience, stopped, a.min_delta)
        if best_state is not None:
            h.model.load_state_dict(best_state)
        rep["best_val_a_mrr"] = best
        if a.skip_val_b:
            ep0 = rep["epochs"][0] if rep["epochs"] else {}
            print(
                f"PROBE {stem} steps={ep0.get('steps')} train_s={ep0.get('seconds')} "
                f"ms/step={1000 * ep0.get('seconds', 0) / max(ep0.get('steps', 1), 1):.1f} "
                f"init_s={rep['precompute_s']} vram={torch.cuda.max_memory_allocated() / 2**20:.0f}MiB",
                flush=True,
            )
            return 0
        rr = fast_evaluate(tr.fd, np.arange(h.vb.start, h.vb.stop), a.infer_batch, want_rr=True)
        cwd = _in_craft_root()
        try:
            st = strata(h, h.vb)
        finally:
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
        np.save(base.OUT / f"rr_{stem}.npy", rr)
        torch.save(h.model.state_dict(), base.OUT / f"ckpt_{stem}.pt")
        rep["gpu_status"] = status
        (base.OUT / f"run_{stem}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        c = rep["convergence"]
        print(
            f"DONE {stem} valB={rep['val_b_mrr']:.5f} "
            f"[{rep['val_b_mrr_ci']['lo']:.5f},{rep['val_b_mrr_ci']['hi']:.5f}] "
            f"epochs={c['n_epochs']} stop={c['stopped_by']} converged={c['converged']} "
            f"wall={rep['wall_seconds']}s vram={rep['peak_vram_mib']}MiB",
            flush=True,
        )
        return 0
    except BaseException as exc:  # noqa: BLE001
        status = f"error:{type(exc).__name__}"
        raise
    finally:
        guard.release(status, stem=stem)


if __name__ == "__main__":
    raise SystemExit(main())

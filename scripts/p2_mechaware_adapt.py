"""Inner-training study of Mechanism-Residual Structural Adaptation (MRSA).

The base scorer is trained on the first chronological 70% of the official training
stream. The remaining 30% is split at a timestamp boundary into an adaptation-rate
selection block and an untouched inner-confirmation block. Official validation and test
labels are not read by this script.

MRSA adds a bounded, source-specific coefficient on a degree-corrected dyadic exposure
residual. The coefficient receives a prequential BPR update after each timestamp group;
its learning rate increases with observed source-neighborhood turnover. This is an
observational predictive adaptation rule, not causal attribution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import nl_train as base  # noqa: E402
import nl_train_v2 as v2  # noqa: E402
from csx_train import Harness as OriginalHarness  # noqa: E402
from csx_train import block_ci
from gdb.utils.gpu_guard import GpuGuard, set_campaign  # noqa: E402

OUT = REPO / "results" / "p2_mechaware"
GPU_ROOT = REPO / "results" / "gpu_p2_mechaware"


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _data_slice(data: Any, start: int, stop: int):
    """Build an independent CRAFT Data object over one contiguous event slice."""
    from utils.DataLoader import Data

    return Data(
        src_node_ids=np.asarray(data.src_node_ids[start:stop]),
        dst_node_ids=np.asarray(data.dst_node_ids[start:stop]),
        node_interact_times=np.asarray(data.node_interact_times[start:stop]),
        edge_ids=np.asarray(data.edge_ids[start:stop]),
        labels=np.asarray(data.labels[start:stop]),
    )


def _boundary(times: np.ndarray, desired: int) -> int:
    """Move an inner split to the end of its timestamp group."""
    cut = min(max(int(desired), 1), len(times) - 1)
    while cut < len(times) and times[cut - 1] == times[cut]:
        cut += 1
    if cut == len(times):
        while cut > 1 and times[cut - 1] == times[cut - 2]:
            cut -= 1
    return cut


class InnerHarness(OriginalHarness):
    """CRAFT harness using train-prefix fit and chronological inner validation only."""

    def __init__(
        self, dataset, arm, seed, gpu, args_extra, max_seconds, exch_heads, n_neg_sample=0
    ):
        cwd = base._in_craft_root()
        try:
            import utils.DataLoader as data_loader

            original_loader = data_loader.get_link_prediction_data

            def train_only_loader(*loader_args, **loader_kwargs):
                """Expose only the official training split to the base Harness."""
                node_feat, edge_feat, _full, train, _val, _test, *tail = original_loader(
                    *loader_args, **loader_kwargs
                )
                empty = SimpleNamespace(
                    src_node_ids=np.empty(0, dtype=np.int64),
                    dst_node_ids=np.empty(0, dtype=np.int64),
                    node_interact_times=np.empty(0, dtype=np.float64),
                    edge_ids=np.empty(0, dtype=np.int64),
                    labels=np.empty(0, dtype=np.float32),
                )
                return node_feat, edge_feat, train, train, empty, empty, *tail

            data_loader.get_link_prediction_data = train_only_loader
            try:
                super().__init__(
                    dataset, arm, seed, gpu, args_extra, max_seconds, exch_heads, n_neg_sample
                )
            finally:
                data_loader.get_link_prediction_data = original_loader
        finally:
            os.chdir(cwd)
        full_train = self.train_data
        ts = np.asarray(full_train.node_interact_times)
        fit_end = _boundary(ts, int(0.70 * len(ts)))
        select_end = _boundary(ts[fit_end:], int(0.50 * (len(ts) - fit_end))) + fit_end
        self.train_data = _data_slice(full_train, 0, fit_end)
        self.val_data = _data_slice(full_train, fit_end, len(ts))
        self.cat_train = np.unique(self.train_data.dst_node_ids)
        # The candidate vocabulary is fixed from the official training split only. It is
        # transductive metadata; no official validation/test destination is included.
        self.cat_full = np.unique(full_train.dst_node_ids)
        self.cat_index = {int(c): i for i, c in enumerate(self.cat_train)}
        self.inner_fit_end = fit_end
        self.inner_select_end = select_end - fit_end
        self.va = slice(0, self.inner_select_end)
        self.vb = slice(self.inner_select_end, len(self.val_data.src_node_ids))

        cwd = base._in_craft_root()
        try:
            from utils.utils import get_neighbor_sampler

            self.train_sampler = get_neighbor_sampler(
                data=self.train_data,
                sample_neighbor_strategy=self.args.sample_neighbor_strategy,
                time_scaling_factor=self.args.time_scaling_factor,
                seed=0,
            )
            self.full_data = full_train
            self.full_sampler = get_neighbor_sampler(
                data=full_train,
                sample_neighbor_strategy=self.args.sample_neighbor_strategy,
                time_scaling_factor=self.args.time_scaling_factor,
                seed=1,
            )
        finally:
            os.chdir(cwd)


def _source_activity(
    prefix_src: np.ndarray,
    prefix_dst: np.ndarray,
    prefix_ts: np.ndarray,
    val_src: np.ndarray,
    val_dst: np.ndarray,
    val_ts: np.ndarray,
    catalogue: np.ndarray,
    window: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute causal structural residuals and source-local churn.

    For query (q_t=(u,v,t)),
    \(\phi=\log(1+n_{uv})-\log(1+d_ud_v/(M+\epsilon))\).
    Churn is one minus Jaccard similarity between the two most recent source-local
    windows. Both quantities use only the prefix strictly before the query timestamp.
    """
    n, c = len(val_src), len(catalogue)
    phi = np.empty((n, c), dtype=np.float32)
    churn = np.empty(n, dtype=np.float32)
    cat_pos = {int(v): i for i, v in enumerate(catalogue)}
    pair: dict[int, dict[int, int]] = defaultdict(dict)
    ds: dict[int, int] = defaultdict(int)
    dv: dict[int, int] = defaultdict(int)
    dv_catalogue = np.zeros(c, dtype=np.float32)
    history: dict[int, deque[int]] = defaultdict(lambda: deque(maxlen=2 * window))
    total = 0

    def reveal(s: int, d: int) -> None:
        nonlocal total
        s, d = int(s), int(d)
        row = pair[s]
        row[d] = row.get(d, 0) + 1
        ds[s] += 1
        dv[d] += 1
        p = cat_pos.get(d)
        if p is not None:
            dv_catalogue[p] += 1.0
        total += 1
        history[s].append(d)

    for s, d in zip(prefix_src, prefix_dst, strict=True):
        reveal(int(s), int(d))

    # A tied timestamp is scored as a unit and revealed only after every row is featurised.
    starts = np.r_[0, np.flatnonzero(val_ts[1:] != val_ts[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    eps = 1.0
    for lo, hi in zip(starts, ends, strict=True):
        group_sources: dict[int, float] = {}
        for i in range(int(lo), int(hi)):
            s = int(val_src[i])
            d = int(val_dst[i])
            seq = list(history.get(s, ()))
            recent, prior = seq[-window:], seq[-2 * window : -window]
            if recent and prior:
                a, b = set(recent), set(prior)
                cv = 1.0 - len(a & b) / (len(a | b) + 1e-8)
            elif recent:
                cv = 1.0
            else:
                cv = 0.0
            group_sources[s] = cv
            row = np.zeros(c, dtype=np.float32)
            for dst, count in pair.get(s, {}).items():
                p = cat_pos.get(int(dst))
                if p is not None:
                    row[p] = count
            src_n = float(ds.get(s, 0))
            expected = (src_n * dv_catalogue) / max(float(total), eps)
            phi[i] = np.clip(np.log1p(row) - np.log1p(expected), -5.0, 5.0)
            churn[i] = cv
        for i in range(int(lo), int(hi)):
            reveal(int(val_src[i]), int(val_dst[i]))
    return phi, churn


def _precompute_scores(tr, batch: int = 64) -> np.ndarray:
    """Cache frozen CRAFT scores for the inner stream; no future labels are used."""
    import torch

    h, fd = tr.h, tr.fd
    n, c = len(h.val_data.src_node_ids), len(h.cat_full)
    out = np.empty((n, c), dtype=np.float32)
    h.model.eval()
    with torch.no_grad():
        for lo in range(0, n, batch):
            hi = min(n, lo + batch)
            ev = torch.arange(lo, hi, device=fd.dev)
            cand = fd.cat_full[None, :].expand(hi - lo, -1)
            out[lo:hi] = fd.logits_val(ev, cand).float().cpu().numpy()
    return out


def _simulate(
    z: np.ndarray,
    phi: np.ndarray,
    churn: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    cat: np.ndarray,
    timestamps: np.ndarray,
    *,
    eta0: float,
    kappa: float,
    alpha_max: float = 4.0,
    ridge: float = 0.01,
    shuffle_residual: bool = False,
) -> np.ndarray:
    """Prequential full-catalogue scoring and bounded source-local online updates."""
    import torch

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cat_idx = np.searchsorted(cat, dst)
    if not np.all(cat[np.clip(cat_idx, 0, len(cat) - 1)] == dst):
        raise ValueError("inner positive absent from the fixed candidate catalogue")
    max_node = int(max(np.max(src), np.max(cat))) + 1
    adapt = torch.zeros(max_node, dtype=torch.float32, device=device)
    rr = np.empty(len(src), dtype=np.float64)
    starts = np.r_[0, np.flatnonzero(timestamps[1:] != timestamps[:-1]) + 1]
    ends = np.r_[starts[1:], len(src)]
    c_t = torch.from_numpy(np.asarray(cat, np.int64)).to(device)

    for lo, hi in zip(starts, ends, strict=True):
        sids = np.asarray(src[lo:hi], dtype=np.int64)
        rows = np.arange(lo, hi)
        row_phi = phi[lo:hi].copy()
        if shuffle_residual:
            # Preserve each query's residual distribution while breaking its candidate alignment.
            row_phi = np.roll(row_phi, shift=1, axis=1)
        z_t = torch.from_numpy(z[lo:hi]).to(device)
        p_t = torch.from_numpy(row_phi).to(device)
        uid = torch.from_numpy(sids).to(device)
        y = torch.from_numpy(cat_idx[lo:hi].astype(np.int64)).to(device)
        a = adapt[uid]
        scores = z_t + a[:, None] * p_t
        pos = scores.gather(1, y[:, None])
        gt = (scores > pos).sum(1).double()
        eq = (scores == pos).sum(1).double() - 1.0
        rr[lo:hi] = (1.0 / (1.0 + gt + 0.5 * eq)).cpu().numpy()

        if eta0 <= 0.0:
            continue
        diff = scores - pos
        mask = torch.ones_like(diff, dtype=torch.bool)
        mask.scatter_(1, y[:, None], False)
        phi_pos = p_t.gather(1, y[:, None])
        grad = (torch.sigmoid(diff) * (p_t - phi_pos) * mask).sum(1) / max(len(cat) - 1, 1)
        grad = grad + ridge * a

        # All rows at an equal timestamp share the same pre-update coefficients. Aggregate by
        # source and apply one simultaneous update after every prediction in that group.
        unique, inverse = torch.unique(uid, sorted=True, return_inverse=True)
        grad_sum = torch.zeros(len(unique), dtype=torch.float32, device=device)
        count = torch.zeros_like(grad_sum)
        grad_sum.scatter_add_(0, inverse, grad)
        count.scatter_add_(0, inverse, torch.ones_like(grad))
        _, first = np.unique(sids, return_index=True)
        cv = churn[lo + first].astype(np.float32, copy=False)
        eta = eta0 * (1.0 + kappa * torch.from_numpy(cv).to(device))
        adapt[unique] = torch.clamp(
            adapt[unique] - eta * grad_sum / count.clamp_min(1.0),
            min=-alpha_max,
            max=alpha_max,
        )
    return rr


def _rr_summary(rr: np.ndarray, select_n: int, strata: dict[str, np.ndarray]) -> dict:
    out: dict[str, Any] = {
        "inner_select_mrr": float(np.mean(rr[:select_n])),
        "inner_confirm_mrr": float(np.mean(rr[select_n:])),
        "inner_select_ci": block_ci(rr[:select_n]),
        "inner_confirm_ci": block_ci(rr[select_n:]),
        "n_select": int(select_n),
        "n_confirm": int(len(rr) - select_n),
        "strata_confirm": {},
    }
    for name, mask in strata.items():
        m = mask[select_n:]
        out["strata_confirm"][name] = {
            "n": int(m.sum()),
            "mrr": float(rr[select_n:][m].mean()) if m.any() else None,
        }
    return out


def run(args: argparse.Namespace) -> dict:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    destination = OUT / f"{args.dataset}_s{args.seed}_inner.json"
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite prior artifact: {destination}")
    guard = GpuGuard(f"p2mechaware:{args.dataset}:s{args.seed}", root=GPU_ROOT).acquire()
    status = "ok"
    try:
        start = time.time()
        # Patch only this process's harness class; the existing files and queue are untouched.
        base.Harness = InnerHarness
        alpha = {"uci": 2.0, "wikipedia": 1.0, "reddit": 2.0, "mooc": 2.0}[args.dataset]
        ns = argparse.Namespace(
            dataset=args.dataset,
            mode="selfadv",
            k=16,
            seed=args.seed,
            gpu=0,
            max_epochs=args.max_epochs,
            patience=10,
            min_delta=5e-4,
            val_a_max=0,
            epoch_max_seconds=900.0,
            run_max_seconds=args.run_max_seconds,
            max_steps_per_epoch=0,
            infer_batch=64,
            alpha=alpha,
            rho=0.02,
            # The inner fit exposes only training-period nodes, so its learned embedding
            # table is intentionally smaller than the all-period recorded baseline.
            no_assert=True,
            skip_val_b=False,
            tag="_inner_p2",
        )
        tr = v2.FastTrainer(ns, guard)
        h = tr.h
        select_idx = np.arange(h.va.start, h.va.stop)
        best, best_state, bad, stop = -math.inf, None, 0, "cap"
        val_trace = []
        for ep in range(args.max_epochs):
            if guard.remaining_s() < 120 or time.time() - start > args.run_max_seconds:
                stop = "budget_or_time"
                break
            rec = tr.epoch(ep)
            if rec.get("budget_stop") or rec.get("time_stop"):
                stop = "budget_or_time"
                break
            from nl_fast import fast_evaluate

            score = fast_evaluate(tr.fd, select_idx, infer_batch=64)
            guard.beat(force=True, epoch=ep, val_a=score)
            val_trace.append(score)
            improved = score > best + ns.min_delta
            if score > best:
                best = score
                best_state = {k: v.detach().cpu().clone() for k, v in h.model.state_dict().items()}
            if improved:
                bad = 0
            else:
                bad += 1
            if bad >= ns.patience:
                stop = "patience"
                break
            print(
                f"[{args.dataset} s{args.seed}] inner ep={ep} loss={rec['train_loss']:.5f} "
                f"selectMRR={score:.5f} sec={rec['seconds']:.1f}",
                flush=True,
            )
        if best_state is None:
            raise RuntimeError("no complete base-model epoch; inner experiment cannot proceed")
        h.model.load_state_dict(best_state)

        train = h.train_data
        val = h.val_data
        cat = np.asarray(h.cat_full, dtype=np.int64)
        select_n = int(h.inner_select_end)
        z = _precompute_scores(tr)
        phi, churn = _source_activity(
            train.src_node_ids,
            train.dst_node_ids,
            train.node_interact_times,
            val.src_node_ids,
            val.dst_node_ids,
            val.node_interact_times,
            cat,
        )
        strata_all = base.strata(h, slice(0, len(val.src_node_ids)))
        selection = []
        for eta in (0.01, 0.05, 0.1):
            for kappa in (0.0, 2.0):
                rr_sel = _simulate(
                    z[:select_n],
                    phi[:select_n],
                    churn[:select_n],
                    val.src_node_ids[:select_n],
                    val.dst_node_ids[:select_n],
                    cat,
                    val.node_interact_times[:select_n],
                    eta0=eta,
                    kappa=kappa,
                )
                selection.append({"eta0": eta, "kappa": kappa, "mrr": float(rr_sel.mean())})
        selected = max(selection, key=lambda x: x["mrr"])
        eta, kappa = float(selected["eta0"]), float(selected["kappa"])
        controls = {
            "static": _simulate(
                z,
                phi,
                churn,
                val.src_node_ids,
                val.dst_node_ids,
                cat,
                val.node_interact_times,
                eta0=0.0,
                kappa=0.0,
            ),
            "constant_rate": _simulate(
                z,
                phi,
                churn,
                val.src_node_ids,
                val.dst_node_ids,
                cat,
                val.node_interact_times,
                eta0=eta,
                kappa=0.0,
            ),
            "mrsa": _simulate(
                z,
                phi,
                churn,
                val.src_node_ids,
                val.dst_node_ids,
                cat,
                val.node_interact_times,
                eta0=eta,
                kappa=kappa,
            ),
            "residual_shuffled": _simulate(
                z,
                phi,
                churn,
                val.src_node_ids,
                val.dst_node_ids,
                cat,
                val.node_interact_times,
                eta0=eta,
                kappa=kappa,
                shuffle_residual=True,
            ),
        }
        rep = {
            "campaign": "p2mechaware-2026-12-15",
            "dataset": args.dataset,
            "seed": args.seed,
            "base_method": "CRAFT/SADV16",
            "inner_split": {
                "fit_events": len(train.src_node_ids),
                "selection_events": select_n,
                "confirmation_events": len(val.src_node_ids) - select_n,
                "fit_end_time": float(train.node_interact_times[-1]),
                "selection_end_time": float(val.node_interact_times[select_n - 1]),
            },
            "test_data_opened": False,
            "official_validation_opened": False,
            "hyperparameter_grid": selection,
            "selected": selected,
            "arms": {name: _rr_summary(rr, select_n, strata_all) for name, rr in controls.items()},
            "training": {
                "epochs": len(val_trace),
                "stopped_by": stop,
                "best_selection_mrr": best,
                "n_parameters": int(h.n_params),
                "recorded_full_stream_parameters": base.RECORDED_PARAMS.get(args.dataset),
                "train_wall_seconds": round(time.time() - start, 2),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                "gpu_run_id": guard.run_id,
            },
            "implementation": {
                "script_sha256": _hash(Path(__file__)),
                "nl_train_sha256": _hash(REPO / "scripts" / "nl_train.py"),
                "nl_train_v2_sha256": _hash(REPO / "scripts" / "nl_train_v2.py"),
            },
            "notes": [
                "All adaptation predictions precede reveal of the corresponding timestamp group.",
                "Structural statistics and online labels are used only after they are revealed.",
                "MRSA is an observational predictive attribution; no causal drift type is inferred.",
                "One seed is a screen and cannot pass the promotion gate.",
            ],
        }
        stem = f"{args.dataset}_s{args.seed}_inner.json"
        output = OUT / stem
        if output.exists():
            raise FileExistsError(f"refusing to overwrite prior artifact: {output}")
        output.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        for name, rr in controls.items():
            np.save(OUT / f"{args.dataset}_s{args.seed}_{name}_inner_rr.npy", rr)
        torch.save(h.model.state_dict(), OUT / f"{args.dataset}_s{args.seed}_base_inner.pt")
        print(
            f"DONE {args.dataset} s{args.seed}: selected={selected}; "
            f"confirm static={rep['arms']['static']['inner_confirm_mrr']:.5f}, "
            f"constant={rep['arms']['constant_rate']['inner_confirm_mrr']:.5f}, "
            f"MRSA={rep['arms']['mrsa']['inner_confirm_mrr']:.5f}, "
            f"shuffled={rep['arms']['residual_shuffled']['inner_confirm_mrr']:.5f}",
            flush=True,
        )
        return rep
    except BaseException:
        status = "error"
        raise
    finally:
        guard.release(status, dataset=args.dataset, seed=args.seed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("uci", "mooc", "wikipedia", "reddit"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--run_max_seconds", type=float, default=7200)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not (GPU_ROOT / "campaign.json").exists():
        set_campaign("p2mechaware-2026-12-15", 8 * 3600, root=GPU_ROOT)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

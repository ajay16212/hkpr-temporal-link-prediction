r"""Phase 8e (exploratory): HKPR trained jointly on a causal TRACE offset (HKPR_R).

For a query :math:`(s,t)` and candidate :math:`c`:

.. math::
    z(c) = z_{\mathrm{HKPR}}(c) + \beta\, o(c),\qquad p(c)=\operatorname{softmax}_{\mathcal C}(z)(c),

where :math:`o(c)` is the standardised linear score of TRACE (h1-link, a conditional logit over 31
strictly causal history statistics). TRACE is fitted on the harness's training split only. For every
event, :math:`o` is computed by replaying the stream from an empty state, scoring each timestamp group
**before** it is revealed. So :math:`o` for an event at time :math:`t` depends only on events with
timestamp :math:`< t`, and on TRACE's 31 weights fitted on the training split.
:math:`\beta` is one scalar, initialised to 1, and is the only added parameter.

Properties (tested in ``tests/test_phase8e_resid.py``):

* Product of experts: :math:`p\propto e^{z_{\mathrm{HKPR}}}\,p_T^{\beta}`. The full-catalogue
  cross-entropy gradient w.r.t. the network logits is :math:`p(c)-\mathbf 1[c=c^+]`, with TRACE already
  inside :math:`p`. The network is therefore fitted to TRACE's residual (stagewise additive modelling
  with an offset). This differs from post-hoc pooling, where each expert is fitted alone.
* :math:`\partial\mathcal L/\partial\beta=\mathbb E_p[o]-o(c^+)`. This is non-zero whenever TRACE
  misranks :math:`c^+`, so it is not starved (cf. HKPR_ID).
* Nesting: :math:`\beta=0` gives HKPR, and a constant :math:`z_{\mathrm{HKPR}}` with :math:`\beta=1` gives TRACE.

Disclosed limitation: TRACE's 31 weights are fitted on queries drawn from the last 30% of the
training split, so offsets on those training events are in-sample for those weights.

No novelty is claimed for products of experts (Hinton, Neural Computation 2002 [verify]) or for
boosting with an offset. This file only patches names of ``phase8_hkpr`` inside its own process.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import phase8_hkpr as p8  # noqa: E402

ARMS = ("HKPR_R",)
TRACE_PATH = Path(r"D:\R\external\trace-tgb\candidates\h1-link\cand.py")
OUT_ROOT_8E = REPO / "results" / "phase8_hkpr" / "phase8e"
GPU_OFFSET_MAX_BYTES = 600 * 2**20
_orig_add = p8.add_hkpr_modules
_BaseData = p8.Phase8FastData
_CTX: dict[str, Any] = {}


def _load_trace():
    spec = importlib.util.spec_from_file_location("phase8e_trace_h1", TRACE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def causal_trace_offsets(
    src: np.ndarray,
    dst: np.ndarray,
    ts: np.ndarray,
    n_fit: int,
    cat: np.ndarray,
    seed: int,
    name: str,
    learner_cls: Any | None = None,
) -> np.ndarray:
    """TRACE scores ``(n_events, |cat|)`` for every event of a time-ordered stream.

    The weights are fitted on the first ``n_fit`` events, using TRACE's own fit protocol. The stream is
    then replayed from an empty state: each timestamp group is scored before it is revealed.
    """
    if np.any(np.diff(ts) < 0):
        raise ValueError("stream must be time-ordered")
    cls = learner_cls or _load_trace().H1Link
    source_ids = np.unique(src)
    off = len(source_ids)
    meta = {"min_dst": off, "max_dst": off + len(cat) - 1, "name": name}
    s_idx = np.searchsorted(source_ids, src)
    d_idx = np.searchsorted(cat, dst)
    if np.any(cat[np.minimum(d_idx, len(cat) - 1)] != dst):
        raise ValueError("destination outside the catalogue")
    learner = cls(meta, seed=seed)
    learner.fit(
        {
            "src": s_idx[:n_fit],
            "dst": d_idx[:n_fit] + off,
            "t": ts[:n_fit].astype(np.float64),
            "w": np.ones(n_fit, np.float32),
        },
        meta,
    )
    learner._init_state(int(max(meta["min_dst"], s_idx[:n_fit].max() + 1, s_idx.max() + 1)))
    score_ids = np.arange(len(cat), dtype=np.int64) + off
    out = np.empty((len(src), len(cat)), np.float32)
    lo = 0
    while lo < len(src):
        hi = lo + 1
        while hi < len(src) and ts[hi] == ts[lo]:
            hi += 1
        out[lo:hi] = learner.score(
            s_idx[lo:hi],
            ts[lo:hi].astype(np.float64),
            np.broadcast_to(score_ids, (hi - lo, len(cat))),
        )
        learner.update(s_idx[lo:hi], d_idx[lo:hi] + off, ts[lo:hi].astype(np.float64), None)
        lo = hi
    return out


def residual_logits(z: torch.Tensor, offset: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    r""":math:`z+\beta\,o` (the trainer applies the full-catalogue softmax / cross-entropy)."""
    return z + beta * offset.to(z.dtype)


def add_modules(
    model: nn.Module, device: torch.device, init_taus: tuple[float, ...], arm: str
) -> int:
    added = _orig_add(model, device, init_taus, arm)
    if arm == "HKPR_R":
        model.hkpr_resid_beta = nn.Parameter(torch.ones((), device=device))
        added += 1
    return added


class ResidData(_BaseData):
    def __init__(self, existing: Any, arm: str, pm_data: Any | None) -> None:
        super().__init__(existing, arm, pm_data)
        if arm not in ARMS:
            return
        h = self.h
        full, tr, vl = h.full_data, h.train_data, h.val_data
        fs, fdst, ft = (
            np.asarray(getattr(full, n))
            for n in ("src_node_ids", "dst_node_ids", "node_interact_times")
        )
        n_tr, n_vl = len(tr.src_node_ids), len(vl.src_node_ids)
        for part, lo in ((tr, 0), (vl, n_tr)):
            for nm, arr in (
                ("src_node_ids", fs),
                ("dst_node_ids", fdst),
                ("node_interact_times", ft),
            ):
                if not np.array_equal(
                    np.asarray(getattr(part, nm)), arr[lo : lo + len(part.src_node_ids)]
                ):
                    raise RuntimeError(
                        "HKPR_R expects train/val to be consecutive blocks of full_data"
                    )
        cat = np.asarray(h.cat_full, np.int64)
        n = n_tr + n_vl
        t0 = time.time()
        o = causal_trace_offsets(
            fs[:n],
            fdst[:n],
            ft[:n].astype(np.float64),
            n_tr,
            cat,
            int(_CTX["seed"]),
            str(_CTX["dataset"]),
        )
        self.resid_offset_seconds = time.time() - t0
        self.resid_offset_sha256 = hashlib.sha256(
            np.ascontiguousarray(o[:n_tr]).tobytes()
        ).hexdigest()
        on_gpu = o.nbytes <= GPU_OFFSET_MAX_BYTES
        store = (
            (lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(self.dev))
            if on_gpu
            else (lambda a: torch.from_numpy(np.ascontiguousarray(a)))
        )
        self.resid_tr = store(o[:n_tr])
        self.resid_vl = store(o[n_tr:n])
        self.resid_on_gpu = on_gpu
        self.resid_cat = torch.from_numpy(cat).to(self.dev)
        print(
            f"[HKPR_R] causal TRACE offsets {o.shape} in {self.resid_offset_seconds:.0f}s, gpu={on_gpu}",
            flush=True,
        )

    def _forward(self, table, lu, ev, cand, pm_index):
        z = super()._forward(table, lu, ev, cand, pm_index)
        if self.arm not in ARMS:
            return z
        store = self.resid_tr if table is self.tr else self.resid_vl
        col = torch.searchsorted(self.resid_cat, cand)
        if self.resid_on_gpu:
            o = store[ev[:, None], col]
        else:
            o = store[ev.cpu()[:, None], col.cpu()].to(z.device, non_blocking=True)
        return residual_logits(z, o, self.model.hkpr_resid_beta)


def install(dataset: str, seed: int) -> None:
    _CTX.update(dataset=dataset, seed=int(seed))
    p8.add_hkpr_modules = add_modules
    p8.Phase8FastData = ResidData
    for arm in ARMS:
        if arm not in p8.ARM_NAMES:
            p8.HKPR_ARMS = (*p8.HKPR_ARMS, arm)
            p8.ARM_NAMES = (*p8.ARM_NAMES, arm)


def main() -> int:
    ap = argparse.ArgumentParser(description="HKPR_R inner screen: select on va, score once on vb")
    ap.add_argument("--dataset", required=True, choices=("uci", "mooc", "wikipedia", "reddit"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    install(a.dataset, a.seed)
    p8.OUT_ROOT = OUT_ROOT_8E
    p8.CAMPAIGN = "phase8e_resid_2026-12-21"
    rep = p8.run(a.dataset, "HKPR_R", a.seed, confirm=True)
    mp = OUT_ROOT_8E / "runs_confirm" / rep["run_id"] / "metrics.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["phase8e_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    m["phase8_added_parameters"] = (m.get("phase7") or {}).get("added_trainable_parameters")
    best = torch.load(mp.parent / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    m["hkpr_resid_beta"] = float(best["hkpr_resid_beta"])
    mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    keys = (
        "run_id",
        "dataset",
        "method",
        "seed",
        "selection_mrr_best",
        "confirmation_mrr",
        "phase8_added_parameters",
    )
    print(json.dumps({k: m.get(k) for k in keys}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

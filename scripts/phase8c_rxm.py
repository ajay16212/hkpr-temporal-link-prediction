r"""Phase 8c (exploratory): repeat–explore mixture on top of frozen HKPR (HKPR_RXM).

For a query :math:`(s, t)` with candidate row :math:`\mathcal C`:

.. math::
    p(c) = g\,q(c) + (1-g)\,p_H(c),\qquad p_H = \mathrm{softmax}(z_{\mathrm{HKPR}}),

.. math::
    q(c) = \frac{\mathbf 1[c\in\mathcal S]\, e^{-\rho\, r(c)}}{\sum_{c'\in\mathcal S} e^{-\rho\, r(c')}},\qquad
    r(c) = \#\{c'\in\mathcal S : \ell(c') > \ell(c)\},

where :math:`\mathcal S` holds the candidates that source :math:`s` has linked to (directed :math:`s\to c`)
at a timestamp strictly before :math:`t`, and :math:`\ell(c)` is the time-rank of the latest such link.
:math:`r` is the ordinal local recency, unbounded in horizon, with ties sharing a rank.

:math:`g=\sigma(w^\top f_s(t)+b)` uses three causal source statistics, each computed from events strictly
before :math:`t`: :math:`\log\frac{R_s+1}{N_s+2}` (smoothed repeat rate),
:math:`\log(1+\Delta_s/\bar\delta)` (time since the source's last link, in units of the fit-prefix median gap)
and :math:`\log(1+N_s)`.  If :math:`\mathcal S=\emptyset`, then :math:`p=p_H`.

Properties (tested in ``tests/test_phase8c_rxm.py``):

* :math:`\sum_c p(c)=1` exactly. The returned "logits" are :math:`\log p`, so the trainer's
  full-catalogue cross-entropy is exactly :math:`-\log p(c^+)`.
* :math:`\partial\log p(c^+)/\partial b = g(1-g)\,(q(c^+)-p_H(c^+))/p(c^+)`. This is non-zero whenever
  :math:`q(c^+)\neq p_H(c^+)`, so the gate cannot be starved, unlike HKPR_ID's :math:`\beta`, which sat behind
  a zero-initialised adapter.
* Nesting: as :math:`g\to0`, :math:`p\to p_H` (HKPR). As :math:`g\to1`, previously seen candidates are ordered
  by local recency (the local part of LocalGlobal), for any :math:`\rho>0`.
* Interpretation (an identity, not a fit): if the next-destination intensity is a superposition
  :math:`\lambda=\lambda_{rep}+\lambda_H` of two Hawkes components, normalising gives exactly this mixture
  with :math:`g=\Lambda_{rep}/(\Lambda_{rep}+\Lambda_H)`.

The mixture form itself is established (pointer-generator copy, See et al., ACL 2017; RepeatNet,
Ren et al., AAAI 2019 [verify]). No novelty is claimed for it.

Arms: ``HKPR_RXM`` (learned gate and :math:`\rho`, 5 parameters) and ``HKPR_RXM_FIXED`` (control:
:math:`g=1/2` and :math:`\rho=1`, no added parameters).  This file only patches names of
``phase8_hkpr`` inside its own process and does not modify any frozen file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import phase8_hkpr as p8  # noqa: E402

ARMS = ("HKPR_RXM", "HKPR_RXM_FIXED")
_orig_add = p8.add_hkpr_modules
_BaseData = p8.Phase8FastData


# ---------------------------------------------------------------------------
# Pure math
# ---------------------------------------------------------------------------
def ordinal_recency(last_rank: torch.Tensor) -> torch.Tensor:
    """``r(c)``: number of seen candidates in the row with a strictly later last link; ``-1`` = unseen."""
    c = last_rank.shape[1]
    sorted_l = torch.sort(last_rank, dim=1).values.contiguous()
    not_greater = torch.searchsorted(sorted_l, last_rank.contiguous(), right=True)
    return (c - not_greater).to(torch.float32)


def mixture_log_prob(
    z: torch.Tensor,
    last_rank: torch.Tensor,
    gate_logit: torch.Tensor,
    rho: torch.Tensor,
) -> torch.Tensor:
    """``log p`` for every candidate. ``z`` (B,C) HKPR logits; ``last_rank`` (B,C) int, -1 = unseen;
    ``gate_logit`` (B,); ``rho`` scalar > 0."""
    log_ph = torch.log_softmax(z, dim=1)
    seen = last_rank >= 0
    has = seen.any(dim=1)
    r = ordinal_recency(last_rank).to(z.dtype)
    rho = rho.to(z.dtype)
    # finite stand-in for -inf on unseen entries keeps logsumexp finite on rows without history
    qlog = torch.where(seen, -rho * r, torch.full_like(r, -1e30))
    qlog = qlog - torch.logsumexp(qlog, dim=1, keepdim=True)
    qlog = torch.where(seen, qlog, torch.full_like(qlog, float("-inf")))
    log_g = torch.nn.functional.logsigmoid(gate_logit)[:, None]
    log_1mg = torch.nn.functional.logsigmoid(-gate_logit)[:, None]
    mix = torch.logaddexp(log_g + qlog, log_1mg + log_ph)
    return torch.where(has[:, None], mix, log_ph)


class PairLastRank:
    """Time-rank of the latest directed ``s->c`` event strictly before a query time-rank (GPU, exact)."""

    def __init__(
        self, src: np.ndarray, dst: np.ndarray, ts: np.ndarray, uniq: np.ndarray, device
    ) -> None:
        rank = np.searchsorted(uniq, ts)
        if not np.all(uniq[rank] == ts):
            raise ValueError("event times must be in the unique-time table")
        self.nn = int(max(src.max(), dst.max())) + 1
        self.r = int(len(uniq))
        if float(self.nn) * self.nn * self.r >= 2**62:
            raise OverflowError("pair-time key exceeds int64")
        keys = (src.astype(np.int64) * self.nn + dst.astype(np.int64)) * self.r + rank
        keys.sort()
        self.k = torch.from_numpy(keys).to(device)

    def __call__(self, s: torch.Tensor, cand: torch.Tensor, qrank: torch.Tensor) -> torch.Tensor:
        pair = s[:, None] * self.nn + cand
        q = pair * self.r + qrank[:, None]
        pos = torch.searchsorted(self.k, q.reshape(-1)).reshape(q.shape) - 1  # last key < q
        kk = self.k[pos.clamp_min(0)]
        ok = (pos >= 0) & (kk // self.r == pair)
        return torch.where(ok, kk % self.r, torch.full_like(kk, -1))


def source_gate_features(
    src: np.ndarray, dst: np.ndarray, ts: np.ndarray, median_gap: float
) -> np.ndarray:
    """``(n, 3)`` causal features per event from events at strictly earlier timestamps."""
    n = len(src)
    out = np.zeros((n, 3), dtype=np.float32)
    cnt: dict[int, int] = {}
    rep: dict[int, int] = {}
    last_t: dict[int, float] = {}
    seen: set[tuple[int, int]] = set()
    i = 0
    while i < n:
        j = i
        while j < n and ts[j] == ts[i]:
            j += 1
        for q in range(i, j):
            s = int(src[q])
            ns, rs = cnt.get(s, 0), rep.get(s, 0)
            dt = ts[q] - last_t[s] if s in last_t else 0.0
            out[q] = (np.log((rs + 1.0) / (ns + 2.0)), np.log1p(dt / median_gap), np.log1p(ns))
        for q in range(i, j):
            s, c = int(src[q]), int(dst[q])
            cnt[s] = cnt.get(s, 0) + 1
            if (s, c) in seen:
                rep[s] = rep.get(s, 0) + 1
            seen.add((s, c))
            last_t[s] = float(ts[q])
        i = j
    return out


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------
def add_modules(
    model: nn.Module, device: torch.device, init_taus: tuple[float, ...], arm: str
) -> int:
    added = _orig_add(model, device, init_taus, arm)
    if arm == "HKPR_RXM":
        model.hkpr_rxm_gate = nn.Linear(3, 1).to(device)
        nn.init.zeros_(model.hkpr_rxm_gate.weight)
        nn.init.zeros_(model.hkpr_rxm_gate.bias)
        model.hkpr_rxm_logrho = nn.Parameter(torch.zeros((), device=device))
        added += 3 + 1 + 1
    return added


class RxmData(_BaseData):
    def __init__(self, existing: Any, arm: str, pm_data: Any | None) -> None:
        super().__init__(existing, arm, pm_data)
        if arm not in ARMS:
            return
        h = self.h
        full, tr, vl = h.full_data, h.train_data, h.val_data
        fs, fd_, ft = (
            np.asarray(getattr(full, n))
            for n in ("src_node_ids", "dst_node_ids", "node_interact_times")
        )
        n_tr, n_vl = len(tr.src_node_ids), len(vl.src_node_ids)
        # train = full[:n_tr], val = full[n_tr:n_tr+n_vl] in both the inner and the official harness
        for part, lo in ((tr, 0), (vl, n_tr)):
            for name, arr in (("src_node_ids", fs), ("node_interact_times", ft)):
                if not np.array_equal(
                    np.asarray(getattr(part, name)), arr[lo : lo + len(part.src_node_ids)]
                ):
                    raise RuntimeError(
                        "RXM expects train/val to be consecutive blocks of full_data"
                    )
        uniq = np.unique(ft)
        self.rxm_pairs = PairLastRank(fs, fd_, ft, uniq, self.dev)
        feats = source_gate_features(fs, fd_, ft, float(self.median_gap))
        self.rxm_f_tr = torch.from_numpy(feats[:n_tr]).to(self.dev)
        self.rxm_f_vl = torch.from_numpy(feats[n_tr : n_tr + n_vl]).to(self.dev)
        self.rxm_s_tr = torch.from_numpy(fs[:n_tr].astype(np.int64)).to(self.dev)
        self.rxm_s_vl = torch.from_numpy(fs[n_tr : n_tr + n_vl].astype(np.int64)).to(self.dev)

    def _forward(self, table, lu, ev, cand, pm_index):
        z = super()._forward(table, lu, ev, cand, pm_index)
        if self.arm not in ARMS:
            return z
        is_tr = table is self.tr
        s = (self.rxm_s_tr if is_tr else self.rxm_s_vl)[ev]
        last = self.rxm_pairs(s, cand, table.qrank[ev])
        if self.arm == "HKPR_RXM":
            f = (self.rxm_f_tr if is_tr else self.rxm_f_vl)[ev]
            gate = self.model.hkpr_rxm_gate(f).squeeze(-1)
            rho = torch.exp(self.model.hkpr_rxm_logrho)
        else:
            gate = torch.zeros(len(ev), device=z.device, dtype=z.dtype)
            rho = torch.ones((), device=z.device, dtype=z.dtype)
        return mixture_log_prob(z, last, gate, rho)


def install() -> None:
    p8.add_hkpr_modules = add_modules
    p8.Phase8FastData = RxmData
    for arm in ARMS:
        if arm not in p8.ARM_NAMES:
            p8.HKPR_ARMS = (*p8.HKPR_ARMS, arm)
            p8.ARM_NAMES = (*p8.ARM_NAMES, arm)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("uci", "mooc", "wikipedia", "reddit"))
    ap.add_argument("--arm", default="HKPR_RXM", choices=ARMS)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    install()
    rep = p8.run(a.dataset, a.arm, a.seed, confirm=False)
    mp = p8.OUT_ROOT / "runs_screen" / rep["run_id"] / "metrics.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["phase8c_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    m["phase8_added_parameters"] = (m.get("phase7") or {}).get("added_trainable_parameters")
    mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: m.get(k)
                for k in (
                    "run_id",
                    "dataset",
                    "method",
                    "seed",
                    "screen_mrr",
                    "phase8_added_parameters",
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""GPU-resident input pipeline for CRAFT training/evaluation (bit-identical to the legacy per-step path).

The legacy path (``csx_train.Harness._logits``) rebuilds every step's model inputs on the CPU: a Python loop
over the neighbour sampler for the source context, and a NumPy ``searchsorted`` per candidate for the
destinations' last-update times. Measured cost: ~25 ms/step regardless of how few candidates are scored, i.e.
the sampled arms were bounded by plumbing, not by the model (ledger L79).

Everything the model consumes is a deterministic function of the *event* (the sampler uses the ``recent``
strategy) and of the candidate ids, so it can be cached once and gathered on the GPU:

* **Source context** ``(seq, seq_t, nnum)`` is cached per event, per split, from the same sampler object the
  legacy path queries (train events: ``train_sampler``; validation events: ``full_sampler``).
* **Destination last-update time** :math:`\max\{\tau\in T_c:\tau<t\}` is computed with integer time-ranks.
  Let :math:`U` be the sorted unique event times and :math:`\rho(\tau)` the rank of :math:`\tau` in :math:`U`
  (every query time is itself an event time, so :math:`\rho` is exact). The sorted integer keys
  :math:`c\cdot|U|+\rho(\tau)` over all events touching node :math:`c` turn "latest time strictly before
  :math:`t`" into one ``searchsorted`` on :math:`c\cdot|U|+\rho(t)`: no floating-point key arithmetic, so no
  tie or rounding hazard.

``verify_nl_fast.py`` asserts the produced model inputs and the evaluation MRR are **exactly equal** to the
legacy path's before any result from this path is used.
"""

from __future__ import annotations

import numpy as np
import torch

NO_HISTORY = -100000.0


class GpuLastUpdate:
    """Latest interaction time of each candidate strictly before each query time, on the GPU."""

    def __init__(
        self, src: np.ndarray, dst: np.ndarray, ts: np.ndarray, uniq_times: np.ndarray, device
    ) -> None:
        rank = np.searchsorted(uniq_times, ts)
        assert np.all(uniq_times[rank] == ts), (
            "event times must belong to the global unique-time table"
        )
        self.R = int(len(uniq_times))
        nodes = np.concatenate([src, dst]).astype(np.int64)
        keys = nodes * self.R + np.concatenate([rank, rank]).astype(np.int64)
        keys.sort()
        self.K = torch.from_numpy(keys).to(device)
        self.U = torch.from_numpy(np.asarray(uniq_times, np.float64)).to(device)

    def __call__(self, cand: torch.Tensor, qrank: torch.Tensor) -> torch.Tensor:
        """``cand`` ``(B, M)`` int64 node ids, ``qrank`` ``(B,)`` int64 rank of the query time -> float32 ``(B, M)``."""
        q = cand * self.R + qrank[:, None]
        pos = torch.searchsorted(self.K, q.reshape(-1)).reshape(q.shape) - 1
        kk = self.K[pos.clamp_min(0)]
        ok = (pos >= 0) & (kk // self.R == cand)
        tau = self.U[kk % self.R]
        return torch.where(ok, tau, torch.full_like(tau, NO_HISTORY)).float()


class EventTable:
    """Cached per-event source context for one split."""

    def __init__(
        self, data, sampler, uniq_times: np.ndarray, k: int, device, chunk: int = 4096
    ) -> None:
        src = np.asarray(data.src_node_ids)
        ts = np.asarray(data.node_interact_times)
        seqs, tss = [], []
        for s in range(0, len(src), chunk):
            seq, _, seq_t = sampler.get_historical_neighbors_left(
                node_ids=src[s : s + chunk], node_interact_times=ts[s : s + chunk], num_neighbors=k
            )
            seqs.append(seq)
            tss.append(seq_t)
        seq = np.concatenate(seqs)
        self.seq = torch.from_numpy(seq).to(device)
        self.seq_t = torch.from_numpy(np.concatenate(tss)).to(device)
        self.nnum = torch.from_numpy((seq != 0).sum(axis=1)).to(device)
        self.ts32 = torch.from_numpy(ts.astype(np.float32)).to(device)
        self.qrank = torch.from_numpy(np.searchsorted(uniq_times, ts).astype(np.int64)).to(device)
        self.n = len(src)


class FastData:
    """Builds model inputs on the GPU for a ``csx_train.Harness``'s data and samplers."""

    def __init__(self, h, device) -> None:
        self.h = h
        self.dev = torch.device(device)
        k = h.args.num_neighbors
        self.shift = int(h.args.dst_min_idx)
        full = h.full_data
        uniq = np.unique(np.asarray(full.node_interact_times))
        self.tr = EventTable(h.train_data, h.train_sampler, uniq, k, self.dev)
        self.vl = EventTable(h.val_data, h.full_sampler, uniq, k, self.dev)
        td = h.train_data
        self.lu_train = GpuLastUpdate(
            td.src_node_ids, td.dst_node_ids, td.node_interact_times, uniq, self.dev
        )
        self.lu_full = GpuLastUpdate(
            full.src_node_ids, full.dst_node_ids, full.node_interact_times, uniq, self.dev
        )
        self.cat_train = torch.from_numpy(np.asarray(h.cat_train, np.int64)).to(self.dev)
        self.cat_full = torch.from_numpy(np.asarray(h.cat_full, np.int64)).to(self.dev)

    def kw(
        self, table: EventTable, lu: GpuLastUpdate, ev: torch.Tensor, cand: torch.Tensor
    ) -> dict:
        seq = table.seq[ev] - self.shift + 1
        seq = torch.where(seq < 0, torch.zeros_like(seq), seq)
        sl = table.nnum[ev].clone()
        sl[sl == 0] = 1
        return {
            "src_neighb_seq": seq,
            "src_neighb_seq_len": sl,
            "neighbors_interact_times": table.seq_t[ev],
            "cur_times": table.ts32[ev],
            "test_dst": cand - self.shift + 1,
            "dst_last_update_times": lu(cand, table.qrank[ev]),
        }

    def logits_train(self, ev: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        return self.h.model.forward(**self.kw(self.tr, self.lu_train, ev, cand)).squeeze(-1)

    def logits_val(self, ev: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        return self.h.model.forward(**self.kw(self.vl, self.lu_full, ev, cand)).squeeze(-1)


def fast_evaluate(fd: FastData, sel: np.ndarray, infer_batch: int = 64, want_rr: bool = False):
    """Full-catalogue MRR with the mid-rank tie rule; ``sel`` indexes the validation split.

    :math:`\\mathrm{rank}=1+\\#\\{c:s_c>s_{c^+}\\}+\\tfrac12\\#\\{c\\ne c^+:s_c=s_{c^+}\\}`, identical to ``csx_train.evaluate``.
    """
    h = fd.h
    vd = h.val_data
    sel = np.asarray(sel)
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
    return rr if want_rr else float(rr.mean())

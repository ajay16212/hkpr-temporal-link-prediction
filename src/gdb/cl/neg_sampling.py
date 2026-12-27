r"""Variance-controlled temporal negative sampling for pairwise-BPR link prediction.

Notation. For a query :math:`q=(u,t,c^+)` over a catalogue :math:`\mathcal C` with scores :math:`s_c`,
the per-negative BPR loss is :math:`\ell_c=-\log\sigma(s_{c^+}-s_c)` and the **full-catalogue objective** is

.. math:: L(q)=\frac{1}{|\mathcal C|-1}\sum_{c\ne c^+}\ell_c .

Evaluating :math:`L` costs :math:`O(|\mathcal C|)` forward passes per query. A sampled estimator
:math:`\hat L=\frac{1}{|\mathcal C|-1}\sum_k w_k\ell_{c_k}` is **unbiased** for :math:`L` and for
:math:`\nabla_\theta L` iff :math:`\mathbb E[\sum_k w_k\,\mathbb 1\{c_k=c\}]=1` for every :math:`c\ne c^+`.

Causal strata. Partition :math:`\mathcal C\setminus\{c^+\}` into :math:`S` strata
:math:`\mathcal C_1,\dots,\mathcal C_S` that are functions of :math:`E_{<t}` only (strictly earlier
timestamps): :math:`H` (destinations the source interacted with before :math:`t`), :math:`P` (recently
frequent destinations not in :math:`H`) and :math:`N` (the rest). Only the exclusion of :math:`c^+` uses the
training label, which is legitimate supervision and never reaches inference.

Stratified estimator. Draw :math:`K_j` negatives uniformly without replacement from stratum :math:`j`, with
:math:`\sum_jK_j=K`, and weight each by :math:`w=N_j/K_j` where :math:`N_j=|\mathcal C_j|`:

.. math:: \hat L=\frac{1}{|\mathcal C|-1}\sum_{j}\frac{N_j}{K_j}\sum_{k\in S_j}\ell_{c_k},
   \qquad \sum_k w_k=\sum_jN_j=|\mathcal C|-1 .

It is unbiased. Its variance is :math:`\sum_j N_j^2\,(1-K_j/N_j)\,\sigma_j^2/K_j` (finite-population
correction included), so a stratum with :math:`K_j=N_j` (a *census*) contributes none.

Neyman allocation. Minimising that variance subject to :math:`\sum_jK_j=K` gives
:math:`K_j\propto N_j\sigma_j` (Neyman 1934), clipped to :math:`1\le K_j\le N_j`. :math:`\sigma_j` is the
within-stratum spread of the per-term gradient; we proxy it by the root second moment of the exact
score-gradient :math:`g_c=|\partial\ell_c/\partial s_c|=\sigma(s_c-s_{c^+})`, tracked as an EMA of what the
sampler itself observes (no extra forward passes).

Known results used, not claimed as new: unbiasedness of the stratified estimator and
:math:`\mathrm{Var}_{\rm Neyman}\le\mathrm{Var}_{\rm proportional}\le\mathrm{Var}_{\rm SRS}`. What is tested
here is their application with causal temporal strata and an online allocation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

STRATA = ("H", "P", "N")
EPS = 1e-6


# ------------------------------------------------------------------------------------------------
# causal masks (numpy, built once per dataset)
# ------------------------------------------------------------------------------------------------
def history_bitmap(
    src: np.ndarray, dst_idx: np.ndarray, ts: np.ndarray, n_items: int
) -> np.ndarray:
    r"""``H[i, c] = 1`` iff source ``src[i]`` interacted with item ``c`` at a time **strictly** before ``ts[i]``.

    Events must be sorted by time. Events sharing a timestamp are processed as a group whose rows are read
    *before* the group's own edges are inserted, so an event never sees a simultaneous event.
    """
    ts = np.asarray(ts)
    if ts.size and np.any(np.diff(ts) < 0):
        raise ValueError("events must be sorted by non-decreasing time")
    n = len(src)
    _, sid = np.unique(src, return_inverse=True)
    seen = np.zeros((int(sid.max()) + 1 if n else 0, n_items), dtype=bool)
    out = np.zeros((n, n_items), dtype=bool)
    bounds = np.flatnonzero(np.diff(ts) != 0) + 1
    starts = np.r_[0, bounds]
    ends = np.r_[bounds, n]
    for a, b in zip(starts, ends):
        s = sid[a:b]
        out[a:b] = seen[s]
        seen[s, dst_idx[a:b]] = True
    return out


def snapshot_ids(ts: np.ndarray, chunk: int) -> np.ndarray:
    r"""Snapshot index of each event: every event counted by snapshot ``c`` has index
    :math:`<c\cdot\text{chunk}\le` the first index with time :math:`\ge t_i`, hence time :math:`<t_i`."""
    first = np.searchsorted(ts, ts, side="left")
    return (first // chunk).astype(np.int64)


def popularity_snapshots(
    dst_idx: np.ndarray, n_items: int, chunk: int = 256, window: int = 4096, top_m: int = 32
) -> np.ndarray:
    r"""``mask[c]`` = the ``top_m`` most frequent items among the ``window`` events before index ``c*chunk``.

    Returns a ``(n_chunks + 1, n_items)`` boolean array; items with zero count are never selected.
    """
    n = len(dst_idx)
    n_chunks = n // chunk
    per = np.zeros((n_chunks + 1, n_items), dtype=np.int32)
    cid = np.minimum(np.arange(n) // chunk, n_chunks)
    np.add.at(per, (cid, dst_idx), 1)
    cum = np.vstack(
        [np.zeros((1, n_items), np.int32), np.cumsum(per, axis=0)]
    )  # cum[c] = events < c*chunk
    wch = max(1, window // chunk)
    mask = np.zeros((n_chunks + 1, n_items), dtype=bool)
    m = min(top_m, n_items)
    for c in range(n_chunks + 1):
        cnt = cum[c] - cum[max(0, c - wch)]
        if cnt.max() <= 0:
            continue
        top = np.argpartition(-cnt, m - 1)[:m]
        top = top[cnt[top] > 0]
        mask[c, top] = True
    return mask


# ------------------------------------------------------------------------------------------------
# allocation and drawing (torch)
# ------------------------------------------------------------------------------------------------
def causal_strata(H: torch.Tensor, P: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """``(B, 3, C)`` boolean strata (H, P\\H, rest), each excluding the positive. Disjoint by construction."""
    b, c = H.shape
    notpos = torch.ones_like(H, dtype=torch.bool)
    notpos[torch.arange(b, device=H.device), pos] = False
    s0 = H & notpos
    s1 = P & ~H & notpos
    s2 = ~H & ~P & notpos
    return torch.stack([s0, s1, s2], dim=1)


def neyman_allocation(n: torch.Tensor, sd: torch.Tensor, k: int, floor: int = 1) -> torch.Tensor:
    r"""Integer allocation :math:`K_j\propto N_j\sigma_j` with :math:`\min(\text{floor},N_j)\le K_j\le N_j`.

    ``n`` is ``(B, S)`` stratum sizes, ``sd`` is ``(S,)`` or ``(B, S)``. Returns ``(B, S)`` long with
    :math:`\sum_jK_j=\min(k,\sum_jN_j)` per row. Water-filling: strata whose proportional share would exceed
    their size are taken in full (census), the surplus being redistributed.
    """
    n = n.float()
    b, s = n.shape
    sd = sd.expand(b, s).clamp_min(EPS)
    keff = torch.minimum(torch.full((b,), float(k), device=n.device), n.sum(1))
    lo = torch.minimum(torch.full_like(n, float(floor)), n)
    hi = n
    free = n > 0
    kk = torch.zeros_like(n)
    for _ in range(2 * s + 2):
        fixed_sum = (kk * (~free)).sum(1)
        rem = (keff - fixed_sum).clamp_min(0.0)
        a = n * sd * free
        den = a.sum(1, keepdim=True).clamp_min(EPS)
        prop = rem[:, None] * a / den
        over = free & (prop > hi)
        under = free & (prop < lo) & ~over
        if not bool((over | under).any()):
            kk = torch.where(free, prop, kk)
            break
        # fix the violating strata at their bound; handle `over` first so the freed surplus is redistributed
        fix_over = over.any(1, keepdim=True)
        kk = torch.where(over, hi, kk)
        kk = torch.where(under & ~fix_over, lo, kk)
        free = free & ~over & ~(under & ~fix_over)
    base = torch.floor(kk + 1e-9).long()
    base = torch.minimum(base, n.long())
    frac = kk - base.float()
    rem_int = (keff.long() - base.sum(1)).clamp_min(0)
    for _ in range(s):
        elig = (base < n.long()) & (rem_int[:, None] > 0)
        score = torch.where(elig, frac, torch.full_like(frac, -1.0))
        j = score.argmax(1)
        take = elig.gather(1, j[:, None]).squeeze(1)
        base[torch.arange(b, device=n.device), j] += take.long()
        frac[torch.arange(b, device=n.device), j] = -1.0
        rem_int = rem_int - take.long()
    return base


@dataclass
class Draw:
    """A set of ``K`` negatives per query. ``w`` rows sum to :math:`|\\mathcal C|-1` for stratified draws."""

    idx: torch.Tensor  # (B, K) catalogue indices
    w: torch.Tensor  # (B, K) estimator weights N_j / K_j (0 on padding)
    sid: torch.Tensor  # (B, K) stratum id (0..S-1), -1 on padding
    valid: torch.Tensor  # (B, K) bool
    alloc: torch.Tensor  # (B, S) K_j
    sizes: torch.Tensor  # (B, S) N_j


def draw_stratified(
    strata: torch.Tensor,
    alloc: torch.Tensor,
    gen: torch.Generator | None = None,
    weighted: bool = True,
) -> Draw:
    r"""Uniform sampling without replacement inside each stratum, with the given integer quotas.

    ``strata`` is ``(B, S, C)`` bool, ``alloc`` is ``(B, S)`` long. With ``weighted=False`` the weights are
    :math:`1/K` (the biased "mixture" baseline); otherwise :math:`N_j/K_j`.
    """
    b, s, c = strata.shape
    dev = strata.device
    sizes = strata.sum(2)
    k_tot = int(alloc.sum(1).max().item())
    idxs, ws, sids, vals = [], [], [], []
    for j in range(s):
        kmax = int(alloc[:, j].max().item())
        if kmax == 0:
            continue
        keys = torch.rand(b, c, generator=gen, device=dev)
        keys = keys.masked_fill(~strata[:, j], 2.0)
        _, ix = torch.topk(keys, kmax, dim=1, largest=False)
        ok = torch.arange(kmax, device=dev)[None, :] < alloc[:, j : j + 1]
        wj = sizes[:, j : j + 1].float() / alloc[:, j : j + 1].clamp_min(1).float()
        idxs.append(ix)
        ws.append(wj.expand(b, kmax) * ok)
        sids.append(torch.full((b, kmax), j, device=dev, dtype=torch.long))
        vals.append(ok)
    ix = torch.cat(idxs, 1)
    w = torch.cat(ws, 1)
    sid = torch.cat(sids, 1)
    ok = torch.cat(vals, 1)
    order = torch.argsort((~ok).long(), dim=1, stable=True)[:, :k_tot]
    ix, w, sid, ok = (t.gather(1, order) for t in (ix, w, sid, ok))
    sid = torch.where(ok, sid, torch.full_like(sid, -1))
    if not weighted:
        w = ok.float()  # unit weights; weighted_bpr normalises by the weight sum
    return Draw(idx=ix, w=w, sid=sid, valid=ok, alloc=alloc, sizes=sizes)


def draw_uniform(notpos: torch.Tensor, k: int, gen: torch.Generator | None = None) -> Draw:
    """``k`` uniform negatives without replacement from the non-positive candidates (single stratum)."""
    strata = notpos[:, None, :]
    n = strata.sum(2)
    alloc = torch.minimum(n, torch.full_like(n, k)).long()
    return draw_stratified(strata, alloc, gen, weighted=True)


def draw_history_mix(
    H: torch.Tensor, pos: torch.Tensor, k: int, gen: torch.Generator | None = None
) -> Draw:
    r"""Heuristic *hard-negative* mixture used by temporal-graph work: ``k//2`` from the history set, the rest
    uniform from the non-history candidates, **unweighted** (hence biased for the full objective)."""
    b, c = H.shape
    notpos = torch.ones_like(H, dtype=torch.bool)
    notpos[torch.arange(b, device=H.device), pos] = False
    s_h = H & notpos
    s_n = ~H & notpos
    strata = torch.stack([s_h, s_n], dim=1)
    n = strata.sum(2)
    kh = torch.minimum(n[:, 0], torch.full_like(n[:, 0], k // 2))
    kn = torch.minimum(n[:, 1], k - kh)
    kh = torch.minimum(n[:, 0], k - kn)  # refill from H if the rest is too small
    alloc = torch.stack([kh, kn], dim=1).long()
    return draw_stratified(strata, alloc, gen, weighted=False)


class OnlineStratumScale:
    r"""EMA of :math:`\mathbb E[g^2]` per stratum, :math:`g=\sigma(s_c-s_{c^+})`; ``sd`` is its root.

    Drives :func:`neyman_allocation`. Initialised to 1 for every stratum (proportional-to-size allocation).
    """

    def __init__(
        self, n_strata: int = 3, rho: float = 0.02, device: str | torch.device = "cpu"
    ) -> None:
        self.m2 = torch.ones(n_strata, device=device)
        self.rho = rho
        self.n_updates = 0

    @property
    def sd(self) -> torch.Tensor:
        return self.m2.sqrt().clamp_min(1e-3)

    @torch.no_grad()
    def update(self, g: torch.Tensor, draw: Draw) -> None:
        for j in range(self.m2.numel()):
            m = (draw.sid == j) & draw.valid
            if bool(m.any()):
                self.m2[j] = (1 - self.rho) * self.m2[j] + self.rho * (g[m] ** 2).mean()
        self.n_updates += 1


def weighted_bpr(s_pos: torch.Tensor, s_neg: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    r"""Mean over queries of :math:`\sum_kw_k\ell_k/\sum_kw_k` with CRAFT's :math:`\ell=-\log(10^{-10}+\sigma(\Delta))`."""
    ell = -torch.log(1e-10 + torch.sigmoid(s_pos[:, None] - s_neg))
    return ((w * ell).sum(1) / w.sum(1).clamp_min(EPS)).mean()

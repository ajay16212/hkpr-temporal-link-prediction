r"""Parameter-free recency controls for the Stage 2 backbone screen (CPU, deterministic).

**LocalGlobal** (independent implementation of the rule of the Apache-2.0 tracker
``LocalGlobalRecencyComboTracker``, king/graph-heuristics [verify citation]): candidates $v$ of a
query $(u,\cdot,t)$ are ranked lexicographically by

1. local recency $\ell(u,v)$ = last time $u\to v$ was observed (never: $-\infty$),
2. global recency $g(v)$ = last time $v$ was observed as a destination (never: $-\infty$).

The tuple is encoded as one exact float64 score $s(u,v)=r(\ell)\,M + r(g)$, where $r$ maps an
observed time to $1+$ its index among the distinct observed times (never: $0$) and $M$ exceeds
every $r$; the order of $s$ equals the lexicographic order and ties are preserved, so the shared
TGB tie rule applies unchanged.

**EdgeBank** (Poursafaei et al., NeurIPS 2022 Datasets & Benchmarks [verify]) with a bounded
memory: the ``capacity`` most recently observed distinct pairs (least-recently-observed pair
evicted first); score $1$ if stored, else $0$. ``capacity=None`` = unbounded.

Both are updated only with revealed events (callers update after scoring a batch).
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np


class _TimeIndex:
    """Dense rank of observed times (times arrive in non-decreasing order)."""

    def __init__(self) -> None:
        self.last_t: float | None = None
        self.n = 0

    def rank(self, t: float) -> int:
        if self.last_t is None or t > self.last_t:
            self.n += 1
            self.last_t = t
        elif t < self.last_t:
            raise ValueError("updates must arrive in time order")
        return self.n


class LocalGlobalRecency:
    def __init__(self, max_events: int) -> None:
        self.local: dict[tuple[int, int], int] = {}
        self.glob: dict[int, int] = {}
        self.ti = _TimeIndex()
        self.m = float(max_events + 2)  # > any time rank
        if self.m * self.m >= 2**53:
            raise ValueError("too many events for an exact float64 encoding")

    def update(self, src: np.ndarray, dst: np.ndarray, t: np.ndarray) -> None:
        for u, v, tt in zip(np.asarray(src).tolist(), np.asarray(dst).tolist(),
                            np.asarray(t, np.float64).tolist(), strict=True):  # fmt: skip
            r = self.ti.rank(tt)
            self.local[(u, v)] = r
            self.glob[v] = r

    def score(self, src: np.ndarray, cand: np.ndarray) -> np.ndarray:
        """``(B, K)`` scores for ``cand[i]`` given ``src[i]`` (``-1`` = pad -> ``-inf``)."""
        cand = np.asarray(cand, np.int64)
        out = np.empty(cand.shape, np.float64)
        loc, glo, m = self.local, self.glob, self.m
        for i, u in enumerate(np.asarray(src).tolist()):
            row = cand[i].tolist()
            out[i] = [loc.get((u, v), 0) * m + glo.get(v, 0) for v in row]
        out[cand < 0] = -np.inf
        return out

    def known(self, src: int, dst: int) -> bool:
        """Whether either tracker has seen the destination (upstream ``contains_dst``)."""
        return (src, dst) in self.local or dst in self.glob


class BoundedEdgeBank:
    def __init__(self, capacity: int | None) -> None:
        if capacity is not None and capacity <= 0:
            raise ValueError("capacity must be positive or None")
        self.capacity = capacity
        self.pairs: OrderedDict[tuple[int, int], None] = OrderedDict()

    def update(self, src: np.ndarray, dst: np.ndarray, t: np.ndarray | None = None) -> None:
        for u, v in zip(np.asarray(src).tolist(), np.asarray(dst).tolist(), strict=True):
            self.pairs[(u, v)] = None
            self.pairs.move_to_end((u, v))
            if self.capacity is not None and len(self.pairs) > self.capacity:
                self.pairs.popitem(last=False)

    def score(self, src: np.ndarray, cand: np.ndarray) -> np.ndarray:
        cand = np.asarray(cand, np.int64)
        out = np.empty(cand.shape, np.float64)
        p = self.pairs
        for i, u in enumerate(np.asarray(src).tolist()):
            out[i] = [1.0 if (u, v) in p else 0.0 for v in cand[i].tolist()]
        out[cand < 0] = -np.inf
        return out

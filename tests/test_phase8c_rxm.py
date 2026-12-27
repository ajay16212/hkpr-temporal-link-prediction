"""HKPR_RXM: normalisation, gate gradient, nesting limits, ordinal recency, strict causality, parameters."""

from __future__ import annotations

import numpy as np
import pytest
import scripts.phase8_hkpr as p8
import torch
from scripts import phase8c_rxm as rxm
from tests.test_phase8_hkpr import _craft


def _row(seed: int = 0, b: int = 6, c: int = 9):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(b, c, generator=g, dtype=torch.float64)
    last = torch.randint(-1, 5, (b, c), generator=g)
    last[0] = -1  # a row with no history
    last[1, :3] = torch.tensor([4, 4, 2])  # tie on the latest link
    return z, last


def test_probabilities_normalise_exactly():
    z, last = _row()
    for gate in (-5.0, 0.0, 3.0):
        lp = rxm.mixture_log_prob(
            z,
            last,
            torch.full((z.shape[0],), gate, dtype=z.dtype),
            torch.tensor(0.7, dtype=z.dtype),
        )
        assert torch.allclose(lp.exp().sum(1), torch.ones(z.shape[0], dtype=z.dtype), atol=1e-12)
        assert torch.isfinite(lp).all()


def test_no_history_row_is_hkpr():
    z, last = _row()
    lp = rxm.mixture_log_prob(
        z, last, torch.zeros(z.shape[0], dtype=z.dtype), torch.tensor(1.0, dtype=z.dtype)
    )
    assert torch.allclose(lp[0], torch.log_softmax(z[0], 0))


def test_gate_gradient_matches_closed_form():
    z, last = _row(1)
    b = torch.zeros(z.shape[0], dtype=z.dtype, requires_grad=True)
    rho = torch.tensor(0.8, dtype=z.dtype)
    pos = torch.tensor([0, 2, 1, 3, 4, 5])
    lp = rxm.mixture_log_prob(z, last, b, rho)
    lp.gather(1, pos[:, None]).sum().backward()
    ph = torch.softmax(z, 1)
    seen = last >= 0
    r = rxm.ordinal_recency(last).to(z.dtype)
    q = torch.where(seen, torch.exp(-rho * r), torch.zeros_like(r))
    q = q / q.sum(1, keepdim=True).clamp_min(1e-300)
    g = 0.5
    p = g * q + (1 - g) * ph
    rows = torch.arange(6)
    want = g * (1 - g) * (q[rows, pos] - ph[rows, pos]) / p[rows, pos]
    want[0] = 0.0  # no-history row does not depend on the gate
    assert torch.allclose(b.grad, want, atol=1e-10)
    assert (b.grad[1:].abs() > 0).all()  # never starved where q != p_H


def test_nesting_limits():
    z, last = _row(2)
    rho = torch.tensor(1.0, dtype=z.dtype)
    lo = rxm.mixture_log_prob(z, last, torch.full((6,), -60.0, dtype=z.dtype), rho)
    assert torch.allclose(lo[1:], torch.log_softmax(z[1:], 1), atol=1e-12)
    hi = rxm.mixture_log_prob(z, last, torch.full((6,), 60.0, dtype=z.dtype), rho)
    for i in range(1, 6):
        seen = (last[i] >= 0).nonzero().flatten()
        if len(seen) < 2:
            continue
        # among seen candidates, a strictly later last link implies a strictly higher probability
        for a in seen:
            for c in seen:
                if last[i, a] > last[i, c]:
                    assert hi[i, a] > hi[i, c]
                if last[i, a] == last[i, c]:
                    assert torch.isclose(hi[i, a], hi[i, c])
        # and every seen candidate outranks every unseen one
        unseen = (last[i] < 0).nonzero().flatten()
        if len(unseen):
            assert hi[i, seen].min() > hi[i, unseen].max()


def test_ordinal_recency_ties_and_unseen():
    last = torch.tensor([[5, 5, 3, -1, 7, -1]])
    r = rxm.ordinal_recency(last)
    assert r[0, 4] == 0 and r[0, 0] == 1 and r[0, 1] == 1 and r[0, 2] == 3


def test_pair_last_rank_is_strictly_earlier():
    src = np.array([1, 1, 2, 1, 1])
    dst = np.array([7, 8, 7, 7, 8])
    ts = np.array([10.0, 20.0, 20.0, 30.0, 30.0])
    uniq = np.unique(ts)
    pl = rxm.PairLastRank(src, dst, ts, uniq, "cpu")
    s = torch.tensor([1, 1, 1, 2])
    cand = torch.tensor([[7, 8], [7, 8], [7, 8], [7, 8]])
    qrank = torch.tensor([0, 1, 2, 2])  # t=10, t=20, t=30, t=30
    out = pl(s, cand, qrank)
    assert out.tolist() == [[-1, -1], [0, -1], [0, 1], [1, -1]]  # same-time events never visible


def test_gate_features_are_causal():
    src = np.array([1, 1, 1, 1])
    dst = np.array([5, 5, 5, 6])
    ts = np.array([1.0, 2.0, 2.0, 4.0])
    f = rxm.source_gate_features(src, dst, ts, 1.0)
    # event 1 and 2 share t=2: both see only event 0
    assert np.allclose(f[1], f[2])
    assert np.isclose(f[1, 2], np.log1p(1)) and np.isclose(f[3, 2], np.log1p(3))
    assert np.isclose(f[3, 0], np.log((2 + 1) / (3 + 2)))  # events 1 and 2 repeat (5) among 3 prior


@pytest.fixture()
def installed():
    saved = (p8.add_hkpr_modules, p8.Phase8FastData, p8.HKPR_ARMS, p8.ARM_NAMES)
    rxm.p8 = p8
    rxm._orig_add, rxm._BaseData = saved[0], saved[1]
    rxm.install()
    yield
    p8.add_hkpr_modules, p8.Phase8FastData, p8.HKPR_ARMS, p8.ARM_NAMES = saved


def test_parameter_counts(installed):
    d = p8.feature_dim(2, 2, 3)
    m1 = _craft()
    a1 = p8.add_hkpr_modules(m1, torch.device("cpu"), (1.0, 10.0, 100.0), "HKPR_RXM")
    d_in = m1.output_layer.lins[0].in_features
    assert a1 == d * d_in + 3 + 5
    m2 = _craft()
    a2 = p8.add_hkpr_modules(m2, torch.device("cpu"), (1.0, 10.0, 100.0), "HKPR_RXM_FIXED")
    assert a2 == d * d_in + 3
    assert "HKPR_RXM" in p8.ARM_NAMES

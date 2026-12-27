"""HKPR_R: nesting, beta gradient identity, strict causality of the TRACE offsets, parameter count."""

from __future__ import annotations

import numpy as np
import pytest
import scripts.phase8_hkpr as p8
import torch
from scripts import phase8e_resid as res
from tests.test_phase8_hkpr import _craft


def _stream(n: int = 400, n_src: int = 12, n_dst: int = 9, seed: int = 0):
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n_src, n)
    dst = 100 + rng.integers(0, n_dst, n)
    ts = np.sort(rng.integers(0, n // 2, n)).astype(np.float64)  # many shared timestamps
    return src, dst, ts, np.unique(dst)


def _trace_small():
    cls = res._load_trace().H1Link

    class Small(cls):
        def __init__(self, meta, seed=0):
            super().__init__(meta, seed=seed, n_fit_queries=60)

    return Small


def test_beta_zero_nests_hkpr():
    z = torch.randn(4, 7)
    o = torch.randn(4, 7)
    assert torch.equal(res.residual_logits(z, o, torch.tensor(0.0)), z)


def test_beta_gradient_is_moment_mismatch():
    torch.manual_seed(0)
    z, o = torch.randn(5, 8, dtype=torch.float64), torch.randn(5, 8, dtype=torch.float64)
    pos = torch.tensor([0, 3, 7, 2, 5])
    beta = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    s = res.residual_logits(z, o, beta)
    loss = torch.nn.functional.cross_entropy(s, pos, reduction="sum")
    loss.backward()
    p = torch.softmax(s.detach(), 1)
    expected = ((p * o).sum(1) - o.gather(1, pos[:, None])[:, 0]).sum()
    assert torch.allclose(beta.grad, expected, atol=1e-10)


@pytest.mark.slow
def test_offsets_are_strictly_causal():
    src, dst, ts, cat = _stream()
    n_fit = 200
    cls = _trace_small()
    base = res.causal_trace_offsets(src, dst, ts, n_fit, cat, 0, "syn", learner_cls=cls)
    # choose an event k after the fit prefix that shares its timestamp with its predecessor
    k = next(i for i in range(n_fit + 5, len(ts)) if ts[i] == ts[i - 1])
    g0 = int(np.searchsorted(ts, ts[k], side="left"))
    dst2 = dst.copy()
    dst2[k:] = cat[(np.searchsorted(cat, dst[k:]) + 1) % len(cat)]  # perturb event k and the future
    pert = res.causal_trace_offsets(src, dst2, ts, n_fit, cat, 0, "syn", learner_cls=cls)
    g1 = int(np.searchsorted(ts, ts[k], side="right"))
    # everything up to and including k's timestamp group is scored before k is revealed
    assert np.array_equal(base[:g1], pert[:g1])
    assert g0 < k < g1
    # the perturbation must matter later, or this test could not fail
    assert not np.array_equal(base[g1:], pert[g1:])


def test_rejects_unsorted_stream():
    src, dst, ts, cat = _stream(50)
    with pytest.raises(ValueError):
        res.causal_trace_offsets(
            src, dst, ts[::-1].copy(), 20, cat, 0, "syn", learner_cls=_trace_small()
        )


@pytest.fixture()
def installed():
    saved = (p8.add_hkpr_modules, p8.Phase8FastData, p8.HKPR_ARMS, p8.ARM_NAMES)
    res.p8 = p8
    res._orig_add, res._BaseData = saved[0], saved[1]
    res.install("uci", 0)
    yield
    p8.add_hkpr_modules, p8.Phase8FastData, p8.HKPR_ARMS, p8.ARM_NAMES = saved


def test_parameter_count(installed):
    d = p8.feature_dim(2, 2, 3)
    m = _craft()
    added = p8.add_hkpr_modules(m, torch.device("cpu"), (1.0, 10.0, 100.0), "HKPR_R")
    d_in = m.output_layer.lins[0].in_features
    assert added == d * d_in + 3 + 1
    assert float(m.hkpr_resid_beta) == 1.0
    assert "HKPR_R" in p8.ARM_NAMES

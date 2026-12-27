"""HKPR_ID: beta=0 equals HKPR; large beta gives the exact decayed self-excitation (P3 at finite beta)."""

from __future__ import annotations

import math

import pytest
import scripts.phase8_hkpr as p8
import torch
from scripts import phase8b_hkpr_id as p8b
from tests.test_phase8_hkpr import _craft, _fwd, _inputs


@pytest.fixture()
def installed():
    saved = (
        p8.add_hkpr_modules,
        p8.compute_model_features,
        p8.Phase8FastData,
        p8.HKPR_ARMS,
        p8.ARM_NAMES,
    )
    p8b.p8 = p8
    p8b._orig_add = saved[0]
    p8b._BaseData = saved[2]
    p8b.install()
    yield
    (
        p8.add_hkpr_modules,
        p8.compute_model_features,
        p8.Phase8FastData,
        p8.HKPR_ARMS,
        p8.ARM_NAMES,
    ) = saved


def _ctx(seq, times, cur, cand):
    valid = seq != 0
    eq = (seq[:, None, :] == cand[:, :, None]) & valid[:, None, :]
    return ((cur[:, None] - times).clamp_min(0), valid, eq)


def test_beta_zero_init_identity_and_param_count(installed):
    model = _craft()
    inp = _inputs()
    base = _fwd(model, *inp).detach()
    added = p8.add_hkpr_modules(model, torch.device("cpu"), (1.0, 10.0, 100.0), "HKPR_ID")
    d_in = model.output_layer.lins[0].in_features
    assert added == p8.feature_dim(2, 2, 3) * d_in + 3 + 4
    seq, times, cur, cand, lu = inp
    model._hkpr_ctx = _ctx(seq, times, cur, cand)
    out = _fwd(model, *inp)
    assert torch.equal(base, out.detach())
    model.hkpr_adapter.weight.data.normal_(std=0.1)
    model._hkpr_ctx = _ctx(seq, times, cur, cand)
    _fwd(model, *inp).square().mean().backward()
    assert model.hkpr_id_beta.grad is not None


def test_beta_zero_features_equal_hkpr(installed):
    model = _craft()
    p8.add_hkpr_modules(model, torch.device("cpu"), (1.0, 10.0, 100.0), "HKPR_ID")
    seq, times, cur, cand, lu = _inputs()
    captured = {}

    def grab(_m, args):
        captured["x"] = args[0]

    with torch.no_grad():
        model._hkpr_ctx = _ctx(seq, times, cur, cand)
        model.cross_attention(
            model.LayerNorm(model.node_embedding(cand)),
            torch.zeros(2, 1, 4, 5),
            model.LayerNorm(model.node_embedding(seq) + model.position_embedding.weight[:5]),
        )
        s = p8.scores_from_cache(model)
        f_hkpr = p8.hkpr_features(
            s, *_ctx(seq, times, cur, cand)[:2], torch.exp(model.hkpr_log_tau), 3
        )
        model._hkpr_ctx = _ctx(seq, times, cur, cand)
        f_id = p8.compute_model_features(model)
    assert torch.allclose(f_hkpr, f_id)


def test_large_beta_gives_exact_decayed_self_excitation():
    hist = torch.tensor([[3, 5, 3, 7]])
    cand = torch.tensor([[3]])
    age = torch.tensor([[4.0, 3.0, 1.0, 0.5]], dtype=torch.float64)
    valid = torch.ones(1, 4, dtype=torch.bool)
    s = torch.tensor([[[[0.3, -0.2, 0.1, 0.4]]]], dtype=torch.float64)
    beta, theta = 60.0, 2.0
    eq = (hist[:, None, :] == cand[:, :, None]).double()[:, None]
    f = p8.hkpr_features([s + beta * eq], age, valid, torch.tensor([theta], dtype=torch.float64), 1)
    ell = (f[0, 0, 0] + f[0, 0, 1]).item()
    expected = math.log(math.exp(-4 / theta + 0.3) + math.exp(-1 / theta + 0.1))
    assert abs((ell - beta) - expected) < 1e-9

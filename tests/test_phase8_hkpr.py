"""Correctness tests for the Phase 8 Hawkes-kernel partition readout (HKPR).

P1  softmax shift invariance (scope: per (query, candidate, layer, head) shift constant in m)
P2  exp(phi + kappa) equals the exponential-kernel Hawkes sum exactly
P3  repeat-count nesting as a limit (beta -> inf, theta -> inf)
plus zero-init identity, candidate permutation equivariance, history-reveal causality.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
from scripts.phase8_hkpr import (
    KAPPA_FLOOR,
    add_hkpr_modules,
    feature_dim,
    hkpr_features,
)

CRAFT_ROOT = Path(r"D:\R\CRAFT")


def _craft():
    if not CRAFT_ROOT.is_dir():
        pytest.skip("CRAFT checkout not available")
    if str(CRAFT_ROOT) not in sys.path:
        sys.path.insert(0, str(CRAFT_ROOT))
    from models.CRAFT import CRAFT

    torch.manual_seed(0)
    model = CRAFT(
        n_layers=2,
        n_heads=2,
        hidden_size=16,
        hidden_dropout_prob=0.0,
        attn_dropout_prob=0.0,
        hidden_act="gelu",
        layer_norm_eps=1e-12,
        initializer_range=0.2,
        n_nodes=12,
        max_seq_length=5,
        device="cpu",
        loss_type="CE",
        use_pos=True,
        output_cat_time_intervals=True,
        output_cat_repeat_times=True,
        num_output_layer=2,
        emb_dropout_prob=0.0,
    )
    model.eval()
    return model


def _inputs(b=2, c=4, l_len=5):
    g = torch.Generator().manual_seed(3)
    seq = torch.randint(1, 12, (b, l_len), generator=g)
    seq[0, :2] = 0  # padding in row 0
    times = torch.sort(torch.rand(b, l_len, generator=g) * 10, dim=1).values
    cur = torch.full((b,), 20.0)
    cand = torch.randint(1, 12, (b, c), generator=g)
    lu = torch.rand(b, c, generator=g) * 5
    return seq, times, cur, cand, lu


def _fwd(model, seq, times, cur, cand, lu):
    return model(
        seq, (seq != 0).sum(1).clamp_min(1), times, cur, test_dst=cand, dst_last_update_times=lu
    )


# ---------------------------------------------------------------- P1
def test_p1_attention_readout_is_shift_invariant_on_real_craft_layer():
    """Adding b(c) to every logit of a candidate row leaves CRAFT's attention output unchanged."""
    model = _craft()
    mha = model.cross_attention.layer[0].multi_head_attention
    torch.manual_seed(1)
    q = torch.randn(2, 3, 16)
    k = torch.randn(2, 5, 16)
    mask = torch.zeros(2, 1, 3, 5)
    base = mha(q, mask, k)
    # shift via the attention mask term, which enters additively before softmax:
    shift = torch.randn(2, 1, 3, 1) * 50.0  # constant over m, varies by candidate
    shifted = mha(q, mask + shift, k)
    assert torch.allclose(base, shifted, atol=1e-5)


def test_p1_single_history_item_readout_carries_no_affinity():
    """With one valid history item the softmax weight is 1 for every candidate, so
    attention-output minus residual query is identical across candidates."""
    model = _craft()
    mha = model.cross_attention.layer[0].multi_head_attention
    torch.manual_seed(2)
    q = torch.randn(1, 4, 16)
    k = torch.randn(1, 5, 16)
    mask = torch.full((1, 1, 4, 5), -10000.0)
    mask[..., 2] = 0.0
    out = mha(q, mask, k) - q
    assert torch.allclose(out[0, 0], out[0, 1:], atol=1e-5)


def test_p1_hkpr_phi_shifts_exactly_by_b():
    torch.manual_seed(4)
    s = torch.randn(2, 2, 3, 5)
    age = torch.rand(2, 5) * 3
    valid = torch.ones(2, 5, dtype=torch.bool)
    tau = torch.tensor([1.0, 10.0, 100.0])
    b = torch.randn(2, 1, 3, 1)
    f0 = hkpr_features([s], age, valid, tau, 3)
    f1 = hkpr_features([s + b], age, valid, tau, 3)
    d = (f1 - f0)[..., : 2 * 3]  # phi block (H=2, J=3)
    expected = b.squeeze(-1).squeeze(1)[:, :, None].expand(-1, -1, 6)
    assert torch.allclose(d, expected, atol=1e-5)
    assert torch.equal(f0[..., 6:], f1[..., 6:])  # kappa and indicator unchanged


# ---------------------------------------------------------------- P2
def test_p2_hawkes_intensity_equivalence_float64():
    torch.manual_seed(5)
    b, h, c, l_len = 3, 2, 4, 6
    s = torch.randn(b, h, c, l_len, dtype=torch.float64) * 3
    # ages kept below 10 * tau_min so kappa stays above KAPPA_FLOOR; the identity is
    # exact for unclamped kappa, and phi alone is exact for any age (tested below).
    age = torch.rand(b, l_len, dtype=torch.float64) * 5
    valid = torch.rand(b, l_len) > 0.3
    valid[:, 0] = True
    tau = torch.tensor([0.5, 5.0, 50.0], dtype=torch.float64)
    f = hkpr_features([s], age, valid, tau, 3)
    for j in range(3):
        k = torch.exp(-age / tau[j]) * valid
        intensity = (k[:, None, None, :] * torch.exp(s)).sum(-1)  # (B,H,C)
        phi = f[..., j * h : (j + 1) * h]  # layout: per layer, per scale, H heads
        kappa = f[..., 2 * 3 + j]
        recon = torch.exp(phi + kappa[..., None]).permute(0, 2, 1)
        assert torch.allclose(recon, intensity, rtol=1e-10)


def test_p2_phi_is_exact_kernel_weighted_log_mean_exp_for_any_age():
    torch.manual_seed(6)
    s = torch.randn(2, 1, 3, 4, dtype=torch.float64)
    age = torch.rand(2, 4, dtype=torch.float64) * 500
    valid = torch.ones(2, 4, dtype=torch.bool)
    tau = torch.tensor([3.0], dtype=torch.float64)
    f = hkpr_features([s], age, valid, tau, 1)
    w = torch.softmax(-age / tau, dim=1)
    phi = torch.log((w[:, None, None, :] * torch.exp(s)).sum(-1)).permute(0, 2, 1)[..., 0]
    assert torch.allclose(f[..., 0], phi, rtol=1e-10)


def test_p2_phi_is_finite_for_very_old_histories():
    s = torch.randn(1, 1, 2, 3)
    age = torch.tensor([[1e7, 2e7, 3e7]])
    valid = torch.ones(1, 3, dtype=torch.bool)
    f = hkpr_features([s], age, valid, torch.tensor([1.0]), 1)
    assert torch.isfinite(f).all()
    # phi is dominated by the most recent event (age 1e7) as theta -> 0
    assert torch.allclose(f[0, :, 0], s[0, 0, :, 0], atol=1e-4)
    assert f[0, 0, 1].item() == KAPPA_FLOOR


# ---------------------------------------------------------------- P3
def test_p3_repeat_count_is_a_limit_of_the_log_partition():
    hist = torch.tensor([[3, 5, 3, 7, 3]])
    cands = torch.tensor([3, 5, 9])
    valid = torch.ones(1, 5, dtype=torch.bool)
    age = torch.ones(1, 5)
    for beta in (20.0, 40.0):
        s = beta * (hist[:, None, None, :] == cands[None, None, :, None]).float()  # (1,1,3,5)
        f = hkpr_features(
            [s.double()], age.double(), valid, torch.tensor([1e12], dtype=torch.float64), 1
        )
        ell = f[0, :, 0] + f[0, :, 1]  # phi + kappa
        n = torch.tensor([3.0, 1.0, 0.0], dtype=torch.float64)
        assert torch.allclose(ell[:2] - beta, torch.log(n[:2]), atol=1e-6)
        assert abs(ell[2].item() - math.log(5.0)) < 1e-9  # no repeat: log L


def test_p3_finite_theta_gives_decayed_repeat_count():
    hist = torch.tensor([[3, 5, 3]])
    age = torch.tensor([[4.0, 2.0, 1.0]], dtype=torch.float64)
    valid = torch.ones(1, 3, dtype=torch.bool)
    beta, theta = 50.0, 2.0
    s = beta * (hist[:, None, None, :] == torch.tensor([3])[None, None, :, None]).double()
    f = hkpr_features([s], age, valid, torch.tensor([theta], dtype=torch.float64), 1)
    ell = (f[0, 0, 0] + f[0, 0, 1]).item()
    expected = math.log(math.exp(-4 / theta) + math.exp(-1 / theta))
    assert abs((ell - beta) - expected) < 1e-9


# ---------------------------------------------------------------- integration
def _attach(model, arm="HKPR"):
    return add_hkpr_modules(model, torch.device("cpu"), (1.0, 10.0, 100.0), arm)


def _ctx(seq, times, cur):
    return ((cur[:, None] - times).clamp_min(0), seq != 0)


def test_zero_init_recovers_craft_and_parameter_count():
    model = _craft()
    inp = _inputs()
    base = _fwd(model, *inp).detach()
    added = _attach(model)
    out_dim = model.output_layer.lins[0].in_features
    assert added == feature_dim(2, 2, 3) * out_dim + 3
    assert feature_dim(2, 2, 3) == 2 * 2 * 3 + 3 + 1
    model._hkpr_ctx = _ctx(inp[0], inp[1], inp[2])
    out = _fwd(model, *inp)
    assert torch.equal(base, out.detach())
    out.square().mean().backward()
    assert model.hkpr_adapter.weight.grad.abs().sum() > 0


def test_nodecay_and_kernel_only_parameter_counts():
    m1, m2 = _craft(), _craft()
    out_dim = m1.output_layer.lins[0].in_features
    assert _attach(m1, "HKPR_NODECAY") == feature_dim(2, 2, 3) * out_dim
    assert _attach(m2, "HKPR_KERNEL_ONLY") == feature_dim(2, 2, 3) * out_dim + 3


def test_candidate_permutation_equivariance():
    model = _craft()
    _attach(model)
    model.hkpr_adapter.weight.data.normal_(std=0.3)
    seq, times, cur, cand, lu = _inputs()
    model._hkpr_ctx = _ctx(seq, times, cur)
    with torch.no_grad():
        z = _fwd(model, seq, times, cur, cand, lu).squeeze(-1)
        perm = torch.tensor([3, 1, 0, 2])
        model._hkpr_ctx = _ctx(seq, times, cur)
        zp = _fwd(model, seq, times, cur, cand[:, perm], lu[:, perm]).squeeze(-1)
    assert torch.allclose(z[:, perm], zp, atol=1e-6)


def test_features_ignore_padded_positions():
    """Changing logits or ages at padded (invalid) history slots does not change features."""
    torch.manual_seed(9)
    s = torch.randn(2, 2, 3, 5)
    age = torch.rand(2, 5)
    valid = torch.ones(2, 5, dtype=torch.bool)
    valid[0, :2] = False
    tau = torch.tensor([1.0, 10.0])
    f = hkpr_features([s], age, valid, tau, 2)
    s2, age2 = s.clone(), age.clone()
    s2[0, :, :, :2] = 1e3
    age2[0, :2] = 0.0
    f2 = hkpr_features([s2], age2, valid, tau, 2)
    assert torch.allclose(f, f2)


def test_empty_history_rows_are_finite_and_flagged():
    s = torch.randn(1, 2, 3, 4)
    age = torch.zeros(1, 4)
    valid = torch.zeros(1, 4, dtype=torch.bool)
    f = hkpr_features([s], age, valid, torch.tensor([1.0]), 1)
    assert torch.isfinite(f).all()
    assert torch.all(f[..., :2] == 0)
    assert torch.all(f[..., 2] == KAPPA_FLOOR)
    assert torch.all(f[..., 3] == 1)


def test_history_time_guard_tolerates_float32_rounding_only():
    from scripts.phase8_hkpr import check_history_times

    q = torch.tensor([2678390.016, 100.0], dtype=torch.float64)
    valid = torch.ones(2, 2, dtype=torch.bool)
    # strictly earlier by 1 ms in float64, but float32 rounding makes it look later
    h_true = torch.tensor([[2678390.015, 2678000.0], [99.0, 50.0]], dtype=torch.float64)
    h32 = h_true.to(torch.float32).to(torch.float64)
    check_history_times(q[:, None] - h32, valid, q)  # must not raise
    late = h32.clone()
    late[1, 0] = 101.0  # one full second after the query: a real violation
    with pytest.raises(RuntimeError):
        check_history_times(q[:, None] - late, valid, q)

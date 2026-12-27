r"""CSX -- Candidate-Set eXchange over CRAFT.

Motivation, measured. CRAFT's scorer is **strictly pointwise across candidates**:
``models/CRAFT.py:126-131`` makes every candidate an independent *query* of a cross-attention
block whose keys/values are the source's history, with an attention mask
(``get_attention_mask``) of shape ``[B, 1, n_cand, L]`` that never couples two candidates, and
``output_layer`` is then applied per candidate. So ``s(u, c, t)`` factorises over ``c``. It is
also trained **pairwise on one negative** (``train_link_prediction.py:45``,
``loss = -log sigma(s+ - s-)``), while the reported metric is MRR over the whole catalogue.

CSX changes exactly two things, and the ablation separates them:

1. **Listwise full-catalogue objective.** ``L_q = -log( exp s(c+) / sum_{c in C} exp s(c) )``,
   the exact log-likelihood of the ranking model MRR scores, with **no negative sampling**
   (tractable: the catalogues here are 87-1862 destinations).
2. **Candidate-set exchange.** A permutation-equivariant self-attention block over the
   *candidate* axis, inserted between CRAFT's cross-attention output and ``output_layer``:

       h'_c = h_c + tanh(g) * MHSA({h_c'}_{c' in C})_c ,      s(c) = head(h'_c)

   so ``s(c)`` depends on the candidate multiset and no longer factorises.

**Proposition (strict containment).** The exchange gate ``g`` is initialised to 0 and
``tanh(0) = 0``, so at initialisation ``h' = h`` and CSX's score function is *identical* to
CRAFT's. The pointwise family is therefore the exact subfamily ``g = 0``, and CSX contains
CRAFT. Any gain must be learned, and ``g``'s trajectory is logged.

**Proposition (no positional leakage).** The exchange uses multi-head self-attention with **no
positional encoding on the candidate axis**, and the head is shared across candidates. The map
from the candidate sequence to the score vector is therefore equivariant: permuting the
candidates permutes the scores identically. The positive's slot index is thus not representable,
so the model cannot identify the positive by position -- a structural guarantee, not a test.
``verify_equivariance`` checks it numerically anyway.

Training also presents the **full catalogue in catalogue order**, with the positive at its own
catalogue index rather than at slot 0, so there is no appended-positive construction at all
(cf. the L55/L56 leak, where a candidate-blind key averaged over a slot that held the truth).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def build_csx(
    craft_cls,
    *,
    exchange: bool,
    n_exch_heads: int,
    exch_dropout: float,
    shuffle_exchange: bool,
    time_bias: bool = False,
    shuffle_time_bias: bool = False,
):
    """Build a CSX subclass of CRAFT's own class object (imported from the CRAFT repo)."""

    class CSXCraft(craft_cls):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.exchange = exchange
            self.shuffle_exchange = shuffle_exchange
            d = self.output_layer.__dict__.get("_input_dim", None)
            if d is None:
                # recompute CRAFT's output_dim from its own flags
                trm = self.hidden_size * (2 if self.input_cat_time_intervals else 1)
                d = trm
                if self.output_cat_time_intervals:
                    d += self.hidden_size
                if self.output_cat_repeat_times:
                    d += self.hidden_size
            self.exch_dim = int(d)
            self.time_bias = time_bias
            self.shuffle_time_bias = shuffle_time_bias
            if exchange and time_bias:
                # Relative-recency bias: attention between candidates c, c' is modulated by a
                # learned function of the gap between their last-update times. This is the
                # SET-RELATIVE TEMPORAL quantity that no pointwise scorer can express and that
                # content/position-based candidate-set rerankers (PRM, SetRank) do not have.
                # It depends only on candidate attributes, never on slot index, so equivariance
                # is preserved.
                self.tbias = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, n_exch_heads))
            if exchange:
                self.exch_norm = nn.LayerNorm(self.exch_dim, eps=self.layer_norm_eps)
                self.exch_attn = nn.MultiheadAttention(
                    self.exch_dim, n_exch_heads, dropout=exch_dropout, batch_first=True
                )
                # zero-init gate => CSX == CRAFT at initialisation (strict containment)
                self.exch_gate = nn.Parameter(torch.zeros(1))

        def candidate_feats(self, **kw):
            """CRAFT's per-candidate features, i.e. its forward with the head removed."""
            head = self.output_layer
            self.output_layer = nn.Identity()
            try:
                return super().forward(**kw)
            finally:
                self.output_layer = head

        def _time_bias(self, lu, n_heads):
            """Additive attention bias ``[B*n_heads, M, M]`` from pairwise last-update gaps."""
            have = (lu > -1e4).float()
            d = lu.unsqueeze(-1) - lu.unsqueeze(-2)  # (B, M, M)
            both = have.unsqueeze(-1) * have.unsqueeze(-2)
            feat = torch.stack(
                [torch.log1p(d.abs().clamp(max=1e9)) * both, torch.sign(d) * both, both], dim=-1
            )
            b = self.tbias(feat) * both.unsqueeze(-1)  # (B, M, M, H)
            b = b.permute(0, 3, 1, 2)  # (B, H, M, M)
            return b.reshape(-1, b.shape[-2], b.shape[-1])

        def forward(self, **kw):
            f = self.candidate_feats(**kw)
            if self.exchange:
                z = self.exch_norm(f)
                bias = None
                if self.time_bias:
                    lu = kw["dst_last_update_times"].float()
                    if self.shuffle_time_bias:
                        # CONTROL for the ONLY component without prior art: permute which
                        # candidate's last-update time is used, so the DISTRIBUTION of pairwise
                        # gaps is preserved exactly but a candidate no longer receives a bias
                        # derived from its OWN recency. Same parameters, same FLOPs.
                        lu = lu[:, torch.randperm(lu.shape[1], device=lu.device)]
                    bias = self._time_bias(lu, self.exch_attn.num_heads).to(z.dtype)
                if self.shuffle_exchange:
                    # CONTROL: each candidate receives another candidate's aggregated
                    # context. Same parameters, same FLOPs, correspondence destroyed.
                    perm = torch.randperm(z.shape[1], device=z.device)
                    a, _ = self.exch_attn(z[:, perm], z, z, need_weights=False, attn_mask=bias)
                    inv = torch.empty_like(perm)
                    inv[perm] = torch.arange(perm.numel(), device=perm.device)
                    a = a[:, inv]
                else:
                    a, _ = self.exch_attn(z, z, z, need_weights=False, attn_mask=bias)
                f = f + torch.tanh(self.exch_gate) * a
            if getattr(self, "_break_equivariance", False):
                # positive control only: a candidate-index-dependent term, which a
                # permutation-equivariant map cannot contain.
                f = f + torch.arange(f.shape[1], device=f.device, dtype=f.dtype)[None, :, None]
            return self.output_layer(f.view(-1, f.shape[-1])).view(f.shape[0], f.shape[1], -1)

    return CSXCraft


@torch.no_grad()
def verify_equivariance(
    model,
    kw,
    n_perm: int = 3,
    seed: int = 0,
    force_gate: float | None = None,
    break_it: bool = False,
) -> float:
    """Max abs deviation between ``s(perm(C))`` and ``perm(s(C))``.

    ``force_gate`` temporarily sets the exchange gate so the block is actually ACTIVE: at
    initialisation ``tanh(g) = 0`` multiplies the exchange term away, which makes the check
    vacuous (it cannot fail). ``break_it`` is the positive control -- it injects a
    candidate-index-dependent term, which MUST make the deviation large; if it does not, the
    test is not measuring what it claims.
    """
    model.eval()
    saved = None
    if force_gate is not None and hasattr(model, "exch_gate"):
        saved = model.exch_gate.detach().clone()
        import math

        model.exch_gate.fill_(math.atanh(force_gate))
    prev_break = getattr(model, "_break_equivariance", False)
    model._break_equivariance = break_it
    try:
        return _equiv(model, kw, n_perm, seed)
    finally:
        model._break_equivariance = prev_break
        if saved is not None:
            model.exch_gate.copy_(saved)


@torch.no_grad()
def _equiv(model, kw, n_perm: int, seed: int) -> float:
    g = torch.Generator(device="cpu").manual_seed(seed)
    base = model.forward(**kw).squeeze(-1)
    worst = 0.0
    for _ in range(n_perm):
        p = torch.randperm(kw["test_dst"].shape[1], generator=g)
        kw2 = dict(kw)
        kw2["test_dst"] = kw["test_dst"][:, p]
        kw2["dst_last_update_times"] = kw["dst_last_update_times"][:, p]
        got = model.forward(**kw2).squeeze(-1)
        worst = max(worst, float((got - base[:, p]).abs().max()))
    return worst

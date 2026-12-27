"""Source-conditional competing-risk objective for temporal destination ranking.

For source event ``i`` with a prior source event, let ``g_i`` be the inter-event
gap divided by the median positive source gap in the fit prefix. Given full-catalogue
logits ``z_i``, the dimensionless candidate rates are ``lambda_iv = exp(z_iv)/|C|``.
Under a piecewise-constant competing-risk approximation, the event-time and mark
negative log likelihood, omitting the fixed time-unit constant, is

    L_i = log(|C|) - z_i,y + g_i * mean_v exp(z_i,v).

The first event for each source is left-truncated and uses ordinary full-catalogue
cross entropy. Timestamp ties share the previous strictly earlier source timestamp.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


def source_interevent_gaps(
    source_ids: np.ndarray,
    timestamps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return pre-reveal source gaps, prior-history flags, and their median scale.

    All interactions tied at a timestamp are evaluated against source history from
    strictly earlier timestamps. The median is computed only on positive gaps in the
    supplied fit prefix, so validation and confirmation events cannot affect it.
    """
    src = np.asarray(source_ids, dtype=np.int64)
    ts = np.asarray(timestamps, dtype=np.float64)
    if src.ndim != 1 or ts.ndim != 1 or len(src) != len(ts):
        raise ValueError("source_ids and timestamps must be aligned one-dimensional arrays")
    if not np.isfinite(ts).all() or np.any(np.diff(ts) < 0):
        raise ValueError("timestamps must be finite and nondecreasing")

    raw_gaps = np.zeros(len(src), dtype=np.float64)
    has_prior = np.zeros(len(src), dtype=np.bool_)
    last_time: dict[int, float] = {}
    starts = np.r_[0, np.flatnonzero(ts[1:] != ts[:-1]) + 1]
    stops = np.r_[starts[1:], len(ts)]
    for lo, hi in zip(starts, stops, strict=True):
        time = float(ts[lo])
        for i in range(int(lo), int(hi)):
            source = int(src[i])
            previous = last_time.get(source)
            if previous is not None:
                gap = time - previous
                if gap <= 0.0:
                    raise ValueError("a repeated source must have a strictly earlier timestamp")
                raw_gaps[i] = gap
                has_prior[i] = True
        for source in src[int(lo) : int(hi)]:
            last_time[int(source)] = time

    positive = raw_gaps[has_prior]
    scale = float(np.median(positive)) if len(positive) else 1.0
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("median positive source gap must be finite and positive")
    return raw_gaps / scale, has_prior, scale


def source_competing_risk_loss(
    logits: Tensor,
    targets: Tensor,
    normalized_gaps: Tensor,
    has_prior: Tensor,
    *,
    max_log_survival: float = 30.0,
) -> tuple[Tensor, dict[str, float]]:
    """Compute the matched listwise / source-gap competing-risk objective.

    The exponential survival term is evaluated in log space and fails explicitly if
    its value would exceed ``max_log_survival``; it is never silently clipped.
    """
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must have shape (batch, at least two candidates)")
    batch, candidates = logits.shape
    if (
        targets.shape != (batch,)
        or normalized_gaps.shape != (batch,)
        or has_prior.shape != (batch,)
    ):
        raise ValueError("targets and source-gap tensors must match the logits batch")
    if targets.dtype != torch.long or has_prior.dtype != torch.bool:
        raise ValueError("targets must be torch.long and has_prior must be torch.bool")
    if torch.any(targets < 0) or torch.any(targets >= candidates):
        raise IndexError("target index is outside the candidate catalogue")
    if not torch.isfinite(logits).all() or not torch.isfinite(normalized_gaps).all():
        raise FloatingPointError("non-finite score or source gap")
    if torch.any(normalized_gaps < 0.0) or torch.any(normalized_gaps[has_prior] <= 0.0):
        raise ValueError("prior-source gaps must be positive and all gaps nonnegative")

    positive = logits.gather(1, targets[:, None]).squeeze(1)
    log_mean_rate = torch.logsumexp(logits, dim=1) - math.log(candidates)
    ce = F.cross_entropy(logits, targets, reduction="none")

    gap = normalized_gaps.to(dtype=logits.dtype)
    log_gap = torch.log(gap[has_prior])
    log_survival = log_mean_rate[has_prior] + log_gap
    if len(log_survival) and (
        not torch.isfinite(log_survival).all()
        or float(log_survival.detach().max().cpu()) > max_log_survival
    ):
        raise FloatingPointError(
            "competing-risk survival term exceeds its declared numerical limit"
        )
    risk_nll = logits.new_empty(batch)
    risk_nll[has_prior] = math.log(candidates) - positive[has_prior] + torch.exp(log_survival)
    risk_nll[~has_prior] = ce[~has_prior]
    loss = risk_nll.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("competing-risk objective produced a non-finite loss")
    return loss, {
        "prior_source_share": float(has_prior.float().mean().detach().cpu()),
        "mean_normalized_gap": float(gap[has_prior].mean().detach().cpu())
        if has_prior.any()
        else 0.0,
        "max_log_survival": float(log_survival.detach().max().cpu()) if len(log_survival) else 0.0,
    }

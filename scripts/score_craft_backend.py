"""Model-forward backend for :mod:`scripts.score_craft_val`.

Exposes a single entry point::

    score_events(...) -> (pos_scores[n], neg_scores[n, M])

and nothing else. The scorer owns the protocol (which events, which candidates, which
tie convention); this module owns only "run the trained network over these
(source, candidate, time) triples".

Faithfulness to the trainer
---------------------------
The model is not rebuilt by hand. ``train_link_prediction.get_model`` is imported and
called with an ``args`` namespace produced by CRAFT's own ``get_link_prediction_args``,
so every hyper-parameter default, the ``item_size``/``dst_min_idx`` branch and the
``nn.Sequential(backbone, link_predictor)`` wrapping are whatever the training run used.
Only the checkpoint weights are added.

Temporal correctness
--------------------
Both backbones are stateless at inference: all history enters through
``NeighborSampler.get_historical_neighbors_left``, which cuts each node's sorted
interaction list at ``np.searchsorted(times, t)`` -- side ``"left"``, hence **strictly**
before ``t``. The query event itself and anything sharing its timestamp are therefore
invisible, and because the stream is chronological no later event can enter a candidate's
context either. ``scripts/verify_score_backend.py`` checks both of these on real data
rather than taking them on trust.

``dst_last_update_times``
-------------------------
CRAFT needs, for every candidate ``c`` and query time ``t``, the time of ``c``'s most
recent interaction strictly before ``t``. Asking the sampler for that one value per
candidate costs one Python-level call per (query, candidate) pair -- 8.5 M calls for a
single full-catalogue pass over tgbl-uci's validation-B. :func:`last_update_times` reads
the same sorted arrays with one vectorised ``searchsorted`` per distinct candidate
instead. It is a shortcut, so it is checked for exact equality against the sampler's own
output in ``verify_score_backend.py``; it is never assumed.
"""

from __future__ import annotations

import logging
import os
import pathlib
import sys
import time

import numpy as np
import torch

CRAFT_ROOT = pathlib.Path(r"D:\R\CRAFT")

NO_HISTORY = -100000.0
"""Sentinel CRAFT uses for "this candidate has no interaction before ``t``"."""


# --------------------------------------------------------------------------- setup


def _in_craft_root():
    """CRAFT reads ``./data`` and imports ``utils.*`` relative to its own root."""
    cwd = os.getcwd()
    os.chdir(CRAFT_ROOT)
    if str(CRAFT_ROOT) not in sys.path:
        sys.path.insert(0, str(CRAFT_ROOT))
    return cwd


def build_args(dataset: str, model_name: str, seed: int, gpu: int, extra: list[str] | None = None):
    """``args`` exactly as the trainer parsed it, via CRAFT's own parser."""
    cwd = _in_craft_root()
    try:
        from utils.load_configs import get_link_prediction_args

        argv = [
            "score",
            "--dataset_name",
            dataset,
            "--model_name",
            model_name,
            "--seed",
            str(seed),
            "--gpu",
            str(gpu),
        ] + list(extra or [])
        saved, sys.argv = sys.argv, argv
        try:
            args = get_link_prediction_args(is_evaluation=False)
        finally:
            sys.argv = saved
    finally:
        os.chdir(cwd)
    return args


def _apply_size_branch(args, full_data) -> None:
    """The trainer's bipartite / non-bipartite ``item_size`` branch, verbatim."""
    bipartite = bool(args.is_bipartite) or args.dataset_name in [
        "GoogleLocal",
        "ML-20M",
        "Taobao",
        "Yelp",
        "mooc",
        "lastfm",
        "reddit",
        "wikipedia",
    ]
    if bipartite:
        args.user_size = full_data.src_node_ids.max() - full_data.src_node_ids.min() + 1
        args.item_size = full_data.dst_node_ids.max() - full_data.dst_node_ids.min() + 1
        args.node_size = args.user_size + args.item_size
        args.dst_min_idx = full_data.dst_node_ids.min()
        args.src_min_idx = full_data.src_node_ids.min()
    else:
        args.user_size = full_data.max_node_id
        args.item_size = full_data.max_node_id
        args.node_size = args.user_size
        args.dst_min_idx = 1
        args.src_min_idx = 1


class ScoringContext:
    """Data, neighbour sampler and loaded model for one (dataset, checkpoint)."""

    def __init__(
        self,
        dataset: str,
        model_name: str,
        checkpoint: str,
        seed: int,
        gpu: int,
        extra_args: list[str] | None = None,
        sampler_data: str = "full",
    ):
        self.dataset = dataset
        self.model_name = model_name
        self.checkpoint = str(checkpoint)
        self.args = build_args(dataset, model_name, seed, gpu, extra_args)
        cwd = _in_craft_root()
        try:
            from train_link_prediction import get_model
            from utils.DataLoader import get_link_prediction_data
            from utils.utils import get_neighbor_sampler, set_random_seed

            lg = logging.getLogger("score_backend")
            out = get_link_prediction_data(
                dataset_name=dataset,
                dataset_path=self.args.dataset_path,
                use_edge_feat=self.args.use_edge_feat,
                use_node_feat=self.args.use_node_feat,
                logger=lg,
            )
            (node_feat, edge_feat, full_data, train_data, val_data, test_data, _, _, _) = out
            self.full_data, self.train_data = full_data, train_data
            self.val_data, self.test_data = val_data, test_data
            _apply_size_branch(self.args, full_data)

            # `sampler_data="prefix"` exists only so verify_score_backend.py can show
            # that dropping the test events changes no validation-B context.
            if sampler_data == "full":
                src_data = full_data
            elif sampler_data == "prefix":
                src_data = self._prefix_data(full_data, train_data, val_data)
            else:
                raise ValueError(sampler_data)

            train_sampler = get_neighbor_sampler(
                data=train_data,
                sample_neighbor_strategy=self.args.sample_neighbor_strategy,
                time_scaling_factor=self.args.time_scaling_factor,
                seed=0,
            )
            self.sampler = get_neighbor_sampler(
                data=src_data,
                sample_neighbor_strategy=self.args.sample_neighbor_strategy,
                time_scaling_factor=self.args.time_scaling_factor,
                seed=1,
            )

            set_random_seed(seed)
            model = get_model(
                self.args, train_data, node_feat, edge_feat, train_sampler, full_data, lg
            )
            state = torch.load(self.checkpoint, map_location="cpu")
            model.load_state_dict(state, strict=True)
            model = model.to(self.args.device)
            model.eval()
            if model_name not in ("CRAFT", "SASRec", "SGNNHN"):
                model[0].set_neighbor_sampler(self.sampler)
            self.model = model
            self.n_params = sum(p.numel() for p in model.parameters())
        finally:
            os.chdir(cwd)

    @staticmethod
    def _prefix_data(full_data, train_data, val_data):
        """``full_data`` truncated to train+val, i.e. with the test events removed."""
        from utils.DataLoader import Data

        n = train_data.num_interactions + val_data.num_interactions
        return Data(
            src_node_ids=full_data.src_node_ids[:n],
            dst_node_ids=full_data.dst_node_ids[:n],
            node_interact_times=full_data.node_interact_times[:n],
            edge_ids=full_data.edge_ids[:n],
            labels=full_data.labels[:n],
        )


# ----------------------------------------------------------------- history helpers


def last_update_times(
    sampler, cand: np.ndarray, ts: np.ndarray, fill: float = NO_HISTORY
) -> np.ndarray:
    r"""Time of each candidate's most recent interaction strictly before its query time.

    For candidate ``c`` with sorted interaction times :math:`T_c` and query time
    :math:`t`, returns :math:`\max\{\tau \in T_c : \tau < t\}`, or ``fill`` when that set
    is empty -- which is what ``get_historical_neighbors_left(..., num_neighbors=1)``
    computes, one Python call at a time. Here each distinct candidate costs one
    ``searchsorted`` over all of its query times instead.

    ``cand`` is ``(B, M)`` of global node ids, ``ts`` is ``(B,)``. Returns ``(B, M)``.
    """
    cand = np.asarray(cand)
    ts = np.asarray(ts, np.float64)
    if cand.ndim != 2 or len(ts) != cand.shape[0]:
        raise ValueError(f"cand {cand.shape} incompatible with ts {ts.shape}")
    B, M = cand.shape
    flat = cand.reshape(-1)
    tflat = np.repeat(ts, M)
    order = np.argsort(flat, kind="stable")
    sid, sts = flat[order], tflat[order]
    out = np.full(flat.shape, fill, np.float64)
    n_nodes = len(sampler.nodes_neighbor_times)
    edges = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1], True])
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        nid = int(sid[lo])
        # A candidate beyond the sampler's node range has no interaction in the data the
        # sampler was built from, which is the same case as an empty history. This arises
        # only for a sampler built on a prefix of the stream (the leakage control in
        # verify_score_backend.py); the full-stream sampler covers every candidate id.
        if nid >= n_nodes:
            continue
        times = sampler.nodes_neighbor_times[nid]
        if len(times) == 0:
            continue
        # side="left": strictly before, matching find_neighbors_before
        i = np.searchsorted(times, sts[lo:hi], side="left")
        got = i > 0
        if got.any():
            seg = np.full(hi - lo, fill, np.float64)
            seg[got] = np.asarray(times, np.float64)[i[got] - 1]
            out[order[lo:hi]] = seg
    return out.reshape(B, M).astype(np.float32).astype(np.float64)


def _source_context(ctx: ScoringContext, src: np.ndarray, ts: np.ndarray):
    """CRAFT's source-side inputs: recent neighbour ids, their count, their times."""
    seq, _, seq_ts = ctx.sampler.get_historical_neighbors_left(
        node_ids=src, node_interact_times=ts, num_neighbors=ctx.args.num_neighbors
    )
    return seq, (seq != 0).sum(axis=1), seq_ts


# ------------------------------------------------------------------ candidate matrix


def _as_node_ids(a: np.ndarray) -> np.ndarray:
    """Node ids as ``int64``.

    The official TGB negative dicts store ids as ``float64``. Indexing an embedding
    table or a neighbour list with a float raises, and casting without checking could
    truncate a bad value into a valid id, so integrality is verified first.
    """
    arr = np.asarray(a)
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(arr == np.rint(arr)):
            raise ValueError("node ids must be integral")
        return np.rint(arr).astype(np.int64)
    return arr.astype(np.int64)


def candidate_matrix(
    dst: np.ndarray, catalogue: np.ndarray | None, negatives: np.ndarray | None
) -> np.ndarray:
    """``(B, 1+M)`` of global ids, column 0 the true destination.

    With ``negatives`` given (the official TGB set) those are used verbatim. Otherwise
    the full destination catalogue is used with each row's own true destination removed,
    so no candidate is scored twice and ``M = |catalogue| - 1`` for every row.
    """
    dst = _as_node_ids(dst).reshape(-1, 1)
    if negatives is not None:
        neg = _as_node_ids(negatives)
        if neg.ndim != 2 or len(neg) != len(dst):
            raise ValueError(f"negatives {neg.shape} incompatible with dst {dst.shape}")
        return np.concatenate([dst, neg], axis=1)
    if catalogue is None:
        raise ValueError("need either negatives or a catalogue")
    cat = _as_node_ids(catalogue)
    if not np.all(np.diff(cat) > 0):
        raise ValueError("catalogue must be sorted and unique")
    pos = np.searchsorted(cat, dst.reshape(-1))
    if not np.all(cat[np.clip(pos, 0, len(cat) - 1)] == dst.reshape(-1)):
        raise ValueError("some true destination is absent from the catalogue")
    keep = np.ones((len(dst), len(cat)), bool)
    keep[np.arange(len(dst)), pos] = False
    neg = np.broadcast_to(cat, (len(dst), len(cat)))[keep].reshape(len(dst), len(cat) - 1)
    return np.concatenate([dst, neg], axis=1)


# ----------------------------------------------------------------------- forwards


def _score_craft(ctx: ScoringContext, src, ts, cand, batch: int):
    n = len(src)
    pos = np.empty(n, np.float32)
    neg = np.empty((n, cand.shape[1] - 1), np.float32)
    with torch.no_grad():
        for s in range(0, n, batch):
            e = min(s + batch, n)
            seq, nnum, seq_ts = _source_context(ctx, src[s:e], ts[s:e])
            dlu = last_update_times(ctx.sampler, cand[s:e], ts[s:e])
            p, q = ctx.model.predict(
                src_neighb_seq=torch.from_numpy(seq),
                src_neighb_seq_len=torch.from_numpy(nnum),
                src_neighb_interact_times=torch.from_numpy(seq_ts),
                cur_pred_times=torch.from_numpy(np.asarray(ts[s:e], np.float32)),
                test_dst=torch.from_numpy(np.asarray(cand[s:e], np.int64)),
                dst_last_update_times=torch.from_numpy(dlu.astype(np.float32)),
            )
            pos[s:e] = p.detach().cpu().numpy().reshape(-1)
            neg[s:e] = q.detach().cpu().numpy().reshape(e - s, -1)
    return pos, neg


def _score_pairwise(ctx: ScoringContext, src, ts, cand, rows_per_chunk: int):
    """Backbones that embed a (src, dst) pair jointly, e.g. DyGFormer.

    Chunks are whole query rows, never partial ones. DyGFormer pads each batch to the
    longest neighbour sequence *in that batch* and then mean-pools over every patch,
    padding included (``models/DyGFormer.py``: ``max_seq_length`` is the batch maximum,
    ``torch.mean(src_patches_data, dim=1)``, and no padding mask anywhere). A node's
    embedding therefore depends on which other pairs share its forward pass. Splitting
    one query's candidates across two chunks would score them under two different
    paddings and make their scores incomparable, so that is forbidden here;
    ``rows_per_chunk=1`` removes the cross-query part of the dependence as well, and is
    the default for reported runs.
    """
    backbone, head = ctx.model[0], ctx.model[1]
    n, w = cand.shape
    rows_per_chunk = max(int(rows_per_chunk), 1)
    scores = np.empty((n, w), np.float32)
    src_a = np.asarray(src)
    ts_a = np.asarray(ts, np.float64)
    cand_a = np.asarray(cand)
    # Heartbeat: without it an 18.8x concurrency regression stayed invisible for 21 h
    # (ledger L50 SSI). Printing only; no effect on the scores.
    _t0 = time.time()
    _next = 0.05
    with torch.no_grad():
        for r0 in range(0, n, rows_per_chunk):
            r1 = min(r0 + rows_per_chunk, n)
            rows = r1 - r0
            if n and r0 / n >= _next:
                _el = time.time() - _t0
                print(
                    f"    [score] {r0}/{n} rows ({100 * r0 / n:.0f}%) "
                    f"elapsed {_el:.0f}s eta {_el * (n - r0) / max(r0, 1):.0f}s",
                    flush=True,
                )
                _next += 0.05
            se, de = backbone.compute_src_dst_node_temporal_embeddings(
                src_node_ids=np.repeat(src_a[r0:r1], w),
                dst_node_ids=cand_a[r0:r1].reshape(-1),
                node_interact_times=np.repeat(ts_a[r0:r1], w),
            )
            out = head(input_1=se, input_2=de).squeeze(dim=-1)
            if "BCE" in ctx.args.loss:
                out = out.sigmoid()
            scores[r0:r1] = out.detach().cpu().numpy().reshape(rows, w)
    return scores[:, 0].copy(), scores[:, 1:].copy()


_CACHE: dict[tuple, ScoringContext] = {}


def get_context(
    dataset: str,
    model_name: str,
    checkpoint: str,
    seed: int,
    gpu: int,
    extra_args: list[str] | None = None,
    sampler_data: str = "full",
) -> ScoringContext:
    """Cached context, so two protocols over one checkpoint load the model once."""
    key = (dataset, model_name, str(checkpoint), seed, gpu, tuple(extra_args or ()), sampler_data)
    if key not in _CACHE:
        _CACHE[key] = ScoringContext(
            dataset, model_name, checkpoint, seed, gpu, extra_args, sampler_data
        )
    return _CACHE[key]


def score_events(
    *,
    dataset: str,
    model_name: str,
    checkpoint: str,
    seed: int,
    gpu: int,
    src: np.ndarray,
    dst: np.ndarray,
    ts: np.ndarray,
    catalogue: np.ndarray | None = None,
    negatives: np.ndarray | None = None,
    infer_batch: int = 64,
    extra_args: list[str] | None = None,
    sampler_data: str = "full",
    context: ScoringContext | None = None,
):
    """Score every candidate for every query event.

    Returns ``(pos_scores[n], neg_scores[n, M])`` on the model's own scale -- raw logits
    under the BPR loss, sigmoids under BCE. Ranking is monotone in either, and the tie
    convention is applied by the caller.
    """
    ctx = context or get_context(
        dataset, model_name, checkpoint, seed, gpu, extra_args, sampler_data
    )
    cand = candidate_matrix(dst, catalogue, negatives)
    cwd = _in_craft_root()
    try:
        if model_name == "CRAFT":
            return _score_craft(ctx, np.asarray(src), np.asarray(ts, np.float64), cand, infer_batch)
        return _score_pairwise(ctx, src, ts, cand, infer_batch)
    finally:
        os.chdir(cwd)

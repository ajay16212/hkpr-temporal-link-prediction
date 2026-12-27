r"""CSX training / evaluation harness. One arm, one seed, one dataset, per invocation.

Arms (all share this harness, so split, optimiser, epoch cap, selection rule and seeds are
identical by construction):

* ``A0_bpr``       CRAFT as published: pairwise BPR, ``num_negs=1``, pointwise scorer.
* ``A1_listwise``  full-catalogue listwise softmax CE, pointwise scorer (isolates the objective).
* ``A2_csx``       listwise + permutation-equivariant candidate-set exchange (the mechanism).
* ``A3_shuffled``  identical to A2 but the exchange's candidate correspondence is permuted
                   (same parameters, same FLOPs) -- proves set structure is what pays.

Protocol. Chronological. ``val-A`` = first ``val_select_frac`` of validation (model selection),
``val-B`` = the rest (reported, never selected on). **Test data is never opened.** Selection is
on **val-A full-catalogue MRR for every arm**, applied uniformly; this differs from the recorded
baseline runs, which selected on val-A AP, so ``A0_bpr`` is retrained here rather than compared
against the recorded number, and both are reported.

Training catalogue = destinations present in **train_data only**, so no future destination's
existence leaks into training. Evaluation catalogue = destinations in ``full_data``, matching
the recorded ``*_full_catalogue`` protocol. Both sizes are logged.

Mid-rank tie convention: ``rank = 1 + #{neg > pos} + 0.5 * #{neg == pos}``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from craft_baseline_config import VARIANTS  # noqa: E402
from csx_model import build_csx, verify_equivariance  # noqa: E402
from score_craft_backend import (  # noqa: E402
    _apply_size_branch,
    _in_craft_root,
    build_args,
    last_update_times,
)

OUT = REPO / "results" / "csx"
ARMS = (
    "A0_bpr",
    "A0b_bpr_full",
    "A1_listwise",
    "A2_csx",
    "A3_shuffled",
    "A4_csxt",
    "A5_csxt_timeshuf",
)


def block_ci(x, n_blocks=10, n_boot=2000, seed=0):
    x = np.asarray(x, np.float64)
    b = np.array_split(x, n_blocks)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, n_blocks, n_blocks)
        out[i] = float(np.concatenate([b[j] for j in pick]).mean())
    return {"lo": float(np.percentile(out, 2.5)), "hi": float(np.percentile(out, 97.5))}


def mrr_from_scores(pos, neg):
    """Mid-rank reciprocal rank per query."""
    gt = (neg > pos[:, None]).sum(1)
    eq = (neg == pos[:, None]).sum(1)
    return 1.0 / (1.0 + gt + 0.5 * eq)


class Harness:
    def __init__(
        self, dataset, arm, seed, gpu, args_extra, max_seconds, exch_heads, n_neg_sample: int = 0
    ):
        import logging

        import torch

        self.torch = torch
        self.dataset, self.arm, self.seed = dataset, arm, seed
        self.max_seconds = max_seconds
        self.n_neg_sample = int(n_neg_sample)
        self.args = build_args(dataset, "CRAFT", seed, gpu, args_extra)
        cwd = _in_craft_root()
        try:
            from models.CRAFT import CRAFT
            from utils.DataLoader import get_link_prediction_data
            from utils.utils import (
                NegativeEdgeSampler,
                create_optimizer,
                get_neighbor_sampler,
                set_random_seed,
            )

            lg = logging.getLogger("csx")
            out = get_link_prediction_data(
                dataset_name=dataset,
                dataset_path=self.args.dataset_path,
                use_edge_feat=self.args.use_edge_feat,
                use_node_feat=self.args.use_node_feat,
                logger=lg,
            )
            (nf, ef, full_data, train_data, val_data, test_data, _, _, _) = out
            self.full_data, self.train_data, self.val_data = full_data, train_data, val_data
            _apply_size_branch(self.args, full_data)
            a = self.args

            self.train_sampler = get_neighbor_sampler(
                data=train_data,
                sample_neighbor_strategy=a.sample_neighbor_strategy,
                time_scaling_factor=a.time_scaling_factor,
                seed=0,
            )
            # evaluation context sampler, exactly as ScoringContext builds it
            self.full_sampler = get_neighbor_sampler(
                data=full_data,
                sample_neighbor_strategy=a.sample_neighbor_strategy,
                time_scaling_factor=a.time_scaling_factor,
                seed=1,
            )
            self.neg_sampler = NegativeEdgeSampler(
                src_node_ids=train_data.src_node_ids, dst_node_ids=train_data.dst_node_ids, seed=0
            )
            self.collision = a.dataset_name in [
                "wikipedia",
                "reddit",
                "mooc",
                "lastfm",
                "uci",
                "Flights",
            ]

            set_random_seed(seed)
            exchange = arm in ("A2_csx", "A3_shuffled", "A4_csxt", "A5_csxt_timeshuf")
            cls = build_csx(
                CRAFT,
                exchange=exchange,
                n_exch_heads=exch_heads,
                exch_dropout=a.hidden_dropout,
                shuffle_exchange=(arm == "A3_shuffled"),
                time_bias=(arm in ("A4_csxt", "A5_csxt_timeshuf")),
                shuffle_time_bias=(arm == "A5_csxt_timeshuf"),
            )
            self.model = cls(
                a.num_layers,
                a.num_heads,
                a.embedding_size,
                a.hidden_dropout,
                a.attn_dropout_prob,
                a.hidden_act,
                a.layer_norm_eps,
                a.initializer_range,
                a.item_size,
                max_seq_length=a.num_neighbors,
                device=a.device,
                loss_type=a.loss,
                use_pos=a.use_pos,
                input_cat_time_intervals=a.input_cat_time_intervals,
                output_cat_time_intervals=a.output_cat_time_intervals,
                output_cat_repeat_times=a.output_cat_repeat_times,
                num_output_layer=a.num_output_layer,
                emb_dropout_prob=a.emb_dropout_prob,
                skip_connection=a.skip_connection,
            )
            self.model.set_min_idx(src_min_idx=a.src_min_idx, dst_min_idx=a.dst_min_idx)
            self.model = self.model.to(a.device)
            self.opt = create_optimizer(
                model=self.model,
                optimizer_name=a.optimizer,
                learning_rate=a.learning_rate,
                weight_decay=a.weight_decay,
            )
            self.n_params = sum(p.numel() for p in self.model.parameters())
        finally:
            os.chdir(cwd)

        # catalogues
        self.cat_train = np.unique(train_data.dst_node_ids)
        self.cat_full = np.unique(full_data.dst_node_ids)
        self.cat_index = {int(c): i for i, c in enumerate(self.cat_train)}

        # chronological val-A / val-B
        n_val = len(val_data.src_node_ids)
        cut = int(n_val * self.args.val_select_frac)
        self.va = slice(0, cut)
        self.vb = slice(cut, n_val)

    # ---------- forward helpers ----------
    def _kw(self, src, ts, cand, sampler):
        t = self.torch
        seq, nnum, seq_ts = _source_context_shim(self, sampler, src, ts)
        dlu = last_update_times(sampler, cand, ts)
        return {
            "src_neighb_seq": t.from_numpy(seq),
            "src_neighb_seq_len": t.from_numpy(nnum),
            "neighbors_interact_times": t.from_numpy(seq_ts),
            "cur_times": t.from_numpy(np.asarray(ts, np.float32)).to(self.args.device),
            "test_dst": t.from_numpy(np.asarray(cand, np.int64)),
            "dst_last_update_times": t.from_numpy(dlu.astype(np.float32)).to(self.args.device),
        }

    def _logits(self, src, ts, cand, sampler):
        """Raw per-candidate logits [B, M]. Mirrors CRAFT.predict's index shift."""
        t = self.torch
        kw = self._kw(src, ts, cand, sampler)
        kw = dict(kw)
        kw["src_neighb_seq"] = kw["src_neighb_seq"].to(self.args.device) - self.args.dst_min_idx + 1
        kw["test_dst"] = kw["test_dst"].to(self.args.device) - self.args.dst_min_idx + 1
        kw["src_neighb_seq"] = t.where(
            kw["src_neighb_seq"] < 0, t.zeros_like(kw["src_neighb_seq"]), kw["src_neighb_seq"]
        )
        kw["neighbors_interact_times"] = kw["neighbors_interact_times"].to(self.args.device)
        sl = kw["src_neighb_seq_len"].to(self.args.device).clone()
        sl[sl == 0] = 1
        kw["src_neighb_seq_len"] = sl
        return self.model.forward(**kw).squeeze(-1), kw


def _source_context_shim(h, sampler, src, ts):
    """``(seq, len, seq_ts)`` from whichever sampler the caller wants."""
    seq, _, seq_ts = sampler.get_historical_neighbors_left(
        node_ids=np.asarray(src),
        node_interact_times=np.asarray(ts, np.float64),
        num_neighbors=h.args.num_neighbors,
    )
    nnum = (seq != 0).sum(axis=1)
    return seq, nnum, seq_ts


# ---------------- training / evaluation ----------------
def _listwise_candidates(h, dst, rng):
    """Candidate matrix + target column for the listwise arms.

    ``h.n_neg_sample == 0`` uses the WHOLE train catalogue, so the training objective is the
    exact full-catalogue softmax and the candidate set matches evaluation in kind. With
    ``K > 0`` it samples K uniform negatives from the train catalogue per query and places the
    positive at a **uniformly random slot** (never slot 0, so no slot can encode the label);
    this is the standard sampled-softmax approximation, needed where |C| makes the exact
    objective unaffordable. The train/eval candidate-set SIZE then differs, which is declared
    and measured on mooc (where both are affordable) before being used elsewhere.
    """
    cat = h.cat_train
    tgt_full = np.array([h.cat_index.get(int(d), -1) for d in dst], np.int64)
    keep = tgt_full >= 0
    if h.n_neg_sample <= 0:
        cand = np.broadcast_to(cat[None, :], (len(dst), cat.size))
        return cand, tgt_full, keep
    K = int(h.n_neg_sample)
    nk = int(keep.sum())
    pick = rng.integers(0, cat.size, size=(nk, K))
    cand = cat[pick]
    slot = rng.integers(0, K + 1, size=nk)
    out = np.empty((nk, K + 1), cat.dtype)
    for j in range(nk):
        row = np.insert(cand[j], slot[j], dst[keep][j])
        out[j] = row
    return out, slot.astype(np.int64), keep


def train_one_epoch(h, epoch) -> dict:
    t = h.torch
    a = h.args
    td = h.train_data
    n = len(td.src_node_ids)
    rng = np.random.default_rng(1000 * h.seed + epoch)
    order = rng.permutation(n)
    bs = a.batch_size
    h.model.train()
    losses, gates = [], []
    t0 = time.time()
    nb = 0
    for s in range(0, n, bs):
        idx = order[s : s + bs]
        src = td.src_node_ids[idx]
        dst = td.dst_node_ids[idx]
        ts = td.node_interact_times[idx]
        seq, _, _ = h.train_sampler.get_historical_neighbors_left(
            node_ids=src, node_interact_times=ts, num_neighbors=a.num_neighbors
        )
        if (seq != 0).sum() == 0:
            continue
        if h.arm == "A0b_bpr_full":
            # CONTROL that separates the LOSS FORM from the AMOUNT of negative signal:
            # pairwise BPR averaged over the *same* full-catalogue negative set the listwise
            # arms use. If A0b ~= A1 the gain is "more negatives", not "listwise".
            cand, tgt, keep = _listwise_candidates(h, dst, rng)
            if not keep.any():
                continue
            cnd = cand if h.n_neg_sample > 0 else cand[keep]
            tg = tgt if h.n_neg_sample > 0 else tgt[keep]
            logits, _ = h._logits(src[keep], ts[keep], cnd, h.train_sampler)
            ti = t.from_numpy(tg).to(logits.device)
            pos = logits.gather(1, ti[:, None])  # (B,1)
            mask = t.ones_like(logits, dtype=t.bool)
            mask.scatter_(1, ti[:, None], False)
            diff = (pos - logits)[mask].view(logits.shape[0], -1)  # (B, |C|-1)
            loss = -t.log(1e-10 + t.sigmoid(diff)).mean()
        elif h.arm == "A0_bpr":
            if h.collision:
                neg = h.neg_sampler.sample_with_time_collision_check(
                    num_negs=1,
                    batch_src_node_ids=src,
                    batch_node_interact_times=ts,
                    neighbor_sampler=h.train_sampler,
                ).flatten()
            else:
                _, neg = h.neg_sampler.sample(size=len(src))
            cand = np.stack([dst, neg], axis=1)
            logits, _ = h._logits(src, ts, cand, h.train_sampler)
            loss = -t.log(1e-10 + t.sigmoid(logits[:, 0] - logits[:, 1])).mean()
        else:
            cand, tgt, keep = _listwise_candidates(h, dst, rng)
            if not keep.any():
                continue
            cnd = cand if h.n_neg_sample > 0 else cand[keep]
            tg = tgt if h.n_neg_sample > 0 else tgt[keep]
            logits, _ = h._logits(src[keep], ts[keep], cnd, h.train_sampler)
            loss = t.nn.functional.cross_entropy(logits, t.from_numpy(tg).to(logits.device))
        h.opt.zero_grad()
        loss.backward()
        h.opt.step()
        losses.append(float(loss.item()))
        nb += 1
        if h.model.exchange:
            gates.append(float(t.tanh(h.model.exch_gate).item()))
        if (time.time() - t0) > h.max_seconds:
            print(f"    [csx] epoch {epoch} hard stop at {h.max_seconds}s", flush=True)
            break
    return {
        "epoch": epoch,
        "n_batches": nb,
        "train_loss": float(np.mean(losses)) if losses else None,
        "exch_gate": gates[-1] if gates else None,
        "seconds": round(time.time() - t0, 1),
    }


def evaluate(h, sl, infer_batch=64, want_rr=False):
    t = h.torch
    vd = h.val_data
    src = vd.src_node_ids[sl]
    dst = vd.dst_node_ids[sl]
    ts = vd.node_interact_times[sl]
    cat = h.cat_full
    pos_of = {int(c): i for i, c in enumerate(cat)}
    h.model.eval()
    rr = np.empty(len(src), np.float64)
    with t.no_grad():
        for s in range(0, len(src), infer_batch):
            e = min(s + infer_batch, len(src))
            cand = np.broadcast_to(cat[None, :], (e - s, cat.size))
            logits, _ = h._logits(src[s:e], ts[s:e], cand, h.full_sampler)
            z = logits.detach().cpu().numpy().astype(np.float64)
            ti = np.array([pos_of[int(d)] for d in dst[s:e]], np.int64)
            p = z[np.arange(e - s), ti]
            gt = (z > p[:, None]).sum(1) - 0  # the true column is never > itself
            eq = (z == p[:, None]).sum(1) - 1  # exclude the true column's own tie
            rr[s:e] = 1.0 / (1.0 + gt + 0.5 * eq)
    return rr if want_rr else float(rr.mean())


def strata(h, sl):
    """repeat / new_known / cold, from E_{<t} only -- label-free, no future information."""
    vd = h.val_data
    src, dst, ts = vd.src_node_ids[sl], vd.dst_node_ids[sl], vd.node_interact_times[sl]
    seen_pair = np.zeros(len(src), bool)
    dst_known = np.zeros(len(src), bool)
    cwd = _in_craft_root()
    try:
        for i, (s, d, tt) in enumerate(zip(src, dst, ts)):
            hist = h.full_sampler.find_neighbors_before(int(s), float(tt))[0]
            seen_pair[i] = int(d) in set(hist.tolist())
        # a destination is "known" if it has any interaction strictly before t
        lu = last_update_times(h.full_sampler, dst[:, None], ts)[:, 0]
        dst_known = lu > -1e4
    finally:
        os.chdir(cwd)
    return {
        "repeat": seen_pair,
        "new_known": (~seen_pair) & dst_known,
        "cold": (~seen_pair) & (~dst_known),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["tgbl-wiki", "reddit", "uci", "mooc"])
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument(
        "--variant",
        default="CRAFT",
        choices=["CRAFT", "CRAFT-R"],
        help="CRAFT-R = CRAFT + --output_cat_repeat_times, i.e. the truncated (u,c) repeat count.",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max_epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--epoch_max_seconds", type=float, default=600.0)
    ap.add_argument("--run_max_seconds", type=float, default=2400.0)
    ap.add_argument("--exch_heads", type=int, default=2)
    ap.add_argument("--infer_batch", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=0, help="override CRAFT's batch size")
    ap.add_argument(
        "--num_neighbors",
        type=int,
        default=0,
        help="override CRAFT's source-history window K (default config K=20). Pure window-size "
        "ablation: no new features, no stacking -- see ledger L64.",
    )
    ap.add_argument(
        "--n_neg_sample",
        type=int,
        default=0,
        help="0 = exact full train catalogue; K>0 = sampled softmax with K negatives",
    )
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    # THE RECORDED CRAFT ARCHITECTURE, not argparse defaults. Using defaults silently trained a
    # different, weaker model (K=20 not 30, embedding 172 not 64, hidden_dropout 0.5 not 0.1,
    # num_output_layer 1 not 2, and crucially output_cat_time_intervals FALSE, which removes the
    # destination last-update-time features entirely). See ledger L68.
    extra = [*VARIANTS[args.variant].arch_flags(), "--val_select_frac", "0.5"]
    if args.batch_size:
        extra += ["--batch_size", str(args.batch_size)]
    if args.num_neighbors:
        extra += ["--num_neighbors", str(args.num_neighbors)]
    t_start = time.time()
    h = Harness(
        args.dataset,
        args.arm,
        args.seed,
        args.gpu,
        extra,
        args.epoch_max_seconds,
        args.exch_heads,
        args.n_neg_sample,
    )
    import torch

    rep = {
        "dataset": args.dataset,
        "arm": args.arm,
        "seed": args.seed,
        "n_params": h.n_params,
        "batch_size": h.args.batch_size,
        "catalogue_train": int(h.cat_train.size),
        "catalogue_full": int(h.cat_full.size),
        "n_val_a": h.va.stop - h.va.start,
        "n_val_b": h.vb.stop - h.vb.start,
        "test_data_opened": False,
        "selection": "val-A full-catalogue MRR",
        "n_neg_sample": args.n_neg_sample,
        "num_neighbors_K": h.args.num_neighbors,
        "epochs": [],
    }

    # structural leakage / correctness checks, before any training
    cwd = _in_craft_root()
    try:
        vd = h.val_data
        s0 = slice(0, min(8, h.va.stop))
        cand = np.broadcast_to(h.cat_full[None, :], (s0.stop, h.cat_full.size))
        _, kw = h._logits(vd.src_node_ids[s0], vd.node_interact_times[s0], cand, h.full_sampler)
        if h.model.exchange and args.arm in ("A2_csx", "A4_csxt", "A5_csxt_timeshuf"):
            # ACTIVE gate, else tanh(0)=0 multiplies the exchange away and the check is vacuous
            rep["equivariance_max_abs_dev_gate_active"] = verify_equivariance(
                h.model, kw, force_gate=0.5
            )
            # positive control: must be LARGE, or the check is not measuring equivariance
            rep["equivariance_positive_control"] = verify_equivariance(
                h.model, kw, force_gate=0.5, break_it=True
            )
        g0 = float(torch.tanh(h.model.exch_gate).item()) if h.model.exchange else None
        rep["exch_gate_at_init"] = g0
    finally:
        os.chdir(cwd)

    best, best_state, bad = -1.0, None, 0
    for ep in range(args.max_epochs):
        if (time.time() - t_start) > args.run_max_seconds:
            rep["stopped_early_reason"] = "run_max_seconds"
            break
        st = train_one_epoch(h, ep)
        cwd = _in_craft_root()
        try:
            st["val_a_mrr"] = evaluate(h, h.va, args.infer_batch)
        finally:
            os.chdir(cwd)
        rep["epochs"].append(st)
        print(
            f"  [{args.arm} s{args.seed}] ep{ep} loss={st['train_loss']} "
            f"valA_mrr={st['val_a_mrr']:.5f} gate={st['exch_gate']} {st['seconds']}s",
            flush=True,
        )
        if st["val_a_mrr"] > best:
            best, bad = st["val_a_mrr"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in h.model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                rep["stopped_early_reason"] = "patience"
                break

    if best_state is not None:
        h.model.load_state_dict(best_state)
    rep["best_val_a_mrr"] = best

    cwd = _in_craft_root()
    try:
        rr = evaluate(h, h.vb, args.infer_batch, want_rr=True)
        st = strata(h, h.vb)
    finally:
        os.chdir(cwd)
    rep["val_b_mrr"] = float(rr.mean())
    rep["val_b_mrr_ci"] = block_ci(rr)
    rep["val_b_strata"] = {
        k: {"n": int(m.sum()), "mrr": (float(rr[m].mean()) if m.any() else None)}
        for k, m in st.items()
    }
    rep["exch_gate_final"] = (
        float(torch.tanh(h.model.exch_gate).item()) if h.model.exchange else None
    )
    rep["wall_seconds"] = round(time.time() - t_start, 1)
    rep["peak_vram_mib"] = (
        round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None
    )

    stem = f"{args.dataset.replace('-', '_')}_{args.arm}_s{args.seed}{args.tag}"
    np.save(OUT / f"rr_{stem}.npy", rr)
    (OUT / f"run_{stem}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    torch.save(h.model.state_dict(), OUT / f"ckpt_{stem}.pt")
    print(
        f"DONE {stem} val_b_mrr={rep['val_b_mrr']:.5f} "
        f"ci=[{rep['val_b_mrr_ci']['lo']:.5f},{rep['val_b_mrr_ci']['hi']:.5f}] "
        f"gate={rep['exch_gate_final']} wall={rep['wall_seconds']}s "
        f"vram={rep['peak_vram_mib']}MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

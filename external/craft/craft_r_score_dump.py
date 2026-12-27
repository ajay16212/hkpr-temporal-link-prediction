"""
craft_r_score_dump.py
Run AFTER training CRAFT-R on MOOC completes.

Loads the best checkpoint, runs full-catalog inference (all 97 destinations)
on every val query, and saves raw logits for complementarity analysis.

Usage (from D:/R/CRAFT):
    conda run -n gdb python craft_r_score_dump.py

Outputs:
    D:/R/tpnet_runs/craft_diag/mooc_craft_r_val_scores.npy  [n_val, 97]
    D:/R/tpnet_runs/craft_diag/mooc_craft_r_val_meta.npz   (true_dst, times, src, mrr)
"""
import sys
import os
import logging
import numpy as np
import torch

# Run from D:/R/CRAFT so relative imports work
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

from utils.DataLoader import get_link_prediction_data
from utils.utils import get_neighbor_sampler, set_random_seed
from models.CRAFT import CRAFT

# ─── Configuration ────────────────────────────────────────────────────────────
DATASET         = 'mooc'
DATA_PATH       = './data'
OUT_DIR         = 'D:/R/tpnet_runs/craft_diag'

# Must match training command exactly
SEED            = 0
BATCH_SIZE      = 200
NUM_NEIGHBORS   = 30
EMBEDDING_SIZE  = 64
NUM_LAYERS      = 2
NUM_HEADS       = 2
HIDDEN_DROPOUT  = 0.1
ATTN_DROPOUT    = 0.1
EMB_DROPOUT     = 0.1
NUM_OUTPUT_LAYER = 2
DROPOUT         = 0.1   # args.dropout for save_model_name
LOSS_TYPE       = 'BPR'

SAVE_MODEL_NAME = (
    f"CRAFT_seed{SEED}_batchsize{BATCH_SIZE}"
    f"_num_neighbors{NUM_NEIGHBORS}_dropout{DROPOUT}"
    f"_numlayers{NUM_LAYERS}"
)
CKPT_PATH = os.path.join(
    'saved_models', DATASET, 'CRAFT', SAVE_MODEL_NAME, f"{SAVE_MODEL_NAME}.pkl"
)

INFER_BATCH = 512
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

os.makedirs(OUT_DIR, exist_ok=True)
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger()

# ─── Load data (uses our event-count split) ───────────────────────────────────
print(f"Loading {DATASET} data …")
(node_raw_features, edge_raw_features,
 full_data, train_data, val_data, test_data,
 _, _, val_test_data) = get_link_prediction_data(
    dataset_name=DATASET, dataset_path=DATA_PATH,
    use_edge_feat=False, use_node_feat=False, logger=logger,
)

DST_MIN  = int(full_data.dst_node_ids.min())   # 7048
DST_MAX  = int(full_data.dst_node_ids.max())   # 7144
N_DST    = DST_MAX - DST_MIN + 1               # 97
ALL_DST  = np.arange(DST_MIN, DST_MAX + 1, dtype=np.int64)
item_size = int(full_data.dst_node_ids.max() - full_data.dst_node_ids.min() + 1)
src_min_idx = int(full_data.src_node_ids.min())

n_train = len(train_data.src_node_ids)
n_val   = len(val_data.src_node_ids)
print(f"  train={n_train}  val={n_val}  n_dst={N_DST}")
print(f"  Val B-split: [{n_val//2}, {n_val})  = {n_val - n_val//2} queries")

# ─── Neighbor sampler over all data ──────────────────────────────────────────
full_neighbor_sampler = get_neighbor_sampler(
    data=full_data, sample_neighbor_strategy='recent',
    time_scaling_factor=1e-6, seed=1,
)

# ─── Build model ──────────────────────────────────────────────────────────────
set_random_seed(SEED)
model = CRAFT(
    n_layers=NUM_LAYERS,
    n_heads=NUM_HEADS,
    hidden_size=EMBEDDING_SIZE,
    hidden_dropout_prob=HIDDEN_DROPOUT,
    attn_dropout_prob=ATTN_DROPOUT,
    hidden_act='gelu',
    layer_norm_eps=1e-12,
    initializer_range=0.02,
    n_nodes=item_size,
    max_seq_length=NUM_NEIGHBORS,
    device=DEVICE,
    loss_type=LOSS_TYPE,
    use_pos=True,
    input_cat_time_intervals=False,
    output_cat_time_intervals=True,
    output_cat_repeat_times=True,
    num_output_layer=NUM_OUTPUT_LAYER,
    emb_dropout_prob=EMB_DROPOUT,
    skip_connection=False,
)
model.set_min_idx(src_min_idx=src_min_idx, dst_min_idx=DST_MIN)

# ─── Load checkpoint ──────────────────────────────────────────────────────────
if not os.path.exists(CKPT_PATH):
    raise FileNotFoundError(
        f"Checkpoint not found: {CKPT_PATH}\n"
        "Run training first with craft_r_train_mooc.ps1"
    )
print(f"Loading checkpoint: {CKPT_PATH}")
state = torch.load(CKPT_PATH, map_location='cpu')
model.load_state_dict(state)
model = model.to(DEVICE)
model.eval()
print(f"Model on {DEVICE}. Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ─── Full-catalog inference ───────────────────────────────────────────────────
print(f"\nRunning full-catalog inference (batch={INFER_BATCH}, device={DEVICE}) …")
all_scores  = np.empty((n_val, N_DST), dtype=np.float32)

with torch.no_grad():
    for start in range(0, n_val, INFER_BATCH):
        end = min(start + INFER_BATCH, n_val)
        B   = end - start

        batch_src   = val_data.src_node_ids[start:end]
        batch_times = val_data.node_interact_times[start:end]

        # Source k-hop neighborhood
        src_neighb_seq, _, src_neighb_times = full_neighbor_sampler.get_historical_neighbors_left(
            node_ids=batch_src,
            node_interact_times=batch_times,
            num_neighbors=NUM_NEIGHBORS,
        )
        neighbor_num = (src_neighb_seq != 0).sum(axis=1)

        # All 97 destinations per query: global IDs [B, N_DST]
        test_dst_global = np.broadcast_to(ALL_DST[None, :], (B, N_DST)).copy()

        # Time of last interaction for each candidate destination
        dst_last_nbr, _, dst_last_time = full_neighbor_sampler.get_historical_neighbors_left(
            node_ids=test_dst_global.flatten(),
            node_interact_times=np.broadcast_to(
                batch_times[:, None], (B, N_DST)).flatten(),
            num_neighbors=1,
        )
        dst_last_time = np.array(dst_last_time, dtype=np.float64).reshape(B, N_DST)
        dst_last_time[dst_last_nbr.reshape(B, N_DST) == 0] = -100000.0

        # Map to internal embedding indices (same as predict() does)
        src_seq_int = torch.from_numpy(src_neighb_seq).long() - DST_MIN + 1
        src_seq_int[src_seq_int < 0] = 0
        src_seq_int = src_seq_int.to(DEVICE)

        test_dst_int = (
            torch.from_numpy(test_dst_global).long() - DST_MIN + 1
        ).to(DEVICE)

        # Call forward directly (bypasses predict()'s pos/neg split)
        logits = model.forward(
            src_seq_int,
            torch.from_numpy(neighbor_num).long().to(DEVICE),
            torch.from_numpy(src_neighb_times).float().to(DEVICE),
            torch.from_numpy(batch_times).float().to(DEVICE),
            test_dst=test_dst_int,
            dst_last_update_times=torch.from_numpy(dst_last_time).float().to(DEVICE),
        )  # [B, N_DST, 1]

        all_scores[start:end] = logits.squeeze(-1).cpu().numpy()

        if (start // INFER_BATCH) % 20 == 0:
            print(f"  {end:>6}/{n_val}  ({100*end/n_val:.1f}%)")

# ─── Compute MRR ──────────────────────────────────────────────────────────────
true_dst  = val_data.dst_node_ids.copy()
true_idx  = true_dst - DST_MIN                           # [n_val] index in [0,97)
true_sc   = all_scores[np.arange(n_val), true_idx]       # [n_val]

n_gt = (all_scores >  true_sc[:, None]).sum(axis=1).astype(float)
n_ge = (all_scores >= true_sc[:, None]).sum(axis=1).astype(float) - 1  # exclude self
rr   = 1.0 / (0.5 * (n_gt + n_ge) + 1.0)

mrr_full = float(rr.mean())
mrr_b    = float(rr[n_val // 2:].mean())
print(f"\nCRAFT-R full-catalog MRR")
print(f"  val_all  = {mrr_full:.4f}  (n={n_val})")
print(f"  val_B    = {mrr_b:.4f}  (n={n_val - n_val//2})")

# ─── Save ─────────────────────────────────────────────────────────────────────
scores_path = os.path.join(OUT_DIR, 'mooc_craft_r_val_scores.npy')
meta_path   = os.path.join(OUT_DIR, 'mooc_craft_r_val_meta.npz')
rr_path     = os.path.join(OUT_DIR, 'mooc_craft_r_val_rr.npy')

np.save(scores_path, all_scores)
np.save(rr_path, rr.astype(np.float32))
np.savez(
    meta_path,
    true_dst=true_dst,
    times=val_data.node_interact_times.copy(),
    src=val_data.src_node_ids.copy(),
    all_dst=ALL_DST,
    mrr_full=mrr_full,
    mrr_b=mrr_b,
)
print(f"\nSaved: {scores_path}")
print(f"Saved: {rr_path}")
print(f"Saved: {meta_path}")

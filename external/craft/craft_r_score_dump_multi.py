"""
craft_r_score_dump_multi.py
Run AFTER training CRAFT-R on a dataset completes.

Loads the best checkpoint, runs full-catalog inference on every val query,
and saves raw logits for complementarity analysis.

Usage (from D:/R/CRAFT):
    python craft_r_score_dump_multi.py --dataset mooc
    python craft_r_score_dump_multi.py --dataset reddit
    python craft_r_score_dump_multi.py --dataset tgbl-wiki
    python craft_r_score_dump_multi.py --dataset mooc --seed 1

Outputs:
    D:/R/tpnet_runs/craft_diag/<ds>_s<seed>_val_scores.npy  [n_val, N_DST]
    D:/R/tpnet_runs/craft_diag/<ds>_s<seed>_val_rr.npy      [n_val]
    D:/R/tpnet_runs/craft_diag/<ds>_s<seed>_val_meta.npz
"""
import sys, os, argparse, logging
import numpy as np
import torch

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

from utils.DataLoader import get_link_prediction_data
from utils.utils import get_neighbor_sampler, set_random_seed
from models.CRAFT import CRAFT

DATASET_PATH = {
    "mooc":     "./data",
    "reddit":   "./data",
    "tgbl-wiki": "datasets",
}

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="mooc")
parser.add_argument("--seed",    type=int, default=0)
parser.add_argument("--batch",   type=int, default=512)
args = parser.parse_args()

DATASET      = args.dataset
SEED         = args.seed
INFER_BATCH  = args.batch
DATA_PATH    = DATASET_PATH[DATASET]
OUT_DIR      = "D:/R/tpnet_runs/craft_diag"
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

NUM_NEIGHBORS   = 30
EMBEDDING_SIZE  = 64
NUM_LAYERS      = 2
DROPOUT         = 0.1
NUM_HEADS       = 2
HIDDEN_DROPOUT  = 0.1
ATTN_DROPOUT    = 0.1
EMB_DROPOUT     = 0.1
NUM_OUTPUT_LAYER = 2
LOSS_TYPE       = "BPR"
BATCH_SIZE      = 200   # training batch (for checkpoint name only)

SAVE_MODEL_NAME = (
    f"CRAFT_seed{SEED}_batchsize{BATCH_SIZE}"
    f"_num_neighbors{NUM_NEIGHBORS}_dropout{DROPOUT}"
    f"_numlayers{NUM_LAYERS}"
)
CKPT_PATH = os.path.join(
    "saved_models", DATASET, "CRAFT", SAVE_MODEL_NAME, f"{SAVE_MODEL_NAME}.pkl"
)

os.makedirs(OUT_DIR, exist_ok=True)
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger()

# tag for output files
tag = f"{DATASET.replace('-','_')}_s{SEED}"

print(f"=== CRAFT-R score dump: dataset={DATASET}, seed={SEED} ===")
print(f"Checkpoint: {CKPT_PATH}")

# Load data
print("Loading data ...")
(node_raw_features, edge_raw_features,
 full_data, train_data, val_data, test_data,
 _, _, val_test_data) = get_link_prediction_data(
    dataset_name=DATASET, dataset_path=DATA_PATH,
    logger=logger,
)

DST_MIN = int(full_data.dst_node_ids.min())
DST_MAX = int(full_data.dst_node_ids.max())
N_DST   = DST_MAX - DST_MIN + 1
ALL_DST = np.arange(DST_MIN, DST_MAX + 1, dtype=np.int64)
src_min_idx = int(full_data.src_node_ids.min())

# CRAFT uses different item_size depending on bipartite vs non-bipartite datasets.
# Bipartite (mooc, reddit): item_size = N_DST (only destination items are embedded).
# Non-bipartite (tgbl-wiki, etc.): item_size = max_node_id (all nodes are embedded).
_BIPARTITE = {"mooc", "reddit", "wikipedia", "lastfm", "GoogleLocal", "ML-20M", "Taobao", "Yelp"}
if DATASET in _BIPARTITE:
    item_size = N_DST
else:
    item_size = int(full_data.max_node_id)

n_val = len(val_data.src_node_ids)
half  = n_val // 2
print(f"  train={len(train_data.src_node_ids)}  val={n_val}  n_dst={N_DST}")
print(f"  DST_MIN={DST_MIN}  SRC_MIN={src_min_idx}")
print(f"  Val-B split: [{half}, {n_val}) = {n_val-half} queries")

# Neighbor sampler (uses full data for look-back)
full_neighbor_sampler = get_neighbor_sampler(
    data=full_data, sample_neighbor_strategy="recent",
    time_scaling_factor=1e-6, seed=1,
)

# Build model
set_random_seed(SEED)
model = CRAFT(
    n_layers=NUM_LAYERS,
    n_heads=NUM_HEADS,
    hidden_size=EMBEDDING_SIZE,
    hidden_dropout_prob=HIDDEN_DROPOUT,
    attn_dropout_prob=ATTN_DROPOUT,
    hidden_act="gelu",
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

if not os.path.exists(CKPT_PATH):
    raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")

print(f"Loading checkpoint ...")
state = torch.load(CKPT_PATH, map_location="cpu")
model.load_state_dict(state)
model = model.to(DEVICE)
model.eval()
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Full-catalog inference
print(f"\nRunning full-catalog inference (batch={INFER_BATCH}, device={DEVICE}) ...")
all_scores = np.empty((n_val, N_DST), dtype=np.float32)

with torch.no_grad():
    for start in range(0, n_val, INFER_BATCH):
        end = min(start + INFER_BATCH, n_val)
        B   = end - start

        batch_src   = val_data.src_node_ids[start:end]
        batch_times = val_data.node_interact_times[start:end]

        src_neighb_seq, _, src_neighb_times = (
            full_neighbor_sampler.get_historical_neighbors_left(
                node_ids=batch_src,
                node_interact_times=batch_times,
                num_neighbors=NUM_NEIGHBORS,
            )
        )
        neighbor_num = (src_neighb_seq != 0).sum(axis=1)

        test_dst_global = np.broadcast_to(ALL_DST[None, :], (B, N_DST)).copy()

        dst_last_nbr, _, dst_last_time = (
            full_neighbor_sampler.get_historical_neighbors_left(
                node_ids=test_dst_global.flatten(),
                node_interact_times=np.broadcast_to(
                    batch_times[:, None], (B, N_DST)).flatten(),
                num_neighbors=1,
            )
        )
        dst_last_time = np.array(dst_last_time, dtype=np.float64).reshape(B, N_DST)
        dst_last_time[dst_last_nbr.reshape(B, N_DST) == 0] = -100000.0

        src_seq_int = torch.from_numpy(src_neighb_seq).long() - DST_MIN + 1
        src_seq_int[src_seq_int < 0] = 0
        src_seq_int = src_seq_int.to(DEVICE)

        test_dst_int = (
            torch.from_numpy(test_dst_global).long() - DST_MIN + 1
        ).to(DEVICE)

        logits = model.forward(
            src_seq_int,
            torch.from_numpy(neighbor_num).long().to(DEVICE),
            torch.from_numpy(src_neighb_times).float().to(DEVICE),
            torch.from_numpy(batch_times).float().to(DEVICE),
            test_dst=test_dst_int,
            dst_last_update_times=torch.from_numpy(dst_last_time).float().to(DEVICE),
        )   # [B, N_DST, 1]

        all_scores[start:end] = logits.squeeze(-1).cpu().numpy()

        if (start // INFER_BATCH) % 20 == 0:
            print(f"  {end:>8}/{n_val}  ({100*end/n_val:.1f}%)")

# MRR
true_dst = val_data.dst_node_ids.copy()
true_idx = true_dst - DST_MIN
true_sc  = all_scores[np.arange(n_val), true_idx]
n_gt = (all_scores >  true_sc[:, None]).sum(axis=1).astype(float)
n_ge = (all_scores >= true_sc[:, None]).sum(axis=1).astype(float) - 1
rr   = 1.0 / (0.5 * (n_gt + n_ge) + 1.0)

print(f"\nCRAFT-R full-catalog MRR")
print(f"  val_all  = {rr.mean():.4f}  (n={n_val})")
print(f"  val_B    = {rr[half:].mean():.4f}  (n={n_val-half})")

# Save
scores_path = os.path.join(OUT_DIR, f"{tag}_val_scores.npy")
rr_path     = os.path.join(OUT_DIR, f"{tag}_val_rr.npy")
meta_path   = os.path.join(OUT_DIR, f"{tag}_val_meta.npz")

np.save(scores_path, all_scores)
np.save(rr_path, rr.astype(np.float32))
np.savez(meta_path,
    true_dst=true_dst,
    times=val_data.node_interact_times.copy(),
    src=val_data.src_node_ids.copy(),
    all_dst=ALL_DST,
    dst_min=DST_MIN,
    n_dst=N_DST,
    mrr_full=float(rr.mean()),
    mrr_b=float(rr[half:].mean()),
)
print(f"\nSaved: {scores_path}")
print(f"Saved: {rr_path}")
print(f"Saved: {meta_path}")

"""Integration check of HKPR_R on the real inner harness (CPU, development data only).

1. The causal TRACE offsets built in-job for the inner selection/confirmation blocks are bit-identical
   to the independently streamed TRACE scores of ``phase8d_dev_scores.py``.
2. With the HKPR Stage C checkpoint loaded and beta = 0, HKPR_R logits equal HKPR's dumped logits.
3. With beta = 1, logits equal HKPR + offset (the residual form), on a few batches.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import phase8d_dev_scores as dd  # noqa: E402
import phase8e_resid as res  # noqa: E402

torch.set_num_threads(4)  # same as phase8d_dev_scores --threads 4 (CPU reduction order)
ds = sys.argv[1] if len(sys.argv) > 1 else "uci"
seed = 0
res.install(ds, seed)
tr = dd.build_trainer(ds, seed, arm="HKPR_R")
h, fd = tr.h, tr.fd
D = REPO / "results" / "phase8_hkpr" / "dev_pool"
out = {"dataset": ds, "seed": seed}
for name, sl in (("va", h.va), ("vb", h.vb)):
    o = fd.resid_vl[sl].cpu().numpy()
    ref = np.load(D / f"{ds}_s{seed}_TRACE_{name}.npy")
    out[f"offset_equal_{name}"] = bool(np.array_equal(o, ref))
    out[f"offset_maxabs_{name}"] = float(np.abs(o - ref).max())
state = torch.load(
    dd.find_run(ds, "HKPR", seed) / "checkpoint_best.pt", map_location="cpu", weights_only=False
)
missing = h.model.load_state_dict(state, strict=False)
out["missing_keys"] = list(missing.missing_keys)
out["unexpected_keys"] = list(missing.unexpected_keys)
ref_z = np.load(D / f"{ds}_s{seed}_HKPR_va.npy")
with torch.no_grad():
    h.model.eval()
    h.model.hkpr_resid_beta.fill_(0.0)

    def batched():
        zs = []
        for s in range(h.va.start, h.va.start + 256, 64):
            ev = torch.arange(s, s + 64)
            zs.append(fd.logits_val(ev, fd.cat_full[None, :].expand(64, -1)).numpy())
        return np.concatenate(zs)

    z0 = batched()
    out["beta0_equals_hkpr"] = bool(np.array_equal(z0, ref_z[:256]))
    out["beta0_maxabs_vs_hkpr"] = float(np.abs(z0 - ref_z[:256]).max())
    h.model.hkpr_resid_beta.fill_(1.0)
    z1 = batched()
    off = np.load(D / f"{ds}_s{seed}_TRACE_va.npy")[:256]
    out["beta1_equals_hkpr_plus_offset"] = bool(np.allclose(z1, ref_z[:256] + off, atol=1e-5))
out["offset_seconds"] = round(fd.resid_offset_seconds, 1)
out["offset_train_sha256"] = fd.resid_offset_sha256
print(json.dumps(out, indent=1))
(REPO / "results" / "phase8_hkpr" / "phase8e").mkdir(parents=True, exist_ok=True)
(REPO / "results" / "phase8_hkpr" / "phase8e" / f"verify_{ds}.json").write_text(
    json.dumps(out, indent=1)
)

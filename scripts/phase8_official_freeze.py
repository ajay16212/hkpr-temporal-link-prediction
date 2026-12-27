"""Freeze the HKPR method and every baseline configuration before official held-out data is opened.

Writes ``results/phase8_hkpr/official/FREEZE.json`` with sha256 digests of every source file that
defines a model, objective, feature, data loader or selection rule used by the official runner, and
the frozen hyperparameters.  ``phase8_official.py`` refuses to run if any digest differs.
This script reads source files only; it never loads any dataset.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "phase8_hkpr" / "official"
CRAFT = Path(r"D:\R\CRAFT")
TRACE = Path(r"D:\R\external\trace-tgb\candidates\h1-link\cand.py")

FROZEN_FILES = [
    REPO / "scripts" / "phase8_hkpr.py",
    REPO / "scripts" / "phase7_repr.py",
    REPO / "scripts" / "run_matched_baseline_phase.py",
    REPO / "scripts" / "nl_fast.py",
    REPO / "scripts" / "nl_train.py",
    REPO / "scripts" / "nl_train_v2.py",
    REPO / "scripts" / "p2_mechaware_adapt.py",
    REPO / "scripts" / "csx_train.py",
    REPO / "scripts" / "craft_baseline_config.py",
    REPO / "scripts" / "score_craft_backend.py",
    REPO / "scripts" / "phase4_external.py",
    REPO / "src" / "gdb" / "models" / "recency_baselines.py",
    REPO / "src" / "gdb" / "cl" / "competing_risk.py",
    REPO / "src" / "gdb" / "cl" / "neg_sampling.py",
    CRAFT / "models" / "CRAFT.py",
    CRAFT / "utils" / "DataLoader.py",
    CRAFT / "utils" / "utils.py",
    CRAFT / "utils" / "load_configs.py",
    TRACE,
    REPO / "results" / "phase8_hkpr" / "PREREGISTRATION.md",
    REPO / "results" / "phase8_hkpr" / "MATHEMATICAL_FORMULATION.md",
]

FROZEN_CONFIG = {
    "HKPR": {
        "runner": "phase8_hkpr.run (arm HKPR), unchanged",
        "backbone": "CRAFT-R (craft_baseline_config.VARIANTS['CRAFT-R'])",
        "objective": "full-catalogue listwise cross-entropy (A1)",
        "time_scale_multipliers_of_fit_median_gap": "phase8_hkpr.SCALES (unchanged; taus learnable)",
        "kappa_floor": "phase8_hkpr.KAPPA_FLOOR (unchanged)",
        "adapter_init": "zero",
        "max_epochs": 100,
        "patience": 8,
        "min_delta": 5e-4,
        "batch_size": 200,
        "num_neighbors": 30,
        "embedding_size": 64,
        "num_layers": 2,
    },
    "PARAM_MATCHED": {
        "runner": "phase8_hkpr.run (arm PARAM_MATCHED -> phase7_repr)",
        "max_epochs": 100,
        "patience": 8,
        "min_delta": 5e-4,
    },
    "CRAFT-R+A1": {
        "runner": "run_matched_baseline_phase.run_one(CRAFT-R, full_listwise)",
        "max_epochs": "100 (120 on mooc)",
        "patience": 10,
        "min_delta": 5e-4,
        "note": "exact Phase 5 reference settings",
    },
    "TRACE": {
        "runner": "TRACE h1-link (external cand.py) fit on the official training split, streamed with reveal",
        "seeds": "0-2",
    },
    "LocalGlobal": {
        "runner": "gdb.models.recency_baselines.LocalGlobalRecency, deterministic, streamed with reveal"
    },
    "promotion_record": "results/phase8_hkpr/stageS_decision.json (HKPR), refinement_decision.json (HKPR_ID not promoted)",
    "no_change_after_freeze": "No model, feature, objective, hyperparameter, selection rule or seed list may change after this file is written.",
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "FREEZE.json"
    if target.exists():
        print(f"{target} already exists; a freeze is written once and never overwritten.")
        return 1
    missing = [str(p) for p in FROZEN_FILES if not p.is_file()]
    if missing:
        print("missing frozen files:", missing)
        return 2
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        commit = f"unavailable: {exc!r}"
    payload = {
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "official_heldout_opened_before_freeze": False,
        "git_head": commit,
        "git_note": "working tree has uncommitted changes; the per-file sha256 digests are the binding record",
        "python": sys.version,
        "files": {str(p): sha(p) for p in FROZEN_FILES},
        "config": FROZEN_CONFIG,
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    digest = sha(target)
    (OUT / "FREEZE.sha256").write_text(f"{digest}  FREEZE.json\n", encoding="utf-8")
    print(f"wrote {target} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

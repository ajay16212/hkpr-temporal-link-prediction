"""Extra CRAFT-R+A1 confirmation seeds with the exact Phase 5 settings (patience 10; max 100 epochs, 120 on MOOC).

Only the output location and campaign differ (traces are written); model, objective, split and selection rule
are identical to ``results/raw/matched_baseline_phase`` runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import run_matched_baseline_phase as runner  # noqa: E402

OUT_ROOT = REPO / "results" / "phase8_hkpr"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("uci", "mooc", "wikipedia", "reddit"))
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    runner.CAMPAIGN = "phase8_hkpr_2026-12-19"
    runner.CAP_S = 40 * 3600.0
    runner.GPU_ROOT = OUT_ROOT / "gpu"
    runner.RAW_ROOT = OUT_ROOT / "runs_confirm"
    rep = runner.run_one(
        dataset=a.dataset,
        architecture="CRAFT-R",
        mode="full_listwise",
        seed=a.seed,
        max_epochs=120 if a.dataset == "mooc" else 100,
        run_max_seconds=4 * 3600.0,
        screen_only=False,
        patience=10,
    )
    mp = runner.RAW_ROOT / rep["run_id"] / "metrics.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["method"] = "CRAFT-R+A1"
    m["phase8_note"] = "Phase 5 CRAFT-R+A1 settings reproduced for an additional seed"
    mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "run_id": rep["run_id"],
                "dataset": a.dataset,
                "seed": a.seed,
                "confirmation_mrr": m["confirmation_mrr"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

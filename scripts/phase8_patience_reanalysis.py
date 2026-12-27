r"""Read-only equal-patience reanalysis of the official neural runs (reviewer Major 11).

    python scripts/phase8_patience_reanalysis.py

Reads the recorded per-epoch validation curves (``metrics.json`` -> ``training.epochs_detail``)
of the official runs and replays the frozen early-stopping rule of
``scripts/run_matched_baseline_phase.py``:

.. math::
    b_e = \mathbb{1}[s_e > \max_{e'<e} s_{e'} + \delta]\ \text{(resets the counter)},\qquad
    \hat e = \arg\max_{e\le e_{\mathrm{stop}}} s_e,

with :math:`\delta = 5\times10^{-4}` and stop at the first epoch whose counter reaches the patience.
For the CRAFT-R+A1 runs (patience 10) the rule is replayed with patience 8, the HKPR/LBC value.
A shorter patience can only stop earlier, so the replay is exact. Patience 10 cannot be replayed for
the patience-8 runs past their recorded stop, so those rows report only whether the patience-8 stop
was reached.  Nothing is trained, scored or replayed on data; only recorded curves are read.
Writes ``results/phase8_hkpr/manuscript/revision/patience_reanalysis.csv``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OFF = ROOT / "results" / "phase8_hkpr" / "official" / "runs_confirm"
OUT = ROOT / "results" / "phase8_hkpr" / "manuscript" / "revision" / "patience_reanalysis.csv"
MIN_DELTA = 5e-4


def replay(trace: list[float], patience: int) -> tuple[int, int]:
    """Return (stop_epoch, selected_epoch) of the frozen rule for one validation curve."""
    best, best_e, bad = float("-inf"), -1, 0
    for e, s in enumerate(trace):
        improved = s > best + MIN_DELTA
        if s > best:
            best, best_e = s, e
        bad = 0 if improved else bad + 1
        if bad >= patience:
            return e, best_e
    return len(trace) - 1, best_e


def main() -> None:
    out = []
    for p in sorted(OFF.glob("*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        det = m["training"]["epochs_detail"]
        trace = [float(d["selection_mrr"]) for d in det]
        pat = int(m["convergence"]["patience"])
        stop, sel = replay(trace, pat)
        assert sel == int(m["convergence"]["best_epoch"]), p
        assert stop + 1 == int(m["training"]["epochs"]), p
        row = {
            "dataset": m["dataset"],
            "method": m["method"],
            "seed": m["seed"],
            "patience": pat,
            "epochs": len(trace),
            "best_epoch": sel,
        }
        if pat == 10:
            s8, e8 = replay(trace, 8)
            row |= {
                "replay_patience": 8,
                "replay_stop_epoch": s8,
                "replay_selected_epoch": e8,
                "same_checkpoint": e8 == sel,
                "val_mrr_gap": trace[sel] - trace[e8],
            }
        else:
            row |= {
                "replay_patience": "",
                "replay_stop_epoch": "",
                "replay_selected_epoch": "",
                "same_checkpoint": "",
                "val_mrr_gap": "",
            }
        out.append(row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    cr = [r for r in out if r["patience"] == 10]
    diff = [r for r in cr if not r["same_checkpoint"]]
    print(
        f"{len(out)} runs; {len(cr)} patience-10 runs; {len(diff)} would select another checkpoint"
    )
    for r in diff:
        print(" ", r)
    print(
        "max epochs:", {(r["dataset"], r["method"]): r["epochs"] for r in out if r["epochs"] > 60}
    )


if __name__ == "__main__":
    main()

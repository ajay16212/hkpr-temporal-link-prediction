"""Score Step 3b rows (read-only): stationary false alarms + drift detection/typing per cell.

    python scripts/score_step3b.py --preset small_bipartite

Same matching and metrics as scripts/score_step3.py (gdb.eval.detection; tol 5 primary, 2/10
sensitivity), with one deliberate change to the stationary denominator. Step 3 divided false alarms
by all post-burn-in events, which includes the reference windows (at r = 30 that would flatter the
rate by ~30%); Step 3b divides by **monitored** events only (phase ``m``: cooldown and reference
windows excluded), and reports the Step 3-style rate alongside for comparison.

Pass rule per variant (pre-registered with the re-lock): stationary FA per 1e5 monitored events
<= 1e5 / (ARL0 * w) (equivalently empirical ARL >= ARL0 monitored windows), and type macro-F1
(tol 5) >= 0.80 over the drift cells with eps >= 0.2 (the G1 criterion; approved Step 3b change).
The eps in {0.05, 0.1} cells are reported in the delay / recall curves and in the all-cell
macro-F1 but do not gate.
Outputs: results/step3b/<preset>_summary.json, results/step3b/<preset>_delay_curves.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gdb.eval.detection import PRED_LABELS, TRUE_LABELS  # noqa: E402
from score_step3 import _boot_ci, drift_cell, type_macro_f1  # noqa: E402

MACRO_F1_MIN = 0.80
F1_GATE_EPS_MIN = 0.2  # cells with eps >= this gate the type macro-F1 (delta_permute: eps 1)


def stationary_3b(rows: list[dict], variant: str, locked: dict) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    burn = locked["burn_in"]
    fa = np.array([len(r["variants"][variant]["alarms"]) for r in ok], dtype=float)
    mon = np.array([r["variants"][variant]["phases"].count("m") for r in ok], dtype=float)
    w = ok[0]["w"] if ok else 0
    ev_mon = mon * w
    ev_all = np.array([(r["n_windows"] - burn) * r["w"] for r in ok], dtype=float)
    target = 1e5 / (locked["arl0"] * w) if w else float("nan")
    rate = 1e5 * fa.sum() / ev_mon.sum() if len(ok) else float("nan")
    types: dict[str, int] = {}
    for r in ok:
        for a in r["variants"][variant]["alarms"]:
            for t in a["types"]:
                types[t] = types.get(t, 0) + 1
    n_failed = len(rows) - len(ok)
    return {
        "n_streams": len(rows),
        "n_failed": n_failed,
        "false_alarms": int(fa.sum()),
        "streams_with_false_alarm": int((fa > 0).sum()),
        "monitor_windows": int(mon.sum()),
        "monitored_events": int(ev_mon.sum()),
        "fa_per_1e5_monitored_events": rate,
        "fa_per_1e5_monitored_events_ci95": _boot_ci(fa, ev_mon, scale=1e5) if len(ok) else None,
        "fa_per_1e5_post_burnin_events_step3_style": float(1e5 * fa.sum() / ev_all.sum())
        if len(ok)
        else float("nan"),
        "target_fa_per_1e5_events": target,
        "empirical_arl_windows": float(mon.sum() / fa.sum()) if fa.sum() else float("inf"),
        "target_arl0_windows": locked["arl0"],
        "false_alarm_types": types,
        "pass": bool(n_failed == 0 and len(ok) > 0 and rate <= target),
    }


def summarise(rows: list[dict], variants: list[str], locked: dict) -> dict:
    stat_rows = [r for r in rows if r["drift"] == "none"]
    drift_rows = [r for r in rows if r["drift"] != "none"]
    cells = sorted({(r["drift"], r["eps"]) for r in drift_rows})
    gate_cells = [c for c in cells if c[1] >= F1_GATE_EPS_MIN]
    out = {}
    for v in variants:
        st = stationary_3b(stat_rows, v, locked) if stat_rows else None
        drift = {}
        for tol in [locked["tol_windows_primary"], *locked["tol_windows_sensitivity"]]:
            conf_all = {t: dict.fromkeys(PRED_LABELS, 0) for t in TRUE_LABELS}
            conf_gate = {t: dict.fromkeys(PRED_LABELS, 0) for t in TRUE_LABELS}
            per = {}
            for d, e in cells:
                rr = [r for r in drift_rows if r["drift"] == d and r["eps"] == e]
                m = drift_cell(rr, v, tol, locked)
                per[f"{d}@{e:g}"] = m
                for t in TRUE_LABELS:
                    for p in PRED_LABELS:
                        conf_all[t][p] += m["confusion"][t][p]
                        if e >= F1_GATE_EPS_MIN:
                            conf_gate[t][p] += m["confusion"][t][p]
            drift[f"tol{tol}"] = {
                "cells": per,
                "type_macro_f1_all": type_macro_f1(conf_all) if cells else float("nan"),
                "confusion_all": conf_all,
                "type_macro_f1_gate": type_macro_f1(conf_gate) if gate_cells else float("nan"),
                "gate_eps_min": F1_GATE_EPS_MIN,
                "confusion_gate": conf_gate,
            }
        f1 = drift[f"tol{locked['tol_windows_primary']}"]["type_macro_f1_gate"]
        out[v] = {
            "stationary": st,
            "drift": drift,
            "pass_stationary": bool(st and st["pass"]),
            "pass_type_f1": bool(gate_cells and f1 >= MACRO_F1_MIN),
        }
        out[v]["pass"] = out[v]["pass_stationary"] and out[v]["pass_type_f1"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    args = ap.parse_args()
    base = ROOT / "results" / "step3b"
    proto = json.loads((base / "protocol.json").read_text())
    locked = proto["locked"]
    rows = [json.loads(f.read_text()) for f in sorted((base / args.preset).glob("*.json"))]
    variants = list(proto["variants"])
    expected = len(locked["stationary_seeds"]) + len(locked["drift_seeds"]) * (
        4 * len(locked["eps_grid"]) + 1
    )
    summ = summarise(rows, variants, locked)
    gate = proto["gating_variant"]
    out = {
        "preset": args.preset,
        "n_rows": len(rows),
        "n_expected": expected,
        "complete": len(rows) == expected,
        "gating_variant": gate,
        "variants": summ,
        "step3b_pass": bool(len(rows) == expected and summ[gate]["pass"]),
    }
    (base / f"{args.preset}_summary.json").write_text(json.dumps(out, indent=1, default=float))
    with open(base / f"{args.preset}_delay_curves.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["variant", "tol", "cell", "recall", "precision", "median_delay_windows",
                     "type_correct_of_detected"])  # fmt: skip
        for v, d in summ.items():
            for tol, t in d["drift"].items():
                for c, m in t["cells"].items():
                    wr.writerow([v, tol, c, m["recall"], m["precision"], m["median_delay_windows"],
                                 m["type_correct_of_detected"]])  # fmt: skip
    print(f"{args.preset}: rows {len(rows)}/{expected}")
    for v, d in summ.items():
        s = d["stationary"]
        f1 = d["drift"][f"tol{locked['tol_windows_primary']}"]["type_macro_f1_gate"]
        print(
            f"  {v}: FA/1e5 monitored {s['fa_per_1e5_monitored_events']:.3f} "
            f"(target {s['target_fa_per_1e5_events']:.3f}) ARL {s['empirical_arl_windows']:.1f} "
            f"| type macro-F1 (eps>=0.2) {f1:.3f} | pass={d['pass']}"
        )


if __name__ == "__main__":
    main()

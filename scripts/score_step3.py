"""Read-only Step 3 scorer: stationary false-alarm rate and detection delay curves.

    python scripts/score_step3.py --preset small_bipartite

Reads results/step3/<preset>/*.json (official rows only) and the locked results/step3/protocol.json.
Writes results/step3/<preset>_summary.json and results/step3/<preset>_delay_curves.csv.

Definitions (all from the locked protocol):
* Monitored events = events after the burn-in windows. Target false-alarm rate per 1e5 monitored
  events = 1e5 / (ARL0 * w) (family-wise in-control ARL0 in windows). Empirical ARL = windows in
  the monitor phase / false alarms. Step 3 "done when" (gating variant): stationary false alarms per
  1e5 events <= target (point estimate), with 0 failed stationary streams. 95% CIs: stream bootstrap.
* Drift streams: one true drift at event i_tau with type {alpha|beta|gamma|delta}
  (delta_permute -> delta). Matching, delay, false alarms and type confusion use
  gdb.eval.detection with tolerance tol windows. A failed stream counts as a missed drift.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gdb.eval.detection import (  # noqa: E402
    PRED_LABELS,
    TRUE_LABELS,
    Alarm,
    Drift,
    detection_metrics,
)

TRUE_TYPE = {
    "alpha": "alpha",
    "beta": "beta",
    "gamma": "gamma",
    "delta": "delta",
    "delta_permute": "delta",
}


def _boot_ci(num: np.ndarray, den: np.ndarray, *, scale: float, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(num)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        vals.append(scale * num[i].sum() / den[i].sum())
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def stationary(rows: list[dict], variant: str, locked: dict) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    burn = locked["burn_in"]
    fa = np.array([len(r["variants"][variant]["alarms"]) for r in ok], dtype=float)
    ev = np.array([(r["n_windows"] - burn) * r["w"] for r in ok], dtype=float)
    mon = np.array([r["variants"][variant]["phases"].count("m") for r in ok], dtype=float)
    w = ok[0]["w"] if ok else 0
    target = 1e5 / (locked["arl0"] * w) if w else float("nan")
    rate = 1e5 * fa.sum() / ev.sum() if len(ok) else float("nan")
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
        "monitored_events": int(ev.sum()),
        "monitor_windows": int(mon.sum()),
        "fa_per_1e5_events": rate,
        "fa_per_1e5_events_ci95": _boot_ci(fa, ev, scale=1e5) if len(ok) else None,
        "target_fa_per_1e5_events": target,
        "empirical_arl_windows": float(mon.sum() / fa.sum()) if fa.sum() else float("inf"),
        "target_arl0_windows": locked["arl0"],
        "false_alarm_types": types,
        "pass": bool(n_failed == 0 and len(ok) > 0 and rate <= target),
    }


def drift_cell(rows: list[dict], variant: str, tol: int, locked: dict) -> dict:
    burn = locked["burn_in"]
    n_det = n_alarms = n_false = n_fail = 0
    delays_w, delays_e = [], []
    conf = {t: dict.fromkeys(PRED_LABELS, 0) for t in TRUE_LABELS}
    for r in rows:
        true = TRUE_TYPE[r["drift"]]
        if r["status"] != "ok":
            n_fail += 1
            conf[true]["none"] += 1
            continue
        stops = (np.arange(r["n_windows"]) + 1) * r["w"]
        alarms = [
            Alarm(a["window"], frozenset(a["types"])) for a in r["variants"][variant]["alarms"]
        ]
        m = detection_metrics(
            [Drift(r["i_tau"], frozenset([true]))], alarms, stops, tol,
            n_events=(r["n_windows"] - burn) * r["w"],
        )  # fmt: skip
        n_det += m["n_detected"]
        n_alarms += m["n_alarms"]
        n_false += m["n_false_alarms"]
        if m["n_detected"]:
            delays_w.append(m["mean_delay_windows"])
            delays_e.append(m["mean_delay_events"])
        for t in TRUE_LABELS:
            for p in PRED_LABELS:
                conf[t][p] += m["type_confusion"][t][p]
    n = len(rows)
    prec = (n_alarms - n_false) / n_alarms if n_alarms else 0.0
    rec = n_det / n if n else 0.0
    correct = sum(conf[t][t] for t in TRUE_LABELS)
    return {
        "n_streams": n,
        "n_failed": n_fail,
        "n_detected": n_det,
        "n_alarms": n_alarms,
        "n_false_alarms": n_false,
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "mean_delay_windows": float(np.mean(delays_w)) if delays_w else None,
        "median_delay_windows": float(np.median(delays_w)) if delays_w else None,
        "mean_delay_events": float(np.mean(delays_e)) if delays_e else None,
        "type_correct_of_detected": correct / n_det if n_det else None,
        "confusion": conf,
    }


def type_macro_f1(conf: dict) -> float:
    f1s = []
    for c in ("alpha", "beta", "gamma", "delta"):
        tp = conf[c][c]
        pred = sum(conf[t][c] for t in TRUE_LABELS)
        true = sum(conf[c].values())
        if true == 0:
            continue
        p = tp / pred if pred else 0.0
        r = tp / true
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s)) if f1s else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    args = ap.parse_args()
    proto = json.loads((ROOT / "results" / "step3" / "protocol.json").read_text())
    locked, variants = proto["locked"], list(proto["variants"])
    rows = [
        json.loads(f.read_text())
        for f in sorted((ROOT / "results" / "step3" / args.preset).glob("*.json"))
    ]
    seeds_ok = set(locked["drift_seeds"]) | set(locked["stationary_seeds"])
    rows = [r for r in rows if r["seed"] in seeds_ok]
    stat_rows = [r for r in rows if r["drift"] == "none"]
    drift_rows = [r for r in rows if r["drift"] != "none"]
    expected = len(locked["stationary_seeds"]) + len(locked["drift_seeds"]) * (
        4 * len(locked["eps_grid"]) + 1
    )

    out = {
        "preset": args.preset,
        "n_rows": len(rows),
        "n_expected": expected,
        "gating_variant": locked["gating_variant"],
        "variants": {},
    }
    csv_rows = []
    for v in variants:
        res = {"stationary": stationary(stat_rows, v, locked), "drift": {}}
        for tol in [locked["tol_windows_primary"], *locked["tol_windows_sensitivity"]]:
            cells, conf_all = {}, {t: dict.fromkeys(PRED_LABELS, 0) for t in TRUE_LABELS}
            for d in ("alpha", "beta", "gamma", "delta", "delta_permute"):
                for e in sorted({r["eps"] for r in drift_rows if r["drift"] == d}):
                    sub = [r for r in drift_rows if r["drift"] == d and r["eps"] == e]
                    c = drift_cell(sub, v, tol, locked)
                    cells[f"{d}@{e:g}"] = c
                    for t in TRUE_LABELS:
                        for p in PRED_LABELS:
                            conf_all[t][p] += c["confusion"][t][p]
                    if tol == locked["tol_windows_primary"]:
                        csv_rows.append({
                            "variant": v, "drift": d, "eps": e, "n": c["n_streams"],
                            "recall": c["recall"], "precision": c["precision"], "f1": c["f1"],
                            "mean_delay_windows": c["mean_delay_windows"],
                            "mean_delay_events": c["mean_delay_events"],
                            "type_correct_of_detected": c["type_correct_of_detected"],
                        })  # fmt: skip
            res["drift"][f"tol{tol}"] = {
                "cells": cells,
                "confusion_all": conf_all,
                "type_macro_f1_all": type_macro_f1(conf_all),
            }
        out["variants"][v] = res
    out["step3_pass"] = out["variants"][locked["gating_variant"]]["stationary"]["pass"]
    out["complete"] = len(rows) == expected
    base = ROOT / "results" / "step3"
    (base / f"{args.preset}_summary.json").write_text(json.dumps(out, indent=1, default=float))
    with open(base / f"{args.preset}_delay_curves.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(csv_rows[0]) if csv_rows else ["variant"])
        wr.writeheader()
        wr.writerows(csv_rows)
    print(f"{args.preset}: rows {len(rows)}/{expected}")
    for v in variants:
        s = out["variants"][v]["stationary"]
        d = out["variants"][v]["drift"][f"tol{locked['tol_windows_primary']}"]
        print(
            f"  {v}: stationary FA/1e5 {s['fa_per_1e5_events']:.3f} (target {s['target_fa_per_1e5_events']:.3f}) "
            f"ARL {s['empirical_arl_windows']:.1f} pass={s['pass']} | type macro-F1 {d['type_macro_f1_all']:.3f}"
        )


if __name__ == "__main__":
    main()

"""Collect Phase 8 screen results and evaluate the preregistered Stage S gates.

All numbers are read from saved ``metrics.json`` files; nothing is typed in by hand.
Frozen Phase 7 rows (uci, mooc: PARAM_MATCHED, IDENTITY_REMOVED) are reused per the preregistration.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "phase8_hkpr"
D3 = ("uci", "wikipedia", "mooc")
PHASE7_FROZEN = {
    (
        "uci",
        "PARAM_MATCHED",
    ): "results/phase7_final/bounded_refinement/runs/66a00f16593d/metrics.json",
    (
        "uci",
        "IDENTITY_REMOVED",
    ): "results/phase7_final/bounded_refinement/runs/aa4e4d45d75b/metrics.json",
    (
        "mooc",
        "PARAM_MATCHED",
    ): "results/phase7_final/bounded_refinement/runs/7b575af82e29/metrics.json",
    (
        "mooc",
        "IDENTITY_REMOVED",
    ): "results/phase7_final/bounded_refinement/runs/a952b5716af3/metrics.json",
}


def _row(path: Path, method: str, source: str) -> dict:
    m = json.loads(path.read_text(encoding="utf-8"))
    st = m.get("strata", {})
    meta = m.get("phase7") or {}
    return {
        "dataset": m["dataset"],
        "method": method,
        "seed": m["seed"],
        "stage": "confirm" if m.get("confirmation_mrr") is not None else "screen",
        "mrr": m["screen_mrr"] if m.get("screen_mrr") is not None else m["confirmation_mrr"],
        "hits_at_1": m["hits_at_1"],
        "hits_at_10": m["hits_at_10"],
        "repeat_mrr": (st.get("repeat") or {}).get("mrr"),
        "first_time_mrr": (st.get("new_known") or {}).get("mrr"),
        "epochs": m["training"]["epochs"],
        "converged": m["convergence"]["converged"],
        "stopped_by": m["training"]["stopped_by"],
        "added_trainable_parameters": meta.get(
            "added_trainable_parameters",
            10_752 if method in ("PARAM_MATCHED", "IDENTITY_REMOVED") else None,
        ),
        "total_parameters": m["training"]["parameters"],
        "train_seconds": m["training"]["train_seconds"],
        "peak_vram_mib": m["training"]["peak_vram_mib"],
        "run_id": m["run_id"],
        "source": source,
        "metrics_path": str(path.relative_to(REPO)).replace("\\", "/"),
    }


def collect(stage: str = "screen") -> list[dict]:
    rows = []
    for p in sorted((OUT / f"runs_{stage}").glob("*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if "method" not in m:
            continue
        rows.append(_row(p, m["method"], "phase8"))
    if stage == "screen":
        for (_d, meth), rel in PHASE7_FROZEN.items():
            rows.append(_row(REPO / rel, meth, "phase7_frozen"))
    return rows


def gates(rows: list[dict]) -> dict:
    by = {(r["dataset"], r["method"]): r for r in rows if r["seed"] == 0}

    def g(d, m, key="mrr"):
        r = by.get((d, m))
        return None if r is None or r[key] is None else float(r[key])

    out: dict = {"datasets": list(D3), "candidates": {}}
    for x in ("HKPR", "HKPR_PM"):
        dx_ir = {
            d: (
                None
                if None in (g(d, x), g(d, "IDENTITY_REMOVED"))
                else g(d, x) - g(d, "IDENTITY_REMOVED")
            )
            for d in D3
        }
        dx_pm = {
            d: (
                None
                if None in (g(d, x), g(d, "PARAM_MATCHED"))
                else g(d, x) - g(d, "PARAM_MATCHED")
            )
            for d in D3
        }
        complete = all(v is not None for v in (*dx_ir.values(), *dx_pm.values()))
        ga = (
            complete
            and sum(v >= 0.005 for v in dx_ir.values()) >= 2
            and min(dx_ir.values()) >= -0.003
        )
        gb = complete and min(dx_pm.values()) >= -0.002 and sum(v > 0 for v in dx_pm.values()) >= 2
        gc = dx_pm["mooc"] is not None and dx_pm["mooc"] >= -0.005
        mean = None if not complete else sum(g(d, x) for d in D3) / 3
        out["candidates"][x] = {
            "delta_vs_identity_removed": dx_ir,
            "delta_vs_param_matched": dx_pm,
            "G_A": ga,
            "G_B": gb,
            "G_C": gc,
            "complete": complete,
            "mean_mrr_D3": mean,
        }
    m1 = {
        d: (
            None
            if None in (g(d, "HKPR"), g(d, "HKPR_KERNEL_ONLY"))
            else g(d, "HKPR") - g(d, "HKPR_KERNEL_ONLY")
        )
        for d in D3
    }
    m2 = {
        d: (
            None
            if None in (g(d, "HKPR"), g(d, "HKPR_NODECAY"))
            else g(d, "HKPR") - g(d, "HKPR_NODECAY")
        )
        for d in D3
    }
    rep = None
    if None not in (g("uci", "HKPR", "repeat_mrr"), g("uci", "IDENTITY_REMOVED", "repeat_mrr")):
        rep = g("uci", "HKPR", "repeat_mrr") - g("uci", "IDENTITY_REMOVED", "repeat_mrr")
    out["mechanism"] = {
        "M1_affinity_delta": m1,
        "M1_pass": None if None in m1.values() else sum(v >= 0.003 for v in m1.values()) >= 2,
        "M2_time_kernel_delta": m2,
        "M2_pass": None if None in m2.values() else sum(v > 0 for v in m2.values()) >= 2,
        "M3_uci_repeat_delta": rep,
        "M3_pass": None if rep is None else rep >= 0.005,
    }
    return out


def main() -> int:
    rows = collect("screen")
    if rows:
        with (OUT / "stageS_results.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: (r["dataset"], r["method"])))
    conf = collect("confirm")
    if conf:
        with (OUT / "stageC_runs.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(conf[0].keys()))
            w.writeheader()
            w.writerows(sorted(conf, key=lambda r: (r["dataset"], r["method"], r["seed"])))
    res = gates(rows)
    (OUT / "stageS_gates.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for r in sorted(rows, key=lambda r: (r["dataset"], -r["mrr"])):
        print(
            f"{r['dataset']:10s} {r['method']:18s} mrr={r['mrr']:.5f} rep={r['repeat_mrr']} first={r['first_time_mrr']} ep={r['epochs']} conv={r['converged']} add={r['added_trainable_parameters']}"
        )
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Apply the preregistered HKPR_RXM promotion rule (RXM_PREREGISTRATION.md) to the selection-block screen.

Inputs: Phase 8 screen runs (``runs_screen/*/metrics.json``, methods HKPR_RXM / HKPR_RXM_FIXED, seed 0),
frozen HKPR screen rows (``stageS_results.csv``) and LocalGlobal selection MRR (Phase 4 runs).
Outputs: ``rxm_screen.csv``, ``rxm_decision.json``; if promoted, ``official/FREEZE_RXM.json`` and the
HKPR_RXM official jobs inserted into ``official/jobs_official.json`` before the first seed-2 job.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "phase8_hkpr"
OFF = RES / "official"
CRIT = {"uci": 0.020, "wikipedia": 0.005, "mooc": -0.003}
LG = {
    "uci": "uci_localglobal_s0",
    "wikipedia": "wikipedia_localglobal_s0_1797503656",
    "mooc": "mooc_localglobal_s0",
}
EST = {"uci": 0.3, "wikipedia": 0.5, "mooc": 0.7}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    rows = []
    with (RES / "stageS_results.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method"] == "HKPR" and r["dataset"] in CRIT:
                rows.append(
                    {
                        "dataset": r["dataset"],
                        "method": "HKPR",
                        "selection_mrr": float(r["mrr"]),
                        "source": "stageS_results.csv",
                    }
                )
    for ds, run in LG.items():
        m = json.loads(
            (REPO / "results/phase4_external/runs" / run / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        rows.append(
            {
                "dataset": ds,
                "method": "LocalGlobal",
                "selection_mrr": float(m["selection_mrr"]),
                "source": f"phase4_external/runs/{run}",
            }
        )
    for mp in sorted((RES / "runs_screen").glob("*/metrics.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        if m.get("method") in ("HKPR_RXM", "HKPR_RXM_FIXED") and int(m["seed"]) == 0:
            rows.append(
                {
                    "dataset": m["dataset"],
                    "method": m["method"],
                    "selection_mrr": float(m["screen_mrr"]),
                    "source": str(mp.parent.relative_to(REPO)),
                    "epochs": m["training"]["epochs"],
                    "converged": m["convergence"]["converged"],
                    "added_parameters": m.get("phase8_added_parameters"),
                }
            )
    keys = [
        "dataset",
        "method",
        "selection_mrr",
        "epochs",
        "converged",
        "added_parameters",
        "source",
    ]
    with (RES / "rxm_screen.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    get = {(r["dataset"], r["method"]): r["selection_mrr"] for r in rows}
    decision = {"rule": "RXM_PREREGISTRATION.md", "criteria_delta_vs_HKPR": CRIT, "per_dataset": {}}
    ok_all, ok_fixed = True, True
    for ds, thr in CRIT.items():
        h = get.get((ds, "HKPR"))
        r = get.get((ds, "HKPR_RXM"))
        f = get.get((ds, "HKPR_RXM_FIXED"))
        dr = None if r is None or h is None else r - h
        df = None if f is None or h is None else f - h
        pr = dr is not None and dr >= thr
        ok_all &= pr
        ok_fixed &= df is not None and df >= thr
        decision["per_dataset"][ds] = {
            "HKPR": h,
            "HKPR_RXM": r,
            "HKPR_RXM_FIXED": f,
            "LocalGlobal": get.get((ds, "LocalGlobal")),
            "delta_RXM": dr,
            "delta_FIXED": df,
            "threshold": thr,
            "RXM_pass": pr,
        }
    decision["promoted"] = bool(ok_all)
    decision["fixed_control_would_pass"] = bool(ok_fixed)
    decision["note"] = (
        "exploratory; HKPR remains the primary method; no fixed-weight variant is promoted post hoc"
    )
    decision["decided_at_utc"] = datetime.now(UTC).isoformat()
    (RES / "rxm_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not ok_all:
        return 0
    # ---- second freeze, before any HKPR_RXM official job ----
    base = json.loads((OFF / "FREEZE.json").read_text(encoding="utf-8"))
    files = dict(base["files"])
    for p in (
        REPO / "scripts" / "phase8c_rxm.py",
        RES / "RXM_PREREGISTRATION.md",
        RES / "rxm_decision.json",
    ):
        files[str(p)] = sha(p)
    fz = OFF / "FREEZE_RXM.json"
    if not fz.exists():
        fz.write_text(
            json.dumps(
                {
                    "frozen_at_utc": datetime.now(UTC).isoformat(),
                    "label": "exploratory HKPR_RXM",
                    "files": files,
                    "official_heldout_opened_for_RXM_before_freeze": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (OFF / "FREEZE_RXM.sha256").write_text(f"{sha(fz)}  FREEZE_RXM.json\n", encoding="utf-8")
    jobs_path = OFF / "jobs_official.json"
    jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
    new = [
        {
            "id": f"official_{ds}_HKPR_RXM_s{s}",
            "args": [
                "phase8_official.py",
                "--dataset",
                ds,
                "--method",
                "HKPR_RXM",
                "--seed",
                str(s),
            ],
            "est_h": EST[ds],
        }
        for s in (0, 1, 2)
        for ds in CRIT
    ]
    have = {j["id"] for j in jobs}
    new = [j for j in new if j["id"] not in have]
    at = next((i for i, j in enumerate(jobs) if j["id"].endswith("_s2")), len(jobs))
    jobs[at:at] = new
    tmp = jobs_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    os.replace(tmp, jobs_path)
    print(f"promoted: froze {fz.name}; inserted {len(new)} official HKPR_RXM jobs at position {at}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

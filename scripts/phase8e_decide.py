"""Apply RESID_PREREGISTRATION.md to the HKPR_R inner-confirmation screen (development data only).

``--stage 1``: seed 0. On a pass, insert the seed 1-2 screen jobs and the stage-2 decision right
after this job in the queue file.
``--stage 2``: seeds 0-2, paired 10-block bootstrap on seed-averaged RR. On a pass, write
``official/FREEZE_RESID.json`` and its ``.sha256``, then queue the official HKPR_R jobs (seed-major)
after the primary official jobs. Reddit jobs go last, so the queue cutoff can only drop exploratory
reddit work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from phase8_confirm_stats import paired  # noqa: E402

P8 = REPO / "results" / "phase8_hkpr"
RUNS_R = P8 / "phase8e" / "runs_confirm"
RUNS_H = P8 / "runs_confirm"
DEV = P8 / "dev_pool"
OFF = P8 / "official"
JOBS = OFF / "jobs_official.json"
PREREG = P8 / "RESID_PREREGISTRATION.md"
CRIT = {"uci": ("TRACE", 0.005), "wikipedia": ("TRACE", 0.002), "mooc": ("HKPR", -0.003)}
EST = {"uci": 0.45, "wikipedia": 0.9, "mooc": 1.0, "reddit": 3.5}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _runs(root: Path, method: str, ds: str) -> dict[int, Path]:
    out = {}
    for d in root.iterdir() if root.is_dir() else []:
        p = d / "metrics.json"
        if p.is_file():
            m = json.loads(p.read_text(encoding="utf-8"))
            if m.get("method") == method and m.get("dataset") == ds:
                if m["seed"] in out:
                    raise RuntimeError(f"duplicate {method} {ds} s{m['seed']}")
                out[m["seed"]] = d
    return out


def _trace_rr(ds: str, seed: int) -> np.ndarray:
    s = np.load(DEV / f"{ds}_s{seed}_TRACE_vb.npy")
    pos = np.load(DEV / f"{ds}_s{seed}_pos_vb.npy")
    p = s[np.arange(len(pos)), pos][:, None]
    return 1.0 / (1.0 + (s > p).sum(1) + 0.5 * ((s == p).sum(1) - 1))


def _write_jobs(jobs: list) -> None:
    tmp = JOBS.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    os.replace(tmp, JOBS)


def evaluate(seeds: tuple[int, ...]) -> dict:
    out = {"preregistration_sha256": _sha(PREREG), "seeds": list(seeds), "per_dataset": {}}
    for ds, (ref, thr) in CRIT.items():
        rr_r = _runs(RUNS_R, "HKPR_R", ds)
        rr_h = _runs(RUNS_H, "HKPR", ds)
        missing = [s for s in seeds if s not in rr_r]
        if missing:
            out["per_dataset"][ds] = {"missing_seeds": missing, "pass": False}
            continue
        R = np.mean([np.load(rr_r[s] / "confirmation_rr.npy") for s in seeds], 0)
        H = np.mean([np.load(rr_h[s] / "confirmation_rr.npy") for s in seeds], 0)
        T = np.mean([_trace_rr(ds, s) for s in seeds], 0)
        refs = {"HKPR": H, "TRACE": T}
        t = paired(R, refs[ref])
        ok = t["delta"] >= thr and (len(seeds) == 1 or ds == "mooc" or t["ci_lo"] > 0)
        out["per_dataset"][ds] = {
            "HKPR_R": float(R.mean()),
            "HKPR": float(H.mean()),
            "TRACE": float(T.mean()),
            "reference": ref,
            "threshold": thr,
            **t,
            "pass": bool(ok),
            "vs_HKPR": paired(R, H),
            "vs_TRACE": paired(R, T),
            "beta_final": [
                json.loads((rr_r[s] / "metrics.json").read_text()).get("hkpr_resid_beta")
                for s in seeds
            ],
            "run_ids": {str(s): rr_r[s].name for s in seeds},
        }
    out["pass"] = all(v.get("pass") for v in out["per_dataset"].values())
    out["decided_at_utc"] = datetime.now(UTC).isoformat()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    a = ap.parse_args()
    seeds = (0,) if a.stage == 1 else (0, 1, 2)
    dec = evaluate(seeds)
    dec["stage"] = a.stage
    jobs = json.loads(JOBS.read_text(encoding="utf-8"))
    ids = [j["id"] for j in jobs]
    if a.stage == 1 and dec["pass"]:
        me = ids.index("resid_decide1")
        new = [
            {
                "id": f"residscreen_{ds}_s{s}",
                "args": ["phase8e_resid.py", "--dataset", ds, "--seed", str(s)],
                "est_h": EST[ds],
            }
            for s in (1, 2)
            for ds in ("uci", "wikipedia", "mooc")
        ]
        new.append(
            {"id": "resid_decide2", "args": ["phase8e_decide.py", "--stage", "2"], "est_h": 0.05}
        )
        new = [j for j in new if j["id"] not in ids]
        jobs[me + 1 : me + 1] = new
        _write_jobs(jobs)
        dec["inserted"] = [j["id"] for j in new]
    if a.stage == 2 and dec["pass"]:
        fz = OFF / "FREEZE_RESID.json"
        if not fz.exists():
            base = json.loads((OFF / "FREEZE.json").read_text(encoding="utf-8"))
            files = dict(base["files"])
            for p in (
                REPO / "scripts" / "phase8e_resid.py",
                REPO / "scripts" / "phase8e_official.py",
                Path(r"D:\R\external\trace-tgb\candidates\h1-link\cand.py"),
                PREREG,
            ):
                files[str(p)] = _sha(p)
            rec = {
                "what": "HKPR_R (exploratory) frozen for official evaluation",
                "written_at_utc": datetime.now(UTC).isoformat(),
                "base_freeze_sha256": (OFF / "FREEZE.sha256").read_text().split()[0],
                "decision": dec,
                "files": files,
            }
            fz.write_text(json.dumps(rec, indent=1), encoding="utf-8")
            fz.with_suffix(".sha256").write_text(
                f"{_sha(fz)}  FREEZE_RESID.json\n", encoding="utf-8"
            )
        new = [
            {
                "id": f"official_{ds}_HKPR_R_s{s}",
                "args": ["phase8e_official.py", "--dataset", ds, "--seed", str(s)],
                "est_h": EST[ds],
            }
            for s in (0, 1, 2)
            for ds in ("uci", "wikipedia", "mooc")
        ]
        new += [
            {
                "id": f"official_reddit_HKPR_R_s{s}",
                "args": ["phase8e_official.py", "--dataset", "reddit", "--seed", str(s)],
                "est_h": EST["reddit"],
            }
            for s in (0, 1, 2)
        ]
        new = [j for j in new if j["id"] not in ids]
        jobs.extend(new)
        _write_jobs(jobs)
        dec["inserted"] = [j["id"] for j in new]
    path = P8 / f"resid_decision_stage{a.stage}.json"
    path.write_text(json.dumps(dec, indent=2), encoding="utf-8")
    print(json.dumps(dec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

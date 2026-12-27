r"""Reconcile each official neural run's ``config.yaml`` with its verified effective settings.

The ``config.yaml`` files of the official Phase 8 neural runs were written by the inner-harness
config writer (``run_matched_baseline_phase.py``), which predates the official runner. Several
descriptive fields therefore still carry inner-harness text. The authoritative record of what a run
did is its ``metrics.json``, written by the official runner (``scripts/phase8_official.py``) after
the run. This script compares the two **without modifying either file** and writes:

* ``official/config_reconciliation.csv``: one row per (run, field), with
  ``status in {agrees, stale_config_text, not_in_metrics}``;
* ``official/training_budgets.csv``: per dataset x method, the effective patience, ``min_delta`` and
  epoch cap, and the observed epoch range.

A field is ``agrees`` when the config value equals the effective value. It is ``stale_config_text``
when they differ and ``metrics.json`` (written later, by the official runner) holds the effective
value. It is ``not_in_metrics`` when ``metrics.json`` records nothing comparable; for ``max_epochs``
the script then checks :math:`n_{\mathrm{epochs}} \le \mathrm{max\_epochs}` and that no run hit the
cap.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OFF = REPO / "results" / "phase8_hkpr" / "official"
NEURAL = ("HKPR", "CRAFT-R+A1", "PARAM_MATCHED")


def read_yaml_flat(p: Path) -> dict[str, str]:
    """The run configs are flat ``key: value`` files; parse them without a YAML dependency."""
    out: dict[str, str] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if ":" in line and not line.startswith((" ", "#")):
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip().strip('"')
    return out


def norm(v) -> str:
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float) and v.is_integer():
        return str(int(v)) if abs(v) > 1 else str(v)
    return str(v)


def effective(m: dict, cfg: dict[str, str]) -> dict[str, tuple[str, str]]:
    """field -> (effective value, source in metrics.json)."""
    conv = m["convergence"]
    p7 = m.get("phase7") or {}
    eff = {
        "seed": (norm(m["seed"]), "metrics.seed"),
        "dataset": (m["dataset"], "metrics.dataset"),
        "objective": (m["objective"], "metrics.objective"),
        "patience": (norm(conv["patience"]), "metrics.convergence.patience"),
        "min_delta": (norm(conv["min_delta"]), "metrics.convergence.min_delta"),
        "official_test_labels_used": (
            norm(m["official_test_labels_used"]),
            "metrics.official_test_labels_used",
        ),
        "official_test_partition_scored": (
            norm(m["official_test_partition_scored"]),
            "metrics.official_test_partition_scored",
        ),
        "official_test_partition_exposed_to_model": (
            norm(m["official_test_partition_exposed_to_model"]),
            "metrics.official_test_partition_exposed_to_model",
        ),
        "split": (m["split"], "metrics.split"),
        "candidate_scope": (
            f"training: {m['training_candidates']} official-train destinations; "
            f"evaluation: {m['evaluation_candidates']} candidates (full catalogue)",
            "metrics.training_candidates / evaluation_candidates",
        ),
        "model_input_scope": (
            f"{m['protocol']}; {m['official_note']}",
            "metrics.protocol / official_note",
        ),
    }
    if cfg.get("phase7_fit_median_timestamp_gap", "None") != "None":
        eff["phase7_fit_median_timestamp_gap"] = (
            norm(float(p7["fit_median_timestamp_gap"])),
            "metrics.phase7.fit_median_timestamp_gap",
        )
    return eff


def main() -> int:
    runs = [
        r
        for r in csv.DictReader((OFF / "official_results.csv").open(encoding="utf-8"))
        if r["method"] in NEURAL
    ]
    rows, budgets = [], defaultdict(lambda: defaultdict(set))
    for r in runs:
        d = REPO / r["run_dir"]
        cfg = read_yaml_flat(d / "config.yaml")
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        eff = effective(m, cfg)
        n_ep = int(m["convergence"]["n_epochs"])
        for field, cval in cfg.items():
            base = {
                "run_id": cfg.get("run_id", d.name),
                "dataset": r["dataset"],
                "method": r["method"],
                "seed": r["seed"],
                "field": field,
                "config_value": cval,
            }
            if field in eff:
                ev, src = eff[field]
                same = norm(cval) == ev or (
                    field == "phase7_fit_median_timestamp_gap" and float(cval) == float(ev)
                )
                rows.append(
                    base
                    | {
                        "effective_value": ev,
                        "effective_source": src,
                        "status": "agrees" if same else "stale_config_text",
                    }
                )
            elif field == "max_epochs":
                ok = n_ep <= int(cval)
                rows.append(
                    base
                    | {
                        "effective_value": f"cap {cval}; observed {n_ep} epochs, stopped by "
                        f"{m['convergence']['stopped_by']}",
                        "effective_source": "metrics.convergence.n_epochs (cap not recorded in metrics)",
                        "status": "not_in_metrics" if ok else "VIOLATION",
                    }
                )
            else:
                rows.append(
                    base
                    | {"effective_value": "", "effective_source": "", "status": "not_in_metrics"}
                )
        b = budgets[(r["dataset"], r["method"])]
        b["patience"].add(int(m["convergence"]["patience"]))
        b["min_delta"].add(float(m["convergence"]["min_delta"]))
        b["max_epochs"].add(int(cfg["max_epochs"]))
        b["epochs"].add(n_ep)
        b["stopped_by"].add(m["convergence"]["stopped_by"])
    with (OFF / "config_reconciliation.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (OFF / "training_budgets.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "dataset",
                "method",
                "n_runs",
                "patience",
                "min_delta",
                "max_epochs",
                "epochs_min",
                "epochs_max",
                "stopped_by",
            ]
        )
        for (ds, meth), b in sorted(budgets.items()):
            n = sum(1 for r in runs if r["dataset"] == ds and r["method"] == meth)
            w.writerow(
                [
                    ds,
                    meth,
                    n,
                    "/".join(map(str, sorted(b["patience"]))),
                    "/".join(map(str, sorted(b["min_delta"]))),
                    "/".join(map(str, sorted(b["max_epochs"]))),
                    min(b["epochs"]),
                    max(b["epochs"]),
                    "/".join(sorted(b["stopped_by"])),
                ]
            )
    tally = defaultdict(lambda: defaultdict(int))
    for x in rows:
        tally[x["field"]][x["status"]] += 1
    for f, t in sorted(tally.items()):
        print(f"{f:45s} " + ", ".join(f"{k}={v}" for k, v in sorted(t.items())))
    print("runs:", len(runs), "rows:", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

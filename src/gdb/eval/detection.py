r"""Detection and type-identification metrics (Blueprint §7.2, "Detection").

Inputs (evaluation side only):

* ``onsets``: event index $\tau_d$ of each true drift $d$, and its true type set $Y_d$
  (a non-empty subset of $\{\alpha,\beta,\gamma,\delta\}$; $|Y_d|\ge2$ = mixed drift).
* ``window_stop``: exclusive end event index of each detector window $k$
  (window $k$ covers events $[\mathrm{stop}_{k-1},\mathrm{stop}_k)$, $\mathrm{stop}_{-1}=0$).
* ``alarms``: window index $a$ of each alarm with its flagged type set $F_a$.

**Matching.** Let $w(\tau)$ be the window that contains event $\tau$. An alarm $a$ can match
drift $d$ iff $w(\tau_d)\le a\le w(\tau_d)+\Delta_{\mathrm{tol}}$ (alarms before the onset window
never match). Drifts are processed in onset order; each takes the earliest still-unmatched
eligible alarm. Each alarm matches at most one drift.

* Precision $=\#\text{matched alarms}/\#\text{alarms}$, recall $=\#\text{detected drifts}/\#\text{drifts}$,
  $F_1=2PR/(P+R)$ (0 when $P+R=0$).
* Delay of a detected drift: $a-w(\tau_d)$ windows and $\mathrm{stop}_a-\tau_d$ events (the alarm
  is raised once window $a$ has been fully observed).
* False alarms per $10^5$ events $=10^5\cdot\#\text{unmatched alarms}/E$, $E$ = events monitored.

**Type identification.** A type set maps to a label: one type $\mapsto$ that type,
$\ge 2$ types $\mapsto$ ``mixed``, empty $\mapsto$ ``none``. For each drift, the true label is
``label(Y_d)``; the predicted label is ``label(F_a)`` of its matched alarm, or ``none`` if it was
missed. The confusion matrix has rows = true labels ($\alpha,\beta,\gamma,\delta$, mixed) and
columns = predicted labels (same + ``none``). Per-class $F_1$ uses precision over the predicted
column and recall over the true row; macro-$F_1$ averages over the true labels that occur.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

TYPES = ("alpha", "beta", "gamma", "delta")
TRUE_LABELS = (*TYPES, "mixed")
PRED_LABELS = (*TRUE_LABELS, "none")


def type_label(types: Iterable[str]) -> str:
    """``alpha``..``delta`` for a single type, ``mixed`` for 2+, ``none`` for the empty set."""
    s = frozenset(types)
    unknown = s - set(TYPES)
    if unknown:
        raise ValueError(f"unknown drift types {sorted(unknown)}")
    if not s:
        return "none"
    return next(iter(s)) if len(s) == 1 else "mixed"


@dataclass(frozen=True)
class Drift:
    onset: int
    types: frozenset[str]


@dataclass(frozen=True)
class Alarm:
    window: int
    types: frozenset[str]


def _window_of(window_stop: np.ndarray, event: int) -> int:
    k = int(np.searchsorted(window_stop, event, side="right"))
    if k >= len(window_stop):
        raise ValueError(f"event {event} lies beyond the last window")
    return k


def match_alarms(
    drifts: list[Drift], alarms: list[Alarm], window_stop: np.ndarray, tol: int
) -> list[int | None]:
    """For each drift (in the given order), index into ``alarms`` of its match or ``None``."""
    if tol < 0:
        raise ValueError("tol must be >= 0")
    window_stop = np.asarray(window_stop, dtype=np.int64)
    if np.any(np.diff(window_stop) <= 0) or (len(window_stop) and window_stop[0] <= 0):
        raise ValueError("window_stop must be strictly increasing and positive")
    for al in alarms:
        if not 0 <= al.window < len(window_stop):
            raise ValueError(f"alarm window {al.window} out of range")
    order = sorted(range(len(drifts)), key=lambda d: drifts[d].onset)
    alarm_order = sorted(range(len(alarms)), key=lambda a: alarms[a].window)
    used = [False] * len(alarms)
    out: list[int | None] = [None] * len(drifts)
    for d in order:
        w0 = _window_of(window_stop, drifts[d].onset)
        for a in alarm_order:
            if not used[a] and w0 <= alarms[a].window <= w0 + tol:
                used[a] = True
                out[d] = a
                break
    return out


def detection_metrics(
    drifts: list[Drift],
    alarms: list[Alarm],
    window_stop: np.ndarray,
    tol: int,
    n_events: int | None = None,
) -> dict:
    """Precision, recall, F1, delays, false alarms per 1e5 events, type confusion and macro-F1.

    ``n_events`` defaults to ``window_stop[-1]`` (events monitored).
    """
    window_stop = np.asarray(window_stop, dtype=np.int64)
    n_events = int(window_stop[-1]) if n_events is None else int(n_events)
    if n_events <= 0:
        raise ValueError("n_events must be positive")
    m = match_alarms(drifts, alarms, window_stop, tol)
    matched_alarms = {a for a in m if a is not None}
    n_detected = sum(a is not None for a in m)
    precision = len(matched_alarms) / len(alarms) if alarms else 0.0
    recall = n_detected / len(drifts) if drifts else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    delay_w, delay_e = [], []
    for d, a in enumerate(m):
        if a is None:
            continue
        w0 = _window_of(window_stop, drifts[d].onset)
        delay_w.append(alarms[a].window - w0)
        delay_e.append(int(window_stop[alarms[a].window]) - drifts[d].onset)
    n_false = len(alarms) - len(matched_alarms)

    conf = {t: {p: 0 for p in PRED_LABELS} for t in TRUE_LABELS}
    for d, a in enumerate(m):
        true = type_label(drifts[d].types)
        if true == "none":
            raise ValueError("a true drift needs at least one type")
        pred = "none" if a is None else type_label(alarms[a].types)
        conf[true][pred] += 1
    type_f1 = per_class_f1(conf)
    present = [t for t in TRUE_LABELS if sum(conf[t].values()) > 0]
    macro = float(np.mean([type_f1[t] for t in present])) if present else float("nan")

    return {
        "n_drifts": len(drifts),
        "n_alarms": len(alarms),
        "n_detected": n_detected,
        "n_false_alarms": n_false,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_delay_windows": float(np.mean(delay_w)) if delay_w else float("nan"),
        "mean_delay_events": float(np.mean(delay_e)) if delay_e else float("nan"),
        "false_alarms_per_1e5_events": 1e5 * n_false / n_events,
        "type_confusion": conf,
        "type_f1": type_f1,
        "type_macro_f1": macro,
        "tol_windows": tol,
        "n_events": n_events,
    }


def per_class_f1(conf: dict[str, dict[str, int]]) -> dict[str, float]:
    r"""$F_1$ per true label: $P_c=\frac{C_{cc}}{\sum_t C_{tc}}$, $R_c=\frac{C_{cc}}{\sum_p C_{cp}}$.

    Classes with no support and no predictions get NaN (excluded from the macro average).
    """
    out = {}
    for c in TRUE_LABELS:
        tp = conf[c][c]
        pred_c = sum(conf[t][c] for t in TRUE_LABELS)
        true_c = sum(conf[c].values())
        if true_c == 0 and pred_c == 0:
            out[c] = float("nan")
            continue
        p = tp / pred_c if pred_c else 0.0
        r = tp / true_c if true_c else 0.0
        out[c] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return out

#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one irregularly sampled vibration series (JSON line with
``timestamps`` and ``values``) from MAKEFUN_INPUT_DIR (default /input)
and writes one JSON line {"label": ..., "onset_time": ...} to the
matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Standard library only. Deterministic: no randomness, no wall-clock use.
"""

import json
import math
import os
import sys


LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return None
    i = q * (len(sorted_vals) - 1)
    lo = int(math.floor(i))
    hi = int(math.ceil(i))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - i) + sorted_vals[hi] * (i - lo)


def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return None
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def _rolling_median(vals, win):
    """Median filter with an odd window; edges use the available values."""
    n = len(vals)
    half = win // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(_median(vals[lo:hi]))
    return out


def classify(timestamps, values):
    n = len(timestamps)
    if n < 4:
        return "insufficient_data", None

    # ---- 1. Floor detection -------------------------------------------
    # Inactive periods log near-constant low floor readings. If the value
    # distribution is strongly bimodal (low cluster far below the median),
    # readings below the geometric mean of the low cluster and the median
    # are floor readings, not active ones.
    svals = sorted(values)
    q05 = _quantile(svals, 0.05)
    q50 = _quantile(svals, 0.50)
    floor_thr = None
    if q05 is not None and q05 > 0 and q50 is not None and q50 > 0:
        if q50 / q05 > 4.0:
            floor_thr = math.sqrt(q05 * q50)
    active = []
    for t, v in zip(timestamps, values):
        if floor_thr is not None and v <= floor_thr:
            continue
        active.append((t, v))
    if len(active) < n:
        # Re-check with the floor removed: a second, higher floor cluster
        # (e.g. a restart level) is not handled; one pass is enough here.
        pass

    # ---- 2. Rules A and B (glitches still count as active) -------------
    if len(active) < 15:
        return "insufficient_data", None
    first_t = active[0][0]
    last_t = active[-1][0]
    if last_t - first_t < 14.0:
        return "insufficient_data", None

    # ---- 3. De-glitch: isolated readings far from the local median ----
    avals = [v for _, v in active]
    sm = _rolling_median(avals, 7)
    clean = []
    for (t, v), m in zip(active, sm):
        if m > 0 and (v > 3.0 * m or v < 0.30 * m):
            continue
        clean.append((t, v))
    if len(clean) < 15:
        clean = active

    # ---- 4. Baseline and departure ------------------------------------
    # Baseline: median of the first third of clean readings.
    m = len(clean)
    base_n = max(6, m // 3)
    baseline = _median([v for _, v in clean[:base_n]])
    if baseline is None or baseline <= 0:
        return "insufficient_data", None
    # Robust noise scale from the first third.
    first_vals = [v for _, v in clean[:base_n]]
    devs = sorted(abs(v - baseline) for v in first_vals)
    mad = devs[len(devs) // 2] if devs else 0.0
    noise = max(1.4826 * mad, 0.02 * baseline)
    # Detection threshold: low enough to catch a small (+15%) step, with
    # persistence required below so noise cannot trigger it.
    thr = baseline + max(0.15 * baseline, 3.0 * noise)
    near = baseline + max(0.08 * baseline, 2.0 * noise)

    smooth = _rolling_median([v for _, v in clean], 5)
    onset_idx = None
    for i in range(base_n, m):
        if smooth[i] > thr:
            # Require the departure to persist: next 2 smoothed values
            # also above threshold (or we are at the end).
            rest = smooth[i + 1:i + 3]
            if all(x > thr for x in rest) or i >= m - 1:
                onset_idx = i
                break
    if onset_idx is None:
        return "no_change", None

    # Backtrack to the start of the departure: the last smoothed value
    # still near the baseline before the rise began. A slow rise crosses
    # the detection threshold days after it truly starts.
    start_idx = onset_idx
    while start_idx > 0 and smooth[start_idx - 1] > near:
        start_idx -= 1
    if start_idx > 0:
        onset_t = 0.5 * (clean[start_idx - 1][0] + clean[start_idx][0])
    else:
        onset_t = clean[start_idx][0]

    # ---- 5. Rule C: departure only at the very end --------------------
    tail = clean[start_idx:]
    tail_span = clean[-1][0] - clean[start_idx][0]
    # Elevated tail readings: count of clean readings above threshold.
    # Rule C triggers when the departure has only 2-5 elevated readings
    # and the tail is under 7 days.
    if len(tail) <= 5 and tail_span < 7.0:
        return "insufficient_data", None

    # ---- 6. Shape after onset -----------------------------------------
    post = [v for _, v in clean[start_idx:]]
    third = max(1, len(post) // 3)
    first_third = _median(post[:third])
    last_third = _median(post[-third:])
    peak_post = max(post)

    # Stays elevated through the end?
    if last_third > baseline + max(0.15 * baseline, 3.0 * noise):
        # Keeps rising: the last third is clearly above the first third.
        if last_third > first_third * 1.5 and last_third > first_third + max(0.25 * first_third, 4.0 * noise):
            return "sustained_rise", onset_t
        return "step_stable", onset_t
    # Returns to baseline: a genuine spike needs at least 7 elevated
    # readings, a post-onset group of at least 7 readings spanning at
    # least 14 days, and a clear peak; a brief transient that decays is
    # no change at all.
    elev = [j for j in range(start_idx, m) if smooth[j] > thr]
    post_n = m - start_idx
    post_span = clean[-1][0] - onset_t
    if len(elev) >= 7 and post_n >= 7 and post_span >= 14.0 and \
            peak_post > baseline + max(0.5 * baseline, 6.0 * noise):
        return "spike_recovery", onset_t
    return "no_change", onset_t


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()

# Vibration Trend Classification and Onset Estimation

![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)
![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/824568464-spec/vibration-trend-classification/rank.svg)
![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/824568464-spec/vibration-trend-classification/reward.svg)

Entry for [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) on make.fun.

## What it does

`main.py` reads one irregularly sampled vibration series (a JSON line
with `timestamps` and `values`) from `MAKEFUN_INPUT_DIR` (default
`/input`) and writes one JSON line `{"label": ..., "onset_time": ...}`
to the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default
`/output`).

The classifier:

1. Detects the low floor readings logged during inactive periods from
   the value distribution and excludes them from the active series.
2. Applies the insufficient-data rules (fewer than 15 active readings,
   or an active span under 14 days).
3. Removes isolated sensor glitches against a rolling median.
4. Estimates the baseline from the first third of the series, finds the
   first persistent departure above it, and backtracks to the last
   near-baseline reading to place the onset (onsets may fall in gaps).
5. Classifies the shape after onset: a level that keeps climbing is a
   sustained rise, a stable higher plateau is a step, a clear peak that
   recovers toward the baseline is a spike, and a brief transient that
   decays is no change.

It scores 8/8 on the public dev examples with the pack's own checker.
Standard library only, deterministic, no network.

## How it works

```sh
python3 main.py
```

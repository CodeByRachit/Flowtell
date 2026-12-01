#!/usr/bin/env python3
"""CUSUM threshold calibration: false alarms against detection delay (Phase 5, docs/backtest.md).

For each threshold b_cs:
  * false alarms per hour on stationary data (the `calm` scenario's flow, D = 4, constant marks);
  * on the `regime_shift` scenario (coupling 0.10 -> 0.50 at mid-horizon): the delay from the shift to
    the first alarm, and the time for the estimated coupling G(spot buy <- perp buy) to cover half the
    step.
Each is measured over several seeds. Run: python research/phase5/cusum_sweep.py [--seeds 5] [--json out.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from flowtell import Engine, EngineConfig, SignalFlags, synth

THRESHOLDS = (6.0, 8.0, 10.0, 12.0, 14.0, 17.0, 20.0, 25.0, 30.0)


def false_alarms_per_hour(b: float, seed: int, horizon_s: float) -> float:
    ds = synth.generate("calm", seed=seed, constant_marks=True, horizon_s=horizon_s)
    eng = Engine(EngineConfig.default(cusum_threshold=b))
    eng.run(ds.events)
    return eng.counters()["alarms"] / (horizon_s / 3600.0)


def shift_response(b: float, seed: int, horizon_s: float) -> tuple[float, float]:
    ds = synth.generate("regime_shift", seed=seed, constant_marks=True, horizon_s=horizon_s)
    t_shift = horizon_s / 2.0
    res = Engine(EngineConfig.default(cusum_threshold=b)).run(ds.events, state_every=50)
    t0 = ds.events["ts_local_ns"][0]
    sig_t = (res.signals["t_ns"] - t0) / 1e9
    fast = (res.signals["flags"] & SignalFlags.FAST_FORGETTING) != 0
    after = (sig_t >= t_shift) & fast
    delay = float(sig_t[after][0] - t_shift) if after.any() else float("inf")
    st = res.states
    st_t = (st["t_ns"] - t0) / 1e9
    g = st["G"][:, 2, 0]
    half = (st_t >= t_shift) & (g >= 0.30)
    lag = float(st_t[half][0] - t_shift) if half.any() else float("inf")
    return delay, lag


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--calm-hours", type=float, default=1.0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rows = []
    for b in THRESHOLDS:
        fa = [false_alarms_per_hour(b, s, args.calm_hours * 3600.0) for s in range(args.seeds)]
        resp = [shift_response(b, 100 + s, 600.0) for s in range(args.seeds)]
        delays = np.array([d for d, _ in resp])
        lags = np.array([lag for _, lag in resp])
        row = {
            "b_cs": b,
            "false_alarms_per_hour_mean": float(np.mean(fa)),
            "false_alarms_per_hour_max": float(np.max(fa)),
            "detected_within_run": int(np.isfinite(delays).sum()),
            "seeds": args.seeds,
            "detection_delay_s_median": float(np.median(delays)),
            "half_step_lag_s_median": float(np.median(lags)),
        }
        rows.append(row)
        print(json.dumps(row))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

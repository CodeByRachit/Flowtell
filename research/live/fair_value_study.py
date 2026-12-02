#!/usr/bin/env python3
"""Lead-lag fair-value quoting on real recordings (docs/live.md, "Fair-value quoting").

Every strategy runs in the event-driven simulator (latency, FIFO queue, fees) on the same events,
calibrated on the first 30% of each file and evaluated on the rest. The fair-value settings are fixed
in advance (60 s basis half-life, full weight on the lead venue); nothing is tuned on these files.
Engine strategies use the dashboard's standard risk control (symmetric impacts).

    python research/live/fair_value_study.py data/live/btcusdt-rec1.ftev data/live/solusdt-rec1.ftev \
        --json bench/results/fair-value-study.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from flowtell import backtest as bt
from flowtell.data.recorder import PERP, SPOT

from control_study import load  # same loader (ticks from the sidecar or the exchange)
from flowtell.live.sources import engine_base

STRATS = ("naive_as", "vpin_as", "online", "fv_as", "online_fv")
KEYS = ("pnl", "pnl_flattened", "max_drawdown", "pnl_per_volume_bps", "markout_200ms_bps", "markout_1000ms_bps",
        "markout_5000ms_bps", "fills", "volume", "inventory_var", "sharpe")


def halves(ev: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """The whole file and its two time halves (each calibrated on its own first 30%)."""
    t = ev["ts_local_ns"]
    mid = t[0] + (t[-1] - t[0]) // 2
    i = int(np.searchsorted(t, mid))
    return [("all", ev), ("first half", ev[:i]), ("second half", ev[i:])]


def run(path: str, notional: float, stale_s: float, maker_fee_bps: float) -> dict:
    ev, info, quote = load(path)
    base = engine_base(info["ticks"][PERP], info["ticks"][SPOT], quote_instrument=quote, stale_s=stale_s)
    b = ev[(ev["kind"] == 2) & (ev["instrument"] == quote)]
    size = notional / float(np.median(0.5 * (b["px0_e8"] + b["px1_e8"]) / 1e8))
    sim = bt.SimSettings(quote_instrument=quote, quote_size=size, q_max=10 * size, maker_fee_bps=maker_fee_bps)
    out = {"file": path, "symbol": info["symbol"], "quote": "spot" if quote == SPOT else "perp",
           "hours": round((int(ev["ts_local_ns"][-1]) - int(ev["ts_local_ns"][0])) / 3.6e12, 3),
           "order_size": size, "maker_fee_bps": maker_fee_bps, "segments": {}}
    for label, seg in halves(ev):
        t0 = time.perf_counter()
        _cal, res = bt.run_strategies(seg, base, sim, strategies=STRATS,
                                      control=bt.ControlOptions(symmetric_impact=True))
        out["segments"][label] = {r.strategy: {k: r.metrics[k] for k in KEYS} for r in res}
        print(f"{info['symbol']} {label:11s} ({time.perf_counter() - t0:.1f}s) " + "  ".join(
            f"{r.strategy}={r.metrics['pnl_flattened']:+.2f}/{r.metrics['markout_1000ms_bps']:+.2f}bp"
            for r in res), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--notional", type=float, default=500.0)
    ap.add_argument("--stale-s", type=float, default=60.0)
    ap.add_argument("--maker-fee-bps", type=float, default=0.0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    report = {"strategies": STRATS, "fair_value": {"half_life_s": bt.FAIR_VALUE_HALF_LIFE_S, "weight": 1.0},
              "files": [run(p, args.notional, args.stale_s, args.maker_fee_bps) for p in args.files]}
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2, default=float)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

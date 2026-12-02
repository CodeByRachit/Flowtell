#!/usr/bin/env python3
"""Control corrections on real data: development recordings, then a held-out day (docs/live.md, "Risk controls").

Variants (fixed before any result was seen):
  V0  Phase 5 configuration
  V1  symmetric impacts (one per venue)
  V2  V1 + control law per order (order_size = simulated order size)
  V3  V2 + gamma from the inventory limit, skew at q_max = 0.5 sigma sqrt(T_h)
  V4  V2 + skew at q_max = 1 sigma
  V5  V2 + skew at q_max = 2 sigma

Selection rule: the variant with the largest total flattened P&L of the `online` strategy over the
development files is chosen; it is then run unchanged on the held-out file(s). Every file is split
by time: calibration on the first 30%, evaluation on the rest (no look-ahead).

    python research/live/control_study.py --dev data/live/btcusdt-rec1.ftev data/live/solusdt-rec1.ftev \
        --test data/ltcusdt-2024-03-01.ftev --json bench/results/control-study.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from flowtell import backtest as bt
from flowtell.data.recorder import PERP, SPOT, RecorderConfig, fetch_tick_sizes
from flowtell.ftev import open_ftev
from flowtell.live.sources import engine_base

VARIANTS = {
    "V0": bt.ControlOptions(),
    "V1": bt.ControlOptions(symmetric_impact=True),
    "V2": bt.ControlOptions(symmetric_impact=True, order_units=True),
    "V3": bt.ControlOptions(symmetric_impact=True, order_units=True, skew_sigmas=0.5),
    "V4": bt.ControlOptions(symmetric_impact=True, order_units=True, skew_sigmas=1.0),
    "V5": bt.ControlOptions(symmetric_impact=True, order_units=True, skew_sigmas=2.0),
}
STRATS = ("naive_as", "vpin_as", "static_cross", "online")
KEYS = ("pnl", "pnl_flattened", "max_drawdown", "pnl_per_volume_bps", "markout_1000ms_bps", "fills", "volume",
        "inventory_var")


def load(path: str) -> tuple[np.ndarray, dict, int]:
    """Events, instrument ticks and the quoting instrument (spot if the file has a spot book)."""
    ev, meta = open_ftev(path)
    ev = np.ascontiguousarray(ev)
    side = meta.get("sidecar") or {}
    if side.get("instruments"):
        ticks = {i["id"]: i["tick_size_e8"] for i in side["instruments"]}
        symbol = side.get("symbol") or side["instruments"][0].get("symbol")
    else:  # a recording still in progress has no sidecar yet: read the ticks from the exchange
        symbol = path.split("/")[-1].split("-")[0].upper()
        ticks = fetch_tick_sizes(RecorderConfig(symbol=symbol))
    has_spot_book = bool(np.any((ev["kind"] == 2) & (ev["instrument"] == SPOT)))
    return ev, {"symbol": symbol, "ticks": ticks}, SPOT if has_spot_book else PERP


def run_file(path: str, notional: float, stale_s: float) -> dict:
    ev, info, quote = load(path)
    base = engine_base(info["ticks"][PERP], info["ticks"][SPOT], quote_instrument=quote, stale_s=stale_s)
    b = ev[ev["kind"] == 2]
    b = b[b["instrument"] == quote]
    mid = float(np.median(0.5 * (b["px0_e8"] + b["px1_e8"]) / 1e8))
    size = notional / mid
    sim = bt.SimSettings(quote_instrument=quote, quote_size=size, q_max=10 * size)
    out = {"file": path, "symbol": info["symbol"], "quote": "spot" if quote == SPOT else "perp", "events": int(ev.size),
           "hours": round((int(ev["ts_local_ns"][-1]) - int(ev["ts_local_ns"][0])) / 3.6e12, 3),
           "order_size": size, "variants": {}}
    for name, opt in VARIANTS.items():
        t0 = time.perf_counter()
        strats = STRATS if name == "V0" else ("static_cross", "online")
        _cal, res = bt.run_strategies(ev, base, sim, strategies=strats, control=opt)
        out["variants"][name] = {r.strategy: {k: r.metrics[k] for k in KEYS} for r in res}
        print(f"{info['symbol']} {name} {time.perf_counter() - t0:.1f}s "
              + "  ".join(f"{r.strategy}={r.metrics['pnl_flattened']:+.2f}" for r in res), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--notional", type=float, default=500.0)
    ap.add_argument("--stale-s", type=float, default=60.0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    dev = [run_file(p, args.notional, args.stale_s) for p in args.dev]
    score = {v: sum(f["variants"][v]["online"]["pnl_flattened"] for f in dev) for v in VARIANTS}
    chosen = max(score, key=score.get)
    print("development score (online, flattened P&L):", {k: round(v, 3) for k, v in score.items()}, "->", chosen)
    test = [run_file(p, args.notional, args.stale_s) for p in args.test]
    report = {"variants": {k: vars(v) for k, v in VARIANTS.items()}, "selection": "max total flattened P&L, online, dev",
              "dev_score": score, "chosen": chosen, "dev": dev, "test": test}
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2, default=float)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Five-strategy comparison across regimes and seeds (Phase 5, docs/backtest.md Section 4).

Synthetic markets use the fair-value price model (stale spot quotes after perp moves). Each run is
calibrated on its first 30% and evaluated on the rest; every strategy sees the same events and the
same execution model. Reports mean and standard deviation over seeds.

    python research/phase5/backtest_study.py --seeds 5 --json bench/results/backtest-synthetic.json
    python research/phase5/backtest_study.py --real data/ltc-2024-03-01.ftev --json bench/results/backtest-ltcusdt.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from flowtell import EngineConfig, backtest as bt, synth
from flowtell.ftev import open_ftev

SCENARIOS = {
    # name: (regime, generator kwargs)
    "calm": ("calm", {"horizon_s": 1800.0}),
    "two_sided": ("high volatility", {"horizon_s": 1800.0}),
    "lead_lag": ("high volatility", {"horizon_s": 1800.0}),
    "regime_shift": ("high volatility", {"horizon_s": 1800.0}),
    "flash_crash": ("flash crash", {"horizon_s": 600.0, "at_s": 300.0}),
}
KEYS = ("pnl", "pnl_flattened", "sharpe", "max_drawdown", "pnl_per_volume_bps", "markout_50ms_bps", "markout_200ms_bps",
        "markout_1000ms_bps", "markout_5000ms_bps", "fills_per_min", "fill_ratio", "inventory_var", "cancel_to_fill")


def sharpe_minutes(res: bt.Result) -> float:
    """Sharpe of 1-minute mark-to-market increments, annualized for a 24/7 market (sqrt(525600))."""
    pnl = res.samples["pnl"][::60]
    inc = np.diff(pnl)
    return float(np.mean(inc) / np.std(inc) * np.sqrt(525600)) if inc.size > 2 and np.std(inc) > 0 else float("nan")


def summarize(per_seed: dict[str, list[dict]]) -> dict:
    out = {}
    for name, rows in per_seed.items():
        out[name] = {k: {"mean": float(np.nanmean([r[k] for r in rows])), "sd": float(np.nanstd([r[k] for r in rows]))}
                     for k in KEYS}
    return out


def run_synthetic(seeds: int) -> dict:
    report = {}
    for scen, (regime, kw) in SCENARIOS.items():
        per_seed: dict[str, list[dict]] = {s: [] for s in bt.STRATEGIES}
        t0 = time.perf_counter()
        n_events = 0
        for seed in range(seeds):
            ds = synth.generate(scen, seed=seed, fair_value=True, **kw)
            n_events += ds.events.size
            _cal, results = bt.run_strategies(ds.events)
            for r in results:
                m = dict(r.metrics)
                m["sharpe"] = sharpe_minutes(r)
                per_seed[r.strategy].append(m)
        report[scen] = {"regime": regime, "seeds": seeds, "events_per_seed": n_events // seeds,
                        "seconds": round(time.perf_counter() - t0, 1), "strategies": summarize(per_seed)}
        print(scen, "done", report[scen]["seconds"], "s", flush=True)
    return report


def run_real(path: str, stale_s: float) -> dict:
    ev, meta = open_ftev(path)
    ev = np.ascontiguousarray(ev)
    inst = {i["id"]: i for i in meta["sidecar"]["instruments"]}
    base = EngineConfig.default(
        instruments=tuple((i, 0 if inst[i]["venue"] == "binance-usdm" else 1, inst[i]["tick_size_e8"]) for i in (0, 1)),
        quote_instrument=0, stale_ns=int(stale_s * 1e9))
    sim = bt.SimSettings(quote_instrument=0, quote_size=1.0, q_max=10.0)
    cal, results = bt.run_strategies(ev, base, sim)
    rows = {}
    for r in results:
        m = dict(r.metrics)
        m["sharpe"] = sharpe_minutes(r)
        rows[r.strategy] = m
    return {"file": path, "days": meta["sidecar"].get("days"), "symbol": meta["sidecar"].get("symbol"),
            "quote": "USD-M perpetual (no spot book in the archive)", "stale_s": stale_s,
            "calibration": {k: v for k, v in cal.to_dict().items() if k != "theta_fit"}, "strategies": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--real", default=None, help="an archive .ftev file (quotes the perpetual)")
    ap.add_argument("--stale-s", type=float, default=60.0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = run_real(args.real, args.stale_s) if args.real else run_synthetic(args.seeds)
    text = json.dumps(out, indent=2, default=float)
    if args.json:
        open(args.json, "w").write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

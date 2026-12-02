"""Comparative market-making backtest (Phase 5, docs/backtest.md).

Every strategy runs through the same event-driven simulator (`flowtell._core.simulate`, see
include/flowtell/sim/) with the same latency, fees, order size, inventory limit, Avellaneda-Stoikov
parameters and requote throttle. Only the quoting logic differs:

1. ``naive_as``        Avellaneda-Stoikov, constant variance, no flow information.
2. ``vpin_as``         Avellaneda-Stoikov with the VPIN defense (spread widening, pull above a quantile).
3. ``static_single``   Flowtell control law, offline Hawkes fit, cross-venue terms removed, frozen.
4. ``static_cross``    Flowtell control law, offline Hawkes fit with cross-venue terms, frozen.
5. ``online``          Flowtell: online non-stationary cross-venue estimation (the method of the spec).

Calibration uses only the training window (the first part of the data), so the evaluation window
carries no look-ahead information. All parameters come from that window: the variance rate, the
fill-depth decay k, per-channel impacts (a cross-impact regression), the VPIN bucket and threshold,
and the offline Hawkes fit used by the static strategies (and as the online strategy's prior).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import _core
from .config import D, EngineConfig, coord, n_params
from .engine import Engine
from .schema import MARKET_EVENT_DTYPE, EventKind, Side

STRATEGIES = ("naive_as", "vpin_as", "static_single", "static_cross", "online")
# Lead-lag fair-value strategies (docs/live.md, "Fair-value quoting"): quotes centred on the leading
# venue's mid plus a 60 s average basis instead of the quote venue's own mid.
FAIR_VALUE_STRATEGIES = ("fv_as", "online_fv")
FAIR_VALUE_HALF_LIFE_S = 60.0
MARKOUT_HORIZONS_S = (0.05, 0.2, 1.0, 5.0)


@dataclass
class SimSettings:
    """Execution model shared by all strategies."""

    quote_instrument: int = 1
    order_latency_ms: float = 2.0
    cancel_latency_ms: float = 2.0
    quote_size: float = 0.01       # asset units per order
    q_max: float = 0.10            # |inventory| limit, asset units
    maker_fee_bps: float = 0.0     # negative: rebate (none assumed by default)
    taker_fee_bps: float = 4.0     # only to flatten at the end
    queue: str = "pessimistic"     # or "proportional"
    sample_s: float = 1.0

    def to_core(self) -> dict:
        return {
            "quote_instrument": self.quote_instrument,
            "order_latency_ns": int(round(self.order_latency_ms * 1e6)),
            "cancel_latency_ns": int(round(self.cancel_latency_ms * 1e6)),
            "quote_size_e8": int(round(self.quote_size * 1e8)),
            "q_max": self.q_max,
            "maker_fee_bps": self.maker_fee_bps,
            "taker_fee_bps": self.taker_fee_bps,
            "queue": self.queue,
            "sample_ns": int(round(self.sample_s * 1e9)),
        }


@dataclass
class Calibration:
    sigma2: float                  # variance rate of the quoting mid (currency^2 / s)
    sigma_w2: float                # residual (diffusive) variance rate after the impact regression
    k: float                       # fill-depth decay (1 / currency)
    jump_benign: np.ndarray        # J^b per channel (currency per event), from the impact regression
    vpin_bucket: float             # asset units
    vpin_pull: float               # VPIN training quantile: the VPIN strategy pulls above it
    rho_crit: float                # criticality training quantile: the online strategy's kill switch
    theta_fit: np.ndarray          # offline Hawkes fit (D x P)
    tick_e8: int
    train_end_ns: int
    windows: int

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["jump_benign"] = self.jump_benign.tolist()
        d["theta_fit"] = self.theta_fit.tolist()
        return d


def split(events: np.ndarray, train_fraction: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Split by time: the first `train_fraction` of the time span trains, the rest is evaluated."""
    t = events["ts_local_ns"]
    cut = t[0] + int((t[-1] - t[0]) * train_fraction)
    i = int(np.searchsorted(t, cut, side="right"))
    return events[:i], events[i:]


def _quote_book(events: np.ndarray, inst: int) -> tuple[np.ndarray, np.ndarray]:
    """(exchange times, mids) of the quoting instrument's top of book."""
    b = events[(events["kind"] == EventKind.BOOK_TOP) & (events["instrument"] == inst)]
    return b["ts_exchange_ns"], 0.5 * (b["px0_e8"] + b["px1_e8"]) / 1e8


def _channels(events: np.ndarray, cfg: EngineConfig) -> np.ndarray:
    """Channel of each event (-1 for non-trades and unmapped trades)."""
    ch = np.full(events.size, -1, dtype=np.int64)
    side = events["flags"] & 3
    trade = events["kind"] == EventKind.TRADE
    for inst, s, c in cfg.channel_map:
        ch[trade & (events["instrument"] == inst) & (side == s)] = c
    return ch


def _vpin_series(events: np.ndarray, inst: int, bucket: float, n: int) -> np.ndarray:
    tr = events[(events["kind"] == EventKind.TRADE) & (events["instrument"] == inst)]
    buy = (tr["flags"] & 3) == Side.BUY
    qty = tr["qty0_e8"] / 1e8
    imb, cur_b, cur_s, out = [], 0.0, 0.0, []
    for q, b in zip(qty, buy):
        while q > 0:
            take = min(bucket - (cur_b + cur_s), q)
            if b:
                cur_b += take
            else:
                cur_s += take
            q -= take
            if cur_b + cur_s >= bucket * (1 - 1e-12):
                imb.append(abs(cur_b - cur_s) / bucket)
                cur_b = cur_s = 0.0
                out.append(float(np.mean(imb[-n:])))
    return np.asarray(out)


@dataclass
class ControlOptions:
    """Optional corrections to the engine strategies' control parameters (docs/live.md, "Risk controls").
    The defaults reproduce the Phase 5 configuration.

    symmetric_impact: one impact per venue (buys and sells pooled) instead of one per channel. Per-channel
        estimates on a trending window absorb the trend as a buy/sell asymmetry, which makes the
        strategy quote one side and pull the other.
    order_units: apply the control law per order (order_size = the simulated order size) instead of per
        asset unit.
    skew_sigmas: if set, gamma is chosen so that at the inventory limit the reservation price is
        shifted by this many standard deviations of the price move over T_h:
        gamma = skew_sigmas / (q_max * sigma * sqrt(T_h)).
    """

    symmetric_impact: bool = False
    order_units: bool = False
    skew_sigmas: float | None = None


def calibrate(train: np.ndarray, base: EngineConfig, sim: SimSettings, *, window_s: float = 1.0,
              vpin_buckets: int = 50, defense_quantile: float = 0.99, symmetric_impact: bool = False) -> Calibration:
    """Estimate every strategy parameter from the training window only."""
    inst = sim.quote_instrument
    tick_e8 = dict((i, t) for i, _v, t in base.instruments)[inst]
    tb, mid = _quote_book(train, inst)
    if mid.size < 10:
        raise ValueError("the training window has too few quotes on the quoting instrument")
    span_s = (tb[-1] - tb[0]) / 1e9
    # Variance rate from 1 s mid changes on a regular grid.
    grid = np.arange(tb[0], tb[-1], int(window_s * 1e9))
    m = mid[np.searchsorted(tb, grid, side="right") - 1]
    dm = np.diff(m)
    sigma2 = float(np.mean(dm**2) / window_s)
    # Cross-impact regression: mid change over a window on signed channel counts in that window.
    ch = _channels(train, base)
    te = train["ts_exchange_ns"]
    X = np.zeros((dm.size, D))
    w_idx = np.searchsorted(grid, te, side="right") - 1
    ok = (ch >= 0) & (w_idx >= 0) & (w_idx < dm.size)
    np.add.at(X, (w_idx[ok], ch[ok]), np.asarray(base.direction, float)[ch[ok]])
    if symmetric_impact:
        # One coefficient per venue on the signed net flow (buys - sells), shared by its two channels.
        venue_of = {inst: v for inst, v, _t in base.instruments}
        ch_venue = np.array([venue_of[next(i for i, _s, c in base.channel_map if c == ch_)] for ch_ in range(D)])
        venues = sorted(set(ch_venue.tolist()))
        Xv = np.stack([X[:, ch_venue == v].sum(axis=1) for v in venues], axis=1)
    # NumPy on Apple Accelerate can raise spurious floating-point warnings in matmul (finite results);
    # silence them here and check finiteness explicitly instead.
    with np.errstate(all="ignore"):
        if symmetric_impact:
            bv, *_ = np.linalg.lstsq(Xv, dm, rcond=None)
            beta = np.array([bv[venues.index(v)] for v in ch_venue])
            resid = dm - Xv @ bv
        else:
            beta, *_ = np.linalg.lstsq(X, dm, rcond=None)
            resid = dm - X @ beta
    if not (np.isfinite(beta).all() and np.isfinite(resid).all()):
        raise FloatingPointError("impact regression produced non-finite values")
    jb = np.clip(beta, 0.0, None)
    sigma_w2 = float(max(np.mean(resid**2) / window_s, 1e-12))
    # Fill-depth decay: exponential MLE of how far trades on the quoting instrument reach past the mid.
    tr = train[(train["kind"] == EventKind.TRADE) & (train["instrument"] == inst)]
    m_at = mid[np.clip(np.searchsorted(tb, tr["ts_exchange_ns"], side="left") - 1, 0, None)]
    reach = np.abs(tr["px0_e8"] / 1e8 - m_at)
    k = float(1.0 / max(np.mean(reach), tick_e8 / 1e8))
    # VPIN: buckets of about 5 s of volume; pull at a training quantile.
    vol = float(np.sum(tr["qty0_e8"]) / 1e8)
    bucket = max(vol / max(span_s / 5.0, 1.0), 1e-8)
    series = _vpin_series(train, inst, bucket, vpin_buckets)
    pull = float(np.quantile(series, defense_quantile)) if series.size else 1.0
    # Offline Hawkes fit: the estimator with very slow forgetting (close to the batch estimate on the
    # whole training window) and no change detection.
    fit_cfg = base.replace(half_life_slow_s=1e7, half_life_fast_s=1e7, cusum_enabled=False)
    eng = Engine(fit_cfg)
    eng.run(np.ascontiguousarray(train))
    theta_fit = np.asarray(eng.state()["theta_hat"])
    # Kill-switch threshold: the same training quantile rule as the VPIN pull. The criticality index
    # is an upper bound computed from the unconstrained estimate with negative weights clamped to
    # zero, so it is biased upward by estimation noise; a fixed cut at 1.0 fires constantly on bursty
    # data (Phase 5 finding, docs/backtest.md). The static strategies' index is constant.
    online_cfg = base.replace(theta0=theta_fit, omega=None, warmup_events=0.0)
    crit = Engine(online_cfg).run(np.ascontiguousarray(train)).signals["criticality"]
    rho_crit = float(max(np.quantile(crit, defense_quantile), 1.0))
    return Calibration(sigma2, sigma_w2, k, jb, bucket, pull, rho_crit, theta_fit, int(tick_e8),
                       int(train["ts_local_ns"][-1]), int(dm.size))


def _as_params(base: EngineConfig, cal: Calibration, sim: SimSettings) -> dict:
    return {"quote_instrument": sim.quote_instrument, "tick_e8": cal.tick_e8, "gamma": base.gamma, "k": cal.k,
            "horizon_s": base.horizon_inv_s, "sigma2": cal.sigma2, "q_max": sim.q_max, "delta_max": base.delta_max,
            "requote_s": base.requote_s}


def _engine_config(base: EngineConfig, cal: Calibration, sim: SimSettings, *, online: bool,
                   cross_venue: bool, control: ControlOptions | None = None) -> EngineConfig:
    control = control or ControlOptions()
    jb = cal.jump_benign.copy()
    theta = cal.theta_fit.copy()
    if not cross_venue:
        # No cross-venue contagion: remove perp <-> spot excitation and the other venue's impact.
        q_n = len(base.orders)
        quote_channels = [c for inst, _s, c in base.channel_map if inst == sim.quote_instrument]
        other = [c for c in range(D) if c not in quote_channels]
        for i in range(D):
            for j in range(D):
                if (i in quote_channels) != (j in quote_channels):
                    for q in range(q_n):
                        theta[i, coord(base.shape, j, q)] = 0.0
        jb[other] = 0.0
    buy = next(c for inst, s, c in base.channel_map if inst == sim.quote_instrument and s == Side.BUY)
    sell = next(c for inst, s, c in base.channel_map if inst == sim.quote_instrument and s == Side.SELL)
    jb_floor = np.maximum(jb, 1e-9)
    extra: dict = {}
    if control.order_units:
        extra["order_size"] = sim.quote_size
    if control.skew_sigmas is not None:
        extra["gamma"] = control.skew_sigmas / (sim.q_max * math.sqrt(cal.sigma2 * base.horizon_inv_s))
    return base.replace(**extra,
        theta0=theta, omega=None, online_estimation=online, k=cal.k, sigma_w2=cal.sigma_w2, q_max=sim.q_max,
        jump_benign=tuple(jb), jump_informed=tuple(base_ratio(base) * jb_floor),
        impact=tuple(jb_floor if cross_venue else np.where(jb > 0, jb, 0.0)), quote_instrument=sim.quote_instrument,
        buy_channel=buy, sell_channel=sell, warmup_events=0.0, rho_crit=cal.rho_crit)


def base_ratio(base: EngineConfig) -> float:
    """J^I / J^b: informed impact relative to benign impact (from the base configuration)."""
    return float(base.jump_informed[0] / base.jump_benign[0]) if base.jump_benign[0] > 0 else 3.0


def strategy_spec(name: str, base: EngineConfig, cal: Calibration, sim: SimSettings,
                  control: ControlOptions | None = None) -> dict:
    if name == "naive_as":
        return {"type": "naive_as", "as": _as_params(base, cal, sim)}
    lead = next(i for i, _v, _t in base.instruments if i != sim.quote_instrument)
    fair = {"lead_instrument": lead, "half_life_s": FAIR_VALUE_HALF_LIFE_S, "weight": 1.0}
    if name == "fv_as":
        return {"type": "fv_as", "as": _as_params(base, cal, sim), "fair_value": fair}
    if name == "online_fv":
        cfg = _engine_config(base, cal, sim, online=True, cross_venue=True, control=control)
        return {"type": "engine", "config": cfg.to_entries(), "estimator": "cholesky", "fair_value": fair}
    if name == "vpin_as":
        return {"type": "vpin_as", "as": _as_params(base, cal, sim),
                "vpin": {"bucket_volume": cal.vpin_bucket, "buckets": 50, "widen": 2.0, "pull_threshold": cal.vpin_pull}}
    if name == "static_single":
        cfg = _engine_config(base, cal, sim, online=False, cross_venue=False, control=control)
    elif name == "static_cross":
        cfg = _engine_config(base, cal, sim, online=False, cross_venue=True, control=control)
    elif name == "online":
        cfg = _engine_config(base, cal, sim, online=True, cross_venue=True, control=control)
    else:
        raise ValueError(f"unknown strategy {name!r}; expected one of {STRATEGIES + FAIR_VALUE_STRATEGIES}")
    return {"type": "engine", "config": cfg.to_entries(), "estimator": "cholesky"}


@dataclass
class Result:
    strategy: str
    fills: dict
    samples: dict
    stats: dict
    metrics: dict = field(default_factory=dict)


def simulate(events: np.ndarray, spec: dict, sim: SimSettings) -> dict:
    return _core.simulate(np.ascontiguousarray(events), spec, sim.to_core())


def metrics(res: dict, events: np.ndarray, sim: SimSettings) -> dict:
    """Evaluation metrics (definitions in docs/backtest.md Section 3)."""
    f, s, st = res["fills"], res["samples"], res["stats"]
    tb, mid = _quote_book(events, sim.quote_instrument)
    n_fills = int(f["qty_e8"].size)
    pnl = s["pnl"]
    dur_s = (s["t_local_ns"][-1] - s["t_local_ns"][0]) / 1e9 if s["pnl"].size > 1 else 0.0
    out = {
        "pnl": float(st["pnl"]),
        "pnl_flattened": float(st["pnl_flattened"]),
        "fills": n_fills,
        "volume": float(st["volume"]),
        "pnl_per_volume_bps": float(st["pnl"] / st["notional"] * 1e4) if st["notional"] > 0 else float("nan"),
        "max_drawdown": float(np.max(np.maximum.accumulate(pnl) - pnl)) if pnl.size else 0.0,
        "fills_per_min": n_fills / (dur_s / 60.0) if dur_s > 0 else float("nan"),
        "fill_ratio": n_fills / st["orders"] if st["orders"] else float("nan"),
        "cancel_to_fill": st["cancels"] / n_fills if n_fills else float("inf"),
        "inventory_var": float(np.var(s["inventory"])) if s["inventory"].size else 0.0,
        "cancel_race_fills": int(st["cancel_race_fills"]),
        "rejects": int(st["rejects"]),
    }
    # Sharpe of 1 s mark-to-market increments, annualized for a 24/7 market.
    inc = np.diff(pnl)
    out["sharpe"] = float(np.mean(inc) / np.std(inc) * math.sqrt(365 * 86400)) if inc.size > 1 and np.std(inc) > 0 else 0.0
    # Markouts: side * (mid(t + h) - fill price), in bps of price; positive = the fill made money.
    for h in MARKOUT_HORIZONS_S:
        if n_fills == 0:
            out[f"markout_{int(h * 1000)}ms_bps"] = float("nan")
            continue
        t = f["t_exchange_ns"] + int(h * 1e9)
        j = np.clip(np.searchsorted(tb, t, side="right") - 1, 0, None)
        px = f["px_e8"] / 1e8
        mo = f["side"] * (mid[j] - px) / px * 1e4
        w = f["qty_e8"] / 1e8
        out[f"markout_{int(h * 1000)}ms_bps"] = float(np.sum(mo * w) / np.sum(w))
    return out


def run_strategies(events: np.ndarray, base: EngineConfig | None = None, sim: SimSettings | None = None,
                   strategies: tuple[str, ...] = STRATEGIES, train_fraction: float = 0.3,
                   control: ControlOptions | None = None) -> tuple[Calibration, list[Result]]:
    """Calibrate on the training window, then run every strategy on the evaluation window."""
    base = base or EngineConfig.default()
    sim = sim or SimSettings()
    control = control or ControlOptions()
    train, test = split(events, train_fraction)
    cal = calibrate(train, base, sim, symmetric_impact=control.symmetric_impact)
    results = []
    for name in strategies:
        spec = strategy_spec(name, base, cal, sim, control)
        res = simulate(test, spec, sim)
        results.append(Result(name, res["fills"], res["samples"], res["stats"], metrics(res, test, sim)))
    return cal, results


def main(argv: list[str] | None = None) -> int:
    from . import synth

    ap = argparse.ArgumentParser(prog="flowtell-backtest", description="Run the five-strategy comparison.")
    ap.add_argument("--scenario", choices=sorted(synth.SCENARIOS), default=None)
    ap.add_argument("--events", default=None, help="a .ftev file instead of a synthetic scenario")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    if args.events:
        from .ftev import open_ftev

        events, _ = open_ftev(args.events)
        events = np.ascontiguousarray(events)
    else:
        ds = synth.generate(args.scenario or "lead_lag", seed=args.seed, fair_value=True)
        events = ds.events
    cal, results = run_strategies(events)
    rows = {r.strategy: r.metrics for r in results}
    print(json.dumps({"calibration": {k: v for k, v in cal.to_dict().items() if k != "theta_fit"}, "results": rows},
                     indent=2, default=float))
    if args.json:
        Path(args.json).write_text(json.dumps({"calibration": cal.to_dict(), "results": rows}, indent=2, default=float))
    return 0


__all__ = ["STRATEGIES", "SimSettings", "Calibration", "Result", "split", "calibrate", "strategy_spec", "simulate",
           "metrics", "run_strategies", "MARKOUT_HORIZONS_S", "n_params", "MARKET_EVENT_DTYPE"]

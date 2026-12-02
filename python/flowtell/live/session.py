"""A live engine session: events in, dashboard snapshots out (docs/live.md).

The session has two phases:

* **calibrating**: events are buffered for `calib_s` seconds of market time while a provisional
  engine (default parameters) shows flow intensities and toxicity. Quotes are not shown, because
  the control parameters are not calibrated yet.
* **live**: the buffered window is calibrated with the Phase 5 code (`flowtell.backtest.calibrate`,
  the same rules as the backtest), the `online` strategy's engine is built from it and warmed up
  on the buffer, and from then on every event is processed as it arrives.

In the live phase the session also paper-trades the engine's quotes. A resting quote is filled only
when a trade on the quoting instrument prints strictly through its price (a trade at the quote price
is assumed to hit the queue ahead of us), at the quote price, one order size per trade, within the
inventory limit. Fills feed the inventory back into the engine. There is no latency, fee or partial
fill model: this is a monitor, not the backtest (docs/backtest.md has the full execution model).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..backtest import ControlOptions, SimSettings, _engine_config, calibrate
from ..config import D, EngineConfig
from ..engine import Engine
from ..schema import MARKET_EVENT_DTYPE, EventKind, Side, SignalFlags, StatusCode

PERP, SPOT = 0, 1
CHANNELS = ("perp buy", "perp sell", "spot buy", "spot sell")
FLAG_NAMES = {
    "warming_up": SignalFlags.WARMING_UP,
    "ask_pulled": SignalFlags.ASK_PULLED,
    "bid_pulled": SignalFlags.BID_PULLED,
    "kill_switch": SignalFlags.KILL_SWITCH,
    "fast_forgetting": SignalFlags.FAST_FORGETTING,
    "projection": SignalFlags.PROJECTION_ACTIVE,
    "no_quote_book": SignalFlags.NO_QUOTE_BOOK,
    "stale": SignalFlags.STALE_PARAMETERS,
}


def _num(x: float, nd: int = 10) -> float | None:
    """JSON-safe float: NaN and infinities become null."""
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


@dataclass
class SessionSettings:
    calib_s: float = 120.0          # market seconds buffered before calibrating
    quote_instrument: int = SPOT
    quote_notional: float = 500.0   # order size in quote currency (converted at calibration)
    max_orders: float = 10.0        # inventory limit, in order sizes
    tape: int = 40                  # trades kept for the tape
    # Risk controls (docs/live.md, "Risk controls"). Symmetric impacts stop a trend in the calibration window
    # from turning into one-sided quoting; "strong" inventory control sets gamma so the quotes lean a
    # full sigma at the inventory limit (less inventory risk, measured lower P&L).
    symmetric_impact: bool = True
    inventory_control: str = "standard"  # or "strong"

    def control(self) -> ControlOptions:
        if self.inventory_control == "strong":
            return ControlOptions(symmetric_impact=self.symmetric_impact, order_units=True, skew_sigmas=1.0)
        return ControlOptions(symmetric_impact=self.symmetric_impact)


@dataclass
class Paper:
    size: float = 0.0
    q_max: float = 0.0
    inventory: float = 0.0
    cash: float = 0.0
    fills: int = 0
    volume: float = 0.0
    recent: list = field(default_factory=list)

    def pnl(self, mid: float) -> float:
        return self.cash + self.inventory * mid if math.isfinite(mid) else float("nan")


class LiveSession:
    """Runs the engine on an event stream and summarises it for the dashboard."""

    def __init__(self, base: EngineConfig, settings: SessionSettings | None = None, *, label: str = ""):
        self.base = base
        self.s = settings or SessionSettings()
        self.label = label
        self.phase = "calibrating"
        self.message = ""
        self.engine = Engine(base)
        self.calibration: dict | None = None
        self._buffer: list[np.ndarray] = []
        self._calib_due_ns: int | None = None
        self._t_first: int | None = None
        self.t_ns = 0
        self.mid = {PERP: float("nan"), SPOT: float("nan")}
        self.book = {PERP: (float("nan"), float("nan")), SPOT: (float("nan"), float("nan"))}
        self.sig: np.void | None = None
        self.bid = 0
        self.ask = 0
        self.paper = Paper()
        self.tape: deque = deque(maxlen=self.s.tape)
        self.new_trades: list = []
        self.events = 0
        self.feed_status: deque = deque(maxlen=20)

    # ----------------------------------------------------------------------------------------------
    # Event processing

    def on_events(self, recs: np.ndarray) -> None:
        recs = np.ascontiguousarray(np.asarray(recs, dtype=MARKET_EVENT_DTYPE).reshape(-1))
        if recs.size == 0:
            return
        if self.phase == "calibrating":
            self._buffer.append(recs.copy())
        for r in recs:
            self._one(r)
        if self.phase == "calibrating" and self._calib_due_ns is not None and self.t_ns >= self._calib_due_ns:
            self._calibrate()

    def _one(self, r: np.void) -> None:
        self.events += 1
        t = int(r["ts_local_ns"])
        self.t_ns = max(self.t_ns, t)
        if self._t_first is None:
            self._t_first = t
            self._calib_due_ns = t + int(self.s.calib_s * 1e9)
        kind, inst = int(r["kind"]), int(r["instrument"])
        if kind == EventKind.BOOK_TOP and inst in self.book:
            b, a = r["px0_e8"] / 1e8, r["px1_e8"] / 1e8
            self.book[inst] = (float(b), float(a))
            self.mid[inst] = 0.5 * float(b + a)
        elif kind == EventKind.TRADE and inst in self.book:
            side = int(r["flags"]) & 3
            px, qty = float(r["px0_e8"] / 1e8), float(r["qty0_e8"] / 1e8)
            trade = {"t": t // 1_000_000, "venue": "perp" if inst == PERP else "spot",
                     "side": "buy" if side == Side.BUY else "sell", "px": px, "qty": qty}
            self.tape.appendleft(trade)
            self.new_trades.append(trade)
            if self.phase == "live" and inst == self.s.quote_instrument:
                self._paper_fill(side, int(r["px0_e8"]), t)
        elif kind == EventKind.STATUS:
            code = int(r["count"])
            name = StatusCode(code).name if code in StatusCode._value2member_map_ else "OTHER"
            self.feed_status.appendleft({"t": t // 1_000_000, "venue": "perp" if inst == PERP else "spot",
                                         "status": name})
        self.sig = self.engine.step(r)
        self.bid = int(self.sig["bid_px_e8"])
        self.ask = int(self.sig["ask_px_e8"])

    def _paper_fill(self, aggressor: int, px_e8: int, t: int) -> None:
        p = self.paper
        if aggressor == Side.SELL and self.bid > 0 and px_e8 < self.bid and p.inventory + p.size <= p.q_max + 1e-12:
            self._fill(+1, self.bid, t)
        elif aggressor == Side.BUY and self.ask > 0 and px_e8 > self.ask and p.inventory - p.size >= -p.q_max - 1e-12:
            self._fill(-1, self.ask, t)

    def _fill(self, sign: int, px_e8: int, t: int) -> None:
        p = self.paper
        px = px_e8 / 1e8
        p.inventory += sign * p.size
        p.cash -= sign * p.size * px
        p.fills += 1
        p.volume += p.size
        p.recent.append({"t": t // 1_000_000, "side": "buy" if sign > 0 else "sell", "px": px, "qty": p.size})
        self.engine.set_inventory(p.inventory)

    # ----------------------------------------------------------------------------------------------
    # Calibration (the Phase 5 rules, on the buffered window only)

    def _calibrate(self) -> None:
        train = np.concatenate(self._buffer)
        q = self.s.quote_instrument
        mid = self.mid[q]
        try:
            if not math.isfinite(mid) or mid <= 0:
                raise ValueError("no top of book on the quoting instrument yet")
            size = self.s.quote_notional / mid
            sim = SimSettings(quote_instrument=q, quote_size=size, q_max=self.s.max_orders * size)
            opt = self.s.control()
            cal = calibrate(train, self.base, sim, symmetric_impact=opt.symmetric_impact)
            cfg = _engine_config(self.base, cal, sim, online=True, cross_venue=True, control=opt)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            self._calib_due_ns = self.t_ns + int(0.5 * self.s.calib_s * 1e9)
            self.message = f"calibration postponed: {exc}"
            return
        eng = Engine(cfg)
        eng.run(train)  # warm the calibrated engine on the buffered window
        self.engine = eng
        self._buffer = []
        self.paper = Paper(size=size, q_max=sim.q_max)
        self.phase = "live"
        self.message = ""
        self.calibration = {
            "window_s": _num((train["ts_local_ns"][-1] - train["ts_local_ns"][0]) / 1e9, 1),
            "events": int(train.size),
            "sigma2": _num(cal.sigma2), "k": _num(cal.k), "rho_crit": _num(cal.rho_crit, 4),
            "jump_benign": [_num(x) for x in cal.jump_benign],
            "order_size": _num(size), "q_max": _num(sim.q_max),
            "inventory_control": self.s.inventory_control, "gamma": _num(cfg.gamma),
        }

    # ----------------------------------------------------------------------------------------------
    # Snapshots

    def progress(self) -> float:
        if self.phase != "calibrating" or self._t_first is None or self._calib_due_ns is None:
            return 1.0 if self.phase == "live" else 0.0
        span = self._calib_due_ns - self._t_first
        return max(0.0, min(1.0, (self.t_ns - self._t_first) / span)) if span > 0 else 1.0

    def snapshot(self, *, model: bool = False) -> dict:
        """Current state for the dashboard; `model` adds the branching matrix and diagnostics."""
        sig = self.sig
        q = self.s.quote_instrument
        flags = int(sig["flags"]) if sig is not None else 0
        live = self.phase == "live"
        point = {
            "t": self.t_ns // 1_000_000,
            "perp": _num(self.mid[PERP]), "spot": _num(self.mid[SPOT]),
            "bid": _num(self.bid / 1e8) if live and self.bid > 0 else None,
            "ask": _num(self.ask / 1e8) if live and self.ask > 0 else None,
            "tau_buy": _num(sig["tau_buy"]) if sig is not None else None,
            "tau_sell": _num(sig["tau_sell"]) if sig is not None else None,
            "lam": [_num(x, 4) for x in sig["lambda"]] if sig is not None else [None] * D,
            "crit": _num(sig["criticality"], 4) if sig is not None else None,
            "inv": _num(self.paper.inventory) if live else None,
            "pnl": _num(self.paper.pnl(self.mid[q]), 6) if live else None,
        }
        out = {
            "type": "tick",
            "label": self.label,
            "phase": self.phase,
            "progress": round(self.progress(), 4),
            "message": self.message,
            "events": self.events,
            "point": point,
            "book": {"perp": [_num(x) for x in self.book[PERP]], "spot": [_num(x) for x in self.book[SPOT]]},
            "quote_venue": "perp" if q == PERP else "spot",
            "flags": {k: bool(flags & v) for k, v in FLAG_NAMES.items()},
            "trades": self.new_trades[-60:],
            "fills": self.paper.recent[-60:],
            "paper": {"inventory": point["inv"], "pnl": point["pnl"], "fills": self.paper.fills,
                      "volume": _num(self.paper.volume), "order_size": _num(self.paper.size),
                      "q_max": _num(self.paper.q_max)} if live else None,
            "calibration": self.calibration,
            "feed": list(self.feed_status)[:5],
        }
        self.new_trades = []
        self.paper.recent = []
        if model:
            st = self.engine.state()
            c = self.engine.counters()
            out["model"] = {
                "G": [[_num(x, 4) for x in row] for row in np.asarray(st["G"])],
                "lambda_inf": [_num(x, 4) for x in st["lambda_inf"]],
                "criticality": _num(st["criticality"], 4),
                "n_eff": _num(st["n_eff"], 1),
                "fast_forgetting": bool(st["fast_forgetting"]),
                "channels": list(CHANNELS),
            }
            out["counters"] = {k: c[k] for k in ("inputs", "trades", "books", "model_steps", "alarms",
                                                 "projections", "kill_switch_trips", "ask_pull_cycles",
                                                 "bid_pull_cycles", "ooo_clamped", "ooo_rejected")}
        return out

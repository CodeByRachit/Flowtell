"""Event sources for the live dashboard: the Binance feed, and a real-time replay for demos.

Both deliver MARKET_EVENT_DTYPE records to a callback, in arrival order, until stopped.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

import numpy as np

from ..config import VENUE_PERP, VENUE_SPOT, EngineConfig
from ..data.recorder import PERP, SPOT, Recorder, RecorderConfig, fetch_tick_sizes
from ..ftev import open_ftev
from ..schema import MARKET_EVENT_DTYPE

Emit = Callable[[np.ndarray], None]
Log = Callable[[str], None]


def engine_base(tick_perp_e8: int, tick_spot_e8: int, *, quote_instrument: int = SPOT,
                stale_s: float = 10.0) -> EngineConfig:
    """Engine configuration for a two-venue market with the given tick sizes."""
    return EngineConfig.default(instruments=((PERP, VENUE_PERP, int(tick_perp_e8)), (SPOT, VENUE_SPOT, int(tick_spot_e8))),
                                quote_instrument=quote_instrument, stale_ns=int(stale_s * 1e9))


class ReplaySource:
    """Replays recorded or synthetic events in real time (times `speed`), shifted to the current clock."""

    def __init__(self, events: np.ndarray, *, speed: float = 1.0, batch_s: float = 0.02):
        if events.dtype != MARKET_EVENT_DTYPE or events.size == 0:
            raise ValueError("events must be a non-empty MARKET_EVENT_DTYPE array")
        self.events = np.ascontiguousarray(events).copy()
        self.speed = float(speed)
        self.batch_s = batch_s
        shift = time.time_ns() - int(self.events["ts_local_ns"][0])
        self.events["ts_local_ns"] += shift
        self.events["ts_exchange_ns"] += shift
        self.finished = False

    async def run(self, emit: Emit, stop: asyncio.Event, log: Log = print) -> None:
        t = self.events["ts_local_ns"]
        t0 = int(t[0])
        wall0 = time.monotonic()
        i, n = 0, self.events.size
        while i < n and not stop.is_set():
            due = t0 + int((time.monotonic() - wall0) * self.speed * 1e9)
            j = int(np.searchsorted(t, due, side="right"))
            if j > i:
                emit(self.events[i:j])
                i = j
            try:
                await asyncio.wait_for(stop.wait(), self.batch_s)
            except asyncio.TimeoutError:
                pass
        self.finished = i >= n
        if self.finished:
            log("replay finished")

    @classmethod
    def from_file(cls, path: str, **kw: Any) -> tuple[ReplaySource, EngineConfig, dict]:
        ev, meta = open_ftev(path)
        inst = {i["id"]: i for i in meta["sidecar"]["instruments"]}
        base = engine_base(inst[PERP]["tick_size_e8"], inst[SPOT]["tick_size_e8"])
        return cls(np.asarray(ev), **kw), base, meta.get("sidecar", {})


class _FeedRecorder(Recorder):
    """The recorder's connection handling (reconnects, silence watchdog, normalisation), writing to a
    callback instead of a file."""

    def __init__(self, cfg: RecorderConfig, emit: Emit, **kw: Any):
        super().__init__(cfg, **kw)
        self._emit = emit

    def _write(self, recs: list[np.ndarray]) -> None:
        if recs:
            self._emit(np.concatenate(recs))


class BinanceSource:
    """Live Binance Spot + USD-M perpetual trades and top of book for one symbol."""

    def __init__(self, symbol: str, *, connect: Any = None, tick_size_e8: dict[int, int] | None = None):
        self.cfg = RecorderConfig(symbol=symbol.upper(), tick_size_e8=tick_size_e8)
        self.connect = connect

    def ticks(self) -> dict[int, int]:
        return self.cfg.tick_size_e8 or fetch_tick_sizes(self.cfg)

    async def run(self, emit: Emit, stop: asyncio.Event, log: Log = print) -> None:
        rec = _FeedRecorder(self.cfg, emit, connect=self.connect, log=log)
        rec._stop = stop
        tasks = [asyncio.ensure_future(rec._run_stream(s)) for s in self.cfg.streams()]
        try:
            await stop.wait()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            emit_rest = rec.norm.flush()
            if emit_rest:
                emit(np.concatenate(emit_rest))

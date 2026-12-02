"""`flowtell-live`: a local web dashboard for the engine on a live or replayed feed (docs/live.md).

One port serves the page (GET /) and a WebSocket (/ws). The browser sends commands
({"cmd": "start", ...}, {"cmd": "stop"}); the server runs one session at a time and broadcasts a
snapshot to every connected page about ten times a second.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import webbrowser
from http import HTTPStatus
from pathlib import Path
from typing import Any

from .. import __version__
from ..data.recorder import PERP, SPOT
from .session import LiveSession, SessionSettings
from .sources import BinanceSource, ReplaySource, engine_base

STATIC = Path(__file__).resolve().parent / "static"
DEMO_SCENARIOS = ("lead_lag", "regime_shift", "two_sided", "calm", "flash_crash")


def _clamp(x: Any, lo: float, hi: float, default: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return min(max(v, lo), hi) if v == v else default


class LiveServer:
    def __init__(self, *, tick_rate_hz: float = 10.0, connect: Any = None, tick_size_e8: dict[int, int] | None = None):
        self.clients: set = set()
        self.session: LiveSession | None = None
        self.tick_s = 1.0 / tick_rate_hz
        self._stop: asyncio.Event | None = None
        self._task: asyncio.Task | None = None
        self._connect = connect          # injected WebSocket connector for tests (no Binance)
        self._ticks = tick_size_e8       # injected tick sizes for tests
        self.state = "idle"
        self.error = ""
        self.log: list[str] = []
        self._ev_count = 0
        self._ev_t = time.monotonic()
        self.rate = 0.0

    # -- commands -----------------------------------------------------------------------------------
    async def start(self, cmd: dict) -> None:
        await self.stop()
        source = cmd.get("source", "demo")
        settings = SessionSettings(
            calib_s=_clamp(cmd.get("calib_s"), 20.0, 1800.0, 120.0),
            quote_instrument=PERP if cmd.get("quote") == "perp" else SPOT,
            quote_notional=_clamp(cmd.get("notional"), 1.0, 1e7, 500.0),
            max_orders=_clamp(cmd.get("max_orders"), 1.0, 100.0, 10.0),
            inventory_control="strong" if cmd.get("risk") == "strong" else "standard",
        )
        self.error = ""
        self.log = []
        try:
            if source == "binance":
                symbol = str(cmd.get("symbol", "BTCUSDT")).upper().strip()
                if not symbol.isalnum():
                    raise ValueError("symbol must be letters and digits, e.g. BTCUSDT")
                src: Any = BinanceSource(symbol, connect=self._connect, tick_size_e8=self._ticks)
                self.state = "connecting"
                await self.broadcast({"type": "status", "state": self.state, "error": ""})
                ticks = await asyncio.get_running_loop().run_in_executor(None, src.ticks)
                base = engine_base(ticks[PERP], ticks[SPOT], quote_instrument=settings.quote_instrument)
                label = f"Binance {symbol} (USD-M perpetual + spot)"
            else:
                from .. import synth

                scenario = cmd.get("scenario", "lead_lag")
                if scenario not in DEMO_SCENARIOS:
                    raise ValueError(f"scenario must be one of {DEMO_SCENARIOS}")
                seed = int(_clamp(cmd.get("seed"), 0, 1e6, int(time.time()) % 1000))
                kw = {"horizon_s": 600.0, "at_s": 300.0} if scenario == "flash_crash" else {"horizon_s": 1800.0}
                ds = synth.generate(scenario, seed=seed, fair_value=True, **kw)
                src = ReplaySource(ds.events, speed=_clamp(cmd.get("speed"), 0.1, 50.0, 5.0))
                base = engine_base(*ds.options["tick_e8"], quote_instrument=settings.quote_instrument)
                label = f"Demo: synthetic {scenario} (seed {seed}, {src.speed:g}x speed)"
        except Exception as exc:  # bad input, no network, unknown symbol
            self.state = "idle"
            self.error = f"{type(exc).__name__}: {exc}"
            await self.broadcast({"type": "status", "state": self.state, "error": self.error})
            return
        self.session = LiveSession(base, settings, label=label)
        self._stop = asyncio.Event()
        self.state = "running"
        self._task = asyncio.ensure_future(self._run(src, self.session, self._stop))
        await self.broadcast({"type": "status", "state": self.state, "error": "", "label": label})

    async def _run(self, src: Any, session: LiveSession, stop: asyncio.Event) -> None:
        def emit(recs: Any) -> None:
            self._ev_count += int(recs.size)
            session.on_events(recs)

        def log(msg: str) -> None:
            self.log = ([time.strftime("%H:%M:%S ") + msg] + self.log)[:8]

        try:
            await src.run(emit, stop, log)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        if not stop.is_set():
            self.state = "finished" if not self.error else "idle"
            await self.broadcast({"type": "status", "state": self.state, "error": self.error})

    async def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, 5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()
        self._task = None
        self._stop = None
        if self.state in ("running", "connecting"):
            self.state = "stopped"
            await self.broadcast({"type": "status", "state": self.state, "error": self.error})

    # -- broadcasting -------------------------------------------------------------------------------
    async def broadcast(self, msg: dict) -> None:
        if not self.clients:
            return
        text = json.dumps(msg, allow_nan=False)
        await asyncio.gather(*(self._send(ws, text) for ws in list(self.clients)), return_exceptions=True)

    async def _send(self, ws: Any, text: str) -> None:
        try:
            await ws.send(text)
        except Exception:
            self.clients.discard(ws)

    async def ticker(self) -> None:
        n = 0
        while True:
            await asyncio.sleep(self.tick_s)
            n += 1
            now = time.monotonic()
            if now - self._ev_t >= 1.0:
                self.rate = self._ev_count / (now - self._ev_t)
                self._ev_count, self._ev_t = 0, now
            if self.session is not None and self.session.events > 0 and self.state in ("running", "finished"):
                snap = self.session.snapshot(model=n % max(1, round(1.0 / self.tick_s)) == 0)
                snap["state"] = self.state
                snap["rate"] = round(self.rate, 1)
                snap["log"] = self.log
                await self.broadcast(snap)

    # -- connections --------------------------------------------------------------------------------
    def hello(self) -> dict:
        return {"type": "hello", "version": __version__, "state": self.state, "error": self.error,
                "label": self.session.label if self.session else "", "scenarios": list(DEMO_SCENARIOS)}

    async def handler(self, ws: Any) -> None:
        self.clients.add(ws)
        try:
            await ws.send(json.dumps(self.hello()))
            async for raw in ws:
                try:
                    cmd = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                if not isinstance(cmd, dict):
                    continue
                if cmd.get("cmd") == "start":
                    await self.start(cmd)
                elif cmd.get("cmd") == "stop":
                    await self.stop()
        except Exception:
            pass
        finally:
            self.clients.discard(ws)

    def process_request(self, connection: Any, request: Any) -> Any:
        path = request.path.split("?", 1)[0]
        if path == "/ws":
            return None
        if path in ("/", "/index.html"):
            from websockets.datastructures import Headers
            from websockets.http11 import Response

            body = (STATIC / "index.html").read_bytes()
            headers = Headers([("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(body))),
                               ("Cache-Control", "no-store"), ("Connection", "close")])
            return Response(HTTPStatus.OK.value, HTTPStatus.OK.phrase, headers, body)
        return connection.respond(HTTPStatus.NOT_FOUND, "not found\n")


async def serve(host: str, port: int, *, ready: Any = None, server: LiveServer | None = None,
                autostart: dict | None = None) -> None:
    from websockets.asyncio.server import serve as ws_serve  # optional dependency: pip install "flowtell[live]"

    live = server or LiveServer()
    async with ws_serve(live.handler, host, port, process_request=live.process_request, max_size=2**16) as srv:
        bound = srv.sockets[0].getsockname()[1] if srv.sockets else port
        tick = asyncio.ensure_future(live.ticker())
        if autostart:
            await live.start(autostart)
        if ready is not None:
            ready(bound)
        try:
            await asyncio.Future()
        finally:
            tick.cancel()
            await live.stop()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flowtell-live", description="Live Flowtell dashboard in the browser.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--source", choices=("demo", "binance"), default=None,
                    help="start this source right away (otherwise choose in the page)")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--scenario", choices=DEMO_SCENARIOS, default="lead_lag")
    ap.add_argument("--speed", type=float, default=5.0, help="demo replay speed")
    ap.add_argument("--calib", type=float, default=120.0, help="calibration window, market seconds")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    autostart = None
    if args.source:
        autostart = {"cmd": "start", "source": args.source, "symbol": args.symbol, "scenario": args.scenario,
                     "speed": args.speed, "calib_s": args.calib}

    def ready(port: int) -> None:
        url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{port}/"
        print(f"Flowtell live dashboard: {url}  (Ctrl-C to stop)", file=sys.stderr)
        if not args.no_browser:
            webbrowser.open(url)

    try:
        asyncio.run(serve(args.host, args.port, ready=ready, autostart=autostart))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

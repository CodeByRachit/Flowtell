"""Live dashboard tests: the session (calibration, paper fills, snapshots), the event sources, and
the server over a real local WebSocket. No test touches a Binance endpoint."""

import asyncio
import json
import math
import urllib.request

import numpy as np
import pytest

import flowtell as ft
from flowtell import synth
from flowtell.data.recorder import PERP, SPOT
from flowtell.live.session import LiveSession, SessionSettings
from flowtell.live.sources import BinanceSource, ReplaySource, engine_base
from flowtell.schema import EventKind, Side, book_top, trade

websockets = pytest.importorskip("websockets")


@pytest.fixture(scope="module")
def lead_lag():
    return synth.generate("lead_lag", seed=3, fair_value=True, horizon_s=240.0)


def run_session(ds, calib_s=60.0, chunk=400):
    s = LiveSession(engine_base(*ds.options["tick_e8"]), SessionSettings(calib_s=calib_s))
    snaps = []
    for k in range(0, ds.events.size, chunk):
        s.on_events(ds.events[k:k + chunk])
        snaps.append(s.snapshot(model=True))
    return s, snaps


def test_session_calibrates_then_quotes_and_snapshots_are_strict_json(lead_lag):
    s, snaps = run_session(lead_lag)
    phases = [x["phase"] for x in snaps]
    assert phases[0] == "calibrating" and phases[-1] == "live"
    assert phases.index("live") > 0 and "calibrating" not in phases[phases.index("live"):]
    # No quotes and no paper trading before calibration; quotes afterwards.
    assert all(x["point"]["bid"] is None and x["paper"] is None for x in snaps if x["phase"] == "calibrating")
    live = [x for x in snaps if x["phase"] == "live"]
    assert any(x["point"]["bid"] is not None for x in live) and any(x["point"]["ask"] is not None for x in live)
    cal = s.calibration
    assert cal["window_s"] == pytest.approx(60.0, abs=1.0) and cal["sigma2"] > 0 and cal["rho_crit"] >= 1.0
    for x in snaps:
        json.dumps(x, allow_nan=False)  # the browser's JSON.parse rejects NaN
    G = np.array(snaps[-1]["model"]["G"], dtype=float)
    assert G.shape == (4, 4) and np.isfinite(G).all()
    # The calibrated engine was warmed up on the buffered window, so it has seen every event.
    assert snaps[-1]["counters"]["inputs"] == s.events == lead_lag.events.size


def test_paper_accounting_is_consistent(lead_lag):
    s, _ = run_session(lead_lag)
    p = s.paper
    assert p.fills > 0 and p.size > 0
    assert abs(p.inventory) <= p.q_max + 1e-12
    assert p.volume == pytest.approx(p.fills * p.size)
    mid = s.mid[SPOT]
    assert p.pnl(mid) == pytest.approx(p.cash + p.inventory * mid)
    # The engine sees the paper inventory.
    assert s.engine.state()["inventory"] == pytest.approx(p.inventory)


def test_paper_fill_rule_needs_a_trade_through_the_quote():
    s = LiveSession(engine_base(10_000_000, 1_000_000), SessionSettings())
    s.phase = "live"
    s.paper.size, s.paper.q_max = 1.0, 2.0
    s.bid, s.ask = 100_00_000_000, 100_10_000_000
    s._paper_fill(Side.SELL, 100_00_000_000, 1)   # at our bid: the queue ahead fills first
    s._paper_fill(Side.BUY, 100_10_000_000, 2)    # at our ask: same
    assert s.paper.fills == 0
    s._paper_fill(Side.SELL, 99_99_000_000, 3)    # through the bid: we buy at our price
    assert s.paper.fills == 1 and s.paper.inventory == 1.0 and s.paper.cash == pytest.approx(-100.0)
    s._paper_fill(Side.SELL, 99_99_000_000, 4)
    s._paper_fill(Side.SELL, 99_99_000_000, 5)    # would exceed the inventory limit: no fill
    assert s.paper.inventory == 2.0 and s.paper.fills == 2
    s._paper_fill(Side.BUY, 100_11_000_000, 6)    # through the ask: we sell at our price
    assert s.paper.inventory == 1.0 and s.paper.cash == pytest.approx(-200.0 + 100.1)


def test_calibration_waits_for_a_quote_book():
    s = LiveSession(engine_base(10_000_000, 1_000_000), SessionSettings(calib_s=20.0))
    t0 = 1_700_000_000_000_000_000
    for k in range(400):  # perp only: no spot book to quote against
        t = t0 + k * 100_000_000
        s.on_events(book_top(t, PERP, 6_000_000_000_000, 100_000_000, 6_000_010_000_000, 100_000_000))
        s.on_events(trade(t + 1, PERP, Side.BUY if k % 2 else Side.SELL, 6_000_010_000_000, 1_000_000))
    assert s.phase == "calibrating" and "postponed" in s.message
    json.dumps(s.snapshot(model=True), allow_nan=False)


def test_replay_source_paces_events_and_shifts_them_to_now(lead_lag):
    ev = lead_lag.events[lead_lag.events["ts_local_ns"] < lead_lag.events["ts_local_ns"][0] + 2_000_000_000]
    src = ReplaySource(ev, speed=20.0)
    got = []

    async def go():
        stop = asyncio.Event()
        await src.run(lambda r: got.append(r.copy()), stop, log=lambda m: None)

    asyncio.run(go())
    out = np.concatenate(got)
    assert src.finished and out.size == ev.size
    assert np.all(np.diff(out["ts_local_ns"]) >= 0)
    assert abs(int(out["ts_local_ns"][0]) - __import__("time").time_ns()) < 60e9
    assert np.array_equal(np.diff(out["ts_local_ns"]), np.diff(ev["ts_local_ns"]))


def test_binance_source_feeds_normalised_events_and_reconnects():
    from test_recorder import FUT_AGG, FUT_BOOK, SPOT_AGG, SPOT_BOOK, FakeWS, wrap

    calls = {"spot": 0}
    got = []

    def connect(url):
        if "/market/" in url:
            return FakeWS([wrap("btcusdt@aggTrade", FUT_AGG)], [None])
        if "/public/" in url:
            return FakeWS([wrap("btcusdt@bookTicker", FUT_BOOK)], [None])
        calls["spot"] += 1
        if calls["spot"] == 1:
            return FakeWS([wrap("btcusdt@bookTicker", SPOT_BOOK), ConnectionResetError("peer closed")], [None])
        return FakeWS([wrap("btcusdt@aggTrade", SPOT_AGG)], [None])

    src = BinanceSource("btcusdt", connect=connect, tick_size_e8={PERP: 10_000_000, SPOT: 1_000_000})
    assert src.ticks() == {PERP: 10_000_000, SPOT: 1_000_000}

    async def go():
        stop = asyncio.Event()
        task = asyncio.ensure_future(src.run(got.append, stop, log=lambda m: None))
        for _ in range(400):
            await asyncio.sleep(0.005)
            ev = np.concatenate(got) if got else np.empty(0, ft.MARKET_EVENT_DTYPE)
            if (ev["kind"] == EventKind.TRADE).sum() >= 2 and calls["spot"] >= 2:
                break
        stop.set()
        await task

    asyncio.run(go())
    ev = np.concatenate(got)
    kinds = list(ev["kind"])
    assert kinds.count(EventKind.TRADE) == 2 and kinds.count(EventKind.BOOK_TOP) == 2
    assert EventKind.STATUS in kinds  # the disconnect is reported, as in the recorder
    assert (ft.validate_events(ev) == 0).all()
    s = LiveSession(engine_base(10_000_000, 1_000_000))
    s.on_events(ev)
    assert s.events == ev.size and s.snapshot()["feed"]


async def _ws_session(port, script):
    """Connects to the dashboard, sends commands, and collects messages until `script` says stop."""
    from websockets.asyncio.client import connect

    msgs = []
    async with connect(f"ws://127.0.0.1:{port}/ws") as ws:
        msgs.append(json.loads(await ws.recv()))
        await script(ws, msgs)
    return msgs


def _serve(script):
    from flowtell.live.server import serve

    async def main():
        ready = asyncio.get_running_loop().create_future()
        srv = asyncio.ensure_future(serve("127.0.0.1", 0, ready=ready.set_result))
        port = await asyncio.wait_for(ready, 10)
        html = await asyncio.get_running_loop().run_in_executor(
            None, lambda: urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode())
        try:
            return html, await asyncio.wait_for(_ws_session(port, script), 60)
        finally:
            srv.cancel()
            await asyncio.gather(srv, return_exceptions=True)

    return asyncio.run(main())


def test_server_serves_the_page_and_runs_a_demo_session():
    async def script(ws, msgs):
        await ws.send(json.dumps({"cmd": "start", "source": "demo", "scenario": "lead_lag", "speed": 50,
                                  "calib_s": 20, "seed": 7}))
        while True:
            m = json.loads(await ws.recv())
            msgs.append(m)
            if m["type"] == "tick" and m["phase"] == "live" and m["paper"]["fills"] > 0 and "model" in m:
                break
        await ws.send(json.dumps({"cmd": "stop"}))
        while not (msgs[-1]["type"] == "status" and msgs[-1]["state"] == "stopped"):
            msgs.append(json.loads(await ws.recv()))

    html, msgs = _serve(script)
    assert "<title>Flowtell Live</title>" in html and "/ws" in html and html.rstrip().endswith("</html>")
    hello = msgs[0]
    assert hello["type"] == "hello" and hello["version"] == ft.__version__ and "lead_lag" in hello["scenarios"]
    assert any(m["type"] == "status" and m["state"] == "running" and "seed 7" in m["label"] for m in msgs)
    ticks = [m for m in msgs if m["type"] == "tick"]
    assert ticks[0]["phase"] == "calibrating" and ticks[-1]["phase"] == "live"
    assert all(math.isfinite(t["point"]["spot"]) for t in ticks)
    assert msgs[-1]["state"] == "stopped"


def test_server_reports_bad_input_without_crashing():
    async def script(ws, msgs):
        await ws.send("not json")
        await ws.send(json.dumps({"cmd": "start", "source": "binance", "symbol": "BTC/USDT"}))
        msgs.append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"cmd": "start", "source": "demo", "scenario": "nope"}))
        msgs.append(json.loads(await ws.recv()))

    _html, msgs = _serve(script)
    errors = [m for m in msgs if m["type"] == "status" and m["error"]]
    assert any("symbol" in m["error"] for m in errors)
    assert any("scenario" in m["error"] for m in errors)
    assert all(m["state"] == "idle" for m in errors)


def test_strong_inventory_control_leans_harder_at_the_limit(lead_lag):
    def gamma(mode):
        s = LiveSession(engine_base(*lead_lag.options["tick_e8"]), SessionSettings(calib_s=60.0, inventory_control=mode))
        s.on_events(lead_lag.events[lead_lag.events["ts_local_ns"] < lead_lag.events["ts_local_ns"][0] + 70_000_000_000])
        assert s.phase == "live"
        return s.calibration["gamma"], s.engine.config.order_size

    g_std, n_std = gamma("standard")
    g_strong, n_strong = gamma("strong")
    assert n_std == 1.0 and n_strong < 1.0   # strong mode applies the law per order
    assert g_strong > 10 * g_std              # and leans much harder on inventory

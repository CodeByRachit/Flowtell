# Flowtell Live: the Engine in the Browser

| Field | Value |
|---|---|
| Code | `python/flowtell/live/` (session, sources, server, `static/index.html`) |
| Command | `flowtell-live` (install with `pip install ".[live]"`) |
| Tests | `tests/python/test_live.py` |

`flowtell-live` runs the engine on a market feed and shows what it sees in a web page: prices on both venues, the engine's quotes, toxicity, order-flow intensities, the branching matrix, criticality and the kill switch, and a paper-trading account that follows the quotes.

## Run it

```bash
pip install ".[live]"
flowtell-live                                   # opens http://localhost:8765/
flowtell-live --source binance --symbol ETHUSDT # start streaming right away
flowtell-live --source demo --scenario regime_shift --speed 10
```

In the page, choose a source and press **Start**.

- **Demo replay** generates a synthetic market (`flowtell.synth`, fair-value price model) and replays it in real time, sped up 1–25×. It needs no network. The scenarios are the ones of the backtest: `lead_lag`, `regime_shift`, `two_sided`, `calm` and `flash_crash`.
- **Binance live** streams USD-M perpetual and spot trades and top of book for one symbol. It uses the recorder's connection handling: reconnection with back-off, a silence watchdog, and feed-gap detection. Disconnects and gaps appear in the counters card. Only public market data is used; there are no keys and no orders.

The server listens on `127.0.0.1` by default. One session runs at a time, and every open page sees it.

## What happens after Start

1. **Calibration window** (default 120 s of market time). The engine runs with default parameters, so intensities, toxicity and the branching matrix are live from the first event. Quotes are hidden, because the control parameters are not estimated yet.
2. **Calibration.** At the end of the window the session calls `flowtell.backtest.calibrate` on the buffered events. These are the same rules as the backtest (variance rate, fill-depth decay, impact regression, offline Hawkes fit, kill-switch level). It builds the `online` strategy's engine from the result and warms it on the window. The order size is the chosen notional (default 500 in quote currency) at the current price, and the inventory limit is 10 orders. If calibration fails, for example with no book on the quoting venue yet, it is retried after half a window.
3. **Live.** Every event goes through the calibrated engine as it arrives. The page updates ten times a second.

## Panels

| Panel | Shows |
|---|---|
| Price and quotes | Perp and spot mids, the engine's bid and ask, paper fills (triangles) |
| Toxicity τ | Expected adverse price move from buy and sell flow over the next 50 ms (math_spec Section 7) |
| Intensity λ | Estimated rate of each channel: perp buy, perp sell, spot buy, spot sell |
| Paper P&L and inventory | Mark-to-mid P&L; inventory scaled to the P&L axis |
| Criticality ρ | Spectral bound of the branching matrix, against the calibrated kill-switch level |
| Engine state | Kill switch, pulled sides, fast forgetting after a CUSUM alarm, stability projection, stale venue |
| Branching matrix G | Expected row-channel events triggered by one column-channel event |
| Calibration, counters | The calibrated parameters, event and alarm counts, and feed messages |

## Paper trading is simplified

A resting quote fills only when a trade on the quoting venue prints strictly through its price. The fill is at the quote price, one order per trade, within the inventory limit. A trade at the quote price is assumed to fill the queue ahead. There is no latency, fee or partial-fill model, and the paper P&L is not a performance claim. The comparative results come from the event-driven simulator, which models latency, queue position and fees ([backtest.md](backtest.md)).

## Risk controls

The **Inventory control** switch in the page chooses between two settings. Both use one price impact per venue, with buys and sells pooled. Fitting one per channel on a trending calibration window turns the trend into a buy/sell asymmetry, which makes the strategy quote one side and pull the other.

- **Standard:** risk aversion γ as calibrated in Phase 5.
- **Strong:** the control law is applied per order, and γ is set so that at the inventory limit the quotes lean one standard deviation of the price move over T_h.

`research/live/control_study.py` measured these settings (the `online` strategy, the backtest simulator, calibration on the first 30% of each file). The development data was 10 minutes of BTCUSDT recorded on 2026-12-02. A SOLUSDT recording of the same length had too few fills to use. The held-out test was the full LTCUSDT day of 2024-03-01, quoting the perpetual. Orders were 500 USDT, with an inventory limit of 10 orders.

| Setting | BTCUSDT 10 min: P&L | drawdown | LTCUSDT 24 h: P&L | drawdown | inventory variance |
|---|---|---|---|---|---|
| Phase 5 configuration | +2.20 | 2.17 | -23.23 | 118.3 | 836 |
| Standard (symmetric impacts) | +0.85 | 0.85 | -10.60 | 96.6 | 768 |
| Strong inventory control | -0.47 | 0.97 | -58.56 | 74.7 | 79 |

P&L and drawdown are in USDT, after flattening at the end with the taker fee.

- **Symmetric impacts lowered risk on both files.** They also lowered the loss on the held-out day, but lowered the gain over the 10 BTC minutes.
- **Strong inventory control cut inventory variance tenfold on the held-out day and lowered drawdown, at a higher loss.**
- **No setting made money on the held-out day.**

The selection rule fixed in advance (the best development P&L) picked the unchanged Phase 5 configuration. Ten minutes is too little data to choose on, so these settings are risk controls, not a demonstrated edge.

Raw results: [`bench/results/control-study.json`](../bench/results/control-study.json). The development recordings are not in the repository (`data/` is ignored); record new ones with `flowtell-record`.

## Fair-value quoting (experimental)

Two experimental strategies are in the simulator but not the dashboard. `fv_as` (Avellaneda–Stoikov) and `online_fv` (the engine with its quotes shifted) both quote around a fair value instead of the spot mid. The fair value is the perpetual mid plus a 60 s average of the spot–perp basis, a setting fixed before testing. `research/live/fair_value_study.py` ran them on 50 minutes of BTCUSDT, quoting spot, on the whole file and on each half.

| Strategy | Whole file | First half | Second half |
|---|---|---|---|
| `naive_as` | -13.51 | -2.39 | -5.99 |
| `online` | -11.32 | -0.03 | -5.52 |
| `fv_as` | -14.57 | -10.69 | -7.61 |
| `online_fv` | -5.05 | -2.61 | -6.28 |

Values are flattened P&L in USDT.

`online_fv` lost least on the whole file, but lost to `online` in both halves, so the improvement is not robust. Every strategy lost money with zero fees assumed. BTC spot is one tick wide, so spread income cannot cover the adverse selection.

The synthetic scenarios cannot test this idea: their perp–spot price gap is smaller than one perp tick and vanishes within 0.1 s. Raw results: [`bench/results/fair-value-study.json`](../bench/results/fair-value-study.json).

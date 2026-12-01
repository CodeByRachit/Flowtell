# Flowtell: Market-Making Simulator and Comparative Backtest

| Field | Value |
|---|---|
| Phase | 5 |
| Code | `include/flowtell/sim/` (simulator, quoters), `python/flowtell/backtest.py`, `research/phase5/` |
| Raw results | [`bench/results/`](../bench/results/): `backtest-synthetic.json`, `backtest-ltcusdt-2024-03-01.json`, `cusum-sweep.json` |

This document describes how the five strategies of the project brief are compared, what the simulator does and does not model, and what the comparison found. The findings come first, because some of them do not favor the method this project proposes.

## 1. Findings

1. **Cross-venue information reduces adverse selection.** On synthetic markets where a spot quote goes stale after every perpetual move, the two cross-venue Hawkes strategies bring the short-horizon markout close to zero where the naive and single-venue strategies lose on most fills. On the lead-lag scenario the 200 ms markout improves from about -0.9 bps (naive AS) to about 0.0 bps.
2. **Online adaptation did not beat a static cross-venue fit on synthetic data.** The static cross-venue strategy, calibrated once on the training window, has the best P&L in the calm, two-sided and regime-shift scenarios. That includes the regime shift, where its parameters are stale by construction. The online strategy is close to it on calm and two-sided data and worse on the regime shift. Lowering the CUSUM threshold from 30 to 20 so the detector does fire on the shift (Section 5) did not close the gap: online regime-shift P&L went from -2.87 to -4.01. The likely cause is the estimation noise of a 60 s forgetting window, not slow detection.
3. **On one real day (LTCUSDT, 2024-03-01, quoting the perpetual) the VPIN baseline lost least, and the online strategy came second.** Online lost 9.63 USDT against 5.06 for VPIN-AS, 21.76 for naive AS and 21.17 for the static cross-venue model. With the previous CUSUM threshold of 30 it lost only 2.31 USDT, so this result is sensitive to one detector setting. All strategies lost money: without a maker rebate, a one-tick quote (about 1.25 bps) does not cover a markout of about 0.8 to 1.1 bps. One day of one symbol is a single observation, not evidence of an edge.
4. **The VPIN defense is a strong baseline against bursts.** On the lead-lag scenario it lost the least of all five strategies, mostly by trading much less.
5. **Flash-crash results are dominated by inventory.** Every strategy that is long when a 2.5% cascade starts loses roughly its inventory times the drop. Pulling quotes stops new fills but does not hedge, so the standard deviations exceed the means. The kill switch and pulls fire as designed; the missing piece is an inventory hedge, which is outside the scope of the brief.

## 2. The simulator (`include/flowtell/sim/simulator.hpp`)

The simulator replays a MarketEvent stream in arrival order. After every event it asks a quoter for a bid and an ask, and simulates the resulting post-only orders on the quoting instrument.

| Feature | Model |
|---|---|
| Latency | An order sent at local time t reaches the exchange at t + order latency (default 2 ms). A cancel takes effect at t + cancel latency (default 2 ms). Market events carry exchange time, so a trade fills an order only if it happened after the order arrived and before its cancel took effect. Fills that land between a cancel request and its effect are counted as `cancel_race_fills`. |
| Queue position | From top-of-book data. An order joining the best level queues behind the displayed size; an order improving the best is first. Only trades at our price advance the queue by default (pessimistic). `queue="proportional"` also lets displayed-size decreases advance it. An order resting below the best gets its position when its level becomes the best. |
| Fills | Always at our price. A sweep through or past our level fills the order. A trade at our level fills whatever exceeds the queue ahead. A trade at a better price than ours cannot reach us. The historical book is not changed by our simulated orders (small-size approximation). |
| Exchange rules | Post-only: an order that would cross on arrival is rejected and counted. Order sizes are capped by the inventory limit. |
| Accounting | Maker fee on every fill (default 0, no rebate assumed; configurable, negative means rebate). Mark to market at the quoting mid on a 1 s grid. The final position is also flattened at the touch with a taker fee (`pnl_flattened`). |

The tests in `tests/cpp/test_sim.cpp` check each rule on hand-built event sequences: queue consumption, improving the best, sweeps, no fill before arrival, the cancel race, post-only rejection, the inventory cap, mark-to-market identities, and determinism.

**Biases avoided.** Decisions use arrival time, never exchange time. Orders and cancels take time to act. Fills need a counterparty trade and queue priority, never just a price touch. Every parameter is calibrated on a training window that precedes the evaluation window (a test checks that rewriting the evaluation window leaves the calibration unchanged).

**Not modeled.** Depth beyond the top of book. Our own market impact. Hidden liquidity. Exchange-side order throttles. Hedging on the other venue.

## 3. Strategies and calibration

All five strategies use the same simulator settings: latency, fees, order size 0.01, inventory limit 0.10, the same Avellaneda-Stoikov parameters (gamma, k, T_h, delta_max) and the same requote throttle. The quoting logic is the only difference.

| Strategy | Quotes |
|---|---|
| `naive_as` | Avellaneda-Stoikov with a constant variance rate |
| `vpin_as` | as `naive_as`, half-spread multiplied by (1 + 2 VPIN); both sides pulled above the training-window 99th percentile of VPIN |
| `static_single` | Flowtell control law with the offline Hawkes fit; cross-venue excitation and the other venue's impact set to zero; parameters frozen |
| `static_cross` | Flowtell control law with the offline Hawkes fit, cross-venue terms kept; parameters frozen |
| `online` | Flowtell: online estimation, change detection and the stability guardrail, starting from the offline fit; kill switch at the training 99th percentile of the criticality index |

Calibration uses the first 30% of each dataset only:

| Parameter | Estimate |
|---|---|
| sigma^2 | variance rate of 1 s changes of the quoting mid |
| k | fill-depth decay: exponential MLE of how far trades reach beyond the mid |
| J^b per channel, impact weights eta | cross-impact regression of 1 s mid changes on signed channel counts; sigma_W^2 is the residual variance rate |
| J^I | J^b times the base configuration's ratio (5) |
| VPIN bucket | about 5 s of quoting-venue volume |
| Offline Hawkes fit | the estimator with a 10^7 s half-life and no change detection over the training window |
| Kill-switch threshold rho_crit | training 99th percentile of the criticality index (at least 1) |

**Phase 5 finding on the kill switch.** The criticality index is computed from the unconstrained estimate with negative weights clamped to zero, so estimation noise biases it upward. With the fixed threshold 1.0, the online strategy's kill switch was on 96% of the time on a 90 s lead-lag training window. Its threshold now comes from the same training-quantile rule as the VPIN pull, so neither defense gets a hand-tuned advantage.

## 4. Results

### Synthetic regimes

The scenarios of `flowtell.synth` use the fair-value price model: a latent fair value moves 0.05 per perp trade and 0.01 per spot trade, the perp mid tracks it, and the spot mid catches up only when spot trades. Each scenario runs for 30 minutes (flash crash: 10 minutes, crash at 5 minutes). Each is calibrated on its first 30% and evaluated on the rest. Values are mean ± standard deviation over five seeds.

P&L and drawdown are in quote currency, for an order size of 0.01 at a price near 60,000. Sharpe is computed from 1-minute P&L increments and annualized for a 24/7 market (times the square root of 525,600). Over evaluation windows of 21 minutes it is noisy, and it is reported because the brief asks for it. Markouts are the volume-weighted mean of side × (mid after h − fill price), in bps of price; positive means the fill made money.

**calm** (calm; 188,454 events per seed)

| Strategy | P&L | Sharpe | Max drawdown | P&L / volume (bps) | Markout 200 ms (bps) | Markout 5 s (bps) | Fills / min | Cancel / fill |
|---|---|---|---|---|---|---|---|---|
| `naive_as` | -4.69 ± 0.82 | -925 ± 181 | 4.81 ± 0.86 | -0.014 ± 0.003 | -0.011 | -0.013 | 271 | 8.5 |
| `vpin_as` | -3.24 ± 1.30 | -650 ± 213 | 3.41 ± 1.20 | -0.015 ± 0.003 | -0.011 | -0.013 | 167 | 11.3 |
| `static_single` | -2.20 ± 0.76 | -325 ± 113 | 2.65 ± 0.63 | -0.010 ± 0.004 | -0.010 | -0.012 | 178 | 11.7 |
| `static_cross` | -0.43 ± 0.96 | -53 ± 128 | 1.47 ± 0.33 | -0.002 ± 0.007 | -0.003 | 0.001 | 119 | 19.1 |
| `online` | -0.59 ± 1.00 | -104 ± 203 | 1.73 ± 0.71 | -0.005 ± 0.008 | -0.005 | -0.003 | 100 | 19.2 |

**two_sided** (high volatility; 1,978,169 events per seed)

| Strategy | P&L | Sharpe | Max drawdown | P&L / volume (bps) | Markout 200 ms (bps) | Markout 5 s (bps) | Fills / min | Cancel / fill |
|---|---|---|---|---|---|---|---|---|
| `naive_as` | -32.27 ± 0.57 | -2359 ± 125 | 32.32 ± 0.56 | -0.013 ± 0.000 | -0.010 | -0.014 | 2030 | 7.0 |
| `vpin_as` | -24.69 ± 8.57 | -1560 ± 678 | 25.27 ± 7.61 | -0.013 ± 0.002 | -0.011 | -0.014 | 1495 | 7.7 |
| `static_single` | -13.79 ± 3.93 | -537 ± 173 | 15.27 ± 3.71 | -0.008 ± 0.002 | -0.009 | -0.007 | 1471 | 7.2 |
| `static_cross` | 4.40 ± 4.37 | 176 ± 186 | 4.02 ± 1.81 | 0.006 ± 0.006 | -0.005 | 0.006 | 784 | 14.1 |
| `online` | 0.62 ± 5.53 | 29 ± 213 | 5.65 ± 2.05 | 0.001 ± 0.005 | -0.006 | 0.001 | 876 | 11.7 |

**lead_lag** (high volatility; 518,734 events per seed)

| Strategy | P&L | Sharpe | Max drawdown | P&L / volume (bps) | Markout 200 ms (bps) | Markout 5 s (bps) | Fills / min | Cancel / fill |
|---|---|---|---|---|---|---|---|---|
| `naive_as` | -18.99 ± 1.05 | -1978 ± 232 | 19.16 ± 1.03 | -0.128 ± 0.006 | -0.911 | -0.243 | 120 | 40.4 |
| `vpin_as` | -2.68 ± 1.27 | -305 ± 139 | 3.49 ± 1.07 | -0.106 ± 0.056 | -0.905 | -0.227 | 20 | 239.7 |
| `static_single` | -145.98 ± 79.76 | -5982 ± 3120 | 146.13 ± 79.71 | -0.401 ± 0.140 | -0.193 | -0.790 | 283 | 12.8 |
| `static_cross` | -26.23 ± 60.28 | -469 ± 1388 | 31.87 ± 57.42 | -0.032 ± 0.245 | 0.005 | -0.122 | 93 | 55.5 |
| `online` | -17.23 ± 12.14 | -402 ± 337 | 21.43 ± 12.13 | -0.089 ± 0.097 | 0.004 | -0.192 | 112 | 37.8 |

**regime_shift** (high volatility; 457,511 events per seed)

| Strategy | P&L | Sharpe | Max drawdown | P&L / volume (bps) | Markout 200 ms (bps) | Markout 5 s (bps) | Fills / min | Cancel / fill |
|---|---|---|---|---|---|---|---|---|
| `naive_as` | -10.68 ± 0.94 | -1295 ± 271 | 10.78 ± 0.94 | -0.012 ± 0.001 | -0.010 | -0.012 | 698 | 8.1 |
| `vpin_as` | -7.01 ± 2.32 | -999 ± 628 | 7.15 ± 2.27 | -0.014 ± 0.003 | -0.012 | -0.016 | 423 | 10.6 |
| `static_single` | -5.19 ± 3.19 | -488 ± 282 | 6.14 ± 1.83 | -0.008 ± 0.006 | -0.010 | -0.010 | 443 | 10.5 |
| `static_cross` | 0.08 ± 1.59 | -16 ± 79 | 2.49 ± 0.52 | 0.002 ± 0.015 | -0.006 | -0.007 | 144 | 29.3 |
| `online` | -4.01 ± 2.05 | -279 ± 126 | 4.75 ± 1.45 | -0.018 ± 0.013 | -0.008 | -0.010 | 219 | 16.0 |

**flash_crash** (flash crash; 150,055 events per seed)

| Strategy | P&L | Sharpe | Max drawdown | P&L / volume (bps) | Markout 200 ms (bps) | Markout 5 s (bps) | Fills / min | Cancel / fill |
|---|---|---|---|---|---|---|---|---|
| `naive_as` | -1.21 ± 66.62 | -100 ± 350 | 33.47 ± 35.96 | -0.007 ± 0.595 | -0.028 | 0.122 | 270 | 9.2 |
| `vpin_as` | -5.57 ± 74.36 | 54 ± 320 | 34.00 ± 49.78 | -0.633 ± 2.818 | -0.027 | 0.894 | 82 | 11.4 |
| `static_single` | -5.67 ± 87.30 | 71 ± 329 | 42.91 ± 54.20 | 0.021 ± 1.332 | -0.072 | -0.509 | 174 | 12.4 |
| `static_cross` | -71.35 ± 90.16 | -202 ± 266 | 93.23 ± 48.63 | -1.398 ± 3.066 | -0.027 | -0.503 | 92 | 23.7 |
| `online` | -32.66 ± 120.46 | -64 ± 327 | 79.21 ± 64.24 | -4.022 ± 8.975 | -0.034 | 0.271 | 38 | 25.9 |

### Real data: LTCUSDT, 2024-03-01

Binance archives for one day: perpetual aggTrades and bookTicker, and spot aggTrades. That is 4,338,272 events after merging (`flowtell-archive`; [data.md](data.md)). The archive has no spot book, so the strategies quote the **perpetual**, with the spot as the second venue. Order size is 1 LTC and the inventory limit 10 LTC. The venue staleness limit is 60 s, because spot LTC trades can be minutes apart. Calibration uses the first 30% of the day.

| Strategy | P&L (USDT) | P&L flattened | Sharpe | Max drawdown | P&L / volume (bps) | Markout 200 ms | Markout 1 s | Markout 5 s | Fills | Cancel / fill |
|---|---|---|---|---|---|---|---|---|---|---|
| `naive_as` | -21.76 | -22.11 | -24.0 | 40.85 | -0.854 | -1.090 | -1.036 | -0.934 | 3,086 | 23.4 |
| `vpin_as` | -5.06 | -5.45 | -5.1 | 18.95 | -0.677 | -0.800 | -0.619 | -0.576 | 896 | 75.8 |
| `static_single` | -32.52 | -32.56 | -36.5 | 33.48 | -2.275 | -0.919 | -0.897 | -0.937 | 1,760 | 157.1 |
| `static_cross` | -21.17 | -21.46 | -21.9 | 30.43 | -1.450 | -0.995 | -1.014 | -0.991 | 1,790 | 246.7 |
| `online` | -9.63 | -9.98 | -10.7 | 28.41 | -0.814 | -0.834 | -0.814 | -0.897 | 1,461 | 292.9 |

## 5. CUSUM threshold calibration

`research/phase5/cusum_sweep.py` measures, for each threshold, false alarms per hour on stationary data (1 hour per seed, five seeds) and the response to the A1 → A2 coupling shift (five seeds, shift after 300 s).

| b_cs | False alarms / hour (mean, max over seeds) | Shifts detected within the run | Median detection delay | Median time to half the step |
|---|---|---|---|---|
| 6 | 642.4, 656 | 5 of 5 | 0.0 s | 3.5 s |
| 8 | 397.4, 405 | 5 of 5 | 0.0 s | 5.3 s |
| 10 | 254.2, 260 | 5 of 5 | 11.9 s | 4.8 s |
| 12 | 163.4, 180 | 5 of 5 | 13.0 s | 10.5 s |
| 14 | 98.6, 106 | 5 of 5 | 22.0 s | 11.5 s |
| 17 | 48.2, 61 | 5 of 5 | 46.7 s | 36.1 s |
| 20 | 23.8, 26 | 5 of 5 | 48.3 s | 49.5 s |
| 25 | 10.0, 13 | 3 of 5 | 233.8 s | 63.3 s |
| 30 | 5.4, 7 | 2 of 5 | not detected | 63.1 s |

The sweep counts the shift as detected once fast forgetting is active after it, which credits a false alarm just before the shift. The stricter C++ test `Regime.DefaultThresholdOperatingPoint` counts only a new alarm after the shift (V10 stream, seeds 1–8, 300 s after the shift):

| b_cs | Shifts detected | Median delay | Mean time to half the step |
|---|---|---|---|
| 20 | 8 of 8 | 168 s | 59.3 s |
| 30 | 1 of 8 | 241 s (one seed) | 61.3 s |
| detector off | — | — | 63.4 s |

So 20 reliably detects the shift where 30 does not, but by this measure detection takes minutes, and recovery is only modestly faster than without the detector.

At b = 6 and 8 the detection delay is not a real detection: with hundreds of false alarms per hour, fast forgetting is usually already active when the shift happens.

These false-alarm rates are far above what a CUSUM on true Exp(1) residuals would produce at these thresholds. The residuals here use the online parameter estimates, which carry the noise of a 60 s forgetting window, and that plug-in error drives the alarms. No threshold gives both rare false alarms and fast detection. The value 20 detects every shift in the sweep at about 24 false alarms per hour (fast forgetting active about 7% of the time). The previous default, 30, gives 5 alarms per hour but detects only 2 of 5 shifts. **The default is now 20** (math_spec 0.2.2): recovering from a regime change is the point of the online method, and a false alarm only costs a few seconds of faster forgetting. The results in Section 4 use this default.

## 6. Reproduce

```bash
pip install ".[test]"
python research/phase5/cusum_sweep.py --seeds 5 --json bench/results/cusum-sweep.json
python research/phase5/backtest_study.py --seeds 5 --json bench/results/backtest-synthetic.json
flowtell-archive --symbol LTCUSDT --day 2024-03-01 --perp-tick 0.01 --spot-tick 0.01 \
    --out data/ltcusdt-2024-03-01.ftev
python research/phase5/backtest_study.py --real data/ltcusdt-2024-03-01.ftev --json bench/results/backtest-ltcusdt-2024-03-01.json
```

The synthetic results are deterministic for a given platform. The real-data run depends only on the downloaded files, whose SHA-256 sums are recorded in the dataset sidecar.

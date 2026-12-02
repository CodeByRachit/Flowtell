# Flowtell

Flowtell watches aggressive order flow on two venues and reads the *tells* in it: bursts on the perpetual that the spot market has not priced yet. It turns them into a toxicity score and into market-making quotes that skew, widen or pull before stale quotes get picked off.

[![CI](https://github.com/CodeByRachit/Flowtell/actions/workflows/ci.yml/badge.svg)](https://github.com/CodeByRachit/Flowtell/actions/workflows/ci.yml)

**Status:** Phase 5 of 6 (market-making simulator and comparative backtest) is in review. Phases 1–4 are released (`v0.1.0` to `v0.4.0`).

## What is in here

| Part | What it does | Where |
|---|---|---|
| Model | Marked multivariate Hawkes process with an Erlang kernel bank (fast self-excitation plus 5–20 ms cross-venue lead-lag). The online least-squares estimate equals the batch estimate, change detection switches to faster forgetting, and a certificate keeps the model stable. | [docs/math_spec.md](docs/math_spec.md) |
| Engine | Header-only C++20 with no allocation after start-up, verified against definition-level references to 1e-10. | `include/flowtell/`, [docs/architecture.md](docs/architecture.md) |
| Python | Zero-copy bindings with the GIL released, running at the same speed as the native driver. | `python/flowtell/` |
| Data | Exact Hawkes simulator with ground truth, a live Binance Spot + USD-M recorder, and a data.binance.vision archive loader. | [docs/data.md](docs/data.md) |
| Simulator | Event-driven market-making backtest with order and cancel latency, FIFO queue position, fees and inventory limits. | `include/flowtell/sim/`, [docs/backtest.md](docs/backtest.md) |
| Live dashboard | The engine on the live Binance feed (or a synthetic replay) in the browser: quotes, toxicity, intensities, branching matrix, kill switch and paper trading. | `python/flowtell/live/`, [docs/live.md](docs/live.md) |

## Measured results

All numbers come from runs of this code. The raw outputs are in [`bench/results/`](bench/results/) and the methods are in the linked docs.

- **Speed (Apple M4).** Tick-to-quote takes 0.99 µs at the median for the deterministic engine and 0.16 µs on the hot thread of two-core mode. The engine processes 1.8 M events/s from C++ or Python. ([benchmarks](docs/benchmarks.md))
- **Correctness.** An independent Python implementation of the whole pipeline matches the engine's estimate to 2.9e-14 and every quote exactly. The test suite has 99 C++ and 59 Python tests, run under GCC, Clang (ASan, TSan) and AppleClang in CI. ([spec, Section 10](docs/math_spec.md#10-verification-obligations-for-phase-3))
- **Backtest, five strategies, same execution model.** On synthetic markets with stale spot quotes, the cross-venue Hawkes strategies cut the 200 ms adverse-selection markout from about -0.9 bps to about 0 on lead-lag bursts. **But online adaptation did not beat a static cross-venue fit there**, including after a regime shift. On one real day (LTCUSDT, 2024-03-01, quoting the perpetual) the online strategy lost 9.6 USDT against 21.8 for naive Avellaneda-Stoikov, but the VPIN baseline lost less (5.1). Every strategy lost money that day, and one day is not evidence of an edge. ([backtest](docs/backtest.md))

## Quickstart

```bash
pip install .                                   # builds the C++ extension
```

```python
import flowtell as ft
from flowtell import synth, backtest

ds = synth.generate("lead_lag", seed=1, fair_value=True)    # synthetic market with ground truth
signals = ft.Engine().run(ds.events).signals                # toxicity, intensities, quotes per event
cal, results = backtest.run_strategies(ds.events)           # five strategies, same simulator
```

```bash
flowtell-live                                                              # pip install ".[live]"; opens the dashboard
flowtell-record --symbol BTCUSDT --out data/live.ftev --duration 3600     # pip install ".[record]"
flowtell-archive --day 2024-03-01 --out data/btc-2024-03-01.ftev
flowtell-backtest --scenario flash_crash
```

Building and testing the C++ directly (CMake 3.25+, GCC 13+, Clang 16+ or AppleClang 15+):

```bash
cmake --preset release && cmake --build --preset release && ctest --preset release
```

## Repository layout

```text
include/flowtell/   C++20 engine: core, feed, hawkes, control, engine, synth, sim
bindings/, tools/   pybind11 module flowtell._core; native replay tool flowtell-replay
python/flowtell/    Engine, config, .ftev files, synth, data (recorder, archive), backtest, live dashboard
tests/              GoogleTest and pytest suites, test support, the cross-check fixture
bench/              micro-benchmarks, latency report, measured results
research/           numerical validation of the spec, reference implementation, Phase 5 studies
docs/               math_spec, architecture, benchmarks, data, backtest, live
```

## Roadmap and versions

| Phase | Deliverable | Version |
|---|---|---|
| 1 | Mathematical specification and numerical validation | `v0.1.0` |
| 2 | Architecture, build system, data schemas | `v0.2.0` |
| 3 | C++20 engine, verification, benchmarks | `v0.3.0` |
| 4 | Python bindings, synthetic data, Binance data tools | `v0.4.0` |
| 5 | Market-making simulator and comparative backtest | `v0.5.0` (in review) |
| 6 | Figures, paper, publication polish | `v1.0.0` |

The project follows [Semantic Versioning](https://semver.org/). [`VERSION`](VERSION) is the source of truth, and [`CHANGELOG.md`](CHANGELOG.md) records every release. The project was called PulseLOB until v0.4.0.

## License

[MIT](LICENSE) © 2026 Rachit Yadav.

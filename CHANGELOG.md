# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `flowtell-live`: a live dashboard in the browser ([docs/live.md](docs/live.md)).
  - **Sources:** the Binance perpetual and spot feed for any symbol, or a real-time replay of the synthetic scenarios (no network needed).
  - **What it shows:** prices, the engine's quotes, toxicity, intensities, the branching matrix, criticality and the kill switch.
  - **Calibration and paper trading:** the control parameters are calibrated on the first minutes with the backtest's rules, and a simplified paper-trading account follows the quotes.
- `pip install ".[live]"` extra; 9 Python tests for the session, the sources and the server.
- **Risk controls** (switch in the dashboard).
  - **Standard:** symmetric impacts.
  - **Strong:** stronger inventory control.
  - Measured in `research/live/control_study.py`: lower drawdown and inventory risk, with no demonstrated profit.
- `order_size` control parameter: the control law per order instead of per asset unit (default 1, the previous behaviour), with a C++ test.
- Experimental fair-value strategies `fv_as` and `online_fv` in the simulator (`research/live/fair_value_study.py`). On real BTCUSDT data they gave no robust improvement.

### Changed

- `.gitignore` covers recorded `.ftev` files anywhere in the tree.

## [0.5.0] - 2026-12-01

Phase 5: an event-driven market-making simulator and the five-strategy comparative backtest.

### Highlights

- **Realistic execution.** Order and cancel latency (cancel races are real), FIFO queue position from top-of-book data, post-only rejection, fees and inventory limits.
- **Five strategies compared on equal terms.** Naive AS, VPIN-adjusted AS, static single-venue Hawkes, static cross-venue Hawkes and the online method, with every parameter calibrated on a training window that precedes the evaluation window.
- **Honest results.** Cross-venue information removes most short-horizon adverse selection on synthetic stale-quote markets, but online adaptation did not beat a static cross-venue fit there. On one real day (LTCUSDT) the VPIN baseline lost the least and the online strategy came second; every strategy lost money.
- **CUSUM threshold calibrated.** The default is now 20 (from 30): it detects every tested regime shift, at about 24 false alarms per hour; 30 missed most of them.
- **Renamed to Flowtell.**

### Added

- `include/flowtell/sim/`: the simulator (`simulator.hpp`) and quoters (`quoters.hpp`: naive AS, VPIN-AS, an engine adapter).
- `flowtell.backtest` and `flowtell-backtest`: training-window calibration, strategy specifications and metrics.
  - **Calibrated quantities:** variance rate, fill-depth decay, cross-impact regression, VPIN bucket and threshold, offline Hawkes fit, and the kill-switch threshold.
  - **Metrics:** P&L, flattened P&L, Sharpe, drawdown, P&L per volume, markouts at 50 ms, 200 ms, 1 s and 5 s, fill rate, inventory variance and cancel-to-fill ratio.
- Static model mode: `online_estimation = false` keeps the parameters at the served prior while the signals keep updating.
- A fair-value price model for synthetic data (`fair_value=True`): a perp move leaves spot quotes stale until spot trades.
- `research/phase5/`: the CUSUM threshold sweep and the backtest study. Results are in `bench/results/` and `docs/backtest.md`.
- `flowtell-archive --perp-tick/--spot-tick` options for symbols other than BTCUSDT.
- Tests: 10 C++ simulator and quoter tests, a test of the default CUSUM threshold against the previous 30, and 6 Python backtest tests (metric definitions, impact recovery, no look-ahead, determinism, strategy specifications).

### Changed

- **The project is renamed from PulseLOB to Flowtell.**
  - The Python package is `flowtell`, the C++ namespace and include path are `flowtell`, and the command-line tools are `flowtell-*`.
  - Event files use the extension `.ftev` and magic `FTEV`. Files written by earlier versions (`PLEV`) still open.
- The default CUSUM threshold is now 20, chosen by the Phase 5 sweep; math_spec is spec version 0.2.2.
- The README is shorter and leads with measured results.

## [0.4.0] - 2026-11-20

Phase 4: Python bindings, synthetic data with ground truth, and Binance data infrastructure.

### Highlights

- **Python at native speed.** `flowtell.Engine.run` reads NumPy arrays and memory-mapped `.ftev` files without copying and releases the GIL. It processes 1.82 M events/s, against 1.77 M/s for the native C++ driver, and the outputs are byte-identical.
- **Synthetic data with ground truth.** Five scenarios: calm, two-sided noise, lead-lag bursts, regime shift and flash crash. The simulation is exact Ogata thinning in C++, at about 9 M events/s, and every dataset ships with its true intensities and regime parameters.
- **Live Binance recorder.** Records Spot and USD-M perpetual trades and top of book. The USD-M trade stream now lives on the `/market` path, and a silence watchdog catches subscriptions that connect but never send data.
- **Historical archive loader.** Parses data.binance.vision exactly, with no floating point, and verifies SHA-256 checksums. It never fabricates a spot order book.
- **MIT license.**

### Added

- Python engine (`flowtell.Engine`) over every model shape (`default`, `exp3`), estimator (`cholesky`, `potter`) and mode (`inline`, `split`).
  - `run()` reads a NumPy array or a memory-mapped `.ftev` file in place, releases the GIL, and fills pre-allocated output: one Signal per event and, optionally, sampled model states.
  - `step()`, `heartbeat()`, `set_inventory()`, `state()` and `counters()` serve live loops.
  - Batch throughput is 1.82 M events/s, the same as the native driver (1.77 M events/s).
- `flowtell.EngineConfig`, every engine parameter under the key names of the new C++ codec `engine/config_io.hpp`. The bindings, the native tool and the cross-check test all use that codec.
- `flowtell-replay`, a native replay tool shipped in the wheel. Its output equals `Engine.run` byte for byte, which the tests check.
- `flowtell.synth` and `include/flowtell/synth/`: exact Ogata simulation with piecewise parameters and five scenarios (calm, two-sided noise, lead-lag bursts, regime shift, flash crash). Output is `.ftev` plus ground truth (true intensities, segments, jump times). Statistical tests cover time rescaling, stationary counts and an independent intensity recursion.
- `flowtell.data.recorder` (`flowtell-record`), a live recorder for Binance Spot and USD-M perpetual trades and top of book, with endpoints and payloads verified against the live streams.
  - Arrival-time stamps are monotonic and anchored to UTC.
  - Sweeps are merged.
  - Gaps, duplicates, disconnects and silent streams produce status events.
  - Output is a crash-safe streaming `.ftev` file.
  - Tests use mocks and a local WebSocket server, never Binance.
- `flowtell.data.binance_archive` (`flowtell-archive`) and `feed/binance_csv.hpp`, which convert the data.binance.vision CSV archives.
  - Parsing is exact, with no floating point, and the timestamp unit is detected per file.
  - Downloads are cached and verified against SHA-256 checksums.
  - Venues merge deterministically, and heartbeats are inserted on silences.
  - The perp bookTicker window is enforced.
  - The missing spot book is reported as unavailable, not fabricated.
- `docs/data.md`: sources, verified formats, commands and known gaps.
- `LICENSE` (MIT).

### Changed

- The default CUSUM threshold is now 30, an interim conservative value; math_spec is spec version 0.2.1.
- The test simulator is now the public `synth` component.
- `.ftev` gains a streaming writer (`FtevWriter`), crash recovery (`recover_ftev`), and support for empty files.

## [0.3.0] - 2026-11-20

Phase 3: the C++20 engine, its verification suite and real measurements.

### Highlights

- **Fast, allocation-free engine.** Tick-to-quote takes 0.99 µs at the median for the deterministic single-threaded engine, and 0.16 µs on the hot thread of two-core mode (Apple M4). No memory is allocated after start-up, and a counting `operator new` proves it.
- **Verified against first principles.** An independent Python reference computes the whole pipeline from the definitions. On a 496-event stream the engine matches its estimate to 2.9e-14 and every quote, flag and status exactly.
- **Information-form estimator by default.** It is 2.7 times faster and about 300 times more accurate than the square-root (Potter) form, which remains available.
- **Numerical fix.** An idle gap of hours without heartbeats would have cost the square-root update about 25 digits. A full ridge restore with refactorization now handles it.

### Added

- Model engine, header-only, zero allocation after construction, no exceptions or RTTI:
  - `hawkes/kernel.hpp`: exact Erlang-1/2 state recursion with tie batches and the underflow cutoff, psi-form compensators, and the interval Gram matrix of Theorem 7.
  - `hawkes/estimator.hpp`: the discounted least-squares estimator with two back-ends. The information form (stored moment matrix, fresh Cholesky solve per event) is the default; the square-root covariance form (Potter updates) is the spec 0.1.0 design. Both use ridge replenishment and the long-gap full restore.
  - `hawkes/regime.hpp`: the time-rescaling CUSUM with variable forgetting.
  - `hawkes/stability.hpp`: Perron-vector tracking, the exact Collatz–Wielandt row projection, the criticality index and the stationary intensity.
  - `hawkes/forecast.hpp`: horizon forecasts, stationary references, the directional toxicity score and the excess-cascade vector.
  - `hawkes/marks.hpp`, `feed/event_mapper.hpp`: marks and their online normalization; the mapping from trades and book updates to channel features.
  - `control/quoting.hpp`: the Hawkes-adjusted Avellaneda–Stoikov quotes with the Glosten–Milgrom premium, derived pull thresholds, Schmitt triggers with cooldown, the kill switch, requote throttling and tick rounding.
  - `engine/engine.hpp`: the deterministic inline engine and the replay driver. `engine/split_engine.hpp`: the estimator on a second thread, fed through the SPSC ring, with parameters published through `core/seqlock.hpp`.
  - `core/psi.hpp`, `core/linalg.hpp`, `core/fp_env.hpp`: psi functions, deterministic fixed-order linear-algebra kernels, and the flush-to-zero guard.
- Verification: about 60 new GoogleTest cases covering math_spec V1–V11. These include a definition-level Python reference of the whole pipeline (`research/phase3/crosscheck_reference.py`) whose fixture the C++ engine must match, a zero-allocation proof binary, a regime-shift recovery test, stress tests and determinism tests. All run under GCC 13, Clang 18 (ASan+UBSan, TSan) and AppleClang.
- Benchmarks: a Google Benchmark suite and `flowtell_latency`, which reports tick-to-quote distributions, an in-situ component breakdown, the inline-versus-split experiment and open-loop latency. Results are in `docs/benchmarks.md`.
- CI: a job that regenerates the reference fixture and compares it with the committed one.

### Changed

- `docs/math_spec.md` is now spec version 0.2.0 (see its Appendix C). It adds the long-gap rule, heartbeat replenishment, an overflow-free form of one Gram entry, the iteration-free projection, the CUSUM batch rule, E[J^2], and the information-form back-end. It also fixes the exponent in the general stationary-forecast formula.
- `docs/architecture.md` is now document version 0.3.0: memory layout and interface as built, measured threading decision.

## [0.2.0] - 2026-11-20

Phase 2: repository architecture, build system, memory layout and data schemas.

### Highlights

- **One event record everywhere.** A 64-byte `MarketEvent` serves as ring slot, NumPy record and memory-mapped `.ftev` record, so data move from file to engine without copying.
- **Strict build.** A CMake build with presets, dependencies pinned by SHA-256, `-ffp-contract=off` and no fast-math. Every public header compiles standalone with `-fno-exceptions -fno-rtti`.
- **Lock-free SPSC ring.** A push and pop take 7.8 ns, and the ring is checked under ThreadSanitizer.
- **Data finding.** Binance publishes no spot top-of-book archive. This shaped the Phase 4 plan.

### Added

- `docs/architecture.md`: component boundaries and layering, build system, configuration and floating-point policy, memory layout with per-field byte budgets, threading model (inline or split estimator, SPSC rings, seqlock), data schemas verified against Binance archive samples, `.ftev` file format, testing and benchmark methodology.
- CMake build (minimum 3.25) with presets `debug`, `asan`, `tsan`, `release` and `bench`. Dependencies are pinned by SHA-256 (GoogleTest 1.15.2, Google Benchmark 1.9.1, pybind11 2.13.6). Strict warnings, `-ffp-contract=off`, and a refusal to configure with fast-math.
- Header contract: every public header compiles standalone with `-fno-exceptions -fno-rtti`, and `scripts/check_layering.py` enforces component dependencies.
- C++ headers: `core/platform.hpp`, `core/time.hpp`, `core/fixed_point.hpp` (exact e8 decimal parsing), `core/fixed_matrix.hpp` (64-byte-aligned padded containers), `core/model_shape.hpp`, `feed/market_event.hpp` (64-byte `MarketEvent` schema v1 with validation), `feed/spsc_ring.hpp` (wait-free SPSC ring).
- pybind11 module `flowtell._core` (version, schema layout, zero-copy `validate_events`) and Python package `flowtell` (NumPy dtype mirror checked at import, `.ftev` writer and memory-mapped reader), built with scikit-build-core from `pyproject.toml`.
- Tests: 21 GoogleTest cases (also run under ASan+UBSan and TSan) and 7 pytest cases. Baseline micro-benchmarks for `std::exp`, the SPSC ring and event validation.
- CI jobs: C++ on GCC 13, Clang 18 (ASan+UBSan, TSan) and AppleClang arm64; benchmark compile; Python 3.9 and 3.12 on Linux and macOS; clang-format; include layering.

## [0.1.0] - 2026-11-20

Phase 1: mathematical research and formulation.

### Highlights

- **The model.** A marked multivariate Hawkes process with an Erlang kernel bank, whose intensity is linear in its parameters. Every state update is an exact constant-time recursion.
- **An online estimate that equals the batch estimate.** A discounted least-squares estimator gives exactly the batch answer, verified to 6.8e-14. In a controlled experiment it was unbiased, with a lag of about one half-life. Online EM was biased by +0.02 to +0.07 and lagged 2.4 to 3.6 half-lives.
- **Guaranteed stability.** A Collatz–Wielandt certificate with an exact projection keeps the served model sub-critical at every event.
- **Toxicity and quoting.** A directional toxicity score, and Avellaneda–Stoikov quotes with a derived pull threshold and bounded message rate.

### Added

- `docs/math_spec.md` (spec version 0.1.0), the mathematical specification. It covers:
  - a marked multivariate Hawkes model with an Erlang kernel bank for cross-venue lead-lag, and bounded log-concave marks;
  - exact constant-time state recursions and compensators in series-protected form, with tie, out-of-order, underflow and timestamp-precision semantics;
  - an online discounted least-squares estimator that provably equals its batch counterpart, using low-rank interval updates, square-root inverse updates and ridge replenishment to prevent wind-up;
  - time-rescaling CUSUM for adaptive forgetting;
  - a Collatz–Wielandt sub-criticality certificate with an exact row projection, and a non-explosion theorem;
  - a directional toxicity score and Avellaneda–Stoikov quotes re-derived with adverse-selection jumps, a derived quote-pull threshold, and bounds on message rate.
- `research/phase1/validate_math_spec.py`, numerical verification of the spec's claims plus the estimator-comparison experiments.
- CI: markdown lint, offline link check, version consistency, and math validation. A tag-driven release workflow.

[Unreleased]: https://github.com/CodeByRachit/Flowtell/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/CodeByRachit/Flowtell/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/CodeByRachit/Flowtell/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/CodeByRachit/Flowtell/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/CodeByRachit/Flowtell/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/CodeByRachit/Flowtell/releases/tag/v0.1.0

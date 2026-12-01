import numpy as np
import pytest

import flowtell as ft
from flowtell import backtest as bt
from flowtell import synth
from flowtell.config import coord


@pytest.fixture(scope="module")
def lead_lag():
    return synth.generate("lead_lag", seed=2, fair_value=True, horizon_s=300.0).events


def test_metrics_definitions():
    events = np.concatenate([ft.book_top(1_000_000_000, 1, 9_999_000_000, 10**8, 10_001_000_000, 10**8),
                             ft.book_top(1_100_000_000, 1, 10_009_000_000, 10**8, 10_011_000_000, 10**8)])
    res = {
        "fills": {"t_exchange_ns": np.array([1_000_000_000, 1_000_000_000]), "t_local_ns": np.array([0, 0]),
                  "px_e8": np.array([10_000_000_000, 10_000_000_000]), "qty_e8": np.array([10**8, 10**8]),
                  "side": np.array([1, -1], dtype=np.int8), "fee": np.zeros(2)},
        "samples": {"t_local_ns": np.arange(4) * 10**9, "mid": np.full(4, 100.0), "inventory": np.array([0, 1, 0, 0.]),
                    "cash": np.zeros(4), "pnl": np.array([0.0, 2.0, -1.0, 1.0])},
        "stats": {"pnl": 1.0, "pnl_flattened": 0.9, "volume": 2.0, "notional": 200.0, "orders": 4, "cancels": 6,
                  "cancel_race_fills": 0, "rejects": 0},
    }
    m = bt.metrics(res, events, bt.SimSettings(quote_instrument=1))
    assert m["max_drawdown"] == 3.0                       # peak 2.0 to trough -1.0
    assert m["pnl_per_volume_bps"] == pytest.approx(50.0)  # 1 / 200 * 1e4
    assert m["cancel_to_fill"] == 3.0 and m["fill_ratio"] == 0.5
    # The mid rises 0.10 by +200 ms: the buy marks out +10 bps, the sell -10 bps; the average is 0.
    assert m["markout_200ms_bps"] == pytest.approx(0.0)
    assert m["markout_50ms_bps"] == pytest.approx(0.0)


def test_calibration_recovers_known_impact():
    # Fair-value model: 0.05 per perp trade, 0.01 per spot trade.
    ev = synth.generate("calm", seed=3, fair_value=True, horizon_s=900.0).events
    cal = bt.calibrate(ev, ft.EngineConfig.default(), bt.SimSettings())
    assert cal.jump_benign[:2] == pytest.approx([0.05, 0.05], rel=0.2)
    assert cal.jump_benign[2:] == pytest.approx([0.01, 0.01], rel=0.3)
    assert cal.k > 0 and cal.sigma2 > cal.sigma_w2 > 0 and cal.rho_crit >= 1.0


def test_no_look_ahead(lead_lag):
    train, test = bt.split(lead_lag, 0.3)
    assert train["ts_local_ns"][-1] <= test["ts_local_ns"][0]
    cal_a = bt.calibrate(train, ft.EngineConfig.default(), bt.SimSettings())
    altered = test.copy()
    altered["px0_e8"] += 1_000_000_000  # rewrite the future: calibration must not change
    altered["px1_e8"] += 1_000_000_000
    cal_b = bt.calibrate(bt.split(np.concatenate([train, altered]), 0.3)[0], ft.EngineConfig.default(), bt.SimSettings())
    assert cal_a.to_dict() == cal_b.to_dict()


def test_strategies_share_the_execution_model_and_are_deterministic(lead_lag):
    sim = bt.SimSettings(q_max=0.05)
    cal_a, res_a = bt.run_strategies(lead_lag, sim=sim)
    _, res_b = bt.run_strategies(lead_lag, sim=sim)
    assert [r.strategy for r in res_a] == list(bt.STRATEGIES)
    for a, b in zip(res_a, res_b):
        assert a.stats == b.stats
        assert np.array_equal(a.fills["px_e8"], b.fills["px_e8"])
        assert np.all(np.abs(a.samples["inventory"]) <= sim.q_max + 1e-12)
        assert all(np.isfinite(v) for k, v in a.metrics.items() if k not in ("cancel_to_fill",))
        assert a.stats["fills"] > 0


def test_strategy_specs():
    base = ft.EngineConfig.default()
    ev = synth.generate("calm", seed=1, fair_value=True, horizon_s=200.0).events
    sim = bt.SimSettings()
    cal = bt.calibrate(bt.split(ev)[0], base, sim)
    single = ft.EngineConfig.from_text("\n".join(f"{k} " + " ".join(repr(x) for x in v) for k, v in
                                                 bt.strategy_spec("static_single", base, cal, sim)["config"].items()))
    assert not single.online_estimation
    # No cross-venue excitation: spot rows have zero weight on perp sources and vice versa.
    for q in range(4):
        assert single.theta0[2, coord("default", 0, q)] == 0.0
        assert single.theta0[0, coord("default", 2, q)] == 0.0
    assert single.jump_benign[0] == 0.0 and single.jump_benign[1] == 0.0
    online = bt.strategy_spec("online", base, cal, sim)["config"]
    assert online["online_estimation"] == [1.0] and online["rho_crit"] == [cal.rho_crit]
    with pytest.raises(ValueError):
        bt.strategy_spec("martingale", base, cal, sim)


def test_static_engine_parameters_do_not_move():
    ev = synth.generate("regime_shift", seed=1, horizon_s=120.0).events
    eng = ft.Engine(ft.EngineConfig.default(online_estimation=False))
    first = eng.state()["theta_hat"]
    eng.run(ev)
    assert np.array_equal(first, eng.state()["theta_hat"])
    assert eng.counters()["model_steps"] > 1000

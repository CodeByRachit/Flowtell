#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

#include "flowtell/engine/engine.hpp"
#include "flowtell/sim/quoters.hpp"
#include "flowtell/sim/simulator.hpp"
#include "hawkes_sim.hpp"
#include "test_config.hpp"

namespace {

using namespace flowtell;
using feed::MarketEvent;
using sim::Quote;

constexpr std::int64_t T0 = 1'000'000'000'000;
constexpr std::int64_t TICK = 1'000'000;     // 0.01
constexpr std::int64_t PX = 10'000'000'000;  // 100.00

MarketEvent book(std::int64_t t, std::int64_t bid, std::int64_t bq, std::int64_t ask, std::int64_t aq) {
  MarketEvent e{};
  e.ts_exchange_ns = t;
  e.ts_local_ns = t;
  e.px0_e8 = bid;
  e.qty0_e8 = bq;
  e.px1_e8 = ask;
  e.qty1_e8 = aq;
  e.instrument = 1;
  e.kind = feed::EventKind::BookTop;
  return e;
}

// side: Sell aggressor hits bids, Buy aggressor lifts asks. first/last: sweep prices.
MarketEvent trade(std::int64_t t, feed::Side side, std::int64_t first, std::int64_t last, std::int64_t qty) {
  MarketEvent e{};
  e.ts_exchange_ns = t;
  e.ts_local_ns = t;
  e.px1_e8 = first;
  e.px0_e8 = last;
  e.qty0_e8 = qty;
  e.count = 1;
  e.instrument = 1;
  e.kind = feed::EventKind::Trade;
  e.flags = feed::event_flags::make(side, feed::TsResolution::Nanosecond);
  return e;
}

// A quoter that quotes a fixed bid (and no ask) from a given local time, optionally withdrawing later.
struct Scripted {
  std::function<Quote(std::int64_t)> f;
  void on_event(const MarketEvent& e, double, Quote& q) { q = f(e.ts_local_ns); }
};

sim::SimConfig cfg() {
  sim::SimConfig c{};
  c.quote_instrument = 1;
  c.order_latency_ns = 1'000'000;
  c.cancel_latency_ns = 1'000'000;
  c.quote_size_e8 = 100'000'000;  // 1 unit
  c.q_max = 10.0;
  c.maker_fee_bps = -1.0;  // 1 bp rebate
  c.sample_ns = 1'000'000;
  return c;
}

Scripted bid_at(std::int64_t px) {
  return Scripted{[px](std::int64_t) { return Quote{px, 0}; }};
}

TEST(Simulator, JoiningTheBestQueuesBehindDisplayedSize) {
  sim::Simulator s(cfg());
  auto q = bid_at(PX);
  std::vector<MarketEvent> ev = {
      book(T0, PX, 300'000'000, PX + TICK, 100'000'000),              // 3 units displayed at our price
      book(T0 + 2'000'000, PX, 300'000'000, PX + TICK, 100'000'000),  // order active (arrived at T0 + 1 ms)
      trade(T0 + 3'000'000, feed::Side::Sell, PX, PX, 200'000'000),   // 2 units: queue 3 -> 1, no fill
      trade(T0 + 4'000'000, feed::Side::Sell, PX, PX, 150'000'000),   // 1.5 units: 0.5 fills us
  };
  s.run(ev, q);
  ASSERT_EQ(s.fills().size(), 1U);
  EXPECT_EQ(s.fills()[0].qty_e8, 50'000'000);
  EXPECT_EQ(s.fills()[0].px_e8, PX);
  EXPECT_EQ(s.fills()[0].side, 1);
  EXPECT_DOUBLE_EQ(s.inventory(), 0.5);
  // Cash: paid 0.5 * 100 and received a 1 bp rebate.
  EXPECT_NEAR(s.stats().final_cash, -50.0 + 50.0 * 1e-4, 1e-12);
}

TEST(Simulator, ImprovingTheBestIsFirstInLine) {
  sim::Simulator s(cfg());
  auto q = bid_at(PX + TICK);  // inside the spread
  std::vector<MarketEvent> ev = {
      book(T0, PX, 300'000'000, PX + 3 * TICK, 100'000'000),
      book(T0 + 2'000'000, PX, 300'000'000, PX + 3 * TICK, 100'000'000),
      trade(T0 + 3'000'000, feed::Side::Sell, PX, PX,
            40'000'000),  // a sell at 100.00 would hit our 100.01 first
  };
  s.run(ev, q);
  ASSERT_EQ(s.fills().size(), 1U);
  EXPECT_EQ(s.fills()[0].qty_e8, 40'000'000);
}

TEST(Simulator, SweepThroughOurLevelFillsFully) {
  sim::Simulator s(cfg());
  auto q = bid_at(PX - TICK);  // one level below the best: depth unknown
  std::vector<MarketEvent> ev = {
      book(T0, PX, 300'000'000, PX + TICK, 100'000'000),
      book(T0 + 2'000'000, PX, 300'000'000, PX + TICK, 100'000'000),
      trade(T0 + 3'000'000, feed::Side::Sell, PX, PX, 300'000'000),  // eats the best level only: no fill
      trade(T0 + 4'000'000, feed::Side::Sell, PX, PX - 2 * TICK, 900'000'000),  // sweeps through our level
  };
  s.run(ev, q);
  ASSERT_EQ(s.fills().size(), 1U);
  EXPECT_EQ(s.fills()[0].qty_e8, 100'000'000);
}

TEST(Simulator, NoFillBeforeTheOrderArrivesAndCancelRaces) {
  // The order is sent at T0 (arrives T0 + 1 ms); a trade at T0 + 0.5 ms cannot fill it.
  sim::Simulator s(cfg());
  auto q = Scripted{[](std::int64_t t) { return t < T0 + 5'000'000 ? Quote{PX + TICK, 0} : Quote{}; }};
  std::vector<MarketEvent> ev = {
      book(T0, PX, 300'000'000, PX + 3 * TICK, 100'000'000),
      trade(T0 + 500'000, feed::Side::Sell, PX, PX, 50'000'000),  // before arrival: no fill
      book(T0 + 2'000'000, PX, 300'000'000, PX + 3 * TICK, 100'000'000),
      book(T0 + 5'000'000, PX, 300'000'000, PX + 3 * TICK,
           100'000'000),  // quoter withdraws: cancel effective at +6 ms
      trade(T0 + 5'500'000, feed::Side::Sell, PX, PX, 30'000'000),  // inside the cancel race: fills
      trade(T0 + 6'500'000, feed::Side::Sell, PX, PX, 30'000'000),  // after the cancel: no fill
  };
  s.run(ev, q);
  ASSERT_EQ(s.fills().size(), 1U);
  EXPECT_EQ(s.fills()[0].t_exchange_ns, T0 + 5'500'000);
  EXPECT_EQ(s.stats().cancel_race_fills, 1U);
  EXPECT_EQ(s.stats().cancels, 1U);
}

TEST(Simulator, PostOnlyOrdersThatWouldCrossAreRejected) {
  sim::Simulator s(cfg());
  auto q = bid_at(PX + TICK);
  std::vector<MarketEvent> ev = {
      book(T0, PX, 300'000'000, PX + 2 * TICK, 100'000'000),
      book(T0 + 500'000, PX, 300'000'000, PX + TICK,
           100'000'000),  // ask moved onto our price before we arrive
      book(T0 + 2'000'000, PX, 300'000'000, PX + TICK, 100'000'000),
  };
  s.run(ev, q);
  EXPECT_GE(s.stats().rejects, 1U);
  EXPECT_TRUE(s.fills().empty());
}

TEST(Simulator, InventoryLimitCapsFills) {
  auto c = cfg();
  c.q_max = 0.3;
  sim::Simulator s(c);
  auto q = bid_at(PX + TICK);
  std::vector<MarketEvent> ev = {book(T0, PX, 300'000'000, PX + 3 * TICK, 100'000'000)};
  for (int k = 0; k < 10; ++k) {
    ev.push_back(book(T0 + 2'000'000 + k * 3'000'000, PX, 300'000'000, PX + 3 * TICK, 100'000'000));
    ev.push_back(trade(T0 + 3'000'000 + k * 3'000'000, feed::Side::Sell, PX, PX, 100'000'000));
  }
  s.run(ev, q);
  EXPECT_LE(s.inventory(), 0.3 + 1e-12);
  EXPECT_NEAR(s.inventory(), 0.3, 1e-12);
}

TEST(Simulator, MarkToMarketIsCashPlusInventoryAtMid) {
  sim::Simulator s(cfg());
  auto q = bid_at(PX + TICK);
  std::vector<MarketEvent> ev = {
      book(T0, PX, 300'000'000, PX + 3 * TICK, 100'000'000),
      book(T0 + 2'000'000, PX, 300'000'000, PX + 3 * TICK, 100'000'000),
      trade(T0 + 3'000'000, feed::Side::Sell, PX, PX, 100'000'000),
      book(T0 + 4'000'000, PX + 10 * TICK, 300'000'000, PX + 12 * TICK, 100'000'000),  // mid 100.11
  };
  s.run(ev, q);
  const auto& st = s.stats();
  EXPECT_NEAR(st.pnl, st.final_cash + st.final_inventory * 100.11, 1e-9);
  EXPECT_NEAR(st.pnl, 0.10 + 100.01 * 1e-4, 1e-9);  // bought at 100.01, marked at 100.11, plus rebate
  for (const auto& smp : s.samples()) {
    EXPECT_NEAR(smp.pnl, smp.cash + smp.inventory * smp.mid, 1e-9);
  }
}

TEST(Quoters, NaiveAsMatchesTheClosedForm) {
  sim::AsParams p{};
  p.tick_e8 = TICK;
  p.sigma2 = 0.04;
  sim::NaiveAs as(p);
  Quote q{};
  as.on_event(book(T0, PX, 100'000'000, PX + 2 * TICK, 100'000'000), 0.05, q);
  const double half = 0.5 * p.gamma * p.sigma2 * p.horizon_s + std::log1p(p.gamma / p.k) / p.gamma;
  const double r = 100.01 - 0.05 * p.gamma * p.sigma2 * p.horizon_s;
  EXPECT_EQ(q.ask_px_e8, control::round_ask_e8(r + half, TICK));
  EXPECT_EQ(q.bid_px_e8, control::round_bid_e8(r - half, TICK));
}

TEST(Quoters, VpinMeasuresBucketImbalanceAndPulls) {
  sim::AsParams p{};
  p.tick_e8 = TICK;
  sim::VpinParams v{};
  v.bucket_volume = 1.0;
  v.buckets = 4;
  v.pull_threshold = 0.9;
  sim::VpinAs as(p, v);
  Quote q{};
  as.on_event(book(T0, PX, 100'000'000, PX + 2 * TICK, 100'000'000), 0.0, q);
  // Two balanced buckets (imbalance 0), then two one-sided buckets (imbalance 1): VPIN = 0.5.
  for (int k = 0; k < 2; ++k) {
    as.on_event(trade(T0 + 1 + 2 * k, feed::Side::Buy, PX + 2 * TICK, PX + 2 * TICK, 50'000'000), 0.0, q);
    as.on_event(trade(T0 + 2 + 2 * k, feed::Side::Sell, PX, PX, 50'000'000), 0.0, q);
  }
  as.on_event(trade(T0 + 10, feed::Side::Buy, PX + 2 * TICK, PX + 2 * TICK, 200'000'000), 0.0, q);
  EXPECT_DOUBLE_EQ(as.value(), 0.5);
  EXPECT_NE(q.ask_px_e8, 0);
  as.on_event(trade(T0 + 20, feed::Side::Buy, PX + 2 * TICK, PX + 2 * TICK, 200'000'000), 0.0, q);
  EXPECT_DOUBLE_EQ(as.value(), 1.0);  // window of 4 buckets, all one-sided: pull
  as.on_event(book(T0 + 30'000'000, PX, 100'000'000, PX + 2 * TICK, 100'000'000), 0.0, q);
  EXPECT_EQ(q.ask_px_e8, 0);
  EXPECT_EQ(q.bid_px_e8, 0);
}

TEST(Simulator, EngineStrategiesRunDeterministically) {
  auto c = testkit::default_engine_config();
  testkit::Rng rng(5);
  testkit::HawkesSimulator<testkit::Shape> sim_(testkit::default_beta(), testkit::ground_truth_theta(0.3));
  testkit::StreamOptions opt{};
  opt.fair_value = true;
  const auto ev = testkit::to_market_events(sim_.simulate(60.0, rng), rng, opt);
  auto run = [&](bool online) {
    auto cfg2 = c;
    cfg2.model.online_estimation = online;
    auto eng = std::make_unique<engine::Engine<testkit::Shape>>(cfg2);
    sim::EngineQuoter<engine::Engine<testkit::Shape>> q(*eng);
    sim::SimConfig sc = cfg();
    sc.quote_size_e8 = 1'000'000;
    sc.q_max = 0.05;
    auto s = std::make_unique<sim::Simulator>(sc);
    s->run(ev, q);
    // Static models never move their parameters.
    if (!online) {
      auto fresh = std::make_unique<engine::Engine<testkit::Shape>>(cfg2);
      EXPECT_EQ(0, std::memcmp(&eng->model().served().theta, &fresh->model().served().theta,
                               sizeof(fresh->model().served().theta)));
    }
    return std::make_pair(s->stats(), s->fills().size());
  };
  for (bool online : {true, false}) {
    const auto a = run(online);
    const auto b = run(online);
    EXPECT_EQ(a.first.pnl, b.first.pnl);
    EXPECT_EQ(a.second, b.second);
    EXPECT_GT(a.second, 0U);
    EXPECT_LE(std::fabs(a.first.final_inventory), 0.05 + 1e-12);
  }
}

}  // namespace

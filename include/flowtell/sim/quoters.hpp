#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "flowtell/control/quoting.hpp"
#include "flowtell/core/time.hpp"
#include "flowtell/feed/market_event.hpp"
#include "flowtell/sim/simulator.hpp"

namespace flowtell::sim {

// Quoting parameters shared by every strategy, so the comparison is apples to apples.
struct AsParams {
  std::uint16_t quote_instrument = 1;
  std::int64_t tick_e8 = 1'000'000;
  double gamma = 0.05;       // CARA risk aversion (1 / currency)
  double k = 2.0;            // fill-probability decay (1 / currency)
  double horizon_s = 1.0;    // T_h
  double sigma2 = 0.5;       // mid variance rate (currency^2 / s), calibrated on the training window
  double q_max = 0.1;        // inventory limit (asset units)
  double delta_max = 2.0;    // largest quoting distance (currency)
  double requote_s = 0.005;  // c_rq
};

// Rounds and clamps a quote pair: asks up and bids down to the tick, post-only against the
// current book, inventory limits (no bid at +q_max, no ask at -q_max).
struct QuoteShaper {
  std::int64_t bid_px = 0;
  std::int64_t ask_px = 0;
  bool have_book = false;

  void on_book(const feed::MarketEvent& e, std::uint16_t inst) {
    if (e.kind == feed::EventKind::BookTop && e.instrument == inst) {
      bid_px = e.bid_px_e8();
      ask_px = e.ask_px_e8();
      have_book = true;
    }
  }
  double mid() const { return 0.5 * (static_cast<double>(bid_px) + static_cast<double>(ask_px)) / 1e8; }

  Quote shape(double bid, double ask, double inventory, const AsParams& p, bool quote_bid,
              bool quote_ask) const {
    Quote q{};
    if (!have_book) {
      return q;
    }
    if (quote_ask && inventory > -p.q_max) {
      const std::int64_t a = control::round_ask_e8(ask, p.tick_e8);
      q.ask_px_e8 = std::max(a, bid_px + p.tick_e8);
    }
    if (quote_bid && inventory < p.q_max) {
      const std::int64_t b = control::round_bid_e8(bid, p.tick_e8);
      q.bid_px_e8 = std::max<std::int64_t>(0, std::min(b, ask_px - p.tick_e8));
    }
    return q;
  }
};

// Strategy 1: Avellaneda-Stoikov with a constant variance and no flow information.
class NaiveAs {
 public:
  explicit NaiveAs(const AsParams& p) : p_(p) {}

  void on_event(const feed::MarketEvent& e, double inventory, Quote& out) {
    shaper_.on_book(e, p_.quote_instrument);
    const double half = std::fmin(half_spread(1.0), p_.delta_max);
    const double r = shaper_.mid() - inventory * p_.gamma * p_.sigma2 * p_.horizon_s;
    throttle(e.ts_local_ns, shaper_.shape(r - half, r + half, inventory, p_, true, true), out);
  }

 protected:
  double half_spread(double widen) const {
    return widen * (0.5 * p_.gamma * p_.sigma2 * p_.horizon_s + std::log1p(p_.gamma / p_.k) / p_.gamma);
  }
  void throttle(core::TimestampNs t, const Quote& want, Quote& out) {
    const auto rq = static_cast<core::DurationNs>(std::llround(p_.requote_s * 1e9));
    out.bid_px_e8 = bid_.update(t, want.bid_px_e8, rq);
    out.ask_px_e8 = ask_.update(t, want.ask_px_e8, rq);
  }

  AsParams p_;
  QuoteShaper shaper_{};
  control::Throttle bid_{};
  control::Throttle ask_{};
};

// Strategy 2: Avellaneda-Stoikov with the VPIN defense (Easley, Lopez de Prado and O'Hara, 2012):
// trades on the quoting instrument fill volume buckets of size V; VPIN is the mean of
// |V_buy - V_sell| / V over the last n buckets (aggressor side is known, so no bulk
// classification is needed). The half-spread is multiplied by (1 + widen * VPIN) and both sides
// are pulled while VPIN >= pull_threshold (calibrated as a quantile on the training window).
struct VpinParams {
  double bucket_volume = 1.0;  // asset units
  std::size_t buckets = 50;
  double widen = 2.0;
  double pull_threshold = 1.0;  // > 1 disables pulling
};

class VpinAs : public NaiveAs {
 public:
  VpinAs(const AsParams& p, const VpinParams& v) : NaiveAs(p), v_(v) {}

  void on_event(const feed::MarketEvent& e, double inventory, Quote& out) {
    shaper_.on_book(e, p_.quote_instrument);
    if (e.kind == feed::EventKind::Trade && e.instrument == p_.quote_instrument) {
      add_volume(static_cast<double>(e.trade_qty_e8()) / 1e8, e.side() == feed::Side::Buy);
    }
    const double vpin = value();
    const bool pull = vpin >= v_.pull_threshold;
    const double half = std::fmin(half_spread(1.0 + v_.widen * vpin), p_.delta_max);
    const double r = shaper_.mid() - inventory * p_.gamma * p_.sigma2 * p_.horizon_s;
    throttle(e.ts_local_ns, shaper_.shape(r - half, r + half, inventory, p_, !pull, !pull), out);
  }

  // Mean order imbalance over the completed buckets (0 until the first bucket completes).
  double value() const { return filled_ == 0 ? 0.0 : sum_ / static_cast<double>(filled_); }

 private:
  static constexpr std::size_t kMaxBuckets = 512;

  void add_volume(double qty, bool buy) {
    while (qty > 0.0) {
      const double room = v_.bucket_volume - (cur_buy_ + cur_sell_);
      const double take = std::fmin(room, qty);
      (buy ? cur_buy_ : cur_sell_) += take;
      qty -= take;
      if (cur_buy_ + cur_sell_ >= v_.bucket_volume * (1.0 - 1e-12)) {
        const double imb = std::fabs(cur_buy_ - cur_sell_) / v_.bucket_volume;
        const std::size_t n = v_.buckets < kMaxBuckets ? v_.buckets : kMaxBuckets;
        if (filled_ == n) {
          sum_ -= ring_[head_];
        } else {
          ++filled_;
        }
        ring_[head_] = imb;
        sum_ += imb;
        head_ = (head_ + 1) % n;
        cur_buy_ = 0.0;
        cur_sell_ = 0.0;
      }
    }
  }

  VpinParams v_;
  std::array<double, kMaxBuckets> ring_{};
  std::size_t head_ = 0;
  std::size_t filled_ = 0;
  double sum_ = 0.0;
  double cur_buy_ = 0.0;
  double cur_sell_ = 0.0;
};

// Strategies 3-5: the Flowtell engine (static or online parameters, single or cross venue) as a
// quoter. The engine runs the full per-event algorithm and its own control law; the simulator
// feeds it the inventory.
template <class EngineT>
class EngineQuoter {
 public:
  explicit EngineQuoter(EngineT& engine) : engine_(engine) {}

  void on_event(const feed::MarketEvent& e, double inventory, Quote& out) {
    engine_.set_inventory(inventory);
    engine_.on_event(e);
    out.bid_px_e8 = engine_.signal().bid_px_e8;
    out.ask_px_e8 = engine_.signal().ask_px_e8;
  }

 private:
  EngineT& engine_;
};

}  // namespace flowtell::sim

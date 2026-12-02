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

// Fair value of the quoting instrument from the leading venue: F = lead mid + basis, where the basis
// is an exponentially weighted average (time half-life) of quote mid - lead mid. When the lead venue
// moves, F moves at once, while the quote venue's own mid catches up later; quoting around F instead
// of the stale quote mid is the standard lead-lag defense. weight in [0, 1] blends: the reference is
// quote mid + weight * (F - quote mid).
struct FairValueParams {
  std::uint16_t lead_instrument = 0;
  double half_life_s = 60.0;
  double weight = 1.0;
};

class FairValue {
 public:
  FairValue() = default;
  FairValue(const FairValueParams& p, std::uint16_t quote_instrument) : p_(p), quote_(quote_instrument) {}

  void on_event(const feed::MarketEvent& e) {
    if (e.kind != feed::EventKind::BookTop) {
      return;
    }
    const double mid = 0.5 * (static_cast<double>(e.bid_px_e8()) + static_cast<double>(e.ask_px_e8())) / 1e8;
    if (e.instrument == p_.lead_instrument) {
      lead_mid_ = mid;
      have_lead_ = true;
    } else if (e.instrument == quote_) {
      quote_mid_ = mid;
      have_quote_ = true;
    } else {
      return;
    }
    if (!(have_lead_ && have_quote_)) {
      return;
    }
    const double gap = quote_mid_ - lead_mid_;
    if (!init_) {
      basis_ = gap;
      init_ = true;
    } else if (e.ts_local_ns > t_last_) {
      const double dt = static_cast<double>(e.ts_local_ns - t_last_) / 1e9;
      basis_ += -std::expm1(-0.6931471805599453 * dt / p_.half_life_s) * (gap - basis_);
    }
    t_last_ = e.ts_local_ns;
  }

  bool ready() const { return init_; }
  // Reference price offset from the quote venue's mid (0 until both venues have quoted).
  double offset() const { return init_ ? p_.weight * (lead_mid_ + basis_ - quote_mid_) : 0.0; }
  double basis() const { return basis_; }

 private:
  FairValueParams p_{};
  std::uint16_t quote_ = 1;
  double lead_mid_ = 0.0;
  double quote_mid_ = 0.0;
  double basis_ = 0.0;
  bool have_lead_ = false;
  bool have_quote_ = false;
  bool init_ = false;
  core::TimestampNs t_last_ = 0;
};

// Avellaneda-Stoikov around the lead-venue fair value instead of the quote venue's mid.
class FairValueAs : public NaiveAs {
 public:
  FairValueAs(const AsParams& p, const FairValueParams& f) : NaiveAs(p), fv_(f, p.quote_instrument) {}

  void on_event(const feed::MarketEvent& e, double inventory, Quote& out) {
    shaper_.on_book(e, p_.quote_instrument);
    fv_.on_event(e);
    const double half = std::fmin(half_spread(1.0), p_.delta_max);
    const double r = shaper_.mid() + fv_.offset() - inventory * p_.gamma * p_.sigma2 * p_.horizon_s;
    throttle(e.ts_local_ns, shaper_.shape(r - half, r + half, inventory, p_, true, true), out);
  }

  const FairValue& fair_value() const { return fv_; }

 private:
  FairValue fv_;
};

// Strategies 3-5: the Flowtell engine (static or online parameters, single or cross venue) as a
// quoter. The engine runs the full per-event algorithm and its own control law; the simulator
// feeds it the inventory.
//
// With a fair value, the engine's quotes (built around the quote venue's mid) are shifted by the
// fair-value offset in whole ticks and clamped post-only; pulls and the kill switch are unchanged.
template <class EngineT>
class EngineQuoter {
 public:
  explicit EngineQuoter(EngineT& engine) : engine_(engine) {}
  EngineQuoter(EngineT& engine, const FairValueParams& f, std::uint16_t quote_instrument,
               std::int64_t tick_e8)
      : engine_(engine),
        fv_(f, quote_instrument),
        use_fv_(true),
        quote_(quote_instrument),
        tick_e8_(tick_e8) {}

  void on_event(const feed::MarketEvent& e, double inventory, Quote& out) {
    engine_.set_inventory(inventory);
    engine_.on_event(e);
    out.bid_px_e8 = engine_.signal().bid_px_e8;
    out.ask_px_e8 = engine_.signal().ask_px_e8;
    if (!use_fv_) {
      return;
    }
    fv_.on_event(e);
    shaper_.on_book(e, quote_);
    if (!shaper_.have_book) {
      return;
    }
    const std::int64_t shift = std::llround(fv_.offset() * 1e8 / static_cast<double>(tick_e8_)) * tick_e8_;
    if (out.bid_px_e8 > 0) {
      out.bid_px_e8 = std::max<std::int64_t>(0, std::min(out.bid_px_e8 + shift, shaper_.ask_px - tick_e8_));
    }
    if (out.ask_px_e8 > 0) {
      out.ask_px_e8 = std::max(out.ask_px_e8 + shift, shaper_.bid_px + tick_e8_);
    }
  }

 private:
  EngineT& engine_;
  FairValue fv_{};
  QuoteShaper shaper_{};
  bool use_fv_ = false;
  std::uint16_t quote_ = 1;
  std::int64_t tick_e8_ = 1;
};

}  // namespace flowtell::sim

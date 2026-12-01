#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "flowtell/core/time.hpp"
#include "flowtell/feed/market_event.hpp"

namespace flowtell::sim {

// Event-driven market-making simulator (docs/backtest.md). It replays a MarketEvent stream in
// arrival order (ts_local_ns), asks a quoter for bid/ask prices after every event, and simulates
// the life of the resulting post-only orders on the quoting instrument:
//
// * Two clocks. The quoter decides at local time t. An order reaches the exchange at
//   t + order_latency (exchange time); a cancel takes effect at t + cancel_latency. Market events
//   carry their exchange time, so a trade can fill an order only if it happened after the order
//   arrived and before its cancel took effect: cancel races are real.
// * Queue position from top-of-book data. An order joining the best level queues behind the
//   displayed size; an order improving the best is first. Only trades at our price advance the
//   queue (Pessimistic) or, with QueueModel::Proportional, displayed-size decreases do too. An
//   order resting below the best gets its queue position when its level becomes best.
// * Fills. A trade fills us at our price: fully if the sweep went through or past our level, or
//   up to the size left after the queue ahead of us. Simulated orders do not change the
//   historical book (small-size approximation).
// * Accounting. Maker fee (negative = rebate) on every fill; inventory limits cap order sizes;
//   mark to market at the quoting instrument's mid on a fixed local-time grid.

enum class QueueModel : std::uint8_t { Pessimistic = 0, Proportional = 1 };

struct SimConfig {
  std::uint16_t quote_instrument = 1;
  std::int64_t order_latency_ns = 2'000'000;
  std::int64_t cancel_latency_ns = 2'000'000;
  std::int64_t quote_size_e8 = 1'000'000;  // order size in e8 units of the asset
  double q_max = 0.1;                      // |inventory| limit in asset units
  double maker_fee_bps = 0.0;              // negative = rebate
  double taker_fee_bps = 5.0;              // used only to flatten the position at the end
  QueueModel queue = QueueModel::Pessimistic;
  std::int64_t sample_ns = 1'000'000'000;  // mark-to-market grid (local time)
};

struct Fill {
  std::int64_t t_exchange_ns;
  std::int64_t t_local_ns;  // when the fill becomes known (the trade's arrival)
  std::int64_t px_e8;
  std::int64_t qty_e8;
  std::int8_t side;  // +1 we bought (bid filled), -1 we sold (ask filled)
  double fee;        // in quote currency (negative = rebate received)
};

struct Sample {
  std::int64_t t_local_ns;
  double mid;
  double inventory;
  double cash;
  double pnl;  // cash + inventory * mid
};

struct SimStats {
  std::uint64_t orders = 0;   // orders sent
  std::uint64_t cancels = 0;  // cancels sent
  std::uint64_t rejects = 0;  // post-only orders that would have crossed on arrival
  std::uint64_t fills = 0;
  std::uint64_t cancel_race_fills = 0;  // fills between a cancel request and its effect
  double volume = 0.0;                  // traded quantity (asset units)
  double notional = 0.0;                // traded notional (quote currency)
  double fees = 0.0;
  double final_inventory = 0.0;
  double final_cash = 0.0;
  double final_mid = 0.0;
  double pnl = 0.0;            // marked at the final mid
  double pnl_flattened = 0.0;  // after crossing the spread to flat with the taker fee
};

// A quoter is called after every event with the event and the current inventory (asset units);
// it writes the desired bid and ask prices in e8 (0 = no quote on that side).
struct Quote {
  std::int64_t bid_px_e8 = 0;
  std::int64_t ask_px_e8 = 0;
};

class Simulator {
 public:
  explicit Simulator(const SimConfig& cfg) : cfg_(cfg) {}

  template <class Quoter>
  void run(std::span<const feed::MarketEvent> events, Quoter& quoter) {
    fills_.reserve(fills_.size() + 1024);
    for (const feed::MarketEvent& e : events) {
      step(e, quoter);
    }
    finish();
  }

  const std::vector<Fill>& fills() const noexcept { return fills_; }
  const std::vector<Sample>& samples() const noexcept { return samples_; }
  const SimStats& stats() const noexcept { return stats_; }
  double inventory() const noexcept { return inventory_; }

  template <class Quoter>
  void step(const feed::MarketEvent& e, Quoter& quoter) {
    const bool ours = e.instrument == cfg_.quote_instrument &&
                      (e.kind == feed::EventKind::Trade || e.kind == feed::EventKind::BookTop);
    if (ours) {
      exchange_side(e);
    }
    sample_until(e.ts_local_ns);
    Quote q{};
    quoter.on_event(e, inventory_, q);
    manage(e.ts_local_ns, q);
    last_local_ = e.ts_local_ns;
  }

  void finish() {
    sample_until(last_local_ + 1);
    stats_.final_inventory = inventory_;
    stats_.final_cash = cash_;
    stats_.final_mid = mid_;
    stats_.pnl = cash_ + inventory_ * mid_;
    // Flatten at the touch with the taker fee: sell at the bid, buy at the ask.
    const double exit_px = inventory_ > 0 ? bid_ : ask_;
    const double notional = std::fabs(inventory_) * exit_px;
    stats_.pnl_flattened = cash_ + inventory_ * exit_px - notional * cfg_.taker_fee_bps * 1e-4;
  }

 private:
  struct Order {
    bool live = false;         // sent and not yet cancelled at the exchange
    bool active = false;       // arrived at the exchange
    bool queue_known = false;  // queue position established (order at or above the best)
    std::int8_t side = 0;
    std::int64_t px = 0;
    std::int64_t remaining = 0;
    std::int64_t arrive_at = 0;                                         // exchange time of arrival
    std::int64_t cancel_at = std::numeric_limits<std::int64_t>::max();  // exchange time cancel takes effect
    double ahead = 0.0;                                                 // displayed quantity ahead of us (e8)
  };

  static constexpr std::size_t kSlots = 2;  // per side: the working order and one being cancelled

  static double e8(std::int64_t v) noexcept { return static_cast<double>(v) / 1e8; }

  void book_update(const feed::MarketEvent& e) {
    const std::int64_t old_bid = bid_px_;
    const std::int64_t old_ask = ask_px_;
    const std::int64_t old_bq = bid_q_;
    const std::int64_t old_aq = ask_q_;
    bid_px_ = e.bid_px_e8();
    ask_px_ = e.ask_px_e8();
    bid_q_ = e.bid_qty_e8();
    ask_q_ = e.ask_qty_e8();
    bid_ = e8(bid_px_);
    ask_ = e8(ask_px_);
    mid_ = 0.5 * (bid_ + ask_);
    have_book_ = true;
    for (auto& side : orders_) {
      for (Order& o : side) {
        if (!o.live || !o.active) {
          continue;
        }
        const bool buy = o.side > 0;
        const std::int64_t best = buy ? bid_px_ : ask_px_;
        const std::int64_t best_q = buy ? bid_q_ : ask_q_;
        const std::int64_t old_best = buy ? old_bid : old_ask;
        const std::int64_t old_q = buy ? old_bq : old_aq;
        if (!o.queue_known) {
          if (best == o.px) {  // our level became the best: we are behind its displayed size
            o.ahead = static_cast<double>(best_q);
            o.queue_known = true;
          } else if ((buy && best < o.px) || (!buy && best > o.px)) {
            o.ahead = 0.0;  // the book moved past our price: nobody displayed ahead of us
            o.queue_known = true;
          }
          continue;
        }
        if (best == o.px) {
          if (old_best == o.px && best_q < old_q) {
            // Displayed size fell without a trade. Pessimistic: the cancels were behind us.
            if (cfg_.queue == QueueModel::Proportional && old_q > 0) {
              o.ahead *= static_cast<double>(best_q) / static_cast<double>(old_q);
            }
          }
          o.ahead = std::min(o.ahead, static_cast<double>(best_q));
        } else if ((buy && best < o.px) || (!buy && best > o.px)) {
          o.ahead = 0.0;  // our level is gone from the displayed book: we would be the best
        }
      }
    }
  }

  void fill(Order& o, std::int64_t qty, const feed::MarketEvent& e) {
    // Inventory limit: never fill beyond q_max.
    const double cap = o.side > 0 ? cfg_.q_max - inventory_ : cfg_.q_max + inventory_;
    const auto cap_e8 = static_cast<std::int64_t>(std::floor(std::max(cap, 0.0) * 1e8 + 1e-6));
    qty = std::min({qty, o.remaining, cap_e8});
    if (qty <= 0) {
      return;
    }
    o.remaining -= qty;
    const double q = e8(qty);
    const double px = e8(o.px);
    const double notional = q * px;
    const double fee = notional * cfg_.maker_fee_bps * 1e-4;
    inventory_ += o.side * q;
    cash_ -= o.side * notional + fee;
    stats_.fills += 1;
    stats_.volume += q;
    stats_.notional += notional;
    stats_.fees += fee;
    if (o.cancel_at != std::numeric_limits<std::int64_t>::max()) {
      stats_.cancel_race_fills += 1;
    }
    fills_.push_back({e.ts_exchange_ns, e.ts_local_ns, o.px, qty, o.side, fee});
    if (o.remaining == 0) {
      o.live = false;
    }
  }

  void trade(const feed::MarketEvent& e) {
    // A Buy aggressor hits our asks; a Sell aggressor hits our bids.
    const bool hits_bids = e.side() == feed::Side::Sell;
    const std::int64_t first = e.trade_first_px_e8();
    const std::int64_t last = e.trade_last_px_e8();
    const std::int64_t qty = e.trade_qty_e8();
    const std::int64_t top_q = hits_bids ? bid_q_ : ask_q_;  // displayed size at the first level, before
    auto& side = orders_[hits_bids ? 0 : 1];
    for (Order& o : side) {
      if (!o.live || !o.active || e.ts_exchange_ns >= o.cancel_at) {
        continue;
      }
      // "better" = more aggressive than the price level in question, from the order's side.
      const auto better = [&](std::int64_t a, std::int64_t b) { return hits_bids ? a > b : a < b; };
      if (better(o.px, first)) {
        fill(o, qty, e);  // we were strictly better than the best: first in line
      } else if (o.px == first && last != first) {
        fill(o, o.remaining, e);  // the sweep exhausted our level
      } else if (o.px == first) {
        if (!o.queue_known) {
          o.ahead = static_cast<double>(top_q);
          o.queue_known = true;
        }
        const double through = static_cast<double>(qty) - o.ahead;
        o.ahead = std::max(0.0, o.ahead - static_cast<double>(qty));
        if (through > 0.0) {
          fill(o, static_cast<std::int64_t>(through), e);
        }
      } else if (better(o.px, last) && !better(o.px, first)) {
        fill(o, o.remaining, e);  // our level lies strictly inside the sweep
      } else if (o.px == last && o.queue_known) {
        // Last level of a sweep: assume the first level was exhausted, the rest consumed here.
        const double here = static_cast<double>(qty - top_q);
        const double through = here - o.ahead;
        o.ahead = std::max(0.0, o.ahead - std::max(here, 0.0));
        if (through > 0.0) {
          fill(o, static_cast<std::int64_t>(through), e);
        }
      }
    }
  }

  void exchange_side(const feed::MarketEvent& e) {
    // Orders that have reached the exchange by this event's exchange time become active, with
    // their queue position taken from the book they arrived into.
    for (auto& side : orders_) {
      for (Order& o : side) {
        if (o.live && o.cancel_at <= e.ts_exchange_ns) {
          o.live = false;  // cancel took effect
        }
        if (o.live && !o.active && o.arrive_at <= e.ts_exchange_ns) {
          activate(o);
        }
      }
    }
    if (e.kind == feed::EventKind::BookTop) {
      book_update(e);
    } else if (have_book_) {
      trade(e);
    }
  }

  void activate(Order& o) {
    o.active = true;
    if (!have_book_) {
      o.ahead = 0.0;
      o.queue_known = true;
      return;
    }
    const bool buy = o.side > 0;
    // Post-only: an order that would cross on arrival is rejected by the exchange.
    if ((buy && o.px >= ask_px_) || (!buy && o.px <= bid_px_)) {
      o.live = false;
      stats_.rejects += 1;
      return;
    }
    const std::int64_t best = buy ? bid_px_ : ask_px_;
    if ((buy && o.px > best) || (!buy && o.px < best)) {
      o.ahead = 0.0;  // improves the best: first in a new level
      o.queue_known = true;
    } else if (o.px == best) {
      o.ahead = static_cast<double>(buy ? bid_q_ : ask_q_);
      o.queue_known = true;
    } else {
      o.queue_known = false;  // behind the best: depth there is not observable
    }
  }

  // Cancel/replace logic for one side at local time t.
  void manage_side(std::size_t s, std::int8_t sign, std::int64_t want_px, std::int64_t t) {
    auto& slots = orders_[s];
    Order* working = nullptr;
    for (Order& o : slots) {
      if (o.live && o.cancel_at == std::numeric_limits<std::int64_t>::max()) {
        working = &o;
      }
    }
    if (working != nullptr && working->px == want_px) {
      return;
    }
    if (working != nullptr) {
      working->cancel_at = t + cfg_.cancel_latency_ns;
      stats_.cancels += 1;
    }
    if (want_px <= 0) {
      return;
    }
    // Size: capped by the inventory limit in this side's direction.
    const double cap = sign > 0 ? cfg_.q_max - inventory_ : cfg_.q_max + inventory_;
    const auto cap_e8 = static_cast<std::int64_t>(std::floor(std::max(cap, 0.0) * 1e8 + 1e-6));
    const std::int64_t size = std::min(cfg_.quote_size_e8, cap_e8);
    if (size <= 0) {
      return;
    }
    Order* slot = nullptr;
    for (Order& o : slots) {
      if (!o.live) {
        slot = &o;
        break;
      }
    }
    if (slot == nullptr) {
      return;  // both slots busy (a cancel still in flight): wait for it
    }
    *slot = Order{};
    slot->live = true;
    slot->side = sign;
    slot->px = want_px;
    slot->remaining = size;
    slot->arrive_at = t + cfg_.order_latency_ns;
    stats_.orders += 1;
  }

  void manage(std::int64_t t, const Quote& q) {
    manage_side(0, +1, q.bid_px_e8, t);
    manage_side(1, -1, q.ask_px_e8, t);
  }

  void sample_until(std::int64_t t) {
    if (!have_book_) {
      return;
    }
    if (next_sample_ == 0) {
      next_sample_ = t;
    }
    while (next_sample_ <= t) {
      samples_.push_back({next_sample_, mid_, inventory_, cash_, cash_ + inventory_ * mid_});
      next_sample_ += cfg_.sample_ns;
    }
  }

  SimConfig cfg_;
  Order orders_[2][kSlots]{};  // [0] bids, [1] asks
  std::vector<Fill> fills_;
  std::vector<Sample> samples_;
  SimStats stats_{};
  std::int64_t bid_px_ = 0;
  std::int64_t ask_px_ = 0;
  std::int64_t bid_q_ = 0;
  std::int64_t ask_q_ = 0;
  double bid_ = 0.0;
  double ask_ = 0.0;
  double mid_ = 0.0;
  double inventory_ = 0.0;
  double cash_ = 0.0;
  bool have_book_ = false;
  std::int64_t next_sample_ = 0;
  std::int64_t last_local_ = 0;
};

}  // namespace flowtell::sim

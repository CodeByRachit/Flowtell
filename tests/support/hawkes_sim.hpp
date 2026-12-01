#pragma once

// Test and benchmark support: aliases of the public synthetic-data component (flowtell/synth), so
// tests, benchmarks and the Python generator share one simulator.

#include "flowtell/synth/hawkes_simulator.hpp"
#include "flowtell/synth/market_stream.hpp"

namespace flowtell::testkit {

using synth::ChannelEvent;
using synth::Rng;
using synth::StreamOptions;
using synth::to_market_events;
template <class Shape>
using HawkesSimulator = synth::HawkesSimulator<Shape>;

}  // namespace flowtell::testkit

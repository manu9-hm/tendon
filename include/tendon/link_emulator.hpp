#pragma once
#include <random>
#include <span>
#include <vector>

#include "tendon/types.hpp"

namespace tendon {

// A bad network, on purpose and repeatable: fixed delay, random extra delay and lost packets.
class LinkEmulator {
 public:
  struct Config {
    double delay_ms = 0, jitter_ms = 0, loss = 0;
  };
  void configure(Config c, std::uint32_t seed) {
    config_ = c;
    rng_.seed(seed);
    in_flight_.clear();
  }
  void send(std::span<const std::uint8_t> packet, Nanos now) {
    std::uniform_real_distribution<double> u(0, 1);
    const double extra = u(rng_) * config_.jitter_ms;  // always drawn, so runs stay comparable
    if (u(rng_) < config_.loss) return;
    in_flight_.push_back({now + static_cast<Nanos>((config_.delay_ms + extra) * 1e6),
                          {packet.begin(), packet.end()}});
  }
  // Calls deliver(packet) for everything that has arrived by `now`, in arrival order.
  template <typename F>
  void poll(Nanos now, F&& deliver) {
    while (true) {
      auto best = in_flight_.end();
      for (auto it = in_flight_.begin(); it != in_flight_.end(); ++it)
        if (it->arrives <= now && (best == in_flight_.end() || it->arrives < best->arrives))
          best = it;
      if (best == in_flight_.end()) return;
      deliver(std::span<const std::uint8_t>(best->bytes));
      in_flight_.erase(best);
    }
  }

 private:
  struct InFlight {
    Nanos arrives;
    std::vector<std::uint8_t> bytes;
  };
  Config config_;
  std::mt19937 rng_{0};
  std::vector<InFlight> in_flight_;
};

}  // namespace tendon

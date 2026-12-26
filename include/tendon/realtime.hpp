#pragma once
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>

#include <algorithm>
#include <cstring>
#include <vector>

#include "tendon/types.hpp"

namespace tendon::rt {

inline Nanos now() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1'000'000'000LL + t.tv_nsec;
}

// Sleeps until a point in time, not for a length of time, so lateness never adds up.
inline void sleep_until(Nanos t) {
  const timespec ts{static_cast<time_t>(t / 1'000'000'000), static_cast<long>(t % 1'000'000'000)};
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
  }
}

// Asks Linux for real-time scheduling: this thread runs before all normal ones. Needs root or
// CAP_SYS_NICE. Returns false if refused; the loop still works, with a longer tail.
inline bool make_realtime(int priority = 80) {
  sched_param p{};
  p.sched_priority = priority;
  return pthread_setschedparam(pthread_self(), SCHED_FIFO, &p) == 0;
}

// Keeps all memory in RAM and touches the stack once, so the loop never waits for a page fault.
inline bool lock_memory() {
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) return false;
  volatile char stack[256 * 1024];
  for (std::size_t i = 0; i < sizeof stack; i += 4096) stack[i] = 0;
  return true;
}

// Timing samples in memory reserved up front.
class Samples {
 public:
  explicit Samples(std::size_t capacity) { v_.reserve(capacity); }
  void add(Nanos x) {
    if (v_.size() < v_.capacity()) v_.push_back(x);
  }
  std::size_t size() const { return v_.size(); }
  std::size_t count_over(Nanos limit) const {
    return std::count_if(v_.begin(), v_.end(), [=](Nanos x) { return x > limit; });
  }
  double percentile_us(double p) {
    if (v_.empty()) return 0;
    const auto i = std::min(v_.size() - 1, static_cast<std::size_t>(p / 100 * v_.size()));
    std::nth_element(v_.begin(), v_.begin() + i, v_.end());
    return v_[i] * 1e-3;
  }

 private:
  std::vector<Nanos> v_;
};

}  // namespace tendon::rt

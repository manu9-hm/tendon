#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <type_traits>

namespace tendon {

// Hands the newest value from one writer thread to one reader thread.
//
// Neither side can ever wait for the other: the writer always owns a private slot, the reader always
// owns a private slot, and they trade through the third with a single atomic exchange. A mutex would
// let a descheduled network thread stall the control loop. Older unread values are overwritten, which
// is what a controller wants: only the latest plan matters.
template <typename T>
class TripleBuffer {
  static_assert(std::is_trivially_copyable_v<T>);

 public:
  void write(const T& value) {
    slots_[back_].value = value;
    back_ = middle_.exchange(back_ | kFresh, std::memory_order_acq_rel) & kIndex;
  }

  // Returns true and fills `out` if something new arrived since the last read.
  bool read(T& out) {
    if (!(middle_.load(std::memory_order_relaxed) & kFresh)) return false;
    front_ = middle_.exchange(front_, std::memory_order_acq_rel) & kIndex;
    out = slots_[front_].value;
    return true;
  }

 private:
  static constexpr std::uint8_t kFresh = 4, kIndex = 3;
  struct alignas(64) Slot {  // one cache line each, so the threads do not slow each other down
    T value{};
  };
  std::array<Slot, 3> slots_{};
  alignas(64) std::uint8_t back_ = 0;
  alignas(64) std::atomic<std::uint8_t> middle_{1};
  alignas(64) std::uint8_t front_ = 2;
};

}  // namespace tendon

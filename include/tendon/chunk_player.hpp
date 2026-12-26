#pragma once
#include "tendon/types.hpp"

namespace tendon {

enum class PlaybackMode : int {
  FromStart = 0,  // play each plan from its first waypoint when it arrives (the simple approach)
  Aligned = 1,    // play each waypoint at the time it was meant for
  Blended = 2,    // Aligned, and fade from the old plan to the new one with no step in speed
};

struct Reference {
  Vec3 pos = Vec3::Zero();
  Vec3 vel = Vec3::Zero();
  double grip = 1.0;
};

// Turns a stream of late, uneven plans into one continuous reference at 1 kHz.
//
// A plan that arrives early waits until its start time while the old one plays on. A plan that
// arrives late is joined part-way through, at the waypoint that belongs to this moment.
class ChunkPlayer {
 public:
  explicit ChunkPlayer(PlaybackMode mode = PlaybackMode::Blended, Nanos blend = 120 * kMs)
      : mode_(mode), blend_(blend) {}

  // Returns false if the plan is useless: older than one we have, from the future, or all past.
  bool accept(const ActionChunk& chunk, Nanos now);

  // Switches plans if it is time to. False when there is no plan to follow at `now`.
  bool sample(Nanos now, Reference& out);

  void clear();
  bool active() const { return active_; }
  Nanos obs_time() const { return chunk_.obs_time; }  // of the plan being played
  std::uint32_t seq() const { return newest_seq_; }   // of the newest plan accepted

 private:
  void switch_to(const ActionChunk& next, Nanos now);
  bool sample_plan(Nanos now, Reference& out) const;
  bool sample_blended(Nanos now, Reference& out) const;

  PlaybackMode mode_;
  Nanos blend_;
  bool active_ = false;
  ActionChunk chunk_{};
  Nanos begin_ = 0;  // when waypoint 0 of chunk_ plays

  static constexpr int kSlots = 4;
  std::array<ActionChunk, kSlots> waiting_{};
  std::array<bool, kSlots> used_{};
  Nanos newest_obs_ = -1;
  std::uint32_t newest_seq_ = 0;

  Nanos blend_start_ = 0;
  Vec3 gap_pos_ = Vec3::Zero();  // old plan minus new plan at the moment of the switch
  Vec3 gap_vel_ = Vec3::Zero();
  bool blending_ = false;
};

}  // namespace tendon

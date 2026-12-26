#include "tendon/chunk_player.hpp"

namespace tendon {

void ChunkPlayer::clear() {
  active_ = blending_ = false;
  used_.fill(false);
  newest_obs_ = -1;
}

bool ChunkPlayer::accept(const ActionChunk& chunk, Nanos now) {
  if (chunk.obs_time > now) return false;
  if (chunk.obs_time <= newest_obs_) return false;  // UDP can reorder and repeat packets
  if (mode_ != PlaybackMode::FromStart && chunk.end_time() <= now) return false;
  newest_obs_ = chunk.obs_time;
  newest_seq_ = chunk.seq;

  if (mode_ == PlaybackMode::FromStart || chunk.start_time() <= now) {
    used_.fill(false);  // everything waiting is older than this plan
    switch_to(chunk, now);
    return true;
  }
  int slot = 0;  // a free slot, or the oldest plan's
  for (int i = 0; i < kSlots; ++i) {
    if (!used_[i]) {
      slot = i;
      break;
    }
    if (waiting_[i].obs_time < waiting_[slot].obs_time) slot = i;
  }
  waiting_[slot] = chunk;
  used_[slot] = true;
  return true;
}

void ChunkPlayer::switch_to(const ActionChunk& next, Nanos now) {
  Reference before, after;
  const bool had_plan = active_ && sample_blended(now, before);
  chunk_ = next;
  begin_ = mode_ == PlaybackMode::FromStart ? now : next.start_time();
  active_ = true;
  blending_ = mode_ == PlaybackMode::Blended && had_plan && sample_plan(now, after);
  if (blending_) {
    gap_pos_ = before.pos - after.pos;
    gap_vel_ = before.vel - after.vel;
    blend_start_ = now;
  }
}

bool ChunkPlayer::sample(Nanos now, Reference& out) {
  int due = -1;  // the newest plan whose start time has come
  for (int i = 0; i < kSlots; ++i)
    if (used_[i] && waiting_[i].start_time() <= now &&
        (due < 0 || waiting_[i].obs_time > waiting_[due].obs_time))
      due = i;
  if (due >= 0) {
    for (int i = 0; i < kSlots; ++i)
      if (i != due && waiting_[i].obs_time < waiting_[due].obs_time) used_[i] = false;
    used_[due] = false;
    switch_to(waiting_[due], now);
  }
  return active_ && sample_blended(now, out);
}

bool ChunkPlayer::sample_plan(Nanos now, Reference& out) const {
  const Nanos into = now - begin_;
  if (into < 0) return false;
  const auto i = static_cast<std::size_t>(into / chunk_.dt);
  if (i + 1 >= chunk_.count) return false;

  const Action& a = chunk_.actions[i];
  const Action& b = chunk_.actions[i + 1];
  const double u = static_cast<double>(into % chunk_.dt) / chunk_.dt;
  const Vec3 pa(a.x, a.y, a.z), pb(b.x, b.y, b.z);
  out.pos = pa + u * (pb - pa);
  out.vel = (pb - pa) / (chunk_.dt * 1e-9);
  out.grip = a.grip + u * (b.grip - a.grip);
  return true;
}

bool ChunkPlayer::sample_blended(Nanos now, Reference& out) const {
  if (!sample_plan(now, out)) return false;
  if (blending_ && now - blend_start_ < blend_) {
    // Cubic Hermite curve that starts at the gap (position and speed) and ends at zero for both.
    const double T = blend_ * 1e-9;
    const double s = static_cast<double>(now - blend_start_) / blend_;
    const double s2 = s * s, s3 = s2 * s;
    out.pos += gap_pos_ * (2 * s3 - 3 * s2 + 1) + gap_vel_ * T * (s3 - 2 * s2 + s);
    out.vel += gap_pos_ * (6 * s2 - 6 * s) / T + gap_vel_ * (3 * s2 - 4 * s + 1);
  }
  return true;
}

}  // namespace tendon

#include "tendon/protocol.hpp"

#include <bit>
#include <cmath>
#include <cstring>

namespace tendon::wire {
static_assert(std::endian::native == std::endian::little, "big-endian hosts need byte swaps here");

namespace {
constexpr std::size_t kCrcOffset = 12;

constexpr auto kCrcTable = [] {
  std::array<std::uint32_t, 256> t{};
  for (std::uint32_t i = 0; i < 256; ++i) {
    std::uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
    t[i] = c;
  }
  return t;
}();

std::uint32_t crc_update(std::uint32_t c, std::span<const std::uint8_t> data) {
  for (auto b : data) c = kCrcTable[(c ^ b) & 0xFF] ^ (c >> 8);
  return c;
}

// The checksum covers the whole packet except its own four bytes.
std::uint32_t packet_crc(std::span<const std::uint8_t> p) {
  auto c = crc_update(0xFFFFFFFFu, p.first(kCrcOffset));
  return ~crc_update(c, p.subspan(kHeaderSize));
}

struct Writer {
  Packet& p;
  std::size_t at = kHeaderSize;
  template <typename T>
  void put(const T& v) {
    std::memcpy(p.data() + at, &v, sizeof v);
    at += sizeof v;
  }
  std::size_t finish(Type type, std::uint32_t seq) {
    const auto len = static_cast<std::uint16_t>(at - kHeaderSize);
    std::memcpy(p.data(), &kMagic, 4);
    p[4] = kVersion;
    p[5] = static_cast<std::uint8_t>(type);
    std::memcpy(p.data() + 6, &len, 2);
    std::memcpy(p.data() + 8, &seq, 4);
    const auto crc = packet_crc({p.data(), at});
    std::memcpy(p.data() + kCrcOffset, &crc, 4);
    return at;
  }
};

struct Reader {
  std::span<const std::uint8_t> p;
  std::size_t at = kHeaderSize;
  std::size_t left() const { return p.size() - at; }
  template <typename T>
  void get(T& v) {
    std::memcpy(&v, p.data() + at, sizeof v);
    at += sizeof v;
  }
};

template <typename Range>
bool finite(const Range& r) {
  for (auto v : r)
    if (!std::isfinite(v)) return false;
  return true;
}

Error expect(std::span<const std::uint8_t> data, Type want) {
  Type got{};
  if (auto e = check(data, got); e != Error::Ok) return e;
  return got == want ? Error::Ok : Error::BadType;
}
}  // namespace

const char* to_string(Error e) {
  constexpr const char* names[] = {"ok",       "too short", "bad magic", "bad version", "bad length",
                                   "bad crc",  "bad type",  "bad count", "bad timing",  "not finite"};
  return names[static_cast<int>(e)];
}

std::uint32_t crc32(std::span<const std::uint8_t> data) { return ~crc_update(0xFFFFFFFFu, data); }

std::size_t encode(const ActionChunk& c, Packet& out) {
  Writer w{out};
  w.put(c.obs_time);
  w.put(c.lead);
  w.put(c.dt);
  w.put(c.count);
  w.put(std::uint16_t{0});
  for (std::size_t i = 0; i < c.count; ++i) w.put(c.actions[i]);
  return w.finish(Type::Chunk, c.seq);
}

std::size_t encode(const RobotState& s, std::uint32_t seq, Packet& out) {
  Writer w{out};
  w.put(s.time);
  w.put(s.q);
  w.put(s.dq);
  w.put(s.cmd_pos);
  w.put(s.cmd_vel);
  w.put(s.grip);
  w.put(s.last_chunk);
  w.put(s.mode);
  return w.finish(Type::State, seq);
}

std::size_t encode(const SimMirror& s, std::uint32_t seq, Packet& out) {
  Writer w{out};
  w.put(s.time);
  w.put(s.nq);
  w.put(std::uint16_t{0});
  for (std::size_t i = 0; i < s.nq; ++i) w.put(s.qpos[i]);
  return w.finish(Type::SimMirror, seq);
}

std::size_t encode(Command c, std::uint32_t seq, Packet& out) {
  Writer w{out};
  w.put(static_cast<std::uint32_t>(c));
  return w.finish(Type::Command, seq);
}

Error check(std::span<const std::uint8_t> p, Type& type) {
  if (p.size() < kHeaderSize) return Error::TooShort;
  std::uint32_t magic, crc;
  std::uint16_t len;
  std::memcpy(&magic, p.data(), 4);
  std::memcpy(&len, p.data() + 6, 2);
  std::memcpy(&crc, p.data() + kCrcOffset, 4);
  if (magic != kMagic) return Error::BadMagic;
  if (p[4] != kVersion) return Error::BadVersion;
  if (p.size() != kHeaderSize + len || p.size() > kMaxPacket) return Error::BadLength;
  if (crc != packet_crc(p)) return Error::BadCrc;
  if (p[5] < 1 || p[5] > 4) return Error::BadType;
  type = static_cast<Type>(p[5]);
  return Error::Ok;
}

Error decode(std::span<const std::uint8_t> p, ActionChunk& c) {
  if (auto e = expect(p, Type::Chunk); e != Error::Ok) return e;
  Reader r{p};
  if (r.left() < 20) return Error::BadLength;
  std::uint16_t reserved;
  std::memcpy(&c.seq, p.data() + 8, 4);
  r.get(c.obs_time);
  r.get(c.lead);
  r.get(c.dt);
  r.get(c.count);
  r.get(reserved);
  if (c.count < 2 || c.count > kMaxActions) return Error::BadCount;
  if (r.left() != c.count * sizeof(Action)) return Error::BadLength;
  // 1 ms to 1 s between waypoints. Also keeps end_time() far away from overflow.
  if (c.dt < 1'000'000 || c.dt > 1'000'000'000) return Error::BadTiming;
  if (c.lead > 2'000'000'000) return Error::BadTiming;
  if (c.obs_time < 0 || c.obs_time > (std::int64_t{1} << 62)) return Error::BadTiming;
  for (std::size_t i = 0; i < c.count; ++i) {
    r.get(c.actions[i]);
    const auto& a = c.actions[i];
    if (!finite(std::array{a.x, a.y, a.z, a.grip})) return Error::NotFinite;
  }
  return Error::Ok;
}

Error decode(std::span<const std::uint8_t> p, RobotState& s) {
  if (auto e = expect(p, Type::State); e != Error::Ok) return e;
  Reader r{p};
  if (r.left() != 8 + 4 * (7 + 7 + 3 + 3 + 1 + 1 + 1)) return Error::BadLength;
  r.get(s.time);
  r.get(s.q);
  r.get(s.dq);
  r.get(s.cmd_pos);
  r.get(s.cmd_vel);
  r.get(s.grip);
  r.get(s.last_chunk);
  r.get(s.mode);
  return finite(s.q) && finite(s.dq) && finite(s.cmd_pos) &&
                 finite(s.cmd_vel) && std::isfinite(s.grip) ? Error::Ok
                                                                              : Error::NotFinite;
}

Error decode(std::span<const std::uint8_t> p, SimMirror& s) {
  if (auto e = expect(p, Type::SimMirror); e != Error::Ok) return e;
  Reader r{p};
  if (r.left() < 12) return Error::BadLength;
  std::uint16_t reserved;
  r.get(s.time);
  r.get(s.nq);
  r.get(reserved);
  if (s.nq > kMaxQpos) return Error::BadCount;
  if (r.left() != s.nq * sizeof(float)) return Error::BadLength;
  for (std::size_t i = 0; i < s.nq; ++i) r.get(s.qpos[i]);
  return Error::Ok;
}

Error decode(std::span<const std::uint8_t> p, Command& c) {
  if (auto e = expect(p, Type::Command); e != Error::Ok) return e;
  Reader r{p};
  if (r.left() != 4) return Error::BadLength;
  std::uint32_t v;
  r.get(v);
  if (v < 1 || v > 3) return Error::BadType;
  c = static_cast<Command>(v);
  return Error::Ok;
}

}  // namespace tendon::wire

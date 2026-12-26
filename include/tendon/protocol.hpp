#pragma once
#include <array>
#include <cstdint>
#include <span>

#include "tendon/types.hpp"

// Wire format, little-endian. docs/PROTOCOL.md has the byte layout.
namespace tendon::wire {

constexpr std::uint32_t kMagic = 0x4E444E54;  // "TNDN"
constexpr std::uint8_t kVersion = 1;
constexpr std::size_t kHeaderSize = 16;
constexpr std::size_t kMaxPacket = 1024;  // stays under one Ethernet frame, so never fragmented
constexpr std::size_t kMaxQpos = 32;

enum class Type : std::uint8_t { Chunk = 1, State = 2, SimMirror = 3, Command = 4 };
// Hello only means "send me state too". It must never be able to undo a Stop.
enum class Command : std::uint8_t { Stop = 1, Resume = 2, Hello = 3 };

enum class Error {
  Ok, TooShort, BadMagic, BadVersion, BadLength, BadCrc, BadType, BadCount, BadTiming, NotFinite
};
const char* to_string(Error e);

struct RobotState {
  Nanos time{};
  std::array<float, 7> q{}, dq{};
  std::array<float, 3> cmd_pos{}, cmd_vel{};  // where the controller is steering the tool now
  float grip{};  // measured
  std::uint32_t last_chunk{};
  std::uint32_t mode{};
};

// Simulation only: the full pose of the scene, so the AI side can render its own camera picture.
struct SimMirror {
  Nanos time{};
  std::uint16_t nq{};
  std::array<float, kMaxQpos> qpos{};
};

using Packet = std::array<std::uint8_t, kMaxPacket>;

std::uint32_t crc32(std::span<const std::uint8_t> data);

// Encoders return the packet length. Decoders never read past `data` and never throw.
std::size_t encode(const ActionChunk&, Packet&);
std::size_t encode(const RobotState&, std::uint32_t seq, Packet&);
std::size_t encode(const SimMirror&, std::uint32_t seq, Packet&);
std::size_t encode(Command, std::uint32_t seq, Packet&);

Error check(std::span<const std::uint8_t> data, Type& type);  // header, length and checksum
Error decode(std::span<const std::uint8_t> data, ActionChunk&);
Error decode(std::span<const std::uint8_t> data, RobotState&);
Error decode(std::span<const std::uint8_t> data, SimMirror&);
Error decode(std::span<const std::uint8_t> data, Command&);

}  // namespace tendon::wire

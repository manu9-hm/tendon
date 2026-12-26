#pragma once
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace tendon {

class UdpSocket {
 public:
  UdpSocket(const std::string& bind_ip, std::uint16_t port, int timeout_ms = 100) {
    fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (fd_ < 0) throw std::runtime_error("cannot open a UDP socket");
    const timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
    ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    const auto a = address(bind_ip, port);
    if (::bind(fd_, reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0) {
      ::close(fd_);
      throw std::runtime_error("cannot bind port " + std::to_string(port) + ": " + strerror(errno));
    }
  }
  ~UdpSocket() { ::close(fd_); }
  UdpSocket(const UdpSocket&) = delete;
  UdpSocket& operator=(const UdpSocket&) = delete;

  static sockaddr_in address(const std::string& ip, std::uint16_t port) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    if (inet_pton(AF_INET, ip.c_str(), &a.sin_addr) != 1)
      throw std::runtime_error("not an IPv4 address: " + ip);
    return a;
  }
  // Empty on timeout.
  std::optional<std::size_t> receive(std::span<std::uint8_t> buffer, sockaddr_in& from) {
    socklen_t len = sizeof from;
    const auto n = ::recvfrom(fd_, buffer.data(), buffer.size(), MSG_TRUNC,
                              reinterpret_cast<sockaddr*>(&from), &len);
    if (n < 0) return std::nullopt;
    // MSG_TRUNC reports the true size; an oversized packet is passed on as empty and gets rejected.
    return static_cast<std::size_t>(n) > buffer.size() ? 0 : static_cast<std::size_t>(n);
  }
  void send(std::span<const std::uint8_t> data, const sockaddr_in& to) {
    ::sendto(fd_, data.data(), data.size(), MSG_DONTWAIT, reinterpret_cast<const sockaddr*>(&to),
             sizeof to);
  }

 private:
  int fd_ = -1;
};

}  // namespace tendon

// UdpPublisher — opens a UDP socket and sends a placeholder packet (skeleton:
// real packet schema is TBD per target platform). Mirrors publisher/udp_publisher.py.
#pragma once

#include "itu/interpolating_publisher.hpp"
#include "itu/types.hpp"

#include <cstdint>
#include <string>

namespace itu {

// Placeholder payload, matching Python's
//   b"PLACEHOLDER:" + repr(command.positions).encode()
// for each entry (floats use Python's shortest round-trip repr).
// Divergence: Python dicts keep insertion order; JointMap is a std::map, so
// entries are emitted in sorted key order. The schema is a TBD placeholder and
// receivers must not rely on key order.
std::string udp_placeholder_payload(const JointCommand& command);

// Python repr() of a float (shortest round-trip digits; fixed notation for
// decimal exponents in [-4, 16), else scientific; "nan"/"inf"/"-inf").
std::string py_float_repr(double value);

class UdpPublisher : public InterpolatingPublisherBase {
 public:
  // Resolves `host` (IPv4; hostnames such as "localhost" allowed) once and opens
  // the socket. Throws std::runtime_error if resolution, Winsock init, or
  // socket creation fails; std::invalid_argument for a port outside [0, 65535].
  UdpPublisher(std::string host, int port, int rate_hz = 100);
  ~UdpPublisher() override;
  UdpPublisher(const UdpPublisher&) = delete;
  UdpPublisher& operator=(const UdpPublisher&) = delete;
  // Reopens the socket if a previous stop() closed it; throws on socket failure.
  void start() override;
  void stop() override;

  // Send failures are logged on the first occurrence and then every Nth one.
  static constexpr std::uint64_t kSendFailureLogEvery = 100;

 protected:
  void emit(const JointCommand& command) override;

 private:
  void open_socket();  // throws std::runtime_error on failure

  std::string host_;
  int port_;
  std::uint32_t addr_be_ = 0;        // resolved IPv4 address, network byte order
  std::intptr_t sock_ = -1;          // SOCKET (Windows) / fd (POSIX), -1 = invalid
  bool wsa_started_ = false;         // Windows only: this instance holds a WSAStartup ref
  std::uint64_t send_failures_ = 0;  // touched only by the worker thread
};

}  // namespace itu

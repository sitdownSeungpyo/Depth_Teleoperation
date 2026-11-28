#include "itu/udp_publisher.hpp"

#include "itu/log.hpp"

#include <charconv>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#endif

namespace itu {

namespace {
#ifdef _WIN32
using native_socket = SOCKET;
void close_sock(std::intptr_t s) { closesocket(static_cast<SOCKET>(s)); }
int last_socket_error() { return WSAGetLastError(); }
bool is_invalid_socket(native_socket s) { return s == INVALID_SOCKET; }
std::string resolve_error_string(int rc) { return gai_strerrorA(rc); }
#else
std::string resolve_error_string(int rc) { return gai_strerror(rc); }
using native_socket = int;
void close_sock(std::intptr_t s) { ::close(static_cast<int>(s)); }
int last_socket_error() { return errno; }
bool is_invalid_socket(native_socket s) { return s < 0; }
#endif

std::string socket_error_string(int code) {
  return std::to_string(code) + " (" + std::system_category().message(code) + ")";
}
}  // namespace

std::string py_float_repr(double value) {
  if (std::isnan(value)) return "nan";
  if (std::isinf(value)) return value > 0 ? "inf" : "-inf";

  // Shortest round-trip digits in scientific form: "-d.ddde+XX".
  char buf[64];
  const auto res = std::to_chars(buf, buf + sizeof(buf), value, std::chars_format::scientific);
  if (res.ec != std::errc()) throw std::runtime_error("py_float_repr: to_chars failed");
  const std::string sci(buf, res.ptr);

  const std::size_t epos = sci.find('e');
  std::string mant = sci.substr(0, epos);
  const int exp10 = std::stoi(sci.substr(epos + 1));
  const bool neg = !mant.empty() && mant[0] == '-';
  if (neg) mant.erase(0, 1);
  std::string digits;
  for (char ch : mant)
    if (ch != '.') digits.push_back(ch);

  std::string out = neg ? "-" : "";
  if (exp10 >= -4 && exp10 < 16) {
    // Fixed notation; Python always shows at least one fractional digit.
    const int point = exp10 + 1;  // digits before the decimal point
    if (point <= 0) {
      out += "0." + std::string(static_cast<std::size_t>(-point), '0') + digits;
    } else if (static_cast<std::size_t>(point) >= digits.size()) {
      out += digits + std::string(static_cast<std::size_t>(point) - digits.size(), '0') + ".0";
    } else {
      out += digits.substr(0, static_cast<std::size_t>(point)) + "." +
             digits.substr(static_cast<std::size_t>(point));
    }
  } else {
    out += digits.substr(0, 1);
    if (digits.size() > 1) out += "." + digits.substr(1);
    const int a = exp10 < 0 ? -exp10 : exp10;
    out += std::string("e") + (exp10 < 0 ? "-" : "+") + (a < 10 ? "0" : "") + std::to_string(a);
  }
  return out;
}

std::string udp_placeholder_payload(const JointCommand& command) {
  std::string out = "PLACEHOLDER:{";
  bool first = true;
  for (const auto& [joint, value] : command.positions) {
    if (!first) out += ", ";
    first = false;
    out += '\'';
    out += joint;
    out += "': ";
    out += py_float_repr(value);
  }
  out += '}';
  return out;
}

UdpPublisher::UdpPublisher(std::string host, int port, int rate_hz)
    : InterpolatingPublisherBase(rate_hz), host_(std::move(host)), port_(port) {
  if (port_ < 0 || port_ > 65535)
    throw std::invalid_argument("UdpPublisher: port out of range: " + std::to_string(port_));

#ifdef _WIN32
  WSADATA wsa{};
  if (const int rc = WSAStartup(MAKEWORD(2, 2), &wsa); rc != 0)
    throw std::runtime_error("UdpPublisher: WSAStartup failed: " + socket_error_string(rc));
  wsa_started_ = true;
#endif

  try {
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_DGRAM;
    hints.ai_protocol = IPPROTO_UDP;
    addrinfo* result = nullptr;
    if (const int rc = ::getaddrinfo(host_.c_str(), nullptr, &hints, &result); rc != 0) {
      throw std::runtime_error("UdpPublisher: cannot resolve host '" + host_ +
                               "': " + resolve_error_string(rc));
    }
    if (result == nullptr || result->ai_addr == nullptr ||
        result->ai_addrlen < static_cast<decltype(result->ai_addrlen)>(sizeof(sockaddr_in))) {
      if (result != nullptr) ::freeaddrinfo(result);
      throw std::runtime_error("UdpPublisher: no IPv4 address for host '" + host_ + "'");
    }
    sockaddr_in sin{};
    std::memcpy(&sin, result->ai_addr, sizeof(sin));
    ::freeaddrinfo(result);
    addr_be_ = sin.sin_addr.s_addr;

    open_socket();
  } catch (...) {
#ifdef _WIN32
    WSACleanup();
    wsa_started_ = false;
#endif
    throw;
  }
  log_message(LogLevel::Info,
              "UDP publisher (skeleton) targeting " + host_ + ":" + std::to_string(port_));
}

void UdpPublisher::open_socket() {
  const native_socket s = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
  if (is_invalid_socket(s)) {
    throw std::runtime_error("UdpPublisher: socket() failed: " +
                             socket_error_string(last_socket_error()));
  }
  sock_ = static_cast<std::intptr_t>(s);
}

void UdpPublisher::start() {
  if (running()) return;
  if (sock_ == -1) open_socket();  // closed by a previous stop()
  InterpolatingPublisherBase::start();
}

UdpPublisher::~UdpPublisher() {
  stop();
#ifdef _WIN32
  if (wsa_started_) WSACleanup();
#endif
}

void UdpPublisher::stop() {
  stop_internal();
  if (sock_ != -1) {
    close_sock(sock_);
    sock_ = -1;
  }
}

void UdpPublisher::emit(const JointCommand& command) {
  if (sock_ == -1) return;
  // Placeholder payload — schema to be defined once the robot platform is fixed.
  const std::string payload = udp_placeholder_payload(command);

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<unsigned short>(port_));
  addr.sin_addr.s_addr = addr_be_;
  const auto sent = ::sendto(static_cast<native_socket>(sock_), payload.data(),
#ifdef _WIN32
                             static_cast<int>(payload.size()),
#else
                             payload.size(),
#endif
                             0, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
  if (sent < 0 || static_cast<std::size_t>(sent) != payload.size()) {
    const std::string why =
        sent < 0 ? socket_error_string(last_socket_error()) : std::string("short write");
    // Python logs every failure; rate-limit here (first + every Nth) so a dead
    // link at 100 Hz cannot flood the sink.
    if (send_failures_ % kSendFailureLogEvery == 0) {
      log_message(LogLevel::Warn, "UDP send failed (" + std::to_string(send_failures_ + 1) +
                                      " failures so far): " + why);
    }
    ++send_failures_;
  }
}

}  // namespace itu

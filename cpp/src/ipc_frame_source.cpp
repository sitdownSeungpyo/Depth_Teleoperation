#include "itu/ipc_frame_source.hpp"

#include "itu/interpolating_publisher.hpp"  // perf_now_seconds
#include "itu/ipc_protocol.hpp"
#include "itu/log.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <bcrypt.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#endif

namespace itu {

namespace {

using nlohmann::json;
namespace ipc = itu::ipc;

constexpr int kSockBuf = 4 * 1024 * 1024;  // SO_SNDBUF = SO_RCVBUF = 4 MiB (§4.2)
constexpr std::size_t kMaxPending = 8;      // concurrent not-yet-authenticated connections
constexpr int kListenBacklog = 64;          // stray connect bursts must not refuse the sidecar
constexpr std::uint32_t kMaxHelloBytes = 64 * 1024;
constexpr std::size_t kSentLog = 64;        // recent frame_id -> capture time (late results)
constexpr std::size_t kDepthKeep = 8;       // depth images kept for the newest sent frames
constexpr double kPollS = 0.02;             // supervisor select() granularity
constexpr const char* kTokenEnv = "ITU_SIDECAR_TOKEN";

// ---------------------------------------------------------------- sockets ----
#ifdef _WIN32
using sock_t = SOCKET;
constexpr sock_t kBadSock = INVALID_SOCKET;
void close_sock(sock_t s) {
  if (s != kBadSock) closesocket(s);
}
void shutdown_sock(sock_t s) {
  if (s != kBadSock) ::shutdown(s, SD_BOTH);
}
int sock_error() { return WSAGetLastError(); }
#else
using sock_t = int;
constexpr sock_t kBadSock = -1;
void close_sock(sock_t s) {
  if (s != kBadSock) ::close(s);
}
void shutdown_sock(sock_t s) {
  if (s != kBadSock) ::shutdown(s, SHUT_RDWR);
}
int sock_error() { return errno; }
#endif

void no_inherit(sock_t s) {
#ifdef _WIN32
  SetHandleInformation(reinterpret_cast<HANDLE>(s), HANDLE_FLAG_INHERIT, 0);
#else
  ::fcntl(s, F_SETFD, FD_CLOEXEC);
#endif
}

// TCP_NODELAY, 4 MiB buffers, bounded blocking sends (§4.2). Failures are
// logged, not fatal: the link still works with OS defaults.
void set_session_options(sock_t s, double send_timeout_s) {
  const int one = 1;
  bool ok = ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one),
                         sizeof(one)) == 0;
  ok = ::setsockopt(s, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&kSockBuf),
                    sizeof(kSockBuf)) == 0 && ok;
  ok = ::setsockopt(s, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&kSockBuf),
                    sizeof(kSockBuf)) == 0 && ok;
#ifdef _WIN32
  const DWORD ms = static_cast<DWORD>(std::max(1.0, send_timeout_s * 1000.0));
  ok = ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms)) ==
           0 && ok;
#else
  timeval tv{};
  tv.tv_sec = static_cast<long>(send_timeout_s);
  tv.tv_usec = static_cast<long>((send_timeout_s - static_cast<double>(tv.tv_sec)) * 1e6);
  ok = ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) == 0 && ok;
#endif
  if (!ok)
    log_message(LogLevel::Warn,
                "ipc: setsockopt failed (error " + std::to_string(sock_error()) + ")");
}

bool send_all(sock_t s, const std::uint8_t* p, std::size_t n) {
  while (n > 0) {
    const int chunk = static_cast<int>(std::min<std::size_t>(n, 1u << 30));
#ifdef _WIN32
    const int k = ::send(s, reinterpret_cast<const char*>(p), chunk, 0);
#else
    const int k = static_cast<int>(::send(s, p, static_cast<std::size_t>(chunk), MSG_NOSIGNAL));
#endif
    if (k <= 0) return false;
    p += k;
    n -= static_cast<std::size_t>(k);
  }
  return true;
}

// select() on up to FD_SETSIZE sockets; returns which are readable.
std::vector<bool> wait_readable(const std::vector<sock_t>& socks, double timeout_s) {
  std::vector<bool> out(socks.size(), false);
  if (socks.empty()) {
    std::this_thread::sleep_for(std::chrono::duration<double>(std::max(timeout_s, 0.0)));
    return out;
  }
  fd_set rs;
  FD_ZERO(&rs);
  sock_t maxfd = 0;
  for (sock_t s : socks) {
    FD_SET(s, &rs);
    maxfd = std::max(maxfd, s);
  }
  timeval tv{};
  const double t = std::max(timeout_s, 0.0);
  tv.tv_sec = static_cast<long>(t);
  tv.tv_usec = static_cast<long>((t - static_cast<double>(tv.tv_sec)) * 1e6);
  const int r = ::select(static_cast<int>(maxfd + 1), &rs, nullptr, nullptr, &tv);
  if (r <= 0) return out;
  for (std::size_t i = 0; i < socks.size(); ++i) out[i] = FD_ISSET(socks[i], &rs) != 0;
  return out;
}

// recv into the tail of buf: > 0 bytes read, 0 EOF, < 0 error.
int recv_append(sock_t s, std::vector<std::uint8_t>& buf, std::size_t max_bytes = 64 * 1024) {
  const std::size_t old = buf.size();
  buf.resize(old + max_bytes);
#ifdef _WIN32
  const int k = ::recv(s, reinterpret_cast<char*>(buf.data() + old), static_cast<int>(max_bytes), 0);
#else
  const int k = static_cast<int>(::recv(s, buf.data() + old, max_bytes, 0));
#endif
  buf.resize(old + static_cast<std::size_t>(std::max(k, 0)));
  return k;
}

// 127.0.0.1:0, non-inheritable. Returns the port.
sock_t make_listener(int& port) {
  sock_t ls = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (ls == kBadSock) throw std::runtime_error("socket() failed: " + std::to_string(sock_error()));
  no_inherit(ls);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = 0;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::bind(ls, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 || ::listen(ls, kListenBacklog) != 0) {
    const int e = sock_error();
    close_sock(ls);
    throw std::runtime_error("bind/listen on 127.0.0.1 failed: " + std::to_string(e));
  }
#ifdef _WIN32
  int len = sizeof(a);
#else
  socklen_t len = sizeof(a);
#endif
  if (::getsockname(ls, reinterpret_cast<sockaddr*>(&a), &len) != 0) {
    const int e = sock_error();
    close_sock(ls);
    throw std::runtime_error("getsockname failed: " + std::to_string(e));
  }
  port = ntohs(a.sin_port);
  return ls;
}

struct SockGuard {
  sock_t s = kBadSock;
  explicit SockGuard(sock_t v = kBadSock) : s(v) {}
  ~SockGuard() { close_sock(s); }
  SockGuard(const SockGuard&) = delete;
  SockGuard& operator=(const SockGuard&) = delete;
  void reset() {
    close_sock(s);
    s = kBadSock;
  }
};

// ------------------------------------------------------------------ token ----
std::string random_hex(std::size_t n_bytes) {
  std::vector<unsigned char> b(n_bytes);
#ifdef _WIN32
  const NTSTATUS st = BCryptGenRandom(nullptr, b.data(), static_cast<ULONG>(b.size()),
                                      BCRYPT_USE_SYSTEM_PREFERRED_RNG);
  if (st < 0) throw std::runtime_error("BCryptGenRandom failed");
#else
  FILE* f = std::fopen("/dev/urandom", "rb");
  const bool ok = f != nullptr && std::fread(b.data(), 1, b.size(), f) == b.size();
  if (f != nullptr) std::fclose(f);
  if (!ok) throw std::runtime_error("/dev/urandom read failed");
#endif
  static const char* hex = "0123456789abcdef";
  std::string out;
  out.reserve(2 * n_bytes);
  for (unsigned char c : b) {
    out.push_back(hex[c >> 4]);
    out.push_back(hex[c & 15]);
  }
  return out;
}

// ---------------------------------------------------------------- process ----
// One sidecar process. Windows: in its own Job object (KILL_ON_JOB_CLOSE), so
// kill() / close() also take the real interpreter that a venv python.exe
// launcher starts as a grandchild.
class Child {
 public:
  Child() = default;
  ~Child() { kill_and_close(); }
  Child(const Child&) = delete;
  Child& operator=(const Child&) = delete;

  std::uint32_t pid() const { return pid_; }

#ifdef _WIN32
  void spawn(const std::string& cmdline, const std::string& cwd, const std::string& token) {
    const std::wstring wcmd = widen(cmdline);
    const std::wstring wcwd = widen(cwd);
    // Environment = ours, with ITU_SIDECAR_TOKEN replaced.
    std::wstring env;
    {
      const std::wstring key = widen(std::string(kTokenEnv) + "=");
      LPWCH block = GetEnvironmentStringsW();
      if (block != nullptr) {
        for (const wchar_t* p = block; *p != L'\0'; p += wcslen(p) + 1) {
          const std::wstring var(p);
          if (_wcsnicmp(var.c_str(), key.c_str(), key.size()) == 0) continue;
          env += var;
          env.push_back(L'\0');
        }
        FreeEnvironmentStringsW(block);
      }
      env += key + widen(token);
      env.push_back(L'\0');
      env.push_back(L'\0');
    }
    job_ = CreateJobObjectW(nullptr, nullptr);
    if (job_ == nullptr) throw std::runtime_error("CreateJobObject failed: " + last_error());
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &li, sizeof(li)))
      throw std::runtime_error("SetInformationJobObject failed: " + last_error());

    // Inherit exactly: NUL as stdin, duplicates of our stdout / stderr.
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    auto dup = [&](DWORD which) -> HANDLE {
      HANDLE h = GetStdHandle(which);
      HANDLE d = nullptr;
      if (h == nullptr || h == INVALID_HANDLE_VALUE ||
          !DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &d, 0, TRUE,
                           DUPLICATE_SAME_ACCESS))
        return nullptr;
      return d;
    };
    HANDLE out = dup(STD_OUTPUT_HANDLE);
    HANDLE err = dup(STD_ERROR_HANDLE);
    std::vector<HANDLE> inherit;
    for (HANDLE h : {nul, out, err})
      if (h != nullptr && h != INVALID_HANDLE_VALUE) inherit.push_back(h);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    const HANDLE fallback = nul != INVALID_HANDLE_VALUE ? nul : nullptr;
    si.StartupInfo.hStdInput = fallback;
    si.StartupInfo.hStdOutput = out != nullptr ? out : fallback;
    si.StartupInfo.hStdError = err != nullptr ? err : fallback;
    SIZE_T attr_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
    std::vector<unsigned char> attr_buf(attr_size);
    auto* attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
    bool attrs_ok = !inherit.empty() && InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size);
    if (attrs_ok)
      attrs_ok = UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                           inherit.data(), inherit.size() * sizeof(HANDLE),
                                           nullptr, nullptr) != 0;
    si.lpAttributeList = attrs_ok ? attrs : nullptr;

    std::vector<wchar_t> cmdbuf(wcmd.begin(), wcmd.end());
    cmdbuf.push_back(L'\0');
    PROCESS_INFORMATION pi{};
    // CREATE_NEW_PROCESS_GROUP: a console Ctrl+C goes to us only; we end the
    // sidecar in order (BYE). The sidecar also ignores SIGINT / SIGBREAK.
    const DWORD flags = CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | CREATE_NEW_PROCESS_GROUP |
                        (attrs_ok ? EXTENDED_STARTUPINFO_PRESENT : 0);
    const BOOL created =
        CreateProcessW(nullptr, cmdbuf.data(), nullptr, nullptr, attrs_ok ? TRUE : FALSE, flags,
                       env.data(), wcwd.empty() ? nullptr : wcwd.c_str(), &si.StartupInfo, &pi);
    const std::string create_error = created ? std::string() : last_error();
    if (attrs_ok) DeleteProcThreadAttributeList(attrs);
    for (HANDLE h : inherit) CloseHandle(h);
    if (!created) throw std::runtime_error("CreateProcess failed: " + create_error);
    process_ = pi.hProcess;
    pid_ = pi.dwProcessId;
    if (!AssignProcessToJobObject(job_, pi.hProcess))
      log_message(LogLevel::Warn, "ipc: AssignProcessToJobObject failed (" + last_error() +
                                      "): an orphan sidecar is possible if this process dies; "
                                      "the sidecar still exits after 2 s without heartbeats");
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
  }

  // The interpreter pid from an authenticated HELLO (a venv python.exe is a
  // launcher that starts the real interpreter as a child). Held by handle (no
  // pid reuse) and put into our job if it is not there yet, so every kill path
  // takes it too.
  void adopt(std::uint32_t pid) {
    if (pid == 0 || pid == pid_ || interp_ != nullptr) return;
    interp_ = OpenProcess(PROCESS_TERMINATE | PROCESS_SET_QUOTA | SYNCHRONIZE |
                              PROCESS_QUERY_LIMITED_INFORMATION,
                          FALSE, pid);
    if (interp_ == nullptr) {
      log_message(LogLevel::Warn, "ipc: cannot open the sidecar interpreter pid " +
                                      std::to_string(pid) + " (" + last_error() + ")");
      return;
    }
    BOOL in_job = FALSE;
    if (job_ != nullptr && IsProcessInJob(interp_, job_, &in_job) && !in_job) {
      if (AssignProcessToJobObject(job_, interp_))
        log_message(LogLevel::Info, "ipc: sidecar interpreter pid " + std::to_string(pid) +
                                        " was outside the job; assigned");
      else
        log_message(LogLevel::Warn, "ipc: sidecar interpreter pid " + std::to_string(pid) +
                                        " is outside the job (" + last_error() + ")");
    }
  }

  // True when `pid` is our spawned process or runs inside our job (the real
  // interpreter behind a venv launcher). Only an authenticated-or-not HELLO
  // that names such a pid can make a session a config error.
  bool owns(std::uint32_t pid) const {
    if (pid == 0) return false;
    if (pid == pid_) return true;
    if (job_ == nullptr) return false;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (h == nullptr) return false;
    BOOL in_job = FALSE;
    const bool ok = IsProcessInJob(h, job_, &in_job) != 0;
    CloseHandle(h);
    return ok && in_job;
  }

  bool exited(int* code = nullptr) const {
    if (process_ == nullptr) return true;
    if (WaitForSingleObject(process_, 0) != WAIT_OBJECT_0) return false;
    DWORD c = 0;
    GetExitCodeProcess(process_, &c);
    if (code != nullptr) *code = static_cast<int>(c);
    return true;
  }

  bool wait_exit(double timeout_s) const {
    if (process_ == nullptr) return true;
    return WaitForSingleObject(process_, static_cast<DWORD>(std::max(0.0, timeout_s) * 1000.0)) ==
           WAIT_OBJECT_0;
  }

  // Kills every process of the job (launcher + interpreter) and waits <= 2 s
  // until the job is empty: termination is asynchronous, and the launcher
  // handle can signal before the interpreter behind it is gone.
  void kill_and_close() {
    if (job_ != nullptr) TerminateJobObject(job_, 1);
    for (HANDLE* h : {&process_, &interp_}) {
      if (*h == nullptr) continue;
      TerminateProcess(*h, 1);  // no-op if already gone (or done by the job)
      WaitForSingleObject(*h, 2000);
      CloseHandle(*h);
      *h = nullptr;
    }
    if (job_ != nullptr) {
      const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      for (;;) {
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION ai{};
        if (!QueryInformationJobObject(job_, JobObjectBasicAccountingInformation, &ai, sizeof(ai),
                                       nullptr) ||
            ai.ActiveProcesses == 0)
          break;
        if (std::chrono::steady_clock::now() >= end) {
          log_message(LogLevel::Warn, "ipc: sidecar job still has " +
                                          std::to_string(ai.ActiveProcesses) +
                                          " process(es) 2 s after TerminateJobObject");
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      CloseHandle(job_);  // KILL_ON_JOB_CLOSE: anything left dies here
      job_ = nullptr;
    }
  }

 private:
  static std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<std::size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
  }
  static std::string last_error() { return "error " + std::to_string(GetLastError()); }

  HANDLE process_ = nullptr;
  HANDLE interp_ = nullptr;
  HANDLE job_ = nullptr;
  std::uint32_t pid_ = 0;
#else
  // POSIX fallback (not exercised in CI): /bin/sh -c in its own process group.
  void spawn(const std::string& cmdline, const std::string& cwd, const std::string& token) {
    const pid_t p = ::fork();
    if (p < 0) throw std::runtime_error("fork failed: " + std::to_string(errno));
    if (p == 0) {
      ::setpgid(0, 0);
      ::setenv(kTokenEnv, token.c_str(), 1);
      if (!cwd.empty() && ::chdir(cwd.c_str()) != 0) ::_exit(127);
      ::execl("/bin/sh", "sh", "-c", cmdline.c_str(), static_cast<char*>(nullptr));
      ::_exit(127);
    }
    ::setpgid(p, p);
    pid_ = static_cast<std::uint32_t>(p);
    child_ = p;
  }

  void adopt(std::uint32_t) {}  // same process group: kill(-pgid) takes it

  bool owns(std::uint32_t pid) const {
    if (pid == 0 || child_ <= 0) return false;
    if (pid == pid_) return true;
    return ::getpgid(static_cast<pid_t>(pid)) == child_;
  }

  bool exited(int* code = nullptr) const {
    if (child_ <= 0 || reaped_) {
      if (code != nullptr) *code = status_;
      return true;
    }
    int st = 0;
    const pid_t r = ::waitpid(child_, &st, WNOHANG);
    if (r == child_) {
      reaped_ = true;
      status_ = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
      if (code != nullptr) *code = status_;
      return true;
    }
    return false;
  }

  bool wait_exit(double timeout_s) const {
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    while (!exited()) {
      if (std::chrono::steady_clock::now() >= end) return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
  }

  void kill_and_close() {
    if (child_ > 0 && !reaped_) {
      ::kill(-child_, SIGKILL);
      ::kill(child_, SIGKILL);
      wait_exit(2.0);
    }
    child_ = -1;
  }

 private:
  pid_t child_ = -1;
  mutable bool reaped_ = false;
  mutable int status_ = 0;
  std::uint32_t pid_ = 0;
#endif
};

double finite_or_nan(const json& v) {
  return v.is_number() ? v.get<double>() : std::numeric_limits<double>::quiet_NaN();
}

struct RateLog {
  double last = -1e18;
  bool due(double now) {
    if (now - last < 1.0) return false;
    last = now;
    return true;
  }
};

}  // namespace

// ---------------------------------------------------------------- session ----
struct IpcFrameSource::Session {
  explicit Session(sock_t s) : sock(s) {}
  ~Session() { close_sock(sock); }
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  // Every send is one whole message under send_mtx (tx seq stays continuous).
  bool send_json(ipc::MsgType t, const json& body, bool final_bye = false) {
    std::lock_guard<std::mutex> lk(send_mtx);
    if (closed) return false;
    const std::vector<std::uint8_t> bytes = ipc::encode_json(t, seq, body);
    const bool ok = send_all(sock, bytes.data(), bytes.size());
    seq += 1;
    if (final_bye) closed = true;
    return ok;
  }
  bool send_frame(const ipc::FrameHeader& fh, const std::vector<std::uint8_t>& px) {
    std::lock_guard<std::mutex> lk(send_mtx);
    if (closed) return false;
    const auto prefix = ipc::encode_frame_prefix(seq, fh);
    const bool ok = send_all(sock, prefix.data(), prefix.size()) &&
                    send_all(sock, px.data(), px.size());
    seq += 1;
    return ok;
  }
  // Unblocks a send in progress, then refuses further sends.
  void close_for_send() {
    shutdown_sock(sock);
    std::lock_guard<std::mutex> lk(send_mtx);
    closed = true;
  }

  sock_t sock;
  std::mutex send_mtx;
  std::uint32_t seq = 0;
  bool closed = false;
};

// ----------------------------------------------------------------- config ----
IpcSourceConfig ipc_source_config_from_yaml(const YAML::Node& cfg) {
  IpcSourceConfig c;
  auto num = [](const YAML::Node& n, const char* what) {
    const double v = n.as<double>();
    if (!std::isfinite(v) || v <= 0.0)
      throw std::invalid_argument(std::string(what) + " must be finite and > 0");
    return v;
  };
  if (const YAML::Node ipcn = cfg["ipc"]; ipcn && ipcn.IsMap()) {
    if (const auto n = ipcn["ready_timeout_s"]; n && !n.IsNull())
      c.ready_timeout_s = num(n, "ipc.ready_timeout_s");
    if (const auto n = ipcn["heartbeat_timeout_s"]; n && !n.IsNull())
      c.heartbeat_timeout_s = num(n, "ipc.heartbeat_timeout_s");
    if (const auto n = ipcn["heartbeat_ms"]; n && !n.IsNull())
      c.heartbeat_ms = static_cast<int>(num(n, "ipc.heartbeat_ms"));
    if (const auto n = ipcn["max_in_flight"]; n && !n.IsNull())
      c.max_in_flight = static_cast<int>(num(n, "ipc.max_in_flight"));
    if (const auto n = ipcn["max_result_age_s"]; n && !n.IsNull())
      c.max_result_age_s = num(n, "ipc.max_result_age_s");
    if (const auto n = ipcn["max_keypoint_abs_m"]; n && !n.IsNull())
      c.max_keypoint_abs_m = num(n, "ipc.max_keypoint_abs_m");
    if (const auto n = ipcn["max_hand_rel_m"]; n && !n.IsNull())
      c.max_hand_rel_m = num(n, "ipc.max_hand_rel_m");
  }
  if (const YAML::Node cam = cfg["camera"]; cam && cam.IsMap()) {
    if (const auto r = cam["color_resolution"]; r && r.IsSequence() && r.size() == 2) {
      c.image_w = r[0].as<int>();
      c.image_h = r[1].as<int>();
    }
    if (const auto f = cam["fps"]; f && !f.IsNull()) c.capture_fps = num(f, "camera.fps");
  }
  if (c.image_w < 1 || c.image_w > 65535 || c.image_h < 1 || c.image_h > 65535)
    throw std::invalid_argument("camera.color_resolution out of range");
  if (c.heartbeat_ms < 1 || c.max_in_flight < 1)
    throw std::invalid_argument("ipc.heartbeat_ms / ipc.max_in_flight must be >= 1");
  c.assembler_cfg = cfg;
  return c;
}

// ------------------------------------------------- RESULT body -> keypoints --
BodySanitizeStats camera3d_body_to_frame(const json& body, double max_abs_m, SkeletonFrame& out) {
  BodySanitizeStats st;
  const json& conf = body.at("confidence");
  for (const auto& [name, v] : body.at("keypoints").items()) {
    Eigen::Vector3d p(finite_or_nan(v.at(0)), finite_or_nan(v.at(1)), finite_or_nan(v.at(2)));
    double c = 0.0;
    if (const auto ci = conf.find(name); ci != conf.end() && ci->is_number()) c = ci->get<double>();
    if (!p.allFinite() || !std::isfinite(c)) {
      ++st.nonfinite;
      if (st.first_nonfinite.empty()) st.first_nonfinite = name;
      if (!p.allFinite()) c = 0.0;
      if (!std::isfinite(c)) c = 0.0;
    }
    // !(<=) also catches a bound that is NaN (then everything is out of range).
    if (p.allFinite() && !(p.cwiseAbs().maxCoeff() <= max_abs_m)) {
      ++st.out_of_range;
      if (st.first_out_of_range.empty()) st.first_out_of_range = name;
      p.setConstant(std::numeric_limits<double>::quiet_NaN());
      c = 0.0;
    }
    if (c < 0.0 || c > 1.0) {
      ++st.conf_clamped;
      if (st.first_conf_clamped.empty()) st.first_conf_clamped = name;
      c = std::clamp(c, 0.0, 1.0);
    }
    out.keypoints[name] = p;
    out.confidence[name] = c;
  }
  return st;
}

BodySanitizeStats result_to_keypoint_frame(const json& result, double max_abs_m,
                                           KeypointFrame& out, double max_hand_rel_m) {
  const json& body = result.at("body");
  const std::string kind_s = body.at("kind").get<std::string>();
  const std::optional<BodyKind> kind = body_kind_from_string(kind_s);
  if (!kind) throw std::invalid_argument("unknown body kind '" + kind_s + "'");
  out.body_kind = *kind;
  if (const auto r = body.find("operator_reacquired"); r != body.end() && r->is_boolean())
    out.operator_reacquired = r->get<bool>();
  BodySanitizeStats st;
  if (*kind == BodyKind::Pixel2D) {
    const json& conf = body.at("confidence");
    for (const auto& [name, v] : body.at("keypoints").items()) {
      const double u = finite_or_nan(v.at(0)), w = finite_or_nan(v.at(1));
      double c = 0.0;
      if (const auto ci = conf.find(name); ci != conf.end() && ci->is_number()) c = ci->get<double>();
      if (!std::isfinite(u) || !std::isfinite(w) || !std::isfinite(c)) {
        ++st.nonfinite;
        if (st.first_nonfinite.empty()) st.first_nonfinite = name;
        c = 0.0;
      }
      if (c < 0.0 || c > 1.0) {
        ++st.conf_clamped;
        if (st.first_conf_clamped.empty()) st.first_conf_clamped = name;
        c = std::clamp(c, 0.0, 1.0);
      }
      out.body[name] = Eigen::Vector3d(u, w, 0.0);
      out.body_conf[name] = c;
    }
  } else {
    SkeletonFrame tmp;
    st = camera3d_body_to_frame(body, max_abs_m, tmp);
    out.body = std::move(tmp.keypoints);
    out.body_conf = std::move(tmp.confidence);
  }
  if (const auto wi = body.find("wrist_image_xy"); wi != body.end() && wi->is_object()) {
    for (const auto& [side, xy] : wi->items()) {
      if (side != "left" && side != "right") continue;
      const Eigen::Vector2d p(finite_or_nan(xy.at(0)), finite_or_nan(xy.at(1)));
      if (p.allFinite()) out.wrist_image_xy[side == "left" ? 0 : 1] = p;
    }
  }
  if (const auto hs = result.find("hands"); hs != result.end() && hs->is_array()) {
    for (const json& h : *hs) {
      const std::string side = h.at("side").get<std::string>();
      HandObservation ho;
      bool ok = side == "left" || side == "right";
      ho.side = side == "left" ? HandSide::Left : HandSide::Right;
      const json& c = h.at("confidence");
      ho.confidence = c.is_number() ? c.get<double>() : std::numeric_limits<double>::quiet_NaN();
      ok = ok && std::isfinite(ho.confidence);
      for (const auto& [idx, v] : h.at("landmarks").items()) {
        const Eigen::Vector3d p(finite_or_nan(v.at(0)), finite_or_nan(v.at(1)),
                                finite_or_nan(v.at(2)));
        // Wrist-relative: a hand spans ~0.2 m; !(<=) also catches a NaN bound.
        if (!p.allFinite() || !(p.cwiseAbs().maxCoeff() <= max_hand_rel_m)) ok = false;
        // Keys are MediaPipe indices ("0".."20"); anything else is ignored
        // (the assembler merges 0/5/9/17 only).
        if (idx.empty() || idx.size() > 2 ||
            !std::all_of(idx.begin(), idx.end(), [](char ch) { return ch >= '0' && ch <= '9'; }))
          continue;
        ho.landmarks[std::stoi(idx)] = p;
      }
      if (!ok) {
        ++st.dropped_hands;
        continue;
      }
      ho.confidence = std::clamp(ho.confidence, 0.0, 1.0);
      out.hands.push_back(std::move(ho));
    }
  }
  return st;
}

// ----------------------------------------------------------- IpcFrameSource --
IpcFrameSource::IpcFrameSource(IpcSourceConfig cfg, std::function<void()> on_event_overflow)
    : cfg_(std::move(cfg)), events_(std::move(on_event_overflow)) {}

IpcFrameSource::~IpcFrameSource() {
  try {
    stop();
  } catch (...) {
  }
  for (std::thread* t : {&capture_, &tx_, &supervisor_})
    if (t->joinable()) t->join();
}

void IpcFrameSource::set_session_loss_handler(std::function<void(const std::string&)> handler) {
  std::lock_guard<std::mutex> lk(mtx_);
  loss_handler_ = std::move(handler);
}

void IpcFrameSource::start() {
  std::lock_guard<std::mutex> lk(mtx_);
  if (started_) throw std::logic_error("IpcFrameSource::start called twice");
  if (cfg_.sidecar_cmd.empty()) throw std::invalid_argument("IpcFrameSource: sidecar_cmd is empty");
  if (cfg_.max_in_flight < 1 || cfg_.heartbeat_ms < 1)
    throw std::invalid_argument("IpcFrameSource: max_in_flight / heartbeat_ms must be >= 1");
#ifdef _WIN32
  WSADATA wsa{};
  if (const int rc = WSAStartup(MAKEWORD(2, 2), &wsa); rc != 0)
    throw std::runtime_error("IpcFrameSource: WSAStartup failed: " + std::to_string(rc));
  wsa_ = true;
#endif
  started_ = true;
  supervisor_ = std::thread([this] { supervisor_main(); });
  tx_ = std::thread([this] { tx_main(); });
  if (cfg_.capture_fps > 0.0) capture_ = std::thread([this] { capture_main(); });
}

void IpcFrameSource::stop() {
  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (stopped_) return;
    stopped_ = true;
    stopping_ = true;
  }
  state_cv_.notify_all();
  tx_cv_.notify_all();
  // capture / tx first (no FRAME after our BYE), then the supervisor, which
  // sends BYE, drains, waits for the process and terminates the job.
  for (std::thread* t : {&capture_, &tx_, &supervisor_})
    if (t->joinable()) t->join();
  slot_.stop();
  set_state(SourceState::Stopped);
  bool wsa = false;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    std::swap(wsa, wsa_);
  }
#ifdef _WIN32
  if (wsa) WSACleanup();
#else
  (void)wsa;
#endif
}

bool IpcFrameSource::is_stopping() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return stopping_;
}

std::optional<FrameItem> IpcFrameSource::next_frame(double timeout_s) { return slot_.take(timeout_s); }

std::vector<OperatorEvent> IpcFrameSource::drain_events() { return events_.drain(); }

void IpcFrameSource::request_respawn() {
  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (stopping_ || state_.load() != SourceState::Lost) return;
    respawn_requested_ = true;
  }
  log_message(LogLevel::Warn, std::string("ipc: respawn requested (operator reset)") +
                                  (cleanup_pending_.load()
                                       ? "; queued until the previous sidecar is gone"
                                       : ""));
  state_cv_.notify_all();
}

bool IpcFrameSource::submit_frame(int w, int h, std::vector<std::uint8_t> rgb, std::size_t stride,
                                  std::shared_ptr<const DepthImage> depth) {
  if (w < 1 || w > 65535 || h < 1 || h > 65535)
    throw std::invalid_argument("submit_frame: w/h out of range");
  if (stride == 0) stride = static_cast<std::size_t>(w) * 3;
  if (stride < static_cast<std::size_t>(w) * 3 || rgb.size() != stride * static_cast<std::size_t>(h))
    throw std::invalid_argument("submit_frame: rgb size != stride * h");
  if (ipc::kFrameSubHeaderSize + rgb.size() > ipc::kMaxPayload)
    throw std::invalid_argument("submit_frame: frame larger than the IPC payload cap");
  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (stopping_) return false;
    ++stats_.frames_submitted;
    if (pending_ && session_ready_) ++stats_.drop_tx;  // ipc.drop_tx
    OutFrame f;
    f.frame_id = next_frame_id_++;
    f.capture_t = perf_now_seconds();
    f.w = w;
    f.h = h;
    f.stride = stride;
    f.pixels = std::move(rgb);
    f.depth = std::move(depth);
    pending_ = std::move(f);
  }
  tx_cv_.notify_one();
  return true;
}

IpcStats IpcFrameSource::stats() const {
  std::lock_guard<std::mutex> lk(mtx_);
  IpcStats s = stats_;
  s.in_flight = in_flight_.size();
  return s;
}

bool IpcFrameSource::wait_state(SourceState s, double timeout_s) const {
  std::unique_lock<std::mutex> lk(mtx_);
  return state_cv_.wait_for(lk, std::chrono::duration<double>(std::max(timeout_s, 0.0)),
                            [&] { return state_.load() == s; });
}

void IpcFrameSource::set_state(SourceState s) {
  {
    std::lock_guard<std::mutex> lk(mtx_);
    state_.store(s);
  }
  state_cv_.notify_all();
}

void IpcFrameSource::lose(const std::string& reason, bool estop) {
  std::function<void(const std::string&)> handler;
  std::shared_ptr<Session> s;
  bool stopping = false;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    stopping = stopping_;
    handler = loss_handler_;
    stats_.last_loss_reason = reason;
    s = std::move(session_);
    session_ready_ = false;
  }
  if (stopping) {
    log_message(LogLevel::Info, "ipc: session ended during shutdown: " + reason);
  } else if (estop) {
    log_message(LogLevel::Error, "ipc: sidecar session lost: " + reason);
    // E-stop first, then clean up (the process kill can take a moment).
    if (handler) {
      try {
        handler(reason);
      } catch (const std::exception& e) {
        log_message(LogLevel::Error, std::string("ipc: session-loss handler failed: ") + e.what());
      } catch (...) {
        log_message(LogLevel::Error, "ipc: session-loss handler failed");
      }
    }
  } else {
    log_message(LogLevel::Error, "ipc: sidecar session failed: " + reason);
  }
  if (s) s->close_for_send();
  {
    std::lock_guard<std::mutex> lk(mtx_);
    in_flight_.clear();  // session end clears every credit (§4.7)
    sent_log_.clear();
    pending_.reset();
  }
  tx_cv_.notify_all();
  (void)slot_.try_take();  // no observation of the dead session reaches control
  // Lost is published at once (the E-stop is already latched): the process
  // cleanup (Child destructor at the end of run_session, bounded waits) runs
  // afterwards on this thread, and a respawn requested meanwhile is queued —
  // supervisor_main starts it only after run_session() returned.
  if (!stopping) {
    lost_pending_ = true;
    cleanup_pending_.store(true);
    set_state(SourceState::Lost);
  }
}

void IpcFrameSource::supervisor_main() {
  for (;;) {
    lost_pending_ = false;
    config_failed_ = false;
    try {
      run_session();
    } catch (const std::exception& e) {
      if (!lost_pending_ && !config_failed_)
        lose(std::string("supervisor error: ") + e.what(), true);
    } catch (...) {
      if (!lost_pending_ && !config_failed_) lose("supervisor error", true);
    }
    cleanup_pending_.store(false);  // run_session returned: the Child is gone
    if (config_failed_) set_state(SourceState::Stopped);
    else if (lost_pending_) set_state(SourceState::Lost);
    std::unique_lock<std::mutex> lk(mtx_);
    if (config_failed_ && !stopping_) {
      // Config error (only rejected HELLOs): no respawn, just wait for stop().
      state_cv_.wait(lk, [&] { return stopping_; });
      return;
    }
    state_cv_.wait(lk, [&] { return stopping_ || respawn_requested_; });
    if (stopping_) return;
    respawn_requested_ = false;
  }
}

void IpcFrameSource::run_session() {
  const double t_spawn = perf_now_seconds();
  const double ready_deadline = t_spawn + cfg_.ready_timeout_s;
  const std::uint64_t sid = session_id_.fetch_add(1) + 1;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    ++stats_.sessions;
    in_flight_.clear();
    sent_log_.clear();
    pending_.reset();
    last_sent_id_ = 0;
    last_delivered_id_ = 0;
    session_ready_ = false;
    tx_failed_ = false;
    tx_error_.clear();
  }
  set_state(SourceState::Connecting);

  int port = 0;
  SockGuard listener(make_listener(port));
  port_.store(port);
  const std::string token = random_hex(ipc::kTokenHexLen / 2);
  const std::string session_name = std::to_string(sid) + "-" + random_hex(4);
  Child child;
  try {
    child.spawn(cfg_.sidecar_cmd + " --host 127.0.0.1 --port " + std::to_string(port),
                cfg_.working_dir, token);
  } catch (const std::exception& e) {
    port_.store(0);
    lose(std::string("spawn failed: ") + e.what(), false);
    return;
  }
  spawn_pid_.store(child.pid());
  log_message(LogLevel::Info, "ipc: session " + session_name + ": sidecar pid " +
                                  std::to_string(child.pid()) + " on 127.0.0.1:" +
                                  std::to_string(port));

  // ---- accept loop: until a valid HELLO, the READY deadline, or the process dies.
  struct Pending {
    sock_t s;
    std::vector<std::uint8_t> buf;
    double deadline;
  };
  std::vector<Pending> pend;
  auto close_pending = [&] {
    for (auto& p : pend) close_sock(p.s);
    pend.clear();
  };
  std::uint64_t rejected = 0, rejected_ours = 0;
  // pid field of a (possibly invalid) HELLO payload; 0 when absent / unparsable.
  auto payload_pid = [](const std::uint8_t* payload, std::size_t n) -> std::uint32_t {
    try {
      const json b = ipc::parse_json_object(payload, n);
      const auto it = b.find("pid");
      if (it != b.end() && it->is_number_integer()) {
        const auto v = it->get<std::int64_t>();
        if (v > 0 && v <= 0xFFFFFFFFll) return static_cast<std::uint32_t>(v);
      }
    } catch (...) {
    }
    return 0;
  };
  // pid: from the HELLO (0 = none). Only a rejected HELLO from OUR spawned
  // sidecar (Child::owns) can make this session a config error; a stray
  // client's bad HELLO cannot.
  auto reject = [&](Pending& p, const std::string& why, bool send_ack, std::uint32_t pid) {
    if (send_ack) {
      try {
        const auto b = ipc::encode_json(ipc::MsgType::HelloAck, 0, {{"accepted", false}, {"reason", why}});
        send_all(p.s, b.data(), b.size());
      } catch (...) {
      }
    }
    close_sock(p.s);
    p.s = kBadSock;
    ++rejected;
    const bool ours = child.owns(pid);
    if (ours) ++rejected_ours;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      ++stats_.rejected_hellos;
    }
    log_message(LogLevel::Warn,
                "ipc: rejected connection: " + why +
                    (ours ? " (our sidecar, pid " + std::to_string(pid) + ")"
                          : pid != 0 ? " (pid " + std::to_string(pid) + ", not our sidecar)"
                                     : std::string(" (stray)")));
  };
  auto config_error = [&] {
    log_message(LogLevel::Error, "ipc: our sidecar's HELLO was rejected (bad token / major "
                                 "mismatch; " + std::to_string(rejected) +
                                     " rejected in all): config error, no respawn");
    {
      std::lock_guard<std::mutex> lk(mtx_);
      stats_.last_loss_reason = "handshake rejected";
    }
    config_failed_ = true;  // -> Stopped in supervisor_main, after the process is gone
  };

  sock_t sess = kBadSock;
  std::vector<std::uint8_t> carry;
  json hello;
  while (sess == kBadSock) {
    if (is_stopping()) {
      close_pending();
      return;
    }
    const double now = perf_now_seconds();
    int code = 0;
    if (now >= ready_deadline || child.exited(&code)) {
      close_pending();
      port_.store(0);
      if (rejected_ours > 0) {
        config_error();
      } else if (now >= ready_deadline) {
        lose("no valid HELLO / READY within " + std::to_string(cfg_.ready_timeout_s) + " s" +
                 (rejected > 0 ? " (" + std::to_string(rejected) + " stray connection(s) rejected)"
                               : std::string()),
             false);
      } else {
        lose("sidecar exited (code " + std::to_string(code) + ") before HELLO", true);
      }
      return;
    }
    std::vector<sock_t> socks{listener.s};
    for (const auto& p : pend) socks.push_back(p.s);
    const std::vector<bool> rd = wait_readable(socks, kPollS);
    if (rd[0]) {
      sock_t c = ::accept(listener.s, nullptr, nullptr);
      if (c != kBadSock) {
        no_inherit(c);
        set_session_options(c, cfg_.send_timeout_s);
        if (pend.size() >= kMaxPending) {
          // Evict the oldest connection that has sent nothing yet (a silent
          // stray; the real sidecar sends its HELLO right after connecting),
          // else the oldest. It is removed below (indices must match rd here).
          std::size_t victim = 0;
          for (std::size_t i = 0; i < pend.size(); ++i)
            if (pend[i].buf.empty()) {
              victim = i;
              break;
            }
          close_sock(pend[victim].s);
          pend[victim].s = kBadSock;
        }
        pend.push_back({c, {}, std::min(now + cfg_.hello_timeout_s, ready_deadline)});
      }
    }
    for (std::size_t i = 0; i < pend.size() && sess == kBadSock; ++i) {
      Pending& p = pend[i];
      // rd has one entry per socket present at select() time (listener first).
      if (p.s == kBadSock || i + 1 >= rd.size() || !rd[i + 1]) continue;
      const int k = recv_append(p.s, p.buf);
      if (k <= 0) {
        close_sock(p.s);
        p.s = kBadSock;
        continue;
      }
      if (p.buf.size() < ipc::kHeaderSize) continue;
      std::optional<ipc::Header> hdr;
      try {
        const ipc::Header h = ipc::unpack_header(p.buf.data(), p.buf.size());
        if (h.type != ipc::MsgType::Hello || h.seq != 0 || h.payload_len > kMaxHelloBytes) {
          reject(p, "first message must be HELLO (seq 0)", false, 0);
          continue;
        }
        hdr = h;
        if (p.buf.size() < ipc::kHeaderSize + h.payload_len) continue;
        const ipc::Message m = ipc::decode_payload(h, p.buf.data() + ipc::kHeaderSize, h.payload_len);
        if (!ipc::token_equal(token, m.body.at("token").get<std::string>())) {
          reject(p, "bad token", true, payload_pid(p.buf.data() + ipc::kHeaderSize, h.payload_len));
          continue;
        }
        if (cfg_.require_operator_reacquired && m.body.value("minor", std::int64_t{0}) < 1) {
          reject(p,
                 "sidecar protocol minor " + std::to_string(m.body.value("minor", std::int64_t{0})) +
                     " < 1 cannot report operator re-acquisition (body.operator_reacquired); "
                     "required for a non-sim publisher",
                 true, payload_pid(p.buf.data() + ipc::kHeaderSize, h.payload_len));
          continue;
        }
        sess = p.s;
        p.s = kBadSock;
        carry.assign(p.buf.begin() + static_cast<std::ptrdiff_t>(ipc::kHeaderSize + h.payload_len),
                     p.buf.end());
        hello = m.body;
      } catch (const ipc::IpcError& e) {
        const std::uint32_t pid =
            hdr ? payload_pid(p.buf.data() + ipc::kHeaderSize, hdr->payload_len) : 0;
        if (e.code() == ipc::Errc::MajorMismatch)
          reject(p, "major mismatch", true, pid);
        else
          reject(p, std::string("bad HELLO: ") + e.what(), false, pid);
      }
    }
    const double t = perf_now_seconds();
    std::vector<Pending> keep;
    for (auto& p : pend) {
      if (p.s == kBadSock) continue;
      if (t >= p.deadline) {
        close_sock(p.s);  // silent stray connection: never blocks the real sidecar
        continue;
      }
      keep.push_back(std::move(p));
    }
    pend = std::move(keep);
  }
  close_pending();
  listener.reset();
  port_.store(0);

  auto S = std::make_shared<Session>(sess);
  hello_pid_.store(static_cast<std::uint32_t>(hello.value("pid", 0)));
  child.adopt(hello_pid_.load());
  const json ack = {{"accepted", true},
                    {"major", ipc::kProtoMajor},
                    {"minor", ipc::kProtoMinor},
                    {"session_id", session_name},
                    {"heartbeat_ms", cfg_.heartbeat_ms},
                    {"image", {{"w", cfg_.image_w}, {"h", cfg_.image_h}, {"format", "rgb8"}}},
                    {"max_in_flight", cfg_.max_in_flight}};
  {
    std::lock_guard<std::mutex> lk(mtx_);
    session_ = S;
  }
  if (!S->send_json(ipc::MsgType::HelloAck, ack)) {
    lose("sending HELLO_ACK failed", true);
    return;
  }
  set_state(SourceState::Loading);
  log_message(LogLevel::Info, "ipc: session " + session_name + " accepted (sidecar pid " +
                                  std::to_string(hello_pid_.load()) + ", body " +
                                  hello.value("body_backend", std::string("?")) + "/" +
                                  hello.value("body_kind", std::string("?")) + ")");

  // ---- session loop: rx, heartbeat tx, watchdogs.
  ipc::SeqTracker rx_seq(1);  // HELLO was seq 0
  std::vector<std::uint8_t> rbuf = std::move(carry);
  const double hb_interval = cfg_.heartbeat_ms / 1000.0;
  double next_hb = perf_now_seconds();
  double last_hb_rx = next_hb;
  bool ready = false;
  RateLog nonfinite_log, range_log, clamp_log, kind_log, error_log, slow_log, hand_log, depth_log;
  // One assembler per session (fresh lift/filter state, like a respawned Python
  // backend); pixel2d lift variant from the backend the sidecar actually built.
  const std::string hello_backend = hello.value("body_backend", std::string());
  const std::int64_t peer_minor = hello.value("minor", std::int64_t{0});
  const bool legacy_peer = peer_minor < 1;  // no body.operator_reacquired
  bool legacy_first_seen = false;
  // operator_reacquired of a RESULT that is not delivered as a body frame
  // (stale / late / no depth / unsupported): carried to the next delivered
  // item so the HOLD is never skipped (re-review #4 F2).
  bool pending_reacq = false;
  if (legacy_peer)
    log_message(LogLevel::Warn, "ipc: sidecar protocol minor " + std::to_string(peer_minor) +
                                    " < 1 reports no operator re-acquisition: the operator HOLD "
                                    "latches at the session's first result");
  SkeletonAssembler assembler(AssemblerConfig::from_yaml(
      cfg_.assembler_cfg,
      (hello_backend == "rtmpose" || hello_backend == "mediapipe") ? hello_backend : ""));
  if (cfg_.deproject) assembler.set_deprojector(cfg_.deproject, cfg_.depth_scale);
  double win_start = perf_now_seconds();
  std::uint64_t win_results = 0, win_stale = 0;
  std::vector<double> win_infer;

  // RESULT handling; returns an error text for a protocol violation.
  auto on_result = [&](const json& b, double now) -> std::string {
    const auto fid = b.at("frame_id").get<std::uint64_t>();
    const std::string status = b.at("status").get<std::string>();
    if (status == "ok") {
      const auto bit = b.find("body");
      if (bit != b.end() && bit->is_object())
        if (const auto r = bit->find("operator_reacquired"); r != bit->end() && r->is_boolean() &&
                                                             r->get<bool>())
          pending_reacq = true;
    }
    std::optional<FrameItem> item;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      if (fid > last_sent_id_ || fid == 0)
        return "RESULT for frame_id " + std::to_string(fid) + " that was never sent";
      ++stats_.results;
      // Release the credit of every in-flight frame_id <= fid (§4.7).
      in_flight_.erase(in_flight_.begin(), in_flight_.upper_bound(fid));
      if (status == "dropped") {
        ++stats_.results_dropped;
      } else {
        if (status == "ok") ++stats_.results_ok;
        else if (status == "no_body") ++stats_.results_no_body;
        else ++stats_.results_error;
        ++win_results;
        if (const auto it = b.find("infer_ms"); it != b.end() && it->is_number())
          win_infer.push_back(it->get<double>());
        const SentFrame* sent = nullptr;
        for (const SentFrame& sf : sent_log_)
          if (sf.frame_id == fid) sent = &sf;
        if (!sent || fid <= last_delivered_id_) {
          ++stats_.late;
        } else if (now - sent->capture_t > cfg_.max_result_age_s) {
          ++stats_.stale;  // ipc.stale
          ++win_stale;
        } else {
          FrameItem fi;
          fi.frame_id = fid;
          fi.frame.timestamp = sent->capture_t;
          fi.no_body = true;
          if (status == "ok") {
            KeypointFrame kf;
            kf.frame_id = fid;
            kf.capture_ts = sent->capture_t;
            kf.image_w = sent->w;
            kf.image_h = sent->h;
            const BodySanitizeStats bs =
                result_to_keypoint_frame(b, cfg_.max_keypoint_abs_m, kf, cfg_.max_hand_rel_m);
            stats_.nonfinite_keypoints += bs.nonfinite;
            stats_.out_of_range_keypoints += bs.out_of_range;
            stats_.clamped_confidences += bs.conf_clamped;
            stats_.dropped_hands += bs.dropped_hands;
            const std::string in_frame = "' in frame " + std::to_string(fid);
            if (bs.nonfinite > 0 && nonfinite_log.due(now))
              log_message(LogLevel::Warn, "ipc: non-finite keypoint '" + bs.first_nonfinite +
                                              in_frame + ": confidence -> 0");
            if (bs.out_of_range > 0 && range_log.due(now)) {
              char lim[32];
              std::snprintf(lim, sizeof(lim), "%.3g", cfg_.max_keypoint_abs_m);
              log_message(LogLevel::Warn, "ipc: keypoint '" + bs.first_out_of_range + in_frame +
                                              " beyond " + lim +
                                              " m: treated as non-finite, confidence -> 0");
            }
            if (bs.conf_clamped > 0 && clamp_log.due(now))
              log_message(LogLevel::Warn, "ipc: confidence of '" + bs.first_conf_clamped +
                                              in_frame + " outside [0, 1]: clamped");
            if (bs.dropped_hands > 0 && hand_log.due(now))
              log_message(LogLevel::Warn, "ipc: hand with a non-finite / out-of-range value in "
                                          "frame " + std::to_string(fid) + ": dropped");
            const bool pixel = kf.body_kind == BodyKind::Pixel2D;
            if (pixel && (!sent->depth || !assembler.has_deprojector())) {
              // No device layer yet (P6): nothing supplies depth / intrinsics.
              ++stats_.no_depth;
              if (depth_log.due(now))
                log_message(LogLevel::Warn,
                            std::string("ipc: pixel2d body in frame ") + std::to_string(fid) +
                                " needs " + (sent->depth ? "a deprojector" : "its depth image") +
                                " (device layer, P6): treated as no_body");
            } else {
              try {
                std::optional<DepthImageView> dv;
                if (pixel) dv = sent->depth->view();
                fi.frame = assembler.assemble(kf, dv);
                // A sidecar older than minor 1 never reports re-acquisition:
                // treat its first ok RESULT of the session as one, so the
                // operator HOLD latches at every session start (later losses
                // latch via the source-timeout rule). See APP_LOOP_AND_IPC.md.
                fi.frame.operator_reacquired =
                    kf.operator_reacquired || (legacy_peer && !legacy_first_seen);
                legacy_first_seen = true;
                fi.no_body = false;
              } catch (const std::invalid_argument& e) {
                ++stats_.unsupported_kind;
                if (kind_log.due(now))
                  log_message(LogLevel::Warn, std::string("ipc: frame ") + std::to_string(fid) +
                                                  " not assembled (" + e.what() +
                                                  "): treated as no_body");
              }
            }
          } else if (status == "error" && error_log.due(now)) {
            const auto e = b.find("error");
            log_message(LogLevel::Warn, "ipc: sidecar frame error: " +
                                            (e != b.end() && e->is_string() ? e->get<std::string>()
                                                                            : std::string("?")));
          }
          if (pending_reacq) {
            fi.frame.operator_reacquired = true;  // delivered (body or no_body item)
            pending_reacq = false;
          }
          last_delivered_id_ = fid;
          ++stats_.delivered;
          item = std::move(fi);
        }
      }
    }
    tx_cv_.notify_all();
    if (item) slot_.put(std::move(*item));
    return {};
  };

  for (;;) {
    if (is_stopping()) break;
    double now = perf_now_seconds();
    if (!ready && now >= ready_deadline) {
      lose("no READY within " + std::to_string(cfg_.ready_timeout_s) + " s", false);
      return;
    }
    if (ready && now - last_hb_rx > cfg_.heartbeat_timeout_s) {
      lose("heartbeat timeout (no HEARTBEAT for " + std::to_string(now - last_hb_rx) + " s)", true);
      return;
    }
    {
      std::unique_lock<std::mutex> lk(mtx_);
      if (tx_failed_) {
        const std::string why = tx_error_;
        lk.unlock();
        lose("sending FRAME failed: " + why, true);
        return;
      }
    }
    if (now >= next_hb) {
      std::uint64_t results = 0, sent = 0, drop = 0;
      {
        std::lock_guard<std::mutex> lk(mtx_);
        results = stats_.results;
        sent = stats_.frames_sent;
        drop = stats_.drop_tx;
      }
      const json hb = {{"state", ready ? "ready" : "loading"},
                       {"sent_ns", static_cast<std::int64_t>(std::llround(now * 1e9))},
                       {"frames_in", results},
                       {"frames_out", sent},
                       {"dropped", drop},
                       {"last_infer_ms", nullptr}};
      if (!S->send_json(ipc::MsgType::Heartbeat, hb)) {
        lose("sending HEARTBEAT failed (error " + std::to_string(sock_error()) + ")", true);
        return;
      }
      next_hb = std::max(next_hb + hb_interval, now);
    }
    if (now - win_start >= 1.0) {
      if (win_results > 0 && 2 * win_stale > win_results && slow_log.due(now)) {
        std::sort(win_infer.begin(), win_infer.end());
        const double p95 =
            win_infer.empty()
                ? 0.0
                : win_infer[std::min(win_infer.size() - 1,
                                     static_cast<std::size_t>(0.95 * win_infer.size()))];
        log_message(LogLevel::Warn, "ipc: sidecar too slow: p95 infer " + std::to_string(p95) +
                                        " ms, " + std::to_string(win_stale) + "/" +
                                        std::to_string(win_results) + " results stale in 1 s");
      }
      win_start = now;
      win_results = win_stale = 0;
      win_infer.clear();
    }
    const double wait = std::clamp(std::min(next_hb - now, kPollS), 0.0, kPollS);
    if (wait_readable({S->sock}, wait)[0]) {
      const int k = recv_append(S->sock, rbuf);
      if (k == 0) {
        lose("connection closed by the sidecar (EOF)", true);
        return;
      }
      if (k < 0) {
        lose("connection reset by the sidecar (error " + std::to_string(sock_error()) + ")", true);
        return;
      }
    } else {
      // Nothing to read: only then check the process, so a final ERROR/BYE that
      // is still buffered is read (and reported) before "exited".
      int code = 0;
      if (child.exited(&code)) {
        lose("sidecar exited (code " + std::to_string(code) + ")", true);
        return;
      }
    }
    now = perf_now_seconds();
    std::size_t off = 0;
    std::string fail;
    try {
      while (fail.empty() && rbuf.size() - off >= ipc::kHeaderSize) {
        const ipc::Header h = ipc::unpack_header(rbuf.data() + off, rbuf.size() - off);
        if (rbuf.size() - off < ipc::kHeaderSize + h.payload_len) break;
        rx_seq.check(h.seq);
        const ipc::Message m =
            ipc::decode_payload(h, rbuf.data() + off + ipc::kHeaderSize, h.payload_len);
        off += ipc::kHeaderSize + h.payload_len;
        switch (m.type) {
          case ipc::MsgType::Ready:
            if (ready) {
              fail = "protocol error: duplicate READY";
              break;
            }
            ready = true;
            last_hb_rx = now;  // the heartbeat watchdog is armed from here on
            {
              std::lock_guard<std::mutex> lk(mtx_);
              session_ready_ = true;
            }
            tx_cv_.notify_all();
            set_state(SourceState::Ready);
            log_message(LogLevel::Info,
                        "ipc: sidecar READY after " + std::to_string(now - t_spawn) + " s");
            break;
          case ipc::MsgType::Heartbeat:
            last_hb_rx = now;
            {
              std::lock_guard<std::mutex> lk(mtx_);
              ++stats_.heartbeats_rx;
            }
            break;
          case ipc::MsgType::Result:
            if (!ready) {
              fail = "protocol error: RESULT before READY";
              break;
            }
            fail = on_result(m.body, now);
            if (!fail.empty()) fail = "protocol error: " + fail;
            break;
          case ipc::MsgType::Error:
            if (m.body.at("fatal").get<bool>()) {
              fail = "sidecar fatal ERROR " + m.body.at("code").get<std::string>() + ": " +
                     m.body.at("message").get<std::string>();
            } else {
              log_message(LogLevel::Warn, "ipc: sidecar ERROR " +
                                              m.body.at("code").get<std::string>() + ": " +
                                              m.body.at("message").get<std::string>());
            }
            break;
          case ipc::MsgType::Bye:
            fail = "sidecar sent BYE: " + m.body.at("reason").get<std::string>();
            break;
          default:
            fail = std::string("protocol error: unexpected ") +
                   ipc::msg_type_name(static_cast<std::uint16_t>(m.type)) + " from the sidecar";
            break;
        }
      }
    } catch (const ipc::IpcError& e) {
      fail = std::string("protocol error: ") + ipc::errc_name(e.code()) + ": " + e.what();
    } catch (const std::exception& e) {
      fail = std::string("protocol error: ") + e.what();
    }
    if (!fail.empty()) {
      lose(fail, true);
      return;
    }
    rbuf.erase(rbuf.begin(), rbuf.begin() + static_cast<std::ptrdiff_t>(off));
  }

  // ---- shutdown (stop()): BYE -> sidecar drains -> its BYE -> close -> exit.
  {
    std::lock_guard<std::mutex> lk(mtx_);
    session_ = nullptr;
    session_ready_ = false;
    in_flight_.clear();
  }
  try {
    S->send_json(ipc::MsgType::Bye, {{"reason", "shutdown"}}, /*final_bye=*/true);
  } catch (...) {
  }
  const double drain_end = perf_now_seconds() + cfg_.drain_s;
  bool got_bye = false;
  ipc::SeqTracker seq = rx_seq;
  std::size_t off = 0;
  while (!got_bye) {
    const double left = drain_end - perf_now_seconds();
    if (left <= 0.0) break;
    if (wait_readable({S->sock}, std::min(left, kPollS))[0]) {
      if (recv_append(S->sock, rbuf) <= 0) break;
    }
    try {
      while (rbuf.size() - off >= ipc::kHeaderSize) {
        const ipc::Header h = ipc::unpack_header(rbuf.data() + off, rbuf.size() - off);
        if (rbuf.size() - off < ipc::kHeaderSize + h.payload_len) break;
        seq.check(h.seq);
        off += ipc::kHeaderSize + h.payload_len;
        if (h.type == ipc::MsgType::Bye) got_bye = true;
      }
    } catch (const ipc::IpcError&) {
      break;
    }
  }
  S->close_for_send();
  if (!child.wait_exit(cfg_.exit_wait_s))
    log_message(LogLevel::Warn, "ipc: sidecar did not exit within " +
                                    std::to_string(cfg_.exit_wait_s) + " s: terminating it");
  log_message(LogLevel::Info, std::string("ipc: session closed (sidecar BYE: ") +
                                  (got_bye ? "yes" : "no") + ")");
  // Child's destructor terminates the job (no-op when everything exited).
}

void IpcFrameSource::tx_main() {
  std::unique_lock<std::mutex> lk(mtx_);
  for (;;) {
    tx_cv_.wait(lk, [&] {
      return stopping_ || (session_ && session_ready_ && pending_ &&
                           in_flight_.size() < static_cast<std::size_t>(cfg_.max_in_flight));
    });
    if (stopping_) return;
    std::shared_ptr<Session> S = session_;
    OutFrame f = std::move(*pending_);
    pending_.reset();
    in_flight_[f.frame_id] = f.capture_t;
    last_sent_id_ = f.frame_id;
    sent_log_.push_back({f.frame_id, f.capture_t, f.w, f.h, std::move(f.depth)});
    if (sent_log_.size() > kSentLog) sent_log_.pop_front();
    if (sent_log_.size() > kDepthKeep) sent_log_[sent_log_.size() - 1 - kDepthKeep].depth.reset();
    ++stats_.frames_sent;
    stats_.max_in_flight_seen = std::max(stats_.max_in_flight_seen, in_flight_.size());
    lk.unlock();
    ipc::FrameHeader fh;
    fh.frame_id = f.frame_id;
    fh.capture_ns = static_cast<std::int64_t>(std::llround(f.capture_t * 1e9));
    fh.w = static_cast<std::uint16_t>(f.w);
    fh.h = static_cast<std::uint16_t>(f.h);
    fh.stride = static_cast<std::uint32_t>(f.stride);
    fh.format = ipc::kFrameFormatRgb8;
    const bool ok = S->send_frame(fh, f.pixels);
    const int err = ok ? 0 : sock_error();
    lk.lock();
    if (!ok && session_ == S && !tx_failed_) {
      tx_failed_ = true;
      tx_error_ = "error " + std::to_string(err);
    }
  }
}

void IpcFrameSource::capture_main() {
  const auto period = std::chrono::duration<double>(1.0 / cfg_.capture_fps);
  auto next = std::chrono::steady_clock::now();
  std::uint8_t shade = 0;
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(mtx_);
      if (state_cv_.wait_until(lk, next, [&] { return stopping_; })) return;
    }
    std::vector<std::uint8_t> px(static_cast<std::size_t>(cfg_.image_w) * cfg_.image_h * 3, shade++);
    if (!submit_frame(cfg_.image_w, cfg_.image_h, std::move(px))) return;
    next += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
    const auto now = std::chrono::steady_clock::now();
    if (next < now) next = now;
  }
}

}  // namespace itu

#include "itu/win32_hotkey.hpp"

#include "itu/log.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace itu {

namespace {

// Virtual-key codes (winuser.h). Numeric so the table (and the tests) build on
// every platform; checked against the SDK macros below on Windows.
constexpr int kVkBack = 0x08, kVkTab = 0x09, kVkReturn = 0x0D, kVkShift = 0x10,
              kVkControl = 0x11, kVkMenu = 0x12, kVkEscape = 0x1B, kVkSpace = 0x20,
              kVkPrior = 0x21, kVkNext = 0x22, kVkEnd = 0x23, kVkHome = 0x24, kVkLeft = 0x25,
              kVkUp = 0x26, kVkRight = 0x27, kVkDown = 0x28, kVkInsert = 0x2D,
              kVkDelete = 0x2E, kVkF1 = 0x70, kVkLShift = 0xA0, kVkRShift = 0xA1,
              kVkLControl = 0xA2, kVkRControl = 0xA3, kVkLMenu = 0xA4, kVkRMenu = 0xA5;
#ifdef _WIN32
static_assert(kVkBack == VK_BACK && kVkTab == VK_TAB && kVkReturn == VK_RETURN &&
              kVkShift == VK_SHIFT && kVkControl == VK_CONTROL && kVkMenu == VK_MENU &&
              kVkEscape == VK_ESCAPE && kVkSpace == VK_SPACE && kVkPrior == VK_PRIOR &&
              kVkNext == VK_NEXT && kVkEnd == VK_END && kVkHome == VK_HOME &&
              kVkLeft == VK_LEFT && kVkUp == VK_UP && kVkRight == VK_RIGHT &&
              kVkDown == VK_DOWN && kVkInsert == VK_INSERT && kVkDelete == VK_DELETE &&
              kVkF1 == VK_F1 && kVkF1 + 11 == VK_F12 && kVkLShift == VK_LSHIFT &&
              kVkRShift == VK_RSHIFT && kVkLControl == VK_LCONTROL &&
              kVkRControl == VK_RCONTROL && kVkLMenu == VK_LMENU && kVkRMenu == VK_RMENU,
              "virtual-key table out of sync with winuser.h");
#endif

struct Named {
  const char* name;
  int vk;
};
constexpr Named kNamed[] = {
    {"space", kVkSpace},     {"esc", kVkEscape},       {"enter", kVkReturn},
    {"tab", kVkTab},         {"backspace", kVkBack},   {"shift", kVkShift},
    {"shift_l", kVkLShift},  {"shift_r", kVkRShift},   {"ctrl", kVkControl},
    {"ctrl_l", kVkLControl}, {"ctrl_r", kVkRControl},  {"alt", kVkMenu},
    {"alt_l", kVkLMenu},     {"alt_r", kVkRMenu},      {"up", kVkUp},
    {"down", kVkDown},       {"left", kVkLeft},        {"right", kVkRight},
    {"home", kVkHome},       {"end", kVkEnd},          {"page_up", kVkPrior},
    {"page_down", kVkNext},  {"insert", kVkInsert},    {"delete", kVkDelete},
};

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

// Modifier group of a vk (generic + left/right), 0 = none.
int modifier_group(int vk) {
  if (vk == kVkShift || vk == kVkLShift || vk == kVkRShift) return 1;
  if (vk == kVkControl || vk == kVkLControl || vk == kVkRControl) return 2;
  if (vk == kVkMenu || vk == kVkLMenu || vk == kVkRMenu) return 3;
  return 0;
}
bool is_generic_modifier(int vk) { return vk == kVkShift || vk == kVkControl || vk == kVkMenu; }

// Same key, or a generic modifier and one of its sides (GetAsyncKeyState of the
// generic code is true whenever either side is down).
bool overlap(int a, int b) {
  if (a == b) return true;
  const int g = modifier_group(a);
  return g != 0 && g == modifier_group(b) && (is_generic_modifier(a) || is_generic_modifier(b));
}

double steady_seconds() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int hotkey_vk_from_name(const std::string& name) {
  const std::string n = lower(name);
  if (n.size() == 1) {
    const char c = n[0];
    if (c >= 'a' && c <= 'z') return 'A' + (c - 'a');  // VK 'A'..'Z' = ASCII upper
    if (c >= '0' && c <= '9') return c;                // VK '0'..'9' = ASCII
  }
  for (const auto& k : kNamed)
    if (n == k.name) return k.vk;
  if (n.size() >= 2 && n.size() <= 3 && n[0] == 'f') {
    int num = 0;
    bool digits = true;
    for (std::size_t i = 1; i < n.size(); ++i) {
      if (n[i] < '0' || n[i] > '9') digits = false;
      else num = num * 10 + (n[i] - '0');
    }
    if (digits && n[1] != '0' && num >= 1 && num <= 12) return kVkF1 + (num - 1);
  }
  throw std::invalid_argument(
      "unknown hotkey name '" + name +
      "' (expected a-z, 0-9, space, esc, enter, tab, backspace, shift[_l|_r], ctrl[_l|_r], "
      "alt[_l|_r], f1-f12, up, down, left, right, home, end, page_up, page_down, insert, "
      "delete)");
}

Win32HotkeyBackend::Win32HotkeyBackend(Win32HotkeyConfig cfg, KeyStateFn key_state,
                                       FocusFn focus, std::function<double()> clock)
    : cfg_(std::move(cfg)), key_state_(std::move(key_state)), focus_(std::move(focus)),
      clock_(clock ? std::move(clock) : std::function<double()>(&steady_seconds)) {
  if (!key_state_) throw std::invalid_argument("Win32HotkeyBackend: key_state function is empty");
  deadman_vk_ = hotkey_vk_from_name(cfg_.deadman_key);
  estop_vk_ = hotkey_vk_from_name(cfg_.estop_key);
  reset_vk_ = hotkey_vk_from_name(cfg_.reset_key);
  const struct {
    int a, b;
    const char *na, *nb;
  } pairs[] = {{deadman_vk_, estop_vk_, "deadman", "estop"},
               {deadman_vk_, reset_vk_, "deadman", "reset"},
               {estop_vk_, reset_vk_, "estop", "reset"}};
  for (const auto& p : pairs)
    if (overlap(p.a, p.b))
      throw std::invalid_argument(std::string("hotkey: the ") + p.na + " and " + p.nb +
                                  " keys must be different keys (deadman='" + cfg_.deadman_key +
                                  "', estop='" + cfg_.estop_key + "', reset='" + cfg_.reset_key +
                                  "')");
  if (!(std::isfinite(cfg_.poll_hz) && cfg_.poll_hz >= 20.0 && cfg_.poll_hz <= 1000.0))
    throw std::invalid_argument("hotkey: poll_hz must be in [20, 1000], got " +
                                std::to_string(cfg_.poll_hz));
  if (!(std::isfinite(cfg_.stale_s) && cfg_.stale_s >= 3.0 / cfg_.poll_hz && cfg_.stale_s <= 5.0))
    throw std::invalid_argument("hotkey: stale_s must be in [3 / poll_hz, 5] s, got " +
                                std::to_string(cfg_.stale_s));
  deadman_name_ = lower(cfg_.deadman_key);
  estop_name_ = lower(cfg_.estop_key);
}

Win32HotkeyBackend::~Win32HotkeyBackend() { stop(); }

void Win32HotkeyBackend::set_estop_handler(std::function<void(const std::string&)> h) {
  handler_ = std::move(h);
}

bool Win32HotkeyBackend::stale(double now) const {
  return now - last_poll_.load() > cfg_.stale_s;
}

bool Win32HotkeyBackend::is_pressed(const std::string& key) {
  if (!started_.load()) return false;
  const std::string k = lower(key);
  const bool unhealthy = faulted_.load() || stale(clock_());
  if (k == deadman_name_) return !unhealthy && deadman_.load();
  if (k == estop_name_) {
    const bool edge = estop_edge_unread_.exchange(false);
    return unhealthy || edge || estop_held_.load();
  }
  return false;
}

std::optional<std::string> Win32HotkeyBackend::health_fault() const {
  if (!started_.load()) return std::nullopt;
  if (faulted_.load()) {
    std::lock_guard<std::mutex> lk(fault_mtx_);
    return fault_reason_;
  }
  if (stale(clock_())) return std::string("hotkey stalled");
  return std::nullopt;
}

void Win32HotkeyBackend::call_handler(const std::string& reason) {
  if (!handler_) return;
  try {
    handler_(reason);
  } catch (const std::exception& e) {
    log_message(LogLevel::Error, std::string("hotkey estop handler failed: ") + e.what());
  } catch (...) {
    log_message(LogLevel::Error, "hotkey estop handler failed");
  }
}

void Win32HotkeyBackend::fail(const std::string& reason) {
  {
    std::lock_guard<std::mutex> lk(fault_mtx_);
    fault_reason_ = reason;
  }
  deadman_.store(false);
  faulted_.store(true);
  log_message(LogLevel::Error, reason + "; deadman reads released, E-stop latched (restart the app)");
  call_handler(reason);
}

bool Win32HotkeyBackend::poll_once() {
  if (faulted_.load()) return false;
  try {
    if (cfg_.remote_session && cfg_.remote_session()) {
      fail("hotkey error: remote session");
      return false;
    }
    // E-stop first and regardless of focus (fail-safe direction).
    const bool estop = key_state_(estop_vk_);
    if (estop && !prev_estop_) {
      estop_edge_unread_.store(true);
      estop_held_.store(true);
      call_handler("estop hotkey");
    }
    prev_estop_ = estop;
    estop_held_.store(estop);

    const bool focused = !focus_ || focus_();
    const bool dm_raw = key_state_(deadman_vk_);
    const bool rs_raw = key_state_(reset_vk_);
    if (!focused) {
      if (!focus_lost_logged_) {
        focus_lost_logged_ = true;
        log_message(LogLevel::Warn,
                    "hotkey: console window is not in the foreground: deadman and reset keys "
                    "read released (estop still counts); --hotkey-any-window overrides");
      }
    } else {
      focus_lost_logged_ = false;
    }
    const double now = clock_();
    // Deadman arming: only a physical release SEEN WHILE FOCUSED arms it, and
    // any loss of focus disarms it (a key held across a focus change, or held
    // while unfocused at start, must be released and pressed again in focus).
    if (!focused) {
      deadman_armed_ = false;
      unarmed_logged_ = false;
    } else if (!dm_raw) {
      deadman_armed_ = true;
    }
    if (focused && dm_raw && !deadman_armed_ && !unarmed_logged_) {
      unarmed_logged_ = true;
      log_message(LogLevel::Warn, "hotkey: deadman key held without a release seen in focus "
                                  "(at start or across a focus change): release it and press "
                                  "it again");
    }
    deadman_.store(focused && dm_raw && deadman_armed_);
    // Reset edge: a raw key transition (released -> pressed) observed while
    // focused; prev tracks the raw key, so regaining focus with it held is not
    // an edge. Stamped with this poll's time (AppRunner discards stale edges).
    if (focused && rs_raw && !prev_reset_) {
      reset_released_t_.store(last_poll_.load());  // the previous poll saw it released
      reset_pressed_t_.store(now);
      reset_edge_.store(true);
    }
    prev_reset_ = rs_raw;
    last_poll_.store(now);  // freshness only after a complete poll
    return true;
  } catch (const std::exception& e) {
    fail(std::string("hotkey error: ") + e.what());
  } catch (...) {
    fail("hotkey error: unknown exception");
  }
  return false;
}

void Win32HotkeyBackend::poll_loop() {
  const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(1.0 / cfg_.poll_hz));
  std::unique_lock<std::mutex> lk(thr_mtx_);
  while (!thr_stop_) {
    lk.unlock();
    const bool ok = poll_once();
    lk.lock();
    if (!ok) break;  // faulted: stays fail-closed, the thread ends
    thr_cv_.wait_for(lk, period, [this] { return thr_stop_; });
  }
}

void Win32HotkeyBackend::start() {
  if (started_.load()) return;
  prev_estop_ = false;   // an estop held at start latches
  prev_reset_ = true;    // a reset held at start is not an edge
  deadman_armed_ = false;
  unarmed_logged_ = false;
  focus_lost_logged_ = false;
  deadman_.store(false);
  reset_edge_.store(false);
  last_poll_.store(clock_());  // grace of stale_s for the first poll
  started_.store(true);
  if (cfg_.poll_thread) {
    {
      std::lock_guard<std::mutex> lk(thr_mtx_);
      thr_stop_ = false;
    }
    thread_ = std::thread(&Win32HotkeyBackend::poll_loop, this);
  }
  char msg[160];
  std::snprintf(msg, sizeof(msg),
                "hotkey: human operator keyboard (deadman='%s' held, estop='%s', reset='%s'), "
                "polling at %.0f Hz",
                cfg_.deadman_key.c_str(), cfg_.estop_key.c_str(), cfg_.reset_key.c_str(),
                cfg_.poll_hz);
  log_message(LogLevel::Info, msg);
}

void Win32HotkeyBackend::stop() {
  {
    std::lock_guard<std::mutex> lk(thr_mtx_);
    thr_stop_ = true;
  }
  thr_cv_.notify_all();
  if (thread_.joinable()) thread_.join();
  deadman_.store(false);
  started_.store(false);
}

#ifdef _WIN32
Win32HotkeyBackend::KeyStateFn win32_key_state() {
  return [](int vk) { return (GetAsyncKeyState(vk) & 0x8000) != 0; };
}

Win32HotkeyBackend::FocusFn win32_console_focus(bool require_foreground, bool exact) {
  if (!require_foreground) return [] { return true; };
  return [exact] {
    const HWND fg = GetForegroundWindow();
    const HWND con = GetConsoleWindow();
    if (fg == nullptr || con == nullptr) return false;
    if (fg == con) return true;
    if (exact) return false;
    if (GetAncestor(con, GA_ROOTOWNER) == fg) return true;
    const HWND owner = GetWindow(con, GW_OWNER);
    return owner != nullptr && owner == fg;
  };
}

bool win32_console_is_conhost() {
  const HWND con = GetConsoleWindow();
  if (con == nullptr) return false;  // no console (detached / GUI parent)
  if (!IsWindowVisible(con)) return false;  // ConPTY pseudo window is hidden
  if (GetWindow(con, GW_OWNER) != nullptr) return false;  // owned by a terminal app
  if (GetAncestor(con, GA_PARENT) != GetDesktopWindow()) return false;  // not top-level
  char cls[64] = {};
  if (GetClassNameA(con, cls, static_cast<int>(sizeof(cls))) == 0) return false;
  return std::string(cls) == "ConsoleWindowClass";  // the classic conhost window class
}

bool win32_remote_session() { return GetSystemMetrics(SM_REMOTESESSION) != 0; }
#endif

}  // namespace itu

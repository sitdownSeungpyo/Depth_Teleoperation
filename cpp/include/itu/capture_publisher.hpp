// CapturePublisher — synchronous recorder for E2E (APP_LOOP_AND_IPC.md §3.2).
// No interpolation thread: every set_target() is stored as-is with the clock
// time it arrived at, so a lockstep run can attribute sends to items.
#pragma once

#include "itu/publisher.hpp"
#include "itu/types.hpp"

#include <cstddef>
#include <functional>
#include <mutex>
#include <optional>
#include <vector>

namespace itu {

struct CapturedCommand {
  double t = 0.0;  // clock() at set_target()
  JointCommand command;
};

class CapturePublisher : public Publisher {
 public:
  // clock: the same (virtual) clock the SafetyLayer uses; empty = steady clock.
  // feedback: what joint_state_feedback() returns (nullopt by default; zeros
  // to exercise require_reference=true).
  explicit CapturePublisher(std::function<double()> clock = {},
                            std::optional<JointMap> feedback = std::nullopt);

  void start() override;
  void stop() override;
  void set_target(const JointCommand& command) override;
  void on_estop() override;
  std::optional<JointMap> joint_state_feedback() override;

  void set_feedback(std::optional<JointMap> feedback);
  std::vector<CapturedCommand> history() const;
  // Commands captured since the previous take_new() (one E2E record's "sent").
  std::vector<CapturedCommand> take_new();
  std::size_t size() const;
  int estop_calls() const;
  bool running() const;

 private:
  std::function<double()> clock_;
  mutable std::mutex m_;
  std::optional<JointMap> feedback_;
  std::vector<CapturedCommand> history_;
  std::size_t taken_ = 0;
  int estop_calls_ = 0;
  bool running_ = false;
};

}  // namespace itu

#include "itu/capture_publisher.hpp"

#include <chrono>
#include <utility>

namespace itu {

namespace {
double steady_seconds() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
}  // namespace

CapturePublisher::CapturePublisher(std::function<double()> clock, std::optional<JointMap> feedback)
    : clock_(clock ? std::move(clock) : std::function<double()>(&steady_seconds)),
      feedback_(std::move(feedback)) {}

void CapturePublisher::start() {
  std::lock_guard<std::mutex> lk(m_);
  running_ = true;
}

void CapturePublisher::stop() {
  std::lock_guard<std::mutex> lk(m_);
  running_ = false;
}

void CapturePublisher::set_target(const JointCommand& command) {
  const double t = clock_();
  std::lock_guard<std::mutex> lk(m_);
  history_.push_back(CapturedCommand{t, command});
}

void CapturePublisher::on_estop() {
  std::lock_guard<std::mutex> lk(m_);
  ++estop_calls_;
}

std::optional<JointMap> CapturePublisher::joint_state_feedback() {
  std::lock_guard<std::mutex> lk(m_);
  return feedback_;
}

void CapturePublisher::set_feedback(std::optional<JointMap> feedback) {
  std::lock_guard<std::mutex> lk(m_);
  feedback_ = std::move(feedback);
}

std::vector<CapturedCommand> CapturePublisher::history() const {
  std::lock_guard<std::mutex> lk(m_);
  return history_;
}

std::vector<CapturedCommand> CapturePublisher::take_new() {
  std::lock_guard<std::mutex> lk(m_);
  std::vector<CapturedCommand> out(history_.begin() + static_cast<std::ptrdiff_t>(taken_),
                                   history_.end());
  taken_ = history_.size();
  return out;
}

std::size_t CapturePublisher::size() const {
  std::lock_guard<std::mutex> lk(m_);
  return history_.size();
}

int CapturePublisher::estop_calls() const {
  std::lock_guard<std::mutex> lk(m_);
  return estop_calls_;
}

bool CapturePublisher::running() const {
  std::lock_guard<std::mutex> lk(m_);
  return running_;
}

}  // namespace itu

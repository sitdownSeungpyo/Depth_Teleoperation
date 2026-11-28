#include "itu/mujoco_publisher.hpp"

#include "itu/pyround.hpp"

#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace itu {

namespace {
std::string canonical(const std::string& n) {
  const std::string suffix = "_joint";
  if (n.size() > suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0)
    return n.substr(0, n.size() - suffix.size());
  return n;
}
}  // namespace

MuJoCoPublisher::MuJoCoPublisher(std::string model_path, int rate_hz, bool gui)
    : InterpolatingPublisherBase(rate_hz), model_path_(std::move(model_path)), gui_(gui) {}

MuJoCoPublisher::~MuJoCoPublisher() {
  stop_internal();
  if (data_ != nullptr) mj_deleteData(data_);
  if (model_ != nullptr) mj_deleteModel(model_);
}

void MuJoCoPublisher::load() {
  // Caller holds sim_mtx_. Build the new model/data fully before swapping so a
  // failed reload leaves the previous state intact.
  if (!std::filesystem::exists(model_path_))
    throw std::runtime_error("model not found: " + model_path_);
  char error[1024] = {0};
  mjModel* model = mj_loadXML(model_path_.c_str(), nullptr, error, sizeof(error));
  if (model == nullptr) throw std::runtime_error(std::string("mj_loadXML failed: ") + error);
  mjData* data = mj_makeData(model);
  if (data == nullptr) {
    mj_deleteModel(model);
    throw std::runtime_error("mj_makeData failed for " + model_path_);
  }

  // actuator index -> joint -> canonical name (via actuator_trnid).
  std::map<std::string, int> actuator_idx;
  for (int a = 0; a < model->nu; ++a) {
    const int jid = model->actuator_trnid[2 * a + 0];
    const char* jname = mj_id2name(model, mjOBJ_JOINT, jid);
    if (jname == nullptr) continue;
    actuator_idx[canonical(jname)] = a;
  }

  // Steps per emit so the sim advances real-time per command. Python uses
  // int(round(real_dt / ts)) — banker's rounding.
  const double real_dt = 1.0 / rate_hz();
  const double ts = model->opt.timestep;
  const int steps = std::max(1, static_cast<int>(detail::py_round(real_dt / ts)));

  if (data_ != nullptr) mj_deleteData(data_);
  if (model_ != nullptr) mj_deleteModel(model_);
  model_ = model;
  data_ = data;
  actuator_idx_ = std::move(actuator_idx);
  steps_per_emit_ = steps;
  ++load_count_;
}

int MuJoCoPublisher::load_count() const {
  std::lock_guard<std::mutex> lk(sim_mtx_);
  return load_count_;
}

double MuJoCoPublisher::sim_time() const {
  std::lock_guard<std::mutex> lk(sim_mtx_);
  return data_ != nullptr ? data_->time : 0.0;
}

void MuJoCoPublisher::start() {
  // Idempotent: a second start() while running must not reload the model under
  // the worker thread (Python reloads unconditionally; that is a leak/race here).
  if (running()) return;
  {
    std::lock_guard<std::mutex> lk(sim_mtx_);
    load();
  }
  InterpolatingPublisherBase::start();
}

void MuJoCoPublisher::stop() { stop_internal(); }

void MuJoCoPublisher::emit(const JointCommand& command) {
  std::lock_guard<std::mutex> lk(sim_mtx_);
  if (model_ == nullptr || data_ == nullptr) return;
  for (const auto& [joint_name, target] : command.positions) {
    auto it = actuator_idx_.find(joint_name);
    if (it == actuator_idx_.end()) continue;
    data_->ctrl[it->second] = target;
  }
  for (int i = 0; i < steps_per_emit_; ++i) mj_step(model_, data_);
}

JointMap MuJoCoPublisher::current_joint_state() {
  JointMap out;
  std::lock_guard<std::mutex> lk(sim_mtx_);
  if (model_ == nullptr || data_ == nullptr) return out;
  for (int j = 0; j < model_->njnt; ++j) {
    const char* jname = mj_id2name(model_, mjOBJ_JOINT, j);
    if (jname == nullptr) continue;
    out[canonical(jname)] = data_->qpos[model_->jnt_qposadr[j]];
  }
  return out;
}

std::optional<JointMap> MuJoCoPublisher::joint_state_feedback() {
  JointMap state = current_joint_state();
  if (state.empty()) return std::nullopt;
  return state;
}

std::vector<std::string> MuJoCoPublisher::actuator_names() const {
  std::vector<std::string> names;
  std::lock_guard<std::mutex> lk(sim_mtx_);
  for (const auto& [name, idx] : actuator_idx_) names.push_back(name);
  return names;
}

}  // namespace itu

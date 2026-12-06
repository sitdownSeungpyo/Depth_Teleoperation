// Arm self-collision: capsule model on a kinematic chain. Mirrors
// core/self_collision.py (model loading, FK, segment distance, gate_check,
// push_arm_clear / track_arm_clear / avoid_arms), same operation order where
// it matters so the golden vectors (cpp/tests/golden/data/self_collision.json)
// agree to 1e-12.
//
// * CollisionModel — loaded from models/collision/<robot>.json (canonical
//   capsule sort at load, cross pairs, then each arm's same-arm self_pairs
//   after n_cross_pairs), FK of hinge joints (missing joints at qpos0).
// * gate_check — the SafetyLayer backstop (per pair worse rule, blame by the
//   changed joints moving either capsule, fixed point, sub-poses).
// * avoid_arms / track_arm_clear / push_arm_clear — IK-side avoidance.
//
// Thread-safe for concurrent const use: a model lazily caches per-joint-set
// body lists and per-arm pair layouts (as Python does) behind a mutex shared
// by its copies; cached entries are never erased, so returned references stay
// valid. Model data members are read-only after load.
#pragma once

#include "itu/types.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace itu {

inline constexpr const char* kCollisionFormat = "itu-self-collision/1";
// Lowest avoidance margin (an allowed overlap of the covering capsules).
inline constexpr double kCollisionMinMarginM = -0.03;
// Broad phase: pairs whose bounding spheres are this far apart are not solved.
inline constexpr double kCollisionBroadPhaseM = 0.1;
inline constexpr int kCollisionClusterSize = 8;
// Largest gate tolerance_m accepted for a non-sim publisher.
inline constexpr double kMaxHwGateToleranceM = 0.02;
// Largest avoidance.max_iters accepted for a non-sim publisher (the smallest
// is 1: 0 turns the avoidance off; self_collision_gate_config) (cost grows
// with it: host p99 both arms deep, ubp 1.9 ms / g1_upperbody 37.8 ms at 50;
// cpp/HANDOFF.md). Python MAX_HW_AVOID_ITERS.
inline constexpr int kMaxHwAvoidIters = 20;
inline constexpr int kGateMaxSubsteps = 8;
inline constexpr double kDeepFraction = 0.5;
// avoid_arms stall kinds (Python STALL_CLEAR / STALL_INSIDE).
inline constexpr const char* kStallClear = "target clear";
inline constexpr const char* kStallInside = "target inside the margin";

using V3 = std::array<double, 3>;
using M3 = std::array<double, 9>;  // row-major
using LimitMap = std::map<std::string, std::pair<double, double>>;

// SafetyLayer backstop configuration (Python SelfCollisionGateConfig).
// validate() throws std::invalid_argument like Python __post_init__.
struct SelfCollisionGateConfig {
  std::string robot;
  std::string model_path;
  double tolerance_m = 0.0;
  double inflation_m = 0.0;
  bool verify_source = false;
  bool check_first_pose = true;
  void validate() const;
};

// IK-side avoidance configuration (Python AvoidanceConfig); validate() throws
// std::invalid_argument.
struct AvoidanceConfig {
  double margin_m = 0.015;
  int max_iters = 6;
  double damping_m = 0.05;
  double max_step_rad = 0.3;
  void validate() const;
};

// FK output: world pose of every body + world joint axis / anchor.
struct CollisionFrames {
  std::vector<M3> R;
  std::vector<V3> p, axis, anchor;
};

// Pose over the model's joints (index = CollisionModel::joints() order);
// has[k] false = missing (qpos0 in FK).
struct ModelPose {
  std::vector<double> v;
  std::vector<char> has;
};

struct ArmSpec {
  std::vector<std::string> joints;     // every canonical joint of the arm
  std::vector<std::string> ik_joints;  // shoulder pitch / roll / yaw, elbow
  int elbow_body = -1, wrist_body = -1;
  std::vector<int> bodies;    // bodies the ik joints move (parent first)
  std::vector<double> lever;  // per ik joint: bound on axis -> capsule distance
};

struct PairClearance {
  std::vector<double> c;    // signed clearance per selected pair
  std::vector<V3> ci, cj;   // closest points (or sphere centres) pair_i / pair_j side
};

struct PairState {
  std::vector<double> c;
  std::vector<V3> v;            // closest-point vector (pair_i side - pair_j side)
  std::vector<double> overlap;  // deep regime only, else 0
};

struct ArmLayout;  // per (side, n_extra) pair layout of the avoidance (self_collision.cpp)

class CollisionModel {
 public:
  // From the JSON text of a model file (Python CollisionModel(json.loads(text),
  // inflation_m)). Throws std::invalid_argument on a malformed model.
  static CollisionModel from_json_text(const std::string& text, double inflation_m = 0.0);
  // From a file (Python CollisionModel.load). Throws std::runtime_error when
  // the file cannot be read, std::invalid_argument when it is malformed.
  static CollisionModel load(const std::string& path, double inflation_m = 0.0);

  CollisionModel(const CollisionModel&);
  CollisionModel& operator=(const CollisionModel&);
  CollisionModel(CollisionModel&&) noexcept;
  CollisionModel& operator=(CollisionModel&&) noexcept;
  ~CollisionModel();

  // ---- model data (read-only for callers) ----
  std::string robot;
  std::string source_model;      // source.model ("" if absent)
  std::string source_sha256_lf;  // source.sha256_lf ("" if absent)
  std::vector<std::string> body_names;
  std::vector<int> parent;
  std::vector<V3> pos;
  std::vector<M3> R0;
  std::vector<std::string> jname;  // "" = no joint
  std::vector<V3> jaxis, jpos;
  std::vector<double> jq0;
  std::vector<std::vector<int>> chain;  // jointed bodies moving body i, base -> tip

  std::vector<std::string> cap_label;
  std::vector<int> cap_body;
  std::vector<V3> cap_a, cap_b;
  std::vector<double> cap_r;
  std::vector<char> cap_side;  // 'r' / 'l' / 0
  std::vector<V3> core_a, core_b;
  std::vector<V3> cap_mid;
  std::vector<double> cap_reach;
  std::vector<int> cap_cluster;
  std::vector<int> cl_body;
  std::vector<V3> cl_centre;
  std::vector<double> cl_radius;

  std::vector<int> pair_i, pair_j;
  std::vector<std::string> pair_label;
  std::vector<double> pair_r;
  int n_cross_pairs = 0;
  double gate_step_m = 0.0;

  // Groups ("right", "left", "head") with any pair, in GROUPS order.
  std::vector<std::string> groups;
  std::map<std::string, std::vector<char>> group_pairs;  // group -> pair mask
  std::map<std::string, std::vector<int>> group_index;   // group -> pair indices
  std::map<std::string, std::vector<int>> group_joints;  // group -> joint indices (joint order)
  std::vector<std::vector<char>> joint_pairs;            // joint index -> pair mask
  std::map<std::string, ArmSpec> arms;                   // "right" / "left"

  // Canonical joint names in model order (Python model.joints).
  const std::vector<std::string>& joints() const { return joints_; }
  // Joint index or -1.
  int joint_index(const std::string& joint) const;
  int joint_body(int joint) const { return joint_body_[static_cast<std::size_t>(joint)]; }
  double qpos0(int joint) const { return jq0[static_cast<std::size_t>(joint_body(joint))]; }

  ModelPose to_pose(const JointMap& pose) const;

  // ---- kinematics / clearance ----
  CollisionFrames fk(const ModelPose& pose) const;
  CollisionFrames fk(const JointMap& pose) const { return fk(to_pose(pose)); }
  // Bodies (parent first) any of the joints (indices) moves (cached).
  const std::vector<int>& moved_bodies(const std::vector<int>& joints) const;
  CollisionFrames fk_update(const CollisionFrames& base, const ModelPose& pose,
                            const std::vector<int>& bodies) const;
  void fk_body(CollisionFrames& f, int i, const ModelPose& pose) const;
  void capsules_world(const CollisionFrames& f, std::vector<V3>& A, std::vector<V3>& B) const;
  // sel null = every pair.
  PairClearance pair_clearance(const CollisionFrames& f, const std::vector<int>* sel = nullptr,
                               double near_m = kCollisionBroadPhaseM) const;
  PairState pair_state(const CollisionFrames& f, const std::vector<int>& sel,
                       double near_m = kCollisionBroadPhaseM) const;
  // Min clearance per group (NaN for every group when a value is non-finite).
  std::map<std::string, double> group_clearance(const JointMap& pose) const;
  double min_clearance(const JointMap& pose) const;
  // Min clearance per pair label.
  std::map<std::string, double> labelled_clearance(const JointMap& pose) const;
  V3 core_point(const CollisionFrames& f, int cap, const V3& point) const;
  // 3 x n Jacobian (row-major, J[r * n + c]) of a point fixed to `body`.
  std::vector<double> body_point_jacobian(const CollisionFrames& f, int body, const V3& point,
                                          const std::vector<int>& joints) const;

  const ArmLayout& arm_layout(const std::string& side, int n_extra) const;

 private:
  CollisionModel();
  std::vector<std::string> joints_;
  std::vector<int> joint_body_;
  std::vector<int> body_joint_;  // body -> joint index or -1
  std::map<std::string, int> joint_index_;
  struct Caches {
    std::mutex mtx;
    std::map<std::uint64_t, std::vector<int>> moved;
    std::map<std::pair<std::string, int>, std::shared_ptr<ArmLayout>> layouts;
  };
  std::shared_ptr<Caches> caches_ = std::make_shared<Caches>();
};

// Joint group: "right" (r_*), "left" (l_*), "head" (neck_yaw / head_pitch), "" none.
std::string collision_joint_group(const std::string& joint);

// Relative paths against the repository root (Python resolve_model_path).
std::string resolve_collision_path(const std::string& path);

// Throws std::invalid_argument unless source.sha256_lf matches the sha256 of
// the source model file (CRLF normalised to LF) now (Python check_model_source).
void check_model_source(const CollisionModel& model);

// SHA-256 hex digest (lower case) of `data`.
std::string sha256_hex(const std::string& data);

struct GateWorst {
  std::string label;
  double c_prev = 0.0;
  double c_cand = 0.0;
};

struct GateResult {
  std::vector<std::string> held;  // in hold order
  JointMap pose;                  // candidate with the held groups at prev
  std::map<std::string, GateWorst> worst;
  int substeps = 0;
};

GateResult gate_check(const CollisionModel& model, const JointMap& prev, const JointMap& cand,
                      double tolerance_m);

struct AvoidInfo {
  double clearance_in = 0.0;
  double clearance_out = 0.0;
  int evaluations = 0;
  bool changed = false;
};

std::pair<JointMap, AvoidInfo> push_arm_clear(const CollisionModel& model, const JointMap& pose,
                                              const std::string& side, const AvoidanceConfig& cfg,
                                              const LimitMap& limits);

std::pair<JointMap, AvoidInfo> track_arm_clear(const CollisionModel& model, const JointMap& pose,
                                               const std::string& side, const JointMap* prev,
                                               const AvoidanceConfig& cfg, const LimitMap& limits,
                                               const std::vector<JointMap>& other_poses = {},
                                               bool report = true);

// (targets with the avoided joints replaced, stalled arm -> kind).
std::pair<JointMap, std::map<std::string, std::string>> avoid_arms(
    const CollisionModel& model, const JointMap& targets, const JointMap& prev,
    const AvoidanceConfig& cfg, const LimitMap& limits);

}  // namespace itu

// Port of core/self_collision.py — see include/itu/self_collision.hpp. Operation
// order follows the numpy expressions (einsum / norm over the last axis =
// sequential sums from 0, np.sum = numpy pairwise sum, np.clip = min(max)).
#include "itu/self_collision.hpp"

#include <nlohmann/json.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace itu {

namespace {

using json = nlohmann::json;

constexpr double kEps = 1e-12;
constexpr double kGateEpsC = 1e-9;
constexpr double kGateEpsL = 1e-7;
constexpr int kOverlapBisections = 30;
constexpr double kLineSearch[] = {1.0, 0.5, 0.25, 0.125};
constexpr int kBisections = 3;
constexpr double kSlideBandM = 1e-3;
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
const char* const kGroups[] = {"right", "left", "head"};
const char* const kIkJoints[] = {"shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"};

bool is_body_group(const std::string& g) { return g == "torso" || g == "pelvis" || g == "head"; }

// ---------------------------------------------------------------- small math
inline V3 vsub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V3 vadd(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V3 vscale(double s, const V3& a) { return {s * a[0], s * a[1], s * a[2]}; }
// einsum("ij,ij->i") / add.reduce over a length-3 axis: sequential from 0.
inline double dot3(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double norm3(const V3& a) { return std::sqrt(dot3(a, a)); }
inline V3 mv(const M3& R, const V3& v) {
  return {R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
          R[6] * v[0] + R[7] * v[1] + R[8] * v[2]};
}
inline M3 mm(const M3& A, const M3& B) {
  M3 C{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      C[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j] + A[i * 3 + 1] * B[1 * 3 + j] + A[i * 3 + 2] * B[2 * 3 + j];
  return C;
}
inline V3 cross3(const V3& a, const V3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline double clip01(double x) { return std::min(std::max(x, 0.0), 1.0); }
inline double clipv(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }

// numpy DOUBLE_pairwise_sum (np.sum = 0.0 + pairwise sum).
double pairwise_sum(const double* a, std::size_t n) {
  if (n < 8) {
    double res = 0.0;
    for (std::size_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    std::size_t i = 8;
    for (; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; ++j) r[j] += a[i + static_cast<std::size_t>(j)];
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  std::size_t n2 = n / 2;
  n2 -= n2 % 8;
  return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}
double np_sum(const std::vector<double>& v) { return 0.0 + pairwise_sum(v.data(), v.size()); }

double vmin(const std::vector<double>& v) {  // np.min (NaN propagates)
  double m = v.at(0);
  for (double x : v) {
    if (std::isnan(x)) return x;
    if (x < m) m = x;
  }
  return m;
}

M3 quat_to_mat(const std::array<double, 4>& q) {
  const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  const double w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
  return {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
          2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
          2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)};
}

M3 axis_angle(const V3& axis, double angle) {
  const double x = axis[0], y = axis[1], z = axis[2];
  const double c = std::cos(angle), s = std::sin(angle);
  const double t = 1.0 - c;
  return {c + x * x * t, x * y * t - z * s, x * z * t + y * s,
          y * x * t + z * s, c + y * y * t, y * z * t - x * s,
          z * x * t - y * s, z * y * t + x * s, c + z * z * t};
}

struct Closest {
  double d;
  V3 c1, c2;
};

// Ericson §5.1.9 as core/self_collision.segment_closest (one row).
Closest segment_closest(const V3& p1, const V3& q1, const V3& p2, const V3& q2) {
  const V3 d1 = vsub(q1, p1), d2 = vsub(q2, p2), r = vsub(p1, p2);
  const double a = dot3(d1, d1), e = dot3(d2, d2), f = dot3(d2, r), c = dot3(d1, r),
               b = dot3(d1, d2);
  const bool pt1 = a <= kEps, pt2 = e <= kEps;
  const double a_s = pt1 ? 1.0 : a, e_s = pt2 ? 1.0 : e;
  const double denom = a * e - b * b;
  const bool skew = denom > 1e-12 * a * e;
  double s = skew ? clip01((b * f - c * e) / denom) : 0.0;
  double t = (b * s + f) / e_s;
  s = t < 0.0 ? clip01(-c / a_s) : (t > 1.0 ? clip01((b - c) / a_s) : s);
  t = clip01(t);
  s = pt1 ? 0.0 : (pt2 ? clip01(-c / a_s) : s);
  t = pt2 ? 0.0 : (pt1 ? clip01(f / e_s) : t);
  Closest out;
  out.c1 = vadd(p1, vscale(s, d1));
  out.c2 = vadd(p2, vscale(t, d2));
  out.d = norm3(vsub(out.c1, out.c2));
  return out;
}

double point_segment_distance(const V3& p, const V3& a, const V3& b) {
  const V3 d = vsub(b, a);
  const double dd = dot3(d, d);
  const double t = clip01(dot3(vsub(p, a), d) / (dd > kEps ? dd : 1.0));
  return norm3(vsub(p, vadd(a, vscale(t, d))));
}

double overlap_length(const V3& a0, const V3& a1, const V3& b0, const V3& b1, double r,
                      const V3& closest) {
  const V3 d = vsub(a1, a0);
  const double dd = dot3(d, d);
  const double s0 = clip01(dot3(vsub(closest, a0), d) / (dd > kEps ? dd : 1.0));
  auto inside = [&](double s) { return point_segment_distance(vadd(a0, vscale(s, d)), b0, b1) < r; };
  const bool lo_in = inside(0.0), hi_in = inside(1.0);
  double out_lo = 0.0, in_lo = s0, in_hi = s0, out_hi = 1.0;
  for (int k = 0; k < kOverlapBisections; ++k) {
    double m = 0.5 * (out_lo + in_lo);
    if (inside(m)) in_lo = m; else out_lo = m;
    m = 0.5 * (in_hi + out_hi);
    if (inside(m)) in_hi = m; else out_hi = m;
  }
  const double s_lo = lo_in ? 0.0 : in_lo;
  const double s_hi = hi_in ? 1.0 : in_hi;
  return inside(s0) ? (s_hi - s_lo) * std::sqrt(dd) : 0.0;
}

V3 push_normal(const V3& pa, const V3& pb, const V3& shoulder) {
  for (const V3& v : {vsub(pa, pb), vsub(shoulder, pb)}) {
    const double n = norm3(v);
    if (n > 1e-9) return {v[0] / n, v[1] / n, v[2] / n};
  }
  return {0.0, 0.0, 1.0};
}

// ---------------------------------------------------------------- JSON helpers
// Python repr() of a float (same algorithm as udp_publisher.cpp py_float_repr).
std::string py_repr(double value) {
  if (std::isnan(value)) return "NaN";  // json.dumps spelling
  if (std::isinf(value)) return value > 0 ? "Infinity" : "-Infinity";
  char buf[64];
  const auto res = std::to_chars(buf, buf + sizeof(buf), value, std::chars_format::scientific);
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
    const int point = exp10 + 1;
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

void py_dump_string(std::string& out, const std::string& s) {
  out += '"';
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (c < 0x20 || c >= 0x7f) {  // ensure_ascii (bytes; model names are ASCII)
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          out += b;
        } else {
          out += ch;
        }
    }
  }
  out += '"';
}

// json.dumps(v, sort_keys=True) (default separators ", " / ": ").
void py_dumps(std::string& out, const json& v) {
  switch (v.type()) {
    case json::value_t::object: {
      out += '{';
      bool first = true;
      for (auto it = v.begin(); it != v.end(); ++it) {  // std::map: sorted keys
        if (!first) out += ", ";
        first = false;
        py_dump_string(out, it.key());
        out += ": ";
        py_dumps(out, it.value());
      }
      out += '}';
      break;
    }
    case json::value_t::array: {
      out += '[';
      for (std::size_t k = 0; k < v.size(); ++k) {
        if (k) out += ", ";
        py_dumps(out, v[k]);
      }
      out += ']';
      break;
    }
    case json::value_t::string: py_dump_string(out, v.get<std::string>()); break;
    case json::value_t::boolean: out += v.get<bool>() ? "true" : "false"; break;
    case json::value_t::number_integer: out += std::to_string(v.get<std::int64_t>()); break;
    case json::value_t::number_unsigned: out += std::to_string(v.get<std::uint64_t>()); break;
    case json::value_t::number_float: out += py_repr(v.get<double>()); break;
    default: out += "null"; break;
  }
}

[[noreturn]] void bad(const std::string& msg) { throw std::invalid_argument("collision model: " + msg); }

const json& req(const json& o, const char* key, const std::string& what) {
  if (!o.is_object() || !o.contains(key)) bad(what + " has no '" + key + "'");
  return o.at(key);
}

std::string str_of(const json& v, const std::string& what) {
  if (!v.is_string()) bad(what + " must be a string");
  return v.get<std::string>();
}

template <std::size_t N>
std::array<double, N> vec_of(const json& v, const std::string& what) {
  std::array<double, N> out{};
  if (!v.is_array() || v.size() != N) bad(what + " must be " + std::to_string(N) + " finite numbers");
  for (std::size_t k = 0; k < N; ++k) {
    if (!v[k].is_number()) bad(what + " must be " + std::to_string(N) + " finite numbers");
    out[k] = v[k].get<double>();
    if (!std::isfinite(out[k])) bad(what + " must be " + std::to_string(N) + " finite numbers");
  }
  return out;
}

double num_of(const json& v, const std::string& what) {
  if (!v.is_number()) bad(what + " must be a number");
  return v.get<double>();
}

std::uint64_t joint_mask(const std::vector<int>& joints) {
  std::uint64_t m = 0;
  for (int j : joints) m |= (std::uint64_t{1} << j);
  return m;
}

std::vector<int> unique_sorted(std::vector<int> v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  return v;
}

int index_in(const std::vector<int>& sorted, int x) {  // np.searchsorted of a present value
  return static_cast<int>(std::lower_bound(sorted.begin(), sorted.end(), x) - sorted.begin());
}

bool all_finite(const JointMap& m) {
  for (const auto& [j, v] : m)
    if (!std::isfinite(v)) return false;
  return true;
}

}  // namespace

// ---------------------------------------------------------------- per-arm layout
struct ArmLayout {
  std::vector<char> on_i;  // per pair (obstacle pairs, then self-terms)
  std::vector<int> cap, other;
  std::vector<int> io;  // obstacle row per obstacle pair
  std::vector<std::vector<int>> inst_caps;
  std::vector<int> mcaps;
  std::vector<int> im;  // arm-capsule row (in mcaps) per obstacle pair
  std::vector<double> reach_i, reach_j, r_i, r_j;
  std::vector<std::vector<int>> inst_cl;
  std::vector<int> pcl;  // obstacle cluster row per obstacle pair
  std::vector<double> crad, mreach;
  int n_obs = 0;
  std::vector<int> si, sj;
};

// ---------------------------------------------------------------- config
void SelfCollisionGateConfig::validate() const {
  if (!(std::isfinite(tolerance_m) && tolerance_m >= 0.0)) {
    std::ostringstream o;
    o.precision(17);
    o << "self_collision.gate.tolerance_m must be finite and >= 0, got " << tolerance_m;
    throw std::invalid_argument(o.str());
  }
  if (!(std::isfinite(inflation_m) && inflation_m >= 0.0)) {
    std::ostringstream o;
    o.precision(17);
    o << "self_collision.inflation_m must be finite and >= 0, got " << inflation_m;
    throw std::invalid_argument(o.str());
  }
}

void AvoidanceConfig::validate() const {
  std::ostringstream o;
  o.precision(17);
  if (!(std::isfinite(margin_m) && kCollisionMinMarginM <= margin_m && margin_m < kCollisionBroadPhaseM)) {
    o << "self_collision.avoidance.margin_m must be in [" << kCollisionMinMarginM << ", "
      << kCollisionBroadPhaseM << "), got " << margin_m;
    throw std::invalid_argument(o.str());
  }
  if (!(0 <= max_iters && max_iters <= 50)) {
    o << "self_collision.avoidance.max_iters must be in [0, 50], got " << max_iters;
    throw std::invalid_argument(o.str());
  }
  if (!(std::isfinite(damping_m) && damping_m > 0.0)) {
    o << "self_collision.avoidance.damping_m must be finite and > 0, got " << damping_m;
    throw std::invalid_argument(o.str());
  }
  if (!(std::isfinite(max_step_rad) && 0.0 < max_step_rad && max_step_rad <= 3.141592653589793)) {
    o << "self_collision.avoidance.max_step_rad must be in (0, pi], got " << max_step_rad;
    throw std::invalid_argument(o.str());
  }
}

std::string collision_joint_group(const std::string& joint) {
  if (joint.rfind("r_", 0) == 0) return "right";
  if (joint.rfind("l_", 0) == 0) return "left";
  if (joint == "neck_yaw" || joint == "head_pitch") return "head";
  return "";
}

std::string resolve_collision_path(const std::string& path) {
  const std::filesystem::path p(path);
  if (p.is_absolute()) return p.string();
#ifdef ITU_REPO_ROOT
  return (std::filesystem::path(ITU_REPO_ROOT) / p).lexically_normal().string();
#else
  return p.string();
#endif
}

// ---------------------------------------------------------------- model
CollisionModel::CollisionModel() = default;
CollisionModel::CollisionModel(const CollisionModel&) = default;
CollisionModel& CollisionModel::operator=(const CollisionModel&) = default;
CollisionModel::CollisionModel(CollisionModel&&) noexcept = default;
CollisionModel& CollisionModel::operator=(CollisionModel&&) noexcept = default;
CollisionModel::~CollisionModel() = default;

int CollisionModel::joint_index(const std::string& joint) const {
  const auto it = joint_index_.find(joint);
  return it == joint_index_.end() ? -1 : it->second;
}

ModelPose CollisionModel::to_pose(const JointMap& pose) const {
  ModelPose p;
  p.v.assign(joints_.size(), 0.0);
  p.has.assign(joints_.size(), 0);
  for (std::size_t k = 0; k < joints_.size(); ++k) {
    const auto it = pose.find(joints_[k]);
    if (it != pose.end()) {
      p.v[k] = it->second;
      p.has[k] = 1;
    }
  }
  return p;
}

CollisionModel CollisionModel::load(const std::string& path, double inflation_m) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read collision model " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return from_json_text(ss.str(), inflation_m);
}

CollisionModel CollisionModel::from_json_text(const std::string& text, double inflation_m) {
  json data;
  try {
    data = json::parse(text);
  } catch (const json::exception& e) {
    throw std::invalid_argument(std::string("collision model: invalid JSON: ") + e.what());
  }
  if (!data.is_object() || !data.contains("format") || data["format"] != kCollisionFormat)
    throw std::invalid_argument(std::string("collision model format != '") + kCollisionFormat + "'");
  if (!(std::isfinite(inflation_m) && inflation_m >= 0.0))
    throw std::invalid_argument("capsule inflation must be finite and >= 0");

  CollisionModel m;
  m.robot = str_of(req(data, "robot", "model"), "robot");
  if (data.contains("source") && data["source"].is_object()) {
    const json& s = data["source"];
    if (s.contains("model") && s["model"].is_string()) m.source_model = s["model"].get<std::string>();
    if (s.contains("sha256_lf") && s["sha256_lf"].is_string())
      m.source_sha256_lf = s["sha256_lf"].get<std::string>();
  }
  const json& bodies = req(data, "bodies", "model");
  if (!bodies.is_array()) bad("bodies must be a list");
  std::map<std::string, int> index;
  for (const json& b : bodies) {
    const std::string name = str_of(req(b, "name", "body"), "body name");
    index.emplace(name, static_cast<int>(m.body_names.size()));
    m.body_names.push_back(name);
  }
  if (index.size() != bodies.size()) bad("duplicate body names");
  const std::size_t nb = bodies.size();
  m.parent.assign(nb, -1);
  m.pos.assign(nb, V3{});
  m.R0.assign(nb, M3{});
  m.jname.assign(nb, "");
  m.jaxis.assign(nb, V3{});
  m.jpos.assign(nb, V3{});
  m.jq0.assign(nb, 0.0);
  for (std::size_t i = 0; i < nb; ++i) {
    const json& b = bodies[i];
    const std::string& bn = m.body_names[i];
    if (b.contains("parent") && !b["parent"].is_null()) {
      const std::string par = str_of(b["parent"], "body parent");
      const auto it = index.find(par);
      if (it == index.end() || it->second >= static_cast<int>(i))
        bad("body '" + bn + "' must follow its parent");
      m.parent[i] = it->second;
    }
    m.pos[i] = vec_of<3>(req(b, "pos", "body " + bn), "body " + bn + " pos");
    m.R0[i] = quat_to_mat(vec_of<4>(req(b, "quat", "body " + bn), "body " + bn + " quat"));
    if (b.contains("joint") && !b["joint"].is_null()) {
      const json& j = b["joint"];
      const std::string name = str_of(req(j, "name", "joint"), "joint name");
      const V3 axis = vec_of<3>(req(j, "axis", "joint " + name), "joint " + name + " axis");
      const double n = norm3(axis);
      if (std::abs(n - 1.0) > 1e-6) bad("joint " + name + " axis is not a unit vector");
      if (m.joint_index_.count(name)) bad("joint " + name + " appears twice");
      m.jname[i] = name;
      m.jaxis[i] = {axis[0] / n, axis[1] / n, axis[2] / n};
      m.jpos[i] = vec_of<3>(req(j, "pos", "joint " + name), "joint " + name + " pos");
      m.jq0[i] = num_of(req(j, "qpos0", "joint " + name), "joint " + name + " qpos0");
      m.joint_index_[name] = static_cast<int>(m.joints_.size());
      m.joints_.push_back(name);
      m.joint_body_.push_back(static_cast<int>(i));
    }
  }
  if (m.joints_.size() > 64) bad("more than 64 joints");
  m.body_joint_.assign(nb, -1);
  for (std::size_t k = 0; k < m.joint_body_.size(); ++k)
    m.body_joint_[static_cast<std::size_t>(m.joint_body_[k])] = static_cast<int>(k);
  m.chain.assign(nb, {});
  for (std::size_t i = 0; i < nb; ++i) {
    std::vector<int> c;
    for (int k = static_cast<int>(i); k >= 0; k = m.parent[static_cast<std::size_t>(k)])
      if (!m.jname[static_cast<std::size_t>(k)].empty()) c.push_back(k);
    std::reverse(c.begin(), c.end());
    m.chain[i] = std::move(c);
  }

  // Canonical capsule order: (group, body, json.dumps(entry, sort_keys=True)).
  const json& caps_in = req(data, "capsules", "model");
  if (!caps_in.is_array()) bad("capsules must be a list");
  struct CapKey {
    std::string group, body, dump;
    std::size_t k;
  };
  std::vector<CapKey> keys;
  for (std::size_t k = 0; k < caps_in.size(); ++k) {
    const json& c = caps_in[k];
    CapKey ck;
    ck.group = str_of(req(c, "group", "capsule"), "capsule group");
    ck.body = str_of(req(c, "body", "capsule"), "capsule body");
    py_dumps(ck.dump, c);
    ck.k = k;
    keys.push_back(std::move(ck));
  }
  std::stable_sort(keys.begin(), keys.end(), [](const CapKey& a, const CapKey& b) {
    return std::tie(a.group, a.body, a.dump) < std::tie(b.group, b.body, b.dump);
  });
  for (const CapKey& ck : keys) {
    const json& c = caps_in[ck.k];
    m.cap_label.push_back(ck.group);
    const auto it = index.find(ck.body);
    if (it == index.end()) bad("capsule body '" + ck.body + "' is not a body");
    m.cap_body.push_back(it->second);
    m.cap_a.push_back(vec_of<3>(req(c, "a", "capsule"), "capsule a"));
    m.cap_b.push_back(vec_of<3>(req(c, "b", "capsule"), "capsule b"));
    m.cap_r.push_back(num_of(req(c, "radius", "capsule"), "capsule radius") + inflation_m);
  }
  const std::size_t nc = m.cap_label.size();
  for (double r : m.cap_r)
    if (!(std::isfinite(r) && r > 0.0)) bad("capsule radii must be finite and > 0");
  std::map<char, std::vector<int>> arm_caps{{'r', {}}, {'l', {}}};
  std::vector<int> body_caps;
  for (std::size_t ci = 0; ci < nc; ++ci) {
    const std::string& label = m.cap_label[ci];
    const bool arm = label.size() > 2 && (label.rfind("r_", 0) == 0 || label.rfind("l_", 0) == 0) &&
                     (label.substr(2) == "upper" || label.substr(2) == "forearm" || label.substr(2) == "hand");
    if (is_body_group(label))
      body_caps.push_back(static_cast<int>(ci));
    else if (arm)
      arm_caps[label[0]].push_back(static_cast<int>(ci));
    else
      bad("unknown capsule group '" + label + "'");
  }
  if (arm_caps['r'].empty() || arm_caps['l'].empty() || body_caps.empty())
    bad("needs capsules for both arms and the body");
  std::vector<std::pair<int, int>> pairs;
  for (char p : {'r', 'l'})
    for (int a : arm_caps[p])
      for (int b : body_caps) pairs.emplace_back(a, b);
  for (int a : arm_caps['r'])
    for (int b : arm_caps['l']) pairs.emplace_back(a, b);
  m.n_cross_pairs = static_cast<int>(pairs.size());
  const json* arms_json = data.contains("arms") ? &data["arms"] : nullptr;
  const std::pair<std::string, char> kSides[] = {{"right", 'r'}, {"left", 'l'}};
  for (const auto& [side, p] : kSides) {
    if (arms_json == nullptr || !arms_json->is_object() || !arms_json->contains(side)) continue;
    const json& arm = (*arms_json)[side];
    if (!arm.is_object() || !arm.contains("self_pairs") || arm["self_pairs"].is_null()) continue;
    for (const json& sp : arm["self_pairs"]) {
      if (!sp.is_array() || sp.size() != 2) bad("arm " + side + " self pair must be [body_a, body_b]");
      const std::string ba = str_of(sp[0], "self pair body"), bb = str_of(sp[1], "self pair body");
      if (!index.count(ba) || !index.count(bb) || ba == bb)
        bad("arm " + side + " self pair " + ba + "-" + bb + " is invalid");
      std::vector<int> ca, cb;
      for (int k : arm_caps[p]) {
        if (m.cap_body[static_cast<std::size_t>(k)] == index[ba]) ca.push_back(k);
        if (m.cap_body[static_cast<std::size_t>(k)] == index[bb]) cb.push_back(k);
      }
      if (ca.empty() || cb.empty())
        bad("arm " + side + " self pair " + ba + "-" + bb + " has a body without " + side +
            " arm capsules");
      for (int a : ca)
        for (int b : cb) pairs.emplace_back(a, b);
    }
  }
  const std::size_t np_ = pairs.size();
  for (const auto& [a, b] : pairs) {
    m.pair_i.push_back(a);
    m.pair_j.push_back(b);
    m.pair_label.push_back(m.cap_label[static_cast<std::size_t>(a)] + "-" +
                           m.cap_label[static_cast<std::size_t>(b)]);
    m.pair_r.push_back(m.cap_r[static_cast<std::size_t>(a)] + m.cap_r[static_cast<std::size_t>(b)]);
  }
  m.gate_step_m = 0.5 * *std::min_element(m.pair_r.begin(), m.pair_r.end());

  // Core segment of each body-capsule cluster (same body and label).
  m.core_a.assign(nc, V3{});
  m.core_b.assign(nc, V3{});
  std::set<std::pair<int, std::string>> core_keys;
  for (std::size_t k = 0; k < nc; ++k)
    if (is_body_group(m.cap_label[k])) core_keys.emplace(m.cap_body[k], m.cap_label[k]);
  for (const auto& key : core_keys) {
    V3 lo{kInf, kInf, kInf}, hi{-kInf, -kInf, -kInf};
    std::vector<std::size_t> sel;
    for (std::size_t k = 0; k < nc; ++k)
      if (m.cap_body[k] == key.first && m.cap_label[k] == key.second) sel.push_back(k);
    for (std::size_t k : sel)
      for (const V3* e : {&m.cap_a[k], &m.cap_b[k]})
        for (int d = 0; d < 3; ++d) {
          lo[d] = std::min(lo[d], (*e)[d]);
          hi[d] = std::max(hi[d], (*e)[d]);
        }
    int ax = 0;
    for (int d = 1; d < 3; ++d)
      if (hi[d] - lo[d] > hi[ax] - lo[ax]) ax = d;
    V3 a, b;
    for (int d = 0; d < 3; ++d) a[d] = b[d] = 0.5 * (lo[d] + hi[d]);
    a[ax] = lo[ax];
    b[ax] = hi[ax];
    for (std::size_t k : sel) {
      m.core_a[k] = a;
      m.core_b[k] = b;
    }
  }
  for (std::size_t k = 0; k < nc; ++k) {
    m.cap_mid.push_back(vscale(0.5, vadd(m.cap_a[k], m.cap_b[k])));
    m.cap_reach.push_back(0.5 * norm3(vsub(m.cap_b[k], m.cap_a[k])) + m.cap_r[k]);
  }
  // Clusters (body frame): split along the largest extent of the midpoints.
  m.cap_cluster.assign(nc, 0);
  std::set<int> cap_bodies(m.cap_body.begin(), m.cap_body.end());
  for (int body : cap_bodies) {
    std::vector<std::vector<int>> todo;
    std::vector<int> first;
    for (std::size_t k = 0; k < nc; ++k)
      if (m.cap_body[k] == body) first.push_back(static_cast<int>(k));
    todo.push_back(first);
    std::size_t head = 0;
    while (head < todo.size()) {
      const std::vector<int> idx = todo[head++];
      V3 mn{kInf, kInf, kInf}, mx{-kInf, -kInf, -kInf};
      for (int k : idx)
        for (int d = 0; d < 3; ++d) {
          mn[d] = std::min(mn[d], m.cap_mid[static_cast<std::size_t>(k)][d]);
          mx[d] = std::max(mx[d], m.cap_mid[static_cast<std::size_t>(k)][d]);
        }
      if (static_cast<int>(idx.size()) > kCollisionClusterSize) {
        int ax = 0;
        for (int d = 1; d < 3; ++d)
          if (mx[d] - mn[d] > mx[ax] - mn[ax]) ax = d;
        std::vector<int> order = idx;
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
          return m.cap_mid[static_cast<std::size_t>(x)][ax] < m.cap_mid[static_cast<std::size_t>(y)][ax];
        });
        const std::size_t h = order.size() / 2;
        todo.emplace_back(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(h));
        todo.emplace_back(order.begin() + static_cast<std::ptrdiff_t>(h), order.end());
        continue;
      }
      V3 centre;
      for (int d = 0; d < 3; ++d) centre[d] = 0.5 * (mn[d] + mx[d]);
      double rad = -kInf;
      for (int k : idx) {
        m.cap_cluster[static_cast<std::size_t>(k)] = static_cast<int>(m.cl_body.size());
        rad = std::max(rad, norm3(vsub(m.cap_mid[static_cast<std::size_t>(k)], centre)) +
                                m.cap_reach[static_cast<std::size_t>(k)]);
      }
      m.cl_body.push_back(body);
      m.cl_centre.push_back(centre);
      m.cl_radius.push_back(rad + 1e-9);
    }
  }
  // Groups whose joints move each capsule; every capsule-moving joint must have one.
  std::vector<std::set<std::string>> cap_groups(nc), cap_joints(nc);
  for (std::size_t k = 0; k < nc; ++k)
    for (int b : m.chain[static_cast<std::size_t>(m.cap_body[k])]) {
      const std::string& jn = m.jname[static_cast<std::size_t>(b)];
      cap_joints[k].insert(jn);
      const std::string g = collision_joint_group(jn);
      if (!g.empty()) cap_groups[k].insert(g);
    }
  for (int body : cap_bodies) {
    std::string loose;
    for (int b : m.chain[static_cast<std::size_t>(body)])
      if (collision_joint_group(m.jname[static_cast<std::size_t>(b)]).empty())
        loose += (loose.empty() ? "" : ", ") + m.jname[static_cast<std::size_t>(b)];
    if (!loose.empty()) bad("joints [" + loose + "] move capsules but belong to no gate group");
  }
  for (const char* g : kGroups) {
    std::vector<char> mask(np_, 0);
    bool any = false;
    for (std::size_t k = 0; k < np_; ++k) {
      mask[k] = cap_groups[static_cast<std::size_t>(m.pair_i[k])].count(g) ||
                cap_groups[static_cast<std::size_t>(m.pair_j[k])].count(g);
      any = any || mask[k];
    }
    if (!any) continue;
    m.groups.push_back(g);
    std::vector<int> idx;
    for (std::size_t k = 0; k < np_; ++k)
      if (mask[k]) idx.push_back(static_cast<int>(k));
    m.group_pairs[g] = std::move(mask);
    m.group_index[g] = std::move(idx);
  }
  for (std::size_t jk = 0; jk < m.joints_.size(); ++jk) {
    std::vector<char> mask(np_, 0);
    for (std::size_t k = 0; k < np_; ++k)
      mask[k] = cap_joints[static_cast<std::size_t>(m.pair_i[k])].count(m.joints_[jk]) ||
                cap_joints[static_cast<std::size_t>(m.pair_j[k])].count(m.joints_[jk]);
    m.joint_pairs.push_back(std::move(mask));
  }
  m.cap_side.assign(nc, 0);
  for (std::size_t k = 0; k < nc; ++k) {
    const std::string& lab = m.cap_label[k];
    if (lab.rfind("r_", 0) == 0 || lab.rfind("l_", 0) == 0) m.cap_side[k] = lab[0];
  }
  for (const std::string& g : m.groups) {
    std::vector<int> js;
    for (std::size_t jk = 0; jk < m.joints_.size(); ++jk)
      if (collision_joint_group(m.joints_[jk]) == g) js.push_back(static_cast<int>(jk));
    m.group_joints[g] = std::move(js);
  }

  // Arms.
  const CollisionFrames f_rest = m.fk(ModelPose{std::vector<double>(m.joints_.size(), 0.0),
                                                std::vector<char>(m.joints_.size(), 0)});
  std::vector<V3> A_rest, B_rest;
  m.capsules_world(f_rest, A_rest, B_rest);
  if (arms_json == nullptr) bad("model has no 'arms'");
  if (!arms_json->is_object()) bad("arms must be a mapping");
  for (auto it = arms_json->begin(); it != arms_json->end(); ++it) {
    const std::string side = it.key();
    if (side != "right" && side != "left") bad("unknown arm '" + side + "'");
    const char p = side == "right" ? 'r' : 'l';
    const json& a = it.value();
    ArmSpec spec;
    for (const char* j : kIkJoints) spec.ik_joints.push_back(std::string(1, p) + "_" + j);
    for (const json& j : req(a, "joints", "arm " + side)) spec.joints.push_back(str_of(j, "arm joint"));
    std::string missing;
    for (const auto* list : {&spec.ik_joints, &spec.joints})
      for (const std::string& j : *list)
        if (!m.joint_index_.count(j)) missing += (missing.empty() ? "" : ", ") + j;
    if (!missing.empty()) bad("arm " + side + " joints [" + missing + "] not in the chain");
    std::set<int> ik_bodies;
    for (const std::string& j : spec.ik_joints) ik_bodies.insert(m.joint_body(m.joint_index(j)));
    for (std::size_t i = 0; i < nb; ++i) {
      bool moves = false;
      for (int b : m.chain[i]) moves = moves || ik_bodies.count(b);
      if (moves) spec.bodies.push_back(static_cast<int>(i));
    }
    for (std::size_t k = 0; k < nc; ++k)
      if (std::find(spec.bodies.begin(), spec.bodies.end(), m.cap_body[k]) != spec.bodies.end() &&
          m.cap_side[k] != p)
        bad("capsule " + m.cap_label[k] + " moves with the " + side + " arm's joints");
    for (const std::string& j : spec.ik_joints) {
      const int jb = m.joint_body(m.joint_index(j));
      double r = 0.0;
      for (std::size_t ck = 0; ck < nc; ++ck) {
        if (m.cap_side[ck] != p) continue;
        const std::vector<int>& up = m.chain[static_cast<std::size_t>(m.cap_body[ck])];
        const auto at = std::find(up.begin(), up.end(), jb);
        if (at == up.end()) continue;
        std::vector<V3> sub;
        for (auto x = at; x != up.end(); ++x) sub.push_back(f_rest.anchor[static_cast<std::size_t>(*x)]);
        double links = 0.0;
        for (std::size_t s = 0; s + 1 < sub.size(); ++s) links += norm3(vsub(sub[s + 1], sub[s]));
        const double ea = norm3(vsub(A_rest[ck], sub.back()));
        const double eb = norm3(vsub(B_rest[ck], sub.back()));
        r = std::max(r, links + std::max(ea, eb));
      }
      spec.lever.push_back(r * (1.0 + 1e-9));
    }
    spec.elbow_body = [&] {
      const auto e = index.find(str_of(req(a, "elbow_body", "arm " + side), "elbow_body"));
      if (e == index.end()) bad("arm " + side + " elbow_body is not a body");
      return e->second;
    }();
    spec.wrist_body = [&] {
      const auto w = index.find(str_of(req(a, "wrist_body", "arm " + side), "wrist_body"));
      if (w == index.end()) bad("arm " + side + " wrist_body is not a body");
      return w->second;
    }();
    m.arms[side] = std::move(spec);
  }
  if (m.arms.size() != 2) bad("needs both arms");
  return m;
}

// ---------------------------------------------------------------- kinematics
void CollisionModel::fk_body(CollisionFrames& f, int i, const ModelPose& pose) const {
  const auto ui = static_cast<std::size_t>(i);
  const int k = parent[ui];
  M3 Ri;
  V3 pi;
  if (k < 0) {
    Ri = R0[ui];
    pi = pos[ui];
  } else {
    const auto uk = static_cast<std::size_t>(k);
    Ri = mm(f.R[uk], R0[ui]);
    pi = vadd(f.p[uk], mv(f.R[uk], pos[ui]));
  }
  if (!jname[ui].empty()) {
    const auto jk = static_cast<std::size_t>(body_joint_[ui]);
    const double angle = pose.has[jk] ? pose.v[jk] - jq0[ui] : 0.0;
    f.anchor[ui] = vadd(pi, mv(Ri, jpos[ui]));
    f.axis[ui] = mv(Ri, jaxis[ui]);
    Ri = mm(Ri, axis_angle(jaxis[ui], angle));
    pi = vsub(f.anchor[ui], mv(Ri, jpos[ui]));
  }
  f.R[ui] = Ri;
  f.p[ui] = pi;
}

CollisionFrames CollisionModel::fk(const ModelPose& pose) const {
  const std::size_t nb = body_names.size();
  CollisionFrames f;
  f.R.assign(nb, M3{});
  f.p.assign(nb, V3{});
  f.axis.assign(nb, V3{});
  f.anchor.assign(nb, V3{});
  for (std::size_t i = 0; i < nb; ++i) fk_body(f, static_cast<int>(i), pose);
  return f;
}

const std::vector<int>& CollisionModel::moved_bodies(const std::vector<int>& joints) const {
  const std::uint64_t key = joint_mask(joints);
  std::lock_guard<std::mutex> lk(caches_->mtx);
  auto& moved = caches_->moved;
  auto it = moved.find(key);
  if (it == moved.end()) {
    std::set<int> ks;
    for (int j : joints) ks.insert(joint_body_[static_cast<std::size_t>(j)]);
    std::vector<int> out;
    for (std::size_t i = 0; i < body_names.size(); ++i) {
      bool hit = false;
      for (int b : chain[i]) hit = hit || ks.count(b);
      if (hit) out.push_back(static_cast<int>(i));
    }
    it = moved.emplace(key, std::move(out)).first;
  }
  return it->second;
}

CollisionFrames CollisionModel::fk_update(const CollisionFrames& base, const ModelPose& pose,
                                          const std::vector<int>& bodies) const {
  CollisionFrames f = base;
  for (int i : bodies) fk_body(f, i, pose);
  return f;
}

void CollisionModel::capsules_world(const CollisionFrames& f, std::vector<V3>& A,
                                    std::vector<V3>& B) const {
  const std::size_t nc = cap_body.size();
  A.resize(nc);
  B.resize(nc);
  for (std::size_t k = 0; k < nc; ++k) {
    const auto b = static_cast<std::size_t>(cap_body[k]);
    A[k] = vadd(f.p[b], mv(f.R[b], cap_a[k]));
    B[k] = vadd(f.p[b], mv(f.R[b], cap_b[k]));
  }
}

PairClearance CollisionModel::pair_clearance(const CollisionFrames& f, const std::vector<int>* sel,
                                             double near_m) const {
  const std::size_t nc = cap_body.size();
  std::vector<V3> mid(nc);
  for (std::size_t k = 0; k < nc; ++k) {
    const auto b = static_cast<std::size_t>(cap_body[k]);
    mid[k] = vadd(f.p[b], mv(f.R[b], cap_mid[k]));
  }
  const std::size_t n = sel ? sel->size() : pair_i.size();
  PairClearance out;
  out.c.resize(n);
  out.ci.resize(n);
  out.cj.resize(n);
  std::vector<V3> A, B;
  for (std::size_t s = 0; s < n; ++s) {
    const auto k = static_cast<std::size_t>(sel ? (*sel)[s] : static_cast<int>(s));
    const auto i = static_cast<std::size_t>(pair_i[k]), j = static_cast<std::size_t>(pair_j[k]);
    out.ci[s] = mid[i];
    out.cj[s] = mid[j];
    out.c[s] = norm3(vsub(mid[i], mid[j])) - cap_reach[i] - cap_reach[j];
    if (out.c[s] < near_m) {
      if (A.empty()) capsules_world(f, A, B);
      const Closest cl = segment_closest(A[i], B[i], A[j], B[j]);
      out.c[s] = cl.d - cap_r[i] - cap_r[j];
      out.ci[s] = cl.c1;
      out.cj[s] = cl.c2;
    }
  }
  return out;
}

PairState CollisionModel::pair_state(const CollisionFrames& f, const std::vector<int>& sel,
                                     double near_m) const {
  const std::size_t n = sel.size();
  PairState st;
  st.overlap.assign(n, 0.0);
  std::vector<std::size_t> deep;  // positions in sel
  std::vector<V3> dci, dcj;
  if (near_m >= kCollisionBroadPhaseM) {
    const PairClearance pc = pair_clearance(f, &sel, near_m);
    st.c = pc.c;
    st.v.resize(n);
    for (std::size_t s = 0; s < n; ++s) {
      st.v[s] = vsub(pc.ci[s], pc.cj[s]);
      if (pc.c[s] < -kDeepFraction * pair_r[static_cast<std::size_t>(sel[s])]) {
        deep.push_back(s);
        dci.push_back(pc.ci[s]);
        dcj.push_back(pc.cj[s]);
      }
    }
  } else {
    const std::size_t ncl = cl_body.size();
    std::vector<V3> cc(ncl);
    for (std::size_t u = 0; u < ncl; ++u) {
      const auto b = static_cast<std::size_t>(cl_body[u]);
      cc[u] = vadd(f.p[b], mv(f.R[b], cl_centre[u]));
    }
    st.c.resize(n);
    st.v.assign(n, V3{0.0, 0.0, 0.0});
    std::vector<int> cand;
    std::vector<std::size_t> at;
    for (std::size_t s = 0; s < n; ++s) {
      const auto k = static_cast<std::size_t>(sel[s]);
      const auto a = static_cast<std::size_t>(cap_cluster[static_cast<std::size_t>(pair_i[k])]);
      const auto b = static_cast<std::size_t>(cap_cluster[static_cast<std::size_t>(pair_j[k])]);
      st.c[s] = norm3(vsub(cc[a], cc[b])) - cl_radius[a] - cl_radius[b];
      if (st.c[s] < near_m) {
        cand.push_back(sel[s]);
        at.push_back(s);
      }
    }
    if (!cand.empty()) {
      const PairClearance pc = pair_clearance(f, &cand, near_m);
      for (std::size_t t = 0; t < cand.size(); ++t) {
        st.c[at[t]] = pc.c[t];
        st.v[at[t]] = vsub(pc.ci[t], pc.cj[t]);
        if (pc.c[t] < -kDeepFraction * pair_r[static_cast<std::size_t>(cand[t])]) {
          deep.push_back(at[t]);
          dci.push_back(pc.ci[t]);
          dcj.push_back(pc.cj[t]);
        }
      }
    }
  }
  if (!deep.empty()) {
    std::vector<V3> A, B;
    capsules_world(f, A, B);
    for (std::size_t t = 0; t < deep.size(); ++t) {
      const auto k = static_cast<std::size_t>(sel[deep[t]]);
      const double r = pair_r[k];
      const auto i = static_cast<std::size_t>(pair_i[k]), j = static_cast<std::size_t>(pair_j[k]);
      st.overlap[deep[t]] = overlap_length(A[i], B[i], A[j], B[j], r, dci[t]) +
                            overlap_length(A[j], B[j], A[i], B[i], r, dcj[t]);
    }
  }
  return st;
}

std::map<std::string, double> CollisionModel::group_clearance(const JointMap& pose) const {
  std::map<std::string, double> out;
  if (!all_finite(pose)) {
    for (const std::string& g : groups) out[g] = kNaN;
    return out;
  }
  const PairClearance pc = pair_clearance(fk(pose));
  for (const std::string& g : groups) {
    std::vector<double> v;
    for (int k : group_index.at(g)) v.push_back(pc.c[static_cast<std::size_t>(k)]);
    out[g] = vmin(v);
  }
  return out;
}

double CollisionModel::min_clearance(const JointMap& pose) const {
  return vmin(pair_clearance(fk(pose)).c);
}

std::map<std::string, double> CollisionModel::labelled_clearance(const JointMap& pose) const {
  const PairClearance pc = pair_clearance(fk(pose));
  std::map<std::string, double> out;
  for (std::size_t k = 0; k < pc.c.size(); ++k) {
    const auto it = out.find(pair_label[k]);
    const double cur = it == out.end() ? kInf : it->second;
    out[pair_label[k]] = std::min(cur, pc.c[k]);  // Python min(cur, v): first wins on ties
  }
  return out;
}

V3 CollisionModel::core_point(const CollisionFrames& f, int cap, const V3& point) const {
  const auto b = static_cast<std::size_t>(cap_body[static_cast<std::size_t>(cap)]);
  const V3 a = vadd(f.p[b], mv(f.R[b], core_a[static_cast<std::size_t>(cap)]));
  const V3 e = vadd(f.p[b], mv(f.R[b], core_b[static_cast<std::size_t>(cap)]));
  return segment_closest(a, e, point, point).c1;
}

std::vector<double> CollisionModel::body_point_jacobian(const CollisionFrames& f, int body,
                                                        const V3& point,
                                                        const std::vector<int>& joints) const {
  const std::size_t n = joints.size();
  std::vector<double> J(3 * n, 0.0);
  const std::vector<int>& ch = chain[static_cast<std::size_t>(body)];
  for (std::size_t c = 0; c < n; ++c) {
    const int k = joint_body(joints[c]);
    if (std::find(ch.begin(), ch.end(), k) == ch.end()) continue;
    const auto uk = static_cast<std::size_t>(k);
    const V3 col = cross3(f.axis[uk], vsub(point, f.anchor[uk]));
    for (int r = 0; r < 3; ++r) J[static_cast<std::size_t>(r) * n + c] = col[static_cast<std::size_t>(r)];
  }
  return J;
}

const ArmLayout& CollisionModel::arm_layout(const std::string& side, int n_extra) const {
  const auto key = std::make_pair(side, n_extra);
  std::lock_guard<std::mutex> lk(caches_->mtx);
  auto it = caches_->layouts.find(key);
  if (it != caches_->layouts.end()) return *it->second;
  auto L = std::make_shared<ArmLayout>();
  const char p = side == "right" ? 'r' : 'l';
  std::vector<int> sel, sel_self;
  for (int k : group_index.at(side)) {
    const bool same = cap_side[static_cast<std::size_t>(pair_i[static_cast<std::size_t>(k)])] == p &&
                      cap_side[static_cast<std::size_t>(pair_j[static_cast<std::size_t>(k)])] == p;
    (same ? sel_self : sel).push_back(k);
  }
  std::vector<char> on_i;
  std::vector<int> cap, other;
  for (int k : sel) {
    const auto uk = static_cast<std::size_t>(k);
    const bool oi = cap_side[static_cast<std::size_t>(pair_i[uk])] == p;
    on_i.push_back(oi);
    cap.push_back(oi ? pair_i[uk] : pair_j[uk]);
    other.push_back(oi ? pair_j[uk] : pair_i[uk]);
  }
  const std::vector<int> obs = unique_sorted(other);
  std::vector<std::size_t> arm_arm;
  for (std::size_t t = 0; t < other.size(); ++t)
    if (cap_side[static_cast<std::size_t>(other[t])] != 0) arm_arm.push_back(t);
  std::vector<int> oa;
  for (std::size_t t : arm_arm) oa.push_back(other[t]);
  const std::vector<int> ocaps = unique_sorted(oa);
  L->inst_caps.push_back(obs);
  for (int e = 0; e < n_extra; ++e) L->inst_caps.push_back(ocaps);
  for (const auto& caps : L->inst_caps) {
    std::vector<int> cls;
    for (int c : caps) cls.push_back(cap_cluster[static_cast<std::size_t>(c)]);
    L->inst_cl.push_back(unique_sorted(cls));
  }
  for (int o : other) {
    L->io.push_back(index_in(obs, o));
    L->pcl.push_back(index_in(L->inst_cl[0], cap_cluster[static_cast<std::size_t>(o)]));
  }
  int n_obs_rows = static_cast<int>(obs.size());
  int n_cl_rows = static_cast<int>(L->inst_cl[0].size());
  std::vector<char> on_i_all = on_i;
  std::vector<int> cap_all = cap, other_all = other;
  for (int e = 0; e < n_extra; ++e) {
    for (std::size_t t : arm_arm) {
      L->io.push_back(n_obs_rows + index_in(ocaps, other[t]));
      L->pcl.push_back(n_cl_rows + index_in(L->inst_cl[1], cap_cluster[static_cast<std::size_t>(other[t])]));
      on_i_all.push_back(on_i[t]);
      cap_all.push_back(cap[t]);
      other_all.push_back(other[t]);
    }
    n_obs_rows += static_cast<int>(ocaps.size());
    n_cl_rows += static_cast<int>(L->inst_cl[1].size());
  }
  L->n_obs = static_cast<int>(cap_all.size());
  std::vector<int> s_i, s_j;
  for (int k : sel_self) {
    s_i.push_back(pair_i[static_cast<std::size_t>(k)]);
    s_j.push_back(pair_j[static_cast<std::size_t>(k)]);
  }
  std::vector<int> all = cap_all;
  all.insert(all.end(), s_i.begin(), s_i.end());
  all.insert(all.end(), s_j.begin(), s_j.end());
  L->mcaps = unique_sorted(all);
  for (int c : cap_all) L->im.push_back(index_in(L->mcaps, c));
  for (std::size_t t = 0; t < s_i.size(); ++t) {
    on_i_all.push_back(1);
    cap_all.push_back(s_i[t]);
    other_all.push_back(s_j[t]);
  }
  for (std::size_t t = 0; t < cap_all.size(); ++t) {
    const auto pi = static_cast<std::size_t>(on_i_all[t] ? cap_all[t] : other_all[t]);
    const auto pj = static_cast<std::size_t>(on_i_all[t] ? other_all[t] : cap_all[t]);
    L->reach_i.push_back(cap_reach[pi]);
    L->reach_j.push_back(cap_reach[pj]);
    L->r_i.push_back(cap_r[pi]);
    L->r_j.push_back(cap_r[pj]);
  }
  for (const auto& cls : L->inst_cl)
    for (int c : cls) L->crad.push_back(cl_radius[static_cast<std::size_t>(c)]);
  for (int c : L->mcaps) L->mreach.push_back(cap_reach[static_cast<std::size_t>(c)]);
  for (std::size_t t = 0; t < s_i.size(); ++t) {
    L->si.push_back(index_in(L->mcaps, s_i[t]));
    L->sj.push_back(index_in(L->mcaps, s_j[t]));
  }
  L->on_i = std::move(on_i_all);
  L->cap = std::move(cap_all);
  L->other = std::move(other_all);
  return *caches_->layouts.emplace(key, std::move(L)).first->second;
}

// ---------------------------------------------------------------- source check
std::string sha256_hex(const std::string& data) {
  static const std::uint32_t K[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
      0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
      0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
      0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
      0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
      0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
      0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
      0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
      0xc67178f2};
  std::uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto rotr = [](std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  std::string msg = data;
  const std::uint64_t bits = static_cast<std::uint64_t>(data.size()) * 8;
  msg.push_back(static_cast<char>(0x80));
  while (msg.size() % 64 != 56) msg.push_back('\0');
  for (int s = 7; s >= 0; --s) msg.push_back(static_cast<char>((bits >> (8 * s)) & 0xff));
  for (std::size_t off = 0; off < msg.size(); off += 64) {
    std::uint32_t w[64];
    for (int t = 0; t < 16; ++t) {
      const auto* b = reinterpret_cast<const unsigned char*>(msg.data() + off + 4 * t);
      w[t] = (std::uint32_t{b[0]} << 24) | (std::uint32_t{b[1]} << 16) | (std::uint32_t{b[2]} << 8) | b[3];
    }
    for (int t = 16; t < 64; ++t) {
      const std::uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
      const std::uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
      w[t] = w[t - 16] + s0 + w[t - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int t = 0; t < 64; ++t) {
      const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ (~e & g);
      const std::uint32_t t1 = hh + S1 + ch + K[t] + w[t];
      const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = S0 + mj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  char out[65];
  for (int t = 0; t < 8; ++t) std::snprintf(out + 8 * t, 9, "%08x", h[t]);
  return std::string(out, 64);
}

void check_model_source(const CollisionModel& model) {
  if (model.source_model.empty() || model.source_sha256_lf.empty())
    throw std::invalid_argument("collision model '" + model.robot +
                                "' records no source model / sha256_lf");
  const std::string p = resolve_collision_path(model.source_model);
  std::ifstream f(p, std::ios::binary);
  if (!f)
    throw std::invalid_argument("collision model '" + model.robot + "': cannot read its source " + p);
  std::ostringstream ss;
  ss << f.rdbuf();
  const std::string raw = ss.str();
  std::string lf;
  lf.reserve(raw.size());
  for (std::size_t k = 0; k < raw.size(); ++k) {
    if (raw[k] == '\r' && k + 1 < raw.size() && raw[k + 1] == '\n') continue;
    lf.push_back(raw[k]);
  }
  const std::string got = sha256_hex(lf);
  if (got != model.source_sha256_lf)
    throw std::invalid_argument(
        "collision model '" + model.robot + "' was generated from another revision of " +
        model.source_model + " (sha256 " + model.source_sha256_lf.substr(0, 12) + "... recorded, " +
        got.substr(0, 12) + "... now); re-export it (tools/models/export_collision_model.py)");
}

// ---------------------------------------------------------------- gate
namespace {

std::vector<char> pairs_worse(const PairState& s0, const std::vector<int>& sel, const PairState& s,
                              const std::vector<double>& r, double tol) {
  std::vector<char> worse(sel.size(), 0);
  for (std::size_t t = 0; t < sel.size(); ++t) {
    const auto k = static_cast<std::size_t>(sel[t]);
    const double c = s.c[t];
    if (!(c < -tol)) continue;
    const double c0 = s0.c[k];
    const bool newly = !(c0 < -tol);
    const bool deeper = c < c0 - kGateEpsC;
    const bool deep = (c0 < -kDeepFraction * r[t]) || (c < -kDeepFraction * r[t]);
    const bool longer = s.overlap[t] > s0.overlap[k] + kGateEpsL;
    const double n0 = norm3(s0.v[k]), n1 = norm3(s.v[t]);
    const bool crossed = n0 > 1e-6 && n1 > 1e-6 && dot3(s0.v[k], s.v[t]) < 0.0;
    worse[t] = newly || deeper || (deep && (longer || crossed));
  }
  return worse;
}

void hold_group(const CollisionModel& m, const std::string& g, const JointMap& prev, JointMap& cur) {
  for (int jk : m.group_joints.at(g)) {
    const std::string& j = m.joints()[static_cast<std::size_t>(jk)];
    const auto it = prev.find(j);
    if (it != prev.end())
      cur[j] = it->second;
    else
      cur.erase(j);
  }
}

}  // namespace

GateResult gate_check(const CollisionModel& model, const JointMap& prev, const JointMap& cand,
                      double tolerance_m) {
  const double near_m = std::max(0.0, -tolerance_m);
  GateResult res;
  res.pose = cand;
  if (!all_finite(prev) || !all_finite(cand)) {
    for (const std::string& g : model.groups) {
      hold_group(model, g, prev, res.pose);
      res.held.push_back(g);
      res.worst[g] = GateWorst{"non-finite pose", kNaN, kNaN};
    }
    return res;
  }
  const std::size_t nj = model.joints().size();
  const ModelPose pprev = model.to_pose(prev);
  auto val = [&](const ModelPose& p, std::size_t j) {
    return p.has[j] ? p.v[j] : model.qpos0(static_cast<int>(j));
  };
  const CollisionFrames fp = model.fk(pprev);
  std::vector<int> every(model.pair_i.size());
  std::iota(every.begin(), every.end(), 0);
  const PairState s0 = model.pair_state(fp, every, near_m);
  std::vector<V3> A0, B0, A1, B1;
  model.capsules_world(fp, A0, B0);
  JointMap& cur = res.pose;
  for (int pass = 0; pass < 4; ++pass) {  // len(GROUPS) + 1
    const ModelPose pcur = model.to_pose(cur);
    std::vector<int> moved;
    for (std::size_t j = 0; j < nj; ++j)
      if (val(pcur, j) != val(pprev, j)) moved.push_back(static_cast<int>(j));
    std::vector<std::pair<std::string, std::vector<char>>> moves;
    for (const std::string& g : model.groups) {
      if (std::find(res.held.begin(), res.held.end(), g) != res.held.end()) continue;
      std::vector<char> mask;
      for (int j : moved) {
        const auto& gj = model.group_joints.at(g);
        if (std::find(gj.begin(), gj.end(), j) == gj.end()) continue;
        const auto& jp = model.joint_pairs[static_cast<std::size_t>(j)];
        if (mask.empty()) mask.assign(jp.size(), 0);
        for (std::size_t k = 0; k < jp.size(); ++k) mask[k] = mask[k] || jp[k];
      }
      if (!mask.empty()) moves.emplace_back(g, std::move(mask));
    }
    if (moves.empty()) break;
    std::vector<int> sel;
    for (std::size_t k = 0; k < model.pair_i.size(); ++k) {
      bool any = false;
      for (const auto& mv_ : moves) any = any || mv_.second[k];
      if (any) sel.push_back(static_cast<int>(k));
    }
    const std::vector<int>& bodies = model.moved_bodies(moved);
    const CollisionFrames fc = model.fk_update(fp, pcur, bodies);
    model.capsules_world(fc, A1, B1);
    double da = 0.0, db = 0.0;
    for (std::size_t k = 0; k < A0.size(); ++k) {
      da = std::max(da, norm3(vsub(A1[k], A0[k])));
      db = std::max(db, norm3(vsub(B1[k], B0[k])));
    }
    const double disp = std::max(da, db);
    const int n = std::min(kGateMaxSubsteps, std::max(1, static_cast<int>(std::ceil(disp / model.gate_step_m))));
    res.substeps = n;
    std::vector<char> worse(sel.size(), 0);
    std::vector<double> cmin(sel.size(), kInf);
    std::vector<double> rs;
    for (int k : sel) rs.push_back(model.pair_r[static_cast<std::size_t>(k)]);
    for (int u = 1; u <= n; ++u) {
      PairState s;
      if (u == n) {
        s = model.pair_state(fc, sel, near_m);
      } else {
        const double a = static_cast<double>(u) / static_cast<double>(n);
        ModelPose pi = pcur;
        for (int j : moved) {
          const auto uj = static_cast<std::size_t>(j);
          pi.v[uj] = val(pprev, uj) + a * (val(pcur, uj) - val(pprev, uj));
          pi.has[uj] = 1;
        }
        s = model.pair_state(model.fk_update(fp, pi, bodies), sel, near_m);
      }
      const std::vector<char> w = pairs_worse(s0, sel, s, rs, tolerance_m);
      for (std::size_t t = 0; t < sel.size(); ++t) {
        worse[t] = worse[t] || w[t];
        cmin[t] = std::isnan(s.c[t]) ? s.c[t] : std::min(cmin[t], s.c[t]);
      }
    }
    if (std::none_of(worse.begin(), worse.end(), [](char x) { return x != 0; })) break;
    for (const auto& [g, mask] : moves) {
      std::size_t best = sel.size();
      for (std::size_t t = 0; t < sel.size(); ++t) {
        if (!(worse[t] && mask[static_cast<std::size_t>(sel[t])])) continue;
        if (best == sel.size() || cmin[t] < cmin[best]) best = t;
      }
      if (best == sel.size()) continue;
      const std::vector<int> one{sel[best]};
      const double c_prev = model.pair_clearance(fp, &one).c[0];
      res.worst[g] = GateWorst{model.pair_label[static_cast<std::size_t>(sel[best])], c_prev, cmin[best]};
      hold_group(model, g, prev, cur);
      res.held.push_back(g);
    }
  }
  return res;
}

// ---------------------------------------------------------------- avoidance
namespace {

using Q = std::array<double, 4>;

struct Eval {
  CollisionFrames f;
  std::vector<double> c;
  std::vector<int> near;
  std::vector<V3> ci, cj;
};

struct QKey {
  std::array<std::uint64_t, 4> b;
  bool operator<(const QKey& o) const { return b < o.b; }
};
QKey qkey(const Q& q) {
  QKey k;
  for (int t = 0; t < 4; ++t) std::memcpy(&k.b[static_cast<std::size_t>(t)], &q[static_cast<std::size_t>(t)], 8);
  return k;
}

struct Rows {
  std::vector<std::array<double, 4>> G;
  std::vector<double> cl;
};

class ArmClearance {
 public:
  ArmClearance(const CollisionModel& m, const JointMap& pose, const std::string& side,
               const AvoidanceConfig& cfg, const LimitMap& limits,
               const std::vector<JointMap>& other_poses)
      : m_(m), cfg_(cfg), arm_(m.arms.at(side)), L_(m.arm_layout(side, static_cast<int>(other_poses.size()))) {
    for (int t = 0; t < 4; ++t) {
      const std::string& n = arm_.ik_joints[static_cast<std::size_t>(t)];
      names_.push_back(m.joint_index(n));
      const auto it = limits.find(n);
      lo_[static_cast<std::size_t>(t)] = it == limits.end() ? -kInf : it->second.first;
      hi_[static_cast<std::size_t>(t)] = it == limits.end() ? kInf : it->second.second;
    }
    cur_ = m.to_pose(pose);
    near_m_ = std::min(kCollisionBroadPhaseM, cfg.margin_m + kSlideBandM);
    f0_ = m.fk(cur_);
    std::vector<CollisionFrames> inst{f0_};
    for (const JointMap& extra : other_poses) {
      JointMap merged = pose;
      for (const auto& [j, v] : extra) merged[j] = v;
      std::vector<int> ej;
      for (const auto& [j, v] : extra)
        if (m.joint_index(j) >= 0) ej.push_back(m.joint_index(j));
      inst.push_back(m.fk_update(f0_, m.to_pose(merged), m.moved_bodies(ej)));
    }
    for (std::size_t k = 0; k < inst.size(); ++k) {
      const CollisionFrames& f = inst[k];
      for (int c : L_.inst_caps[k]) {
        const auto uc = static_cast<std::size_t>(c);
        const auto b = static_cast<std::size_t>(m.cap_body[uc]);
        oa_.push_back(vadd(f.p[b], mv(f.R[b], m.cap_a[uc])));
        ob_.push_back(vadd(f.p[b], mv(f.R[b], m.cap_b[uc])));
        om_.push_back(vadd(f.p[b], mv(f.R[b], m.cap_mid[uc])));
      }
      for (int c : L_.inst_cl[k]) {
        const auto b = static_cast<std::size_t>(m.cl_body[static_cast<std::size_t>(c)]);
        oc_.push_back(vadd(f.p[b], mv(f.R[b], m.cl_centre[static_cast<std::size_t>(c)])));
      }
    }
  }

  Q q_of(const JointMap& pose) const {
    Q q{};
    for (int t = 0; t < 4; ++t) {
      const std::string& n = arm_.ik_joints[static_cast<std::size_t>(t)];
      const auto it = pose.find(n);
      q[static_cast<std::size_t>(t)] = it == pose.end() ? m_.qpos0(names_[static_cast<std::size_t>(t)]) : it->second;
    }
    return q;
  }
  Q clip(const Q& q) const {
    Q o{};
    for (std::size_t t = 0; t < 4; ++t) o[t] = clipv(q[t], lo_[t], hi_[t]);
    return o;
  }

  std::shared_ptr<const Eval> evaluate(const Q& q, bool exact = false) {
    const QKey key = qkey(q);
    if (!exact) {
      const auto it = memo_.find(key);
      if (it != memo_.end()) return it->second;
    }
    for (std::size_t t = 0; t < 4; ++t) {
      const auto j = static_cast<std::size_t>(names_[t]);
      cur_.v[j] = q[t];
      cur_.has[j] = 1;
    }
    if (!exact) ++evals;
    auto e = std::make_shared<Eval>();
    e->f = m_.fk_update(f0_, cur_, arm_.bodies);
    const CollisionFrames& f = e->f;
    const std::size_t nm = L_.mcaps.size();
    std::vector<V3>& mid = mid_;  // reused buffers: fewer heap allocations per evaluation
    mid.resize(nm);
    for (std::size_t t = 0; t < nm; ++t) {
      const auto c = static_cast<std::size_t>(L_.mcaps[t]);
      const auto b = static_cast<std::size_t>(m_.cap_body[c]);
      mid[t] = vadd(f.p[b], mv(f.R[b], m_.cap_mid[c]));
    }
    const auto n = static_cast<std::size_t>(L_.n_obs);
    const std::size_t ns = L_.si.size();
    e->c.assign(n + ns, 0.0);
    std::vector<int> near;
    if (exact) {
      for (std::size_t k = 0; k < n; ++k) {
        e->c[k] = norm3(vsub(mid[static_cast<std::size_t>(L_.im[k])], om_[static_cast<std::size_t>(L_.io[k])])) -
                  L_.reach_i[k] - L_.reach_j[k];
        if (e->c[k] < kCollisionBroadPhaseM) near.push_back(static_cast<int>(k));
      }
    } else {
      const std::size_t no = oc_.size();
      std::vector<double>& dcl = dcl_;
      dcl.resize(nm * no);
      for (std::size_t t = 0; t < nm; ++t)
        for (std::size_t u = 0; u < no; ++u)
          dcl[t * no + u] = norm3(vsub(mid[t], oc_[u])) - L_.mreach[t] - L_.crad[u];
      for (std::size_t k = 0; k < n; ++k) {
        double c = dcl[static_cast<std::size_t>(L_.im[k]) * no + static_cast<std::size_t>(L_.pcl[k])];
        if (c < near_m_) {
          c = norm3(vsub(mid[static_cast<std::size_t>(L_.im[k])], om_[static_cast<std::size_t>(L_.io[k])])) -
              L_.reach_i[k] - L_.reach_j[k];
          if (c < near_m_) near.push_back(static_cast<int>(k));
        }
        e->c[k] = c;
      }
    }
    std::vector<int> near_s;
    const double lim_s = exact ? kCollisionBroadPhaseM : near_m_;
    for (std::size_t s = 0; s < ns; ++s) {
      const double cs = norm3(vsub(mid[static_cast<std::size_t>(L_.si[s])], mid[static_cast<std::size_t>(L_.sj[s])])) -
                        L_.reach_i[n + s] - L_.reach_j[n + s];
      e->c[n + s] = cs;
      if (cs < lim_s) near_s.push_back(static_cast<int>(s));
    }
    if (!near.empty() || !near_s.empty()) {
      std::vector<V3>& a = a_;
      std::vector<V3>& b = b_;
      a.resize(nm);
      b.resize(nm);
      for (std::size_t t = 0; t < nm; ++t) {
        const auto c = static_cast<std::size_t>(L_.mcaps[t]);
        const auto bb = static_cast<std::size_t>(m_.cap_body[c]);
        a[t] = vadd(f.p[bb], mv(f.R[bb], m_.cap_a[c]));
        b[t] = vadd(f.p[bb], mv(f.R[bb], m_.cap_b[c]));
      }
      for (int k : near) {
        const auto uk = static_cast<std::size_t>(k);
        const auto im = static_cast<std::size_t>(L_.im[uk]), io = static_cast<std::size_t>(L_.io[uk]);
        const Closest cl = L_.on_i[uk] ? segment_closest(a[im], b[im], oa_[io], ob_[io])
                                       : segment_closest(oa_[io], ob_[io], a[im], b[im]);
        e->c[uk] = cl.d - L_.r_i[uk] - L_.r_j[uk];
        e->near.push_back(k);
        e->ci.push_back(cl.c1);
        e->cj.push_back(cl.c2);
      }
      for (int s : near_s) {
        const auto us = static_cast<std::size_t>(s);
        const auto i_s = static_cast<std::size_t>(L_.si[us]), j_s = static_cast<std::size_t>(L_.sj[us]);
        const Closest cl = segment_closest(a[i_s], b[i_s], a[j_s], b[j_s]);
        const std::size_t k = n + us;
        e->c[k] = cl.d - L_.r_i[k] - L_.r_j[k];
        e->near.push_back(static_cast<int>(k));
        e->ci.push_back(cl.c1);
        e->cj.push_back(cl.c2);
      }
    }
    std::shared_ptr<const Eval> out = e;
    if (!exact) memo_.emplace(key, out);
    return out;
  }

  double clearance(const Q& q) { return vmin(evaluate(q)->c); }
  double reported(const Q& q, double c) { return c < near_m_ ? c : vmin(evaluate(q, true)->c); }

  Rows rows(const Eval& e, double below) const {
    std::map<int, std::pair<int, std::size_t>> worst;  // arm capsule -> (k, position in near)
    for (std::size_t i = 0; i < e.near.size(); ++i) {
      const int k = e.near[i];
      const double ck = e.c[static_cast<std::size_t>(k)];
      if (!(ck < below)) continue;
      const int a = L_.cap[static_cast<std::size_t>(k)];
      const auto it = worst.find(a);
      if (it == worst.end() || ck < e.c[static_cast<std::size_t>(it->second.first)]) worst[a] = {k, i};
    }
    const V3 shoulder = e.f.anchor[static_cast<std::size_t>(m_.joint_body(names_[0]))];
    Rows out;
    for (const auto& [a, ki] : worst) {
      const auto k = static_cast<std::size_t>(ki.first);
      const std::size_t i = ki.second;
      const V3 pa = L_.on_i[k] ? e.ci[i] : e.cj[i];
      V3 pb = L_.on_i[k] ? e.cj[i] : e.ci[i];
      const int other = L_.other[k];
      if (e.c[k] < 0.0 && is_body_group(m_.cap_label[static_cast<std::size_t>(other)]))
        pb = m_.core_point(e.f, other, pa);
      std::vector<double> J = m_.body_point_jacobian(e.f, m_.cap_body[static_cast<std::size_t>(a)], pa, names_);
      if (static_cast<int>(k) >= L_.n_obs) {
        const std::vector<double> J2 =
            m_.body_point_jacobian(e.f, m_.cap_body[static_cast<std::size_t>(other)], pb, names_);
        for (std::size_t t = 0; t < J.size(); ++t) J[t] = J[t] - J2[t];
      }
      const V3 nrm = push_normal(pa, pb, shoulder);
      std::array<double, 4> g{};
      for (std::size_t c = 0; c < 4; ++c) g[c] = nrm[0] * J[c] + nrm[1] * J[4 + c] + nrm[2] * J[8 + c];
      out.G.push_back(g);
      out.cl.push_back(e.c[k]);
    }
    return out;
  }

  std::pair<Q, double> push(Q q, int iters) {
    std::shared_ptr<const Eval> e = evaluate(q);
    double cm = vmin(e->c);
    Q best_q = q;
    double best_c = cm;
    const double margin = cfg_.margin_m;
    for (int it = 0; it < iters; ++it) {
      if (cm >= margin) break;
      const Rows R = rows(*e, margin);
      const std::size_t mr = R.cl.size();
      std::vector<double> Je = m_.body_point_jacobian(e->f, arm_.elbow_body,
                                                      e->f.p[static_cast<std::size_t>(arm_.elbow_body)], names_);
      std::vector<double> Jw = m_.body_point_jacobian(e->f, arm_.wrist_body,
                                                      e->f.p[static_cast<std::size_t>(arm_.wrist_body)], names_);
      double Jt[6][4];
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c) {
          Jt[r][c] = Je[static_cast<std::size_t>(r * 4 + c)];
          Jt[r + 3][c] = Jw[static_cast<std::size_t>(r * 4 + c)];
        }
      Eigen::MatrixXd W(4, 4);
      const double d2 = cfg_.damping_m * cfg_.damping_m;
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
          double s = 0.0;
          for (int r = 0; r < 6; ++r) s += Jt[r][a] * Jt[r][b];
          W(a, b) = s + (a == b ? d2 : 0.0);
        }
      // Conditioning: S = G W⁻¹ Gᵀ (+1e-9 I) is nearly singular when two rows
      // push along almost the same direction, so this step depends on the LU /
      // BLAS operation order (C++ vs numpy: <= 6.6e-7 on the golden cases;
      // numpy solve vs inv: <= 1.9e-9 rad ubp / 9.8e-9 upperbody_sim / 5.3e-6
      // g1_upperbody per step on the golden inputs, up to 2.3e-3 (ubp) over the
      // golden sequences where each output feeds back as the next prev).
      // Accepted (hw-safety review): the regularisation is part of the
      // behaviour. Any retune
      // (1e-9, damping_m, the solve) must be made in BOTH ports
      // (core/self_collision.py _ArmClearance.push) and re-validated on the
      // replay hold / penetration rates (config/self_collision.yaml).
      const Eigen::MatrixXd Winv = Eigen::PartialPivLU<Eigen::MatrixXd>(W).inverse();
      // GW = G @ Winv (m x 4); S = GW @ G.T + 1e-9 I
      Eigen::MatrixXd GW(static_cast<Eigen::Index>(mr), 4), S(static_cast<Eigen::Index>(mr), static_cast<Eigen::Index>(mr));
      for (std::size_t r = 0; r < mr; ++r)
        for (int c = 0; c < 4; ++c) {
          double s = 0.0;
          for (int k = 0; k < 4; ++k) s += R.G[r][static_cast<std::size_t>(k)] * Winv(k, c);
          GW(static_cast<Eigen::Index>(r), c) = s;
        }
      for (std::size_t r = 0; r < mr; ++r)
        for (std::size_t c = 0; c < mr; ++c) {
          double s = 0.0;
          for (int k = 0; k < 4; ++k) s += GW(static_cast<Eigen::Index>(r), k) * R.G[c][static_cast<std::size_t>(k)];
          S(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = s + (r == c ? 1e-9 : 0.0);
        }
      Eigen::VectorXd rhs(static_cast<Eigen::Index>(mr));
      for (std::size_t r = 0; r < mr; ++r) rhs(static_cast<Eigen::Index>(r)) = margin - R.cl[r];
      const Eigen::VectorXd x = Eigen::PartialPivLU<Eigen::MatrixXd>(S).solve(rhs);
      // dq = (Winv @ G.T) @ x
      Q dq{};
      for (int a = 0; a < 4; ++a) {
        double s = 0.0;
        for (std::size_t r = 0; r < mr; ++r) {
          double wg = 0.0;
          for (int k = 0; k < 4; ++k) wg += Winv(a, k) * R.G[r][static_cast<std::size_t>(k)];
          s += wg * x(static_cast<Eigen::Index>(r));
        }
        dq[static_cast<std::size_t>(a)] = s;
      }
      double big = std::abs(dq[0]);
      for (double v : dq) big = (std::isnan(v) || std::isnan(big)) ? kNaN : std::max(big, std::abs(v));
      if (!(std::isfinite(big) && big > 0.0)) break;
      const double sc = std::min(1.0, cfg_.max_step_rad / big);
      for (double& v : dq) v *= sc;
      std::vector<double> over(e->c.size());
      for (std::size_t k = 0; k < e->c.size(); ++k) over[k] = std::max(margin - e->c[k], 0.0);
      const double total = np_sum(over);
      bool stepped = false;
      for (double frac : kLineSearch) {
        Q q_try{};
        for (std::size_t t = 0; t < 4; ++t) q_try[t] = q[t] + frac * dq[t];
        q_try = clip(q_try);
        std::shared_ptr<const Eval> e2 = evaluate(q_try);
        for (std::size_t k = 0; k < e2->c.size(); ++k) over[k] = std::max(margin - e2->c[k], 0.0);
        if (np_sum(over) < total) {
          q = q_try;
          e = e2;
          cm = vmin(e2->c);
          if (cm > best_c) {
            best_q = q;
            best_c = cm;
          }
          stepped = true;
          break;
        }
      }
      if (!stepped) break;
    }
    return {best_q, best_c};
  }

  int substeps(const CollisionFrames& f0, const CollisionFrames& f1) const {
    double disp = 0.0;
    for (const auto* ends : {&m_.cap_a, &m_.cap_b}) {
      double mx = -kInf;
      for (int c : L_.mcaps) {
        const auto uc = static_cast<std::size_t>(c);
        const auto b = static_cast<std::size_t>(m_.cap_body[uc]);
        const V3 x1 = vadd(f1.p[b], mv(f1.R[b], (*ends)[uc]));
        const V3 x0 = vadd(f0.p[b], mv(f0.R[b], (*ends)[uc]));
        mx = std::max(mx, norm3(vsub(x1, x0)));
      }
      disp = std::max(disp, mx);
    }
    return std::min(kGateMaxSubsteps, std::max(1, static_cast<int>(std::ceil(disp / m_.gate_step_m))));
  }

  double path_frac(const Q& q0, const Q& q1, double floor) {
    const double c0 = clearance(q0), c1 = clearance(q1);
    double D = 0.0;
    for (std::size_t t = 0; t < 4; ++t) D += std::abs(q1[t] - q0[t]) * arm_.lever[t];
    if (0.5 * (c0 + c1 - D) >= floor) return 1.0;
    const int n = substeps(evaluate(q0)->f, evaluate(q1)->f);
    for (int k = 1; k <= n; ++k) {
      Q qk;
      if (k == n) {
        qk = q1;
      } else {
        const double a = static_cast<double>(k) / static_cast<double>(n);
        for (std::size_t t = 0; t < 4; ++t) qk[t] = q0[t] + a * (q1[t] - q0[t]);
      }
      if (clearance(qk) < floor) return static_cast<double>(k - 1) / static_cast<double>(n);
    }
    return 1.0;
  }

  std::pair<Q, bool> advance(const Q& q, Q step) {
    double big = 0.0;
    for (double v : step) big = std::max(big, std::abs(v));
    if (big <= 0.0) return {q, false};
    const double sc = std::min(1.0, cfg_.max_step_rad / big);
    for (double& v : step) v = v * sc;
    auto at = [&](double s) {
      Q o{};
      for (std::size_t t = 0; t < 4; ++t) o[t] = q[t] + s * step[t];
      return clip(o);
    };
    Q full{};
    for (std::size_t t = 0; t < 4; ++t) full[t] = q[t] + step[t];
    full = clip(full);
    if (clearance(full) >= cfg_.margin_m) return {full, false};
    double lo = 0.0, hi = 1.0;
    for (int k = 0; k < kBisections; ++k) {
      const double mid = 0.5 * (lo + hi);
      if (clearance(at(mid)) >= cfg_.margin_m)
        lo = mid;
      else
        hi = mid;
    }
    blocked_at_ = at(hi);
    return {at(lo), true};
  }

  Q slide(const Q& step) {
    const Rows R = rows(*evaluate(blocked_at_), cfg_.margin_m + kSlideBandM);
    std::vector<std::size_t> into;
    for (std::size_t r = 0; r < R.G.size(); ++r) {
      const double g = R.G[r][0] * step[0] + R.G[r][1] * step[1] + R.G[r][2] * step[2] + R.G[r][3] * step[3];
      if (g < 0.0) into.push_back(r);
    }
    if (into.empty()) return step;
    const auto na = static_cast<Eigen::Index>(into.size());
    Eigen::MatrixXd A(na, na);
    Eigen::VectorXd b(na);
    for (Eigen::Index r = 0; r < na; ++r) {
      const auto& gr = R.G[into[static_cast<std::size_t>(r)]];
      for (Eigen::Index c = 0; c < na; ++c) {
        const auto& gc = R.G[into[static_cast<std::size_t>(c)]];
        A(r, c) = gr[0] * gc[0] + gr[1] * gc[1] + gr[2] * gc[2] + gr[3] * gc[3] + (r == c ? 1e-12 : 0.0);
      }
      b(r) = gr[0] * step[0] + gr[1] * step[1] + gr[2] * step[2] + gr[3] * step[3];
    }
    const Eigen::VectorXd x = Eigen::PartialPivLU<Eigen::MatrixXd>(A).solve(b);
    Q out{};
    for (std::size_t t = 0; t < 4; ++t) {
      double s = 0.0;
      for (Eigen::Index r = 0; r < na; ++r) s += R.G[into[static_cast<std::size_t>(r)]][t] * x(r);
      out[t] = step[t] - s;
    }
    return out;
  }

  const std::vector<std::string>& names() const { return arm_.ik_joints; }
  int evals = 0;

 private:
  const CollisionModel& m_;
  const AvoidanceConfig& cfg_;
  const ArmSpec& arm_;
  const ArmLayout& L_;
  std::vector<int> names_;
  Q lo_{}, hi_{};
  ModelPose cur_;
  double near_m_ = 0.0;
  CollisionFrames f0_;
  std::vector<V3> oa_, ob_, om_, oc_;
  std::vector<V3> mid_, a_, b_;  // evaluate() scratch
  std::vector<double> dcl_;
  std::map<QKey, std::shared_ptr<const Eval>> memo_;
  Q blocked_at_{};
};

JointMap q_map(const std::vector<std::string>& names, const Q& q) {
  JointMap out;
  for (std::size_t t = 0; t < 4; ++t) out[names[t]] = q[t];
  return out;
}

std::pair<JointMap, AvoidInfo> unchanged(const CollisionModel& model, const JointMap& pose,
                                         const std::string& side) {
  JointMap q;
  for (const std::string& n : model.arms.at(side).ik_joints) {
    const auto it = pose.find(n);
    q[n] = it == pose.end() ? model.qpos0(model.joint_index(n)) : it->second;
  }
  return {q, AvoidInfo{kNaN, kNaN, 0, false}};
}

}  // namespace

std::pair<JointMap, AvoidInfo> push_arm_clear(const CollisionModel& model, const JointMap& pose,
                                              const std::string& side, const AvoidanceConfig& cfg,
                                              const LimitMap& limits) {
  if (!all_finite(pose)) return unchanged(model, pose, side);
  ArmClearance a(model, pose, side, cfg, limits, {});
  const Q q0 = a.q_of(pose);
  double c_in = a.clearance(q0);
  auto [q, c] = a.push(q0, cfg.max_iters);
  c_in = a.reported(q0, c_in);
  c = a.reported(q, c);
  return {q_map(a.names(), q), AvoidInfo{c_in, c_in > c ? c_in : c, a.evals, q != q0}};
}

std::pair<JointMap, AvoidInfo> track_arm_clear(const CollisionModel& model, const JointMap& pose,
                                               const std::string& side, const JointMap* prev,
                                               const AvoidanceConfig& cfg, const LimitMap& limits,
                                               const std::vector<JointMap>& other_poses_in,
                                               bool report) {
  if (!all_finite(pose)) return unchanged(model, pose, side);
  const std::vector<std::string>& ik = model.arms.at(side).ik_joints;
  if (prev != nullptr) {
    for (const std::string& n : ik) {
      const auto it = prev->find(n);
      if (it != prev->end() && !std::isfinite(it->second)) {
        prev = nullptr;
        break;
      }
    }
  }
  std::vector<JointMap> other_poses;
  for (const JointMap& e : other_poses_in)
    if (all_finite(e)) other_poses.push_back(e);
  ArmClearance a(model, pose, side, cfg, limits, other_poses);
  const Q raw = a.q_of(pose);
  double c_raw = a.clearance(raw);
  std::optional<Q> q;
  if (prev != nullptr &&
      std::all_of(ik.begin(), ik.end(), [&](const std::string& n) { return prev->count(n) != 0; }))
    q = a.clip(a.q_of(*prev));
  const std::optional<Q> q_prev = q;
  const double c_prev = q_prev ? a.clearance(*q_prev) : kInf;
  const double floor = std::min({cfg.margin_m, 0.0, c_prev});
  if (c_raw >= cfg.margin_m && (!q || a.path_frac(*q, raw, floor) == 1.0)) {
    if (report) c_raw = a.reported(raw, c_raw);
    return {q_map(a.names(), raw), AvoidInfo{c_raw, c_raw, a.evals, false}};
  }
  std::optional<std::pair<Q, double>> shortp;  // prev pushed, short of the margin
  if (q) {
    double c_q = c_prev;
    if (c_q < cfg.margin_m) std::tie(*q, c_q) = a.push(*q, cfg.max_iters);
    if (c_q < cfg.margin_m) {
      shortp = std::make_pair(*q, c_q);
      q.reset();
    }
  }
  double c = 0.0;
  if (!q || !q_prev) {
    auto [qp, cp] = a.push(raw, cfg.max_iters);
    q = qp;
    c = cp;
    if (shortp && q_prev && a.path_frac(*q_prev, *q, floor) < 1.0) {
      if (a.path_frac(*q_prev, shortp->first, floor) == 1.0) {
        q = shortp->first;
        c = shortp->second;
      } else {
        q = *q_prev;
        c = c_prev;
      }
    }
  } else {
    std::vector<Q> reached{*q};
    for (int it = 0; it < cfg.max_iters; ++it) {
      const Q q_was = *q;
      Q step{};
      for (std::size_t t = 0; t < 4; ++t) step[t] = raw[t] - (*q)[t];
      auto [qa, blocked] = a.advance(*q, step);
      q = qa;
      if (blocked) {
        for (std::size_t t = 0; t < 4; ++t) step[t] = raw[t] - (*q)[t];
        q = a.advance(*q, a.slide(step)).first;
      }
      if (*q == q_was) break;
      reached.push_back(*q);
    }
    std::optional<Q> pick;
    for (auto r = reached.rbegin(); r != reached.rend(); ++r)
      if (a.path_frac(*q_prev, *r, floor) == 1.0) {
        pick = *r;
        break;
      }
    q = pick ? *pick : *q_prev;
    c = a.clearance(*q);
  }
  if (!(c >= std::min({c_raw, cfg.margin_m, c_prev}))) {
    q = raw;
    c = c_raw;
  }
  if (report) {
    c_raw = a.reported(raw, c_raw);
    c = a.reported(*q, c);
  }
  return {q_map(a.names(), *q), AvoidInfo{c_raw, c, a.evals, *q != raw}};
}

std::pair<JointMap, std::map<std::string, std::string>> avoid_arms(
    const CollisionModel& model, const JointMap& targets, const JointMap& prev_in,
    const AvoidanceConfig& cfg, const LimitMap& limits) {
  JointMap out = targets;
  std::map<std::string, std::string> stalled;
  if (!all_finite(targets)) return {out, stalled};
  JointMap prev;
  for (const auto& [j, v] : prev_in)
    if (std::isfinite(v)) prev[j] = v;
  JointMap pose = prev;
  for (const auto& [j, v] : targets) pose[j] = v;
  std::vector<std::string> sides;
  for (const char* s : {"right", "left"}) {
    const auto& ik = model.arms.at(s).ik_joints;
    if (std::all_of(ik.begin(), ik.end(), [&](const std::string& j) { return targets.count(j) != 0; }))
      sides.push_back(s);
  }
  std::vector<JointMap> path;
  for (std::size_t n = 0; n < sides.size(); ++n) {
    const std::string& side = sides[n];
    const ArmSpec& other = model.arms.at(side == "right" ? "left" : "right");
    JointMap pose_s = pose;
    if (n == 0)
      for (const std::string& j : other.joints)
        if (const auto it = prev.find(j); it != prev.end()) pose_s[j] = it->second;
    auto [q, info] = track_arm_clear(model, pose_s, side, &prev, cfg, limits, path, false);
    bool kept = true, differs = false;
    for (const auto& [j, v] : q) {
      const auto it = prev.find(j);
      if (it == prev.end() || v != it->second) {
        kept = false;
        break;
      }
    }
    if (kept)
      for (const auto& [j, v] : q) differs = differs || targets.at(j) != prev.at(j);
    if (kept && differs) stalled[side] = info.clearance_in >= cfg.margin_m ? kStallClear : kStallInside;
    for (const auto& [j, v] : q) {
      out[j] = v;
      pose[j] = v;
    }
    if (n == 0) {
      std::vector<std::string> own;
      for (const std::string& j : model.arms.at(side).joints)
        if (prev.count(j)) own.push_back(j);
      JointMap a = pose_s, b = pose_s;
      for (const std::string& j : own) a[j] = prev.at(j);
      for (const auto& [j, v] : q) b[j] = v;
      bool moves = false;
      for (const std::string& j : own) moves = moves || a.at(j) != b.at(j);
      if (moves) {
        const CollisionFrames fa = model.fk(a), fb = model.fk(b);
        const char p = side == "right" ? 'r' : 'l';
        double disp = 0.0;
        for (const auto* ends : {&model.cap_a, &model.cap_b}) {
          double mx = -kInf;
          for (std::size_t c = 0; c < model.cap_side.size(); ++c) {
            if (model.cap_side[c] != p) continue;
            const auto bd = static_cast<std::size_t>(model.cap_body[c]);
            const V3 x1 = vadd(fb.p[bd], mv(fb.R[bd], (*ends)[c]));
            const V3 x0 = vadd(fa.p[bd], mv(fa.R[bd], (*ends)[c]));
            mx = std::max(mx, norm3(vsub(x1, x0)));
          }
          disp = std::max(disp, mx);
        }
        const int k = std::min(kGateMaxSubsteps, std::max(1, static_cast<int>(std::ceil(disp / model.gate_step_m))));
        for (int i = 0; i < k; ++i) {
          JointMap e;
          const double fr = static_cast<double>(i) / static_cast<double>(k);
          for (const std::string& j : own) e[j] = a.at(j) + fr * (b.at(j) - a.at(j));
          path.push_back(std::move(e));
        }
      }
    }
  }
  return {out, stalled};
}

}  // namespace itu

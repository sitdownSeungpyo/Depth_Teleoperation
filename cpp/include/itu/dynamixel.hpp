// Dynamixel helpers — radian↔unit conversion + servo identity. Mirrors the pure
// parts of publisher/dynamixel_publisher.py. The SDK-driven DynamixelPublisher
// (hardware) is gated behind ITU_BUILD_DYNAMIXEL and added later.
#pragma once

#include "itu/pyround.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace itu {

inline constexpr int kDxlResolution = 4096;  // units per revolution
inline constexpr int kDxlCenter = 2048;      // unit at angle 0

// Convert a radian angle to a DXL position unit, clamped to [0, 4095].
// Non-finite input throws std::invalid_argument (Python: int(round(nan)) raises
// ValueError, inf raises OverflowError). The clamp happens in double before the
// cast so huge finite angles cannot overflow int.
inline int angle_rad_to_dxl_unit(double angle_rad) {
  constexpr double kTwoPi = 2.0 * 3.14159265358979323846;
  const double unit = detail::py_round(kDxlCenter + angle_rad * kDxlResolution / kTwoPi);
  if (!std::isfinite(unit))
    throw std::invalid_argument("angle_rad_to_dxl_unit: non-finite angle");
  const double clamped = std::fmin(std::fmax(unit, 0.0), static_cast<double>(kDxlResolution - 1));
  return static_cast<int>(clamped);
}

struct ServoSpec {
  int id;
  std::string model;  // "MX-64", "MX-28", "XL430"
};

// Model joint angle -> servo angle (publisher/dynamixel_publisher.py
// JointDirection): servo = sign * clamp(model, min_rad, max_rad) + zero_offset_rad,
// applied after the safety layer and before angle_rad_to_dxl_unit; to_model is
// the inverse for Present Position feedback. Placeholder (identity) values are
// NOT bench-validated.
// C++ port status (hw-safety F-C): there is NO C++ Dynamixel SDK driver yet —
// JointDirection is exercised by tests only. The C++ app's UDP publisher sends
// MODEL-convention joint values (robot model zero / signs, radians): the
// receiver (robot-side driver) must apply this direction table, and the
// Python DynamixelPublisher's startup rules (refuse teleop unless the table is
// validated, servo-range / mechanical-limit checks, goal := present position
// before torque enable, faults on torque / write failures) are its reference.
struct JointDirection {
  double sign = 1.0;
  double zero_offset_rad = 0.0;
  // 3.14, not pi: +pi maps to unit 4096, one past the servo range (Python default).
  double min_rad = -3.14;
  double max_rad = 3.14;

  void validate() const {
    if (!(sign == 1.0 || sign == -1.0))
      throw std::invalid_argument("JointDirection.sign must be +1 or -1");
    if (!(std::isfinite(zero_offset_rad) && std::isfinite(min_rad) && std::isfinite(max_rad) &&
          min_rad <= max_rad))
      throw std::invalid_argument("invalid JointDirection");
  }
  double to_servo(double model_rad) const {
    return sign * std::fmin(std::fmax(model_rad, min_rad), max_rad) + zero_offset_rad;
  }
  double to_model(double servo_rad) const { return sign * (servo_rad - zero_offset_rad); }
};

}  // namespace itu

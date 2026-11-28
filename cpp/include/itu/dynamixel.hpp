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

}  // namespace itu

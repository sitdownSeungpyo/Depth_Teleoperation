// Python-compatible rounding, shared by modules that port `round(x)` calls.
#pragma once

#include <cmath>

namespace itu::detail {

// Python's round() is banker's rounding (round half to even); replicate it so
// conversions match the reference at exact .5 ties. Non-finite input yields a
// non-finite result (NaN); callers that cast to an integer must reject it first
// (Python raises ValueError/OverflowError there).
// The result carries the sign of x (so py_round(-0.5) == -0.0, as Python's
// round(-0.5, 0) gives).
inline double py_round(double x) {
  const double f = std::floor(x);
  const double diff = x - f;
  double r;
  if (diff < 0.5) r = f;
  else if (diff > 0.5) r = f + 1.0;
  else r = (std::fmod(f, 2.0) == 0.0) ? f : f + 1.0;  // tie -> even
  return std::copysign(r, x);
}

}  // namespace itu::detail

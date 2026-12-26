/// @file
/// The closest points of two moving line segments.
#ifndef AXODE_CONTROL_SRC_CLOSEST_POINTS_H_
#define AXODE_CONTROL_SRC_CLOSEST_POINTS_H_

#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/types.h>
#include <overdot/number.h>

#include <Eigen/Core>

namespace axode::internal {

/// One point on each of two line segments.
template <int kOrder>
struct ClosestPoints {
  Eigen::Vector3<NumberWith<kOrder>> a;
  Eigen::Vector3<NumberWith<kOrder>> b;
  /// Whether the segments are not parallel and neither of the points is an end. The line between
  /// the points is then normal to both segments.
  bool are_inner = false;
};

/// The closest points of the segments `a + s u` and `b + t w`, where `s` and `t` go from 0 to 1.
/// The segments may have zero length. If they are parallel, the points are in the middle of the
/// common range.
///
/// The points slide along the segments when these move, and their derivatives include that. They
/// are correct as long as the points stay inside of the segments or at the same ends.
template <int kOrder>
[[nodiscard]] ClosestPoints<kOrder> FindClosestPoints(const Eigen::Vector3<NumberWith<kOrder>>& a,
                                                      const Eigen::Vector3<NumberWith<kOrder>>& u,
                                                      const Eigen::Vector3<NumberWith<kOrder>>& b,
                                                      const Eigen::Vector3<NumberWith<kOrder>>& w) {
  using Real = NumberWith<kOrder>;
  const Real uu = u.squaredNorm();
  const Real uw = u.dot(w);
  const Real ww = w.squaredNorm();
  const Real ur = u.dot(b - a);
  const Real wr = w.dot(b - a);
  // An end is a constant parameter
  const auto clamp = [](const Real& x) {
    return x <= 0.0 ? Real(0.0) : (x >= 1.0 ? Real(1.0) : x);
  };
  // The point next to a given one on the other segment
  const auto best_s = [&](const Real& t) { return clamp((ur + t * uw) / uu); };
  const auto best_t = [&](const Real& s) { return clamp((s * uw - wr) / ww); };
  const auto is_inner = [](const Real& x) {
    return 0.0 < CoefficientOf(x, 0) && CoefficientOf(x, 0) < 1.0;
  };

  Real s(0.0);
  Real t(0.0);
  const Real determinant = uu * ww - uw * uw;
  const bool are_parallel = determinant <= 1e-12 * (uu * ww);  // squared sine of the angle
  if (uu > 0.0) {
    s = are_parallel ? 0.5 * (best_s(0.0) + best_s(1.0)) : clamp((ur * ww - uw * wr) / determinant);
  }
  if (ww > 0.0) t = best_t(s);
  if (uu > 0.0 && !is_inner(t)) s = best_s(t);
  return {a + s * u, b + t * w, !are_parallel && is_inner(s) && is_inner(t)};
}

}  // namespace axode::internal

#endif  // AXODE_CONTROL_SRC_CLOSEST_POINTS_H_

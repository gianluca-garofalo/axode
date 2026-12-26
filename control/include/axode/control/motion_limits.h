/// @file
/// Limits of the positions and velocities of joints as constraints on the velocity.
#ifndef AXODE_CONTROL_MOTION_LIMITS_H_
#define AXODE_CONTROL_MOTION_LIMITS_H_

#include <axode/control/internal/arguments.h>
#include <axode/control/linear_constraints.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <overdot/functions.h>

#include <Eigen/Core>

#include <cmath>

namespace axode {

/// Keeps joints within the limits of their positions `q` and of their velocities `v = q̇`. For the
/// rate `a > 0`, the constraints are
///
///     a (lower - q)  <=  v  <=  a (upper - q),   -velocity_limits  <=  v  <=  velocity_limits
///
/// A joint approaches a limit at most exponentially with this rate and never passes it. In a
/// control loop, this needs a time step of at most `1 / a`. A joint that is out of its range moves
/// back, but not faster than permitted. So there always is a velocity that satisfies these
/// constraints.
///
/// The joint may have to brake with `a * velocity_limits`. If the motors are not able to do that,
/// choose a smaller rate.
///
/// @code
/// axode::LinearConstraints constraints(nv, nv);
/// // In every cycle
/// constraints.Clear();
/// LimitMotion(q, limits.lower, limits.upper, limits.velocity, 10.0, constraints);
/// @endcode
///
/// Limits that do not exist are `-kUnbounded` or `kUnbounded`. There is no row for a joint without
/// any limit. Without limits of its position, a joint may have the position NaN, because the
/// velocities of a ball joint, for example, do not belong to any coordinate. For limits of other
/// variables, such as torques, see `LimitVariables`.
template <typename Positions, typename Lower, typename Upper, typename Velocities, int kOrder>
void LimitMotion(const Eigen::MatrixBase<Positions>& positions,
                 const Eigen::MatrixBase<Lower>& lower, const Eigen::MatrixBase<Upper>& upper,
                 const Eigen::MatrixBase<Velocities>& velocity_limits, double rate,
                 LinearConstraints<kOrder>& constraints) {
  const Eigen::Index size = constraints.num_variables();
  internal::RequireSize(positions, size, "LimitMotion: the vector of positions");
  internal::RequireSize(lower, size, "LimitMotion: the vector of lower limits");
  internal::RequireSize(upper, size, "LimitMotion: the vector of upper limits");
  internal::RequireSize(velocity_limits, size, "LimitMotion: the vector of velocity limits");
  internal::Require(rate > 0.0, "LimitMotion: the rate has to be positive");
  const auto& evaluated_positions = internal::Evaluate(positions);
  const auto& q = internal::WithOrder<kOrder>(evaluated_positions);
  for (Eigen::Index i = 0; i < size; ++i) {
    using std::isfinite;
    const double from = lower[i];
    const double to = upper[i];
    const double fastest = velocity_limits[i];
    internal::Require(from <= to && from < kUnbounded && to > -kUnbounded,
                      "LimitMotion: a lower limit is above the upper one, or one of them is NaN");
    internal::Require(fastest >= 0.0, "LimitMotion: a velocity limit is negative or NaN");
    const bool has_position_limit = isfinite(from) || isfinite(to);
    if (!has_position_limit && std::isinf(fastest)) continue;
    const NumberWith<kOrder> position = q[i];
    internal::Require(isfinite(position) || !has_position_limit,
                      "LimitMotion: a joint with a limit has no position");
    ConstraintRows<kOrder> row = constraints.Append(1);
    row.matrix(0, i) = 1.0;
    row.lower[0] = -fastest;
    row.upper[0] = fastest;
    const auto clamp = [&](const NumberWith<kOrder>& velocity) {
      if (velocity >= fastest) return NumberWith<kOrder>(fastest);
      if (velocity <= -fastest) return NumberWith<kOrder>(-fastest);
      return velocity;
    };
    if (isfinite(from)) row.lower[0] = clamp(rate * (from - position));
    if (isfinite(to)) row.upper[0] = clamp(rate * (to - position));
  }
}

}  // namespace axode

#endif  // AXODE_CONTROL_MOTION_LIMITS_H_

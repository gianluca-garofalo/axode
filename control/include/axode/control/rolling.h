/// @file
/// Constraints for wheels and balls that roll on a plane without slipping.
///
/// They have three rows: the material point that touches the plane is at rest. The body touches the
/// plane with another material point at every instant, and the derivatives of the constraints take
/// this into account.
///
/// The matrix of the constraints can be used as the Jacobian of `ConstrainedMotion`:
///
/// @code
/// axode::LinearConstraints<1> rolling(3, nv);
/// axode::ConstrainedMotion motion(3, nv);
/// // In every cycle
/// rolling.Clear();
/// Check(RollWheel(wheel, axis, radius, rolling));
/// motion.Update(equation, v, torques, rolling.matrix());
/// @endcode
///
/// The motions that remain possible are the columns of `overdot::NullSpaceBasis(rolling.matrix())`.
#ifndef AXODE_CONTROL_ROLLING_H_
#define AXODE_CONTROL_ROLLING_H_

#include <axode/control/linear_constraints.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace axode {

/// Adds the constraint on the velocity of a system with a thin wheel that rolls on a plane, upright
/// or inclined. This fails if the wheel lies flat on the plane, and no row is added then.
///
/// The frame is in the center of the wheel, and its frame of reference is fixed to the plane.
/// `axis` is the axis of the wheel along the axes of its frame, and `normal` is that of the plane
/// along the axes of the reference. Both may have any length.
template <int kMore, int kOrder>
Status RollWheel(const MovingFrame<kMore>& center_frame, const Eigen::Vector3d& axis, double radius,
                 const Eigen::Vector3d& normal, LinearConstraints<kOrder>& constraints);

/// The same for a horizontal plane, whose normal is the z-axis of the frame of reference.
template <int kMore, int kOrder>
Status RollWheel(const MovingFrame<kMore>& center_frame, const Eigen::Vector3d& axis, double radius,
                 LinearConstraints<kOrder>& constraints) {
  return RollWheel(center_frame, axis, radius, Eigen::Vector3d::UnitZ(), constraints);
}

/// Adds the constraint on the velocity of a system with a ball that rolls on a plane. The arguments
/// are those of `RollWheel`.
template <int kMore, int kOrder>
void RollBall(const MovingFrame<kMore>& center_frame, double radius, const Eigen::Vector3d& normal,
              LinearConstraints<kOrder>& constraints);

/// The same for a horizontal plane.
template <int kMore, int kOrder>
void RollBall(const MovingFrame<kMore>& center_frame, double radius,
              LinearConstraints<kOrder>& constraints) {
  RollBall(center_frame, radius, Eigen::Vector3d::UnitZ(), constraints);
}

// ---------------------------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------------------------

namespace internal {

/// Writes the vector from the center of a wheel to the point of contact, along the axes of the
/// frame of reference.
template <int kOrder>
Status PointOfContact(const Eigen::Matrix3<NumberWith<kOrder>>& rotation,
                      const Eigen::Vector3d& axis, double radius, const Eigen::Vector3d& normal,
                      Eigen::Vector3<NumberWith<kOrder>>& arm);

/// Adds the constraint that a point of a body is at rest. The vector `arm` leads from the origin of
/// the frame to this point, along the axes of the frame of reference.
template <int kMore, int kOrder>
void KeepPointAtRest(const MovingFrame<kMore>& frame, const Eigen::Vector3<NumberWith<kOrder>>& arm,
                     LinearConstraints<kOrder>& constraints) {
  ConstraintRows<kOrder> rows = constraints.Append(3);
  for (Eigen::Index j = 0; j < frame.jacobian.cols(); ++j) {
    const Eigen::Vector3<NumberWith<kOrder>> angular_velocity =
        WithOrder<kOrder>(frame.jacobian.col(j).template tail<3>());
    rows.matrix.col(j) =
        WithOrder<kOrder>(frame.jacobian.col(j).template head<3>()) + angular_velocity.cross(arm);
  }
  rows.lower.setZero();
  rows.upper.setZero();
}

}  // namespace internal

template <int kMore, int kOrder>
Status RollWheel(const MovingFrame<kMore>& center_frame, const Eigen::Vector3d& axis, double radius,
                 const Eigen::Vector3d& normal, LinearConstraints<kOrder>& constraints) {
  internal::RequireSize(center_frame.jacobian, 6, constraints.num_variables(),
                        "RollWheel: the Jacobian of the frame");
  Eigen::Vector3<NumberWith<kOrder>> arm;
  const Status status = internal::PointOfContact<kOrder>(
      internal::WithOrder<kOrder>(center_frame.pose.linear()), axis, radius, normal, arm);
  if (status.ok()) internal::KeepPointAtRest(center_frame, arm, constraints);
  return status;
}

template <int kMore, int kOrder>
void RollBall(const MovingFrame<kMore>& center_frame, double radius, const Eigen::Vector3d& normal,
              LinearConstraints<kOrder>& constraints) {
  internal::RequireSize(center_frame.jacobian, 6, constraints.num_variables(),
                        "RollBall: the Jacobian of the frame");
  internal::Require(normal.norm() > 0.0 && radius > 0.0,
                    "RollBall: the normal or the radius is zero");
  const Eigen::Vector3d arm = -radius * normal.normalized();
  internal::KeepPointAtRest<kMore, kOrder>(center_frame, arm.cast<NumberWith<kOrder>>(),
                                           constraints);
}

}  // namespace axode

#endif  // AXODE_CONTROL_ROLLING_H_

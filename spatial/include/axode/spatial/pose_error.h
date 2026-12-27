/// @file
/// How far a rotation or a pose is from another one.
///
/// These are the errors that tracking controllers feed back. In contrast to the `Log` of a pose,
/// they are gradients of an energy. A stiffness times such an error acts like a spring if it is the
/// same for all directions of the position and for all axes of the rotation.
#ifndef AXODE_SPATIAL_POSE_ERROR_H_
#define AXODE_SPATIAL_POSE_ERROR_H_

#include <axode/spatial/internal/scalar.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace axode {

/// Deviation of a rotation from the identity: `2 sin(θ/2) a` for the angle `θ` and the axis `a`.
///
/// This is twice the vector part of the unit quaternion, and for small angles, it is the rotation
/// vector `θ a`. Its length grows up to half a turn. There, it changes its direction, because it
/// always belongs to the shorter way.
///
/// For the rotation `Rdᵀ R` of a frame with respect to a desired one, it is the gradient of
/// `4 (1 - cos(θ/2))`.
template <typename Derived>
[[nodiscard]] Eigen::Vector3<typename Derived::Scalar> RotationError(
    const Eigen::MatrixBase<Derived>& rotation) {
  EIGEN_STATIC_ASSERT_MATRIX_SPECIFIC_SIZE(Derived, 3, 3);
  using Constant = internal::Literal<typename Derived::Scalar>;
  const Eigen::Quaternion<typename Derived::Scalar> q(rotation);
  // The opposite quaternion stands for the same rotation
  return q.vec() * (q.w() < Constant(0) ? Constant(-2) : Constant(2));
}

/// Deviation of a pose from the identity: `[Rᵀ p; RotationError(R)]` for the position `p` and the
/// rotation `R`.
///
/// For the pose `Hd⁻¹ H` of a frame with respect to a desired one, both parts are given along the
/// axes of the frame itself. The error changes with the `BodyTwist` of this pose, and it is the
/// gradient of `½ |p|² + 4 (1 - cos(θ/2))`. A control law of your own needs the Jacobian along the
/// same axes, `BodyJacobian`. With another one, the frame can turn away from its goal.
template <typename Scalar>
[[nodiscard]] Vector6<Scalar> PoseError(const Pose<Scalar>& pose) {
  Vector6<Scalar> error;
  error.template head<3>() = pose.linear().transpose() * pose.translation();
  error.template tail<3>() = RotationError(pose.linear());
  return error;
}

}  // namespace axode

#endif  // AXODE_SPATIAL_POSE_ERROR_H_

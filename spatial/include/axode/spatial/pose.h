/// @file
/// Poses, and how they change the coordinates of twists and wrenches.
#ifndef AXODE_SPATIAL_POSE_H_
#define AXODE_SPATIAL_POSE_H_

#include <axode/spatial/internal/scalar.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace axode {

/// Pose of a frame `b` with respect to a frame `a`.
///
/// It maps the coordinates of points in `b` to those in `a`. With the name `H_ab` for such a pose,
/// consecutive poses are combined to `H_ac = H_ab * H_bc`. This is the type of Eigen for rigid
/// transformations with all of its operations, and `Pose<double>` is `Eigen::Isometry3d`:
///
/// @code
/// const Eigen::Translation3d shift(0, 0, 1);
/// const Eigen::AngleAxisd turn(0.3, Eigen::Vector3d::UnitX());
/// const Pose<double> pose = shift * turn;
/// @endcode
///
/// Like a matrix of Eigen, it is not initialized by default. Start from `Pose<double>::Identity()`.
///
/// Its entries are not checked. If a rotation matrix has lost digits, in a file or in a long
/// product in single precision, `Eigen::Quaterniond(matrix).normalized()` is a rotation again.
template <typename Scalar>
using Pose = Eigen::Transform<Scalar, 3, Eigen::Isometry>;

/// The product `H_ac = H_ab * H_bc`. In contrast to the operator, it accepts poses with different
/// types of numbers.
template <typename A, typename B>
[[nodiscard]] auto Compose(const Pose<A>& ab, const Pose<B>& bc) {
  Pose<internal::ProductScalar<Pose<A>, Pose<B>>> ac;
  ac.setIdentity();
  ac.linear() = ab.linear() * bc.linear();
  ac.translation() = ab.linear() * bc.translation() + ab.translation();
  return ac;
}

/// The point `H_ab * p`, whose coordinates in `b` are `p`. In contrast to the operator, it accepts
/// different types of numbers for the pose and the point.
///
/// For a direction or a velocity, which has no place, use `pose.linear() * v` instead.
template <typename Scalar, typename Derived>
[[nodiscard]] auto MapPoint(const Pose<Scalar>& pose, const Eigen::MatrixBase<Derived>& point) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 3);
  return (pose.linear() * point + pose.translation()).eval();
}

/// Twist in the coordinates of `a` from the one in the coordinates of `b`, for the pose `H_ab`.
///
/// Use `pose.inverse()` for the opposite direction, here and in the following functions.
template <typename Scalar, typename Derived>
[[nodiscard]] auto MapTwist(const Pose<Scalar>& pose, const Eigen::MatrixBase<Derived>& twist) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 6);
  const auto& x = twist.eval();
  Vector6<internal::ProductScalar<Pose<Scalar>, Derived>> result;
  result.template tail<3>() = pose.linear() * x.template tail<3>();
  result.template head<3>() = pose.translation().cross(result.template tail<3>());
  result.template head<3>() += pose.linear() * x.template head<3>();
  return result;
}

/// Wrench in the coordinates of `a` from the one in the coordinates of `b`, for the pose `H_ab`.
///
/// This does not change the power: `MapWrench(H, W).dot(MapTwist(H, V)) == W.dot(V)`.
template <typename Scalar, typename Derived>
[[nodiscard]] auto MapWrench(const Pose<Scalar>& pose, const Eigen::MatrixBase<Derived>& wrench) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 6);
  const auto& x = wrench.eval();
  Vector6<internal::ProductScalar<Pose<Scalar>, Derived>> result;
  result.template head<3>() = pose.linear() * x.template head<3>();
  result.template tail<3>() = pose.translation().cross(result.template head<3>());
  result.template tail<3>() += pose.linear() * x.template tail<3>();
  return result;
}

/// The matrix of `MapTwist`: `Adjoint(H) * V == MapTwist(H, V)`. The one of `MapWrench` is
/// `Adjoint(H.inverse()).transpose()`.
///
/// If the twist is uncertain, its covariance `C` in `b` becomes `A * C * A.transpose()` in `a`, for
/// `A = Adjoint(H)`.
template <typename Scalar>
[[nodiscard]] Matrix6<Scalar> Adjoint(const Pose<Scalar>& pose) {
  Matrix6<Scalar> m;
  m.template topLeftCorner<3, 3>() = pose.linear();
  m.template topRightCorner<3, 3>() = Skew(pose.translation()) * pose.linear();
  m.template bottomLeftCorner<3, 3>().setZero();
  m.template bottomRightCorner<3, 3>() = pose.linear();
  return m;
}

}  // namespace axode

#endif  // AXODE_SPATIAL_POSE_H_

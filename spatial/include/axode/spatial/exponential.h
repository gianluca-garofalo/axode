/// @file
/// The exponential map, which turns vectors into rotations and poses, and its inverse.
///
/// For numbers that carry derivatives, the derivatives are correct to machine precision as well.
/// `Eigen::AngleAxis` stands for the same rotations, but has no derivative at the identity, where
/// its axis is arbitrary.
#ifndef AXODE_SPATIAL_EXPONENTIAL_H_
#define AXODE_SPATIAL_EXPONENTIAL_H_

#include <axode/spatial/internal/exponential_coefficients.h>
#include <axode/spatial/internal/scalar.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace axode {

namespace internal {

/// Formula of Rodrigues for the rotation vector `phi`.
template <typename Scalar>
[[nodiscard]] Eigen::Matrix3<Scalar> RotationMatrix(const Eigen::Vector3<Scalar>& phi,
                                                    const ExponentialCoefficients<Scalar>& k) {
  const Eigen::Vector3<Scalar> scaled = phi * k.b;
  Eigen::Matrix3<Scalar> rotation = Skew(phi * k.a) + scaled * phi.transpose();
  rotation.diagonal().array() += Literal<Scalar>(1) - scaled.dot(phi);
  return rotation;
}

}  // namespace internal

/// Rotation matrix of a rotation vector: it points along the axis, and its length is the angle.
///
/// A frame with the orientation `R` that turns with the constant angular velocity `ω` has the
/// orientation `Exp(dt * ω) * R` after the time `dt`. If `ω` is given along the axes of the frame
/// itself, as a gyroscope measures it, this is `R * Exp(dt * ω)`.
template <typename Derived>
  requires(Derived::SizeAtCompileTime == 3)
[[nodiscard]] Eigen::Matrix3<typename Derived::Scalar> Exp(
    const Eigen::MatrixBase<Derived>& rotation_vector) {
  using Scalar = typename Derived::Scalar;
  const Eigen::Vector3<Scalar> phi = rotation_vector;
  return internal::RotationMatrix(phi, internal::ExponentialCoefficients<Scalar>(phi.dot(phi)));
}

/// Rotation vector of a rotation matrix, with an angle between zero and half a turn.
///
/// The constant angular velocity that leads from the orientation `R1` to `R2` within the time `dt`
/// is `Log(R2 * R1.transpose()) / dt`, and `Log(R1.transpose() * R2) / dt` along the axes of the
/// frame itself.
///
/// The matrix is not checked. One with a scale or with the determinant -1, which describes a
/// left-handed frame, is no rotation.
template <typename Derived>
  requires(Derived::SizeAtCompileTime == 9)
[[nodiscard]] Eigen::Vector3<typename Derived::Scalar> Log(
    const Eigen::MatrixBase<Derived>& rotation) {
  using Scalar = typename Derived::Scalar;
  // The quaternion is well conditioned for all angles, unlike the trace near zero or R - Rᵀ near
  // half a turn. Its opposite stands for the same rotation.
  Eigen::Quaternion<Scalar> q(rotation);
  if (q.w() < internal::Literal<Scalar>(0)) q.coeffs() = -q.coeffs();
  return q.vec() * internal::AngleOverSine(q.w());
}

/// Pose that is reached from the identity by moving with the constant twist `[v; ω]` for one unit
/// of time.
///
/// A frame with the pose `H` that moves with the constant twist `V` along its own axes has the pose
/// `H * Exp(dt * V)` after the time `dt`. If it turns by the rotation vector `φ` about an axis
/// through the point `p`, both given along the axes of the frame of reference, it has the pose
/// `Exp([p × φ; φ]) * H`.
template <typename Derived>
  requires(Derived::SizeAtCompileTime == 6)
[[nodiscard]] Pose<typename Derived::Scalar> Exp(const Eigen::MatrixBase<Derived>& twist) {
  using Scalar = typename Derived::Scalar;
  const Vector6<Scalar> xi = twist;
  const Eigen::Vector3<Scalar> v = xi.template head<3>();
  const Eigen::Vector3<Scalar> phi = xi.template tail<3>();
  const internal::ExponentialCoefficients<Scalar> k(phi.dot(phi));
  const Eigen::Vector3<Scalar> phi_v = phi.cross(v);
  Pose<Scalar> pose;
  pose.setIdentity();
  pose.linear() = internal::RotationMatrix(phi, k);
  pose.translation() = v + phi_v * k.b + phi.cross(phi_v) * k.c;
  return pose;
}

/// Twist that reaches the pose from the identity in one unit of time, with an angle between zero
/// and half a turn.
///
/// The constant twist along the axes of the moving frame that leads from the pose `H1` to `H2`
/// within the time `dt` is `Log(H1.inverse() * H2) / dt`.
template <typename Scalar>
[[nodiscard]] Vector6<Scalar> Log(const Pose<Scalar>& pose) {
  const Eigen::Vector3<Scalar> phi = Log(pose.linear());
  const Eigen::Vector3<Scalar> p = pose.translation();
  const Eigen::Vector3<Scalar> phi_p = phi.cross(p);
  const internal::ExponentialCoefficients<Scalar> k(phi.dot(phi));
  Vector6<Scalar> twist;
  twist.template head<3>() =
      p - phi_p / internal::Literal<Scalar>(2) + phi.cross(phi_p) * k.InverseCoefficient();
  twist.template tail<3>() = phi;
  return twist;
}

}  // namespace axode

#endif  // AXODE_SPATIAL_EXPONENTIAL_H_

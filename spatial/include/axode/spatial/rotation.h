/// @file
/// Rates of change of rotations.
///
/// Eigen converts between rotation matrices, unit quaternions, axes with angles and Euler angles.
/// This file relates their rates of change to the angular velocity `ω`, which is given along the
/// axes of the frame of reference. Along the axes of the moving frame it is `Rᵀ ω`. The rate of
/// change of the rotation vector `Log(R)` is a different one, unless the axis stays the same.
#ifndef AXODE_SPATIAL_ROTATION_H_
#define AXODE_SPATIAL_ROTATION_H_

#include <axode/spatial/internal/require.h>
#include <axode/spatial/internal/scalar.h>
#include <axode/spatial/twist.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <initializer_list>
#include <type_traits>

namespace axode {

/// Angular velocity of a rotation matrix with the given rate of change. Conversely, the rate is
/// `Skew(ω) * R`.
template <typename Rotation, typename Rate>
[[nodiscard]] auto AngularVelocity(const Eigen::MatrixBase<Rotation>& rotation,
                                   const Eigen::MatrixBase<Rate>& rate) {
  EIGEN_STATIC_ASSERT_MATRIX_SPECIFIC_SIZE(Rotation, 3, 3);
  EIGEN_STATIC_ASSERT_MATRIX_SPECIFIC_SIZE(Rate, 3, 3);
  return Unskew(rate * rotation.transpose());
}

/// Angular velocity of a unit quaternion with the given rate of change.
template <typename Scalar>
[[nodiscard]] Eigen::Vector3<Scalar> AngularVelocity(const Eigen::Quaternion<Scalar>& q,
                                                     const Eigen::Quaternion<Scalar>& rate) {
  return internal::Literal<Scalar>(2) * (rate * q.conjugate()).vec();
}

/// Rate of change of a unit quaternion with the given angular velocity.
///
/// To integrate an angular velocity in small steps, use `Exp(dt * ω) * R`. A quaternion to which
/// `dt` times this rate is added again and again becomes longer.
template <typename Scalar>
[[nodiscard]] Eigen::Quaternion<Scalar> QuaternionRate(
    const Eigen::Quaternion<Scalar>& q,
    const std::type_identity_t<Eigen::Vector3<Scalar>>& angular_velocity) {
  Eigen::Quaternion<Scalar> half_velocity;
  half_velocity.w() = Scalar(0);
  half_velocity.vec() = angular_velocity / internal::Literal<Scalar>(2);
  return half_velocity * q;
}

/// Matrix `T` that turns the rates of Euler angles into the angular velocity, `ω = T(φ) φ̇`.
///
/// As for the Euler angles of Eigen, the rotation is the product of three rotations about the axes
/// `a0`, `a1` and `a2`, where 0 stands for x, 1 for y and 2 for z:
///
/// @code
/// const Eigen::Matrix3d rotation(AngleAxisd(angles[0], Vector3d::Unit(a0)) *
///                                AngleAxisd(angles[1], Vector3d::Unit(a1)) *
///                                AngleAxisd(angles[2], Vector3d::Unit(a2)));
/// @endcode
///
/// The matrix is singular if the first and the third axis coincide, which is known as gimbal lock.
/// Throws `std::invalid_argument` if an axis is not 0, 1 or 2.
template <typename Derived>
[[nodiscard]] Eigen::Matrix3<typename Derived::Scalar> EulerRateMatrix(
    const Eigen::MatrixBase<Derived>& angles, int a0, int a1, int a2) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 3);
  using Scalar = typename Derived::Scalar;
  using Vector = Eigen::Vector3<Scalar>;
  for (const int axis : {a0, a1, a2}) {
    internal::Require(0 <= axis && axis <= 2, "EulerRateMatrix: an axis is not 0, 1 or 2");
  }
  // Every rate is an angular velocity about its axis, which the rotations before it have turned
  const Eigen::AngleAxis<Scalar> first(angles[0], Vector::Unit(a0));
  const Eigen::AngleAxis<Scalar> second(angles[1], Vector::Unit(a1));
  Eigen::Matrix3<Scalar> t;
  t.col(0) = Vector::Unit(a0);
  t.col(1) = first * Vector::Unit(a1);
  t.col(2) = first * (second * Vector::Unit(a2));
  return t;
}

/// Unit quaternion of the modified Rodrigues parameters `ψ = tan(θ/4) axis`.
template <typename Derived>
[[nodiscard]] Eigen::Quaternion<typename Derived::Scalar> QuaternionFromMrp(
    const Eigen::MatrixBase<Derived>& psi) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 3);
  using Scalar = typename Derived::Scalar;
  using Constant = internal::Literal<Scalar>;
  const Eigen::Vector3<Scalar> x = psi;
  const Scalar scale = Constant(2) / (Constant(1) + x.dot(x));
  Eigen::Quaternion<Scalar> q;
  q.w() = scale - Constant(1);
  q.vec() = x * scale;
  return q;
}

/// Modified Rodrigues parameters of a unit quaternion, with a length of at most one.
template <typename Scalar>
[[nodiscard]] Eigen::Vector3<Scalar> MrpFromQuaternion(const Eigen::Quaternion<Scalar>& q) {
  using Constant = internal::Literal<Scalar>;
  // The opposite quaternion stands for the same rotation
  if (q.w() < Constant(0)) return q.vec() / (q.w() - Constant(1));
  return q.vec() / (q.w() + Constant(1));
}

}  // namespace axode

#endif  // AXODE_SPATIAL_ROTATION_H_

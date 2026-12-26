/// @file
/// Algebra of twists `[v; ω]` and wrenches `[f; n]`: the linear part comes first, the angular part
/// last.
#ifndef AXODE_SPATIAL_TWIST_H_
#define AXODE_SPATIAL_TWIST_H_

#include <axode/spatial/internal/scalar.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>  // cross products

namespace axode {

/// Skew-symmetric matrix of a vector: `Skew(a) * b == a × b`.
template <typename Derived>
[[nodiscard]] Eigen::Matrix3<typename Derived::Scalar> Skew(const Eigen::MatrixBase<Derived>& v) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 3);
  using Scalar = typename Derived::Scalar;
  const auto& x = v.eval();
  Eigen::Matrix3<Scalar> m;
  m << Scalar(0), -x[2], x[1],  //
      x[2], Scalar(0), -x[0],   //
      -x[1], x[0], Scalar(0);
  return m;
}

/// Vector of the skew-symmetric part of a matrix; the inverse of `Skew`.
template <typename Derived>
[[nodiscard]] Eigen::Vector3<typename Derived::Scalar> Unskew(const Eigen::MatrixBase<Derived>& m) {
  EIGEN_STATIC_ASSERT_MATRIX_SPECIFIC_SIZE(Derived, 3, 3);
  using Scalar = typename Derived::Scalar;
  const auto& x = m.eval();
  return Eigen::Vector3<Scalar>(x(2, 1) - x(1, 2), x(0, 2) - x(2, 0), x(1, 0) - x(0, 1)) /
         internal::Literal<Scalar>(2);
}

/// Matrix `[Skew(ω), v; 0, 0]` of a twist. A pose `H` that moves with the twist `V` along its own
/// axes changes at the rate `H * Hat(V)`.
template <typename Derived>
[[nodiscard]] Eigen::Matrix4<typename Derived::Scalar> Hat(
    const Eigen::MatrixBase<Derived>& twist) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 6);
  const auto& x = twist.eval();
  Eigen::Matrix4<typename Derived::Scalar> m;
  m.setZero();
  m.template topLeftCorner<3, 3>() = Skew(x.template tail<3>());
  m.template topRightCorner<3, 1>() = x.template head<3>();
  return m;
}

/// Twist of a matrix `[Skew(ω), v; 0, 0]`; the inverse of `Hat`.
template <typename Derived>
[[nodiscard]] Vector6<typename Derived::Scalar> Vee(const Eigen::MatrixBase<Derived>& m) {
  EIGEN_STATIC_ASSERT_MATRIX_SPECIFIC_SIZE(Derived, 4, 4);
  const auto& x = m.eval();
  Vector6<typename Derived::Scalar> twist;
  twist.template head<3>() = x.template topRightCorner<3, 1>();
  twist.template tail<3>() = Unskew(x.template topLeftCorner<3, 3>());
  return twist;
}

/// Lie bracket of two twists. If `y` is fixed to a body that moves with the twist `x`, it changes
/// at this rate.
template <typename X, typename Y>
[[nodiscard]] auto CrossMotion(const Eigen::MatrixBase<X>& x, const Eigen::MatrixBase<Y>& y) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(X, 6);
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Y, 6);
  const auto& a = x.eval();
  const auto& b = y.eval();
  const auto v = a.template head<3>();
  const auto w = a.template tail<3>();
  Vector6<internal::ProductScalar<X, Y>> z;
  z.template head<3>() = w.cross(b.template head<3>()) + v.cross(b.template tail<3>());
  z.template tail<3>() = w.cross(b.template tail<3>());
  return z;
}

/// The same for a wrench or a momentum `p`: if it is fixed to a body that moves with the twist `x`,
/// it changes at this rate.
///
/// It is dual to `CrossMotion`: `CrossForce(x, p).dot(y) == -p.dot(CrossMotion(x, y))`.
template <typename X, typename P>
[[nodiscard]] auto CrossForce(const Eigen::MatrixBase<X>& x, const Eigen::MatrixBase<P>& p) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(X, 6);
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(P, 6);
  const auto& a = x.eval();
  const auto& b = p.eval();
  const auto v = a.template head<3>();
  const auto w = a.template tail<3>();
  Vector6<internal::ProductScalar<X, P>> z;
  z.template head<3>() = w.cross(b.template head<3>());
  z.template tail<3>() = v.cross(b.template head<3>()) + w.cross(b.template tail<3>());
  return z;
}

/// The matrix of the Lie bracket: `CrossMotionMatrix(x) * y == CrossMotion(x, y)`.
template <typename Derived>
[[nodiscard]] Matrix6<typename Derived::Scalar> CrossMotionMatrix(
    const Eigen::MatrixBase<Derived>& x) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 6);
  const auto& a = x.eval();
  Matrix6<typename Derived::Scalar> m;
  m.template topLeftCorner<3, 3>() = Skew(a.template tail<3>());
  m.template topRightCorner<3, 3>() = Skew(a.template head<3>());
  m.template bottomLeftCorner<3, 3>().setZero();
  m.template bottomRightCorner<3, 3>() = m.template topLeftCorner<3, 3>();
  return m;
}

}  // namespace axode

#endif  // AXODE_SPATIAL_TWIST_H_

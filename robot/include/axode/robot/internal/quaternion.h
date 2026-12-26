/// @file
/// Coordinates of joints that contain a quaternion. They are `[w; x; y; z]`, which is not the order
/// that Eigen uses in memory.
#ifndef AXODE_ROBOT_INTERNAL_QUATERNION_H_
#define AXODE_ROBOT_INTERNAL_QUATERNION_H_

#include <axode/spatial/internal/require.h>
#include <axode/spatial/internal/scalar.h>
#include <axode/spatial/pose.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>

namespace axode::internal {

/// The unit quaternion in the direction of the given coordinates, for any type of numbers. Throws
/// `std::invalid_argument` if they are zero.
template <typename Derived>
[[nodiscard]] Eigen::Quaternion<typename Derived::Scalar> UnitQuaternion(
    const Eigen::MatrixBase<Derived>& coordinates) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 4);
  using std::sqrt;
  using Scalar = typename Derived::Scalar;
  const Eigen::Vector4<Scalar> x = coordinates;
  const Scalar squared_length = x.dot(x);
  Require(squared_length > Literal<Scalar>(0),
          "a quaternion in the configuration has the length zero; instead of zeros, start from "
          "NeutralConfiguration()");
  const Eigen::Vector4<Scalar> unit = x / sqrt(squared_length);
  return Eigen::Quaternion<Scalar>(unit[0], unit[1], unit[2], unit[3]);
}

/// Coordinates of a quaternion.
template <typename Scalar>
[[nodiscard]] Eigen::Vector4<Scalar> CoordinatesOf(const Eigen::Quaternion<Scalar>& q) {
  return Eigen::Vector4<Scalar>(q.w(), q.x(), q.y(), q.z());
}

/// The pose that the coordinates of a free joint stand for, `[p; w; x; y; z]`, or the rotation that
/// those of a spherical joint stand for, `[w; x; y; z]`. For any type of numbers.
template <typename Derived>
[[nodiscard]] Pose<typename Derived::Scalar> PoseFromCoordinates(
    const Eigen::MatrixBase<Derived>& coordinates) {
  Pose<typename Derived::Scalar> pose;
  pose.setIdentity();
  pose.linear() = UnitQuaternion(coordinates.template tail<4>()).toRotationMatrix();
  if (coordinates.size() == 7) pose.translation() = coordinates.template head<3>();
  return pose;
}

}  // namespace axode::internal

#endif  // AXODE_ROBOT_INTERNAL_QUATERNION_H_

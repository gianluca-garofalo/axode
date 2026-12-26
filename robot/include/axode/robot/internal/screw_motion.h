/// @file
/// The motion along a screw axis.
#ifndef AXODE_ROBOT_INTERNAL_SCREW_MOTION_H_
#define AXODE_ROBOT_INTERNAL_SCREW_MOTION_H_

#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>

namespace axode::internal {

/// The same as `Exp(twist * q)`, but for plain numbers only, which takes less than half the time.
template <typename Derived>
[[nodiscard]] Pose<double> ScrewMotion(const Eigen::MatrixBase<Derived>& twist, double q) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 6);
  const Eigen::Vector3d v = twist.template head<3>();
  const Eigen::Vector3d w = twist.template tail<3>();
  Pose<double> pose = Pose<double>::Identity();
  const double rate = w.norm();
  if (rate < 1e-150) {  // only a translation
    pose.translation() = v * q;
    return pose;
  }

  // Half the angle, because 1 - cos(θ) would lose its digits if θ is small
  const double sine = std::sin(0.5 * rate * q);
  const double cosine = std::cos(0.5 * rate * q);
  const double a = 2.0 * sine * cosine;  // sin(θ)
  const double b = 2.0 * sine * sine;    // 1 - cos(θ)
  const Eigen::Vector3d axis = w / rate;
  const Eigen::Vector3d along_axis = axis * axis.dot(v);
  pose.linear() = Skew(a * axis);
  pose.linear().noalias() += (b * axis) * axis.transpose();
  pose.linear().diagonal().array() += 1.0 - b;
  pose.translation() = q * along_axis + (a * (v - along_axis) + b * axis.cross(v)) / rate;
  return pose;
}

}  // namespace axode::internal

#endif  // AXODE_ROBOT_INTERNAL_SCREW_MOTION_H_

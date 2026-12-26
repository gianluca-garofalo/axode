/// @file
/// Capsules: a simple shape for the bodies of a robot and its obstacles.
#ifndef AXODE_CONTROL_CAPSULE_H_
#define AXODE_CONTROL_CAPSULE_H_

#include <Eigen/Core>

#include <span>

namespace axode {

/// All points whose distance to the line segment from `a` to `b` is at most `radius`. This is a
/// sphere if both points are the same.
struct Capsule {
  Eigen::Vector3d a = Eigen::Vector3d::Zero();
  Eigen::Vector3d b = Eigen::Vector3d::Zero();
  double radius = 0.0;
};

/// A capsule that contains all given points, such as the vertices of a mesh. Its axis has one of
/// the three principal directions of the points, the one that leads to the smallest volume, and it
/// is not longer than necessary. Throws `std::invalid_argument` if there are no points, or if one
/// of them is not finite.
[[nodiscard]] Capsule EncloseInCapsule(std::span<const Eigen::Vector3d> points);

}  // namespace axode

#endif  // AXODE_CONTROL_CAPSULE_H_

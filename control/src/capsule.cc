#include <axode/control/capsule.h>
#include <axode/spatial/internal/require.h>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>

namespace axode {

using Eigen::Matrix3d;
using Eigen::Vector3d;

Capsule EncloseInCapsule(std::span<const Vector3d> points) {
  internal::Require(!points.empty(), "EncloseInCapsule: there are no points");
  Vector3d mean = Vector3d::Zero();
  for (const Vector3d& p : points) mean += p / static_cast<double>(points.size());
  Matrix3d scatter = Matrix3d::Zero();
  for (const Vector3d& p : points) scatter += (p - mean) * (p - mean).transpose();
  const Vector3d axis = Eigen::SelfAdjointEigenSolver<Matrix3d>(scatter).eigenvectors().col(2);

  // The axis goes through the middle of the cross-section
  Matrix3d rotation;
  rotation.col(0) = axis.unitOrthogonal();
  rotation.col(1) = axis.cross(rotation.col(0));
  rotation.col(2) = axis;
  Eigen::AlignedBox3d box;
  for (const Vector3d& p : points) box.extend(rotation.transpose() * (p - mean));
  const Vector3d center = mean + rotation * box.center();
  const auto squared_distance = [&](const Vector3d& p) {
    return (p - center).cross(axis).squaredNorm();
  };
  double squared_radius = 0.0;
  for (const Vector3d& p : points) squared_radius = std::max(squared_radius, squared_distance(p));

  // The spheres at both ends contain a point if they are not farther away along the axis than what
  // its distance to the axis leaves of the radius. The start is not behind the end, because nothing
  // is left for the point with the largest distance.
  double start = std::numeric_limits<double>::infinity();
  double end = -start;
  for (const Vector3d& p : points) {
    const double along = axis.dot(p - center);
    const double reach = std::sqrt(std::max(0.0, squared_radius - squared_distance(p)));
    start = std::min(start, along + reach);
    end = std::max(end, along - reach);
  }
  return {center + start * axis, center + end * axis, std::sqrt(squared_radius)};
}

}  // namespace axode

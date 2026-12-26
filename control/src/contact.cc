#include <axode/control/contact.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <limits>
#include <numbers>
#include <optional>

namespace axode {

using Eigen::Index;
using Eigen::Vector3d;

namespace internal {

void RequireValid(const FrictionPyramid& pyramid) {
  const auto& [friction, axes, sides, max_force] = pyramid;
  Require(friction >= 0.0 && sides >= 3 && max_force >= 0.0,
          "FrictionPyramid: the coefficient of friction and the largest force must not be "
          "negative, and the pyramid needs at least three sides");
  Require(std::isfinite(friction), "FrictionPyramid: the coefficient of friction is infinite");
  // The tolerance is that for rotations, see `IsRotation`
  Require((axes.transpose() * axes).isIdentity(1e-5),
          "FrictionPyramid: the axes are not orthonormal");
}

Eigen::RowVector3d NormalOfSide(const FrictionPyramid& pyramid, int side) {
  const double slope = pyramid.friction * std::cos(std::numbers::pi / pyramid.sides);
  const double angle = (2 * side + 1) * std::numbers::pi / pyramid.sides;
  return Eigen::RowVector3d(std::cos(angle), std::sin(angle), -slope) * pyramid.axes.transpose();
}

}  // namespace internal

void ResultantWrenchMatrix(const Eigen::Ref<const Eigen::Matrix3Xd>& points, const Vector3d& center,
                           Eigen::Ref<Eigen::MatrixXd> result) {
  internal::RequireSize(result, 6, 3 * points.cols(), "ResultantWrenchMatrix: the result");
  for (Index i = 0; i < points.cols(); ++i) {
    result.block<3, 3>(0, 3 * i).setIdentity();
    result.block<3, 3>(3, 3 * i) = Skew(points.col(i) - center);
  }
}

std::optional<Vector3d> ZeroMomentPoint(const Vector6<double>& wrench, const Vector3d& point,
                                        const Vector3d& normal) {
  const Vector3d force = wrench.head<3>();
  const double pressure = normal.dot(force);
  constexpr double kRounding = 30.0 * std::numeric_limits<double>::epsilon();
  if (!(std::abs(pressure) > kRounding * normal.norm() * force.norm())) return std::nullopt;
  return point + normal.cross(wrench.tail<3>()) / pressure;
}

}  // namespace axode

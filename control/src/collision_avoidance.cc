#include "control/src/closest_points.h"

#include <axode/control/capsule.h>
#include <axode/control/collision_avoidance.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <overdot/functions.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>

namespace axode::internal {

namespace {

/// The value of a vector.
template <typename Scalar>
[[nodiscard]] Eigen::Vector3d ValueOf(const Eigen::Vector3<Scalar>& x) {
  return CoefficientsOf(x, 0);
}

template <typename Scalar>
[[nodiscard]] Eigen::Vector3<Scalar> Normalized(const Eigen::Vector3<Scalar>& x) {
  using std::sqrt;
  return x / sqrt(x.squaredNorm());
}

}  // namespace

template <int kOrder>
CapsuleDistance<kOrder> MeasureCapsules(const PoseWith<kOrder>& pose_a, const Capsule& a,
                                        const PoseWith<kOrder>& pose_b, const Capsule& b) {
  using Entry = NumberWith<kOrder>;
  using Vector = Eigen::Vector3<Entry>;
  Require(a.radius >= 0.0 && b.radius >= 0.0, "ComputeDistance: the radius is negative or NaN");
  // The axes, computed in a way that is accurate far away from the origin as well
  const Vector u = pose_a.linear() * (a.b - a.a).cast<Entry>();
  const Vector w = pose_b.linear() * (b.b - b.a).cast<Entry>();
  const auto [p, q, are_inner] = FindClosestPoints<kOrder>(MapPoint(pose_a, a.a.cast<Entry>()), u,
                                                           MapPoint(pose_b, b.a.cast<Entry>()), w);
  const Vector difference = p - q;

  // The unit vector from b to a. If the axes touch each other, it is undefined, but their common
  // normal separates them. If they are parallel in addition, any direction across them does.
  const bool are_touching =
      ValueOf(difference).norm() <= 1e-9 * (ValueOf(p).norm() + ValueOf(q).norm());
  const Vector common_normal = u.cross(w);
  const bool are_parallel =
      ValueOf(common_normal).norm() <= 1e-6 * ValueOf(u).norm() * ValueOf(w).norm();
  Vector normal;
  if (are_inner || (are_touching && !are_parallel)) {
    normal = Normalized(common_normal);
    if (normal.dot(difference) < 0.0) normal = -normal;
  } else if (!are_touching) {
    normal = Normalized(difference);
  } else {
    const Eigen::Vector3d axis = ValueOf(u).isZero() ? ValueOf(w) : ValueOf(u);
    normal = (axis.isZero() ? Eigen::Vector3d::UnitZ().eval() : axis.unitOrthogonal())
                 .template cast<Entry>();
  }

  CapsuleDistance<kOrder> result;
  result.distance = normal.dot(difference) - (a.radius + b.radius);
  result.wrench_a << normal, (p - pose_a.translation()).cross(normal);
  result.wrench_b << normal, (q - pose_b.translation()).cross(normal);
  result.point_a = ValueOf(p) - a.radius * ValueOf(normal);
  result.point_b = ValueOf(q) + b.radius * ValueOf(normal);
  return result;
}

template <int kOrder>
NumberWith<kOrder> Power(const Vector6<NumberWith<kOrder>>& wrench,
                         const Pose<overdot::Number<kOrder + 1>>& pose) {
  const Vector6<NumberWith<kOrder>> velocity = WithOrder<kOrder>(Velocity(pose));
  return wrench.dot(velocity);
}

#define AXODE_INSTANTIATE(kOrder)                                                            \
  template CapsuleDistance<kOrder> MeasureCapsules(const PoseWith<kOrder>&, const Capsule&,  \
                                                   const PoseWith<kOrder>&, const Capsule&); \
  template NumberWith<kOrder> Power<kOrder>(const Vector6<NumberWith<(kOrder)>>&,            \
                                            const Pose<overdot::Number<(kOrder) + 1>>&)

AXODE_INSTANTIATE(0);
AXODE_INSTANTIATE(1);
AXODE_INSTANTIATE(2);
AXODE_INSTANTIATE(3);
AXODE_INSTANTIATE(4);

#undef AXODE_INSTANTIATE

}  // namespace axode::internal

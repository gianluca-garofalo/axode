#include <axode/control/rolling.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <overdot/functions.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <limits>

namespace axode::internal {

template <int kOrder>
Status PointOfContact(const Eigen::Matrix3<NumberWith<kOrder>>& rotation,
                      const Eigen::Vector3d& axis, double radius, const Eigen::Vector3d& normal,
                      Eigen::Vector3<NumberWith<kOrder>>& arm) {
  using Entry = NumberWith<kOrder>;
  using Vector = Eigen::Vector3<Entry>;
  Require(axis.norm() > 0.0 && normal.norm() > 0.0 && radius > 0.0,
          "RollWheel: the axis, the normal or the radius is zero");
  const Vector a = rotation * axis.normalized().cast<Entry>();
  const Vector n = normal.normalized().cast<Entry>();
  // From the point of contact to the center of the wheel, in its plane
  const Vector up = n - a * a.dot(n);
  using std::sqrt;
  const Entry length = sqrt(up.squaredNorm());
  if (!(CoefficientOf(length, 0) > 30.0 * std::numeric_limits<double>::epsilon())) {
    return Status("RollWheel: the wheel lies flat on the plane");
  }
  arm = up * (-radius / length);
  return {};
}

#define AXODE_INSTANTIATE(kOrder)                                                                \
  template Status PointOfContact<kOrder>(const Eigen::Matrix3<NumberWith<(kOrder)>>&,            \
                                         const Eigen::Vector3d&, double, const Eigen::Vector3d&, \
                                         Eigen::Vector3<NumberWith<(kOrder)>>&)

AXODE_INSTANTIATE(0);
AXODE_INSTANTIATE(1);
AXODE_INSTANTIATE(2);
AXODE_INSTANTIATE(3);
AXODE_INSTANTIATE(4);

#undef AXODE_INSTANTIATE

}  // namespace axode::internal

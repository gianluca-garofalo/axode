#include <axode/control/steered_wheels.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/types.h>
#include <overdot/eigenvector.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>

#include <limits>
#include <optional>

namespace axode::internal {

template <int kOrder>
std::optional<Eigen::Vector3<NumberWith<kOrder>>> SmallestDirection(
    const Eigen::Matrix3<overdot::Number<kOrder>>& s,
    const Eigen::Vector3<overdot::Number<kOrder>>& r) {
  const Eigen::Vector3d eigenvalues =
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(Value(s), Eigen::EigenvaluesOnly)
          .eigenvalues();
  // The factor makes sure that SmallestEigenvector() does not reject the matrix
  constexpr double kTolerance = 30.0 * std::numeric_limits<double>::epsilon();
  if (!(eigenvalues[1] - eigenvalues[0] > 2.0 * kTolerance * eigenvalues[2])) return std::nullopt;
  const Eigen::Vector3<overdot::Number<kOrder>> x = SmallestEigenvector(s, kTolerance).direction;
  return Eigen::Vector3<NumberWith<kOrder>>(WithOrder<kOrder>(r.dot(x) < 0.0 ? (-x).eval() : x));
}

#define AXODE_INSTANTIATE(kOrder)                                                 \
  template std::optional<Eigen::Vector3<NumberWith<(kOrder)>>> SmallestDirection( \
      const Eigen::Matrix3<overdot::Number<(kOrder)>>&,                           \
      const Eigen::Vector3<overdot::Number<(kOrder)>>&)

AXODE_INSTANTIATE(0);
AXODE_INSTANTIATE(1);
AXODE_INSTANTIATE(2);
AXODE_INSTANTIATE(3);
AXODE_INSTANTIATE(4);

#undef AXODE_INSTANTIATE

}  // namespace axode::internal

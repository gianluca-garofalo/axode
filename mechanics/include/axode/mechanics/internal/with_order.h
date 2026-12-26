/// @file
/// Arguments with more time derivatives than needed.
#ifndef AXODE_MECHANICS_INTERNAL_WITH_ORDER_H_
#define AXODE_MECHANICS_INTERNAL_WITH_ORDER_H_

#include <axode/mechanics/types.h>
#include <axode/spatial/pose.h>
#include <overdot/order.h>
#include <overdot/views.h>

#include <Eigen/Core>

#include <type_traits>

namespace axode::internal {

/// The first `kOrder` time derivatives of a matrix or of a formula, as an expression that fits to
/// `MatrixWith<kOrder>`. It is plain if `kOrder` is zero, and `x` can then be plain as well.
template <int kOrder, typename Derived>
[[nodiscard]] decltype(auto) WithOrder(const Eigen::MatrixBase<Derived>& x) {
  if constexpr (kOrder == 0 && std::is_same_v<typename Derived::Scalar, double>) {
    return x.derived();
  } else {
    static_assert(overdot::kOrderOf<Derived> >= kOrder,
                  "an argument knows too few time derivatives");
    if constexpr (kOrder == 0) {
      return overdot::views::Value(x.derived());
    } else {
      return overdot::views::Truncate<kOrder>(x.derived());
    }
  }
}

/// The same for a pose, as `PoseWith<kOrder>`.
template <int kOrder, typename Scalar>
[[nodiscard]] PoseWith<kOrder> WithOrder(const Pose<Scalar>& pose) {
  PoseWith<kOrder> result = PoseWith<kOrder>::Identity();
  result.linear() = WithOrder<kOrder>(pose.linear());
  result.translation() = WithOrder<kOrder>(pose.translation());
  return result;
}

}  // namespace axode::internal

#endif  // AXODE_MECHANICS_INTERNAL_WITH_ORDER_H_

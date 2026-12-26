/// @file
/// How functions read their arguments.
#ifndef AXODE_CONTROL_INTERNAL_ARGUMENTS_H_
#define AXODE_CONTROL_INTERNAL_ARGUMENTS_H_

#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <overdot/number.h>
#include <overdot/order.h>

#include <Eigen/Core>

#include <type_traits>

namespace axode::internal {

/// An argument whose entries are read one by one: `const auto& x = Evaluate(argument)`.
///
/// If the argument is a formula with products, these are evaluated once, which needs memory for the
/// result. Anything else is not copied.
template <typename Derived>
[[nodiscard]] typename Eigen::internal::nested_eval<Derived, 1>::type Evaluate(
    const Eigen::MatrixBase<Derived>& argument) {
  return argument.derived();
}
/// The same for a diagonal matrix, such as `rates.asDiagonal()`.
template <typename Derived>
[[nodiscard]] const Derived& Evaluate(const Eigen::DiagonalBase<Derived>& argument) {
  return argument.derived();
}

/// Whether an argument knows more than `kOrder` time derivatives. A plain vector knows none.
template <int kOrder, typename Derived>
[[nodiscard]] consteval bool KnowsMoreThan() {
  if constexpr (std::is_same_v<typename Derived::Scalar, double>) {
    return false;
  } else {
    return overdot::kOrderOf<Derived> > kOrder;
  }
}

/// The entry `i` of a vector or of a formula for one, with `kOrder` time derivatives. Functions
/// that have no memory for a whole vector read it like this.
template <int kOrder, typename Derived>
[[nodiscard]] NumberWith<kOrder> EntryOf(const Eigen::MatrixBase<Derived>& x, Eigen::Index i) {
  NumberWith<kOrder> entry(0.0);
  for (int k = 0; k <= kOrder; ++k) SetCoefficient(entry, k, CoefficientsOf(x, k)[i]);
  return entry;
}

/// The entry `i` of the product `A x` for a constant matrix `A`.
template <int kOrder, typename Matrix, typename Derived>
[[nodiscard]] NumberWith<kOrder> EntryOfProduct(const Eigen::MatrixBase<Matrix>& a,
                                                const Eigen::MatrixBase<Derived>& x,
                                                Eigen::Index i) {
  NumberWith<kOrder> entry(0.0);
  for (int k = 0; k <= kOrder; ++k) SetCoefficient(entry, k, a.row(i).dot(CoefficientsOf(x, k)));
  return entry;
}
template <int kOrder, typename Matrix, typename Derived>
[[nodiscard]] NumberWith<kOrder> EntryOfProduct(const Eigen::DiagonalBase<Matrix>& a,
                                                const Eigen::MatrixBase<Derived>& x,
                                                Eigen::Index i) {
  return a.diagonal()[i] * EntryOf<kOrder>(x, i);
}

/// The first `kOrder` time derivatives of a number, which can be plain if `kOrder` is zero.
template <int kOrder>
[[nodiscard]] NumberWith<kOrder> NumberWithOrder(double x) {
  static_assert(kOrder == 0, "an argument knows too few time derivatives");
  return x;
}
template <int kOrder, int kMore>
[[nodiscard]] NumberWith<kOrder> NumberWithOrder(const overdot::Number<kMore>& x) {
  static_assert(kMore >= kOrder, "an argument knows too few time derivatives");
  if constexpr (kOrder == 0) {
    return x.value();
  } else {
    return NumberWith<kOrder>(x);
  }
}

/// Throws `std::invalid_argument` unless a problem has the `size` variables from `first` on.
inline void RequireVariables(Eigen::Index first, Eigen::Index size, Eigen::Index num_variables,
                             const char* message) {
  Require(0 <= first && size <= num_variables - first, message);
}

}  // namespace axode::internal

#endif  // AXODE_CONTROL_INTERNAL_ARGUMENTS_H_

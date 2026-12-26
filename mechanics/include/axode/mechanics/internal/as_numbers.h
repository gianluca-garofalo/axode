/// @file
/// Matrices that come from somewhere else.
#ifndef AXODE_MECHANICS_INTERNAL_AS_NUMBERS_H_
#define AXODE_MECHANICS_INTERNAL_AS_NUMBERS_H_

#include <overdot/matrix.h>

#include <Eigen/Core>

#include <type_traits>

namespace axode::internal {

/// The given matrix if it consists of numbers with derivatives. Otherwise, nothing is known about
/// its derivatives.
template <typename Derived>
[[nodiscard]] auto AsNumbers(const Eigen::MatrixBase<Derived>& x) {
  if constexpr (std::is_arithmetic_v<typename Derived::Scalar>) {
    return overdot::ValueOnly(x);
  } else {
    return x.eval();
  }
}

}  // namespace axode::internal

#endif  // AXODE_MECHANICS_INTERNAL_AS_NUMBERS_H_

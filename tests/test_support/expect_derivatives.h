/// @file
/// Expectations for quantities with time derivatives.
#ifndef TEST_SUPPORT_EXPECT_DERIVATIVES_H_
#define TEST_SUPPORT_EXPECT_DERIVATIVES_H_

#include "test_support/cauchy.h"

#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cstddef>
#include <type_traits>
#include <vector>

namespace test_support {

namespace internal {

template <int kOrder>
double DerivativeAt(const overdot::Number<kOrder>& x, int k) {
  double derivative = x.coefficient(k);
  for (int i = 2; i <= k; ++i) derivative *= i;
  return derivative;
}

template <int kOrder>
Eigen::Matrix<double, 1, 1> DerivativeAsMatrix(const overdot::Number<kOrder>& x, int k) {
  return Eigen::Matrix<double, 1, 1>(DerivativeAt(x, k));
}
template <typename Derived>
Eigen::MatrixXd DerivativeAsMatrix(const Eigen::MatrixBase<Derived>& x, int k) {
  if constexpr (std::is_same_v<typename Derived::Scalar, double>) {
    return x;
  } else {
    return x.unaryExpr([k](const auto& entry) { return DerivativeAt(entry, k); });
  }
}

/// The number of time derivatives. A plain matrix has none.
template <typename T>
[[nodiscard]] constexpr int NumDerivatives() {
  if constexpr (std::is_base_of_v<Eigen::MatrixBase<T>, T>) {
    if constexpr (std::is_same_v<typename T::Scalar, double>)
      return 0;
    else
      return NumDerivatives<typename T::Scalar>();
  } else {
    return overdot::kOrderOf<T> == overdot::kConstant ? 0 : overdot::kOrderOf<T>;
  }
}

}  // namespace internal

/// Expects that a formula computes the right derivatives. It is a function of time that accepts
/// numbers with derivatives as well as complex ones, and returns a number or a matrix.
///
/// The tolerance allows for the rounding errors of the reference, which are about 1e-11 for the
/// fifth derivative.
template <int kOrder, typename Formula>
void ExpectCorrectDerivatives(const Formula& formula, double t, double tolerance = 1e-10) {
  const auto actual = formula(overdot::Time<kOrder>(t));
  static_assert(overdot::kOrderOf<decltype(actual)> == kOrder,
                "the result knows less than the time");
  const std::vector<Eigen::MatrixXd> expected = CauchyDerivatives(formula, t, kOrder);
  for (int k = 0; k <= kOrder; ++k) {
    const Eigen::MatrixXd& reference = expected[static_cast<std::size_t>(k)];
    const auto derivative = internal::DerivativeAsMatrix(actual, k);
    ASSERT_EQ(derivative.rows(), reference.rows());
    ASSERT_EQ(derivative.cols(), reference.cols());
    EXPECT_LT((derivative - reference).norm(), tolerance * (1.0 + reference.norm()))
        << "derivative " << k << " is\n"
        << derivative << "\ninstead of\n"
        << reference;
  }
}

/// Expects that two quantities have the same value and the same derivatives. They can also be plain
/// matrices.
template <typename A, typename B>
void ExpectEqualDerivatives(const A& a, const B& b, double tolerance = 1e-12) {
  static_assert(internal::NumDerivatives<A>() == internal::NumDerivatives<B>());
  for (int k = 0; k <= internal::NumDerivatives<A>(); ++k) {
    const auto x = internal::DerivativeAsMatrix(a, k);
    const auto y = internal::DerivativeAsMatrix(b, k);
    ASSERT_EQ(x.rows(), y.rows());
    ASSERT_EQ(x.cols(), y.cols());
    EXPECT_LT((x - y).norm(), tolerance * (1.0 + y.norm())) << "derivative " << k << " is\n"
                                                            << x << "\ninstead of\n"
                                                            << y;
  }
}

}  // namespace test_support

#endif  // TEST_SUPPORT_EXPECT_DERIVATIVES_H_

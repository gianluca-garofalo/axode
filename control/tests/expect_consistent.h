/// @file
/// Expectation for derivatives of functions that do not accept complex numbers.
#ifndef AXODE_CONTROL_TESTS_EXPECT_CONSISTENT_H_
#define AXODE_CONTROL_TESTS_EXPECT_CONSISTENT_H_

#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/order.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <type_traits>
#include <utility>

namespace axode {

/// Expects that every derivative is the rate of change of the one before, by comparing it with the
/// difference between two nearby times. The formula is a function of time that returns a matrix of
/// numbers and must be smooth between these times.
template <int kOrder, typename Formula>
void ExpectConsistentDerivatives(const Formula& formula, double t, double tolerance = 1e-6) {
  constexpr double kStep = 1e-4;
  const auto x = formula(overdot::Time<kOrder>(t));
  const auto before = formula(overdot::Time<kOrder>(t - kStep));
  const auto after = formula(overdot::Time<kOrder>(t + kStep));
  static_assert(overdot::kOrderOf<decltype(x)> == kOrder, "the result knows less than the time");
  const auto check = [&]<int k>(std::integral_constant<int, k>) {
    const Eigen::MatrixXd rate =
        (overdot::Derivative<k - 1>(after) - overdot::Derivative<k - 1>(before)) / (2.0 * kStep);
    const Eigen::MatrixXd derivative = overdot::Derivative<k>(x);
    EXPECT_LT((derivative - rate).norm(), tolerance * (1.0 + rate.norm()))
        << "derivative " << k << " is\n"
        << derivative << "\ninstead of\n"
        << rate;
  };
  [&]<int... k>(std::integer_sequence<int, k...>) {
    (check(std::integral_constant<int, k + 1>()), ...);
  }(std::make_integer_sequence<int, kOrder>());
}

}  // namespace axode

#endif  // AXODE_CONTROL_TESTS_EXPECT_CONSISTENT_H_

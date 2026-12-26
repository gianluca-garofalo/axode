/// @file
/// Derivatives of functions that owe nothing to the code under test.
#ifndef TEST_SUPPORT_CAUCHY_H_
#define TEST_SUPPORT_CAUCHY_H_

#include <Eigen/Core>

#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <vector>

namespace test_support {

namespace internal {

inline Eigen::MatrixXcd AsMatrix(const std::complex<double>& x) {
  return Eigen::MatrixXcd::Constant(1, 1, x);
}
template <typename Derived>
Eigen::MatrixXcd AsMatrix(const Eigen::MatrixBase<Derived>& x) {
  return x;
}

}  // namespace internal

/// The value and the first `order` derivatives of an analytic function at the time `t`, computed
/// with Cauchy's integral formula `f⁽ᵏ⁾(t) = k! / (2π rᵏ) ∫ f(t + r exp(iφ)) exp(-ikφ) dφ`.
///
/// The function is called with complex times and may return a number or a matrix. It must not have
/// a singularity within the given radius around `t`. The error is then close to the precision of
/// the numbers, unlike that of finite differences.
template <typename Function>
[[nodiscard]] std::vector<Eigen::MatrixXd> CauchyDerivatives(const Function& f, double t, int order,
                                                             double radius = 0.25) {
  constexpr int kPoints = 64;
  std::vector<Eigen::MatrixXd> derivatives;
  for (int i = 0; i < kPoints; ++i) {
    const std::complex<double> direction = std::polar(1.0, 2.0 * std::numbers::pi * i / kPoints);
    const Eigen::MatrixXcd value = internal::AsMatrix(f(t + radius * direction));
    double factor = 1.0 / kPoints;
    for (int k = 0; k <= order; ++k) {
      if (k > 0) factor *= k / radius;
      const Eigen::MatrixXd term = (value * (factor * std::pow(direction, -k))).real();
      if (i == 0) {
        derivatives.push_back(term);
      } else {
        derivatives[static_cast<std::size_t>(k)] += term;
      }
    }
  }
  return derivatives;
}

}  // namespace test_support

#endif  // TEST_SUPPORT_CAUCHY_H_

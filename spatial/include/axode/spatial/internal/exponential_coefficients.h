/// @file
/// The functions of the angle that appear in the exponential map and in the logarithm.
///
/// The textbook formulas divide by the angle and lose all digits near zero. Switching to a series
/// for tiny angles saves the values, but not the derivatives: each of them loses more digits right
/// after the switch. This matters for a type of numbers with derivatives, because a tracking error
/// is close to zero most of the time. All formulas of this file therefore avoid small divisors for
/// every angle up to half a turn.
#ifndef AXODE_SPATIAL_INTERNAL_EXPONENTIAL_COEFFICIENTS_H_
#define AXODE_SPATIAL_INTERNAL_EXPONENTIAL_COEFFICIENTS_H_

#include <axode/spatial/internal/scalar.h>

#include <array>
#include <cmath>
#include <cstddef>

namespace axode::internal {

/// The polynomial `c₀ + c₁ x + c₂ x² + ...`.
template <std::size_t kSize, typename Scalar>
[[nodiscard]] Scalar EvaluatePolynomial(const std::array<double, kSize>& c, const Scalar& x) {
  static_assert(kSize % 2 == 0);
  const auto coefficient = [&c](std::size_t i) { return Literal<Scalar>(c[i]); };
  // A processor can work on the even and the odd powers at the same time
  const Scalar x2 = x * x;
  Scalar even = coefficient(kSize - 2);
  Scalar odd = coefficient(kSize - 1);
  for (std::size_t i = kSize - 2; i > 0; i -= 2) {
    even = even * x2 + coefficient(i - 2);
    odd = odd * x2 + coefficient(i - 1);
  }
  return even + odd * x;
}

/// The coefficients `(-1)ᵏ / (2k + n)!`.
[[nodiscard]] constexpr std::array<double, 16> InverseFactorials(int n) {
  std::array<double, 16> c = {};
  double factorial = 1.0;
  for (int i = 2; i < n; ++i) factorial *= i;
  double sign = 1.0;
  for (std::size_t k = 0; k < c.size(); ++k) {
    const int last = 2 * static_cast<int>(k) + n;
    factorial *= k == 0 ? last : last * (last - 1.0);
    c[k] = sign / factorial;
    sign = -sign;
  }
  return c;
}

/// The coefficients `k! / (1 · 3 · 5 ... (2k + 1))`.
[[nodiscard]] constexpr std::array<double, 14> AngleOverSineSeries() {
  std::array<double, 14> c = {1.0};
  for (std::size_t k = 1; k < c.size(); ++k) {
    c[k] = c[k - 1] * static_cast<double>(k) / static_cast<double>(2 * k + 1);
  }
  return c;
}

/// Functions of the squared angle `θ²` of a rotation.
template <typename Scalar>
struct ExponentialCoefficients {
  Scalar a;  ///< `sin(θ) / θ`
  Scalar b;  ///< `(1 - cos(θ)) / θ²`
  Scalar c;  ///< `(θ - sin(θ)) / θ³`
  Scalar d;  ///< `(1/2 - b) / θ²`

  explicit ExponentialCoefficients(const Scalar& angle2) {
    using std::sin;
    using std::sqrt;
    using Constant = Literal<Scalar>;
    if (angle2 < Constant(10)) {  // more than half a turn
      constexpr std::array kC = InverseFactorials(3);
      constexpr std::array kD = InverseFactorials(4);
      c = EvaluatePolynomial(kC, angle2);
      d = EvaluatePolynomial(kD, angle2);
      a = Constant(1) - angle2 * c;
      b = Constant(0.5) - angle2 * d;
    } else {
      const Scalar angle = sqrt(angle2);
      const Scalar half_sine = sin(Constant(0.5) * angle);
      a = sin(angle) / angle;
      b = Constant(2) * half_sine * half_sine / angle2;
      c = (Constant(1) - a) / angle2;
      d = (Constant(0.5) - b) / angle2;
    }
  }

  /// `(1 - θ/2 cot(θ/2)) / θ²`, for angles up to half a turn.
  [[nodiscard]] Scalar InverseCoefficient() const {
    using Constant = Literal<Scalar>;
    return (c - Constant(2) * d) / (Constant(2) * b);
  }
};

/// `θ / sin(θ/2)` as a function of `cos(θ/2)`, for an angle `θ` between zero and half a turn.
template <typename Scalar>
[[nodiscard]] Scalar AngleOverSine(const Scalar& cosine) {
  using std::sqrt;
  using Constant = Literal<Scalar>;
  // Halve the angle twice, because the series is short for small angles:
  // x / sin(x) = (x/2) / sin(x/2) / cos(x/2)
  const Scalar half = sqrt(Constant(0.5) * (Constant(1) + cosine));
  const Scalar quarter = sqrt(Constant(0.5) * (Constant(1) + half));
  constexpr std::array kSeries = AngleOverSineSeries();
  const Scalar series = EvaluatePolynomial(kSeries, Scalar(Constant(1) - quarter));
  return Constant(2) * series / (half * quarter);
}

}  // namespace axode::internal

#endif  // AXODE_SPATIAL_INTERNAL_EXPONENTIAL_COEFFICIENTS_H_

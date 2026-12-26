/// @file
/// Matrices with time derivatives as algorithms need them.
#ifndef AXODE_MECHANICS_INTERNAL_TAYLOR_H_
#define AXODE_MECHANICS_INTERNAL_TAYLOR_H_

#include <axode/mechanics/types.h>
#include <overdot/number.h>
#include <overdot/order.h>

#include <Eigen/Core>

#include <array>
#include <cstddef>
#include <type_traits>

namespace axode::internal {

/// The first `kOrder + 1` coefficients `x[k] = dᵏx/dtᵏ / k!` of the Taylor series of a quantity
/// `x(t)`, or nothing for the order -1.
///
/// The algorithms calculate with plain matrices, one per coefficient. This is several times as fast
/// as with matrices of numbers, which store the coefficients of an entry next to each other. The
/// coefficients of a product `x y` are `Σ x[i] y[k-i]`, and those of the rate of change `ẋ` are
/// `(k+1) x[k+1]`.
template <typename T, int kOrder>
class Taylor {
 public:
  Taylor() = default;
  /// The same value for all coefficients.
  explicit Taylor(const T& value) { coefficients_.fill(value); }

  [[nodiscard]] T& operator[](int k) { return coefficients_[static_cast<std::size_t>(k)]; }
  [[nodiscard]] const T& operator[](int k) const {
    return coefficients_[static_cast<std::size_t>(k)];
  }
  [[nodiscard]] const T* data() const { return coefficients_.data(); }

  // NOLINTBEGIN(readability-identifier-naming): for range-based loops
  [[nodiscard]] auto begin() { return coefficients_.begin(); }
  [[nodiscard]] auto end() { return coefficients_.end(); }
  // NOLINTEND(readability-identifier-naming)

 private:
  std::array<T, static_cast<std::size_t>(kOrder + 1)> coefficients_;
};

/// The coefficient of order `k` of a number. A plain one only has the order zero.
[[nodiscard]] inline double CoefficientOf(double x, int /*k*/) { return x; }
template <int kOrder>
[[nodiscard]] double CoefficientOf(const overdot::Number<kOrder>& x, int k) {
  return x.coefficient(k);
}
/// The same for all entries of a matrix or of a formula, as an expression.
template <typename Derived>
[[nodiscard]] auto CoefficientsOf(const Eigen::MatrixBase<Derived>& x, int k) {
  return x.derived().unaryExpr(
      [k](const typename Derived::Scalar& entry) { return CoefficientOf(entry, k); });
}

/// Copies an argument into plain matrices that already have the right size. It has to know at least
/// `kOrder` time derivatives; without any, it can be a plain matrix.
///
/// Every algorithm starts like this. Arguments can therefore be formulas, no memory is allocated
/// for them, and an argument can be a result of the same object.
template <typename Derived, typename Plain, int kOrder>
void CopyCoefficients(const Eigen::MatrixBase<Derived>& x, Taylor<Plain, kOrder>& result) {
  if constexpr (kOrder == 0 && std::is_same_v<typename Derived::Scalar, double>) {
    result[0].noalias() = x.derived();
  } else {
    static_assert(overdot::kOrderOf<Derived> >= kOrder,
                  "an argument knows too few time derivatives");
    for (int k = 0; k <= kOrder; ++k) result[k] = CoefficientsOf(x, k);
  }
}

/// Sets the coefficient of order `k` of a number. A plain one only has the order zero.
inline void SetCoefficient(double& x, int /*k*/, double value) { x = value; }
template <int kOrder>
void SetCoefficient(overdot::Number<kOrder>& x, int k, double value) {
  x.set_coefficient(k, value);
}
/// The same for all entries of a matrix.
template <typename Numbers, typename Derived>
void SetCoefficients(Numbers&& x, int k, const Eigen::MatrixBase<Derived>& values) {
  for (Eigen::Index j = 0; j < x.cols(); ++j) {
    for (Eigen::Index i = 0; i < x.rows(); ++i) SetCoefficient(x(i, j), k, values(i, j));
  }
}

/// A result of an algorithm: one plain matrix per coefficient for the algorithm, and the matrix of
/// numbers for the user.
template <typename Plain, int kOrder>
class Result {
 public:
  using Numbers =
      Eigen::Matrix<NumberWith<kOrder>, Plain::RowsAtCompileTime, Plain::ColsAtCompileTime>;

  /// With the size of the given matrix, and with its entries as the value.
  explicit Result(const Plain& value) : coefficients_(Plain::Zero(value.rows(), value.cols())) {
    coefficients_[0] = value;
    numbers_.resize(value.rows(), value.cols());
    Publish();
  }

  [[nodiscard]] Plain& operator[](int k) { return coefficients_[k]; }
  [[nodiscard]] const Plain& operator[](int k) const { return coefficients_[k]; }
  /// Makes the coefficients visible to the user.
  void Publish() {
    for (int k = 0; k <= kOrder; ++k) SetCoefficients(numbers_, k, coefficients_[k]);
  }
  [[nodiscard]] const Numbers& numbers() const { return numbers_; }

 private:
  Taylor<Plain, kOrder> coefficients_;
  Numbers numbers_;
};

/// Without derivatives, both are the same matrix.
template <typename Plain>
class Result<Plain, 0> {
 public:
  explicit Result(const Plain& value) : value_(value) {}

  [[nodiscard]] Plain& operator[](int /*k*/) { return value_; }
  [[nodiscard]] const Plain& operator[](int /*k*/) const { return value_; }
  void Publish() {}
  [[nodiscard]] const Plain& numbers() const { return value_; }

 private:
  Plain value_;
};

}  // namespace axode::internal

#endif  // AXODE_MECHANICS_INTERNAL_TAYLOR_H_

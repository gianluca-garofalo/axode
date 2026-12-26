/// @file
/// Cholesky decomposition without memory allocations.
#ifndef AXODE_MECHANICS_INTERNAL_CHOLESKY_H_
#define AXODE_MECHANICS_INTERNAL_CHOLESKY_H_

#include <Eigen/Core>

namespace axode::internal {

/// Decomposition `A = L Lᵀ` of symmetric positive definite matrices of a fixed size.
///
/// It is that of Eigen. This class provides the memory for it, which is only allocated by the
/// constructor.
class Cholesky {
 public:
  explicit Cholesky(Eigen::Index size) : l_(size, size), workspace_(size, 3) {}

  /// Returns whether the matrix is positive definite, which means that its smallest eigenvalue
  /// after scaling exceeds the rounding errors. Otherwise, there is no decomposition. Only the
  /// lower triangle is used.
  [[nodiscard]] bool Compute(const Eigen::MatrixXd& a);

  /// See `overdot::SmallestScaledEigenvalue`.
  [[nodiscard]] double smallest_scaled_eigenvalue() const { return smallest_scaled_eigenvalue_; }
  /// Decomposes the matrix and returns its smallest eigenvalue, without scaling. The result is
  /// never too small, and almost exact if it is much smaller than the others. It is zero if the
  /// matrix is not positive definite, apart from rounding errors, or contains NaN.
  [[nodiscard]] double ComputeSmallestEigenvalue(const Eigen::MatrixXd& a);
  /// `L`. The entries above the diagonal have no meaning.
  [[nodiscard]] const Eigen::MatrixXd& l() const { return l_; }

  /// Replaces `x` by `L⁻¹ x`.
  void SolveLower(Eigen::MatrixXd& x) const;
  void SolveLower(Eigen::VectorXd& x) const;
  /// Replaces `x` by `L⁻ᵀ x`. After `SolveLower`, this is `A⁻¹ x`.
  void SolveUpper(Eigen::MatrixXd& x) const;
  void SolveUpper(Eigen::VectorXd& x) const;

 private:
  double EstimateSmallestEigenvalue();

  double smallest_scaled_eigenvalue_ = 0.0;
  Eigen::MatrixXd l_;
  Eigen::Matrix<double, Eigen::Dynamic, 3> workspace_;
};

}  // namespace axode::internal

#endif  // AXODE_MECHANICS_INTERNAL_CHOLESKY_H_

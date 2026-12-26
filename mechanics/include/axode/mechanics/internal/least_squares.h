/// @file
/// Least-squares solutions without memory allocations.
#ifndef AXODE_MECHANICS_INTERNAL_LEAST_SQUARES_H_
#define AXODE_MECHANICS_INTERNAL_LEAST_SQUARES_H_

#include <Eigen/Core>
#include <Eigen/QR>

namespace axode::internal {

/// Applies the pseudoinverse `A⁺` of a matrix with a fixed size and any rank.
///
/// `Eigen::CompleteOrthogonalDecomposition` does the same, but allocates memory for each solution.
/// This class only does so in its constructor.
class LeastSquares {
 public:
  LeastSquares(Eigen::Index rows, Eigen::Index cols);

  /// Singular values below `relative_tolerance`, compared to the largest one, count as zero.
  void Compute(const Eigen::MatrixXd& a, double relative_tolerance);

  /// Computes `x = (A⁺)ᵀ b`, which is the shortest vector that minimizes `|Aᵀ x - b|`, and
  /// `y = A⁺ x`, which is the shortest one with `A y = x`.
  void Solve(const Eigen::VectorXd& b, Eigen::VectorXd& x, Eigen::VectorXd& y);

 private:
  // A P = Q₁ [R₁; 0], where R₁ has as many rows as the rank, and R₁ᵀ = Q₂ [R₂; 0]. The orthogonal
  // matrices are products of reflections, whose vectors are stored below the diagonals.
  Eigen::ColPivHouseholderQR<Eigen::MatrixXd> first_;
  Eigen::MatrixXd second_;
  Eigen::VectorXd second_coefficients_;
  Eigen::Index rank_ = 0;
  Eigen::VectorXd workspace_;
};

}  // namespace axode::internal

#endif  // AXODE_MECHANICS_INTERNAL_LEAST_SQUARES_H_

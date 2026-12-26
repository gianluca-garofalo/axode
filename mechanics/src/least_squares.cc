#include <axode/mechanics/internal/least_squares.h>

#include <Eigen/Core>
#include <Eigen/QR>

#include <algorithm>

namespace axode::internal {

using Eigen::Index;

namespace {

/// Replaces `x` by `H x`, where `H` is the reflection number `i` of a decomposition.
template <typename Decomposition, typename Coefficients>
void Reflect(const Decomposition& qr, const Coefficients& coefficients, Index i,
             Eigen::VectorXd& x) {
  const Index rest = x.size() - i;
  double workspace = 0.0;
  x.tail(rest).applyHouseholderOnTheLeft(qr.col(i).tail(rest - 1), coefficients[i], &workspace);
}

}  // namespace

LeastSquares::LeastSquares(Index rows, Index cols)
    : first_(rows, cols),
      second_(cols, std::min(rows, cols)),
      second_coefficients_(second_.cols()),
      workspace_(cols) {}

void LeastSquares::Compute(const Eigen::MatrixXd& a, double relative_tolerance) {
  first_.setThreshold(relative_tolerance);
  first_.compute(a);
  // Comparisons with NaN are false, so the rank would be too small, and the result would not show
  // that something is wrong
  rank_ = a.allFinite() ? first_.rank() : second_.cols();
  for (Index i = 0; i < rank_; ++i) {
    second_.col(i).head(i).setZero();
    second_.col(i).tail(second_.rows() - i) = first_.matrixQR().row(i).tail(second_.rows() - i);
  }
  for (Index i = 0; i < rank_; ++i) {
    const Index rest = second_.rows() - i;
    double diagonal = 0.0;
    second_.col(i).tail(rest).makeHouseholderInPlace(second_coefficients_[i], diagonal);
    second_(i, i) = diagonal;
    if (i + 1 == rank_) break;
    second_.block(i, i + 1, rest, rank_ - i - 1)
        .applyHouseholderOnTheLeft(second_.col(i).tail(rest - 1), second_coefficients_[i],
                                   workspace_.data());
  }
}

// The pseudoinverse is P Q₂ [R₂⁻ᵀ, 0; 0, 0] Q₁ᵀ
void LeastSquares::Solve(const Eigen::VectorXd& b, Eigen::VectorXd& x, Eigen::VectorXd& y) {
  const auto& permutation = first_.colsPermutation().indices();
  const auto r = second_.topLeftCorner(rank_, rank_);
  for (Index i = 0; i < b.size(); ++i) workspace_[i] = b[permutation[i]];
  for (Index i = 0; i < rank_; ++i) Reflect(second_, second_coefficients_, i, workspace_);
  r.triangularView<Eigen::Upper>().solveInPlace(workspace_.head(rank_));

  x.setZero();
  x.head(rank_) = workspace_.head(rank_);
  for (Index i = rank_ - 1; i >= 0; --i) Reflect(first_.matrixQR(), first_.hCoeffs(), i, x);

  workspace_.tail(b.size() - rank_).setZero();
  r.transpose().triangularView<Eigen::Lower>().solveInPlace(workspace_.head(rank_));
  for (Index i = rank_ - 1; i >= 0; --i) Reflect(second_, second_coefficients_, i, workspace_);
  for (Index i = 0; i < b.size(); ++i) y[permutation[i]] = workspace_[i];
}

}  // namespace axode::internal

#include <axode/mechanics/internal/cholesky.h>
#include <overdot/solve.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <cmath>
#include <limits>

namespace axode::internal {

bool Cholesky::Compute(const Eigen::MatrixXd& a) {
  l_ = a;
  const Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> decomposition(l_);  // in place
  smallest_scaled_eigenvalue_ = overdot::SmallestScaledEigenvalue(decomposition, workspace_);
  return smallest_scaled_eigenvalue_ >
         10.0 * static_cast<double>(a.rows()) * std::numeric_limits<double>::epsilon();
}

double Cholesky::ComputeSmallestEigenvalue(const Eigen::MatrixXd& a) {
  l_ = a;
  if (Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>>(l_).info() != Eigen::Success) return 0.0;
  const double smallest = EstimateSmallestEigenvalue();
  // This comparison is also false for NaN
  return smallest > a.trace() * std::numeric_limits<double>::epsilon() * 10.0 ? smallest : 0.0;
}

double Cholesky::EstimateSmallestEigenvalue() {
  const Eigen::Index size = l_.rows();
  if (size == 0) return 1.0;
  // The solution of L x = d, with signs d = ±1 that make it as long as possible, contains a lot of
  // the eigenvector
  auto x = workspace_.col(0);
  for (Eigen::Index i = 0; i < size; ++i) {
    const double sum = l_.row(i).head(i).dot(x.head(i));
    x[i] = -(sum + std::copysign(1.0, sum)) / l_(i, i);
  }
  l_.transpose().triangularView<Eigen::Upper>().solveInPlace(x);
  // The inverse iteration `x ← A⁻¹ x` adds more of it
  double length = 0.0;
  for (int i = 0; i < 3; ++i) {
    x /= x.norm();
    l_.triangularView<Eigen::Lower>().solveInPlace(x);
    l_.transpose().triangularView<Eigen::Upper>().solveInPlace(x);
    length = x.norm();
  }
  return 1.0 / length;
}

void Cholesky::SolveLower(Eigen::MatrixXd& x) const {
  if (x.size() > 0) l_.triangularView<Eigen::Lower>().solveInPlace(x);
}
void Cholesky::SolveLower(Eigen::VectorXd& x) const {
  if (x.size() > 0) l_.triangularView<Eigen::Lower>().solveInPlace(x);
}
void Cholesky::SolveUpper(Eigen::MatrixXd& x) const {
  if (x.size() > 0) l_.transpose().triangularView<Eigen::Upper>().solveInPlace(x);
}
void Cholesky::SolveUpper(Eigen::VectorXd& x) const {
  if (x.size() > 0) l_.transpose().triangularView<Eigen::Upper>().solveInPlace(x);
}

}  // namespace axode::internal

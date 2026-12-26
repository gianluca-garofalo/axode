#include <axode/mechanics/internal/cholesky.h>
#include <overdot/solve.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <limits>

namespace axode::internal {

bool Cholesky::Compute(const Eigen::MatrixXd& a) {
  l_ = a;
  const Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> decomposition(l_);  // in place
  smallest_scaled_eigenvalue_ = overdot::SmallestScaledEigenvalue(decomposition, workspace_);
  return smallest_scaled_eigenvalue_ >
         10.0 * static_cast<double>(a.rows()) * std::numeric_limits<double>::epsilon();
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

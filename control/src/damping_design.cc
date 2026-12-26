#include <axode/control/damping_design.h>
#include <axode/spatial/internal/require.h>
#include <overdot/solve.h>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>

#include <algorithm>

namespace axode {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;

DampingDesign::DampingDesign(Index rows, Private /*unused*/)
    : inertia_(rows, rows),
      stiffness_(rows, rows),
      damping_(MatrixXd::Zero(rows, rows)),
      decomposition_(rows),
      tridiagonal_(std::max<Index>(rows, 1)),
      modes_(std::max<Index>(rows, 1)),
      transformation_(rows, rows),
      scaled_(rows, rows),
      diagonal_(rows),
      subdiagonal_(std::max<Index>(rows - 1, 0)),
      workspace_(rows) {}

void DampingDesign::Compute(double damping_ratio) {
  if (rows() == 0) return;  // Eigen cannot decompose a matrix without rows
  internal::Require(overdot::IsSymmetric(inertia_) && overdot::IsSymmetric(stiffness_),
                    "DampingDesign: a matrix is not symmetric or contains NaN");
  internal::Require(decomposition_.Compute(inertia_),
                    "DampingDesign: the inertia is not positive definite");
  internal::Require(damping_ratio >= 0.0, "DampingDesign: the damping ratio is negative");

  // With M = L Lᵀ and x = L⁻ᵀ y, the inertia becomes the identity and the stiffness L⁻¹ K L⁻ᵀ. In
  // the coordinates of its eigenvectors U, there are only independent oscillators
  decomposition_.SolveLower(stiffness_);
  stiffness_.transposeInPlace();
  decomposition_.SolveLower(stiffness_);
  // SelfAdjointEigenSolver::compute() does the same, but it allocates memory. The largest entry has
  // to be one, because the criterion of convergence is too strict for larger numbers
  const double largest = stiffness_.cwiseAbs().maxCoeff();
  if (largest > 0.0) stiffness_ /= largest;
  tridiagonal_.compute(stiffness_);
  tridiagonal_.matrixQ().evalTo(transformation_, workspace_);
  diagonal_ = tridiagonal_.diagonal();
  subdiagonal_ = tridiagonal_.subDiagonal();
  modes_.computeFromTridiagonal(diagonal_, subdiagonal_);
  internal::Require(modes_.info() == Eigen::Success,
                    "DampingDesign: the stiffness is much too large for this inertia");
  const VectorXd& squares = modes_.eigenvalues();
  // Rounding errors of an ill-conditioned problem can turn a small eigenvalue into a negative one
  internal::Require(squares.minCoeff() >= -1e-3 * squares.maxCoeff(),
                    "DampingDesign: the stiffness is negative in some direction");
  workspace_ = 2.0 * damping_ratio * (largest * squares.cwiseMax(0.0)).cwiseSqrt();

  // D = (L U) diag(2 ζ ω) (L U)ᵀ
  scaled_.noalias() = decomposition_.l().triangularView<Eigen::Lower>() * transformation_;
  transformation_.noalias() = scaled_ * modes_.eigenvectors();
  scaled_.noalias() = transformation_ * workspace_.asDiagonal();
  damping_.noalias() = scaled_ * transformation_.transpose();
}

}  // namespace axode

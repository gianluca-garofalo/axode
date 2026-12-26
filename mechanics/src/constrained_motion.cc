#include <axode/mechanics/constrained_motion.h>
#include <axode/mechanics/internal/equation_coefficients.h>
#include <axode/spatial/internal/require.h>

#include <Eigen/Core>

namespace axode {

using Eigen::MatrixXd;
using Eigen::VectorXd;

ConstrainedMotion::ConstrainedMotion(Eigen::Index rows, Eigen::Index nv, double relative_tolerance)
    : relative_tolerance_(relative_tolerance),
      equation_(nv),
      velocity_(VectorXd::Zero(nv)),
      torques_(VectorXd::Zero(nv)),
      jacobian_transposed_(MatrixXd::Zero(nv, rows)),
      target_(VectorXd::Zero(rows)),
      acceleration_(VectorXd::Zero(nv)),
      force_(VectorXd::Zero(rows)),
      mass_(nv),
      constraints_(nv, rows),
      correction_(nv) {}

void ConstrainedMotion::Compute() {
  const auto& [m, c, g] = equation_;
  MatrixXd& jt = jacobian_transposed_[0];
  internal::Require(mass_.Compute(m[0]), internal::kSingularMassMatrix);
  // Distances are Euclidean for z = Lᵀ v̇, where M = L Lᵀ
  VectorXd& z = acceleration_;
  z = torques_ - g[0];
  z.noalias() -= c[0] * velocity_;
  mass_.SolveLower(z);
  if (target_.size() > 0) {
    target_.noalias() -= jacobian_transposed_[1].transpose() * velocity_;
    mass_.SolveLower(jt);  // so that J v̇ = jtᵀ z
    target_.noalias() -= jt.transpose() * z;
    constraints_.Compute(jt, relative_tolerance_);
    constraints_.Solve(target_, correction_, force_);
    z += correction_;
  }
  mass_.SolveUpper(z);
}

}  // namespace axode

#include <axode/mechanics/internal/equation_coefficients.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/spatial/internal/require.h>

#include <Eigen/Core>

#include <cmath>

namespace axode {

using Eigen::MatrixXd;
using Eigen::VectorXd;

namespace {

// Whether a row of the Jacobian is so much shorter than the longest one that rounding errors are all
// that is left of it. The factorization cannot tell, because every row may have another unit. The
// squares of the lengths are the diagonal of J M⁻¹ Jᵀ.
bool HasVanishingRow(const MatrixXd& a) {
  constexpr double kTolerance = 1e-10;
  if (a.size() == 0) return false;
  return a.diagonal().minCoeff() < kTolerance * kTolerance * a.diagonal().maxCoeff();
}

}  // namespace

template <int kOrder>
TaskDynamics<kOrder>::TaskDynamics(Eigen::Index rows, Eigen::Index nv,
                                   double min_distance_to_singularity)
    : min_distance_to_singularity_(min_distance_to_singularity),
      equation_(nv),
      jacobian_transposed_(MatrixXd::Zero(nv, rows)),
      inertia_(MatrixXd::Zero(rows, rows)),
      coriolis_(MatrixXd::Zero(rows, rows)),
      coupling_(MatrixXd::Zero(rows, nv)),
      gravity_(VectorXd::Zero(rows)),
      inverse_(MatrixXd::Zero(nv, rows)),
      mass_(nv),
      mobility_(rows),
      x_(MatrixXd::Zero(nv, rows)),
      a_(MatrixXd::Zero(rows, rows)),
      total_(MatrixXd::Zero(nv, rows)),
      sum_(rows, rows) {
  internal::Require(rows <= nv,
                    "TaskDynamics: a task cannot have more rows than the system has velocities");
  internal::Require(min_distance_to_singularity >= 0.0 && min_distance_to_singularity < 1.0,
                    "TaskDynamics: the smallest distance to a singularity has to be at least zero "
                    "and less than one");
}

// In terms of the coefficients of Taylor series, the product of two matrices A and B is Σ Aᵢ Bₖ₋ᵢ,
// and the rate of change of J is (k + 1) Jₖ₊₁. The solution of A X = B satisfies
// A₀ Xₖ = Bₖ - Σ Aᵢ Xₖ₋ᵢ, where the sum starts with i = 1.
template <int kOrder>
Status TaskDynamics<kOrder>::Compute() {
  const auto& m = equation_.m;
  const auto& c = equation_.c;
  const auto& g = equation_.g;
  const auto& jt = jacobian_transposed_;
  internal::Require(mass_.Compute(m[0]), internal::kSingularMassMatrix);
  x_[0] = jt[0];
  mass_.SolveLower(x_[0]);
  a_[0].noalias() = x_[0].transpose() * x_[0];
  const bool has_vanishing_row = HasVanishingRow(a_[0]);
  const bool has_independent_rows = mobility_.Compute(a_[0]) && !has_vanishing_row;
  // It is NaN if the Jacobian contains NaN
  distance_to_singularity_ =
      has_vanishing_row ? 0.0 : std::sqrt(mobility_.smallest_scaled_eigenvalue());
  if (!has_independent_rows || distance_to_singularity_ < min_distance_to_singularity_) {
    status_ = Status(
        "TaskDynamics: the rows of the Jacobian are not independent enough, as in and next to "
        "singular configurations, or they contain NaN");
    return status_;
  }
  mass_.SolveUpper(x_[0]);
  inertia_[0].setIdentity();
  mobility_.SolveLower(inertia_[0]);
  mobility_.SolveUpper(inertia_[0]);
  for (int k = 1; k <= kOrder; ++k) {
    x_[k] = jt[k];
    for (int i = 1; i <= k; ++i) x_[k].noalias() -= m[i] * x_[k - i];
    mass_.SolveLower(x_[k]);
    mass_.SolveUpper(x_[k]);
    a_[k].noalias() = jt[0].transpose() * x_[k];
    for (int i = 1; i <= k; ++i) a_[k].noalias() += jt[i].transpose() * x_[k - i];
    sum_.noalias() = a_[k] * inertia_[0];
    for (int i = 1; i < k; ++i) sum_.noalias() += a_[i] * inertia_[k - i];
    inertia_[k].setZero();
    inertia_[k].noalias() -= inertia_[0] * sum_;
  }

  for (int k = 0; k <= kOrder; ++k) {
    inverse_[k].noalias() = x_[0] * inertia_[k];
    for (int i = 1; i <= k; ++i) inverse_[k].noalias() += x_[i] * inertia_[k - i];
    total_[k].noalias() = c[0].transpose() * inverse_[k];
    for (int i = 1; i <= k; ++i) total_[k].noalias() += c[i].transpose() * inverse_[k - i];
    for (int i = 0; i <= k; ++i) {
      total_[k].noalias() -= (i + 1.0) * jt[i + 1] * inertia_[k - i];
    }
    coriolis_[k].noalias() = total_[0].transpose() * inverse_[k];
    for (int i = 1; i <= k; ++i) coriolis_[k].noalias() += total_[i].transpose() * inverse_[k - i];
    coupling_[k] = total_[k].transpose();
    for (int i = 0; i <= k; ++i) coupling_[k].noalias() -= coriolis_[i] * jt[k - i].transpose();
    gravity_[k].noalias() = inverse_[0].transpose() * g[k];
    for (int i = 1; i <= k; ++i) gravity_[k].noalias() += inverse_[i].transpose() * g[k - i];
  }
  Publish();
  status_ = Status();
  return status_;
}

template <int kOrder>
void TaskDynamics<kOrder>::ComputeForIdentity() {
  for (int k = 0; k <= kOrder; ++k) {
    inertia_[k] = equation_.m[k];
    coriolis_[k] = equation_.c[k];
    coupling_[k].setZero();
    gravity_[k] = equation_.g[k];
    inverse_[k].setZero();
  }
  inverse_[0].setIdentity();
  distance_to_singularity_ = 1.0;
  status_ = Status();
  Publish();
}

template <int kOrder>
void TaskDynamics<kOrder>::Publish() {
  inertia_.Publish();
  coriolis_.Publish();
  coupling_.Publish();
  gravity_.Publish();
  inverse_.Publish();
}

template class TaskDynamics<0>;
template class TaskDynamics<1>;
template class TaskDynamics<2>;
template class TaskDynamics<3>;

}  // namespace axode

#include "control/src/require_same_task.h"

#include <axode/control/tracking_control.h>
#include <axode/spatial/internal/require.h>
#include <overdot/matrix.h>

#include <Eigen/Core>

namespace axode {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;

namespace internal {

template <int kOrder>
TrackingLaw<kOrder>::TrackingLaw(Index rows, Index nv)
    : inertia_(MatrixXd(rows, rows)),
      coriolis_matrix_(MatrixXd(rows, rows)),
      coupling_matrix_(MatrixXd(rows, nv)),
      gravity_force_(VectorXd(rows)),
      jacobian_inverse_(MatrixXd(nv, rows)),
      jacobian_(MatrixXd(rows, nv)),
      error_(VectorXd(rows)),
      reference_velocity_(VectorXd(rows)),
      reference_acceleration_(VectorXd(rows)),
      v_(VectorXd(nv)),
      others_(VectorXd(nv)),
      stiffness_(rows, rows),
      damping_(rows, rows),
      velocity_(VectorXd(rows)),
      spring_and_damper_(VectorXd(rows)),
      torques_(VectorXd::Zero(nv)) {}

template <int kOrder>
void TrackingLaw<kOrder>::ComputeTerms() {
  for (int k = 0; k <= kOrder; ++k) {
    velocity_[k].setZero();
    for (int i = 0; i <= k; ++i) velocity_[k].noalias() += jacobian_[i] * v_[k - i];
    spring_and_damper_[k].noalias() = stiffness_ * error_[k];
    spring_and_damper_[k].noalias() += damping_ * velocity_[k];
    spring_and_damper_[k].noalias() -= damping_ * reference_velocity_[k];
  }
}

template <int kOrder>
void TrackingLaw<kOrder>::ComputeForce(const Vectors& a, const Vectors& b, Vectors& force) const {
  for (int k = 0; k <= kOrder; ++k) {
    force[k] = gravity_force_[k];
    for (int i = 0; i <= k; ++i) {
      force[k].noalias() += inertia_[i] * a[k - i];
      force[k].noalias() += coriolis_matrix_[i] * b[k - i];
      force[k].noalias() += coupling_matrix_[i] * v_[k - i];
    }
  }
}

template <int kOrder>
void TrackingLaw<kOrder>::ComputeTorques(Vectors& force) {
  for (int k = 0; k <= kOrder; ++k) {
    for (int i = 0; i <= k; ++i) {
      force[k].noalias() -= jacobian_inverse_[i].transpose() * others_[k - i];
    }
    torques_[k].setZero();
    for (int i = 0; i <= k; ++i) torques_[k].noalias() += jacobian_[i].transpose() * force[k - i];
  }
  // The velocity is not needed any more
  RequireSameTask(jacobian_inverse_[0], jacobian_[0], torques_[0], force[0], velocity_[0]);
  for (int k = 0; k <= kOrder; ++k) {
    torques_[k] += others_[k];
    RequireFinite(torques_[k]);
  }
  torques_.Publish();
}

template class TrackingLaw<0>;
template class TrackingLaw<1>;
template class TrackingLaw<2>;
template class TrackingLaw<3>;

}  // namespace internal

template <int kOrder>
PdPlus<kOrder>::PdPlus(Index rows, Index nv) : law_(rows, nv), force_(VectorXd(rows)) {}

template <int kOrder>
void PdPlus<kOrder>::Compute() {
  law_.ComputeForce(law_.reference_acceleration(), law_.reference_velocity(), force_);
  for (int k = 0; k <= kOrder; ++k) force_[k] -= law_.spring_and_damper()[k];
  law_.ComputeTorques(force_);
}

template <int kOrder>
FeedbackLinearization<kOrder>::FeedbackLinearization(Index rows, Index nv)
    : law_(rows, nv),
      desired_inertia_(rows, rows),
      decomposition_(rows),
      acceleration_(VectorXd(rows)),
      force_(VectorXd(rows)) {}

template <int kOrder>
void FeedbackLinearization<kOrder>::Compute() {
  internal::Require(overdot::IsSymmetric(desired_inertia_),
                    "FeedbackLinearization: the desired inertia is not symmetric or contains NaN");
  internal::Require(decomposition_.Compute(desired_inertia_),
                    "FeedbackLinearization: the desired inertia is not positive definite");
  for (int k = 0; k <= kOrder; ++k) {
    VectorXd& a = acceleration_[k];
    a = -law_.spring_and_damper()[k];
    decomposition_.SolveLower(a);
    decomposition_.SolveUpper(a);
    a += law_.reference_acceleration()[k];
  }
  law_.ComputeForce(acceleration_, law_.velocity(), force_);
  law_.ComputeTorques(force_);
}

template class PdPlus<0>;
template class PdPlus<1>;
template class PdPlus<2>;
template class PdPlus<3>;
template class FeedbackLinearization<0>;
template class FeedbackLinearization<1>;
template class FeedbackLinearization<2>;
template class FeedbackLinearization<3>;

}  // namespace axode

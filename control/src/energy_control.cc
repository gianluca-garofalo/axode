#include "control/src/require_same_task.h"

#include <axode/control/energy_control.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/spatial/internal/require.h>

#include <Eigen/Core>

namespace axode {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;

namespace internal {

template <int kOrder>
RegulationLaw<kOrder>::RegulationLaw(Index rows, Index nv)
    : coupling_matrix_(MatrixXd(rows, nv)),
      gravity_force_(VectorXd(rows)),
      jacobian_inverse_(MatrixXd(nv, rows)),
      jacobian_(MatrixXd(rows, nv)),
      error_(VectorXd(rows)),
      v_(VectorXd(nv)),
      stiffness_(rows, rows),
      damping_(rows, rows),
      velocity_(VectorXd(rows)),
      free_velocity_(VectorXd(nv)),
      torques_(VectorXd::Zero(nv)) {}

template <int kOrder>
void RegulationLaw<kOrder>::ComputeVelocities() {
  for (VectorXd& velocity : velocity_) {  // is still that of the reference
    Require(
        velocity.isZero(0.0),
        "energy control: the reference of the task moves, or it is NaN; for a moving reference, "
        "there is PdPlus");
    velocity.setZero();
  }
  for (int k = 0; k <= kOrder; ++k) {
    for (int i = 0; i <= k; ++i) velocity_[k].noalias() += jacobian_[i] * v_[k - i];
  }
  for (int k = 0; k <= kOrder; ++k) {
    free_velocity_[k] = v_[k];
    for (int i = 0; i <= k; ++i) {
      free_velocity_[k].noalias() -= jacobian_inverse_[i] * velocity_[k - i];
    }
  }
}

// With the projection P = I - J̄ J onto the free motions, n = P v, the torques are
//
//     τ = Jᵀ (F + p + κ v - D ẋ - K x - a |n|² ẋ) + Pᵀ (f + a |ẋ|² n) - κᵀ ẋ
//
// for the arguments F and f. The transfer of energy has the power -a |n|² |ẋ|² + a |ẋ|² |n|² = 0.
// The forces that cancel the coupling have the power ẋᵀ κ v - vᵀ κᵀ ẋ = 0.
template <int kOrder>
void RegulationLaw<kOrder>::ComputeTorques(double transfer_gain, Vectors& force,
                                           Vectors& free_torques) {
  const Vectors& dx = velocity_;
  const Vectors& n = free_velocity_;
  Taylor<double, kOrder> dx_squared(0.0);
  Taylor<double, kOrder> n_squared(0.0);
  for (int k = 0; k <= kOrder; ++k) {
    for (int i = 0; i <= k; ++i) {
      dx_squared[k] += dx[i].dot(dx[k - i]);
      n_squared[k] += n[i].dot(n[k - i]);
    }
  }
  for (int k = 0; k <= kOrder; ++k) {
    force[k] += gravity_force_[k];
    force[k].noalias() -= damping_ * dx[k];
    force[k].noalias() -= stiffness_ * error_[k];
    for (int i = 0; i <= k; ++i) {
      force[k].noalias() += coupling_matrix_[i] * v_[k - i];
      force[k] -= transfer_gain * n_squared[i] * dx[k - i];
      free_torques[k] += transfer_gain * dx_squared[i] * n[k - i];
    }
  }
  for (int k = 0; k <= kOrder; ++k) {
    for (int i = 0; i <= k; ++i) {
      force[k].noalias() -= jacobian_inverse_[i].transpose() * free_torques[k - i];
    }
  }
  for (int k = 0; k <= kOrder; ++k) {
    torques_[k].setZero();
    for (int i = 0; i <= k; ++i) torques_[k].noalias() += jacobian_[i].transpose() * force[k - i];
  }
  RequireSameTask(jacobian_inverse_[0], jacobian_[0], torques_[0], force[0], error_[0]);
  for (int k = 0; k <= kOrder; ++k) {
    torques_[k] += free_torques[k];
    for (int i = 0; i <= k; ++i) {
      torques_[k].noalias() -= coupling_matrix_[i].transpose() * dx[k - i];
    }
    RequireFinite(torques_[k]);
  }
  torques_.Publish();
}

template class RegulationLaw<0>;
template class RegulationLaw<1>;
template class RegulationLaw<2>;
template class RegulationLaw<3>;

}  // namespace internal

template <int kOrder>
TaskRegulation<kOrder>::TaskRegulation(Index rows, Index nv)
    : law_(rows, nv),
      passive_torques_(VectorXd(nv)),
      force_(VectorXd(rows)),
      free_torques_(VectorXd(nv)) {}

template <int kOrder>
void TaskRegulation<kOrder>::Compute(double transfer_gain) {
  for (int k = 0; k <= kOrder; ++k) {
    force_[k].setZero();
    for (int i = 0; i <= k; ++i) {
      force_[k].noalias() -= law_.jacobian_inverse()[i].transpose() * passive_torques_[k - i];
    }
    free_torques_[k].setZero();
  }
  law_.ComputeTorques(transfer_gain, force_, free_torques_);
}

template <int kOrder>
EnergyControl<kOrder>::EnergyControl(Index rows, Index nv)
    : law_(rows, nv),
      mass_matrix_(MatrixXd(nv, nv)),
      gradient_(VectorXd(nv)),
      force_(VectorXd(rows)),
      free_torques_(VectorXd(nv)),
      momentum_(nv) {}

template <int kOrder>
void EnergyControl<kOrder>::Compute(const EnergySettings& settings) {
  const auto& v = law_.v();
  internal::Taylor<double, kOrder> energy;
  for (int k = 0; k <= kOrder; ++k) energy[k] = internal::CoefficientOf(energy_, k);
  for (int k = 0; k <= kOrder; ++k) {
    momentum_.setZero();
    for (int i = 0; i <= k; ++i) momentum_.noalias() += mass_matrix_[i] * v[k - i];
    for (int i = 0; i + k <= kOrder; ++i) energy[i + k] += 0.5 * v[i].dot(momentum_);
  }
  for (int k = 0; k <= kOrder; ++k) internal::SetCoefficient(energy_, k, energy[k]);

  // The torques for the free motions already compensate gravity, and those for the task always do
  energy[0] -= settings.desired_energy;
  for (int k = 0; k <= kOrder; ++k) {
    force_[k].setZero();
    free_torques_[k] -= gradient_[k];
    for (int i = 0; i <= k; ++i) {
      free_torques_[k] -= settings.energy_gain * energy[i] * law_.free_velocity()[k - i];
    }
  }
  law_.ComputeTorques(settings.transfer_gain, force_, free_torques_);
}

template class TaskRegulation<0>;
template class TaskRegulation<1>;
template class TaskRegulation<2>;
template class TaskRegulation<3>;
template class EnergyControl<0>;
template class EnergyControl<1>;
template class EnergyControl<2>;
template class EnergyControl<3>;

}  // namespace axode

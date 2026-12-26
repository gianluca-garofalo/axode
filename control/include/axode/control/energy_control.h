/// @file
/// Control laws that keep a task at rest while the system goes on moving in all other directions,
/// for example to swing or to hop periodically.
///
/// The task is a `TrackingTask` whose reference does not move. Its error `x` has the velocity
/// `ẋ = J v`, and the velocity of the system is the sum of two parts:
///
///     v = J̄ ẋ + n,  where J n = 0
///
/// The part `n` belongs to the free motions, which the task does not see. The kinetic energy is
/// the sum of those of both parts.
///
/// The system needs a motor for each velocity. Free motions do not mean joints without a motor.
#ifndef AXODE_CONTROL_ENERGY_CONTROL_H_
#define AXODE_CONTROL_ENERGY_CONTROL_H_

#include <axode/control/potential.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>

#include <Eigen/Core>

namespace axode {

namespace internal {

/// What the control laws of this file have in common: a spring and a damper hold the task, and the
/// motions of the task and the free motions do not influence each other.
template <int kOrder>
class RegulationLaw {
 public:
  using Matrices = Taylor<Eigen::MatrixXd, kOrder>;
  using Vectors = Taylor<Eigen::VectorXd, kOrder>;

  RegulationLaw(Eigen::Index rows, Eigen::Index nv);

  /// Copies the arguments, and evaluates the velocities.
  template <int kDynamics, int kTask, typename Velocity, typename Stiffness, typename Damping>
  void Prepare(const TaskDynamics<kDynamics>& dynamics, const TrackingTask<kTask>& task,
               const Eigen::MatrixBase<Velocity>& v, const Eigen::EigenBase<Stiffness>& stiffness,
               const Eigen::EigenBase<Damping>& damping) {
    static_assert(kDynamics >= kOrder, "the TaskDynamics know too few time derivatives");
    static_assert(kTask >= kOrder, "the TrackingTask knows too few time derivatives");
    Require(dynamics.rows() == rows() && dynamics.nv() == nv(),
            "energy control: the TaskDynamics have another size than the control law");
    Require(dynamics.status().ok(),
            "energy control: the TaskDynamics are not up to date, because Update has not been "
            "called or "
            "has failed; look at the Status that it returns");
    Require(task.rows() == rows() && task.nv() == nv(),
            "energy control: the TrackingTask has another size than the control law");
    RequireSize(v, nv(), "energy control: the velocity");
    RequireSize(stiffness, rows(), rows(), "energy control: the stiffness");
    RequireSize(damping, rows(), rows(), "energy control: the damping");
    CopyCoefficients(dynamics.coupling_matrix(), coupling_matrix_);
    CopyCoefficients(dynamics.gravity_force(), gravity_force_);
    CopyCoefficients(dynamics.jacobian_inverse(), jacobian_inverse_);
    CopyCoefficients(task.jacobian(), jacobian_);
    CopyCoefficients(task.error(), error_);
    CopyCoefficients(task.reference_velocity(), velocity_);
    CopyCoefficients(v, v_);
    stiffness_ = stiffness;
    damping_ = damping;
    ComputeVelocities();
  }

  [[nodiscard]] Eigen::Index rows() const { return jacobian_[0].rows(); }
  [[nodiscard]] Eigen::Index nv() const { return jacobian_[0].cols(); }

  /// `J̄`
  [[nodiscard]] const Matrices& jacobian_inverse() const { return jacobian_inverse_; }
  /// `v`
  [[nodiscard]] const Vectors& v() const { return v_; }
  /// `n`
  [[nodiscard]] const Vectors& free_velocity() const { return free_velocity_; }

  /// Computes the torques from a force on the task and torques for the free motions, after adding
  /// everything to both that the control laws have in common.
  void ComputeTorques(double transfer_gain, Vectors& force, Vectors& free_torques);
  [[nodiscard]] const VectorWith<kOrder>& torques() const { return torques_.numbers(); }

 private:
  void ComputeVelocities();

  // Arguments
  Matrices coupling_matrix_;
  Vectors gravity_force_;
  Matrices jacobian_inverse_;
  Matrices jacobian_;
  Vectors error_;
  Vectors v_;
  Eigen::MatrixXd stiffness_;
  Eigen::MatrixXd damping_;
  // Results
  Vectors velocity_;  // of the task
  Vectors free_velocity_;
  Result<Eigen::VectorXd, kOrder> torques_;
};

}  // namespace internal

/// Keeps a task at rest and leaves the free motions to the natural dynamics of the system, with
/// `kOrder` time derivatives of the torques.
///
/// With the columns of `Z` as an orthonormal basis of the free motions, `n = Z ν`, the closed loop
/// is
///
///     Λ ẍ + (μ + D + a |ν|²) ẋ + K x = 0
///     Zᵀ M Z ν̇ + (C_ν - a |ẋ|²) ν + Zᵀ (g - τₚ) = 0
///
/// where `C_ν = Zᵀ (C Z + M Ż)`. The terms with the gain `a` transfer the energy of the task to the
/// free motions, without loss. The passive torques `τₚ` act on the system in addition to the
/// result, for example those of springs in the joints. The control law compensates them, and
/// gravity, as far as they concern the task.
///
/// @code
/// axode::TaskRegulation regulation(3, nv);
/// // In every cycle
/// task.Clear();
/// TrackPoint(foot, overdot::Constant(foothold), task);
/// Check(task_dynamics.Update(equation, task.jacobian()));
/// regulation.Update(task_dynamics, task, v, stiffness, damping);
/// robot.SendTorques(regulation.torques());
/// @endcode
///
/// All of this is only true if `Ṁ - 2 C` is skew-symmetric.
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
template <int kOrder = 0>
class TaskRegulation {
  static_assert(0 <= kOrder && kOrder <= 3,
                "TaskRegulation is available with up to three time derivatives");

 public:
  /// For a task with the given number of rows, and a system with `nv` velocities.
  TaskRegulation(Eigen::Index rows, Eigen::Index nv);

  /// The stiffness and the damping can be any matrices, for example `gains.asDiagonal()`. Throws
  /// `std::invalid_argument` if the reference of the task moves, or if the dynamics do not belong
  /// to the Jacobian of the task.
  template <int kDynamics, int kTask, typename Velocity, typename Stiffness, typename Damping,
            typename Passive>
  void Update(const TaskDynamics<kDynamics>& dynamics, const TrackingTask<kTask>& task,
              const Eigen::MatrixBase<Velocity>& v, const Eigen::EigenBase<Stiffness>& stiffness,
              const Eigen::EigenBase<Damping>& damping,
              const Eigen::MatrixBase<Passive>& passive_torques, double transfer_gain = 0.0) {
    internal::RequireSize(passive_torques, law_.nv(),
                          "TaskRegulation: the vector of passive torques");
    law_.Prepare(dynamics, task, v, stiffness, damping);
    internal::CopyCoefficients(passive_torques, passive_torques_);
    Compute(transfer_gain);
  }
  /// The same without passive torques.
  template <int kDynamics, int kTask, typename Velocity, typename Stiffness, typename Damping>
  void Update(const TaskDynamics<kDynamics>& dynamics, const TrackingTask<kTask>& task,
              const Eigen::MatrixBase<Velocity>& v, const Eigen::EigenBase<Stiffness>& stiffness,
              const Eigen::EigenBase<Damping>& damping, double transfer_gain = 0.0) {
    Update(dynamics, task, v, stiffness, damping, VectorWith<kOrder>::Zero(law_.nv()),
           transfer_gain);
  }

  /// Result of the last update, or zero before the first one.
  [[nodiscard]] const VectorWith<kOrder>& torques() const { return law_.torques(); }

 private:
  void Compute(double transfer_gain);

  internal::RegulationLaw<kOrder> law_;
  internal::Taylor<Eigen::VectorXd, kOrder> passive_torques_;
  internal::Taylor<Eigen::VectorXd, kOrder> force_;  // on the task
  internal::Taylor<Eigen::VectorXd, kOrder> free_torques_;
};

/// The energy that `EnergyControl` gives to a system, and how fast.
struct EnergySettings {
  double desired_energy = 0.0;  ///< `H_d`
  double energy_gain = 0.0;     ///< `d`: how fast the energy approaches the desired one
  double transfer_gain = 0.0;   ///< `a`: how fast the free motions take the energy of the task
};

/// Keeps a task at rest while the system oscillates with a given energy in all other directions,
/// with `kOrder` time derivatives of the torques.
///
/// Gravity is replaced by a potential `U` of your choice. The energy `H = ½ vᵀ M v + U` approaches
/// the desired one, `H_d`, because of a damping that depends on it and is negative if there is too
/// little energy. In terms of `TaskRegulation`, the closed loop is
///
///     Λ ẍ + (μ + D + a |ν|²) ẋ + K x = 0
///     Zᵀ M Z ν̇ + (C_ν + d (H - H_d) - a |ẋ|²) ν + Zᵀ ∂U = 0
///
/// If one direction is free and the potential has a minimum along it, the result is a periodic
/// motion. The system must not start at rest in this minimum.
///
/// @code
/// axode::EnergyControl control(3, nv);
/// axode::Potential potential(nv);
/// // In every cycle
/// potential.Clear();
/// AddSpring(height, height_jacobian, spring_stiffness, potential);
/// control.Update(task_dynamics, task, v, stiffness, damping, equation, potential,
///                {.desired_energy = 2.0, .energy_gain = 0.3});
/// robot.SendTorques(control.torques());
/// @endcode
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
template <int kOrder = 0>
class EnergyControl {
  static_assert(0 <= kOrder && kOrder <= 3,
                "EnergyControl is available with up to three time derivatives");

 public:
  /// For a task with the given number of rows, and a system with `nv` velocities.
  EnergyControl(Eigen::Index rows, Eigen::Index nv);

  /// See `TaskRegulation`. The dynamics of the task have to belong to the given equation of motion.
  template <int kDynamics, int kTask, typename Velocity, typename Stiffness, typename Damping,
            int kEquation, int kPotential>
  void Update(const TaskDynamics<kDynamics>& dynamics, const TrackingTask<kTask>& task,
              const Eigen::MatrixBase<Velocity>& v, const Eigen::EigenBase<Stiffness>& stiffness,
              const Eigen::EigenBase<Damping>& damping, const EquationOfMotion<kEquation>& equation,
              const Potential<kPotential>& potential, const EnergySettings& settings) {
    static_assert(kEquation >= kOrder, "the equation of motion knows too few time derivatives");
    static_assert(kPotential >= kOrder, "the Potential knows too few time derivatives");
    const Eigen::Index nv = law_.nv();
    internal::RequireSize(equation.mass_matrix, nv, nv, "EnergyControl: the mass matrix");
    internal::RequireSize(equation.gravity_torques, nv,
                          "EnergyControl: the vector of gravity torques");
    internal::RequireSize(potential.gradient(), nv, "EnergyControl: the gradient of the potential");
    law_.Prepare(dynamics, task, v, stiffness, damping);
    internal::CopyCoefficients(equation.mass_matrix, mass_matrix_);
    internal::CopyCoefficients(equation.gravity_torques, free_torques_);
    internal::CopyCoefficients(potential.gradient(), gradient_);
    for (int k = 0; k <= kOrder; ++k) {
      internal::SetCoefficient(energy_, k, internal::CoefficientOf(potential.value(), k));
    }
    Compute(settings);
  }

  /// Result of the last update, or zero before the first one.
  [[nodiscard]] const VectorWith<kOrder>& torques() const { return law_.torques(); }
  /// The energy `H` at the last update.
  [[nodiscard]] const NumberWith<kOrder>& energy() const { return energy_; }

 private:
  void Compute(const EnergySettings& settings);

  internal::RegulationLaw<kOrder> law_;
  internal::Taylor<Eigen::MatrixXd, kOrder> mass_matrix_;
  internal::Taylor<Eigen::VectorXd, kOrder> gradient_;
  internal::Taylor<Eigen::VectorXd, kOrder> force_;  // on the task
  internal::Taylor<Eigen::VectorXd, kOrder> free_torques_;
  Eigen::VectorXd momentum_;
  NumberWith<kOrder> energy_ = NumberWith<kOrder>(0.0);
};

extern template class TaskRegulation<0>;
extern template class TaskRegulation<1>;
extern template class TaskRegulation<2>;
extern template class TaskRegulation<3>;
extern template class EnergyControl<0>;
extern template class EnergyControl<1>;
extern template class EnergyControl<2>;
extern template class EnergyControl<3>;

}  // namespace axode

#endif  // AXODE_CONTROL_ENERGY_CONTROL_H_

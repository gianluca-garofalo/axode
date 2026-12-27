/// @file
/// Control laws that make a task follow its reference.
///
/// If a robot has more joints than its task has rows, there are motions that the task does not see.
/// The control laws do not even compensate gravity for them, so an elbow, for example, can fall
/// down while the hand follows its path. Their last argument `others` takes care of this: these
/// generalized forces act on all motions that are left free, without any influence on the task.
/// They should contain at least gravity compensation and a damper in every joint:
///
/// @code
/// others = equation.gravity_torques - joint_damping.cwiseProduct(v);
/// @endcode
///
/// A joint that moves little inertia, such as the last one of a wrist, only permits a weak damper:
/// with the time step `h` of the controller, a damping above `inertia / h` lets it vibrate. A
/// spring `-joint_stiffness * (q - q_d)` can also pull the joints towards a preferred posture, as
/// far as the task permits it.
///
/// All of this is for systems with a motor for each velocity. The base of a legged or flying robot
/// has none. For such robots, solve an optimization problem in every cycle, see `LinearConstraints`
/// and `QuadraticCost`.
#ifndef AXODE_CONTROL_TRACKING_CONTROL_H_
#define AXODE_CONTROL_TRACKING_CONTROL_H_

#include <axode/control/tracking_task.h>
#include <axode/mechanics/internal/cholesky.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <overdot/views.h>

#include <Eigen/Core>

namespace axode {

namespace internal {

/// What the control laws of this file have in common: they choose a force `F` on the task, and this
/// class provides everything that it depends on.
template <int kOrder>
class TrackingLaw {
 public:
  using Matrices = Taylor<Eigen::MatrixXd, kOrder>;
  using Vectors = Taylor<Eigen::VectorXd, kOrder>;

  TrackingLaw(Eigen::Index rows, Eigen::Index nv);

  /// Throws `std::invalid_argument` if there are motions that the task does not see.
  void RequireNoFreeMotions() const {
    Require(rows() >= nv(),
            "tracking control: there are motions that the task does not determine, so the last "
            "argument is missing: torques for these motions, such as gravity compensation and "
            "damping");
  }

  /// Copies the arguments, and evaluates the terms that all control laws need.
  template <int kDynamics, int kTask, typename Velocity, typename Stiffness, typename Damping,
            typename Others>
  void Prepare(const TaskDynamics<kDynamics>& dynamics, const TrackingTask<kTask>& task,
               const Eigen::MatrixBase<Velocity>& v, const Eigen::EigenBase<Stiffness>& stiffness,
               const Eigen::EigenBase<Damping>& damping, const Eigen::MatrixBase<Others>& others) {
    static_assert(kDynamics >= kOrder, "the TaskDynamics know too few time derivatives");
    static_assert(
        kTask > kOrder,
        "the control laws need the acceleration of the reference, so the TrackingTask has "
        "to know one time derivative more than the torques");
    Require(dynamics.rows() == rows() && dynamics.nv() == nv(),
            "tracking control: the TaskDynamics have another size than the control law");
    Require(dynamics.status().ok(),
            "tracking control: the TaskDynamics are not up to date, because Update has not been "
            "called or "
            "has failed; look at the Status that it returns");
    Require(task.rows() == rows() && task.nv() == nv(),
            "tracking control: the TrackingTask has another size than the control law");
    RequireSize(v, nv(), "tracking control: the velocity");
    RequireSize(stiffness, rows(), rows(), "tracking control: the stiffness");
    RequireSize(damping, rows(), rows(), "tracking control: the damping");
    RequireSize(others, nv(), "tracking control: the vector of other torques");
    CopyCoefficients(dynamics.inertia(), inertia_);
    CopyCoefficients(dynamics.coriolis_matrix(), coriolis_matrix_);
    CopyCoefficients(dynamics.coupling_matrix(), coupling_matrix_);
    CopyCoefficients(dynamics.gravity_force(), gravity_force_);
    CopyCoefficients(dynamics.jacobian_inverse(), jacobian_inverse_);
    CopyCoefficients(task.jacobian(), jacobian_);
    CopyCoefficients(task.error(), error_);
    CopyCoefficients(task.reference_velocity(), reference_velocity_);
    CopyCoefficients(overdot::views::Dt(task.reference_velocity()), reference_acceleration_);
    CopyCoefficients(v, v_);
    CopyCoefficients(others, others_);
    stiffness_ = stiffness;
    damping_ = damping;
    ComputeTerms();
  }

  [[nodiscard]] Eigen::Index rows() const { return jacobian_[0].rows(); }
  [[nodiscard]] Eigen::Index nv() const { return jacobian_[0].cols(); }

  /// The velocity `ẋ = J v` of the task.
  [[nodiscard]] const Vectors& velocity() const { return velocity_; }
  /// `r` and its rate of change `ṙ`.
  [[nodiscard]] const Vectors& reference_velocity() const { return reference_velocity_; }
  [[nodiscard]] const Vectors& reference_acceleration() const { return reference_acceleration_; }
  /// `D (ẋ - r) + K e`
  [[nodiscard]] const Vectors& spring_and_damper() const { return spring_and_damper_; }

  /// The force `Λ a + μ b + κ v + p` for the vectors `a` and `b`.
  void ComputeForce(const Vectors& a, const Vectors& b, Vectors& force) const;
  /// Turns the force into torques, and adds the other ones without changing it.
  void ComputeTorques(Vectors& force);
  [[nodiscard]] const VectorWith<kOrder>& torques() const { return torques_.numbers(); }

 private:
  void ComputeTerms();

  // Arguments
  Matrices inertia_;
  Matrices coriolis_matrix_;
  Matrices coupling_matrix_;
  Vectors gravity_force_;
  Matrices jacobian_inverse_;
  Matrices jacobian_;
  Vectors error_;
  Vectors reference_velocity_;
  Vectors reference_acceleration_;
  Vectors v_;
  Vectors others_;
  Eigen::MatrixXd stiffness_;
  Eigen::MatrixXd damping_;
  // Results
  Vectors velocity_;
  Vectors spring_and_damper_;
  Result<Eigen::VectorXd, kOrder> torques_;
};

}  // namespace internal

/// Passivity-based tracking, known as PD+ (B. Paden and R. Panja, 1988), with `kOrder` time
/// derivatives of the torques.
///
/// The task behaves like a mass that is attached to its reference by a spring and a damper. With
/// its relative velocity `w = J v - r` and external torques `τ_ext`, the closed loop is
///
///     Λ ẇ + (μ + D) w + K e = J̄ᵀ τ_ext
///
/// The inertia of the system is left as it is. This makes the law robust, and safe in contact with
/// the environment: only the external torques can increase the energy of this mass and its spring.
/// The error vanishes for all positive definite `K` and `D`; see also `DampingDesign`. All of this
/// needs a `K e` that is the gradient of an energy, which is always true for coordinates. For
/// poses, see `TrackPose`. It also needs a constant `K`: a spring that becomes stiffer while it is
/// stretched gains energy.
///
/// @code
/// axode::PdPlus control(6, nv);
/// // In every cycle, after updating the task and its dynamics
/// control.Update(task_dynamics, task, v, stiffness, damping, others);
/// robot.SendTorques(control.torques());
/// @endcode
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
template <int kOrder = 0>
class PdPlus {
  static_assert(0 <= kOrder && kOrder <= 3,
                "PdPlus is available with up to three time derivatives");

 public:
  /// For a task with the given number of rows, and a system with `nv` velocities.
  PdPlus(Eigen::Index rows, Eigen::Index nv);

  /// The stiffness and the damping can be any matrices, for example `gains.asDiagonal()`. The
  /// torques `others` act on the motions that the task does not see. Throws `std::invalid_argument`
  /// if the dynamics do not belong to the Jacobian of the task.
  template <int kDynamics, int kTask, typename Velocity, typename Stiffness, typename Damping,
            typename Others>
  void Update(const TaskDynamics<kDynamics>& dynamics, const TrackingTask<kTask>& task,
              const Eigen::MatrixBase<Velocity>& v, const Eigen::EigenBase<Stiffness>& stiffness,
              const Eigen::EigenBase<Damping>& damping, const Eigen::MatrixBase<Others>& others) {
    law_.Prepare(dynamics, task, v, stiffness, damping, others);
    Compute();
  }
  /// The same for a task that determines the whole motion, so that there are no others. Throws
  /// `std::invalid_argument` if it has fewer rows than the system has velocities.
  template <int kDynamics, int kTask, typename Velocity, typename Stiffness, typename Damping>
  void Update(const TaskDynamics<kDynamics>& dynamics, const TrackingTask<kTask>& task,
              const Eigen::MatrixBase<Velocity>& v, const Eigen::EigenBase<Stiffness>& stiffness,
              const Eigen::EigenBase<Damping>& damping) {
    law_.RequireNoFreeMotions();
    Update(dynamics, task, v, stiffness, damping, VectorWith<kOrder>::Zero(law_.nv()));
  }

  /// Result of the last update, or zero before the first one.
  [[nodiscard]] const VectorWith<kOrder>& torques() const { return law_.torques(); }

 private:
  void Compute();

  internal::TrackingLaw<kOrder> law_;
  internal::Taylor<Eigen::VectorXd, kOrder> force_;  // on the task
};

/// Tracking by feedback linearization (B. Siciliano et al., "Robotics"), with `kOrder` time
/// derivatives of the torques.
///
/// Cancels the dynamics of the task and replaces them by a linear system with the inertia `Λ_d`:
///
///     Λ_d ẇ + D w + K e = Λ_d Λ⁻¹ J̄ᵀ τ_ext
///
/// The desired inertia can be diagonal, for example, so that the rows of the task do not influence
/// each other. In return, the law is more sensitive to errors of the model than `PdPlus`, whose
/// arguments it shares.
///
/// Without a sensor, an external force `f` on the task counts as `Λ_d Λ⁻¹ f`. If a sensor measures
/// it, these torques turn the right-hand side into `f` itself:
///
/// @code
/// const MatrixXd& inertia = task_dynamics.inertia();
/// torques = control.torques() + jacobian.transpose() * (inertia * desired.llt().solve(f) - f);
/// @endcode
///
/// Only the sum `C v + g` of the equation of motion matters here. If a library provides nothing but
/// this sum, make the equation of motion from the plain mass matrix, a zero matrix and the sum.
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
template <int kOrder = 0>
class FeedbackLinearization {
  static_assert(0 <= kOrder && kOrder <= 3,
                "FeedbackLinearization is available with up to three time derivatives");

 public:
  /// For a task with the given number of rows, and a system with `nv` velocities.
  FeedbackLinearization(Eigen::Index rows, Eigen::Index nv);

  /// See `PdPlus`. In addition, throws `std::invalid_argument` if `Λ_d` is not symmetric and
  /// positive definite.
  template <int kDynamics, int kTask, typename Velocity, typename Inertia, typename Stiffness,
            typename Damping, typename Others>
  void Update(const TaskDynamics<kDynamics>& dynamics, const TrackingTask<kTask>& task,
              const Eigen::MatrixBase<Velocity>& v,
              const Eigen::EigenBase<Inertia>& desired_inertia,
              const Eigen::EigenBase<Stiffness>& stiffness,
              const Eigen::EigenBase<Damping>& damping, const Eigen::MatrixBase<Others>& others) {
    internal::RequireSize(desired_inertia, law_.rows(), law_.rows(),
                          "FeedbackLinearization: the desired inertia");
    law_.Prepare(dynamics, task, v, stiffness, damping, others);
    desired_inertia_ = desired_inertia;
    Compute();
  }
  /// The same for a task that determines the whole motion, so that there are no others. Throws
  /// `std::invalid_argument` if it has fewer rows than the system has velocities.
  template <int kDynamics, int kTask, typename Velocity, typename Inertia, typename Stiffness,
            typename Damping>
  void Update(const TaskDynamics<kDynamics>& dynamics, const TrackingTask<kTask>& task,
              const Eigen::MatrixBase<Velocity>& v,
              const Eigen::EigenBase<Inertia>& desired_inertia,
              const Eigen::EigenBase<Stiffness>& stiffness,
              const Eigen::EigenBase<Damping>& damping) {
    law_.RequireNoFreeMotions();
    Update(dynamics, task, v, desired_inertia, stiffness, damping,
           VectorWith<kOrder>::Zero(law_.nv()));
  }

  /// Result of the last update, or zero before the first one.
  [[nodiscard]] const VectorWith<kOrder>& torques() const { return law_.torques(); }

 private:
  void Compute();

  internal::TrackingLaw<kOrder> law_;
  Eigen::MatrixXd desired_inertia_;
  internal::Cholesky decomposition_;                        // of the desired inertia
  internal::Taylor<Eigen::VectorXd, kOrder> acceleration_;  // of the task
  internal::Taylor<Eigen::VectorXd, kOrder> force_;         // on the task
};

extern template class PdPlus<0>;
extern template class PdPlus<1>;
extern template class PdPlus<2>;
extern template class PdPlus<3>;
extern template class FeedbackLinearization<0>;
extern template class FeedbackLinearization<1>;
extern template class FeedbackLinearization<2>;
extern template class FeedbackLinearization<3>;

}  // namespace axode

#endif  // AXODE_CONTROL_TRACKING_CONTROL_H_

/// @file
/// The dynamics of a system as seen by a task.
#ifndef AXODE_MECHANICS_TASK_DYNAMICS_H_
#define AXODE_MECHANICS_TASK_DYNAMICS_H_

#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/internal/cholesky.h>
#include <axode/mechanics/internal/equation_coefficients.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <overdot/order.h>

#include <Eigen/Core>

namespace axode {

/// Equation of motion of a task with the velocity `ẋ = J v`:
///
///     Λ ẍ + μ ẋ + κ v + p = F,  where F = J̄ᵀ τ
///
/// The generalized forces `τ = Jᵀ F` act on the task like the force `F`, because `J J̄ = I`.
///
/// The term `κ v` contains the influence of the motions that the task does not see: it is zero for
/// `v = J̄ ẋ`. If the task determines the whole motion of the system, `κ` is zero. `Λ̇ - 2 μ` is
/// skew-symmetric like `Ṁ - 2 C`.
///
/// @code
/// axode::TaskDynamics task_dynamics(6, nv, 0.02);
/// // In every cycle
/// const axode::Status status = task_dynamics.Update(equation, task.jacobian());
/// @endcode
///
/// All of this needs a Jacobian whose rows are independent. Close to a singular configuration, for
/// example if an arm is almost stretched out, `Λ` and the torques of the control laws become huge.
/// `distance_to_singularity` tells how close it is, and the last argument of the constructor how
/// close it may be, `0.02` in this example.
///
/// All results know `kOrder` time derivatives. The Jacobian has to know one more, because its rate
/// of change is a part of the equation.
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
template <int kOrder = 0>
class TaskDynamics {
  static_assert(0 <= kOrder && kOrder <= 3,
                "TaskDynamics is available with up to three time derivatives");

 public:
  /// For a task with the given number of rows, and a system with `nv` velocities. A task with more
  /// rows than velocities is impossible. The results are zero until the first update.
  ///
  /// Updates fail if the distance to a singularity is smaller than the last argument. By default,
  /// they only fail if rounding errors would spoil the results. A real robot reaches the limits of
  /// its torques long before that, so choose a larger distance for it, and try it in a simulation.
  /// 0.02 is a good start: an arm is then bent by one to four degrees, and it takes about ten times
  /// the usual torques or more to accelerate its hand.
  TaskDynamics(Eigen::Index rows, Eigen::Index nv, double min_distance_to_singularity = 1e-6);

  /// Fails if the system is too close to a singular configuration. The results then stay the same
  /// as before, and the control laws do not accept them any more until the next successful update.
  template <int kMore, typename Derived>
  Status Update(const EquationOfMotion<kMore>& equation,
                const Eigen::MatrixBase<Derived>& jacobian) {
    static_assert(overdot::kOrderOf<Derived> > kOrder,
                  "the Jacobian has to know its rate of change, that is, one time derivative more "
                  "than TaskDynamics");
    internal::RequireSize(jacobian, rows(), nv(), "TaskDynamics: the Jacobian");
    equation_.Set(equation);
    internal::CopyCoefficients(jacobian.transpose(), jacobian_transposed_);
    return Compute();
  }

  /// The task that consists of the velocity `v` itself, `J = I`. With it, the control laws for
  /// tasks become control laws for joints. This does not solve any equations, and it cannot fail.
  /// The number of rows has to be `nv`.
  template <int kMore>
  void Update(const EquationOfMotion<kMore>& equation) {
    internal::Require(rows() == nv(),
                      "TaskDynamics: without a Jacobian, there has to be one row per velocity");
    equation_.Set(equation);
    ComputeForIdentity();
  }

  /// How independent the rows of the Jacobian are, from zero in a singular configuration to one. It
  /// does not depend on units, and it is up to date even if the update has failed.
  ///
  /// This is the smallest singular value of `J M^(-1/2)` after giving every row the length one. A
  /// task needs torques that grow with its inverse. The number is an estimate that is never too
  /// small. It is usually a few percent too large, and rarely more than twice as large.
  ///
  /// Because rows may have different units, it does not notice that a single row becomes short,
  /// unless only rounding errors are left of it. This happens if an arm is stretched out along one
  /// of the axes of the task. The entry of this row on the diagonal of `inertia` becomes huge then,
  /// so check it as well if your task can get there.
  [[nodiscard]] double distance_to_singularity() const { return distance_to_singularity_; }
  /// What the last update returned. It is a failure if there was none.
  [[nodiscard]] const Status& status() const { return status_; }

  /// Number of rows of the task.
  [[nodiscard]] Eigen::Index rows() const { return jacobian_transposed_[0].cols(); }
  /// Number of velocities of the system.
  [[nodiscard]] Eigen::Index nv() const { return jacobian_transposed_[0].rows(); }

  /// `Λ = (J M⁻¹ Jᵀ)⁻¹`
  [[nodiscard]] const MatrixWith<kOrder>& inertia() const { return inertia_.numbers(); }
  /// `μ = (J̄ᵀ C - Λ J̇) J̄`
  [[nodiscard]] const MatrixWith<kOrder>& coriolis_matrix() const { return coriolis_.numbers(); }
  /// `κ = (J̄ᵀ C - Λ J̇) (I - J̄ J)`
  [[nodiscard]] const MatrixWith<kOrder>& coupling_matrix() const { return coupling_.numbers(); }
  /// `p = J̄ᵀ g`
  [[nodiscard]] const VectorWith<kOrder>& gravity_force() const { return gravity_.numbers(); }
  /// `J̄ = M⁻¹ Jᵀ Λ`, the consistent inverse of `J`
  [[nodiscard]] const MatrixWith<kOrder>& jacobian_inverse() const { return inverse_.numbers(); }

 private:
  Status Compute();
  void ComputeForIdentity();
  void Publish();

  double min_distance_to_singularity_;
  double distance_to_singularity_ = 0.0;
  Status status_ = Status("TaskDynamics: there was no update yet");
  // Arguments
  internal::EquationCoefficients<kOrder> equation_;
  internal::Taylor<Eigen::MatrixXd, kOrder + 1> jacobian_transposed_;
  // Results
  internal::Result<Eigen::MatrixXd, kOrder> inertia_;
  internal::Result<Eigen::MatrixXd, kOrder> coriolis_;
  internal::Result<Eigen::MatrixXd, kOrder> coupling_;
  internal::Result<Eigen::VectorXd, kOrder> gravity_;
  internal::Result<Eigen::MatrixXd, kOrder> inverse_;
  // Workspace
  internal::Cholesky mass_;
  internal::Cholesky mobility_;                      // of the task
  internal::Taylor<Eigen::MatrixXd, kOrder> x_;      // M⁻¹ Jᵀ
  internal::Taylor<Eigen::MatrixXd, kOrder> a_;      // J M⁻¹ Jᵀ
  internal::Taylor<Eigen::MatrixXd, kOrder> total_;  // (J̄ᵀ C - Λ J̇)ᵀ
  Eigen::MatrixXd sum_;
};

extern template class TaskDynamics<0>;
extern template class TaskDynamics<1>;
extern template class TaskDynamics<2>;
extern template class TaskDynamics<3>;

}  // namespace axode

#endif  // AXODE_MECHANICS_TASK_DYNAMICS_H_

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

#include <array>
#include <span>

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
/// const axode::Status status = task_dynamics.Update(equation, task);  // for a `TrackingTask`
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
  /// 0.02 is a good start: the elbow of an arm is then bent by about five degrees, and it takes
  /// about five times the usual torques to accelerate the hand.
  TaskDynamics(Eigen::Index rows, Eigen::Index nv, double min_distance_to_singularity = 1e-6);

  /// Fails if the system is too close to a singular configuration. The results then stay the same
  /// as before, and the control laws do not accept them any more until the next successful update.
  ///
  /// The task is a `TrackingTask`, or any other type that has the functions `jacobian()` and
  /// `group_sizes()`. The latter returns how many rows belong together because they have the same
  /// unit, for example `{3, 3}` for a position and an orientation. The groups only matter for
  /// `distance_to_singularity`.
  template <int kMore, typename Task>
    requires requires(const Task& task) {
      task.jacobian();
      std::span<const Eigen::Index>(task.group_sizes());
    }
  Status Update(const EquationOfMotion<kMore>& equation, const Task& task) {
    return UpdateWithGroups(equation, task.jacobian(), task.group_sizes());
  }

  /// The same for a task that is given by its Jacobian. If there are six rows, they are those of a
  /// frame, `[velocity of a point; angular velocity]`. All rows of other matrices should have the
  /// same unit. Otherwise, for example for the position and the angle of a small robot that moves
  /// in a plane, use a `TrackingTask`.
  template <int kMore, typename Derived>
  Status Update(const EquationOfMotion<kMore>& equation,
                const Eigen::MatrixBase<Derived>& jacobian) {
    const std::array<Eigen::Index, 2> frame = {3, 3};
    const std::array<Eigen::Index, 1> all = {jacobian.rows()};
    return UpdateWithGroups(equation, jacobian,
                            jacobian.rows() == 6 ? std::span<const Eigen::Index>(frame) : all);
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

  /// How far the system is from a singular configuration of the task, from zero to one. It is up to
  /// date even if the update has failed.
  ///
  /// This is the smallest singular value of `J` after dividing each group of rows by the root mean
  /// square of their lengths. So it is small if the joints can hardly move the task in some
  /// direction. They need high velocities for it, and the torques for an acceleration grow with the
  /// inverse. The number does not depend on the axes and on the units of the task.
  ///
  /// It is not a limit of the torques. They are also large if heavy joints have to replace light
  /// ones, such as those of a wrist. And if all rows of a group become short together, there is
  /// nothing to compare them with, which matters for a task that consists of a single row, such as
  /// the height of a hand. In these cases, compare `inertia` with a limit as well.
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
  template <int kMore, typename Derived>
  Status UpdateWithGroups(const EquationOfMotion<kMore>& equation,
                          const Eigen::MatrixBase<Derived>& jacobian,
                          std::span<const Eigen::Index> group_sizes) {
    static_assert(overdot::kOrderOf<Derived> > kOrder,
                  "the Jacobian has to know its rate of change, that is, one time derivative more "
                  "than TaskDynamics");
    internal::RequireSize(jacobian, rows(), nv(), "TaskDynamics: the Jacobian");
    equation_.Set(equation);
    internal::CopyCoefficients(jacobian.transpose(), jacobian_transposed_);
    return Compute(group_sizes);
  }

  Status Compute(std::span<const Eigen::Index> group_sizes);
  double MeasureDistance(std::span<const Eigen::Index> group_sizes);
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
  internal::Cholesky scaled_;                        // J Jᵀ in the unit of each group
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

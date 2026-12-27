/// @file
/// Linearization of the equation of motion of a robot.
#ifndef AXODE_ROBOT_LINEARIZATION_H_
#define AXODE_ROBOT_LINEARIZATION_H_

#include <axode/mechanics/internal/cholesky.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/internal/moving_inertia.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

#include <vector>

namespace axode {

/// How the generalized forces `τ = M(q) v̇ + C(q, v) v + g(q)` depend on small deviations from a
/// motion:
///
///     δτ = M δv̇ + D δv + K δq
///
/// The deviation `δq` has one entry per degree of freedom. It leads to the configuration that
/// `model.Integrate(q, δq, 1.0, result)` computes. Without spherical and free joints, it is the
/// difference between the coordinates.
///
/// `τ` is the sum of all forces. If a part `Jᵀ w` of it comes from a wrench of the environment that
/// does not change along the axes of the world, this part changes by `Σₖ ∂Jᵀ/∂qₖ w δqₖ`, and the
/// motors have to provide the rest; see `JacobianPartials`. If the wrench `w = [f; n]` turns with
/// the link, like that of a thruster, `Jᵀ [δθ × f; δθ × n]` is added, where `δθ` is the lower half
/// of `J δq`.
///
/// @code
/// axode::Kinematics<2> kinematics(model);
/// axode::Linearization linearization(model);
/// // In every cycle
/// kinematics.Update(q, v, a);
/// linearization.Update(kinematics);
/// const Eigen::MatrixXd& stiffness = linearization.stiffness_matrix();
/// @endcode
///
/// `StateSpace` turns the matrices into those of a linear system.
///
/// The effort grows with the number of degrees of freedom times the depth of the tree. All memory
/// is allocated by the constructor, so `Update` can be used in a real-time loop.
class Linearization {
 public:
  /// At rest in the neutral configuration.
  explicit Linearization(RobotModel model);

  /// About a motion that is given by its configuration, velocity and acceleration, so the
  /// kinematics have to know at least two time derivatives.
  template <int kMore>
  void Update(const Kinematics<kMore>& kinematics) {
    const internal::KinematicsView<2> view(kinematics, model_);
    internal::CopyCoefficients(kinematics.velocity(), velocity_);
    Compute(view);
  }

  [[nodiscard]] const RobotModel& model() const { return model_; }
  /// The mass matrix `M = ∂τ/∂v̇`.
  [[nodiscard]] const Eigen::MatrixXd& mass_matrix() const { return mass_matrix_; }
  /// The matrix `D = ∂τ/∂v`.
  [[nodiscard]] const Eigen::MatrixXd& damping_matrix() const { return damping_matrix_; }
  /// The matrix `K = ∂τ/∂q`.
  [[nodiscard]] const Eigen::MatrixXd& stiffness_matrix() const { return stiffness_matrix_; }

 private:
  friend class StateSpace;

  // What a screw does to the bodies behind it
  struct Variation {
    Vector6<double> screw;                     // S
    Vector6<double> twist_by_position;         // Ψ = V₀ × S
    Vector6<double> acceleration_by_velocity;  // Ṡ + Ψ
    Vector6<double> acceleration_by_position;  // S × γ + A₀ × S + V₀ × Ψ
  };

  void Compute(const internal::KinematicsView<2>& kinematics);
  void ComputeVariations(const internal::KinematicsView<2>& kinematics);

  RobotModel model_;
  internal::Taylor<Eigen::VectorXd, 1> velocity_;
  internal::BodyArray<internal::MovingInertia<2>> subtrees_;
  std::vector<Variation> variations_;  // one per screw
  Eigen::MatrixXd mass_matrix_;
  Eigen::MatrixXd damping_matrix_;
  Eigen::MatrixXd stiffness_matrix_;
  Eigen::VectorXd rounding_errors_;  // of the diagonal of the mass matrix
};

/// A robot as a linear system `δẋ = A δx + B δτ` with the state `δx = [δq; δv]`: how deviations
/// from a motion develop if the generalized forces deviate by `δτ` from those that this motion
/// needs.
///
/// @code
/// axode::StateSpace system(model.nv());
/// // In every cycle
/// linearization.Update(kinematics);
/// system.Update(linearization);
/// const Eigen::MatrixXd& a = system.state_matrix();
/// @endcode
///
/// The model does not know the motors, dampers and springs of the joints. If they add
/// `δτ = T δu - k δq - d δv` for the inputs `u`, the matrices are `A - B [k, d]` and `B T`.
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
class StateSpace {
 public:
  /// For a robot with `nv` degrees of freedom. Both matrices are zero until the first update.
  explicit StateSpace(Eigen::Index nv);

  /// Throws `std::invalid_argument` if the mass matrix is not positive definite. This is a mistake
  /// in the model: it cannot happen if every link has the inertia of a real body.
  void Update(const Linearization& linearization);

  /// `A`
  [[nodiscard]] const Eigen::MatrixXd& state_matrix() const { return state_matrix_; }
  /// `B`
  [[nodiscard]] const Eigen::MatrixXd& input_matrix() const { return input_matrix_; }

 private:
  internal::Cholesky mass_matrix_;
  Eigen::MatrixXd solution_;  // of a system of linear equations with the mass matrix
  Eigen::MatrixXd state_matrix_;
  Eigen::MatrixXd input_matrix_;
};

}  // namespace axode

#endif  // AXODE_ROBOT_LINEARIZATION_H_

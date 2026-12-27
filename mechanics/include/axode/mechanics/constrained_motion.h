/// @file
/// Motion under bilateral constraints.
#ifndef AXODE_MECHANICS_CONSTRAINED_MOTION_H_
#define AXODE_MECHANICS_CONSTRAINED_MOTION_H_

#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/internal/cholesky.h>
#include <axode/mechanics/internal/equation_coefficients.h>
#include <axode/mechanics/internal/least_squares.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/spatial/internal/require.h>
#include <overdot/order.h>

#include <Eigen/Core>

namespace axode {

/// Acceleration of a system that has to keep `J v = 0`, for example because its feet stand on the
/// ground or because it forms a closed chain:
///
///     M v̇ + C v + g = τ + Jᵀ f
///     J v̇ + J̇ v = 0
///
/// Constraints may be redundant, like those of a flat foot that is described by four points. By the
/// principle of Gauss, the solution is the acceleration that satisfies the constraints and is
/// closest to that of the free system in the metric `M`. If the constraints contradict each other,
/// they are satisfied as well as possible.
///
/// The constraints work in both directions, so the ground can also pull at a foot. The sign of its
/// force tells whether the foot would lift off. In an optimization, `LimitContactForce` in the part
/// `control` allows only forces that the ground can provide.
///
/// @code
/// axode::ConstrainedMotion motion(feet.rows(), nv);
/// // In every cycle
/// motion.Update(equation, v, torques, feet);
/// v += time_step * motion.acceleration();
/// @endcode
///
/// If a foot lifts off, set its rows to zero: they have no effect then. The same holds for rows of
/// which only rounding errors are left, because no joint can move the foot in their direction.
///
/// If a foot touches down, the velocity jumps. For this change instead of the acceleration, and the
/// impulse instead of the force, give an equation with the mass matrix alone, no velocity, no
/// torques and the rate `-J v`. In a direction in which it bounces with the coefficient of
/// restitution `e`, the rate is `-(1 + e) J v`.
///
/// A wheel or a round foot touches the ground at a point that moves over its surface, so a frame
/// that is fixed to the wheel gives a wrong rate. Use a frame at its center, and the rows
/// `J = J_v + d × J_ω`, where `J_v` and `J_ω` are the upper and the lower half of its Jacobian, and
/// `d` leads from the point of contact to the center.
///
/// For a closed chain, `J` is the Jacobian of a `FrameMotion` whose frame and reference are the two
/// ends that are connected, without the rows of the motions that the connection allows.
///
/// If some joints follow a given motion, take their rows of the identity matrix, and their
/// accelerations as the rate. The force is what this motion needs in addition to `τ`.
///
/// The arguments may know more time derivatives than necessary. All memory is allocated by the
/// constructor, so `Update` can be used in a real-time loop.
class ConstrainedMotion {
 public:
  /// For a Jacobian with the given number of rows, and a system with `nv` velocities.
  ///
  /// A singular value of the constraints counts as zero if it is smaller than the largest one times
  /// `relative_tolerance`. The tolerance has to be larger than the rounding errors, which grow with
  /// the condition number of the mass matrix. Otherwise, redundant constraints would lead to huge
  /// forces.
  ConstrainedMotion(Eigen::Index rows, Eigen::Index nv, double relative_tolerance = 1e-10);

  /// The motion with the velocity `v`, for the generalized forces `τ`. The Jacobian has to know its
  /// first time derivative. Throws `std::invalid_argument` if the mass matrix is not positive
  /// definite.
  template <int kOrder, typename Velocity, typename Torques, typename Jacobian>
  void Update(const EquationOfMotion<kOrder>& equation, const Eigen::MatrixBase<Velocity>& velocity,
              const Eigen::MatrixBase<Torques>& torques,
              const Eigen::MatrixBase<Jacobian>& jacobian) {
    Update(equation, velocity, torques, jacobian, Eigen::VectorXd::Zero(jacobian.rows()));
  }

  /// The same if `J v` has to change at the given rate.
  ///
  /// Numerical errors let the system drift away from its constraints. They disappear with the rate
  /// `-a J v`, for example for `a = 20 / s`. If the constraints restrict positions as well and `e`
  /// is their violation, with `ė = J v`, use `-2 a J v - a² e`.
  template <int kOrder, typename Velocity, typename Torques, typename Jacobian, typename Rate>
  void Update(const EquationOfMotion<kOrder>& equation, const Eigen::MatrixBase<Velocity>& velocity,
              const Eigen::MatrixBase<Torques>& torques,
              const Eigen::MatrixBase<Jacobian>& jacobian, const Eigen::MatrixBase<Rate>& rate) {
    static_assert(overdot::kOrderOf<Jacobian> > 0, "the Jacobian has to know its rate of change");
    internal::RequireSize(jacobian, target_.size(), velocity_.size(),
                          "ConstrainedMotion: the Jacobian");
    internal::RequireSize(rate, target_.size(), "ConstrainedMotion: the rate");
    SetFreeMotion(equation, velocity, torques);
    internal::CopyCoefficients(jacobian.transpose(), jacobian_transposed_);
    target_.noalias() = internal::WithOrder<0>(rate);
    Compute();
  }

  /// Without constraints, `v̇ = M⁻¹ (τ - C v - g)`. For the model of a robot, `ForwardDynamics` is
  /// faster.
  template <int kOrder, typename Velocity, typename Torques>
  void Update(const EquationOfMotion<kOrder>& equation, const Eigen::MatrixBase<Velocity>& velocity,
              const Eigen::MatrixBase<Torques>& torques) {
    internal::Require(target_.size() == 0, "ConstrainedMotion: the constraints are missing");
    SetFreeMotion(equation, velocity, torques);
    Compute();
  }

  /// `v̇`
  [[nodiscard]] const Eigen::VectorXd& acceleration() const { return acceleration_; }
  /// `f`, the smallest one if it is not unique
  [[nodiscard]] const Eigen::VectorXd& constraint_force() const { return force_; }

 private:
  template <int kOrder, typename Velocity, typename Torques>
  void SetFreeMotion(const EquationOfMotion<kOrder>& equation,
                     const Eigen::MatrixBase<Velocity>& velocity,
                     const Eigen::MatrixBase<Torques>& torques) {
    internal::RequireSize(velocity, velocity_.size(), "ConstrainedMotion: the velocity");
    internal::RequireSize(torques, velocity_.size(), "ConstrainedMotion: the vector of torques");
    equation_.Set(equation);
    velocity_.noalias() = internal::WithOrder<0>(velocity);
    torques_.noalias() = internal::WithOrder<0>(torques);
  }
  void Compute();

  // Arguments
  double relative_tolerance_;
  internal::EquationCoefficients<0> equation_;
  Eigen::VectorXd velocity_;
  Eigen::VectorXd torques_;
  internal::Taylor<Eigen::MatrixXd, 1> jacobian_transposed_;
  Eigen::VectorXd target_;
  // Results
  Eigen::VectorXd acceleration_;
  Eigen::VectorXd force_;
  // Workspace
  internal::Cholesky mass_;
  internal::LeastSquares constraints_;
  Eigen::VectorXd correction_;
};

}  // namespace axode

#endif  // AXODE_MECHANICS_CONSTRAINED_MOTION_H_

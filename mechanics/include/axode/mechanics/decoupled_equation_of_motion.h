/// @file
/// Equations of motion with a block-diagonal mass matrix.
#ifndef AXODE_MECHANICS_DECOUPLED_EQUATION_OF_MOTION_H_
#define AXODE_MECHANICS_DECOUPLED_EQUATION_OF_MOTION_H_

#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/internal/cholesky.h>
#include <axode/mechanics/internal/equation_coefficients.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <overdot/matrix.h>

#include <Eigen/Core>

namespace axode {

/// The equation of motion after the first velocities `v₁` have been decoupled from the others.
///
/// With `M = [M₁₁, M₁₂; M₂₁, M₂₂]`, the mass matrix becomes block-diagonal for the velocity
/// `[μ; v₂]`, where `μ = v₁ + A v₂` with `A = M₁₁⁻¹ M₁₂` takes the place of `v₁`.
///
/// This is most useful for a robot with a free base and `size = 6`. There, `μ` is the *locked
/// velocity*: the twist of the base if all joints were blocked while the momentum is kept. `M₁₁` is
/// the locked inertia, and the result are the reduced Euler-Lagrange equations. See G. Garofalo et
/// al., "On the inertially decoupled structure of the floating base robot dynamics", and H. Mishra
/// et al., "On the dynamics of floating-base robots: linking the recursive formulation to the
/// reduced Euler-Lagrange equations".
///
/// All memory is allocated by the constructor, so the other functions can be used in a real-time
/// loop.
template <int kOrder = 0>
class DecoupledEquationOfMotion {
  static_assert(0 <= kOrder && kOrder <= 3,
                "DecoupledEquationOfMotion is available with up to three time derivatives");

 public:
  /// For a system with `nv` velocities, of which the first `size` are decoupled from the others.
  explicit DecoupledEquationOfMotion(Eigen::Index nv, Eigen::Index size = 6);

  template <int kMore>
  void Update(const EquationOfMotion<kMore>& equation) {
    original_.Set(equation);
    Compute();
  }

  /// The equation for `[μ; v₂]`.
  [[nodiscard]] const EquationOfMotion<kOrder>& equation_of_motion() const {
    return result_.equation();
  }
  /// `A`. It knows one time derivative more than the equation.
  [[nodiscard]] const overdot::MatrixX<kOrder + 1>& connection() const {
    return connection_.numbers();
  }

  /// Writes the velocity `[μ; v₂]` that corresponds to `[v₁; v₂]`. Both can be the same vector.
  template <typename Derived>
  void DecoupleVelocity(const Eigen::MatrixBase<Derived>& velocity,
                        Eigen::Ref<VectorWith<kOrder>> result) const {
    internal::RequireSize(velocity, original_.g[0].size(), "DecoupleVelocity: the velocity");
    internal::RequireSize(result, original_.g[0].size(), "DecoupleVelocity: the result");
    result = internal::WithOrder<kOrder>(velocity);
    AddConnection(result);
  }

  /// Writes the Jacobian with respect to `[μ; v₂]` that corresponds to the one with respect to
  /// `[v₁; v₂]`. For a robot with a free base, its columns for `v₂` form the *generalized
  /// Jacobian*. Both can be the same matrix.
  ///
  /// It knows one time derivative more than the equation, which `TaskDynamics` needs.
  template <typename Derived>
  void DecoupleJacobian(const Eigen::MatrixBase<Derived>& jacobian,
                        Eigen::Ref<overdot::MatrixX<kOrder + 1>> result) const {
    internal::RequireSize(jacobian, jacobian.rows(), original_.g[0].size(),
                          "DecoupleJacobian: the Jacobian");
    internal::RequireSize(result, jacobian.rows(), jacobian.cols(), "DecoupleJacobian: the result");
    result = internal::WithOrder<kOrder + 1>(jacobian);
    SubtractConnection(result);
  }

 private:
  void Compute();
  void AddConnection(Eigen::Ref<VectorWith<kOrder>> velocity) const;
  void SubtractConnection(Eigen::Ref<overdot::MatrixX<kOrder + 1>> jacobian) const;

  Eigen::Index size_;
  internal::EquationCoefficients<kOrder> original_;
  internal::EquationResult<kOrder> result_;
  internal::Result<Eigen::MatrixXd, kOrder + 1> connection_;
  internal::Cholesky locked_inertia_;
  // Workspace
  internal::Taylor<Eigen::MatrixXd, kOrder + 1> locked_;    // M₁₁
  internal::Taylor<Eigen::MatrixXd, kOrder + 1> coupling_;  // M₁₂
};

extern template class DecoupledEquationOfMotion<0>;
extern template class DecoupledEquationOfMotion<1>;
extern template class DecoupledEquationOfMotion<2>;
extern template class DecoupledEquationOfMotion<3>;

}  // namespace axode

#endif  // AXODE_MECHANICS_DECOUPLED_EQUATION_OF_MOTION_H_

/// @file
/// Equations of motion in terms of other velocities.
#ifndef AXODE_MECHANICS_VELOCITY_CHANGE_H_
#define AXODE_MECHANICS_VELOCITY_CHANGE_H_

#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/internal/equation_coefficients.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/spatial/internal/require.h>
#include <overdot/order.h>

#include <Eigen/Core>

namespace axode {

/// The equation of motion in terms of another velocity `w`, where `v = T w`.
///
/// `T` may change over time. If it has fewer columns than rows, the result describes a system whose
/// velocity is restricted to `T w` by constraints, without the forces of these constraints. The
/// generalized forces become `Tᵀ τ`.
///
/// For example, each motor of a differential gear moves two joints. If `w` are the velocities of the
/// motors, the result shows how their torques move the robot.
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
template <int kOrder = 0>
class VelocityChange {
  static_assert(0 <= kOrder && kOrder <= 3,
                "VelocityChange is available with up to three time derivatives");

 public:
  /// For `w` with `new_nv` entries, and `v` with `nv` ones.
  VelocityChange(Eigen::Index new_nv, Eigen::Index nv);

  /// `T` has to know one time derivative more than the result.
  template <int kMore, typename Derived>
  void Update(const EquationOfMotion<kMore>& equation,
              const Eigen::MatrixBase<Derived>& transformation) {
    static_assert(overdot::kOrderOf<Derived> > kOrder,
                  "the transformation has to know its rate of change, that is, one time derivative "
                  "more than VelocityChange");
    internal::RequireSize(transformation, transformation_[0].rows(), transformation_[0].cols(),
                          "VelocityChange: the transformation");
    original_.Set(equation);
    internal::CopyCoefficients(transformation, transformation_);
    Compute();
  }

  /// The equation for `w`.
  [[nodiscard]] const EquationOfMotion<kOrder>& equation_of_motion() const {
    return result_.equation();
  }

 private:
  void Compute();

  // Arguments
  internal::EquationCoefficients<kOrder> original_;
  internal::Taylor<Eigen::MatrixXd, kOrder + 1> transformation_;
  internal::EquationResult<kOrder> result_;
  // Workspace
  internal::Taylor<Eigen::MatrixXd, kOrder> inertial_;  // M T
  internal::Taylor<Eigen::MatrixXd, kOrder> coriolis_;  // C T + M Ṫ
};

extern template class VelocityChange<0>;
extern template class VelocityChange<1>;
extern template class VelocityChange<2>;
extern template class VelocityChange<3>;

}  // namespace axode

#endif  // AXODE_MECHANICS_VELOCITY_CHANGE_H_

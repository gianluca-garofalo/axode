/// @file
/// The equation of motion of a robot.
#ifndef AXODE_ROBOT_DYNAMIC_MATRICES_H_
#define AXODE_ROBOT_DYNAMIC_MATRICES_H_

#include <axode/mechanics/equation_of_motion.h>
#include <axode/robot/centroidal_dynamics.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

namespace axode {

/// Which of the possible Coriolis matrices is computed.
///
/// The torques `C v` are unique, but the matrix `C` is not. `Ṁ - 2 C` is skew-symmetric for every
/// choice. They differ by the matrix `Ψ` in the equation of motion `B V̇ + Ψ V = F` of a single
/// body with the inertia `B` and the twist `V = [v; ω]` along its own axes:
///
/// | factorization  | `Ψ`                                                    |
/// |----------------|--------------------------------------------------------|
/// | `kChristoffel` | the mean of the next two, which does not depend on `v` |
/// | `kAdjoint`     | `B ad(V) - ad(V)ᵀ B`                                   |
/// | `kMomentum`    | `-[0, S(p); S(p), S(l)]` for the momentum `[p; l] = B V` |
/// | `kRotational`  | that of `kChristoffel` plus `[0, 0; 0, ½ tr(I) S(ω)]`  |
enum class CoriolisFactorization {
  /// The one of the Christoffel symbols. For joints whose velocities are the rates of their
  /// coordinates, it is `Cᵢⱼ = ½ Σₖ (∂Mᵢⱼ/∂qₖ + ∂Mᵢₖ/∂qⱼ - ∂Mⱼₖ/∂qᵢ) vₖ`.
  kChristoffel,
  kAdjoint,
  kMomentum,
  /// Used by the Jet Propulsion Laboratory. Unlike the others, it depends on the choice of the
  /// frames of the bodies.
  kRotational,
};

/// Mass matrix, Coriolis matrix and gravity torques of a robot, with `kOrder` time derivatives.
///
/// @code
/// axode::Kinematics<1> kinematics(model);
/// axode::DynamicMatrices dynamics(model);
/// // In every cycle
/// kinematics.Update(q, v);
/// dynamics.Update(kinematics);
/// const axode::EquationOfMotion<>& equation = dynamics.equation_of_motion();
/// @endcode
///
/// The Coriolis matrix contains the velocity, so the kinematics have to know at least one time
/// derivative more.
///
/// The formulas are those of G. Garofalo, C. Ott and A. Albu-Schäffer, "On the closed form
/// computation of the dynamic matrices and their differentiations", IROS 2013. They are evaluated
/// with the inertias of whole subtrees in an inertial frame, so the effort grows with the number of
/// degrees of freedom times the depth of the tree.
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
template <int kOrder = 0>
class DynamicMatrices {
  static_assert(0 <= kOrder && kOrder <= 3,
                "DynamicMatrices is available with up to three time derivatives");

 public:
  /// At rest in the neutral configuration.
  explicit DynamicMatrices(
      RobotModel model, CoriolisFactorization factorization = CoriolisFactorization::kChristoffel);

  template <int kMore>
  void Update(const Kinematics<kMore>& kinematics) {
    static_assert(kMore > kOrder,
                  "the kinematics have to know the velocity, that is, one time derivative more "
                  "than DynamicMatrices");
    Compute(internal::KinematicsView<kOrder + 1>(kinematics, model()));
  }

  [[nodiscard]] const RobotModel& model() const { return centroidal_.model(); }
  /// Result of the last update.
  [[nodiscard]] const EquationOfMotion<kOrder>& equation_of_motion() const { return equation_; }
  /// Center of mass, momentum and potential energy of the last update, which are by-products. They
  /// know one time derivative more than the matrices.
  [[nodiscard]] const CentroidalDynamics<kOrder + 1>& centroidal() const { return centroidal_; }

 private:
  void Compute(const internal::KinematicsView<kOrder + 1>& kinematics);
  void ChangeFactorization(const internal::KinematicsView<kOrder + 1>& kinematics);

  CoriolisFactorization factorization_;
  CentroidalDynamics<kOrder + 1> centroidal_;
  EquationOfMotion<kOrder> equation_;
  Eigen::VectorXd rounding_errors_;  // of the diagonal of the mass matrix
  // How `Ψ` differs from that of the Christoffel factorization, summed over subtrees
  internal::Taylor<internal::BodyArray<Matrix6<double>>, kOrder> differences_;
};

extern template class DynamicMatrices<0>;
extern template class DynamicMatrices<1>;
extern template class DynamicMatrices<2>;
extern template class DynamicMatrices<3>;

}  // namespace axode

#endif  // AXODE_ROBOT_DYNAMIC_MATRICES_H_

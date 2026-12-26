/// @file
/// Acceleration of a robot under given forces.
#ifndef AXODE_ROBOT_FORWARD_DYNAMICS_H_
#define AXODE_ROBOT_FORWARD_DYNAMICS_H_

#include <axode/mechanics/internal/cholesky.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/inertia_size.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

#include <optional>
#include <vector>

namespace axode {

/// The acceleration `v̇ = M⁻¹ (τ - C v - g)` for the generalized forces `τ`.
///
/// For robots with many degrees of freedom, this takes much less time than to compute the matrices
/// and to solve the equation. This is the articulated-body algorithm of R. Featherstone, which only
/// needs a number of operations in proportion to the number of bodies. It is not possible for
/// robots with joints that follow others, for which the matrices are computed.
///
/// @code
/// axode::Kinematics<1> kinematics(model);
/// axode::ForwardDynamics forward_dynamics(model);
/// // In every cycle
/// kinematics.Update(q, v);
/// forward_dynamics.Update(kinematics, torques);
/// const Eigen::VectorXd& acceleration = forward_dynamics.acceleration();
/// @endcode
///
/// Forces of the environment can be added to `τ`, see `AddExternalWrench`.
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
class ForwardDynamics {
 public:
  explicit ForwardDynamics(RobotModel model);

  /// The kinematics have to know at least one time derivative.
  ///
  /// Throws `std::invalid_argument` if a degree of freedom has no inertia, apart from rounding
  /// errors, because its acceleration would be infinite. This is a mistake in the model: it cannot
  /// happen if every link has the inertia of a real body.
  template <int kMore, typename Torques>
  void Update(const Kinematics<kMore>& kinematics, const Eigen::MatrixBase<Torques>& torques) {
    const internal::KinematicsView<1> view(kinematics, model_);
    internal::RequireSize(torques, model_.nv(), "ForwardDynamics: the vector of torques");
    internal::CopyCoefficients(torques, torques_);
    internal::CopyCoefficients(kinematics.velocity(), velocity_);
    if (coupled_) {
      coupled_->dynamics.Update(kinematics);
      ComputeCoupled(*coupled_);
    } else {
      Compute(view);
    }
  }

  [[nodiscard]] const RobotModel& model() const { return model_; }
  /// Result of the last update, or zero before the first one.
  [[nodiscard]] const Eigen::VectorXd& acceleration() const { return acceleration_; }

 private:
  // Joints that follow others connect different branches, so what is behind a joint does not only
  // depend on this joint. The equation of motion of the whole robot is solved instead.
  struct CoupledJoints {
    explicit CoupledJoints(const RobotModel& model) : dynamics(model), mass_matrix(model.nv()) {}

    DynamicMatrices<0> dynamics;
    internal::Cholesky mass_matrix;
  };

  void Compute(const internal::KinematicsView<1>& kinematics);
  void ComputeCoupled(CoupledJoints& joints);

  // A body with everything behind it, where the joints yield. The wrench `inertia * A + bias` gives
  // it the acceleration A.
  struct ArticulatedBody {
    Matrix6<double> inertia;
    Vector6<double> bias;
    Vector6<double> acceleration;
    internal::InertiaSize size;
  };
  struct Dof {
    Vector6<double> wrench;  // for a unit acceleration of this degree of freedom
    double inertia;
    double force;
  };

  RobotModel model_;
  internal::Taylor<Eigen::VectorXd, 0> torques_;
  internal::Taylor<Eigen::VectorXd, 0> velocity_;
  internal::BodyArray<ArticulatedBody> bodies_;
  std::vector<Dof> dofs_;
  Eigen::VectorXd acceleration_;
  std::optional<CoupledJoints> coupled_;  // only for robots with such joints
};

}  // namespace axode

#endif  // AXODE_ROBOT_FORWARD_DYNAMICS_H_

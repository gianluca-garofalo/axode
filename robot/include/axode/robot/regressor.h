/// @file
/// The equation of motion of a robot as a linear function of its inertial parameters.
#ifndef AXODE_ROBOT_REGRESSOR_H_
#define AXODE_ROBOT_REGRESSOR_H_

#include <axode/mechanics/internal/taylor.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

namespace axode {

/// Matrices `Y` for which a term of the equation of motion is equal to `Y π`. The vector `π` holds
/// the inertial parameters of all bodies, see `RobotModel::InertialParameters`.
///
/// They are the basis of adaptive control and of the identification of the parameters. Each of them
/// has `nv` rows and ten columns per body, `matrix.middleCols<10>(body.parameter_index)`. It does not
/// depend on the inertias in the model.
///
/// @code
/// axode::Kinematics<1> kinematics(model);
/// axode::Regressor regressor(model);
/// // In every cycle
/// kinematics.Update(q, v);
/// regressor.UpdateTorque(kinematics, vr, ar);
/// torques.noalias() = regressor.torque() * parameters;
/// @endcode
///
/// Torques do not depend on all of the parameters, for example not on a mass on the axis of the
/// first joint. So let an identification by least squares find the smallest change of values from
/// a drawing, `π = π₀ + Y⁺ (τ - Y π₀)`. Without them, masses often become negative, and
/// `WithInertialParameters` rejects those.
///
/// Each of the matrices has its own function for the update, which does not change the others. All
/// of them need kinematics with at least one time derivative.
///
/// All memory is allocated by the constructor, so the updates can be used in a real-time loop.
class Regressor {
 public:
  /// All matrices are zero until their first update.
  explicit Regressor(RobotModel model);

  /// Computes `torque()`.
  ///
  /// The reference velocity `vᵣ` and its rate `v̇ᵣ` do not have to belong to the actual motion, as
  /// adaptive controllers in the style of J.-J. Slotine and W. Li require. If they do, `Y π` are
  /// the torques of the inverse dynamics.
  template <int kMore, typename Velocity, typename Acceleration>
  void UpdateTorque(const Kinematics<kMore>& kinematics,
                    const Eigen::MatrixBase<Velocity>& reference_velocity,
                    const Eigen::MatrixBase<Acceleration>& reference_acceleration) {
    const View view(kinematics, model_);
    internal::RequireSize(reference_velocity, model_.nv(), "Regressor: the reference velocity");
    internal::RequireSize(reference_acceleration, model_.nv(),
                          "Regressor: the reference acceleration");
    internal::CopyCoefficients(reference_velocity, reference_velocity_);
    internal::CopyCoefficients(reference_acceleration, reference_acceleration_);
    ComputeTorque(view);
  }
  /// Computes `momentum()`.
  template <int kMore>
  void UpdateMomentum(const Kinematics<kMore>& kinematics) {
    ComputeMomentum(View(kinematics, model_));
  }
  /// Computes `gravity()`.
  template <int kMore>
  void UpdateGravity(const Kinematics<kMore>& kinematics) {
    ComputeGravity(View(kinematics, model_));
  }
  /// Computes `coriolis_transposed()`.
  template <int kMore>
  void UpdateCoriolisTransposed(const Kinematics<kMore>& kinematics) {
    ComputeCoriolisTransposed(View(kinematics, model_));
  }

  [[nodiscard]] const RobotModel& model() const { return model_; }
  /// `Y π = M(q) v̇ᵣ + C(q, v) vᵣ + g(q)` with the Coriolis matrix of the Christoffel symbols.
  [[nodiscard]] const Eigen::MatrixXd& torque() const { return torque_; }
  /// `Y π = M(q) v`, the generalized momentum. So `½ vᵀ Y π` is the kinetic energy.
  [[nodiscard]] const Eigen::MatrixXd& momentum() const { return momentum_; }
  /// `Y π = g(q)`
  [[nodiscard]] const Eigen::MatrixXd& gravity() const { return gravity_; }
  /// `Y π = C(q, v)ᵀ v`, which is the same for all factorizations of `C`.
  ///
  /// Together with the previous two, it describes how the momentum changes. This relation does not
  /// contain accelerations, which are difficult to measure:
  ///
  ///     d/dt (M v) = τ + Cᵀ v - g
  [[nodiscard]] const Eigen::MatrixXd& coriolis_transposed() const { return coriolis_transposed_; }

 private:
  using View = internal::KinematicsView<1>;

  void ComputeTorque(const View& kinematics);
  void ComputeMomentum(const View& kinematics);
  void ComputeGravity(const View& kinematics);
  void ComputeCoriolisTransposed(const View& kinematics);

  struct Reference {
    Vector6<double> twist;
    Vector6<double> acceleration;
  };

  RobotModel model_;
  internal::Taylor<Eigen::VectorXd, 0> reference_velocity_;
  internal::Taylor<Eigen::VectorXd, 0> reference_acceleration_;
  internal::BodyArray<Reference> references_;
  Eigen::MatrixXd torque_;
  Eigen::MatrixXd momentum_;
  Eigen::MatrixXd gravity_;
  Eigen::MatrixXd coriolis_transposed_;
};

}  // namespace axode

#endif  // AXODE_ROBOT_REGRESSOR_H_

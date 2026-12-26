/// @file
/// Partial derivatives of a Jacobian.
#ifndef AXODE_ROBOT_JACOBIAN_PARTIALS_H_
#define AXODE_ROBOT_JACOBIAN_PARTIALS_H_

#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>

#include <string_view>
#include <vector>

namespace axode {

/// The partial derivatives `∂J/∂qₖ` of the Jacobian of `FrameMotion(model, frame)`.
///
/// For spherical and free joints, `∂/∂qₖ` is the derivative along the motion with a unit velocity
/// of the degree of freedom `k`. The time derivative of the Jacobian is `J̇ = Σₖ vₖ ∂J/∂qₖ`.
///
/// @code
/// axode::Kinematics<0> kinematics(model);
/// axode::JacobianPartials hand(model, "hand");
/// // In every cycle
/// kinematics.Update(q);
/// hand.Update(kinematics);
/// const auto& by_first_joint = hand.partials()[0];
/// @endcode
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
class JacobianPartials {
 public:
  /// For the neutral configuration. Throws `std::invalid_argument` if the frame belongs to another
  /// model.
  JacobianPartials(RobotModel model, Frame frame);
  /// Throws `std::invalid_argument` if there is no frame with this name.
  JacobianPartials(const RobotModel& model, std::string_view frame)
      : JacobianPartials(model, model.FindFrame(frame)) {}

  /// The kinematics do not have to know any time derivatives.
  template <int kMore>
  void Update(const Kinematics<kMore>& kinematics) {
    Compute(internal::KinematicsView<0>(kinematics, model_));
  }

  [[nodiscard]] const RobotModel& model() const { return model_; }
  [[nodiscard]] const Frame& frame() const { return frame_; }
  /// One matrix per degree of freedom.
  [[nodiscard]] const std::vector<Matrix6X<double>>& partials() const { return partials_; }

 private:
  void Compute(const internal::KinematicsView<0>& kinematics);

  RobotModel model_;
  Frame frame_;
  Matrix6X<double> jacobian_;  // with one column per screw
  std::vector<Matrix6X<double>> partials_;
};

}  // namespace axode

#endif  // AXODE_ROBOT_JACOBIAN_PARTIALS_H_

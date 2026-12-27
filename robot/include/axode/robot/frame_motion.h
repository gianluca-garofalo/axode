/// @file
/// Motion of a frame of a robot, such as its hand.
#ifndef AXODE_ROBOT_FRAME_MOTION_H_
#define AXODE_ROBOT_FRAME_MOTION_H_

#include <axode/mechanics/moving_frame.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>

#include <string_view>

namespace axode {

/// Pose and Jacobian of a frame with respect to a frame of reference, with `kOrder` time
/// derivatives. Both are given along the axes of the reference, which is the world or any other
/// frame of the robot.
///
/// It is a `MovingFrame`, so the tasks and the control laws can use it directly:
///
/// @code
/// axode::FrameMotion<1> hand(model, "hand");
/// // In every cycle
/// kinematics.Update(q, v);
/// hand.Update(kinematics);
/// TrackPose(hand, desired_pose, task);
/// @endcode
///
/// Only joints that move one of the two frames, but not the other one, have columns in the Jacobian
/// that are not zero.
///
/// If two links of the robot touch each other, `Jᵀ [f; n]` contains the wrench on the frame and the
/// opposite one, at the same point, on the link of the reference.
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
template <int kOrder>
class FrameMotion : public MovingFrame<kOrder> {
 public:
  /// Before the first update, the robot is at rest in its neutral configuration. Throws
  /// `std::invalid_argument` if one of the frames belongs to another model.
  FrameMotion(RobotModel model, Frame frame, Frame reference = BodyId::kWorld);
  /// Throws `std::invalid_argument` if there is no frame with one of the names.
  FrameMotion(const RobotModel& model, std::string_view frame,
              std::string_view reference = kWorldName)
      : FrameMotion(model, model.FindFrame(frame), model.FindFrame(reference)) {}

  /// The kinematics may know more than `kOrder` time derivatives.
  template <int kMore>
  void Update(const Kinematics<kMore>& kinematics) {
    Compute(internal::KinematicsView<kOrder>(kinematics, model_));
  }

  [[nodiscard]] const RobotModel& model() const { return model_; }
  [[nodiscard]] const Frame& frame() const { return frame_; }
  [[nodiscard]] const Frame& reference() const { return reference_; }

 private:
  void Compute(const internal::KinematicsView<kOrder>& kinematics);

  RobotModel model_;
  Frame frame_;
  Frame reference_;
};

extern template class FrameMotion<0>;
extern template class FrameMotion<1>;
extern template class FrameMotion<2>;
extern template class FrameMotion<3>;
extern template class FrameMotion<4>;

}  // namespace axode

#endif  // AXODE_ROBOT_FRAME_MOTION_H_

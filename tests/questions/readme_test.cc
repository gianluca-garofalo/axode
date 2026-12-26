// The code of README.md, which is between "begin" and "end".
#include "test_support/is_near.h"
#include "tests/questions/arm.h"

#include <axode/control/tracking_control.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <axode/urdf/urdf.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::Value;
using questions::Arm;
using test_support::IsNear;

TEST(ReadmeTest, HandFollowsAMovingPose) {
  const auto [arm, q, v, a] = Arm();
  axode::Kinematics<2> motion(arm);
  motion.Update(q, v, a);
  const axode::Pose<overdot::Number<2>> desired_pose = motion.PoseOf(arm.FindFrame("hand"));
  const axode::Matrix6<double> stiffness = 400.0 * axode::Matrix6<double>::Identity();
  const axode::Matrix6<double> damping = 40.0 * axode::Matrix6<double>::Identity();
  const VectorXd joint_damping = VectorXd::Constant(7, 0.5);
  VectorXd others;
  VectorXd sent_torques;
  // NOLINTNEXTLINE(readability-identifier-naming): in README.md, it is a function
  const auto SendToMotors = [&](const VectorXd& torques) { sent_torques = torques; };
  // begin readme
  const axode::RobotModel model = axode::LoadUrdf("arm.urdf");
  const Eigen::Index nv = model.nv();      // number of joint velocities
  axode::Kinematics<1> kinematics(model);  // with one time derivative
  axode::DynamicMatrices dynamics(model);
  axode::FrameMotion<1> hand(model, "hand");
  axode::TrackingTask<1> task(6, nv);
  axode::TaskDynamics task_dynamics(6, nv, 0.02);  // fails if the arm is almost stretched out
  axode::PdPlus control(6, nv);

  // In every cycle, with the measured positions q and velocities v
  kinematics.Update(q, v);
  dynamics.Update(kinematics);
  hand.Update(kinematics);
  const axode::EquationOfMotion<>& equation = dynamics.equation_of_motion();
  task.Clear();
  TrackPose(hand, desired_pose, task);
  Check(task_dynamics.Update(equation, task));
  // For motions that do not move the hand, such as those of the elbow of an arm with seven joints
  others = equation.gravity_torques - joint_damping.cwiseProduct(v);
  control.Update(task_dynamics, task, v, stiffness, damping, others);
  SendToMotors(control.torques());
  // end
  // The hand is where it should be and has the right velocity, so only the acceleration is left
  axode::ForwardDynamics forward_dynamics(model);
  forward_dynamics.Update(kinematics, sent_torques);
  const MatrixXd jacobian = Value(hand.jacobian);
  EXPECT_TRUE(IsNear(jacobian * forward_dynamics.acceleration(), jacobian * a, 1e-10));
}

}  // namespace

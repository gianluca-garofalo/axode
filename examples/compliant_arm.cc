// An arm in the simulator MuJoCo. Its hand follows a moving pose. Then somebody pushes the hand,
// and it yields like a spring: a force F displaces it by F / K, where K is the stiffness.
//
// MuJoCo and Axode read the same file. Axode computes the torques, and MuJoCo moves the arm.
// Start the program with the argument --show to watch it.
#include "support/mujoco_robot.h"
#include "support/viewer.h"

#include <axode/control/damping_design.h>
#include <axode/control/tracking_control.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/urdf/urdf.h>
#include <overdot/functions.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <mujoco/mujoco.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <string>

namespace {

using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Number;
using overdot::Value;

/// The desired pose of the hand with its first two time derivatives. The hand runs through a figure
/// eight once, and tilts to and fro. It starts at the given pose, returns to it and stays there.
axode::Pose<Number<2>> DesiredPose(const axode::Pose<double>& start, double t) {
  using Vector = Eigen::Vector3<Number<2>>;
  constexpr double kDuration = 4.0;  // in s
  const Number<2> time = overdot::Time<2>(std::min(t, kDuration));
  const Number<2> progress = 2.0 * std::numbers::pi * time / kDuration;
  const Number<2> angle = progress - sin(progress);  // without velocity at the start and at the end
  axode::Pose<Number<2>> pose;
  pose.setIdentity();
  pose.translation() = overdot::Constant(start.translation()) +
                       Vector(0.08 * sin(2.0 * angle), 0.2 * sin(angle), 0.0);
  pose.linear() =
      Eigen::AngleAxis<Number<2>>(0.4 * sin(angle), Vector::UnitX()).toRotationMatrix() *
      overdot::Constant(start.linear());
  return pose;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string file = ROBOTS "/arm.urdf";
  const axode::RobotModel robot = axode::LoadUrdf(file);
  const support::MujocoModel model = support::LoadIntoMujoco(file, robot);
  const support::MujocoData data(mj_makeData(model.get()));
  const support::JointMap joints(robot, *model);
  support::Viewer viewer(argc, argv, *model);
  constexpr double kStep = 1e-3;  // in s
  model->opt.timestep = kStep;

  VectorXd posture(7);
  posture << 0.0, 0.5, 0.0, 1.6, 0.0, std::numbers::pi - 2.1, 0.0;  // the hand points downwards
  VectorXd q = posture;
  VectorXd v = VectorXd::Zero(7);
  joints.WriteState(q, v, *data);

  // These objects reserve all the memory that they need. The control loop does not allocate any
  axode::Kinematics<1> kinematics(robot);  // with one time derivative
  axode::DynamicMatrices dynamics(robot);
  axode::FrameMotion<1> hand(robot, "hand");
  axode::TrackingTask<1> task(6, robot.nv());
  axode::TaskDynamics task_dynamics(6, robot.nv(), 0.02);  // fails if the arm is stretched out
  axode::DampingDesign damping(6);
  axode::PdPlus control(6, robot.nv());
  kinematics.Update(q, v);
  hand.Update(kinematics);
  const axode::Pose<double> start = Value(hand.pose);

  // The hand as MuJoCo sees it: its position, and the force that somebody applies to its center of
  // mass, which is also the origin of its frame
  const int hand_in_mujoco = mj_name2id(model.get(), mjOBJ_BODY, "hand");
  const Eigen::Map<const Vector3d> position(data->xpos + 3 * hand_in_mujoco);
  Eigen::Map<Vector3d> force(data->xfrc_applied + 6 * hand_in_mujoco);

  constexpr double kStiffness = 1000.0;  // in N/m
  VectorXd gains(6);
  gains << kStiffness, kStiffness, kStiffness, 50.0, 50.0, 50.0;  // in N/m and N m
  const MatrixXd stiffness = gains.asDiagonal();
  VectorXd others(7);
  double largest_error = 0.0;  // in m
  double largest_angle = 0.0;  // in rad
  bool are_limits_kept = true;
  std::puts("time | force on the hand | distance between the hand and its goal | F / K");
  for (int i = 0; i <= 8500; ++i) {
    const double t = i * kStep;
    mj_step1(model.get(), data.get());  // computes what depends on the position and the velocity
    joints.ReadState(*data, q, v);
    kinematics.Update(q, v);
    dynamics.Update(kinematics);
    hand.Update(kinematics);
    const axode::EquationOfMotion<>& equation = dynamics.equation_of_motion();

    // Control: the hand moves as if a spring and a damper connected it with its goal
    const axode::Pose<Number<2>> goal = DesiredPose(start, t);
    task.Clear();
    TrackPose(hand, goal, task);
    Check(task_dynamics.Update(equation, task.jacobian()));
    damping.Update(task_dynamics.inertia(), stiffness, 1.0);
    // Seven joints can do more than move the hand. These torques pull the elbow to where it started
    others = equation.gravity_torques - 20.0 * (q - posture) - 3.0 * v;  // in N m/rad and N m s
    control.Update(task_dynamics, task, v, stiffness, damping.matrix(), others);
    const VectorXd& torques = control.torques();
    joints.WriteTorques(torques, *data);
    // The control law does not know the limits of the joints, so the motion must be slow enough
    are_limits_kept &= (v.cwiseAbs().array() < robot.limits().velocity.array()).all() &&
                       (torques.cwiseAbs().array() < robot.limits().effort.array()).all();

    // The hand needs less than a second to come to rest after the force changed
    const Vector3d displacement = position - Value(goal.translation());
    const Vector3d expected = force / kStiffness;
    if (t < 4.5 || (5.5 < t && t < 6.5) || 7.5 < t) {
      largest_error = std::max(largest_error, (displacement - expected).norm());
      largest_angle = std::max(largest_angle, Value(task.error()).tail<3>().norm());
    }
    if (i % 500 == 0) {
      std::printf("%.1f s | %4.1f N | %4.1f mm | %4.1f mm\n", t, force.norm(),
                  1e3 * displacement.norm(), 1e3 * expected.norm());
    }

    // Simulation
    force = 4.5 <= t && t < 6.5 ? Vector3d(20.0, 50.0, -10.0) : Vector3d::Zero();  // in N
    mj_step2(model.get(), data.get());
    viewer.Show(*data, {Value(goal.translation())});
  }
  std::printf("Largest error: %.2f mm and %.4f rad\n", 1e3 * largest_error, largest_angle);
  if (!are_limits_kept) std::puts("A joint was too fast, or its torque was too large");
  const bool is_good = largest_error < 1e-3 && largest_angle < 1e-2 && are_limits_kept;
  return is_good ? EXIT_SUCCESS : EXIT_FAILURE;
}

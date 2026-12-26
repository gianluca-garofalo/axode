// The hand of an arm with seven joints follows a moving pose, although it starts beside it.
//
// The model of the arm is assembled link by link. `axode::LoadUrdf` would read it from a file.
#include <axode/control/damping_design.h>
#include <axode/control/tracking_control.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/inertia.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <overdot/functions.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <string>
#include <vector>

namespace {

using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Number;
using overdot::Value;

/// Seven links in a row, whose joints turn and bend the arm in alternation.
axode::RobotModel MakeArm() {
  const std::vector<double> lengths = {0.3, 0.2, 0.2, 0.2, 0.2, 0.1, 0.1};  // in m
  const std::vector<double> masses = {4.0, 3.0, 3.0, 2.0, 2.0, 1.0, 1.0};   // in kg
  axode::RobotBuilder builder("arm");
  std::string parent = "world";
  axode::Pose<double> end_of_parent = axode::Pose<double>::Identity();
  for (std::size_t i = 0; i < lengths.size(); ++i) {
    const std::string name = "link" + std::to_string(i + 1);
    const Vector3d axis = i % 2 == 0 ? Vector3d::UnitZ() : Vector3d::UnitY();
    const Vector3d center_of_mass(0.0, 0.0, 0.5 * lengths[i]);
    const Eigen::Matrix3d inertia = 0.005 * masses[i] * Eigen::Matrix3d::Identity();
    builder.AddLink(
        {.name = name,
         .parent = parent,
         .joint = axode::Joint::Revolute(axis),
         .placement = end_of_parent,
         .inertia = axode::Inertia::FromCenterOfMass(masses[i], center_of_mass, inertia)});
    parent = name;
    end_of_parent = Eigen::Translation3d(0.0, 0.0, lengths[i]);
  }
  builder.AddFrame("hand", parent, end_of_parent);
  return builder.Build();
}

/// The desired pose of the hand with its first two time derivatives. The hand points downwards and
/// moves along a circle, while it tilts to and fro.
axode::Pose<Number<2>> DesiredPose(double t) {
  using Vector = Eigen::Vector3<Number<2>>;
  using Rotation = Eigen::AngleAxis<Number<2>>;
  const Number<2> angle = std::numbers::pi * overdot::Time<2>(t);
  axode::Pose<Number<2>> pose;
  pose.setIdentity();
  pose.translation() = Vector(0.5 + 0.1 * cos(angle), 0.1 * sin(angle), 0.3);
  pose.linear() =
      (Rotation(0.3 * sin(angle), Vector::UnitX()) * Rotation(std::numbers::pi, Vector::UnitY()))
          .toRotationMatrix();
  return pose;
}

}  // namespace

int main() {
  const axode::RobotModel model = MakeArm();
  const axode::Frame& elbow = model.FindFrame("link4");
  const Eigen::Index nv = model.nv();

  // These objects reserve all the memory that they need. The control loop does not allocate any
  axode::Kinematics<1> kinematics(model);  // with one time derivative
  axode::DynamicMatrices dynamics(model);
  axode::FrameMotion<1> hand(model, "hand");
  axode::TrackingTask<1> task(6, nv);
  axode::TaskDynamics task_dynamics(6, nv, 0.02);  // fails if the arm is almost stretched out
  axode::DampingDesign damping(6);
  axode::PdPlus control(6, nv);
  axode::ForwardDynamics forward_dynamics(model);  // for the simulation

  VectorXd gains(6);
  gains << 1000.0, 1000.0, 1000.0, 50.0, 50.0, 50.0;  // in N/m and N m
  const MatrixXd stiffness = gains.asDiagonal();
  const VectorXd joint_damping = VectorXd::Constant(nv, 3.0);  // in N m s
  constexpr double kStep = 2e-3;                               // in s

  VectorXd q(7);
  q << 0.2, 0.5, 0.2, 1.3, 0.0, 1.3, 0.0;
  VectorXd v = VectorXd::Zero(nv);
  VectorXd others(nv);
  double distance = 0.0;
  double angle = 0.0;
  double height = 0.0;
  std::puts("time | distance and angle between the hand and its goal | height of the elbow");
  for (int i = 0; i <= 2500; ++i) {
    const double t = i * kStep;
    kinematics.Update(q, v);
    dynamics.Update(kinematics);
    hand.Update(kinematics);
    const axode::EquationOfMotion<>& equation = dynamics.equation_of_motion();

    // Control: the hand moves as if a spring and a damper connected it with its goal
    task.Clear();
    TrackPose(hand, DesiredPose(t), task);
    Check(task_dynamics.Update(equation, task.jacobian()));
    damping.Update(task_dynamics.inertia(), stiffness, 1.0);
    // Seven joints can do more than move the hand. Without these torques, the elbow would fall down
    others = equation.gravity_torques - joint_damping.cwiseProduct(v);
    control.Update(task_dynamics, task, v, stiffness, damping.matrix(), others);

    distance = Value(task.error()).head<3>().norm();
    angle = Value(task.error()).tail<3>().norm();
    height = Value(kinematics.PoseOf(elbow)).translation().z();
    if (i % 250 == 0) {
      std::printf("%.1f | %.1e m, %.1e rad | %.2f m\n", t, distance, angle, height);
    }

    // Simulation
    forward_dynamics.Update(kinematics, control.torques());
    v += kStep * forward_dynamics.acceleration();
    model.Integrate(q, v, kStep, q);
  }
  const bool is_successful = distance < 1e-3 && angle < 1e-2 && height > 0.6;
  return is_successful ? EXIT_SUCCESS : EXIT_FAILURE;
}

#include "robot_arm.h"

#include <axode/control/tracking_task.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/robot/inertia.h>
#include <axode/robot/joint.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <overdot/functions.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Number;
using overdot::Value;

namespace {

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

Controller::Controller(const axode::RobotModel& model)
    : kinematics_(model),
      dynamics_(model),
      hand_(model, "hand"),
      task_(6, model.nv()),
      task_dynamics_(6, model.nv(), 0.02),  // fails if the arm is almost stretched out
      damping_(6),
      control_(6, model.nv()),
      stiffness_(6, 6),
      joint_damping_(VectorXd::Constant(model.nv(), 3.0)),
      others_(model.nv()),
      torques_(VectorXd::Zero(model.nv())) {
  stiffness_.setZero();
  stiffness_.diagonal() << 1000.0, 1000.0, 1000.0, 50.0, 50.0, 50.0;
}

void Controller::Update(double t, const Eigen::Ref<const VectorXd>& q,
                        const Eigen::Ref<const VectorXd>& v) {
  kinematics_.Update(q, v);
  dynamics_.Update(kinematics_);
  hand_.Update(kinematics_);
  const axode::EquationOfMotion<>& equation = dynamics_.equation_of_motion();
  task_.Clear();
  TrackPose(hand_, DesiredPose(t), task_);
  // These torques carry the weight of the arm and slow it down
  others_ = equation.gravity_torques - joint_damping_.cwiseProduct(v);
  if (!task_dynamics_.Update(equation, task_.jacobian()).ok()) {
    // The hand cannot move in all directions. The arm comes to rest instead of following the pose
    torques_ = others_;
    return;
  }
  damping_.Update(task_dynamics_.inertia(), stiffness_, 1.0);
  // Seven joints can do more than move the hand. The other torques keep the elbow from falling down
  control_.Update(task_dynamics_, task_, v, stiffness_, damping_.matrix(), others_);
  torques_ = control_.torques();
}

double Controller::Distance() const { return Value(task_.error()).head<3>().norm(); }

double Controller::Angle() const { return Value(task_.error()).tail<3>().norm(); }

SimulatedArm::SimulatedArm(const axode::RobotModel& model)
    : kinematics_(model), forward_dynamics_(model), q_(7), v_(VectorXd::Zero(7)) {
  q_ << 0.2, 0.5, 0.2, 1.3, 0.0, 1.3, 0.0;
}

void SimulatedArm::Move(const VectorXd& torques, double duration) {
  kinematics_.Update(q_, v_);
  forward_dynamics_.Update(kinematics_, torques);
  v_ += duration * forward_dynamics_.acceleration();
  kinematics_.model().Integrate(q_, v_, duration, q_);
}

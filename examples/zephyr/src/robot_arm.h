// The arm and the control law of ../../robot_arm.cc. Nothing in this file knows about Zephyr.
#ifndef ROBOT_ARM_H_
#define ROBOT_ARM_H_

#include <axode/control/damping_design.h>
#include <axode/control/tracking_control.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>

#include <Eigen/Core>

/// Seven links in a row, whose joints turn and bend the arm in alternation.
axode::RobotModel MakeArm();

/// Makes the hand of the arm follow a circle, as if a spring and a damper connected it with a goal.
///
/// It reserves all of its memory at the beginning, so a control cycle does not allocate any.
class Controller {
 public:
  explicit Controller(const axode::RobotModel& model);

  /// Computes the torques for the measured positions and velocities of the joints.
  void Update(double t, const Eigen::Ref<const Eigen::VectorXd>& q,
              const Eigen::Ref<const Eigen::VectorXd>& v);

  /// Torques of the joints in N m.
  [[nodiscard]] const Eigen::VectorXd& torques() const { return torques_; }
  /// Between the hand and its goal, in m.
  [[nodiscard]] double Distance() const;
  /// The same in rad.
  [[nodiscard]] double Angle() const;

 private:
  axode::Kinematics<1> kinematics_;  // with one time derivative
  axode::DynamicMatrices<> dynamics_;
  axode::FrameMotion<1> hand_;
  axode::TrackingTask<1> task_;
  axode::TaskDynamics<> task_dynamics_;
  axode::DampingDesign damping_;
  axode::PdPlus<> control_;
  Eigen::MatrixXd stiffness_;      // in N/m and N m
  Eigen::VectorXd joint_damping_;  // in N m s
  Eigen::VectorXd others_;
  Eigen::VectorXd torques_;
};

/// Takes the place of a real arm.
class SimulatedArm {
 public:
  explicit SimulatedArm(const axode::RobotModel& model);

  /// Lets the arm move for `duration` seconds with these joint torques.
  void Move(const Eigen::VectorXd& torques, double duration);

  /// Positions of the joints in rad.
  [[nodiscard]] const Eigen::VectorXd& q() const { return q_; }
  /// Velocities of the joints in rad/s.
  [[nodiscard]] const Eigen::VectorXd& v() const { return v_; }

 private:
  axode::Kinematics<1> kinematics_;
  axode::ForwardDynamics forward_dynamics_;
  Eigen::VectorXd q_;
  Eigen::VectorXd v_;
};

#endif  // ROBOT_ARM_H_

// A humanoid robot in the simulator MuJoCo stands on both feet, while it moves its center of mass
// and its hands. The goals of both hands meet, but the hands must not touch each other.
//
// In every control cycle, a quadratic program finds the accelerations of all joints together with
// the forces under the feet. Its cost says what the robot should do, and its constraints say what
// it is able to do. Axode provides both, and the solver DAQP finds the best solution.
//
// Start the program with the argument --show to watch it.
#include "support/mujoco_robot.h"
#include "support/viewer.h"

#include <axode/control/collision_avoidance.h>
#include <axode/control/contact.h>
#include <axode/control/linear_constraints.h>
#include <axode/control/motion_limits.h>
#include <axode/control/quadratic_cost.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/robot/configuration.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/urdf/urdf.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <daqp/api.h>
#include <daqp/utils.h>
#include <mujoco/mujoco.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Constant;
using overdot::Number;
using overdot::Value;

/// Finds the smallest `½ xᵀ H x + gᵀ x` with `lower <= A x <= upper`. Nothing else in this program
/// knows DAQP, so this is the place for another solver.
class QpSolver {
 public:
  /// All problems must have the same size. The first one allocates memory, the others do not.
  /// Throws `std::runtime_error` if there is no solution.
  const VectorXd& Solve(const axode::QuadraticCost& cost,
                        const axode::LinearConstraints<>& constraints) {
    lower_ = constraints.lower().cwiseMax(-DAQP_INF);
    upper_ = constraints.upper().cwiseMin(DAQP_INF);
    solution_.resize(constraints.num_variables());
    multipliers_.resize(constraints.rows());
    problem_.n = static_cast<int>(constraints.num_variables());
    problem_.m = static_cast<int>(constraints.rows());
    problem_.H = cost.hessian().data();
    problem_.f = cost.gradient().data();
    problem_.A = constraints.matrix().data();
    problem_.blower = lower_.data();
    problem_.bupper = upper_.data();
    problem_.sense = workspace_->sense;  // begins with the bounds that were reached the last time
    result_.x = solution_.data();
    result_.lam = multipliers_.data();

    constexpr int kEverything =
        DAQP_UPDATE_Rinv | DAQP_UPDATE_M | DAQP_UPDATE_v | DAQP_UPDATE_d | DAQP_UPDATE_sense;
    int status = workspace_->sense == nullptr
                     ? setup_daqp(&problem_, workspace_.get(), nullptr)
                     : daqp_update_ldp(kEverything, workspace_.get(), &problem_);
    if (status >= 0) {
      daqp_solve(&result_, workspace_.get());
      status = result_.exitflag;
    }
    if (status < 0) throw std::runtime_error("DAQP found no solution: " + std::to_string(status));
    return solution_;
  }

 private:
  struct Deleter {
    void operator()(DAQPWorkspace* workspace) const {
      free_daqp_workspace(workspace);
      free_daqp_ldp(workspace);
      delete workspace;
    }
  };

  VectorXd lower_;
  VectorXd upper_;
  VectorXd solution_;
  VectorXd multipliers_;
  DAQPProblem problem_ = {};
  std::unique_ptr<DAQPWorkspace, Deleter> workspace_{new DAQPWorkspace{}};
  DAQPResult result_ = {};
};

template <typename Scalar>
struct Positions {
  Eigen::Vector3<Scalar> center_of_mass;
  Eigen::Vector3<Scalar> left_hand;
  Eigen::Vector3<Scalar> right_hand;
};

constexpr double kDuration = 8.0;  // in s

/// The desired positions with their first two time derivatives. The robot sways twice and squats
/// once. Each hand moves on an ellipse, and in the middle of the motion, both have the same goal.
Positions<Number<2>> DesiredPositions(const Positions<double>& start, double t) {
  using Vector = Eigen::Vector3<Number<2>>;
  const Number<2> progress = 2.0 * std::numbers::pi * overdot::Time<2>(t) / kDuration;
  const Number<2> angle = progress - sin(progress);  // without velocity at the start and at the end
  const Number<2> way = 0.5 * (1.0 - cos(angle));    // from 0 to 1 and back
  const Vector inwards = Constant(0.5 * (start.right_hand - start.left_hand)) * way;
  const Vector upwards(0.0, 0.0, 0.1 * sin(angle));
  return {Constant(start.center_of_mass) + Vector(0.0, 0.05 * sin(2.0 * angle), -0.1 * way),
          Constant(start.left_hand) + inwards + upwards,
          Constant(start.right_hand) - inwards + upwards};
}

/// The configuration at the start, with bent legs and arms.
VectorXd StartConfiguration(const axode::RobotModel& robot) {
  VectorXd q = robot.NeutralConfiguration();
  for (const std::string side : {"left_", "right_"}) {
    q[robot.FindJoint(side + "hip_pitch").q_index] = -0.4;
    q[robot.FindJoint(side + "knee").q_index] = 0.8;
    q[robot.FindJoint(side + "ankle_pitch").q_index] = -0.4;
    q[robot.FindJoint(side + "shoulder_pitch").q_index] = -0.4;
    q[robot.FindJoint(side + "elbow").q_index] = -1.3;
  }
  return q;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string file = ROBOTS "/humanoid.urdf";
  const axode::RobotModel robot = axode::LoadUrdf(file, {.root_joint = axode::Joint::Free()});
  const support::MujocoModel model = support::LoadIntoMujoco(file, robot);
  const support::MujocoData data(mj_makeData(model.get()));
  const support::JointMap joints(robot, *model);
  support::Viewer viewer(argc, argv, *model);
  constexpr double kStep = 1e-3;  // in s
  model->opt.timestep = kStep;

  // These objects reserve the memory for the control loop
  axode::Kinematics<1> kinematics(robot);  // with one time derivative
  axode::DynamicMatrices dynamics(robot);
  axode::FrameMotion<1> torso(robot, "torso");
  axode::FrameMotion<1> left_hand(robot, "left_hand");
  axode::FrameMotion<1> right_hand(robot, "right_hand");
  axode::FrameMotion<1> left_foot(robot, "left_foot");
  axode::FrameMotion<1> right_foot(robot, "right_foot");
  std::vector<axode::FrameMotion<0>> corners;  // of the soles, where the floor pushes the robot
  for (const axode::Frame& foot : {left_foot.frame(), right_foot.frame()}) {
    for (const double x : {-0.08, 0.14}) {
      for (const double y : {-0.045, 0.045}) {
        corners.emplace_back(
            robot, axode::Frame(foot.body, foot.offset * Eigen::Translation3d(x, y, -0.07)));
      }
    }
  }

  // The robot starts at rest, with its soles on the floor
  VectorXd q = StartConfiguration(robot);
  VectorXd v = VectorXd::Zero(robot.nv());
  kinematics.Update(q, v);
  q[2] -= Value(kinematics.PoseOf(corners.front().frame())).translation().z();
  kinematics.Update(q, v);
  dynamics.Update(kinematics);
  joints.WriteState(q, v, *data);
  const Positions<double> start = {Value(dynamics.centroidal().CenterOfMass()),
                                   Value(kinematics.PoseOf(left_hand.frame())).translation(),
                                   Value(kinematics.PoseOf(right_hand.frame())).translation()};

  // The tasks: the positions of the center of mass and of the hands, an upright torso, and the
  // posture of the start. The last ones hardly count, but they decide what the others leave open
  const Index nv = robot.nv();
  const auto start_posture = Constant(q);
  const auto upright = Constant(Eigen::Matrix3d::Identity());
  axode::ConfigurationError<1> posture(robot);
  overdot::MatrixX<1> center_of_mass_jacobian(3, nv);
  const Index task_rows = 12 + nv;
  axode::TrackingTask<1> task(task_rows, nv);
  VectorXd weights(task_rows);
  weights << VectorXd::Constant(9, 1.0), VectorXd::Constant(3, 0.1), VectorXd::Constant(nv, 1e-5);
  constexpr double kRate = 10.0;  // of the decay of all errors, in 1/s

  // The variables of the quadratic program are [v̇; f], the accelerations and the forces at the
  // corners
  const Index num_forces = 3 * static_cast<Index>(corners.size());
  const Index num_variables = nv + num_forces;
  const VectorXd no_forces = VectorXd::Zero(num_forces);
  const VectorXd weights_of_forces = VectorXd::Constant(num_forces, 1e-6);
  const axode::Limits& limits = robot.limits();
  VectorXd effort = limits.effort;
  effort.head<6>().setZero();  // nothing drives the free joint
  const axode::FrictionPyramid floor = {.friction = 0.6};
  const axode::Capsule ball = {.a = Vector3d::Zero(), .b = Vector3d::Zero(), .radius = 0.045};
  constexpr double kMargin = 0.02;                              // between the hands, in m
  const Index max_rows = 12 + 2 * nv + 1;                       // feet, joints, and distance
  const Index max_rows_of_forces = nv + (floor.sides + 1) * 8;  // torques, and all corners
  axode::LinearConstraints<1> desired_velocity(task_rows, nv);
  axode::LinearConstraints desired_acceleration(task_rows, num_variables);
  axode::QuadraticCost cost(num_variables);
  overdot::VectorX<1> joint_positions(nv);
  axode::BodyDistance<1> distance_of_hands(nv);
  axode::LinearConstraints<1> velocity_constraints(max_rows, nv);
  axode::LinearConstraints constraints(max_rows_of_forces + max_rows, num_variables);
  MatrixXd torque_matrix(nv, num_variables);
  VectorXd bias(nv);
  VectorXd torques(nv);
  QpSolver solver;

  // The checks use the positions that MuJoCo reports
  const auto position_of = [&](const char* name) {
    const int body = mj_name2id(model.get(), mjOBJ_BODY, name);
    return Eigen::Map<const Vector3d>(data->xpos + 3 * body);
  };
  const Eigen::Map<const Vector3d> center_of_mass(data->subtree_com);
  const Eigen::Map<const Vector3d> left_position = position_of("left_hand");
  const Eigen::Map<const Vector3d> right_position = position_of("right_hand");
  const Eigen::Map<const Vector3d> foot_position = position_of("left_foot");
  const Vector3d foot_start = Value(kinematics.PoseOf(left_foot.frame())).translation();
  double largest_com_error = 0.0;  // in m, like the others
  double largest_hand_error = 0.0;
  double smallest_distance = 1.0;
  double largest_slip = 0.0;
  bool are_limits_kept = true;
  std::puts(
      "time | error of the center of mass | errors of the hands | distance between the hands");
  for (int i = 0; i * kStep <= kDuration; ++i) {
    const double t = i * kStep;
    mj_step1(model.get(), data.get());  // computes what depends on the position and the velocity
    joints.ReadState(*data, q, v);
    kinematics.Update(q, v);
    dynamics.Update(kinematics);
    for (auto* frame : {&torso, &left_hand, &right_hand, &left_foot, &right_foot}) {
      frame->Update(kinematics);
    }

    // What the robot should do: all errors of its tasks decay, and the forces are small
    const Positions<Number<2>> goals = DesiredPositions(start, t);
    dynamics.centroidal().CenterOfMassJacobian(center_of_mass_jacobian);
    posture.Update(kinematics, start_posture);
    task.Clear();
    TrackCoordinates(dynamics.centroidal().CenterOfMass(), center_of_mass_jacobian,
                     goals.center_of_mass, task);
    TrackPoint(left_hand, goals.left_hand, task);
    TrackPoint(right_hand, goals.right_hand, task);
    TrackOrientation(torso, upright, task);
    TrackJoints(posture.error(), posture.reference_velocity(), task);
    desired_velocity.Clear();
    FollowReference(task, kRate, desired_velocity);
    desired_acceleration.Clear();
    Differentiate(desired_velocity, v, kRate, 0, desired_acceleration);
    cost.Clear();
    cost.AddLeastSquares(desired_acceleration.matrix(), desired_acceleration.lower(), weights);
    cost.AddDeviation(no_forces, weights_of_forces, nv);

    // What it is able to do: the feet stand still, the joints stay within their limits, and the
    // hands keep their distance
    DofPositions(kinematics, joint_positions);
    ComputeDistance(left_hand, ball, right_hand, ball, distance_of_hands);
    velocity_constraints.Clear();
    KeepAtRest(left_foot.jacobian, velocity_constraints);
    KeepAtRest(right_foot.jacobian, velocity_constraints);
    LimitMotion(joint_positions, limits.lower, limits.upper, limits.velocity, kRate,
                velocity_constraints);
    AvoidCollision(distance_of_hands, kMargin, kRate, velocity_constraints);
    constraints.Clear();
    Differentiate(velocity_constraints, v, kRate, 0, constraints);
    // The torques are limited as well. They follow from the equation of motion,
    // τ = M v̇ + C v + g - Jᵀ f. The feet push the floor, but not too much to the side
    const axode::EquationOfMotion<>& equation = dynamics.equation_of_motion();
    torque_matrix.leftCols(nv) = equation.mass_matrix;
    Index force = nv;
    for (axode::FrameMotion<0>& corner : corners) {
      corner.Update(kinematics);
      torque_matrix.middleCols<3>(force) = -corner.jacobian.topRows<3>().transpose();
      LimitContactForce(floor, force, constraints);
      force += 3;
    }
    bias.noalias() = equation.coriolis_matrix * v;
    bias += equation.gravity_torques;
    AddBounds(torque_matrix, -effort - bias, effort - bias, constraints);

    torques.noalias() = torque_matrix * solver.Solve(cost, constraints);
    torques += bias;
    torques.head<6>().setZero();  // the solver leaves small errors
    joints.WriteTorques(torques, *data);

    const double com_error = (center_of_mass - Value(goals.center_of_mass)).norm();
    const double left_error = (left_position - Value(goals.left_hand)).norm();
    const double right_error = (right_position - Value(goals.right_hand)).norm();
    const double distance = (left_position - right_position).norm() - 2.0 * ball.radius;
    largest_com_error = std::max(largest_com_error, com_error);
    if (Value(goals.left_hand - goals.right_hand).norm() > 0.2) {  // the hands can reach them
      largest_hand_error = std::max({largest_hand_error, left_error, right_error});
    }
    smallest_distance = std::min(smallest_distance, distance);
    largest_slip = std::max(largest_slip, (foot_position - foot_start).norm());
    const auto angles = q.tail(nv - 6).array();  // of all joints except for the free one
    are_limits_kept &= (angles > limits.lower.tail(nv - 6).array() - 1e-5).all() &&
                       (angles < limits.upper.tail(nv - 6).array() + 1e-5).all() &&
                       (torques.cwiseAbs().array() < effort.array() + 1e-6).all();
    if (i % 500 == 0) {
      std::printf("%.1f s | %4.2f mm | %5.2f mm, %5.2f mm | %5.1f mm\n", t, 1e3 * com_error,
                  1e3 * left_error, 1e3 * right_error, 1e3 * distance);
    }

    mj_step2(model.get(), data.get());
    viewer.Show(*data, {Value(goals.left_hand), Value(goals.right_hand)});
  }
  std::printf("Largest errors: %.2f mm of the center of mass, %.2f mm of the hands\n",
              1e3 * largest_com_error, 1e3 * largest_hand_error);
  std::printf("Smallest distance between the hands: %.2f mm, motion of the left foot: %.2f mm\n",
              1e3 * smallest_distance, 1e3 * largest_slip);
  if (!are_limits_kept) std::puts("A joint left its range, or its torque was too large");
  const bool is_good = largest_com_error < 2e-3 && largest_hand_error < 2e-3 &&
                       smallest_distance > kMargin - 1e-3 && largest_slip < 5e-3 && are_limits_kept;
  return is_good ? EXIT_SUCCESS : EXIT_FAILURE;
}

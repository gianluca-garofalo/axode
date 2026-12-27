// Contacts, closed chains and wheels in docs/questions.md, which shows the code between "begin" and
// "end".
#include "test_support/is_near.h"

#include <axode/control/contact.h>
#include <axode/control/linear_constraints.h>
#include <axode/control/rolling.h>
#include <axode/mechanics/constrained_motion.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/velocity_change.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/inertia.h>
#include <axode/robot/inverse_dynamics.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/linearization.h>
#include <axode/robot/model_operations.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/urdf/urdf.h>
#include <overdot/matrix.h>
#include <overdot/null_space.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace {

using Eigen::MatrixXd;
using Eigen::Vector2d;
using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Derivative;
using overdot::Value;
using test_support::IsNear;

/// A humanoid robot that stands still with bent knees and leans to one side.
class StandingRobotTest : public testing::Test {
 protected:
  StandingRobotTest() {
    for (const std::string side : {"left_", "right_"}) {
      model_.SetJointPosition(side + "hip_pitch", -0.3, q_);
      model_.SetJointPosition(side + "knee", 0.6, q_);
      model_.SetJointPosition(side + "ankle_pitch", -0.3, q_);
      model_.SetJointPosition(side + "hip_roll", 0.1, q_);
      model_.SetJointPosition(side + "ankle_roll", -0.1, q_);
    }
    axode::Kinematics<1> kinematics(model_);
    kinematics.Update(q_, VectorXd::Zero(model_.nv()));
    dynamics_.Update(kinematics);
    left_foot_.Update(kinematics);
    right_foot_.Update(kinematics);
  }

  const axode::RobotModel model_ =
      axode::LoadUrdf("humanoid.urdf", {.root_joint = axode::Joint::Free()});
  VectorXd q_ = model_.NeutralConfiguration();
  axode::DynamicMatrices<> dynamics_{model_};
  axode::FrameMotion<1> left_foot_{model_, "left_foot"};
  axode::FrameMotion<1> right_foot_{model_, "right_foot"};
};

TEST_F(StandingRobotTest, TorquesAndContactForces) {
  const Eigen::Index nv = model_.nv();
  const axode::EquationOfMotion<>& equation = dynamics_.equation_of_motion();
  const axode::FrameMotion<1>& left_foot = left_foot_;
  const axode::FrameMotion<1>& right_foot = right_foot_;
  // begin standing
  const Eigen::Index num_motors = nv - 6;  // the first six velocities are those of the free base
  MatrixXd effect(nv, num_motors + 12);    // of the motors and of the wrenches at both feet
  effect << MatrixXd::Identity(nv, nv).rightCols(num_motors), Value(left_foot.jacobian).transpose(),
      Value(right_foot.jacobian).transpose();
  VectorXd cost = VectorXd::Ones(num_motors + 12);
  cost.segment(num_motors + 3, 3).setConstant(100.0);  // of the moments, which could tip the feet
  cost.tail(3).setConstant(100.0);
  const MatrixXd scaled = effect * cost.cwiseInverse().asDiagonal();
  const VectorXd smallest =
      scaled.completeOrthogonalDecomposition().solve(equation.gravity_torques).cwiseQuotient(cost);
  const VectorXd torques = smallest.head(num_motors);
  const VectorXd wrenches = smallest.tail(12);  // [f; n] of the left foot, then of the right one
  // end
  EXPECT_TRUE(IsNear(wrenches.segment<3>(0) + wrenches.segment<3>(6),
                     Vector3d(0.0, 0.0, 9.81 * model_.TotalMass()), 1e-10));
  // Both feet push near the middle of their soles, although one of them carries far more than the
  // other: https://robotics.stackexchange.com/questions/2062
  for (const Eigen::Index foot : {0, 6}) {
    const std::optional<Vector3d> center = axode::ZeroMomentPoint(wrenches.segment<6>(foot));
    ASSERT_TRUE(center);
    EXPECT_LT(std::abs(center->y()), 0.005);  // the soles are 0.09 m wide
    EXPECT_GT(wrenches[foot + 2], 80.0);
  }
  // begin forces_of_torques
  overdot::MatrixX<1> feet(12, nv);
  feet << left_foot.jacobian, right_foot.jacobian;
  VectorXd generalized_forces = VectorXd::Zero(nv);  // no motor moves the base
  generalized_forces.tail(num_motors) = torques;
  axode::ConstrainedMotion motion(12, nv);
  motion.Update(equation, VectorXd::Zero(nv), generalized_forces, feet);
  // motion.acceleration() and motion.constraint_force()
  // end
  EXPECT_LT(motion.acceleration().norm(), 1e-9);
  EXPECT_TRUE(IsNear(motion.constraint_force(), wrenches, 1e-10));
}

TEST_F(StandingRobotTest, OneFoot) {
  // begin one_foot
  const axode::RobotModel robot = axode::LoadUrdf("humanoid.urdf");  // fixed to the world
  const axode::RobotModel standing = axode::Reroot(robot, robot.FindBody("left_foot").id);
  // end
  VectorXd q = standing.NeutralConfiguration();
  for (const axode::Body& body : standing.bodies()) {
    if (body.joint.nv() == 0) continue;
    standing.SetJointPosition(body.joint_name, model_.JointPosition(body.joint_name, q_), q);
  }
  axode::InverseDynamics inverse_dynamics(standing);
  const VectorXd zero = VectorXd::Zero(standing.nv());
  inverse_dynamics.Update(q, zero, zero);

  // With a free base, the wrench at the foot is one more unknown. The motors have no choice
  const Eigen::Index nv = model_.nv();
  MatrixXd effect(nv, nv);
  effect << MatrixXd::Identity(nv, nv).rightCols(nv - 6), Value(left_foot_.jacobian).transpose();
  const VectorXd expected =
      effect.partialPivLu().solve(dynamics_.equation_of_motion().gravity_torques);
  for (const axode::Body& body : standing.bodies()) {
    if (body.joint.nv() == 0) continue;
    EXPECT_NEAR(inverse_dynamics.torques()[body.v_index],
                expected[model_.FindJoint(body.joint_name).v_index - 6], 1e-10)
        << body.joint_name;
  }
}

TEST(ClosedChainTest, FourBarLinkage) {
  const auto rod = [](double length, double mass) {
    const Vector3d moments(1e-4, mass * length * length / 12.0, mass * length * length / 12.0);
    return axode::Inertia::FromCenterOfMass(mass, {0.5 * length, 0.0, 0.0}, moments.asDiagonal());
  };
  const auto at = [](double x) { return axode::Pose<double>(Eigen::Translation3d(x, 0.0, 0.0)); };
  // begin four_bar
  const axode::Joint hinge = axode::Joint::Revolute(Vector3d::UnitY());
  const axode::RobotModel linkage =
      axode::RobotBuilder("four-bar linkage")
          .AddLink({.name = "crank", .joint = hinge, .inertia = rod(0.2, 0.5)})
          .AddLink({.name = "coupler",
                    .parent = "crank",
                    .joint = hinge,
                    .placement = at(0.2),
                    .inertia = rod(0.5, 1.0)})
          .AddLink(
              {.name = "rocker", .joint = hinge, .placement = at(0.5), .inertia = rod(0.4, 0.8)})
          // The last hinge, where the chain is cut
          .AddFrame("end of coupler", "coupler", at(0.5))
          .AddFrame("end of rocker", "rocker", at(0.4))
          .Build();
  axode::FrameMotion<1> gap(linkage, "end of coupler", "end of rocker");
  axode::ConstrainedMotion motion(2, linkage.nv());
  // end
  axode::Kinematics<1> kinematics(linkage);
  axode::DynamicMatrices dynamics(linkage);
  const auto close = [&](VectorXd q) {
    const VectorXd v = VectorXd::Zero(3);
    // begin parallel_robot
    for (int i = 0; i < 20; ++i) {
      kinematics.Update(q, v);
      gap.Update(kinematics);
      const MatrixXd others = Value(gap.jacobian).topRightCorner(3, 2);
      const Vector3d opening = Value(gap.pose).translation();
      q.tail<2>() -= others.completeOrthogonalDecomposition().solve(opening);
    }
    // end
    return q;
  };
  const VectorXd closed = close(Vector3d(-1.0, 0.5, -1.2));
  // The hinge is where the circles of the coupler and of the rocker intersect
  const Vector3d hinge_of_crank = 0.2 * Vector3d(std::cos(1.0), 0.0, std::sin(1.0));
  const Vector3d last_hinge =
      Value(kinematics.PoseOf(linkage.FindFrame("end of coupler"))).translation();
  EXPECT_EQ(closed[0], -1.0);
  EXPECT_LT(Value(gap.pose).translation().norm(), 1e-14);
  EXPECT_NEAR((last_hinge - hinge_of_crank).norm(), 0.5, 1e-14);
  EXPECT_NEAR((last_hinge - Vector3d(0.5, 0.0, 0.0)).norm(), 0.4, 1e-14);

  // Lets the linkage swing for a second. Returns the change of its energy and the largest gap.
  const VectorXd torques = VectorXd::Zero(3);
  const auto swing = [&](double time_step) {
    VectorXd q = closed;
    VectorXd v = VectorXd::Zero(3);
    double first_energy = 0.0;
    double energy = 0.0;
    double largest_gap = 0.0;
    for (int i = 0; i * time_step <= 1.0; ++i) {
      // begin four_bar_cycle
      kinematics.Update(q, v);
      dynamics.Update(kinematics);
      gap.Update(kinematics);
      overdot::MatrixX<1> jacobian(2, linkage.nv());  // the end moves neither along x nor along z
      jacobian << gap.jacobian.row(0), gap.jacobian.row(2);
      const Eigen::Vector2d opening(Value(gap.pose).translation().x(),
                                    Value(gap.pose).translation().z());
      const VectorXd rate = -40.0 * Value(jacobian) * v - 400.0 * opening;  // closes it again
      motion.Update(dynamics.equation_of_motion(), v, torques, jacobian, rate);
      v += time_step * motion.acceleration();
      linkage.Integrate(q, v, time_step, q);
      // end
      energy = 0.5 * v.dot(dynamics.equation_of_motion().mass_matrix * v) +
               Value(dynamics.centroidal().PotentialEnergy());
      if (i == 0) first_energy = energy;
      largest_gap = std::max(largest_gap, opening.norm());
    }
    return Vector2d(energy - first_energy, largest_gap);
  };
  // Both come from the method of Euler, so they shrink with the time step
  const Vector2d coarse = swing(1e-3);
  const Vector2d fine = swing(1e-4);
  EXPECT_LT(coarse[1], 2e-3);
  EXPECT_LT(fine[1], 2e-4);
  EXPECT_NEAR(coarse[0] / fine[0], 10.0, 1.5);

  // With the torque for a desired motion, the crank has the desired acceleration.
  // Asked, for example, here: https://robotics.stackexchange.com/questions/2289
  const VectorXd w = VectorXd::Constant(1, 3.0);
  const VectorXd dw = VectorXd::Constant(1, -5.0);
  axode::VelocityChange<> crank(1, 3);
  const auto jacobian_for = [&](const VectorXd& v) {
    kinematics.Update(closed, v);
    gap.Update(kinematics);
    overdot::MatrixX<1> jacobian(2, 3);
    jacobian << gap.jacobian.row(0), gap.jacobian.row(2);
    return jacobian;
  };
  const MatrixXd rates =
      Value(overdot::SmoothNullSpaceBasis(jacobian_for(VectorXd::Zero(3)), {1, 2}));
  const VectorXd v = rates * w;
  const overdot::MatrixX<1> jacobian = jacobian_for(v);
  dynamics.Update(kinematics);
  // begin crank
  const overdot::MatrixX<1> t = overdot::SmoothNullSpaceBasis(jacobian, {1, 2});  // v = t * w
  crank.Update(dynamics.equation_of_motion(), t);
  const axode::EquationOfMotion<>& alone = crank.equation_of_motion();
  const VectorXd torque =
      alone.mass_matrix * dw + alone.coriolis_matrix * w + alone.gravity_torques;
  // end
  motion.Update(dynamics.equation_of_motion(), v, Vector3d(torque[0], 0.0, 0.0), jacobian);
  EXPECT_NEAR(motion.acceleration()[0], dw[0], 1e-10);
}

TEST(WheelsTest, VehicleWithTwoDrives) {
  const double radius = 0.1;
  const auto at = [](double y, double z) {
    return axode::Pose<double>(Eigen::Translation3d(0.0, y, z));
  };
  const axode::Inertia disk = axode::Inertia::FromCenterOfMass(
      0.7, Vector3d::Zero(), Vector3d(0.00175, 0.0035, 0.00175).asDiagonal());
  const axode::Inertia body =
      axode::Inertia::FromCenterOfMass(12.0, {0.0, 0.0, 0.1}, Vector3d(0.2, 0.3, 0.4).asDiagonal());
  const axode::Joint axle = axode::Joint::Revolute(Vector3d::UnitY());
  const axode::RobotModel vehicle =
      axode::RobotBuilder("vehicle")
          .AddLink({.name = "chassis",
                    .joint = axode::Joint::Planar(Vector3d::UnitZ()),  // x, y and the heading
                    .placement = at(0.0, radius),
                    .inertia = body})
          .AddLink({.name = "left",
                    .parent = "chassis",
                    .joint = axle,
                    .placement = at(0.25, 0.0),
                    .inertia = disk})
          .AddLink({.name = "right",
                    .parent = "chassis",
                    .joint = axle,
                    .placement = at(-0.25, 0.0),
                    .inertia = disk})
          .Build();
  axode::FrameMotion<1> left(vehicle, "left");
  axode::FrameMotion<1> right(vehicle, "right");
  axode::LinearConstraints<1> rolling(6, vehicle.nv());
  axode::Kinematics<1> kinematics(vehicle);
  const VectorXd q{{0.3, -0.2, 0.8, 1.0, 2.0}};
  const double speed = 0.7;
  const double turning = 0.4;
  const Vector2d expected((speed - 0.25 * turning) / radius, (speed + 0.25 * turning) / radius);
  VectorXd v(5);
  v << speed * std::cos(q[2]), speed * std::sin(q[2]), turning, expected;
  // begin wheel_speeds
  // In every cycle
  kinematics.Update(q, v);
  left.Update(kinematics);
  right.Update(kinematics);
  rolling.Clear();
  Check(RollWheel(left, Vector3d::UnitY(), radius, rolling));
  Check(RollWheel(right, Vector3d::UnitY(), radius, rolling));
  // The rates of the wheels for a motion of the chassis: rolling.matrix() * v has to be zero
  const Vector3d chassis(speed * std::cos(q[2]), speed * std::sin(q[2]), turning);
  const MatrixXd a = Value(rolling.matrix());
  const Eigen::Vector2d rates =
      a.rightCols(2).colPivHouseholderQr().solve(-a.leftCols(3) * chassis);
  // end
  EXPECT_TRUE(IsNear(rates, expected, 1e-13));

  // The equation of motion without the forces at the wheels, and the one with them
  axode::DynamicMatrices dynamics(vehicle);
  dynamics.Update(kinematics);
  const auto basis = overdot::NullSpaceBasis(rolling.matrix());
  axode::VelocityChange change(2, vehicle.nv());
  change.Update(dynamics.equation_of_motion(), basis);
  const axode::EquationOfMotion<>& equation = change.equation_of_motion();
  const VectorXd torques{{0.0, 0.0, 0.0, 0.3, 0.5}};
  const Vector2d w = Value(basis).transpose() * v;
  const Vector2d rate_of_w = equation.mass_matrix.llt().solve(
      Value(basis).transpose() * torques - equation.coriolis_matrix * w - equation.gravity_torques);
  axode::ConstrainedMotion motion(6, vehicle.nv());
  motion.Update(dynamics.equation_of_motion(), v, torques, rolling.matrix());
  EXPECT_TRUE(
      IsNear(Value(basis) * rate_of_w + Derivative<1>(basis) * w, motion.acceleration(), 1e-12));
}

// Asked, for example, here: https://robotics.stackexchange.com/questions/21303
TEST(WheelsTest, MecanumWheels) {
  const double radius = 0.1;
  const axode::Inertia disk = axode::Inertia::FromCenterOfMass(
      1.0, Vector3d::Zero(), Vector3d(0.0025, 0.005, 0.0025).asDiagonal());
  axode::RobotBuilder builder("vehicle");
  builder.AddLink({.name = "chassis",
                   .joint = axode::Joint::Planar(Vector3d::UnitZ()),
                   .inertia = axode::Inertia::FromCenterOfMass(
                       20.0, Vector3d::Zero(), Vector3d(0.5, 0.6, 0.8).asDiagonal())});
  const MatrixXd centers{{0.3, 0.3, -0.3, -0.3}, {0.25, -0.25, 0.25, -0.25}, {0.0, 0.0, 0.0, 0.0}};
  const MatrixXd rollers{{1.0, 1.0, 1.0, 1.0}, {-1.0, 1.0, 1.0, -1.0}, {0.0, 0.0, 0.0, 0.0}};
  for (int i = 0; i < 4; ++i) {
    builder.AddLink({.name = std::to_string(i),
                     .parent = "chassis",
                     .joint = axode::Joint::Revolute(Vector3d::UnitY()),
                     .placement = axode::Pose<double>(Eigen::Translation3d(centers.col(i))),
                     .inertia = disk});
  }
  const axode::RobotModel vehicle = builder.Build();
  std::vector<axode::FrameMotion<1>> wheels;
  wheels.reserve(4);
  for (int i = 0; i < 4; ++i) wheels.emplace_back(vehicle, std::to_string(i));
  const axode::Frame& chassis = vehicle.FindFrame("chassis");

  // From the formulas of textbooks: the rates of the wheels for a motion of the chassis along its
  // own axes, and the equation of motion of the chassis
  const Vector3d motion_of_chassis(0.6, -0.35, 0.5);
  MatrixXd rates(4, 3);
  for (int i = 0; i < 4; ++i) {
    const double sign = rollers(1, i);
    rates.row(i) << 1.0, sign, sign * centers(0, i) - centers(1, i);
  }
  rates /= radius;
  const Eigen::Matrix3d turn = Eigen::AngleAxisd(0.9, Vector3d::UnitZ()).toRotationMatrix();
  const Vector3d inertia(24.0, 24.0, 0.8 + 4.0 * (0.0025 + 0.3 * 0.3 + 0.25 * 0.25));
  const VectorXd torques{{0.3, -0.7, 1.1, 0.4}};
  MatrixXd mass = 0.005 * rates.transpose() * rates;
  mass.diagonal() += inertia;
  const Vector3d centrifugal = 24.0 * Vector3d(0.0, 0.0, 0.5).cross(Vector3d(0.6, -0.35, 0.0));
  const Vector3d rate_of_motion = mass.llt().solve(rates.transpose() * torques - centrifugal);
  const Vector3d expected =
      turn * (rate_of_motion + Vector3d(0.0, 0.0, 0.5).cross(Vector3d(0.6, -0.35, 0.0)));

  VectorXd q(7);
  q << 0.4, -0.3, 0.9, 0.1, 0.2, 0.3, 0.4;
  VectorXd v(7);
  v << turn * motion_of_chassis, rates * motion_of_chassis;
  axode::Kinematics<1> kinematics(vehicle);
  kinematics.Update(q, v);
  axode::LinearConstraints<1> rolling(3, 7);
  overdot::MatrixX<1> jacobian(4, 7);
  for (int i = 0; i < 4; ++i) {
    axode::FrameMotion<1>& wheel = wheels[static_cast<std::size_t>(i)];
    const Vector3d axis_of_roller = rollers.col(i);
    // begin mecanum
    // In every cycle, for the wheel i. The axis of the roller at the ground is given in the chassis
    wheel.Update(kinematics);
    rolling.Clear();
    Check(RollWheel(wheel, Vector3d::UnitY(), radius, rolling));
    const Eigen::Vector3<overdot::Number<1>> roller =
        kinematics.PoseOf(chassis).linear() * overdot::Constant(axis_of_roller);
    jacobian.row(i).noalias() = roller.transpose() * rolling.matrix();
    // end
  }
  EXPECT_LT((Value(jacobian) * v).norm(), 1e-13);
  axode::DynamicMatrices dynamics(vehicle);
  dynamics.Update(kinematics);
  VectorXd generalized_forces = VectorXd::Zero(7);
  generalized_forces.tail(4) = torques;
  axode::ConstrainedMotion motion(4, 7);
  motion.Update(dynamics.equation_of_motion(), v, generalized_forces, jacobian);
  EXPECT_TRUE(IsNear(motion.acceleration().head<3>(), expected, 1e-12));
}

// A frequent question, for example https://robotics.stackexchange.com/questions/43
TEST(WheelsTest, BalancingRobot) {
  const double radius = 0.1;
  const auto at = [](double y, double z) {
    return axode::Pose<double>(Eigen::Translation3d(0.0, y, z));
  };
  const axode::Inertia disk = axode::Inertia::FromCenterOfMass(
      0.5, Vector3d::Zero(), Vector3d(0.00125, 0.0025, 0.00125).asDiagonal());
  const axode::Inertia body =
      axode::Inertia::FromCenterOfMass(5.0, {0.0, 0.0, 0.4}, Vector3d(0.2, 0.2, 0.05).asDiagonal());
  const axode::Joint about_y = axode::Joint::Revolute(Vector3d::UnitY());
  const axode::RobotModel model =
      axode::RobotBuilder("balancing robot")
          .AddLink({.name = "axle",
                    .joint = axode::Joint::Planar(Vector3d::UnitZ()),
                    .placement = at(0.0, radius)})
          .AddLink({.name = "body", .parent = "axle", .joint = about_y, .inertia = body})
          .AddLink({.name = "left",
                    .parent = "body",
                    .joint = about_y,
                    .placement = at(0.2, 0.0),
                    .inertia = disk})
          .AddLink({.name = "right",
                    .parent = "body",
                    .joint = about_y,
                    .placement = at(-0.2, 0.0),
                    .inertia = disk})
          .Build();
  const VectorXd zero = VectorXd::Zero(6);
  axode::Kinematics<2> kinematics(model);
  axode::FrameMotion<1> left(model, "left");
  axode::FrameMotion<1> right(model, "right");
  axode::LinearConstraints<1> rolling(6, 6);
  const auto roll = [&] {
    left.Update(kinematics);
    right.Update(kinematics);
    rolling.Clear();
    Check(RollWheel(left, Vector3d::UnitY(), radius, rolling));
    Check(RollWheel(right, Vector3d::UnitY(), radius, rolling));
  };
  kinematics.Update(zero, zero, zero);
  roll();
  axode::Linearization linearization(model);
  linearization.Update(kinematics);
  // begin balance
  // Every column is a velocity that the wheels allow
  MatrixXd n = MatrixXd::Zero(6, 3);
  n(0, 0) = 1.0;  // driving
  n(2, 1) = 1.0;  // turning
  n(3, 2) = 1.0;  // tilting
  const MatrixXd a = Value(rolling.matrix());
  n.bottomRows(2) = a.rightCols(2).colPivHouseholderQr().solve(-a.leftCols(4) * n.topRows(4));

  const Eigen::LLT<MatrixXd> mass(n.transpose() * linearization.mass_matrix() * n);
  MatrixXd state_matrix = MatrixXd::Zero(6, 6);
  state_matrix.topRightCorner(3, 3).setIdentity();
  state_matrix.bottomLeftCorner(3, 3) =
      -mass.solve(n.transpose() * linearization.stiffness_matrix() * n);
  MatrixXd input_matrix = MatrixXd::Zero(6, 2);  // for the torques of both motors
  input_matrix.bottomRows(3) = mass.solve(n.bottomRows(2).transpose());
  // end

  // The same from the robot whose wheels roll without slipping
  axode::DynamicMatrices dynamics(model);
  axode::ConstrainedMotion motion(6, 6);
  const auto acceleration = [&](double tilt, const Vector2d& torques) {
    const VectorXd q{{0.0, 0.0, 0.0, tilt, 0.0, 0.0}};
    kinematics.Update(q, zero, zero);
    roll();
    dynamics.Update(kinematics);
    VectorXd generalized_forces = zero;
    generalized_forces.tail(2) = torques;
    motion.Update(dynamics.equation_of_motion(), zero, generalized_forces, rolling.matrix());
    const VectorXd& result = motion.acceleration();
    return Vector3d(result[0], result[2], result[3]);
  };
  const double h = 1e-5;
  EXPECT_TRUE(IsNear(state_matrix.bottomRows(3).col(2),
                     (acceleration(h, {0.0, 0.0}) - acceleration(-h, {0.0, 0.0})) / (2.0 * h),
                     1e-7));
  EXPECT_TRUE(IsNear(input_matrix.bottomRows(3).col(0), acceleration(0.0, {1.0, 0.0}), 1e-12));
  EXPECT_TRUE(IsNear(input_matrix.bottomRows(3).col(1), acceleration(0.0, {0.0, 1.0}), 1e-12));
  EXPECT_GT(state_matrix(5, 2), 0.0);  // falls without control
}

}  // namespace

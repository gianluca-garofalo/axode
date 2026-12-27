// Robots and files in docs/questions.md, which shows the code between "begin" and "end".
#include "test_support/is_near.h"
#include "tests/questions/arm.h"

#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/graphviz.h>
#include <axode/robot/inertia.h>
#include <axode/robot/inverse_dynamics.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/linearization.h>
#include <axode/robot/model_operations.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/exponential.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <axode/urdf/urdf.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/transform.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using Eigen::Matrix2d;
using Eigen::Matrix3d;
using Eigen::Vector2d;
using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Derivative;
using overdot::Value;
using questions::Arm;
using test_support::IsNear;

VectorXd Torques(const axode::RobotModel& model, const VectorXd& q, const VectorXd& v,
                 const VectorXd& a) {
  axode::InverseDynamics inverse_dynamics(model);
  inverse_dynamics.Update(q, v, a);
  return inverse_dynamics.torques();
}

axode::Pose<double> PoseOf(const std::string& frame, const axode::RobotModel& model,
                           const VectorXd& q) {
  axode::Kinematics<0> kinematics(model);
  kinematics.Update(q);
  return kinematics.PoseOf(model.FindFrame(frame));
}

/// One row of a table with the parameters of Denavit and Hartenberg.
struct Row {
  double a;
  double alpha;
  double d;
  double theta;
  bool slides;
};
constexpr std::array<Row, 3> kRows = {
    {{0.0, 0.3, 0.4, 0.0, false}, {0.25, -1.2, 0.1, 0.8, true}, {0.1, 0.7, -0.2, -1.6, false}}};

axode::Pose<double> Turn(double angle, const Vector3d& axis) {
  return axode::Pose<double>(Eigen::AngleAxisd(angle, axis));
}
axode::Pose<double> Shift(double x, double z) {
  return axode::Pose<double>(Eigen::Translation3d(x, 0.0, z));
}

/// The part of a table that contains the position of the joint. The z axis of both conventions.
axode::Pose<double> AlongZ(const Row& row, double q) {
  return row.slides ? Turn(row.theta, Vector3d::UnitZ()) * Shift(0.0, row.d + q)
                    : Turn(row.theta + q, Vector3d::UnitZ()) * Shift(0.0, row.d);
}

TEST(ModelsTest, ModifiedDenavitHartenbergParameters) {
  const VectorXd q = Vector3d(0.4, -0.9, 1.3);
  axode::RobotBuilder builder("robot");
  std::string parent = "world";
  axode::Pose<double> expected = axode::Pose<double>::Identity();
  for (std::size_t i = 0; i < kRows.size(); ++i) {
    const auto [a, alpha, d, theta, slides] = kRows[i];
    const std::string name = "link" + std::to_string(i + 1);
    // begin dh_modified
    axode::Pose<double> placement(Eigen::AngleAxisd(alpha, Vector3d::UnitX()));
    placement.translate(Vector3d(a, 0.0, d));
    placement.rotate(Eigen::AngleAxisd(theta, Vector3d::UnitZ()));
    const Vector3d axis = Vector3d::UnitZ();
    builder.AddLink({.name = name,
                     .parent = parent,
                     .joint = slides ? axode::Joint::Prismatic(axis) : axode::Joint::Revolute(axis),
                     .placement = placement});
    // end
    parent = name;
    expected = expected * Turn(alpha, Vector3d::UnitX()) * Shift(a, 0.0) *
               AlongZ(kRows[i], q[static_cast<Eigen::Index>(i)]);
  }
  EXPECT_TRUE(IsNear(PoseOf("link3", builder.Build(), q).matrix(), expected.matrix(), 1e-14));
}

TEST(ModelsTest, ClassicDenavitHartenbergParameters) {
  const VectorXd q = Vector3d(0.4, -0.9, 1.3);
  axode::RobotBuilder builder("robot");
  std::string parent = "world";
  axode::Pose<double> expected = axode::Pose<double>::Identity();
  for (std::size_t i = 0; i < kRows.size(); ++i) {
    const auto [a, alpha, d, theta, slides] = kRows[i];
    const std::string name = "link" + std::to_string(i + 1);
    // begin dh_classic
    axode::Pose<double> placement(Eigen::AngleAxisd(theta, Vector3d::UnitZ()));
    placement.translate(Vector3d(a, 0.0, d));
    placement.rotate(Eigen::AngleAxisd(alpha, Vector3d::UnitX()));
    const axode::Pose<double> back = placement.inverse();
    const Vector3d axis = back.linear().col(2);
    builder.AddLink({.name = name,
                     .parent = parent,
                     .joint = slides ? axode::Joint::Prismatic(axis)
                                     : axode::Joint::Revolute(axis, back.translation()),
                     .placement = placement});
    // end
    parent = name;
    expected = expected * AlongZ(kRows[i], q[static_cast<Eigen::Index>(i)]) * Shift(a, 0.0) *
               Turn(alpha, Vector3d::UnitX());
  }
  EXPECT_TRUE(IsNear(PoseOf("link3", builder.Build(), q).matrix(), expected.matrix(), 1e-14));
}

// For `q = 0`, the columns of the spatial Jacobian are the axes of the joints as seen from the base
TEST(ModelsTest, ScrewAxes) {
  const auto [arm, q, v, a] = Arm();
  axode::Kinematics<0> kinematics(arm);
  axode::FrameMotion<0> hand(arm, "hand");
  kinematics.Update(arm.NeutralConfiguration());
  hand.Update(kinematics);
  axode::Matrix6X<double> screws(6, arm.nv());
  axode::BodyJacobian(hand, screws);
  screws = (axode::Adjoint(hand.pose) * screws).eval();
  const axode::Pose<double> hand_at_zero = hand.pose;
  axode::RobotBuilder builder("arm");
  // begin screw_axes
  std::string parent = "world";
  for (int i = 0; i < screws.cols(); ++i) {
    const std::string name = "link" + std::to_string(i + 1);
    builder.AddLink({.name = name, .parent = parent, .joint = axode::Joint::Screws(screws.col(i))});
    parent = name;
  }
  builder.AddFrame("hand", parent, hand_at_zero);
  // end
  EXPECT_TRUE(
      IsNear(PoseOf("hand", builder.Build(), q).matrix(), PoseOf("hand", arm, q).matrix(), 1e-14));
}

TEST(ModelsTest, OrderOfTheJoints) {
  const axode::RobotModel model = axode::LoadUrdf("humanoid.urdf");
  VectorXd q = model.NeutralConfiguration();
  VectorXd v = VectorXd::Zero(model.nv());
  const std::vector<std::string> names = {"right_knee", "left_elbow", "left_knee"};
  const std::vector<double> positions = {0.3, -0.4, 0.5};
  const std::vector<double> velocities = {1.0, 2.0, 3.0};
  // begin order_of_joints
  for (std::size_t i = 0; i < names.size(); ++i) {
    model.SetJointPosition(names[i], positions[i], q);
    v[model.FindJoint(names[i]).v_index] = velocities[i];
  }
  // end
  EXPECT_EQ(model.JointPosition("left_knee", q), 0.5);
  EXPECT_EQ(v[model.FindJoint("left_elbow").v_index], 2.0);
  EXPECT_DOUBLE_EQ(q.squaredNorm(), 0.09 + 0.16 + 0.25);
  EXPECT_DOUBLE_EQ(v.squaredNorm(), 1.0 + 4.0 + 9.0);
}

// https://robotics.stackexchange.com/questions/42406
TEST(ModelsTest, InertiaFromACadProgram) {
  // A body of points, each with 20 g, and what such a program shows about it
  std::mt19937 generator(1);
  std::uniform_real_distribution<double> number(-50.0, 50.0);
  const Eigen::Matrix3Xd points =
      Eigen::Matrix3Xd::NullaryExpr(3, 8, [&] { return number(generator); });
  const double grams = 20.0 * 8.0;
  const Vector3d center_in_mm = points.rowwise().mean();
  const Matrix3d products =  // the integrals of x x, x y and so on, without a sign
      20.0 * (points.colwise() - center_in_mm) * (points.colwise() - center_in_mm).transpose();
  const double lxx = products(1, 1) + products(2, 2);
  const double lyy = products(0, 0) + products(2, 2);
  const double lzz = products(0, 0) + products(1, 1);
  const double lxy = products(0, 1);
  const double lxz = products(0, 2);
  const double lyz = products(1, 2);

  // begin cad
  const Matrix3d moments{{lxx, -lxy, -lxz}, {-lxy, lyy, -lyz}, {-lxz, -lyz, lzz}};  // in g mm²
  const axode::Inertia inertia =
      axode::Inertia::FromCenterOfMass(1e-3 * grams, 1e-3 * center_in_mm, 1e-9 * moments);
  // end

  Matrix3d expected = Matrix3d::Zero();  // about the origin, from the definition
  for (const auto& point : points.colwise()) {
    const Matrix3d lever = axode::Skew(1e-3 * point);
    expected -= 0.02 * lever * lever;
  }
  EXPECT_NEAR(inertia.mass(), 0.16, 1e-15);
  EXPECT_TRUE(IsNear(inertia.rotational_inertia(), expected, 1e-15));
}

TEST(ModelsTest, Load) {
  const auto [arm, q, v, a] = Arm();
  // begin load
  const Vector3d center(0.0, 0.0, 0.05);  // of the mass, seen from the hand
  const Vector3d moments(0.004, 0.004, 0.002);
  const axode::RobotModel box =
      axode::RobotBuilder("box")
          .AddLink({.name = "box",
                    .inertia = axode::Inertia::FromCenterOfMass(2.0, center, moments.asDiagonal())})
          .AddFrame("tip", "box", axode::Pose<double>(Eigen::Translation3d(0.0, 0.0, 0.1)))
          .Build();
  const axode::RobotModel loaded =
      axode::MergeFixedJoints(axode::Attach(arm, arm.FindFrame("hand"), box));
  // end
  EXPECT_EQ(loaded.num_bodies(), arm.num_bodies());
  EXPECT_TRUE(IsNear(PoseOf("tip", loaded, q).translation(),
                     PoseOf("hand", arm, q) * Vector3d(0.0, 0.0, 0.1), 1e-14));

  // The laws of Newton and Euler for the box, about the origin of the hand
  axode::Kinematics<2> kinematics(arm);
  kinematics.Update(q, v, a);
  const axode::Pose<overdot::Number<2>> pose = kinematics.PoseOf(arm.FindFrame("hand"));
  const Vector3d acceleration = Derivative<2>(axode::MapPoint(pose, overdot::Constant(center)));
  const axode::Vector6<overdot::Number<1>> twist = axode::Velocity(pose);
  const Vector3d omega = Value(twist).tail<3>();
  const Matrix3d rotation = Value(pose).linear();
  const Matrix3d inertia = rotation * moments.asDiagonal() * rotation.transpose();
  const Vector3d force = 2.0 * (acceleration + Vector3d(0.0, 0.0, 9.81));
  axode::Vector6<double> wrench;
  wrench << force, inertia * Derivative<1>(twist).tail<3>() + omega.cross(inertia * omega) +
                       (rotation * center).cross(force);
  axode::FrameMotion<0> hand(arm, "hand");
  hand.Update(kinematics);
  EXPECT_TRUE(IsNear(Torques(loaded, q, v, a),
                     Torques(arm, q, v, a) + hand.jacobian.transpose() * wrench, 1e-13));
}

TEST(ModelsTest, RobotOnTheCeiling) {
  const auto [arm, q, v, a] = Arm();
  // begin mounting
  axode::Pose<double> mounting(Eigen::Translation3d(0.0, 0.0, 2.5));
  mounting.rotate(Eigen::AngleAxisd(std::numbers::pi, Vector3d::UnitX()));  // upside down
  const axode::RobotModel room =
      axode::RobotBuilder("room").AddFrame("ceiling", "world", mounting).Build();
  const axode::RobotModel hanging = axode::Attach(room, room.FindFrame("ceiling"), arm);
  // end
  EXPECT_TRUE(IsNear(PoseOf("hand", hanging, q).matrix(),
                     (mounting * PoseOf("hand", arm, q)).matrix(), 1e-14));
  const VectorXd zero = VectorXd::Zero(arm.nv());
  EXPECT_TRUE(IsNear(Torques(hanging, q, zero, zero), -Torques(arm, q, zero, zero), 1e-14));
}

TEST(ModelsTest, OneArmOfAHumanoid) {
  const axode::RobotModel robot = axode::LoadUrdf("humanoid.urdf");
  std::mt19937 generator(3);
  const VectorXd q = robot.RandomConfiguration(generator);
  // begin locked
  std::vector<axode::BodyId> others;  // that do not belong to the left arm
  for (const axode::Body& body : robot.bodies()) {
    const bool is_arm =
        body.joint_name.starts_with("left_shoulder") || body.joint_name.starts_with("left_elbow");
    if (body.joint.nv() > 0 && !is_arm) others.push_back(body.id);
  }
  const axode::RobotModel left_arm = axode::LockJoints(robot, others, q);
  // end
  EXPECT_GT(left_arm.nv(), 0);
  EXPECT_LT(left_arm.nv(), 6);
  EXPECT_NEAR(left_arm.TotalMass(), robot.TotalMass(), 1e-12);
  VectorXd q_arm(left_arm.nq());
  for (const axode::Body& body : left_arm.bodies()) {
    if (body.joint.nv() > 0) q_arm[body.q_index] = robot.JointPosition(body.joint_name, q);
  }
  EXPECT_TRUE(IsNear(PoseOf("left_hand", left_arm, q_arm).matrix(),
                     PoseOf("left_hand", robot, q).matrix(), 1e-14));
}

TEST(ModelsTest, TwoRobots) {
  const auto [arm, q, v, a] = Arm();
  // begin two_robots
  const axode::Pose<double> left(Eigen::Translation3d(0.0, 0.3, 0.0));
  const axode::Pose<double> right(Eigen::Translation3d(0.0, -0.3, 0.0));
  const axode::RobotModel table = axode::RobotBuilder("table")
                                      .AddFrame("left", "world", left)
                                      .AddFrame("right", "world", right)
                                      .Build();
  axode::RobotModel both = axode::Attach(table, table.FindFrame("left"), arm, "left_");
  both = axode::Attach(both, both.FindFrame("right"), arm, "right_");
  // end
  VectorXd q_both(14);
  q_both << q, q;
  const Matrix3d rotation = PoseOf("hand", arm, q).linear();
  axode::Kinematics<1> kinematics(both);
  kinematics.Update(q_both, VectorXd::Zero(14));
  axode::FrameMotion<1> grip(both, "left_hand", "right_hand");
  grip.Update(kinematics);
  EXPECT_TRUE(IsNear(Value(grip.pose).translation(), rotation.transpose() * Vector3d(0.0, 0.6, 0.0),
                     1e-14));
}

TEST(ModelsTest, MotorsInTheMassMatrix) {
  const auto [model, q, v, a] = Arm();
  const VectorXd gear_ratios = VectorXd::Constant(7, 100.0);
  const VectorXd rotor_inertias = VectorXd::Constant(7, 5e-5);
  axode::Kinematics<1> kinematics(model);
  axode::DynamicMatrices dynamics(model);
  // begin motor_diagonal
  axode::EquationOfMotion equation(model.nv());  // before the loop
  // In every cycle
  kinematics.Update(q, v);
  dynamics.Update(kinematics);
  equation = dynamics.equation_of_motion();
  equation.mass_matrix.diagonal() += gear_ratios.cwiseAbs2().cwiseProduct(rotor_inertias);
  // end
  const VectorXd torques =
      equation.mass_matrix * a + equation.coriolis_matrix * v + equation.gravity_torques;
  EXPECT_TRUE(IsNear(torques, Torques(model, q, v, a) + 0.5 * a, 1e-13));
}

TEST(ModelsTest, MotorsAsLinks) {
  const axode::Joint hinge = axode::Joint::Revolute(Vector3d::UnitY());
  const axode::Pose<double> elbow(Eigen::Translation3d(0.0, 0.0, 0.4));
  const axode::Inertia rod = axode::Inertia::FromCenterOfMass(
      2.0, {0.0, 0.0, 0.2}, Vector3d(0.02, 0.02, 0.002).asDiagonal());
  axode::RobotBuilder builder("two links");
  builder.AddLink({.name = "upper", .joint = hinge, .inertia = rod, .joint_name = "shoulder"})
      .AddLink({.name = "lower",
                .parent = "upper",
                .joint = hinge,
                .placement = elbow,
                .inertia = rod,
                .joint_name = "elbow"});
  const axode::RobotModel without_motor = builder.Build();
  // begin rotor
  const double rotor_inertia = 5e-5;  // about the axis of the motor, in kg m^2
  const Vector3d axis = Vector3d::UnitY();
  builder.AddLink({.name = "elbow_rotor",
                   .parent = "upper",  // carries the motor
                   .joint = axode::Joint::Revolute(axis),
                   .placement = elbow,  // like the link that it drives
                   .inertia = axode::Inertia::FromCenterOfMass(
                       0.0, Vector3d::Zero(), rotor_inertia * axis * axis.transpose()),
                   .mimic = {.joint = "elbow", .multiplier = 100.0}});  // the gear ratio
  // end
  const axode::RobotModel model = builder.Build();
  ASSERT_EQ(model.nv(), 2);
  const VectorXd q = Vector2d(0.4, 1.1);
  const VectorXd v = Vector2d(0.6, -0.8);
  const VectorXd a = Vector2d(1.5, -2.5);
  // By the method of Lagrange: the kinetic energy grows by 0.5 J (v1 + 100 v2)^2
  Matrix2d added;
  added << 1.0, 100.0, 100.0, 1e4;
  added *= rotor_inertia;
  const VectorXd torques = Torques(without_motor, q, v, a) + added * a;
  EXPECT_TRUE(IsNear(Torques(model, q, v, a), torques, 1e-14));

  axode::Kinematics<2> kinematics(model);
  kinematics.Update(q, v, a);
  axode::ForwardDynamics forward_dynamics(model);
  forward_dynamics.Update(kinematics, torques);
  EXPECT_TRUE(IsNear(forward_dynamics.acceleration(), a, 1e-13));
  axode::Linearization linearization(model);
  linearization.Update(kinematics);
  axode::DynamicMatrices dynamics(without_motor);
  axode::Kinematics<1> without(without_motor);
  without.Update(q, v);
  dynamics.Update(without);
  EXPECT_TRUE(IsNear(linearization.mass_matrix(), dynamics.equation_of_motion().mass_matrix + added,
                     1e-14));
}

TEST(ModelsTest, PoseAfterTheWheelsHaveTurned) {
  const double track = 0.4;
  const axode::Pose<double> start = Shift(0.7, 0.0) * Turn(2.5, Vector3d::UnitZ());
  // Along an arc, on the spot, and straight ahead
  for (const auto& [left, right] :
       {std::pair(0.3, 0.7), std::pair(-0.2, 0.2), std::pair(0.5, 0.5)}) {
    axode::Pose<double> pose = start;
    // begin odometry
    axode::Vector6<double> way = axode::Vector6<double>::Zero();
    way[0] = 0.5 * (left + right);
    way[5] = (right - left) / track;  // the distance between both wheels
    pose = pose * axode::Exp(way);
    // end
    axode::Pose<double> expected = start * Shift(left, 0.0);
    if (left != right) {
      // Both wheels move along circles about the same center
      const double angle = (right - left) / track;
      const Eigen::Translation3d center(0.0, right / angle - 0.5 * track, 0.0);
      EXPECT_NEAR(left / angle + 0.5 * track, center.y(), 1e-15);
      expected = start * center * Turn(angle, Vector3d::UnitZ()) * center.inverse();
    }
    EXPECT_TRUE(IsNear(pose.matrix(), expected.matrix(), 1e-15));
  }
}

TEST(ModelsTest, StateOfAFreeBase) {
  // begin free_base
  const axode::RobotModel model =
      axode::LoadUrdf("humanoid.urdf", {.root_joint = axode::Joint::Free()});
  // end
  EXPECT_EQ(model.nq(), model.nv() + 1);
  std::mt19937 generator(5);
  const VectorXd old_q = model.RandomConfiguration(generator);
  const VectorXd old_v = VectorXd::Random(model.nv());
  axode::Kinematics<1> kinematics(model);
  kinematics.Update(old_q, old_v);
  const auto pose = kinematics.PoseOf(model.FindJoint("root_joint").id);
  const axode::Pose<double> measured = Value(pose);
  const axode::Vector6<double> twist = Value(axode::Velocity(pose));
  const Vector3d linear_velocity = twist.head<3>();
  const Vector3d angular_velocity = twist.tail<3>();
  VectorXd q = model.NeutralConfiguration();
  VectorXd v = VectorXd::Zero(model.nv());
  // begin state_of_base
  // From a pose and a velocity along the axes of the world
  const Eigen::Matrix3d to_base = measured.linear().transpose();
  const axode::Body& base = model.FindJoint("root_joint");
  q.segment<7>(base.q_index) = base.joint.ConfigurationFromPose(measured);
  v.segment<3>(base.v_index) = to_base * linear_velocity;
  v.segment<3>(base.v_index + 3) = to_base * angular_velocity;
  // end
  EXPECT_TRUE(IsNear(base.joint.Transform(q.head<7>()).matrix(),
                     base.joint.Transform(old_q.head<7>()).matrix(), 1e-14));
  EXPECT_TRUE(IsNear(v.head<6>(), old_v.head<6>(), 1e-14));
}

TEST(ModelsTest, JointThatFollowsAnother) {
  const axode::RobotModel model = axode::ParseUrdf(R"(
      <robot name="gripper"> <link name="palm"/> <link name="left"/> <link name="right"/>
        <joint name="left_finger" type="prismatic"> <parent link="palm"/> <child link="left"/>
          <axis xyz="0 1 0"/> <limit lower="0" upper="0.04" velocity="0.1" effort="20"/> </joint>
        <joint name="right_finger" type="prismatic"> <parent link="palm"/> <child link="right"/>
          <axis xyz="0 -1 0"/> <limit lower="0" upper="0.04" velocity="0.1" effort="20"/>
          <mimic joint="left_finger"/> </joint> </robot>)");
  ASSERT_EQ(model.nv(), 1);
  VectorXd q = model.NeutralConfiguration();
  // begin followers
  model.SetJointPosition("right_finger", 0.02, q);  // also moves the other finger
  const double left = model.JointPosition("left_finger", q);
  // end
  EXPECT_EQ(left, 0.02);
  EXPECT_TRUE(IsNear(PoseOf("left", model, q).translation(), Vector3d(0.0, 0.02, 0.0), 1e-15));
}

TEST(ModelsTest, Diagram) {
  const axode::RobotModel model = Arm().model;
  const std::filesystem::path robots = std::filesystem::current_path();
  std::filesystem::current_path(testing::TempDir());
  // begin diagram
  std::ofstream("robot.dot") << ToGraphviz(model);  // then: dot -Tsvg robot.dot > robot.svg
  // end
  std::ifstream file("robot.dot");
  const std::string text(std::istreambuf_iterator<char>(file), {});
  file.close();
  std::filesystem::remove("robot.dot");
  std::filesystem::current_path(robots);
  EXPECT_EQ(text, ToGraphviz(model));
}

}  // namespace

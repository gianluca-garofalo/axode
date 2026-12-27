// Poses and Jacobians in docs/questions.md, which shows the code between "begin" and "end".
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "tests/questions/arm.h"

#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/jacobian_partials.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/exponential.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/rotation.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>
#include <axode/urdf/urdf.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/transform.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace {

using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Derivative;
using overdot::Value;
using questions::Arm;
using questions::RateAtZero;
using test_support::ExpectMessage;
using test_support::IsNear;

axode::Pose<double> PoseOfHand(const axode::RobotModel& model, const VectorXd& q) {
  axode::Kinematics<0> kinematics(model);
  kinematics.Update(q);
  return kinematics.PoseOf(model.FindFrame("hand"));
}

TEST(PosesTest, WhereIsTheHand) {
  const auto [model, q, v, a] = Arm();
  // begin where_is_the_hand
  axode::Kinematics<0> kinematics(model);
  kinematics.Update(q);
  const axode::Pose<double> hand = kinematics.PoseOf(model.FindFrame("hand"));
  const axode::Pose<double> from_elbow =
      kinematics.PoseOf(model.FindFrame("hand"), model.FindJoint("joint4").id);
  // end
  axode::Pose<double> expected = axode::Pose<double>::Identity();
  axode::Pose<double> elbow;
  for (int i = 1; i <= 7; ++i) {
    const axode::Body& body = model.FindJoint("joint" + std::to_string(i));
    expected = expected * body.placement * body.joint.Transform(q.segment<1>(body.q_index));
    if (i == 4) elbow = expected;
  }
  expected = expected * model.FindFrame("hand").offset;
  EXPECT_TRUE(IsNear(hand.matrix(), expected.matrix(), 1e-14));
  EXPECT_TRUE(IsNear(from_elbow.matrix(), (elbow.inverse() * expected).matrix(), 1e-14));
  ExpectMessage<std::invalid_argument>("joint4", [&] { (void)model.FindFrame("joint4"); });
}

TEST(PosesTest, Jacobians) {
  const auto [model, q, v, a] = Arm();
  // begin jacobians
  axode::Kinematics<0> kinematics(model);
  axode::FrameMotion<0> hand(model, "hand");
  axode::FrameMotion<0> hand_from_elbow(model, "hand", "link4");  // relative to another link
  Eigen::MatrixXd own_axes(6, model.nv());
  // In every cycle
  kinematics.Update(q);
  hand.Update(kinematics);
  hand_from_elbow.Update(kinematics);
  axode::BodyJacobian(hand, own_axes);
  const axode::Vector6<double> velocity =
      hand.jacobian * v;  // [velocity of the origin; angular velocity]
  // end
  // begin spatial_jacobian
  const Eigen::MatrixXd spatial = axode::Adjoint(hand.pose) * own_axes;
  // end
  const MatrixXd rate =
      RateAtZero([&](double t) { return MatrixXd(PoseOfHand(model, q + t * v).matrix()); });
  const Matrix3d rotation = hand.pose.linear();
  const Matrix3d spin = rate.topLeftCorner<3, 3>() * rotation.transpose();
  EXPECT_TRUE(IsNear(velocity.head<3>(), rate.block<3, 1>(0, 3), 1e-10));
  EXPECT_TRUE(IsNear(axode::Skew(velocity.tail<3>()), spin, 1e-10));

  axode::Vector6<double> expected;
  expected << rotation.transpose() * velocity.head<3>(), rotation.transpose() * velocity.tail<3>();
  EXPECT_TRUE(IsNear(own_axes * v, expected, 1e-14));
  const Vector3d position = hand.pose.translation();
  expected << velocity.head<3>() + position.cross(velocity.tail<3>()), velocity.tail<3>();
  EXPECT_TRUE(IsNear(spatial * v, expected, 1e-14));

  const auto position_from_elbow = [&](double t) {
    axode::Kinematics<0> other(model);
    other.Update((q + t * v).eval());
    return Vector3d(other.PoseOf(model.FindFrame("hand"), model.FindFrame("link4")).translation());
  };
  EXPECT_TRUE(
      IsNear((hand_from_elbow.jacobian * v).head<3>(), RateAtZero(position_from_elbow), 1e-10));
}

TEST(PosesTest, PointThatIsNotAFrame) {
  const auto [model, q, v, a] = Arm();
  axode::Kinematics<1> kinematics(model);
  axode::FrameMotion<1> hand(model, "hand");
  kinematics.Update(q, v);
  hand.Update(kinematics);
  // begin point_of_tool
  const axode::Pose<double> tool_in_hand(Eigen::Translation3d(0.0, 0.02, 0.15));
  axode::MovingFrame<1> tool(model.nv());
  // In every cycle, after hand.Update(kinematics)
  Compose(hand, overdot::Constant(tool_in_hand), tool);
  // end
  const auto position = [&](double t) {
    return Vector3d(PoseOfHand(model, q + t * v) * tool_in_hand.translation());
  };
  EXPECT_TRUE(IsNear(Value(tool.pose).translation(), position(0.0), 1e-14));
  EXPECT_TRUE(IsNear((Value(tool.jacobian) * v).head<3>(), RateAtZero(position), 1e-10));
}

TEST(PosesTest, Acceleration) {
  const auto [model, q, v, a] = Arm();
  // begin acceleration
  axode::Kinematics<2> kinematics(model);
  kinematics.Update(q, v, a);
  const axode::Pose<overdot::Number<2>> pose = kinematics.PoseOf(model.FindFrame("hand"));
  const axode::Vector6<double> acceleration = Derivative<1>(axode::Velocity(pose));
  // end
  // begin rate_of_jacobian
  axode::FrameMotion<1> hand(model, "hand");
  hand.Update(kinematics);
  const Eigen::MatrixXd jacobian = Value(hand.jacobian);
  const Eigen::MatrixXd jacobian_rate = Derivative<1>(hand.jacobian);
  // end
  EXPECT_TRUE(IsNear(acceleration, jacobian * a + jacobian_rate * v, 1e-13));
  const auto velocity = [&](double t) {
    axode::Kinematics<0> other(model);
    axode::FrameMotion<0> motion(model, "hand");
    other.Update((q + t * v + 0.5 * t * t * a).eval());
    motion.Update(other);
    return VectorXd(motion.jacobian * (v + t * a));
  };
  EXPECT_TRUE(IsNear(acceleration, RateAtZero(velocity), 1e-9));
}

/// The rotation of a URDF file with these angles.
Matrix3d FromRollPitchYaw(const Vector3d& angles) {
  const auto turn = [](double angle, const Vector3d& axis) {
    return Eigen::AngleAxisd(angle, axis).toRotationMatrix();
  };
  return turn(angles[2], Vector3d::UnitZ()) * turn(angles[1], Vector3d::UnitY()) *
         turn(angles[0], Vector3d::UnitX());
}

// At a pitch of 90 degrees, other formulas return the angles of another rotation:
// https://stackoverflow.com/questions/12048046/quaternions-euler-angles-rotation-matrix-trouble-glm
TEST(PosesTest, RollPitchAndYaw) {
  constexpr double kPi = std::numbers::pi;
  for (const Vector3d& angles : {Vector3d(0.3, -0.7, 1.9), Vector3d(-3.0, 1.5, -2.0),
                                 Vector3d(0.3, 0.5 * kPi, 1.9), Vector3d(2.0, -0.5 * kPi, 0.4)}) {
    const double roll = angles[0];
    const double pitch = angles[1];
    const double yaw = angles[2];
    // begin euler_angles
    const Eigen::Matrix3d rotation = axode::Exp(Vector3d(0.0, 0.0, yaw)) *
                                     axode::Exp(Vector3d(0.0, pitch, 0.0)) *
                                     axode::Exp(Vector3d(roll, 0.0, 0.0));
    // The angles that belong to a rotation
    const double z = std::atan2(rotation(1, 0), rotation(0, 0));
    const Eigen::Matrix3d without_yaw = axode::Exp(Vector3d(0.0, 0.0, -z)) * rotation;
    const double y = std::atan2(-without_yaw(2, 0), without_yaw(0, 0));
    const double x = std::atan2(-without_yaw(1, 2), without_yaw(1, 1));
    const Vector3d roll_pitch_yaw(x, y, z);
    // end
    EXPECT_TRUE(IsNear(rotation, FromRollPitchYaw(angles), 1e-14));
    // At a pitch of 90 degrees, the angles are other ones, but have to belong to the same rotation
    EXPECT_TRUE(IsNear(FromRollPitchYaw(roll_pitch_yaw), rotation, 1e-14)) << angles;
    if (std::abs(pitch) < 1.55) {
      EXPECT_TRUE(IsNear(roll_pitch_yaw, angles, 1e-13));
    }
  }
  const axode::RobotModel model = axode::ParseUrdf(
      R"(<robot name="r"> <link name="a"/> <link name="b"/> <joint name="j" type="fixed">
           <parent link="a"/> <child link="b"/> <origin rpy="0.3 -0.7 1.9"/> </joint> </robot>)");
  const axode::Kinematics<0> kinematics(model);
  EXPECT_TRUE(IsNear(kinematics.PoseOf(model.FindFrame("b")).linear(),
                     FromRollPitchYaw({0.3, -0.7, 1.9}), 1e-14));
}

TEST(PosesTest, RatesOfRollPitchAndYaw) {
  const double roll = 0.3;
  const double pitch = -0.7;
  const double yaw = 1.9;
  const Vector3d rates(0.4, -0.2, 0.7);  // of yaw, pitch and roll
  // begin euler_rates
  const Vector3d angular_velocity =
      axode::EulerRateMatrix(Vector3d(yaw, pitch, roll), 2, 1, 0) * rates;
  // end
  const auto rotation = [&](double t) {
    return FromRollPitchYaw({roll + t * rates[2], pitch + t * rates[1], yaw + t * rates[0]});
  };
  EXPECT_TRUE(IsNear(axode::Skew(angular_velocity),
                     RateAtZero(rotation) * rotation(0.0).transpose(), 1e-10));
}

TEST(PosesTest, DifferenceBetweenOrientations) {
  const double max_step = 1.0;
  const Vector3d axis = Vector3d(1.0, -2.0, 2.0) / 3.0;
  const Eigen::AngleAxisd tilt(0.2, axis.unitOrthogonal());
  const Matrix3d first = FromRollPitchYaw({0.3, -0.7, 1.9});
  for (const double expected : {-3.1, -0.4, 1.7, 3.1}) {
    const Matrix3d second = first * (Eigen::AngleAxisd(expected, axis) * tilt).toRotationMatrix();
    // begin difference
    // The turn that leads from the first orientation to the second one: it points along the axis,
    // and its length is the angle, which is at most half a turn
    const Vector3d turn = axode::Log(second * first.transpose());
    const double angle = turn.norm();
    // The next orientation on the way there, if one step turns by at most `max_step`
    const Eigen::Matrix3d next = axode::Exp(std::min(1.0, max_step / angle) * turn) * first;
    // The same turn along the axes of the first orientation instead of those of the world
    const Vector3d along_own_axes = axode::Log(first.transpose() * second);
    // Only the part about the axis of a joint, a unit vector seen from the first orientation
    const Eigen::Quaterniond q(first.transpose() * second);
    const double joint_angle = 2.0 * std::atan(q.vec().dot(axis) / q.w());
    // end
    EXPECT_LE(angle, std::numbers::pi);
    EXPECT_TRUE(IsNear(Eigen::AngleAxisd(angle, turn / angle) * first, second, 1e-14));
    const double rest = Eigen::AngleAxisd(second * next.transpose()).angle();
    EXPECT_NEAR(rest, std::max(angle - max_step, 0.0), 1e-7);
    EXPECT_TRUE(IsNear(first * along_own_axes, turn, 1e-13));
    EXPECT_NEAR(joint_angle, expected, 1e-13);
  }
}

TEST(PosesTest, Gyroscope) {
  const double dt = 0.01;
  const Vector3d angular_velocity(0.4, -0.9, 1.3);
  const Matrix3d start = FromRollPitchYaw({0.3, -0.7, 1.9});
  const auto truth = [&](double t) -> Matrix3d { return axode::Exp(t * angular_velocity) * start; };
  Vector3d measured = start.transpose() * angular_velocity;  // does not change either
  Matrix3d rotation = start;
  for (int i = 0; i < 100; ++i) {
    // begin gyroscope
    rotation = rotation * axode::Exp(dt * measured);
    // end
  }
  EXPECT_TRUE(IsNear(rotation, truth(1.0), 1e-13));
  rotation = start;
  for (int i = 0; i < 100; ++i) {
    // begin axes_of_the_world
    rotation = axode::Exp(dt * angular_velocity) * rotation;
    // end
  }
  EXPECT_TRUE(IsNear(rotation, truth(1.0), 1e-13));

  // With this error, the direction that points up would be wrong by 0.16 after 30 s
  measured += Vector3d(0.02, -0.01, 0.01);
  rotation = start;
  for (int i = 1; i <= 3000; ++i) {
    const Vector3d accelerometer = truth(i * dt).transpose() * Vector3d(0.0, 0.0, 9.81);
    rotation = rotation * axode::Exp(dt * measured);
    // begin accelerometer
    const Vector3d up = rotation * accelerometer.normalized();
    rotation = axode::Exp(0.01 * up.cross(Vector3d::UnitZ())) * rotation;  // 1 % of the deviation
    // end
  }
  EXPECT_LT((rotation.row(2) - truth(30.0).row(2)).norm(), 0.02);
}

// The usual conversions of quaternions and angles are special cases:
// https://gamedev.stackexchange.com/questions/198263/ and
// https://robotics.stackexchange.com/questions/19669/rotating-ned-to-enu
TEST(PosesTest, OtherAxes) {
  const Vector3d angles(0.3, -0.7, 1.9);
  {
    const Matrix3d unity_rotation = FromRollPitchYaw(angles);
    const Vector3d unity_position(1.0, 2.0, 3.0);
    const Vector3d unity_angular_velocity(-0.4, 0.2, 0.9);
    // begin left_handed
    // Right, up and front, the axes of Unity, in terms of front, left and up
    const Eigen::Matrix3d axes{{0, 0, 1}, {-1, 0, 0}, {0, 1, 0}};
    const Eigen::Matrix3d rotation = axes * unity_rotation * axes.transpose();
    const Vector3d position = axes * unity_position;
    // The determinant is -1 between left-handed and right-handed axes: turns change their sign
    const Vector3d angular_velocity = axes.determinant() * axes * unity_angular_velocity;
    // end
    const Eigen::Quaterniond q(unity_rotation);
    const Eigen::Quaterniond expected(q.w(), -q.z(), q.x(), -q.y());
    EXPECT_TRUE(IsNear(rotation, expected.toRotationMatrix(), 1e-14));
    EXPECT_EQ(position, Vector3d(3.0, -1.0, 2.0));
    // The orientation after a second with this angular velocity
    const Matrix3d unity_later = axode::Exp(unity_angular_velocity) * unity_rotation;
    EXPECT_TRUE(IsNear(axode::Exp(angular_velocity) * rotation,
                       axes * unity_later * axes.transpose(), 1e-14));
  }
  {
    const Matrix3d autopilot_rotation = FromRollPitchYaw(angles);
    // begin north_east_down
    const Eigen::Matrix3d world{{0, 1, 0}, {1, 0, 0}, {0, 0, -1}};
    const Eigen::Matrix3d body{{1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
    const Eigen::Matrix3d rotation = world * autopilot_rotation * body.transpose();
    // end
    const Vector3d expected(angles[0], -angles[1], 0.5 * std::numbers::pi - angles[2]);
    EXPECT_TRUE(IsNear(rotation, FromRollPitchYaw(expected), 1e-14));
  }
}

TEST(PosesTest, OrientationFromADirection) {
  const auto [model, q, v, a] = Arm();
  axode::Kinematics<0> kinematics(model);
  kinematics.Update(q);
  const axode::Pose<double> hand = kinematics.PoseOf(model.FindFrame("hand"));
  const Vector3d forward(1.0, 0.0, 0.0);
  // Close to the opposite direction, Eigen's quaternion is not exactly of unit length
  for (const Vector3d& direction :
       {Vector3d(0.3, -1.0, 1.6), Vector3d(-hand.linear().col(2) + 1e-5 * hand.linear().col(0))}) {
    // begin closest_orientation
    const Matrix3d closest =
        Eigen::Quaterniond::FromTwoVectors(hand.linear().col(2), direction).normalized() *
        hand.linear();
    // end
    // begin forward_and_direction
    Matrix3d rotation;
    rotation.col(2) = direction.normalized();
    rotation.col(1) = rotation.col(2).cross(forward).normalized();
    rotation.col(0) = rotation.col(1).cross(rotation.col(2));
    // end
    for (const Matrix3d& result : {closest, rotation}) {
      EXPECT_TRUE(result.isUnitary(1e-14));
      EXPECT_GT(result.determinant(), 0.0);
      EXPECT_TRUE(IsNear(result.col(2), direction.normalized(), 1e-9));
    }
    // Every other turn is larger than the angle between both directions
    const double angle = std::acos(hand.linear().col(2).dot(direction.normalized()));
    EXPECT_NEAR(axode::Log(Matrix3d(closest * hand.linear().transpose())).norm(), angle, 1e-9);
    EXPECT_NEAR(rotation.col(1).dot(forward), 0.0, 1e-15);
    EXPECT_GT(rotation.col(0).dot(forward), 0.0);
  }
}

TEST(PosesTest, WorkpieceFromMeasuredPoints) {
  const axode::Pose<double> expected =
      Eigen::Translation3d(0.4, -0.2, 0.7) * Eigen::Quaterniond(0.3, -0.5, 0.8, 0.1).normalized();
  Eigen::Matrix3Xd corners(3, 3);
  corners << 0.0, 0.8, 0.8, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0;
  const Eigen::Matrix3Xd many_points = Eigen::Matrix3Xd::Random(3, 1000);
  for (const Eigen::Matrix3Xd& points_of_workpiece : {corners, many_points}) {
    // Many points reduce the errors of the measurement
    const double error = points_of_workpiece.cols() == 3 ? 0.0 : 1e-3;
    const Eigen::Matrix3Xd measured_points =
        expected * points_of_workpiece +
        error * Eigen::Matrix3Xd::Random(3, points_of_workpiece.cols());
    // begin workpiece
    // The points are columns: seen from the workpiece, and seen from the base of the robot
    const axode::Pose<double> workpiece(
        Eigen::umeyama(points_of_workpiece, measured_points, false));
    // end
    EXPECT_TRUE(IsNear(workpiece.matrix(), expected.matrix(), 1e-14 + 0.1 * error));
  }
}

TEST(PosesTest, PartialDerivativesOfTheJacobian) {
  const auto [model, q, v, a] = Arm();
  axode::Kinematics<0> kinematics(model);
  kinematics.Update(q);
  // begin partials
  axode::JacobianPartials hand(model, "hand");
  hand.Update(kinematics);
  Eigen::MatrixXd velocity_by_q(6, model.nv());  // how the velocity J v depends on the coordinates
  int column = 0;
  for (const auto& partial : hand.partials()) velocity_by_q.col(column++) = partial * v;
  // end
  for (int i = 0; i < model.nv(); ++i) {
    const VectorXd direction = VectorXd::Unit(model.nv(), i);
    const auto velocity = [&](double t) {
      axode::Kinematics<0> other(model);
      axode::FrameMotion<0> motion(model, "hand");
      other.Update((q + t * direction).eval());
      motion.Update(other);
      return VectorXd(motion.jacobian * v);
    };
    EXPECT_TRUE(IsNear(velocity_by_q.col(i), RateAtZero(velocity), 1e-10)) << i;
  }
}

}  // namespace

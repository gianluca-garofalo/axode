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

#include <cmath>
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

TEST(PosesTest, RollPitchAndYaw) {
  const double roll = 0.3;
  const double pitch = -0.7;
  const double yaw = 1.9;
  // begin euler_angles
  const Eigen::Matrix3d rotation =
      (Eigen::AngleAxisd(yaw, Vector3d::UnitZ()) * Eigen::AngleAxisd(pitch, Vector3d::UnitY()) *
       Eigen::AngleAxisd(roll, Vector3d::UnitX()))
          .toRotationMatrix();
  // The angles that belong to a rotation
  const Vector3d roll_pitch_yaw(
      std::atan2(rotation(2, 1), rotation(2, 2)),
      std::atan2(-rotation(2, 0), std::hypot(rotation(0, 0), rotation(1, 0))),
      std::atan2(rotation(1, 0), rotation(0, 0)));
  // end
  EXPECT_TRUE(IsNear(roll_pitch_yaw, Vector3d(roll, pitch, yaw), 1e-14));
  const axode::RobotModel model = axode::ParseUrdf(
      R"(<robot name="r"> <link name="a"/> <link name="b"/> <joint name="j" type="fixed">
           <parent link="a"/> <child link="b"/> <origin rpy="0.3 -0.7 1.9"/> </joint> </robot>)");
  const axode::Kinematics<0> kinematics(model);
  EXPECT_TRUE(IsNear(kinematics.PoseOf(model.FindFrame("b")).linear(), rotation, 1e-14));

  const Vector3d rates(0.4, -0.2, 0.7);  // of yaw, pitch and roll
  // begin euler_rates
  const Vector3d angular_velocity =
      axode::EulerRateMatrix(Vector3d(yaw, pitch, roll), 2, 1, 0) * rates;
  // end
  const auto rotation_at = [&](double t) {
    const auto turn = [](double angle, const Vector3d& axis) {
      return Eigen::AngleAxisd(angle, axis).toRotationMatrix();
    };
    return Matrix3d(turn(yaw + t * rates[0], Vector3d::UnitZ()) *
                    turn(pitch + t * rates[1], Vector3d::UnitY()) *
                    turn(roll + t * rates[2], Vector3d::UnitX()));
  };
  EXPECT_TRUE(
      IsNear(axode::Skew(angular_velocity), RateAtZero(rotation_at) * rotation.transpose(), 1e-10));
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

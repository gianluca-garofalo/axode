#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/steered_wheels.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cmath>
#include <concepts>
#include <limits>
#include <numbers>
#include <optional>

namespace axode {
namespace {

using Eigen::Vector2d;
using Eigen::Vector3d;
using overdot::Number;
using overdot::Time;
using overdot::Value;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;

template <int kOrder>
using Vector = Eigen::Vector3<Number<kOrder>>;

const Eigen::Matrix2Xd kPositions{{0.5, 0.5, -0.5, -0.5}, {0.3, -0.3, 0.3, -0.3}};

template <int kOrder>
Vector<kOrder> SomeMotion() {
  return SomeMatrix(Time<kOrder>(0.1), 3, 1, 1);
}

template <int kOrder>
VectorX<kOrder> AnglesFor(const Vector<kOrder>& chassis) {
  VectorX<kOrder> angles(kPositions.cols());
  for (Eigen::Index i = 0; i < angles.size(); ++i) {
    angles[i] = SteerWheel(kPositions.col(i), chassis, 0.0).angle;
  }
  return angles;
}

/// The result of `ChassisDirection`, which has to exist.
template <typename Direction>
Direction Existing(const std::optional<Direction>& direction) {
  EXPECT_TRUE(direction.has_value());
  return direction.value_or(Direction::Zero());
}

TEST(SteerWheelTest, WheelsMoveWithTheChassis) {
  const Vector2d position(0.5, -0.3);
  const Vector<3> chassis = SomeMotion<3>();
  for (const double present_angle : {0.0, 2.0, -9.0, 40.0}) {
    const auto wheel = SteerWheel(position, chassis, present_angle);
    static_assert(std::same_as<decltype(wheel), const WheelMotion<3>>);
    EXPECT_LE(std::abs(Value(wheel.angle) - present_angle), 0.5 * std::numbers::pi);
    ExpectEqualDerivatives(wheel.speed * cos(wheel.angle), chassis[0] - position.y() * chassis[2]);
    ExpectEqualDerivatives(wheel.speed * sin(wheel.angle), chassis[1] + position.x() * chassis[2]);
  }
}

TEST(SteerWheelTest, SlowWheelsKeepTheirAngle) {
  const auto chassis = overdot::WithDerivatives(Vector3d(1e-6, 0.0, 0.0), Vector3d(1.0, 2.0, 0.0));
  const auto wheel = SteerWheel(Vector2d(0.5, 0.3), chassis, 0.7);
  EXPECT_EQ(wheel.angle, 0.7);
  EXPECT_NEAR(overdot::Derivative<1>(wheel.speed), std::cos(0.7) + 2.0 * std::sin(0.7), 1e-14);
  const auto at_rest = SteerWheel(Vector2d(0.5, 0.3), Vector3d(Vector3d::Zero()), 0.7);
  static_assert(std::same_as<decltype(at_rest), const WheelMotion<0>>);
  EXPECT_EQ(at_rest.angle, 0.7);
  EXPECT_EQ(at_rest.speed, 0.0);
}

TEST(ChassisDirectionTest, IsTheInverseOfSteering) {
  const Vector<3> chassis = SomeMotion<3>();
  const VectorX<3> angles = AnglesFor(chassis);
  static_assert(
      std::same_as<decltype(ChassisDirection(kPositions, angles)), std::optional<Vector<3>>>);
  const Vector<3> direction = Existing(ChassisDirection(kPositions, angles));
  ExpectEqualDerivatives(direction, chassis.normalized().eval(), 1e-11);
  // After half a turn, the wheels roll forwards in the opposite direction
  const VectorX<3> opposite = angles.array() + Number<3>(std::numbers::pi);
  ExpectEqualDerivatives(Existing(ChassisDirection(kPositions, opposite)), (-direction).eval(),
                         1e-11);
}

TEST(ChassisDirectionTest, ExistsForParallelWheels) {
  const Vector<1> straight = overdot::WithDerivatives(Vector3d(0.6, 0.8, 0.0), Vector3d(0, 0, 0.3));
  ExpectEqualDerivatives(Existing(ChassisDirection(kPositions, AnglesFor(straight))), straight);
}

TEST(ChassisDirectionTest, OnTheSpotTheWheelsPointAlongACircle) {
  Eigen::VectorXd angles(kPositions.cols());
  for (Eigen::Index i = 0; i < angles.size(); ++i) {
    angles[i] = std::atan2(kPositions(0, i), -kPositions(1, i));  // to the left
  }
  const Vector3d direction = Existing(ChassisDirection(kPositions, angles));
  EXPECT_TRUE(IsNear(direction, Vector3d::UnitZ(), 1e-14));
}

TEST(ChassisDirectionTest, MakesTheVelocitiesToTheSideAsSmallAsPossible) {
  const Eigen::VectorXd angles = 0.3 * SomeMatrix(0.0, 4, 1, 2);  // do not fit together
  const auto velocities_to_the_side = [&](const Vector3d& motion) {
    const auto x = kPositions.row(0).transpose().array();
    const auto y = kPositions.row(1).transpose().array();
    return ((motion[1] + x * motion[2]) * angles.array().cos() -
            (motion[0] - y * motion[2]) * angles.array().sin())
        .matrix()
        .norm();
  };
  const Vector3d direction = Existing(ChassisDirection(kPositions, angles));
  EXPECT_NEAR(direction.norm(), 1.0, 1e-14);
  EXPECT_GT(direction.x(), 0.9);  // forwards
  const double smallest = velocities_to_the_side(direction);
  EXPECT_GT(smallest, 0.01);
  for (int i = 0; i < 100; ++i) {
    const Vector3d other = (direction + 0.1 * SomeMatrix(0.0, 3, 1, i)).normalized();
    EXPECT_GE(velocities_to_the_side(other), smallest);
  }
}

// Two wheels on a common axis can turn about any point of it
TEST(ChassisDirectionTest, DoesNotExistIfTheWheelsLeaveMoreThanOneMotion) {
  for (int i = 0; i < 100; ++i) {
    const double angle = SomeMatrix(0.0, 1, 1, i)(0);
    const Vector2d first = SomeMatrix(0.0, 2, 1, i + 1);
    Eigen::Matrix2Xd positions(2, 2);
    positions << first, first + 0.7 * Vector2d(-std::sin(angle), std::cos(angle));
    EXPECT_FALSE(ChassisDirection(positions, Vector2d::Constant(angle)));
  }
}

TEST(SteeredWheelsTest, AcceptAnyKindOfVector) {
  const Eigen::VectorXd angles = Value(AnglesFor(SomeMotion<1>()));
  const Vector3d direction = Existing(ChassisDirection(kPositions, angles));
  const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(4, 4);
  EXPECT_TRUE(IsNear(Existing(ChassisDirection(kPositions, identity * angles)), direction, 1e-12));
  const VectorX<1> moving_angles = overdot::WithDerivatives(angles, angles);
  EXPECT_TRUE(
      IsNear(Value(Existing(ChassisDirection(kPositions, moving_angles))), direction, 1e-12));
  const Vector2d position(0.5, 0.3);
  const auto plain = SteerWheel(position, direction, 0.0);
  const auto constant = SteerWheel(position, overdot::Constant(direction), 0.0);
  static_assert(std::same_as<decltype(constant), const WheelMotion<overdot::kConstant>>);
  EXPECT_NEAR(plain.angle, Value(constant.angle), 1e-14);
  EXPECT_NEAR(plain.speed, Value(constant.speed), 1e-14);
}

TEST(SteeredWheelsTest, RejectWrongArguments) {
  const Vector3d chassis = Vector3d::UnitX();
  ExpectMessage("SteerWheel: the smallest speed has to be positive",
                [&] { (void)SteerWheel(Vector2d::Zero(), chassis, 0.0, 0.0); });
  ExpectMessage("at least two wheels with one angle each",
                [] { (void)ChassisDirection(kPositions, Eigen::VectorXd::Zero(3)); });
  ExpectMessage("at least two wheels with one angle each",
                [] { (void)ChassisDirection(kPositions.leftCols(1), Eigen::VectorXd::Zero(1)); });
  const Vector2d angles(0.0, std::numeric_limits<double>::quiet_NaN());
  ExpectMessage("an angle is NaN or infinite",
                [&] { (void)ChassisDirection(kPositions.leftCols(2), angles); });
}

}  // namespace
}  // namespace axode

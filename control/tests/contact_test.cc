#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/contact.h>
#include <axode/control/linear_constraints.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>

namespace axode {
namespace {

using Eigen::Matrix3d;
using Eigen::Matrix3Xd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Value;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

/// The constraints for a single force.
LinearConstraints<> Constraints(const FrictionPyramid& pyramid) {
  LinearConstraints<> constraints(pyramid.sides + 1, 3);
  LimitContactForce(pyramid, 0, constraints);
  return constraints;
}

TEST(LimitContactForceTest, ThePyramidLiesInsideOfTheConeAndTouchesIt) {
  constexpr double kFriction = 0.7;
  constexpr double kMaxForce = 50.0;
  const Matrix3d axes = SomePose(0.0).linear();
  for (const int sides : {3, 4, 8}) {
    const LinearConstraints<> pyramid = Constraints({kFriction, axes, sides, kMaxForce});
    ASSERT_EQ(pyramid.rows(), sides + 1);
    const auto allows = [&](double angle, double slope, double normal_force) {
      const Vector3d force =
          normal_force * Vector3d(slope * std::cos(angle), slope * std::sin(angle), 1.0);
      const VectorXd value = pyramid.matrix() * (axes * force);
      return (value.array() <= pyramid.upper().array()).all() &&
             (value.array() >= pyramid.lower().array()).all();
    };
    // The largest cone inside of the pyramid
    const double inner_slope = kFriction * std::cos(std::numbers::pi / sides);
    for (int i = 0; i < 360; ++i) {
      const double angle = i * std::numbers::pi / 180.0;
      EXPECT_TRUE(allows(angle, 0.999 * inner_slope, 0.999 * kMaxForce));
      EXPECT_FALSE(allows(angle, 1.001 * kFriction, 1.0));  // slips
      EXPECT_FALSE(allows(angle, 0.0, -1.0));               // lifts off
      EXPECT_FALSE(allows(angle, 0.0, 1.001 * kMaxForce));
    }
    EXPECT_TRUE(allows(0.0, 0.999 * kFriction, 1.0));  // along an edge
  }
}

// The sides alone would allow every force along the normal
TEST(LimitContactForceTest, WithoutFrictionTheContactStillCannotPull) {
  const LinearConstraints<> pyramid = Constraints({});
  const VectorXd pull = pyramid.matrix() * Vector3d(0.0, 0.0, -1.0);
  EXPECT_TRUE((pull.array() < pyramid.lower().array()).any());
}

// From there, it can grow after a foot has touched the ground, so that the forces on the other feet
// do not jump: https://github.com/stack-of-tasks/tsid/issues/88
TEST(LimitContactForceTest, ALargestForceOfZeroPermitsNoForceAtAll) {
  const auto constraints = Constraints({.friction = 0.7, .max_force = 0.0});
  EXPECT_EQ(LargestViolation(constraints, Vector3d::Zero()), 0.0);
  for (int i = 0; i < 100; ++i) {
    const Vector3d force = SomeMatrix(0.0, 3, 1, i);
    EXPECT_GT(LargestViolation(constraints, force), 0.1 * force.norm());
  }
}

TEST(LimitContactForceTest, SelectsTheVariablesOfALargerProblem) {
  const FrictionPyramid ground{.friction = 0.7};
  const LinearConstraints<> alone = Constraints(ground);
  LinearConstraints<1> all(10, 9);
  LimitContactForce(ground, 6, all);
  LimitContactForce(ground, 3, all);
  ASSERT_EQ(all.rows(), 10);
  Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(10, 9);
  expected.block(0, 6, 5, 3) = expected.block(5, 3, 5, 3) = alone.matrix();
  EXPECT_TRUE(IsNear(Value(all.matrix()), expected, 1e-15));
  EXPECT_TRUE(overdot::Derivative<1>(all.matrix()).isZero(0.0));
  EXPECT_EQ(Value(all.lower()).tail(5), alone.lower());
  EXPECT_EQ(Value(all.upper()).tail(5), alone.upper());
}

// Axes from a file, or from a program with single precision
TEST(LimitContactForceTest, AcceptsAxesThatAreRounded) {
  for (int i = 0; i < 50; ++i) {
    const Matrix3d six_digits = 1e-6 * (1e6 * SomePose(0.0, i).linear()).array().round();
    Eigen::Matrix3f product = Eigen::Matrix3f::Identity();
    for (int j = 0; j < 10; ++j) product = product * SomePose(0.0, i + j).linear().cast<float>();
    EXPECT_NO_THROW((void)Constraints({.friction = 0.5, .axes = six_digits})) << i;
    EXPECT_NO_THROW((void)Constraints({.friction = 0.5, .axes = product.cast<double>()})) << i;
  }
}

TEST(LimitContactForceTest, RejectsWrongArguments) {
  const Matrix3d axes = Matrix3d::Identity();
  const auto expect_error = [](const char* message, const FrictionPyramid& pyramid) {
    ExpectMessage(message, [&] { (void)Constraints(pyramid); });
  };
  expect_error("must not be negative", {.friction = -0.1});
  expect_error("must not be negative", {.friction = std::numeric_limits<double>::quiet_NaN()});
  expect_error("the coefficient of friction is infinite", {.friction = kUnbounded});
  expect_error("the axes are not orthonormal", {.friction = 0.5, .axes = 2.0 * axes});
  expect_error("at least three sides", {.friction = 0.5, .axes = axes, .sides = 2});
  expect_error("must not be negative",
               {.friction = 0.5, .axes = axes, .sides = 4, .max_force = -1.0});
  LinearConstraints<> constraints(5, 6);
  for (const int first : {-1, 4}) {
    ExpectMessage("LimitContactForce: the constraints have too few variables",
                  [&] { LimitContactForce({.friction = 0.5}, first, constraints); });
  }
}

TEST(ResultantWrenchMatrixTest, AddsUpForcesAndTheirMoments) {
  const Matrix3Xd points = SomeMatrix(0.0, 3, 4, 1);
  const Matrix3Xd forces = SomeMatrix(0.0, 3, 4, 2);
  const Vector3d center = SomeMatrix(0.0, 3, 1, 3);
  Vector6<double> expected = Vector6<double>::Zero();
  for (Eigen::Index i = 0; i < 4; ++i) {
    const Vector3d force = forces.col(i);
    expected.head<3>() += force;
    expected.tail<3>() += (points.col(i) - center).cross(force);
  }
  Eigen::MatrixXd matrix(6, 12);
  ResultantWrenchMatrix(points, center, matrix);
  EXPECT_TRUE(IsNear(matrix * forces.reshaped(), expected, 1e-14));
  ExpectMessage("ResultantWrenchMatrix: the result has size 6 x 12 instead of 6 x 9",
                [&] { ResultantWrenchMatrix(points.leftCols(3), center, matrix); });
}

TEST(ZeroMomentPointTest, HasNoTippingMoment) {
  const Vector3d normal = SomeMatrix(0.0, 3, 1, 1);  // not of unit length
  const Vector3d point = SomeMatrix(0.0, 3, 1, 2);
  const Vector6<double> wrench = SomeMatrix(0.0, 6, 1, 3);
  const Vector3d zmp = ZeroMomentPoint(wrench, point, normal).value_or(Vector3d::Zero());
  EXPECT_NEAR(normal.dot(zmp - point), 0.0, 1e-13);
  const Vector3d moment = wrench.tail<3>() - (zmp - point).cross(wrench.head<3>());
  EXPECT_LT(moment.cross(normal).norm(), 1e-13);
}

TEST(ZeroMomentPointTest, DoesNotExistWithoutANormalForce) {
  EXPECT_FALSE(ZeroMomentPoint(Vector6<double>::Zero()));
  for (int i = 0; i < 100; ++i) {
    const Vector3d normal = SomeMatrix(0.0, 3, 1, i);
    Vector6<double> wrench = SomeMatrix(0.0, 6, 1, i + 1);
    wrench.head<3>() -= normal * normal.dot(wrench.head<3>()) / normal.squaredNorm();
    EXPECT_FALSE(ZeroMomentPoint(wrench, Vector3d::Zero(), normal));
  }
}

}  // namespace
}  // namespace axode

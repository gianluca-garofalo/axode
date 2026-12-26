#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/samples.h"

#include <axode/control/linear_constraints.h>
#include <axode/control/motion_limits.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <limits>

namespace axode {
namespace {

using Eigen::MatrixXd;
using Eigen::Vector4d;
using Eigen::VectorXd;
using overdot::Time;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::SomeMatrix;

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kRate = 5.0;

// The third joint has no limit
const Vector4d kLower(-1.0, -kUnbounded, -kUnbounded, -2.0);
const Vector4d kUpper(2.0, 0.5, kUnbounded, kUnbounded);
const Vector4d kAnyVelocity = Vector4d::Constant(kUnbounded);

TEST(LimitMotionTest, BoundsTheVelocityByTheDistanceToTheLimits) {
  const VectorX<3> q = SomeMatrix(Time<3>(0.1), 4, 1);
  LinearConstraints<2> limits(4, 4);
  LimitMotion(q, kLower, kUpper, kAnyVelocity, kRate, limits);
  MatrixXd selection = MatrixXd::Zero(3, 4);
  selection(0, 0) = selection(1, 1) = selection(2, 3) = 1.0;
  ExpectEqualDerivatives(limits.matrix(), overdot::Truncate<2>(overdot::Constant(selection)));
  EXPECT_EQ(limits.lower()[0], kRate * (-1.0 - q[0]));
  EXPECT_EQ(limits.upper()[0], kRate * (2.0 - q[0]));
  EXPECT_EQ(limits.lower()[1], -kUnbounded);
  EXPECT_EQ(limits.upper()[1], kRate * (0.5 - q[1]));
  EXPECT_EQ(limits.lower()[2], kRate * (-2.0 - q[3]));
  EXPECT_EQ(limits.upper()[2], kUnbounded);
}

TEST(LimitMotionTest, RespectsTheVelocityLimitsEvenOnTheWayBack) {
  const Vector4d velocity_limits(1.0, 2.0, 3.0, 4.0);
  LinearConstraints<> limits(4, 4);
  // The first joint may move slowly upwards, the second one is far above its range, the third one
  // has no range, and the last one is far below it
  LimitMotion(Vector4d(1.9, 9.0, kNan, -9.0), kLower, kUpper, velocity_limits, kRate, limits);
  EXPECT_EQ(limits.matrix(), MatrixXd::Identity(4, 4));
  EXPECT_TRUE(limits.lower().isApprox(Vector4d(-1.0, -2.0, -3.0, 4.0)));
  EXPECT_TRUE(limits.upper().isApprox(Vector4d(0.5, -2.0, 3.0, 4.0)));
}

TEST(LimitMotionTest, AlwaysLeavesAVelocity) {
  LinearConstraints<> limits(4, 4);
  for (int i = 0; i < 100; ++i) {
    limits.Clear();
    const Vector4d q = 10.0 * SomeMatrix(0.0, 4, 1, i);
    const Vector4d range = SomeMatrix(0.0, 4, 1, i + 1).cwiseAbs();
    const Vector4d velocity_limits = SomeMatrix(0.0, 4, 1, i + 2).cwiseAbs();
    LimitMotion(q, -range, range, velocity_limits, kRate, limits);
    EXPECT_TRUE((limits.lower().array() <= limits.upper().array()).all());
  }
}

TEST(LimitMotionTest, APositionIsOnlyNeededWhereThereIsALimit) {
  Vector4d q(0.0, 0.0, kNan, 0.0);
  LinearConstraints<> limits(4, 4);
  LimitMotion(q, kLower, kUpper, kAnyVelocity, kRate, limits);
  EXPECT_EQ(limits.lower(), Eigen::Vector3d(-5.0, -kUnbounded, -10.0));
  EXPECT_EQ(limits.upper(), Eigen::Vector3d(10.0, 2.5, kUnbounded));
  q[1] = kNan;
  ExpectMessage("a joint with a limit has no position",
                [&] { LimitMotion(q, kLower, kUpper, kAnyVelocity, kRate, limits); });
}

// Pushing a joint against its limit with the largest acceleration that is allowed
void ExpectLimitsToHold(double step) {
  const VectorXd limit = VectorXd::Ones(1);
  for (const double fastest : {0.7, 1.9, kUnbounded}) {
    LinearConstraints<1> on_velocity(1, 1);
    LinearConstraints<> on_acceleration(1, 1);
    VectorXd q = -VectorXd::Ones(1);
    VectorXd v = VectorXd::Constant(1, 0.5);
    for (int i = 0; i < 6000; ++i) {
      on_velocity.Clear();
      LimitMotion(overdot::WithDerivatives(q, v), -limit, limit, VectorXd::Constant(1, fastest),
                  4.0, on_velocity);
      on_acceleration.Clear();
      Differentiate(on_velocity, v, 9.0, 0, on_acceleration);
      v += step * on_acceleration.upper().cwiseMin(100.0);
      q += step * v;
      ASSERT_LE(q[0], 1.0);
      ASSERT_LE(v[0], fastest);
    }
    EXPECT_NEAR(q[0], 1.0, 1e-5);
  }
}

TEST(LimitMotionTest, LimitsHoldIfTheAccelerationRespectsThem) {
  ExpectLimitsToHold(1e-3);
  ExpectLimitsToHold(1.0 / (4.0 + 9.0));  // the longest time step for these rates
}

// Limits that contradict each other make a solver fail, for example if a joint is pushed beyond
// them: https://github.com/stephane-caron/pink/issues/206
TEST(LimitMotionTest, AlwaysLeavesAnAcceleration) {
  LinearConstraints<1> on_velocity(4, 4);
  LinearConstraints<> on_acceleration(4, 4);
  for (int i = 0; i < 100; ++i) {
    const Vector4d q = 2.0 * SomeMatrix(0.0, 4, 1, i);
    const Vector4d v = 20.0 * SomeMatrix(0.0, 4, 1, i + 1);
    const Vector4d range = SomeMatrix(0.0, 4, 1, i + 2).cwiseAbs();
    const Vector4d velocity_limits = SomeMatrix(0.0, 4, 1, i + 3).cwiseAbs();
    on_velocity.Clear();
    LimitMotion(overdot::WithDerivatives(q, v), -range, range, velocity_limits, kRate, on_velocity);
    on_acceleration.Clear();
    Differentiate(on_velocity, v, 2.0 * kRate, 0, on_acceleration);
    EXPECT_TRUE((on_acceleration.lower().array() <= on_acceleration.upper().array()).all());
  }
  // A joint that is much too fast has to brake with 95 before its upper limit, although its lower
  // limit, which is far away, asks for less than 60
  const VectorXd one = VectorXd::Ones(1);
  LinearConstraints<1> fast(1, 1);
  LimitMotion(overdot::WithDerivatives(0.95 * one, 5.0 * one), -one, one, one, 10.0, fast);
  LinearConstraints<> braking(1, 1);
  Differentiate(fast, 5.0 * one, 10.0, 0, braking);
  EXPECT_NEAR(braking.upper()[0], -10.0 * 5.0 + 10.0 * (0.5 - 5.0), 1e-12);
  EXPECT_EQ(braking.lower()[0], braking.upper()[0]);
}

TEST(LimitMotionTest, RejectsImpossibleLimits) {
  const Vector4d q = Vector4d::Zero();
  Vector4d limit_is_nan = kUpper;
  limit_is_nan[2] = kNan;
  LinearConstraints<> limits(4, 4);
  const auto expect_error = [&](const Vector4d& lower, const Vector4d& upper) {
    ExpectMessage("a lower limit is above the upper one, or one of them is NaN",
                  [&] { LimitMotion(q, lower, upper, kAnyVelocity, kRate, limits); });
    limits.Clear();
  };
  expect_error(kLower, limit_is_nan);
  expect_error(kUpper, kLower);
  expect_error(kUpper, kUpper);
  expect_error(kLower, kLower);
  ExpectMessage("the rate has to be positive",
                [&] { LimitMotion(q, kLower, kUpper, kAnyVelocity, 0.0, limits); });
  ExpectMessage("a velocity limit is negative or NaN",
                [&] { LimitMotion(q, kLower, kUpper, limit_is_nan, kRate, limits); });
  limits.Clear();
  ExpectMessage("a velocity limit is negative or NaN",
                [&] { LimitMotion(q, kLower, kUpper, kLower, kRate, limits); });
}

TEST(LimitMotionTest, RejectsWrongSizes) {
  LinearConstraints<> limits(4, 4);
  const Eigen::Vector3d shorter = Eigen::Vector3d::Ones();
  ExpectMessage("LimitMotion: the vector of positions",
                [&] { LimitMotion(shorter, kLower, kUpper, kAnyVelocity, kRate, limits); });
  ExpectMessage("LimitMotion: the vector of lower limits",
                [&] { LimitMotion(kLower, shorter, kUpper, kAnyVelocity, kRate, limits); });
  ExpectMessage("LimitMotion: the vector of upper limits",
                [&] { LimitMotion(kLower, kLower, shorter, kAnyVelocity, kRate, limits); });
  ExpectMessage("LimitMotion: the vector of velocity limits",
                [&] { LimitMotion(kLower, kLower, kUpper, shorter, kRate, limits); });
}

}  // namespace
}  // namespace axode

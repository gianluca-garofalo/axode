#include "control/tests/expect_consistent.h"
#include "control/tests/sample_frame.h"
#include "mechanics/tests/sample_system.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/capsule.h>
#include <axode/control/collision_avoidance.h>
#include <axode/control/linear_constraints.h>
#include <axode/mechanics/internal/as_numbers.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/order.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using overdot::Number;
using overdot::Time;
using overdot::Truncate;
using overdot::Value;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

constexpr Index kSize = 7;

/// Every third one is a ball.
Capsule SomeCapsule(int seed) {
  const MatrixXd ends = SomeMatrix(0.0, 3, 2, seed);
  return {ends.col(0), ends.col(seed % 3 == 0 ? 0 : 1), 0.1};
}

/// A single body whose velocity `[ṗ; ω]` is the velocity of the system.
template <int kOrder>
MovingFrame<kOrder> FreeBody(const PoseWith<kOrder>& pose) {
  return {pose, Matrix6XWith<kOrder>::Identity(6, 6)};
}

/// The distance as a new object. The second body belongs to the system, or it is an obstacle.
template <int kOrder, typename Other>
BodyDistance<kOrder> DistanceBetween(const MovingFrame<kOrder>& frame, const Capsule& capsule,
                                     const Other& other, const Capsule& other_capsule) {
  BodyDistance<kOrder> distance(frame.jacobian.cols());
  ComputeDistance(frame, capsule, other, other_capsule, distance);
  return distance;
}

/// Distance between two capsules at rest.
BodyDistance<> DistanceBetween(const Capsule& a, const Capsule& b) {
  return DistanceBetween(FreeBody<0>(Pose<double>::Identity()), a,
                         overdot::Constant(Pose<double>::Identity()), b);
}

/// The rate of change of a distance if the system moves with `SomeVelocity`, with derivatives.
template <int kOrder>
Number<kOrder> Rate(const BodyDistance<kOrder>& d) {
  return (d.jacobian * SomeVelocity<kOrder>(kSize)).eval()[0] + d.obstacle_rate;
}

TEST(ComputeDistanceTest, RateFollowsFromTheVelocityOfTheSystem) {
  for (int i = 0; i < 100; ++i) {
    const auto d = DistanceBetween(SomeFrame<3>(kSize, i), SomeCapsule(i),
                                   SomeFrame<3>(kSize, i + 50), SomeCapsule(i / 3 + 30));
    ExpectEqualDerivatives(Truncate<2>(Rate(d)), Dt(d.distance), 1e-8);
    EXPECT_EQ(d.obstacle_rate, 0.0);
  }
}

TEST(ComputeDistanceTest, RateContainsTheMotionOfAnObstacle) {
  for (int i = 0; i < 100; ++i) {
    const auto d = DistanceBetween(SomeFrame<3>(kSize, i), SomeCapsule(i),
                                   SomePose(Time<4>(kTime), i + 50), SomeCapsule(i / 3 + 30));
    ExpectEqualDerivatives(Truncate<2>(Rate(d)), Dt(d.distance), 1e-8);
    EXPECT_NE(d.obstacle_rate, 0.0);
  }
}

// The same distance with fewer derivatives, also in an object that has been used before
TEST(ComputeDistanceTest, KnowsAsManyDerivativesAsNeeded) {
  const auto expect_first = [](const auto& d, const auto& expected) {
    EXPECT_NEAR(d.distance, Value(expected.distance), 1e-14);
    EXPECT_NEAR(d.obstacle_rate, Value(expected.obstacle_rate), 1e-14);
    EXPECT_TRUE(IsNear(d.jacobian, Value(expected.jacobian), 1e-14));
    EXPECT_TRUE(IsNear(d.point_a, expected.point_a, 1e-14));
    EXPECT_TRUE(IsNear(d.point_b, expected.point_b, 1e-14));
  };
  const auto frame = SomeFrame<4>(kSize, 1);
  const auto other = SomeFrame<4>(kSize, 2);
  const auto obstacle = SomePose(Time<5>(kTime), 3);
  BodyDistance<> d(kSize);
  ComputeDistance(frame, SomeCapsule(1), obstacle, SomeCapsule(2), d);
  expect_first(d, DistanceBetween(frame, SomeCapsule(1), obstacle, SomeCapsule(2)));
  ComputeDistance(frame, SomeCapsule(1), SomeFrame<0>(kSize, 2), SomeCapsule(2), d);
  expect_first(d, DistanceBetween(frame, SomeCapsule(1), other, SomeCapsule(2)));
}

// How fast the ends of the shortest connection slide has no influence on the rate of its length
TEST(ComputeDistanceTest, RateIsCorrectForParallelAxes) {
  for (int i = 0; i < 100; ++i) {
    const auto frame = SomeFrame<1>(kSize, i);
    const Pose<Number<2>> obstacle = SomePose(Time<2>(kTime), i + 50);
    const Capsule capsule = SomeCapsule(i);
    // The direction of the axis of the first capsule along the axes of the obstacle
    const Vector3d axis = Value(obstacle.linear()).transpose() *
                          (Value(frame.pose.linear()) * (capsule.b - capsule.a));
    const Capsule parallel{0.3 * axis, 1.7 * axis, 0.1};
    const auto d = DistanceBetween(frame, capsule, obstacle, parallel);
    EXPECT_NEAR(Value(Rate(d)), overdot::Derivative<1>(d.distance), 1e-8);
  }
}

// Not only for the present velocity of the system, but for all columns of the Jacobian
TEST(ComputeDistanceTest, DerivativesIncludeTheSlidingOfTheClosestPoints) {
  for (int i = 0; i < 100; ++i) {
    const auto formula = [i](const auto& time) {
      constexpr int kOrder = overdot::kOrderOf<decltype(time)>;
      const MovingFrame<kOrder> a{SomePose(time, i), SomeMatrix(time, 6, kSize, i)};
      const MovingFrame<kOrder> b{SomePose(time, i + 50), SomeMatrix(time, 6, kSize, i + 50)};
      return DistanceBetween(a, SomeCapsule(i), b, SomeCapsule(i / 3 + 30)).jacobian;
    };
    ExpectConsistentDerivatives<2>(formula, 0.0, 1e-5);
  }
}

TEST(ComputeDistanceTest, IsMeasuredBetweenTheSurfaces) {
  const Capsule rod{Vector3d(-1.0, 0.0, 0.0), Vector3d(1.0, 0.0, 0.0), 0.25};
  const Capsule ball{Vector3d(0.5, 0.0, 2.0), Vector3d(0.5, 0.0, 2.0), 0.5};
  const auto d = DistanceBetween(rod, ball);
  EXPECT_NEAR(d.distance, 1.25, 1e-14);
  EXPECT_TRUE(IsNear(d.point_a, Vector3d(0.5, 0.0, 0.25), 1e-14));
  EXPECT_TRUE(IsNear(d.point_b, Vector3d(0.5, 0.0, 1.5), 1e-14));
  EXPECT_TRUE(IsNear(d.jacobian,
                     Eigen::RowVectorXd::Unit(6, 2) * -1.0 + 0.5 * Eigen::RowVectorXd::Unit(6, 4),
                     1e-14));
}

TEST(ComputeDistanceTest, SeparatesTheClosestPoints) {
  for (int i = 0; i < 100; ++i) {
    const auto d = DistanceBetween(SomeCapsule(i), SomeCapsule(i / 3 + 30));
    EXPECT_NEAR((d.point_a - d.point_b).norm(), std::abs(d.distance), 1e-14);
    EXPECT_GE(d.distance, -0.2);  // the sum of both radii
  }
}

TEST(ComputeDistanceTest, IsNegativeIfTheBodiesOverlap) {
  const Vector3d x = Vector3d::UnitX();
  const Vector3d y = Vector3d::UnitY();
  const Capsule rod{-x, x, 0.25};
  // Intersecting axes, an axis that ends on the other one, the same axis, and two centers
  EXPECT_NEAR(DistanceBetween(rod, {-y, y, 0.5}).distance, -0.75, 1e-14);
  EXPECT_NEAR(DistanceBetween(rod, {0.0 * y, y, 0.5}).distance, -0.75, 1e-14);
  EXPECT_NEAR(DistanceBetween(rod, {0.5 * x, 3.0 * x, 0.5}).distance, -0.75, 1e-14);
  const auto centers = DistanceBetween({x, x, 0.25}, {x, x, 0.5});
  EXPECT_NEAR(centers.distance, -0.75, 1e-14);
  EXPECT_NEAR(centers.jacobian.head(3).norm(), 1.0, 1e-14);
}

// The line between the closest points is nothing but a rounding error without a direction
TEST(ComputeDistanceTest, ABallInsideOfARodLeavesItAcrossItsAxis) {
  for (int i = 0; i < 100; ++i) {
    const Pose<double> ball_pose = SomePose(0.0, i);
    const Pose<double> rod_pose = SomePose(0.0, i + 50);
    const Vector3d end = SomeMatrix(0.0, 3, 1, i);
    const Vector3d center = ball_pose.inverse() * Vector3d(rod_pose * (0.3 * end));
    const Capsule ball{center, center, 0.1};
    const Capsule rod{-end, end, 0.1};
    for (const auto& d :
         {DistanceBetween(FreeBody<0>(ball_pose), ball, overdot::Constant(rod_pose), rod),
          DistanceBetween(FreeBody<0>(rod_pose), rod, overdot::Constant(ball_pose), ball)}) {
      EXPECT_NEAR(d.distance, -0.2, 1e-14);
      EXPECT_NEAR(d.jacobian.head(3).dot(rod_pose.linear() * end), 0.0, 1e-14);
    }
  }
}

/// Expects that the bodies move apart if the first one moves along the row for its position.
void ExpectSeparation(const Capsule& a, const Capsule& b) {
  const auto d = DistanceBetween(a, b);
  constexpr double kStep = 1e-3;
  const Vector3d step = kStep * d.jacobian.head(3).transpose();
  const Capsule moved{a.a + step, a.b + step, a.radius};
  EXPECT_NEAR(DistanceBetween(moved, b).distance, d.distance + kStep, 1e-14);
}

// The direction must not be along one of both axes
TEST(ComputeDistanceTest, SeparatesAxesThatTouch) {
  const Vector3d x = Vector3d::UnitX();
  for (int i = 0; i < 50; ++i) {
    const MatrixXd m = SomeMatrix(0.0, 3, 3, i);
    const Vector3d start = m.col(0);
    const Capsule rod{start, m.col(1), 0.1};
    for (const Vector3d& touched : {start, Vector3d(0.7 * start + 0.3 * m.col(1))}) {
      const Capsule other{touched, m.col(2), 0.2};
      ExpectSeparation(rod, other);
      ExpectSeparation(other, rod);
    }
  }
  // One behind the other
  ExpectSeparation({-x, 0.0 * x, 0.1}, {0.0 * x, x, 0.1});
}

// One rod turns and slides in a plane that is a nanometer above the axis of the other one. The line
// between the closest points is too short to tell its direction.
TEST(ComputeDistanceTest, IsAccurateIfTheAxesNearlyIntersect) {
  const auto distance_at = [](const auto& time) {
    constexpr int kOrder = overdot::kOrderOf<decltype(time)>;
    Pose<Number<kOrder>> pose = Pose<Number<kOrder>>::Identity();
    pose.rotate(
        Eigen::AngleAxis<Number<kOrder>>(0.5 * time, Eigen::Vector3<Number<kOrder>>::UnitZ()));
    pose.translation() << 0.1 + 0.3 * time, 0.2 - 0.2 * time, 1e-9;
    return DistanceBetween(FreeBody<kOrder>(pose), {-Vector3d::UnitX(), Vector3d::UnitX(), 0.1},
                           overdot::Constant(Pose<double>::Identity()),
                           {-Vector3d::UnitY(), Vector3d::UnitY(), 0.2});
  };
  const auto d = distance_at(Time<2>(0.0));
  ExpectEqualDerivatives(d.distance, Number<2>(1e-9 - 0.3), 1e-14);
  // The closest point is 0.1 m away from the origin of the body
  Eigen::RowVectorXd expected(6);
  expected << 0.0, 0.0, 1.0, 0.0, 0.1, 0.0;
  EXPECT_TRUE(IsNear(Value(d.jacobian), expected, 1e-14));
  ExpectConsistentDerivatives<2>([&](const auto& time) { return distance_at(time).jacobian; }, 0.0);
}

// Long lever arms cost accuracy: https://github.com/stephane-caron/pink/discussions/154
TEST(ComputeDistanceTest, IsAccurateFarFromTheOrigin) {
  const Eigen::Translation3d shift(1e6, -7e5, 2e5);  // with a precision of 1e-10
  for (int i = 0; i < 20; ++i) {
    const Pose<double> pose = SomePose(0.0, i);
    const Pose<double> obstacle = SomePose(0.0, i + 50);
    const Capsule a = SomeCapsule(i);
    const Capsule b = SomeCapsule(i / 3 + 30);
    const auto expected = DistanceBetween(FreeBody<0>(pose), a, overdot::Constant(obstacle), b);
    const auto d = DistanceBetween(FreeBody<0>(shift * pose), a,
                                   overdot::Constant(Pose<double>(shift * obstacle)), b);
    EXPECT_NEAR(d.distance, expected.distance, 1e-8);
    EXPECT_TRUE(IsNear(d.jacobian, expected.jacobian, 1e-8));
  }
}

TEST(ComputeDistanceTest, RejectsWrongArguments) {
  const auto frame = SomeFrame<1>(kSize, 1);
  const auto obstacle = SomePose(Time<2>(kTime), 2);
  const Capsule capsule = SomeCapsule(1);
  BodyDistance<1> d(kSize);
  ExpectMessage("ComputeDistance: the Jacobian of the first frame",
                [&] { ComputeDistance(SomeFrame<1>(3, 2), capsule, frame, capsule, d); });
  ExpectMessage("ComputeDistance: the Jacobian of the second frame",
                [&] { ComputeDistance(frame, capsule, SomeFrame<1>(3, 2), capsule, d); });
  ExpectMessage("ComputeDistance: the Jacobian of the frame",
                [&] { ComputeDistance(SomeFrame<1>(3, 2), capsule, obstacle, capsule, d); });
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  for (const double radius : {-1.0, kNan}) {
    const Capsule wrong{capsule.a, capsule.b, radius};
    ExpectMessage("the radius is negative or NaN", [&] { (void)DistanceBetween(wrong, capsule); });
    ExpectMessage("the radius is negative or NaN", [&] { (void)DistanceBetween(capsule, wrong); });
  }
}

TEST(AvoidCollisionTest, AddsOneRow) {
  const auto a = DistanceBetween(SomeFrame<2>(kSize, 1), SomeCapsule(1), SomeFrame<2>(kSize, 2),
                                 SomeCapsule(2));
  const auto b = DistanceBetween(SomeFrame<3>(kSize, 1), SomeCapsule(1),
                                 SomePose(Time<4>(kTime), 3), SomeCapsule(3));
  LinearConstraints<2> constraints(2, kSize);
  AvoidCollision(a, 0.02, 10.0, constraints);
  AvoidCollision(b, 0.02, 10.0, constraints);
  ASSERT_EQ(constraints.rows(), 2);
  ExpectEqualDerivatives(constraints.matrix().row(1).eval(), Truncate<2>(b.jacobian));
  ExpectEqualDerivatives(constraints.lower()[0], -10.0 * (a.distance - 0.02));
  ExpectEqualDerivatives(constraints.lower()[1],
                         Truncate<2>(-10.0 * (b.distance - 0.02) - b.obstacle_rate));
  EXPECT_EQ(constraints.upper()[0], kUnbounded);
  EXPECT_EQ(constraints.upper()[1], kUnbounded);
}

// A ball that wants to rest gives way to another one, whose path leads through its center
TEST(AvoidCollisionTest, KeepsTheMarginToAMovingObstacle) {
  const Capsule ball{.radius = 0.1};
  constexpr double kMargin = 0.05;
  constexpr double kStep = 1e-3;
  MovingFrame<0> body(3);
  body.jacobian.topRows<3>().setIdentity();
  body.pose.translation().y() = 0.01;
  BodyDistance d(3);
  LinearConstraints constraints(1, 3);
  double smallest = kUnbounded;
  for (int i = 0; i < 2000; ++i) {
    Pose<Number<1>> obstacle = Pose<Number<1>>::Identity();
    obstacle.translation().x() = Time<1>(i * kStep) - 1.0;
    ComputeDistance(body, ball, obstacle, ball, d);
    smallest = std::min(smallest, d.distance);
    constraints.Clear();
    AvoidCollision(d, kMargin, 20.0, constraints);
    // The smallest velocity that the constraint allows
    body.pose.translation() +=
        kStep * std::max(0.0, constraints.lower()[0]) * constraints.matrix().row(0).transpose();
  }
  EXPECT_NEAR(smallest, kMargin, 1e-3);
  EXPECT_GT(body.pose.translation().y(), 0.2);
}

TEST(AvoidCollisionTest, AcceptsADistanceFromAnotherSource) {
  BodyDistance d(kSize);
  d.distance = 0.5;
  d.jacobian = SomeMatrix(0.0, 1, kSize);
  LinearConstraints constraints(1, kSize);
  AvoidCollision(d, 0.1, 10.0, constraints);
  EXPECT_EQ(constraints.matrix(), d.jacobian);
  EXPECT_NEAR(constraints.lower()[0], -4.0, 1e-14);
}

TEST(AvoidCollisionTest, RejectsWrongArguments) {
  LinearConstraints constraints(1, kSize);
  ExpectMessage("AvoidCollision: the Jacobian of the distance has size 1 x 6 instead of 1 x 7",
                [&] { AvoidCollision(BodyDistance(6), 0.1, 10.0, constraints); });
  ExpectMessage("the rate has to be positive",
                [&] { AvoidCollision(BodyDistance(kSize), 0.1, 0.0, constraints); });
  EXPECT_EQ(constraints.rows(), 0);
}

}  // namespace
}  // namespace axode

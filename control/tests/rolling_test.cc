#include "mechanics/tests/sample_system.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/linear_constraints.h>
#include <axode/control/rolling.h>
#include <axode/mechanics/constrained_motion.h>
#include <axode/mechanics/internal/as_numbers.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/exponential.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/null_space.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

namespace axode {
namespace {

using Eigen::Vector3d;
using overdot::MatrixX;
using overdot::Number;
using overdot::Time;
using overdot::Value;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

constexpr double kRadius = 0.25;

template <int kOrder>
using Vector = Eigen::Vector3<Number<kOrder>>;

/// A single body whose velocity `[ṗ; ω]` is the velocity of the system.
template <int kOrder, int kMore>
MovingFrame<kOrder> FreeBody(const Pose<Number<kMore>>& pose) {
  return {internal::WithOrder<kOrder>(pose), Matrix6XWith<kOrder>::Identity(6, 6)};
}

/// A wheel whose axis is the y-axis of its frame. It rolls around a circle on the ground, or turns
/// on the spot if the circle has no size.
Pose<Number<3>> RollingWheel(double inclination, double circle_radius, double rate) {
  using Rotation = Eigen::AngleAxis<Number<3>>;
  using Translation = Eigen::Translation<Number<3>, 3>;
  const Number<3> angle = rate * Time<3>(kTime);
  // The path has the same length on the ground and on the wheel
  const Number<3> spin = angle * circle_radius / kRadius;
  return Rotation(angle, Vector<3>::UnitZ()) * Translation(0.0, -circle_radius, 0.0) *
         Rotation(inclination, Vector<3>::UnitX()) * Translation(0.0, 0.0, kRadius) *
         Rotation(spin, Vector<3>::UnitY());
}

/// Expects that the body with this pose satisfies the constraints at any time.
void ExpectSatisfied(const LinearConstraints<2>& constraints, const Pose<Number<3>>& pose) {
  ASSERT_EQ(constraints.rows(), 3);
  ExpectEqualDerivatives((constraints.matrix() * Velocity(pose)).eval(), constraints.lower(),
                         1e-12);
  EXPECT_EQ(constraints.lower(), Vector<2>(Vector<2>::Zero()));
  EXPECT_EQ(constraints.upper(), Vector<2>(Vector<2>::Zero()));
}

TEST(RollWheelTest, HoldsForAWheelThatRolls) {
  LinearConstraints<2> constraints(3, 6);
  for (const auto& pose : {RollingWheel(0.0, 2.0, 0.7), RollingWheel(0.4, 1.5, -0.9),
                           RollingWheel(-0.7, 0.5, 2.0), RollingWheel(0.0, 0.0, 1.0)}) {
    constraints.Clear();
    Check(RollWheel(FreeBody<3>(pose), Vector3d(0.0, 2.0, 0.0), kRadius, constraints));
    ExpectSatisfied(constraints, pose);
  }
}

// Together, these conditions determine the point
TEST(RollWheelTest, TouchesThePlaneWithTheLowestPoint) {
  LinearConstraints<3> constraints(3, 6);
  for (int i = 0; i < 100; ++i) {
    const auto frame = FreeBody<3>(SomePose(Time<3>(kTime), i));
    const Vector3d axis = SomeMatrix(0.0, 3, 1, i + 1);
    const Vector3d normal = SomeMatrix(0.0, 3, 1, i + 2);
    constraints.Clear();
    Check(RollWheel(frame, axis, kRadius, normal, constraints));
    const Vector<3> arm = -Unskew(constraints.matrix().topRightCorner<3, 3>());
    const Vector<3> a = frame.pose.linear() * overdot::Constant(axis);
    const Vector<3> n = overdot::Constant(normal);
    ExpectEqualDerivatives(arm.squaredNorm(), Number<3>(kRadius * kRadius));
    ExpectEqualDerivatives(arm.dot(a), Number<3>(0.0), 1e-11);
    ExpectEqualDerivatives(arm.dot(a.cross(n)), Number<3>(0.0), 1e-11);
    EXPECT_LT(arm.dot(n), 0.0);
  }
}

TEST(RollWheelTest, FailsIfTheWheelLiesFlatOnThePlane) {
  LinearConstraints<1> constraints(3, 6);
  for (int i = 0; i < 100; ++i) {
    const auto frame = FreeBody<1>(SomePose(Time<1>(kTime), i));
    const Vector3d normal = 1e3 * SomeMatrix(0.0, 3, 1, i);
    const Vector3d axis = Value(frame.pose.linear()).transpose() * normal;
    const Status status = RollWheel(frame, axis, kRadius, normal, constraints);
    EXPECT_STREQ(status.message(), "RollWheel: the wheel lies flat on the plane");
    EXPECT_EQ(constraints.rows(), 0);
  }
}

TEST(RollBallTest, HoldsForABallThatRollsAndSpins) {
  constexpr double kSpeed = 0.8;
  const auto time = Time<3>(kTime);
  const Vector3d angular_velocity(0.0, kSpeed / kRadius, 1.7);
  Pose<Number<3>> pose = Pose<Number<3>>::Identity();
  pose.linear() = Exp((time * overdot::Constant(angular_velocity)).eval());
  pose.translation() << kSpeed * time, 0.0, kRadius;
  LinearConstraints<2> constraints(3, 6);
  RollBall(FreeBody<2>(pose), kRadius, constraints);
  ExpectSatisfied(constraints, pose);
}

TEST(RollBallTest, TheNormalMayHaveAnyLength) {
  const auto frame = FreeBody<1>(SomePose(Time<1>(kTime)));
  const Vector3d normal = SomeMatrix(0.0, 3, 1);
  LinearConstraints<1> constraints(6, 6);
  RollBall(frame, kRadius, normal, constraints);
  RollBall(frame, kRadius, 3.0 * normal, constraints);
  ExpectEqualDerivatives(constraints.matrix().topRows(3).eval(),
                         constraints.matrix().bottomRows(3).eval());
}

// The accelerations keep the point of contact at rest
TEST(RollingTest, TheMatrixIsTheJacobianOfConstrainedMotion) {
  constexpr Eigen::Index kSize = 7;
  const VectorWith<1> v = SomeVelocity<1>(kSize);
  MovingFrame<1> frame(kSize);
  frame.pose = SomePose(Time<1>(kTime), 1);
  frame.jacobian = SomeMatrix(Time<1>(kTime), 6, kSize, 2);
  LinearConstraints<1> constraints(3, kSize);
  Check(RollWheel(frame, Vector3d::UnitY(), kRadius, constraints));
  ConstrainedMotion motion(3, kSize);
  const Eigen::VectorXd velocity = Value(v);
  motion.Update(SomeEquation<0>(kSize), velocity, Eigen::VectorXd::Zero(kSize),
                constraints.matrix());
  const Eigen::VectorXd acceleration_of_the_point =
      Value(constraints.matrix()) * motion.acceleration() +
      overdot::Derivative<1>(constraints.matrix()) * velocity;
  EXPECT_LT(acceleration_of_the_point.norm(), 1e-12);
}

TEST(RollingTest, TheOtherMotionsRemainPossible) {
  LinearConstraints<1> constraints(3, 6);
  Check(
      RollWheel(FreeBody<1>(SomePose(Time<1>(kTime), 1)), Vector3d::UnitY(), kRadius, constraints));
  const MatrixX<1> motions = overdot::NullSpaceBasis(constraints.matrix());
  ASSERT_EQ(motions.cols(), 3);
  ExpectEqualDerivatives((constraints.matrix() * motions).eval(),
                         MatrixX<1>(MatrixX<1>::Zero(3, 3)));
}

TEST(RollingTest, KnowsAsManyDerivativesAsNeeded) {
  const auto pose = SomePose(Time<4>(kTime), 1);
  LinearConstraints<4> expected(6, 6);
  LinearConstraints<> plain(6, 6);
  Check(RollWheel(FreeBody<4>(pose), Vector3d::UnitY(), kRadius, expected));
  Check(RollWheel(FreeBody<4>(pose), Vector3d::UnitY(), kRadius, plain));
  RollBall(FreeBody<4>(pose), kRadius, expected);
  RollBall(FreeBody<4>(pose), kRadius, plain);
  EXPECT_TRUE(IsNear(plain.matrix(), Value(expected.matrix()), 1e-15));
}

TEST(RollingTest, RejectsWrongArguments) {
  const auto frame = FreeBody<1>(SomePose(Time<1>(kTime)));
  const Vector3d y = Vector3d::UnitY();
  const Vector3d zero = Vector3d::Zero();
  LinearConstraints<1> constraints(3, 6);
  ExpectMessage("RollWheel: the axis, the normal or the radius is zero",
                [&] { (void)RollWheel(frame, zero, kRadius, constraints); });
  ExpectMessage("RollWheel: the axis, the normal or the radius is zero",
                [&] { (void)RollWheel(frame, y, kRadius, zero, constraints); });
  ExpectMessage("RollWheel: the axis, the normal or the radius is zero",
                [&] { (void)RollWheel(frame, y, 0.0, constraints); });
  ExpectMessage("RollBall: the normal or the radius is zero",
                [&] { RollBall(frame, kRadius, zero, constraints); });
  ExpectMessage("RollBall: the normal or the radius is zero",
                [&] { RollBall(frame, -kRadius, constraints); });
  const MovingFrame<1> other(7);
  ExpectMessage("RollWheel: the Jacobian of the frame",
                [&] { (void)RollWheel(other, y, kRadius, constraints); });
  ExpectMessage("RollBall: the Jacobian of the frame",
                [&] { RollBall(other, kRadius, constraints); });
}

}  // namespace
}  // namespace axode

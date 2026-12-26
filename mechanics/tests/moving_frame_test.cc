#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/views.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace axode {
namespace {

using Eigen::Index;
using overdot::MatrixX;
using overdot::Number;
using overdot::Time;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

constexpr double kTime = 0.3;
constexpr Index kSize = 4;

/// Velocity of the system, which all frames belong to.
template <int kOrder>
VectorX<kOrder> SystemVelocity() {
  return SomeMatrix(Time<kOrder>(kTime), kSize, 1, 9);
}

/// A frame with a Jacobian that has no special properties, except that it belongs to the motion of
/// the pose.
template <int kOrder>
MovingFrame<kOrder> SomeFrame(int seed) {
  const auto time = Time<kOrder + 1>(kTime);
  const Pose<Number<kOrder + 1>> pose = SomePose(time, seed);
  const VectorX<kOrder> v = SystemVelocity<kOrder>();
  Matrix6X<Number<kOrder>> jacobian = SomeMatrix(Time<kOrder>(kTime), 6, kSize, seed + 20);
  jacobian += (Velocity(pose) - jacobian * v).eval() * v.transpose() / v.squaredNorm();
  return {pose.template cast<Number<kOrder>>(), jacobian};
}

/// The same frame without derivatives.
MovingFrame<0> Plain(const MovingFrame<3>& frame) {
  return {Value(frame.pose), Value(frame.jacobian)};
}

/// Expects that the Jacobian belongs to the motion of the pose.
template <int kOrder>
void ExpectConsistent(const MovingFrame<kOrder>& frame) {
  const VectorX<kOrder - 1> velocity = frame.jacobian * SystemVelocity<kOrder - 1>();
  ExpectEqualDerivatives(velocity, VectorX<kOrder - 1>(Velocity(frame.pose)), 1e-11);
}

/// One column of a Jacobian: the velocity of a pose if the system moves in this direction.
Pose<Number<1>> MotionInDirection(const MovingFrame<3>& frame, Index i) {
  return PoseFromVelocity(Value(frame.pose), overdot::Truncate<0>(frame.jacobian.col(i)));
}

TEST(MovingFrameTest, IsAtRestAtFirst) {
  const MovingFrame<2> frame(kSize);
  EXPECT_EQ(Value(frame.pose).matrix(), Pose<double>::Identity().matrix());
  EXPECT_EQ(frame.jacobian, MatrixX<2>::Zero(6, kSize));
  const MovingFrame<0> plain(kSize);
  EXPECT_EQ(plain.jacobian, Eigen::MatrixXd::Zero(6, kSize));
}

// This is how the matrices of another library are used
TEST(MovingFrameTest, FromPlainMatrices) {
  const MovingFrame<1> expected = SomeFrame<1>(1);
  const Pose<double> pose = Value(expected.pose);
  const Eigen::MatrixXd jacobian = Value(expected.jacobian);
  const Eigen::MatrixXd jacobian_rate = overdot::Derivative<1>(expected.jacobian);
  const Eigen::VectorXd v = Value(SystemVelocity<1>());
  MovingFrame<1> frame(kSize);
  frame.pose = PoseFromVelocity(pose, jacobian * v);
  frame.jacobian = overdot::views::WithDerivatives(jacobian, jacobian_rate);
  ExpectEqualDerivatives(frame.pose.matrix(), expected.pose.matrix());
  EXPECT_EQ(frame.jacobian, expected.jacobian);
}

TEST(MovingFrameTest, BodyJacobianBelongsToTheBodyTwist) {
  const MovingFrame<3> frame = SomeFrame<3>(1);
  MatrixX<3> jacobian(6, kSize);
  BodyJacobian(frame, jacobian);
  ExpectEqualDerivatives((jacobian * SystemVelocity<2>()).eval(), BodyTwist(frame.pose), 1e-11);
  Eigen::MatrixXd plain(6, kSize);
  BodyJacobian(Plain(frame), plain);
  EXPECT_TRUE(IsNear(plain, Value(jacobian), 1e-14));
}

TEST(MovingFrameTest, CompositionOfFrames) {
  const MovingFrame<3> ab = SomeFrame<3>(1);
  const MovingFrame<3> bc = SomeFrame<3>(2);
  MovingFrame<3> ac(kSize);
  Compose(ab, bc, ac);
  ExpectEqualDerivatives(ac.pose.matrix(), (ab.pose * bc.pose).matrix());
  ExpectConsistent(ac);
  for (Index i = 0; i < kSize; ++i) {
    const auto pose = Compose(MotionInDirection(ab, i), MotionInDirection(bc, i));
    EXPECT_TRUE(IsNear(overdot::Value(ac.jacobian.col(i)), overdot::Value(Velocity(pose)), 1e-13));
  }
  MovingFrame<0> plain(kSize);
  Compose(Plain(ab), Plain(bc), plain);
  EXPECT_TRUE(IsNear(plain.jacobian, Value(ac.jacobian), 1e-14));
}

TEST(MovingFrameTest, InverseOfAFrame) {
  const MovingFrame<3> ab = SomeFrame<3>(1);
  MovingFrame<3> ba(kSize);
  Inverse(ab, ba);
  ExpectConsistent(ba);
  for (Index i = 0; i < kSize; ++i) {
    const Pose<Number<1>> pose = MotionInDirection(ab, i).inverse();
    EXPECT_TRUE(IsNear(overdot::Value(ba.jacobian.col(i)), overdot::Value(Velocity(pose)), 1e-13));
  }
  MovingFrame<3> aa(kSize);
  Compose(ab, ba, aa);
  ExpectEqualDerivatives(aa.jacobian, Matrix6X<Number<3>>(Matrix6X<Number<3>>::Zero(6, kSize)),
                         1e-11);
}

TEST(MovingFrameTest, FixedFrames) {
  const MovingFrame<3> frame = SomeFrame<3>(1);
  const Pose<double> offset = SomePose(0.0, 5);
  MovingFrame<3> at_rest(kSize);
  at_rest.pose = overdot::Constant(offset).cast<Number<3>>();
  MovingFrame<3> tool(kSize);
  MovingFrame<3> expected(kSize);
  Compose(frame, overdot::Constant(offset), tool);
  Compose(frame, at_rest, expected);
  ExpectEqualDerivatives(tool.pose.matrix(), expected.pose.matrix());
  ExpectEqualDerivatives(tool.jacobian, expected.jacobian);
  MovingFrame<3> hand(kSize);
  Compose(overdot::Constant(offset), frame, hand);
  Compose(at_rest, frame, expected);
  ExpectEqualDerivatives(hand.pose.matrix(), expected.pose.matrix());
  ExpectEqualDerivatives(hand.jacobian, expected.jacobian);
  // Without derivatives, there is nothing to say about how the pose moves
  MovingFrame<0> plain(kSize);
  Compose(Plain(frame), offset, plain);
  EXPECT_TRUE(IsNear(plain.jacobian, Value(tool.jacobian), 1e-14));
}

TEST(MovingFrameTest, ResultsCanTakeThePlaceOfArguments) {
  const MovingFrame<2> ab = SomeFrame<2>(1);
  const MovingFrame<2> bc = SomeFrame<2>(2);
  const auto expect_equal = [](const MovingFrame<2>& a, const MovingFrame<2>& b) {
    EXPECT_EQ(a.pose.matrix(), b.pose.matrix());
    EXPECT_EQ(a.jacobian, b.jacobian);
  };
  MovingFrame<2> expected(kSize);
  Compose(ab, bc, expected);
  MovingFrame<2> frame = ab;
  Compose(frame, bc, frame);
  expect_equal(frame, expected);
  frame = bc;
  Compose(ab, frame, frame);
  expect_equal(frame, expected);
  Inverse(ab, expected);
  frame = ab;
  Inverse(frame, frame);
  expect_equal(frame, expected);
  const Pose<double> offset = SomePose(0.0, 5);
  Compose(ab, overdot::Constant(offset), expected);
  frame = ab;
  Compose(frame, overdot::Constant(offset), frame);
  expect_equal(frame, expected);
  Compose(overdot::Constant(offset), ab, expected);
  frame = ab;
  Compose(overdot::Constant(offset), frame, frame);
  expect_equal(frame, expected);
}

TEST(MovingFrameTest, ForcesActThroughTheTransposedJacobian) {
  // The power of a force and a moment is the same for the frame and for the system
  const MovingFrame<1> frame = SomeFrame<1>(1);
  const Vector6<double> wrench = SomeMatrix(0.0, 6, 1);
  const Eigen::VectorXd torques = Value(frame.jacobian).transpose() * wrench;
  const Eigen::VectorXd v = Value(SystemVelocity<0>());
  EXPECT_NEAR(v.dot(torques), wrench.dot(overdot::Value(Velocity(frame.pose))), 1e-13);
}

TEST(MovingFrameTest, FramesOfDifferentSystemsCannotBeCombined) {
  const MovingFrame<1> frame = SomeFrame<1>(1);
  const MovingFrame<1> other(kSize + 1);
  MovingFrame<1> result(kSize);
  ExpectMessage("the frames belong to different systems", [&] { Compose(frame, other, result); });
  ExpectMessage("the Jacobian of the result has a wrong size", [&] { Inverse(other, result); });
  MatrixX<1> jacobian(6, kSize + 1);
  ExpectMessage("BodyJacobian: the result has size 6 x 5 instead of 6 x 4",
                [&] { BodyJacobian(frame, jacobian); });
}

}  // namespace
}  // namespace axode

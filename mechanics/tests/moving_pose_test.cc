#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/mechanics/moving_pose.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace axode {
namespace {

using overdot::kConstant;
using overdot::kOrderOf;
using overdot::Number;
using overdot::Time;
using test_support::ExpectEqualDerivatives;
using test_support::SomePose;

const Pose<Number<4>> kPose = SomePose(Time<4>(0.3));

TEST(MovingPoseTest, VelocityOfTheOriginAndOfTheAxes) {
  const auto velocity = Velocity(kPose);
  static_assert(kOrderOf<decltype(velocity)> == 3);
  ExpectEqualDerivatives(velocity.head<3>(), Dt(kPose.translation()));
  ExpectEqualDerivatives((Skew(velocity.tail<3>()) * kPose.linear()).eval(), Dt(kPose.linear()));
}

TEST(MovingPoseTest, VelocityOfAPointThatMovesWithTheFrame) {
  const Eigen::Vector3d point(0.1, -0.2, 0.3);
  const auto position = MapPoint(kPose, overdot::Constant(point));
  static_assert(kOrderOf<decltype(position)> == 4);
  EXPECT_TRUE(test_support::IsNear(overdot::Value(position), Value(kPose) * point, 1e-14));
  const auto velocity = Velocity(kPose);
  const auto lever = position - kPose.translation();
  ExpectEqualDerivatives(
      Dt(position), (velocity.head<3>() + velocity.tail<3>().cross(lever.eval())).eval(), 1e-12);
}

TEST(MovingPoseTest, BodyTwistIsTheRateOfTheMatrix) {
  const auto rate = (kPose.matrix() * Hat(BodyTwist(kPose))).eval();
  ExpectEqualDerivatives(rate, Dt(kPose.matrix()));
}

TEST(MovingPoseTest, PoseFromVelocityIsTheInverse) {
  const auto pose = PoseFromVelocity(Value(kPose), Velocity(kPose));
  static_assert(kOrderOf<decltype(pose)::Scalar> == 4);
  ExpectEqualDerivatives(pose.matrix(), kPose.matrix());

  const Vector6<double> plain_velocity = Value(Velocity(kPose));
  const auto measured = PoseFromVelocity(Value(kPose), plain_velocity);
  static_assert(kOrderOf<decltype(measured)::Scalar> == 1);
  ExpectEqualDerivatives(measured.matrix(), Truncate<1>(kPose.matrix()));
}

TEST(MovingPoseTest, PoseFromVelocityAcceptsFormulas) {
  const Eigen::MatrixXd jacobian = test_support::SomeMatrix(0.0, 6, 4);
  const Eigen::VectorXd v = test_support::SomeMatrix(0.0, 4, 1);
  const Pose<Number<1>> pose = PoseFromVelocity(Value(kPose), jacobian * v);
  EXPECT_TRUE(test_support::IsNear(overdot::Value(Velocity(pose)), jacobian * v, 1e-14));
}

TEST(MovingPoseTest, RejectsPosesThatAreNoRigidTransformations) {
  const Vector6<double> velocity = Vector6<double>::Zero();
  Pose<double> pose = SomePose(0.0, 1);
  EXPECT_NO_THROW((void)PoseFromVelocity(pose, velocity));
  pose.linear().col(0) *= -1.0;
  test_support::ExpectMessage("the pose is no rigid transformation",
                              [&] { (void)PoseFromVelocity(pose, velocity); });
  test_support::ExpectMessage("PoseFromVelocity: the velocity has size 4 instead of 6", [] {
    (void)PoseFromVelocity(Pose<double>::Identity(), Eigen::VectorXd::Zero(4));
  });
}

// A check that is too strict stops a program that has worked for a while:
// https://github.com/artivis/manif/issues/94
TEST(MovingPoseTest, PoseFromVelocityAcceptsRoundedPoses) {
  const Vector6<double> velocity = Vector6<double>::Zero();
  for (int seed = 0; seed < 50; ++seed) {
    Pose<float> product = Pose<float>::Identity();
    for (int i = 0; i < 10; ++i) product = product * SomePose(0.0, seed + i).cast<float>();
    EXPECT_NO_THROW((void)PoseFromVelocity(product.cast<double>(), velocity)) << seed;
    Pose<double> six_digits = SomePose(0.0, seed);
    six_digits.matrix() = 1e-6 * (1e6 * six_digits.matrix()).array().round();
    EXPECT_NO_THROW((void)PoseFromVelocity(six_digits, velocity)) << seed;
  }
}

TEST(MovingPoseTest, ConstantPosesDoNotMove) {
  const Pose<double> value = SomePose(0.0);
  const Pose<Number<kConstant>> pose = overdot::Constant(value);
  EXPECT_EQ(Value(pose).matrix(), value.matrix());
  EXPECT_EQ(overdot::Value(Velocity(pose)), Vector6<double>::Zero());
  static_assert(kOrderOf<decltype(Velocity(pose))> == kConstant);
  // The product knows as many derivatives as the moving pose
  const Pose<Number<4>> product = Compose(kPose, pose);
  ExpectEqualDerivatives(product.matrix(),
                         (kPose * Pose<Number<4>>(pose.cast<Number<4>>())).matrix());
}

}  // namespace
}  // namespace axode

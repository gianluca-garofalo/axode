#include "sample_robots.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"
#include "textbook.h"

#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/model_operations.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace axode {
namespace {

using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Constant;
using overdot::Number;
using overdot::Time;
using overdot::VectorX;
using overdot::WithDerivatives;
using test_support::ExpectCorrectDerivatives;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

/// Kinematics of a robot that moves as in `SomeMotion`, from the textbook.
template <typename Scalar>
textbook::Kinematics<Scalar> TextbookAt(const Scalar& t, const RobotModel& model) {
  return {model, SomeMotion(model, t)};
}

// The reference of all tests: its derivatives are those of Cauchy's integral formula
TEST(KinematicsTest, TextbookHasTheRightDerivatives) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    ExpectCorrectDerivatives<3>(
        [&](const auto& t) { return TextbookAt(t, model).poses.back().matrix(); }, kTime);
    ExpectCorrectDerivatives<3>(
        [&](const auto& t) { return TextbookAt(t, model).jacobians.back(); }, kTime);
  }
}

template <int kOrder>
void ExpectPosesOfTheTextbook() {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const Kinematics<kOrder> kinematics = KinematicsOf<kOrder>(model);
    const auto expected = TextbookAt(Time<kOrder>(kTime), model);
    for (const Body& body : model.bodies()) {
      const auto i = static_cast<std::size_t>(body.id.number());
      ExpectEqualDerivatives(kinematics.PoseOf(body.id).matrix(),
                             internal::WithOrder<kOrder>(expected.poses[i].matrix()).eval());
    }
  }
}

TEST(KinematicsTest, PosesAreThoseOfTheTextbook) {
  ExpectPosesOfTheTextbook<0>();
  ExpectPosesOfTheTextbook<1>();
  ExpectPosesOfTheTextbook<2>();
  ExpectPosesOfTheTextbook<3>();
  ExpectPosesOfTheTextbook<4>();
}

/// Expects that both describe the same motion of all bodies.
template <int kOrder>
void ExpectEqual(const Kinematics<kOrder>& a, const Kinematics<kOrder>& b,
                 double tolerance = 1e-12) {
  for (const Body& body : a.model().bodies()) {
    const FrameMotion<kOrder> x = MotionOf(a, body.id);
    const FrameMotion<kOrder> y = MotionOf(b, body.id);
    ExpectEqualDerivatives(x.pose.matrix(), y.pose.matrix(), tolerance);
    ExpectEqualDerivatives(x.jacobian, y.jacobian, tolerance);
  }
}

// The same robot whose joints do not depend on each other has the same poses
TEST(KinematicsTest, JointsFollowOthersAsDescribed) {
  for (int seed = kFirstRobotWithFollowers; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    RobotBuilder builder("independent joints");
    for (Link link : SomeLinks(seed)) {
      link.mimic = {};
      builder.AddLink(link);
    }
    const RobotModel independent = builder.Build();
    EXPECT_EQ(model.nv(), independent.nv() - 3);

    const VectorXd q = SomeMotion(model, kTime);
    VectorXd positions(independent.nq());
    for (const Body& body : independent.bodies()) {
      const Body& same = model.FindBody(body.name);
      const int n = body.joint.nq();
      positions.segment(body.q_index, n) =
          same.mimic.multiplier * q.segment(same.q_index, n).array() + same.mimic.offset;
    }
    const auto kinematics = KinematicsAt<0>(model, q);
    const auto expected = KinematicsAt<0>(independent, positions);
    for (const Body& body : model.bodies()) {
      const BodyId same = independent.FindBody(body.name).id;
      EXPECT_TRUE(
          IsNear(kinematics.PoseOf(body.id).matrix(), expected.PoseOf(same).matrix(), 1e-12));
    }
  }
}

TEST(KinematicsTest, MotionCanBeGivenByTheVelocity) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const Kinematics<3> expected = KinematicsOf<3>(model);
    const VectorXd& q = expected.configuration();
    const VectorXd v = Value(expected.velocity());
    const VectorXd a = Derivative<1>(expected.velocity());

    const auto all = KinematicsAt<3>(model, q, expected.velocity());
    ExpectEqual(all, expected);
    EXPECT_EQ(all.velocity(), expected.velocity());

    const Kinematics<2> second = KinematicsOf<2>(model);
    ExpectEqual(KinematicsAt<2>(model, q, WithDerivatives(v, a)), second);
    const auto three_vectors = KinematicsAt<2>(model, q, v, a);
    ExpectEqual(three_vectors, second);
    EXPECT_EQ(three_vectors.velocity(), WithDerivatives(v, a));
    // The arguments can also be formulas
    ExpectEqual(KinematicsAt<2>(model, q, 2.0 * v, a - v),
                KinematicsAt<2>(model, q, WithDerivatives(2.0 * v, a - v)));

    const auto first = KinematicsAt<1>(model, q, v);
    ExpectEqual(first, KinematicsOf<1>(model));
    EXPECT_EQ(first.velocity(), v);
    ExpectEqual(KinematicsAt<0>(model, q), KinematicsOf<0>(model));
  }
}

// The example in the documentation of Joint::Free: a simulator gives the motion of the base along
// the axes of the world, whatever its placement is
TEST(KinematicsTest, MotionOfAFreeBaseCanBeGivenInTheWorld) {
  const RobotModel model = SomeRobot(0);  // begins with a free joint
  const Pose<double> pose = SomePose(0.0, 5);
  const Vector6<double> velocity = SomeMatrix(0.0, 6, 1, 3);
  const Vector3d linear_velocity = velocity.head<3>();
  const Vector3d angular_velocity = velocity.tail<3>();
  VectorXd q = Value(SomeMotion(model, Time<0>(kTime)));
  VectorXd v = VectorXd::Ones(model.nv());

  const Body& base = model.FindBody("0");
  const Eigen::Matrix3d to_body = pose.linear().transpose();
  q.segment<7>(base.q_index) = base.joint.ConfigurationFromPose(base.placement.inverse() * pose);
  v.segment<3>(base.v_index) = to_body * linear_velocity;
  v.segment<3>(base.v_index + 3) = to_body * angular_velocity;

  const Pose<Number<1>> actual = KinematicsAt<1>(model, q, v).PoseOf(base.id);
  EXPECT_TRUE(IsNear(Value(actual).matrix(), pose.matrix(), 1e-14));
  EXPECT_TRUE(IsNear(Value(Velocity(actual)), velocity, 1e-14));
}

TEST(KinematicsTest, MotionMayKnowMoreDerivativesThanNeeded) {
  const RobotModel model = SomeRobot(0);
  const Kinematics<1> expected = KinematicsOf<1>(model);
  const VectorXd& q = expected.configuration();
  ExpectEqual(KinematicsAt<1>(model, SomeMotion(model, Time<3>(kTime))), expected);
  ExpectEqual(KinematicsAt<1>(model, q, KinematicsOf<3>(model).velocity()), expected);
  ExpectEqual(KinematicsAt<1>(model, Constant(q)),
              KinematicsAt<1>(model, q, VectorXd::Zero(model.nv())));
}

// For example, the velocity can be the difference between two configurations
TEST(KinematicsTest, MotionMayDependOnThePreviousOne) {
  const RobotModel model = SomeRobot(0);
  const VectorXd next = model.NeutralConfiguration();
  Kinematics<1> kinematics = KinematicsOf<1>(model);
  const VectorXd velocity = (next - kinematics.configuration()).head(model.nv()) / 0.01;
  kinematics.Update(next, (next - kinematics.configuration()).head(model.nv()) / 0.01);
  EXPECT_EQ(kinematics.configuration(), next);
  EXPECT_EQ(kinematics.velocity(), velocity);

  Kinematics<2> second = KinematicsOf<2>(model);
  const VectorXd half = Value(second.velocity()) / 2.0;
  second.Update(second.configuration(), Value(second.velocity()) / 2.0, half);
  EXPECT_EQ(Value(second.velocity()), half);
  EXPECT_EQ(Derivative<1>(second.velocity()), half);
}

TEST(KinematicsTest, StartsAtRestInTheNeutralConfiguration) {
  const RobotModel model = SomeRobot(2);
  const Kinematics<2> kinematics(model);
  EXPECT_EQ(kinematics.configuration(), model.NeutralConfiguration());
  EXPECT_TRUE(kinematics.velocity().isZero(0.0));
  ExpectEqual(kinematics, KinematicsAt<2>(model, Constant(model.NeutralConfiguration())));
}

TEST(KinematicsTest, ReturnsAConfigurationWithUnitQuaternions) {
  const RobotModel model = SomeRobot(0);
  const VectorX<1> motion = SomeMotion(model, Time<1>(kTime));
  const VectorXd q = Value(motion);
  EXPECT_GT((Normalized(model, q) - q).norm(), 1.0);
  EXPECT_TRUE(IsNear(KinematicsAt<1>(model, motion).configuration(), Normalized(model, q), 1e-14));
}

TEST(KinematicsTest, NothingChangesIfTheMotionIsImpossible) {
  const RobotModel model = SomeRobot(0);
  Kinematics<1> kinematics = KinematicsOf<1>(model);
  const Kinematics<1> before = kinematics;
  const VectorXd q = VectorXd::Ones(model.nq());
  const VectorXd v = VectorXd::Ones(model.nv());
  const VectorXd zeros = VectorXd::Zero(model.nq());  // these are no quaternions
  EXPECT_THROW(kinematics.Update(q, VectorXd::Ones(model.nv() + 1)), std::invalid_argument);
  EXPECT_THROW(kinematics.Update(VectorXd::Ones(model.nq() + 1), v), std::invalid_argument);
  EXPECT_THROW(kinematics.Update(Constant(v)), std::invalid_argument);
  EXPECT_THROW(kinematics.Update(Constant(zeros)), std::invalid_argument);
  EXPECT_THROW(kinematics.Update(zeros, v), std::invalid_argument);
  EXPECT_EQ(kinematics.configuration(), before.configuration());
  EXPECT_EQ(kinematics.velocity(), before.velocity());
  ExpectEqual(kinematics, before);

  ExpectMessage("Kinematics: the configuration has size " + std::to_string(model.nv()) +
                    " instead of " + std::to_string(model.nq()),
                [&] { kinematics.Update(v, v); });
  Kinematics<2> second(model);
  EXPECT_THROW(second.Update(q, v, q), std::invalid_argument);
  EXPECT_THROW(second.Update(q, q, v), std::invalid_argument);
  EXPECT_THROW(second.Update(v, v, v), std::invalid_argument);
}

TEST(KinematicsTest, NumbersHaveToBeFinite) {
  const RobotModel model = SomeRobot(1);
  const VectorX<2> motion = SomeMotion(model, Time<2>(kTime));
  const VectorXd q = Value(motion);
  const VectorXd v = VectorXd::Ones(model.nv());
  Kinematics<2> kinematics = KinematicsOf<2>(model);
  const Kinematics<2> before = kinematics;
  for (const double x :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    // Every entry counts, whether it belongs to a quaternion or not
    for (int i = 0; i < model.nq(); ++i) {
      VectorXd wrong = q;
      wrong[i] = x;
      ExpectMessage("Kinematics: the configuration contains a number that is infinite or NaN",
                    [&] { kinematics.Update(wrong, v, v); });
      VectorX<2> changes_wrongly = motion;
      changes_wrongly[i].set_coefficient(2, x);
      ExpectMessage("the velocity or one of its derivatives contains a number that is infinite",
                    [&] { kinematics.Update(changes_wrongly); });
    }
    for (int i = 0; i < model.nv(); ++i) {
      VectorXd wrong = v;
      wrong[i] = x;
      ExpectMessage("the velocity or one of its derivatives",
                    [&] { kinematics.Update(q, wrong, v); });
      ExpectMessage("the velocity or one of its derivatives",
                    [&] { kinematics.Update(q, v, wrong); });
    }
  }
  EXPECT_EQ(kinematics.configuration(), before.configuration());
  EXPECT_EQ(kinematics.velocity(), before.velocity());
  ExpectEqual(kinematics, before);
}

TEST(KinematicsTest, FramesHaveToBelongToTheRobot) {
  const RobotModel model = SomeRobot(0);
  const Frame& own = model.FindFrame("tool");
  const Kinematics<0> kinematics(model);
  const RobotModel merged = MergeFixedJoints(model);
  for (const RobotModel& other : {SomeRobot(0), merged, Reroot(model, own.body)}) {
    const Frame& tool = other.FindFrame("tool");
    EXPECT_THROW((void)kinematics.PoseOf(tool), std::invalid_argument);
    EXPECT_THROW((void)kinematics.PoseOf(own, tool), std::invalid_argument);
  }
  // The world is the same in all of them
  const Frame corner(BodyId::kWorld, SomePose(0.0));
  EXPECT_EQ(kinematics.PoseOf(corner).matrix(), corner.offset.matrix());
}

TEST(FrameTest, IsARigidTransformation) {
  const BodyId body = SomeRobot(0).FindBody("0").id;
  Pose<double> mirrored = SomePose(0.0);
  mirrored.linear().col(0) *= -1.0;
  Pose<double> scaled = SomePose(0.0);
  scaled.linear() *= 1.01;
  for (const Pose<double>& pose : {mirrored, scaled}) {
    ExpectMessage("Frame: the pose is no rigid transformation", [&] { (void)Frame(body, pose); });
  }
}

TEST(KinematicsTest, RobotsWithoutDegreesOfFreedom) {
  const Pose<double> placement = SomePose(0.0);
  const RobotModel fixed =
      RobotBuilder("fixed").AddLink({.name = "body", .placement = placement}).Build();
  Kinematics<1> kinematics(fixed);
  kinematics.Update(VectorXd(0), VectorXd(0));
  const FrameMotion<1> motion = MotionOf(kinematics, fixed.FindBody("body").id);
  EXPECT_TRUE(IsNear(Value(motion.pose).matrix(), placement.matrix(), 1e-14));
  EXPECT_TRUE(Velocity(motion.pose).isZero(0.0));
  EXPECT_EQ(motion.jacobian.cols(), 0);

  const Kinematics<1> nothing{RobotModel()};
  EXPECT_EQ(Value(nothing.PoseOf(BodyId::kWorld)).matrix(), Pose<double>::Identity().matrix());
}

}  // namespace
}  // namespace axode

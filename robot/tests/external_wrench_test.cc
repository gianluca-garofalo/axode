#include "sample_robots.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/mechanics/types.h>
#include <axode/robot/external_wrench.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <stdexcept>

namespace axode {
namespace {

using Eigen::VectorXd;
using overdot::Constant;
using overdot::Number;
using overdot::Time;
using overdot::Truncate;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

/// The generalized forces of nothing but the wrench.
template <int kOrder, int kMore, typename Derived>
VectorWith<kOrder> TorquesOf(const Kinematics<kMore>& kinematics, const Frame& frame,
                             const Eigen::MatrixBase<Derived>& wrench) {
  VectorWith<kOrder> torques = VectorWith<kOrder>::Zero(kinematics.model().nv());
  AddExternalWrench(kinematics, frame, wrench, torques);
  return torques;
}

template <int kOrder>
void ExpectTheTransposedJacobianTimesTheWrench() {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const Kinematics<kOrder> kinematics = KinematicsOf<kOrder>(model);
    const Frame& frame = model.FindFrame("tool");
    const Vector6<Number<kOrder>> wrench = SomeMatrix(Time<kOrder>(kTime), 6, 1, seed);
    const VectorX<kOrder> jacobian_times_wrench =
        MotionOf(kinematics, frame).jacobian.transpose().template cast<Number<kOrder>>() * wrench;
    const auto torques = TorquesOf<kOrder>(kinematics, frame, wrench);
    ExpectEqualDerivatives(torques, jacobian_times_wrench);

    // Without derivatives, everything can be plain
    const VectorXd plain = TorquesOf<0>(kinematics, frame, Vector6<double>(Value(wrench)));
    EXPECT_TRUE(IsNear(plain, Value(jacobian_times_wrench), 1e-12 * (1.0 + plain.norm())));
  }
}

TEST(ExternalWrenchTest, TorquesAreTheTransposedJacobianTimesTheWrench) {
  ExpectTheTransposedJacobianTimesTheWrench<1>();
  ExpectTheTransposedJacobianTimesTheWrench<2>();
  ExpectTheTransposedJacobianTimesTheWrench<3>();
  ExpectTheTransposedJacobianTimesTheWrench<4>();
}

TEST(ExternalWrenchTest, IsAddedToTheOtherTorques) {
  for (const int seed : {0, kFirstRobotWithFollowers}) {
    const RobotModel model = SomeRobot(seed);
    const Kinematics<1> kinematics = KinematicsOf<1>(model);
    const Frame& frame = model.FindFrame("tool");
    const VectorX<1> others = SomeMatrix(Time<1>(kTime), model.nv(), 1, 3);
    const Vector6<Number<1>> wrench = SomeMatrix(Time<1>(kTime), 6, 1);
    VectorX<1> torques = others;
    AddExternalWrench(kinematics, frame, wrench, torques);
    AddExternalWrench(kinematics, BodyId::kWorld, wrench, torques);  // does not move the robot
    ExpectEqualDerivatives(torques, (others + TorquesOf<1>(kinematics, frame, wrench)).eval());

    VectorXd state = VectorXd::Ones(model.nv() + 2);  // the torques can be a part of a vector
    AddExternalWrench(kinematics, frame, wrench, state.tail(model.nv()));
    EXPECT_EQ(state.head(2), VectorXd::Ones(2));
    const VectorXd added = state.tail(model.nv()).array() - 1.0;
    EXPECT_TRUE(IsNear(added, TorquesOf<0>(kinematics, frame, wrench), 1e-12));
  }
}

// With two different points of the links, the forces of a contact did not fit to the motion:
// https://stackoverflow.com/questions/61763496
TEST(ExternalWrenchTest, JacobianBetweenTwoLinksContainsBothWrenches) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const Kinematics<1> kinematics = KinematicsOf<1>(model);
    const Frame& frame = model.FindFrame("tool");
    const Frame reference(model.FindBody("3").id, SomePose(0.0));
    const FrameMotion<1> motion = MotionOf(kinematics, frame, reference);
    const Vector6<double> wrench = SomeMatrix(0.0, 6, 1, seed);  // along the axes of the reference
    const VectorXd both = Value(motion.jacobian).transpose() * wrench;

    const Frame same_point(reference.body, reference.offset * Value(motion.pose));
    Pose<double> axes = Pose<double>::Identity();
    axes.linear() = Value(kinematics.PoseOf(reference)).linear();
    const Vector6<double> in_world = MapWrench(axes, wrench);
    const VectorXd expected =
        TorquesOf<0>(kinematics, frame, in_world) - TorquesOf<0>(kinematics, same_point, in_world);
    EXPECT_TRUE(IsNear(both, expected, 1e-12 * (1.0 + in_world.norm())));
  }
}

TEST(ExternalWrenchTest, ArgumentsMayKnowMoreDerivativesThanNeeded) {
  const RobotModel model = SomeRobot(0);
  const Frame& frame = model.FindFrame("tool");
  const Kinematics<3> kinematics = KinematicsOf<3>(model);
  const Vector6<Number<2>> wrench = SomeMatrix(Time<2>(kTime), 6, 1);
  const VectorX<2> torques = TorquesOf<2>(kinematics, frame, wrench);
  ExpectEqualDerivatives(TorquesOf<1>(kinematics, frame, wrench), Truncate<1>(torques));
  ExpectEqualDerivatives(TorquesOf<0>(kinematics, frame, wrench), Truncate<0>(torques));

  const Vector6<double> fixed = Value(wrench);
  const VectorX<3> expected = MotionOf(kinematics, frame).jacobian.transpose() * Constant(fixed);
  ExpectEqualDerivatives(TorquesOf<3>(kinematics, frame, Constant(fixed)), expected);
}

TEST(ExternalWrenchTest, ArgumentsThatDoNotBelongToTheModelAreRejected) {
  const RobotModel model = SomeRobot(0);
  const Kinematics<1> kinematics(model);
  const RobotModel other = SomeRobot(0);
  const Vector6<double> wrench = Vector6<double>::Ones();
  VectorXd torques = VectorXd::Zero(model.nv());
  ExpectMessage("this body or frame does not belong to the robot",
                [&] { AddExternalWrench(kinematics, other.FindFrame("tool"), wrench, torques); });
  EXPECT_THROW(AddExternalWrench(kinematics, model.FindFrame("tool"), wrench, torques.head(2)),
               std::invalid_argument);
  EXPECT_TRUE(torques.isZero(0.0));
}

TEST(ExternalWrenchTest, RobotsFarAwayFromTheOriginOfTheWorld) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const Vector6<double> wrench = SomeMatrix(0.0, 6, 1, seed);
    const VectorX<1> q = SomeMotion(model, Time<1>(kTime));
    const auto torques_of = [&](const RobotModel& robot) {
      return TorquesOf<1>(KinematicsAt<1>(robot, q), robot.Leaves().back(), Constant(wrench));
    };
    ExpectEqualDerivatives(torques_of(MoveFarAway(model)), torques_of(model), 1e-8);
  }
}

}  // namespace
}  // namespace axode

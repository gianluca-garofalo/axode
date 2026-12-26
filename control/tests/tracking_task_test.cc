#include "control/tests/sample_frame.h"
#include "mechanics/tests/sample_system.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/tracking_task.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/pose_error.h>
#include <axode/spatial/types.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/transform.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <limits>
#include <vector>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::MatrixX;
using overdot::Number;
using overdot::Time;
using overdot::Truncate;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

constexpr Index kSize = 7;
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

/// A desired pose that moves on its own.
template <int kOrder>
Pose<Number<kOrder>> DesiredPose() {
  return SomePose(Time<kOrder>(kTime), 6);
}

/// The velocity of the task relative to its reference, `J v - r`.
template <int kOrder>
VectorWith<kOrder> RelativeVelocity(const TrackingTask<kOrder>& task, const VectorWith<kOrder>& v) {
  return task.jacobian() * v - task.reference_velocity();
}

template <int kOrder>
void ExpectEqualTasks(const TrackingTask<kOrder>& a, const TrackingTask<kOrder>& b,
                      double tolerance = 1e-12) {
  ExpectEqualDerivatives(a.error(), b.error(), tolerance);
  ExpectEqualDerivatives(a.jacobian(), b.jacobian(), tolerance);
  ExpectEqualDerivatives(a.reference_velocity(), b.reference_velocity(), tolerance);
}

TEST(TrackingTaskTest, HasNoRowsAtFirst) {
  const TrackingTask<2> task(6, kSize);
  EXPECT_EQ(task.rows(), 0);
  EXPECT_EQ(task.nv(), kSize);
  EXPECT_EQ(task.error().size(), 0);
  EXPECT_EQ(task.jacobian().rows(), 0);
  EXPECT_EQ(task.jacobian().cols(), kSize);
  EXPECT_EQ(task.reference_velocity().size(), 0);
}

TEST(TrackingTaskTest, AppendsRowsOfZerosThatCanBeFilledIn) {
  TrackingTask<1> task(3, kSize);
  for (int i = 0; i < 2; ++i) {  // also in the second cycle
    task.Clear();
    TrackingRows<1> first = task.Append(1);
    EXPECT_EQ(first.error, VectorX<1>(VectorX<1>::Zero(1)));
    EXPECT_EQ(first.jacobian, MatrixX<1>(MatrixX<1>::Zero(1, kSize)));
    EXPECT_EQ(first.reference_velocity, VectorX<1>(VectorX<1>::Zero(1)));
    first.error[0] = 3.0;
    first.jacobian(0, 2) = 4.0;
    first.reference_velocity[0] = 5.0;
    TrackingRows<1> others = task.Append(2);
    others.error[1] = 6.0;
    others.jacobian(1, 0) = 7.0;
    others.reference_velocity[1] = 8.0;
    ASSERT_EQ(task.rows(), 3);
    EXPECT_EQ(Value(task.error()), Eigen::Vector3d(3.0, 0.0, 6.0));
    EXPECT_EQ(Value(task.jacobian()).col(2), Eigen::Vector3d(4.0, 0.0, 0.0));
    EXPECT_EQ(Value(task.jacobian()).col(0), Eigen::Vector3d(0.0, 0.0, 7.0));
    EXPECT_EQ(Value(task.reference_velocity()), Eigen::Vector3d(5.0, 0.0, 8.0));
  }
}

TEST(TrackingTaskTest, RejectsMoreRowsThanItHasRoomFor) {
  const MovingFrame<1> frame = SomeFrame<1>(kSize, 1);
  TrackingTask<1> task(8, kSize);
  TrackPose(frame, DesiredPose<2>(), task);
  ExpectMessage("there is no room for more rows; has Clear() been called?",
                [&] { TrackPose(frame, DesiredPose<2>(), task); });
  EXPECT_EQ(task.rows(), 6);
  TrackDirection(frame, Eigen::Vector3d::UnitX(), overdot::Constant(Eigen::Vector3d::UnitY()),
                 task);
  EXPECT_EQ(task.rows(), 8);
  ExpectMessage("TrackingTask", [&] { (void)task.Append(1); });
  ExpectMessage("TrackingTask", [&] { (void)task.Append(-1); });
  EXPECT_EQ(task.Append(0).error.size(), 0);
}

TEST(TrackingTaskTest, HasOnePartBelowTheOther) {
  const MovingFrame<2> hand = SomeFrame<2>(kSize, 1);
  const MovingFrame<2> elbow = SomeFrame<2>(kSize, 2);
  const Eigen::Vector3<Number<3>> position = DesiredPose<3>().translation();
  TrackingTask<2> pose(6, kSize);
  TrackPose(hand, DesiredPose<3>(), pose);
  TrackingTask<2> point(3, kSize);
  TrackPoint(elbow, position, point);
  TrackingTask<2> both(9, kSize);
  TrackPose(hand, DesiredPose<3>(), both);
  TrackPoint(elbow, position, both);
  ASSERT_EQ(both.rows(), 9);
  ExpectEqualDerivatives(both.error().head(6).eval(), pose.error());
  ExpectEqualDerivatives(both.jacobian().topRows(6).eval(), pose.jacobian());
  ExpectEqualDerivatives(both.reference_velocity().head(6).eval(), pose.reference_velocity());
  ExpectEqualDerivatives(both.error().tail(3).eval(), point.error());
  ExpectEqualDerivatives(both.jacobian().bottomRows(3).eval(), point.jacobian());
  ExpectEqualDerivatives(both.reference_velocity().tail(3).eval(), point.reference_velocity());
}

TEST(TrackingTaskTest, PointChangesWithTheRelativeVelocity) {
  const Eigen::Vector3<Number<3>> position = DesiredPose<3>().translation();
  TrackingTask<2> task(3, kSize);
  TrackPoint(SomeFrame<2>(kSize, 1), position, task);
  ExpectEqualDerivatives(Truncate<1>(RelativeVelocity(task, SomeVelocity<2>(kSize))),
                         Dt(task.error()), 1e-11);
  ExpectEqualDerivatives((task.error() + Truncate<2>(position)).eval(),
                         SomeFrame<2>(kSize, 1).pose.translation().eval());
}

// The position and the rotation may have different stiffnesses
TEST(TrackingTaskTest, ErrorOfAPoseIsTheGradientOfAnEnergy) {
  constexpr double kPositionStiffness = 3.0;
  constexpr double kRotationStiffness = 0.7;
  const MovingFrame<3> frame = SomeFrame<3>(kSize, 1);
  const Pose<Number<3>> deviation = DesiredPose<3>().inverse() * frame.pose;
  // ½ |p|² and 4 (1 - cos(θ/2)) for the angle θ
  const Number<3> position_energy = 0.5 * deviation.translation().squaredNorm();
  const Number<3> rotation_energy = 4.0 - 2.0 * sqrt(1.0 + deviation.linear().trace());
  TrackingTask<2> task(6, kSize);
  TrackPose(frame, DesiredPose<3>(), task);
  const VectorX<2> error = task.error();
  const VectorX<2> velocity = RelativeVelocity(task, SomeVelocity<2>(kSize));
  ExpectEqualDerivatives(
      kPositionStiffness * error.head(3).dot(velocity.head(3)) +
          kRotationStiffness * error.tail(3).dot(velocity.tail(3)),
      Dt(kPositionStiffness * position_energy + kRotationStiffness * rotation_energy), 1e-11);
}

TEST(TrackingTaskTest, ErrorOfAPoseIsConstantForTheReferenceVelocity) {
  const Pose<Number<4>> desired = DesiredPose<4>();
  const Pose<Number<4>> pose = Compose(desired, overdot::Constant(SomePose(0.0, 3)));
  const VectorX<3> twist = BodyTwist(pose);
  // A free body, whose velocity is its body twist
  MovingFrame<3> body{pose.cast<Number<3>>(), Matrix6X<Number<3>>::Zero(6, 6)};
  body.jacobian.topLeftCorner<3, 3>() = body.pose.linear();
  body.jacobian.bottomRightCorner<3, 3>() = body.pose.linear();
  TrackingTask<3> task(6, 6);
  TrackPose(body, desired, task);
  ExpectEqualDerivatives(task.jacobian(), MatrixX<3>(MatrixX<3>::Identity(6, 6)));
  ExpectEqualDerivatives(task.reference_velocity(), twist, 1e-11);
  ExpectEqualDerivatives(Dt(task.error()), VectorX<2>(VectorX<2>::Zero(6)), 1e-11);
}

TEST(TrackingTaskTest, OrientationIsPartOfAPose) {
  const MovingFrame<3> frame = SomeFrame<3>(kSize, 1);
  TrackingTask<3> pose(6, kSize);
  TrackPose(frame, DesiredPose<4>(), pose);
  TrackingTask<3> orientation(3, kSize);
  TrackOrientation(frame, DesiredPose<4>().linear(), orientation);
  ASSERT_EQ(orientation.rows(), 3);
  ExpectEqualDerivatives(orientation.error(), pose.error().tail(3).eval());
  ExpectEqualDerivatives(orientation.jacobian(), pose.jacobian().bottomRows(3).eval());
  ExpectEqualDerivatives(orientation.reference_velocity(),
                         pose.reference_velocity().tail(3).eval());
}

/// A direction that turns and changes its length.
template <int kOrder>
Eigen::Vector3<Number<kOrder>> DesiredDirection() {
  return SomeMatrix(Time<kOrder>(kTime), 3, 1, 9);
}

const Eigen::Vector3d kAxis(0.3, -1.2, 0.5);

TEST(TrackingTaskTest, ErrorOfADirectionIsTheGradientOfAnEnergy) {
  const MovingFrame<3> frame = SomeFrame<3>(kSize, 1);
  const Eigen::Vector3<Number<3>> desired = DesiredDirection<3>();
  const Number<3> cosine = desired.dot(frame.pose.linear() * overdot::Constant(kAxis)) /
                           (sqrt(desired.squaredNorm()) * kAxis.norm());
  // 4 (1 - cos(θ/2)), whose gradient has the length 2 sin(θ/2)
  const Number<3> energy = 4.0 - 4.0 * sqrt(0.5 * (1.0 + cosine));
  TrackingTask<2> task(2, kSize);
  TrackDirection(frame, kAxis, desired, task);
  ASSERT_EQ(task.rows(), 2);
  const VectorX<2> velocity = RelativeVelocity(task, SomeVelocity<2>(kSize));
  ExpectEqualDerivatives(task.error().dot(velocity), Dt(energy), 1e-11);
  ExpectEqualDerivatives(task.error().squaredNorm(), Truncate<2>(2.0 * (1.0 - cosine)), 1e-11);
}

TEST(TrackingTaskTest, DirectionDoesNotDependOnTheRotationAboutIt) {
  MovingFrame<1> frame(kSize);
  frame.pose = SomePose(Time<1>(kTime), 1);
  const Pose<Number<2>> pose = SomePose(Time<2>(kTime), 1);
  const Eigen::Vector3<Number<2>> axis = pose.linear() * overdot::Constant(kAxis);
  TrackingTask<1> direction(2, kSize);
  TrackDirection(frame, kAxis, axis, direction);
  ExpectEqualDerivatives(direction.error(), VectorX<1>(VectorX<1>::Zero(2)));
  // In contrast to an orientation, for every other rotation about the axis
  for (const double angle : {0.5, 2.0, 3.1, -2.5}) {
    const Eigen::Matrix3d turned =
        Value(frame.pose).linear() * Eigen::AngleAxisd(angle, kAxis.normalized());
    TrackingTask<1> orientation(3, kSize);
    TrackOrientation(frame, overdot::Constant(turned), orientation);
    EXPECT_GT(Value(orientation.error()).norm(), 0.1);
    MovingFrame<1> turned_frame = frame;
    turned_frame.pose.linear() = overdot::Constant(turned).cast<Number<1>>();
    direction.Clear();
    TrackDirection(turned_frame, kAxis, axis, direction);
    EXPECT_TRUE(IsNear(Value(direction.error()), VectorXd::Zero(2), 1e-14));
  }
}

// All ways are the same then, but there has to be one
TEST(TrackingTaskTest, ErrorOfADirectionIsLargestForTheOppositeOne) {
  const Pose<double> pose = SomePose(0.0, 1);
  MovingFrame<2> frame(kSize);
  frame.pose = overdot::Constant(pose).cast<Number<2>>();
  const Eigen::Vector3d opposite = -(pose.linear() * kAxis);
  TrackingTask<2> task(4, kSize);
  TrackDirection(frame, kAxis, overdot::Constant(opposite), task);
  EXPECT_NEAR(Value(task.error()).norm(), 2.0, 1e-14);
  EXPECT_TRUE(task.error().allFinite());
  const Eigen::Vector3d almost = opposite + Eigen::Vector3d(1e-6, 0.0, 0.0);
  TrackDirection(frame, kAxis, overdot::Constant(almost), task);
  EXPECT_NEAR(Value(task.error()).tail(2).norm(), 2.0, 1e-12);
}

TEST(TrackingTaskTest, RejectsDirectionsWithoutLength) {
  const MovingFrame<1> frame = SomeFrame<1>(kSize, 1);
  const auto direction = overdot::Constant(kAxis);
  const auto zero = overdot::Constant(Eigen::Vector3d(0.0, 0.0, 0.0));
  const auto unknown = overdot::Constant(Eigen::Vector3d(kAxis * kNan));
  TrackingTask<1> task(6, kSize);
  ExpectMessage("TrackDirection",
                [&] { TrackDirection(frame, Eigen::Vector3d::Zero(), direction, task); });
  ExpectMessage("TrackDirection", [&] { TrackDirection(frame, kAxis, zero, task); });
  ExpectMessage("TrackDirection", [&] { TrackDirection(frame, kAxis, unknown, task); });
}

// A typical mistake is a matrix from two directions and a cross product in the wrong order
TEST(TrackingTaskTest, RejectsReflectionsAndOtherMatricesThatAreNoRotations) {
  const MovingFrame<1> frame = SomeFrame<1>(kSize, 1);
  const Pose<double> goal = SomePose(0.0, 3);
  TrackingTask<1> task(6, kSize);
  EXPECT_NO_THROW(TrackPose(frame, overdot::Constant(goal), task));
  const auto expect_rejected = [&](const Eigen::Matrix3d& rotation) {
    Pose<double> pose = goal;
    pose.linear() = rotation;
    task.Clear();
    ExpectMessage("TrackPose", [&] { TrackPose(frame, overdot::Constant(pose), task); });
    task.Clear();
    ExpectMessage("TrackOrientation",
                  [&] { TrackOrientation(frame, overdot::Constant(rotation), task); });
  };
  expect_rejected(goal.linear() * Eigen::Vector3d(1.0, 1.0, -1.0).asDiagonal());
  expect_rejected(1.01 * goal.linear());
  expect_rejected(Eigen::Matrix3d::Zero());
  expect_rejected(goal.linear() * kNan);
  Pose<double> nowhere = goal;
  nowhere.translation()[1] = kNan;
  task.Clear();
  ExpectMessage("TrackPose", [&] { TrackPose(frame, overdot::Constant(nowhere), task); });
}

// Control laws need the acceleration of the reference, which is known here without any derivative
// of the pose
TEST(TrackingTaskTest, ConstantReferencesAreAtRestForever) {
  const MovingFrame<2> frame = SomeFrame<2>(kSize, 1);
  const Pose<double> goal = SomePose(0.0, 3);
  TrackingTask<2> task(11, kSize);
  TrackPose(frame, overdot::Constant(goal), task);
  TrackPoint(frame, overdot::Constant(goal.translation()), task);
  TrackDirection(frame, kAxis, overdot::Constant(goal.translation()), task);
  EXPECT_EQ(task.reference_velocity(), VectorX<2>(VectorX<2>::Zero(11)));
  const Pose<double> deviation = goal.inverse() * Value(frame.pose);
  EXPECT_TRUE(IsNear(Value(task.error()).head(6), PoseError(deviation), 1e-14));
  EXPECT_TRUE(IsNear(Value(task.error()).segment(6, 3),
                     Value(frame.pose).translation() - goal.translation(), 1e-14));
}

TEST(TrackingTaskTest, TracksAllJoints) {
  const VectorX<3> q = SomeMatrix(Time<3>(kTime), kSize, 1, 1);
  const VectorX<3> desired = SomeMatrix(Time<3>(kTime), kSize, 1, 2);
  TrackingTask<2> task(kSize, kSize);
  TrackJoints(q - desired, Dt(desired), task);
  ExpectEqualDerivatives(task.jacobian(), MatrixX<2>(MatrixX<2>::Identity(kSize, kSize)));
  ExpectEqualDerivatives(Truncate<1>(RelativeVelocity(task, Dt(q))), Dt(task.error()));
}

TEST(TrackingTaskTest, TracksAnyPartOfAPosition) {
  const MovingFrame<2> foot = SomeFrame<2>(kSize, 1);
  const Eigen::Vector3<Number<3>> position = DesiredPose<3>().translation();
  TrackingTask<2> all(3, kSize);
  TrackPoint(foot, position, all);
  TrackingTask<2> horizontal(2, kSize);
  TrackCoordinates(foot.pose.translation().head<2>(), foot.jacobian.topRows<2>(),
                   position.head<2>(), horizontal);
  ExpectEqualDerivatives(horizontal.error(), all.error().head(2).eval());
  ExpectEqualDerivatives(horizontal.jacobian(), all.jacobian().topRows(2).eval());
  ExpectEqualDerivatives(horizontal.reference_velocity(), all.reference_velocity().head(2).eval());
}

TEST(TrackingTaskTest, KnowsWhichRowsHaveTheSameUnit) {
  const auto sizes = [](const TrackingTask<1>& task) {
    return std::vector<Index>(task.group_sizes().begin(), task.group_sizes().end());
  };
  const MovingFrame<1> frame = SomeFrame<1>(kSize, 1);
  const Pose<Number<2>> desired = DesiredPose<2>();
  TrackingTask<1> task(18, kSize);
  for (int i = 0; i < 2; ++i) {  // also in the second cycle
    task.Clear();
    EXPECT_TRUE(task.group_sizes().empty());
    TrackPose(frame, desired, task);
    TrackPoint(frame, desired.translation(), task);
    TrackDirection(frame, kAxis, DesiredDirection<2>(), task);
    (void)task.Append(0);
    TrackOrientation(frame, desired.linear(), task);
    TrackCoordinates(frame.pose.translation().head<1>(), frame.jacobian.topRows<1>(),
                     desired.translation().head<1>(), task);
    (void)task.Append(3);
    EXPECT_EQ(sizes(task), (std::vector<Index>{3, 3, 3, 2, 3, 1, 3}));
  }
  TrackingTask<1> other(18, kSize);
  ChangeVelocity(task, MatrixX<2>(MatrixX<2>::Identity(kSize, kSize)), other);
  EXPECT_EQ(sizes(other), sizes(task));
}

TEST(TrackingTaskTest, DoesNotDependOnTheChoiceOfTheVelocity) {
  TrackingTask<2> task(6, kSize);
  TrackPose(SomeFrame<2>(kSize, 1), DesiredPose<3>(), task);
  const MatrixX<3> transformation = SomeMatrix(Time<3>(kTime), kSize, 4, 7);
  const VectorX<2> w = SomeMatrix(Time<2>(kTime), 4, 1, 8);
  TrackingTask<2> other(6, 4);
  ChangeVelocity(task, transformation, other);
  ExpectEqualDerivatives(other.error(), task.error());
  ExpectEqualDerivatives(RelativeVelocity(other, w),
                         RelativeVelocity(task, VectorX<2>(Truncate<2>(transformation) * w)));
}

/// Everything that a task can consist of, for arguments that know `kMore` derivatives.
template <int kOrder, int kMore>
TrackingTask<kOrder> LongTask() {
  const MovingFrame<kMore> frame = SomeFrame<kMore>(kSize, 1);
  const Pose<Number<kMore + 1>> desired = DesiredPose<kMore + 1>();
  const VectorX<kMore + 1> joints = SomeMatrix(Time<kMore + 1>(kTime), kSize, 1, 2);
  TrackingTask<kMore> pose(6, kSize);
  TrackPose(frame, desired, pose);
  TrackingTask<kOrder> task(27, kSize);
  TrackPose(frame, desired, task);
  TrackPoint(frame, desired.translation(), task);
  TrackOrientation(frame, desired.linear(), task);
  TrackDirection(frame, kAxis, desired.translation(), task);
  TrackJoints(joints, Dt(joints), task);
  const MatrixX<kMore> transformation = SomeMatrix(Time<kMore>(kTime), kSize, kSize, 7);
  ChangeVelocity(pose, transformation, task);
  return task;
}

template <int kOrder>
void ExpectTheFirstDerivatives() {
  const TrackingTask<4> expected = LongTask<4, 4>();
  const TrackingTask<kOrder> task = LongTask<kOrder, kOrder>();
  ASSERT_EQ(task.rows(), 27);
  ExpectEqualDerivatives(task.error(), First<kOrder>(expected.error()), 1e-11);
  ExpectEqualDerivatives(task.jacobian(), First<kOrder>(expected.jacobian()), 1e-11);
  ExpectEqualDerivatives(task.reference_velocity(), First<kOrder>(expected.reference_velocity()),
                         1e-11);
  ExpectEqualTasks(LongTask<kOrder, kOrder + 1>(), task, 1e-11);
}

TEST(TrackingTaskTest, KnowsAsManyDerivativesAsNeeded) {
  ExpectTheFirstDerivatives<0>();
  ExpectTheFirstDerivatives<1>();
  ExpectTheFirstDerivatives<2>();
  ExpectTheFirstDerivatives<3>();
}

TEST(TrackingTaskTest, RejectsWrongSizes) {
  const VectorX<2> x = VectorX<2>::Zero(3);
  const VectorX<2> longer = VectorX<2>::Zero(4);
  const MatrixX<2> j = MatrixX<2>::Zero(3, kSize);
  TrackingTask<1> task(12, kSize);
  ExpectMessage("TrackCoordinates: the vector of desired values has size 4 instead of 3",
                [&] { TrackCoordinates(x, j, longer, task); });
  ExpectMessage("TrackCoordinates: the Jacobian has size 3 x 7 instead of 4 x 7",
                [&] { TrackCoordinates(longer, j, longer, task); });
  ExpectMessage("TrackJoints: the error", [&] { TrackJoints(x, x, task); });
  ExpectMessage("TrackJoints: the reference velocity",
                [&] { TrackJoints(VectorX<2>(VectorX<2>::Zero(kSize)), longer, task); });
  const MovingFrame<1> other_system(kSize - 1);
  ExpectMessage("TrackPose: the Jacobian of the frame has size 6 x 6 instead of 6 x 7",
                [&] { TrackPose(other_system, DesiredPose<2>(), task); });
  ExpectMessage("the Jacobian",
                [&] { TrackPoint(other_system, DesiredPose<2>().translation(), task); });
  ExpectMessage("TrackOrientation: the Jacobian of the frame",
                [&] { TrackOrientation(other_system, DesiredPose<2>().linear(), task); });
  ExpectMessage("TrackDirection: the Jacobian of the frame",
                [&] { TrackDirection(other_system, kAxis, DesiredDirection<2>(), task); });
  ExpectMessage("ChangeVelocity: the transformation has size 3 x 7 instead of 7 x 7",
                [&] { ChangeVelocity(TrackingTask<1>(3, kSize), j, task); });
  EXPECT_EQ(task.rows(), 0);
}

}  // namespace
}  // namespace axode

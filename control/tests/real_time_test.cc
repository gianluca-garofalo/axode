// All memory is allocated by constructors. Nothing that belongs into a control loop allocates any,
// not even in the first cycle.
#include "control/tests/sample_frame.h"
#include "mechanics/tests/sample_system.h"
#include "test_support/count_allocations.h"
#include "test_support/samples.h"

#include <axode/control/adaptive_feedback.h>
#include <axode/control/capsule.h>
#include <axode/control/collision_avoidance.h>
#include <axode/control/contact.h>
#include <axode/control/damping_design.h>
#include <axode/control/elastic_joints.h>
#include <axode/control/energy_control.h>
#include <axode/control/linear_constraints.h>
#include <axode/control/motion_limits.h>
#include <axode/control/potential.h>
#include <axode/control/quadratic_cost.h>
#include <axode/control/rolling.h>
#include <axode/control/steered_wheels.h>
#include <axode/control/tracking_control.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/views.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <string>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::MatrixX;
using overdot::Time;
using overdot::VectorX;
using test_support::CountAllocations;
using test_support::SomeMatrix;
using test_support::SomePose;

/// The parameter is the number of velocities. Eigen uses other algorithms for large matrices.
class RealTimeTest : public testing::TestWithParam<Index> {
 protected:
  void SetUp() override {
    if (!test_support::kCanCountAllocations) GTEST_SKIP() << "allocations cannot be counted here";
  }

  /// Tasks with `kOrder` time derivatives.
  template <int kOrder>
  void ExpectNoAllocationsOfTasks() const {
    const MovingFrame<kOrder> frame = SomeFrame<kOrder>(size_, 1);
    const Pose<overdot::Number<kOrder + 1>> desired = SomePose(Time<kOrder + 1>(kTime), 6);
    const Pose<double> goal = SomePose(0.0, 3);
    const VectorX<kOrder + 1> joints = SomeMatrix(Time<kOrder + 1>(kTime), size_, 1, 2);
    const MatrixX<kOrder + 1> transformation = SomeMatrix(Time<kOrder + 1>(kTime), size_, size_, 7);
    TrackingTask<kOrder> task(24 + size_, size_);
    TrackingTask<kOrder> other_task(24 + size_, size_);
    EXPECT_EQ(CountAllocations([&] {
                task.Clear();
                TrackPose(frame, desired, task);
                TrackPose(frame, overdot::Constant(goal), task);
                TrackPoint(frame, desired.translation(), task);
                TrackPoint(frame, overdot::Constant(goal.translation()), task);
                TrackOrientation(frame, desired.linear(), task);
                TrackDirection(frame, Eigen::Vector3d::UnitX(), desired.translation(), task);
                TrackJoints(joints, joints, task);
                ChangeVelocity(task, transformation, other_task);
              }),
              0);
  }

  /// Control laws with `kOrder` time derivatives.
  template <int kOrder>
  void ExpectNoAllocationsOfControl() const {
    const EquationOfMotion<kOrder> equation = SomeEquation<kOrder>(size_);
    const VectorWith<kOrder> v = SomeVelocity<kOrder>(size_);
    TrackingTask<kOrder + 1> task(6, size_);
    TrackPose(SomeFrame<kOrder + 1>(size_, 1), overdot::Constant(SomePose(0.0, 3)), task);
    TaskDynamics<kOrder> dynamics(6, size_);
    Check(dynamics.Update(equation, task.jacobian()));
    const Vector6<double> gains = Vector6<double>::Constant(50.0);
    const MatrixXd inertia = MatrixXd::Identity(6, 6);
    DampingDesign damping(6);
    PdPlus<kOrder> pd_plus(6, size_);
    FeedbackLinearization<kOrder> linearization(6, size_);
    // A task that determines the whole motion
    TrackingTask<kOrder + 1> joint_task(size_, size_);
    const VectorX<kOrder + 1> joints = SomeMatrix(Time<kOrder + 1>(kTime), size_, 1, 2);
    TrackJoints(joints, joints, joint_task);
    TaskDynamics<kOrder> joint_dynamics(size_, size_);
    joint_dynamics.Update(equation);
    const VectorXd joint_gains = VectorXd::Constant(size_, 50.0);
    const MatrixXd joint_inertia = MatrixXd::Identity(size_, size_);
    PdPlus<kOrder> joint_pd_plus(size_, size_);
    FeedbackLinearization<kOrder> joint_linearization(size_, size_);
    EXPECT_EQ(CountAllocations([&] {
                damping.Update(dynamics.inertia(), gains.asDiagonal(), 0.7);
                pd_plus.Update(dynamics, task, v, gains.asDiagonal(), damping.matrix(), v);
                linearization.Update(dynamics, task, v, inertia, inertia, inertia, v);
                joint_pd_plus.Update(joint_dynamics, joint_task, v, joint_gains.asDiagonal(),
                                     joint_gains.asDiagonal());
                joint_linearization.Update(joint_dynamics, joint_task, v, joint_inertia,
                                           joint_inertia, joint_inertia);
              }),
              0);
  }

  /// Control laws for a task at rest with `kOrder` time derivatives.
  template <int kOrder>
  void ExpectNoAllocationsOfEnergyControl() const {
    const EquationOfMotion<kOrder> equation = SomeEquation<kOrder>(size_);
    const VectorWith<kOrder> v = SomeVelocity<kOrder>(size_);
    TrackingTask<kOrder + 1> task(6, size_);
    TrackPose(SomeFrame<kOrder + 1>(size_, 1), overdot::Constant(SomePose(0.0, 3)), task);
    TaskDynamics<kOrder> dynamics(6, size_);
    Check(dynamics.Update(equation, task.jacobian()));
    const Vector6<double> gains = Vector6<double>::Constant(50.0);
    const MatrixXd stiffness = gains.asDiagonal();
    const VectorWith<kOrder> joints = First<kOrder>(SomeMatrix(Time<kOrder>(kTime), size_, 1, 2));
    const MatrixWith<kOrder> identity = MatrixWith<kOrder>::Identity(size_, size_);
    const VectorXd joint_gains = VectorXd::Constant(size_, 50.0);
    Potential<kOrder> potential(size_);
    TaskRegulation<kOrder> regulation(6, size_);
    EnergyControl<kOrder> control(6, size_);
    EXPECT_EQ(CountAllocations([&] {
                potential.Clear();
                AddSpring(task.error(), task.jacobian(), stiffness, potential);
                AddSpring(joints - v, identity, joint_gains.asDiagonal(), potential);
                AddWall(task.error(), task.jacobian(), {.strength = 2.0, .sharpness = 9.0},
                        potential);
                regulation.Update(dynamics, task, v, stiffness, gains.asDiagonal(), 1.0);
                regulation.Update(dynamics, task, v, stiffness, gains.asDiagonal(), v - joints);
                control.Update(dynamics, task, v, stiffness, stiffness, equation, potential,
                               {.desired_energy = 1.0, .energy_gain = 1.0, .transfer_gain = 1.0});
              }),
              0);
  }

  /// Constraints with `kOrder` time derivatives, and their derivatives.
  template <int kOrder>
  void ExpectNoAllocationsOfConstraints() const {
    const MovingFrame<kOrder> frame = SomeFrame<kOrder>(size_, 1);
    const MatrixWith<kOrder> matrix = First<kOrder>(SomeMatrix(Time<kOrder>(0.1), 20, size_));
    const VectorWith<kOrder> lower = First<kOrder>(SomeMatrix(Time<kOrder>(0.1), 20, 1));
    const MatrixWith<kOrder> square = First<kOrder>(SomeMatrix(Time<kOrder>(0.1), size_, size_));
    const VectorWith<kOrder> q = SomeVelocity<kOrder>(size_);
    const VectorXd limits = VectorXd::Constant(size_, 5.0);
    const Eigen::Vector3d axis(0.1, 0.2, 0.3);
    const MatrixXd gain = MatrixXd::Identity(6, 6);
    const Vector6<double> rates = Vector6<double>::Constant(50.0);
    TrackingTask<kOrder> task(6, size_);
    TrackPose(frame, overdot::Constant(SomePose(0.0, 3)), task);
    LinearConstraints<kOrder> constraints(200 + 3 * size_, size_);
    LinearConstraints<kOrder> larger_problem(5 * (200 + 3 * size_), size_ + 12);
    EXPECT_EQ(CountAllocations([&] {
                AddEquality(matrix, lower, constraints);
                AddLowerBound(matrix, lower, constraints);
                AddUpperBound(matrix, lower, constraints);
                AddBounds(matrix, lower, 2.0 * lower, constraints);
                LimitVariables(-q, q, 0, constraints);
                KeepAtRest(frame.jacobian, constraints);
                KeepAtRest(frame.jacobian.template topRows<3>(), constraints);
                FollowReference(task, 5.0, constraints);
                FollowReference(task, gain, constraints);
                FollowReference(task, rates.asDiagonal(), constraints);
                LimitMotion(q, -limits, limits, limits, 10.0, constraints);
                Check(RollWheel(frame, axis, 0.2, constraints));
                RollBall(frame, 0.2, constraints);
                LimitContactForce({.friction = 0.5}, size_, larger_problem);
                AddConstraints(constraints, 3, larger_problem);
                Substitute(constraints, square, q, 3, larger_problem);
              }),
              0);
    if constexpr (kOrder > 0) {
      const VectorWith<kOrder - 1> x = SomeVelocity<kOrder - 1>(size_);
      LinearConstraints<kOrder - 1> on_rate(200 + 3 * size_, size_ + 12);
      EXPECT_EQ(
          CountAllocations([&] { Differentiate(constraints, 2.0 * x - x, 10.0, 3, on_rate); }), 0);
    }
  }

  /// Distances with `kOrder` time derivatives.
  template <int kOrder>
  void ExpectNoAllocationsOfDistances() const {
    const MovingFrame<kOrder> frame = SomeFrame<kOrder>(size_, 1);
    const MovingFrame<kOrder> other_frame = SomeFrame<kOrder>(size_, 2);
    const Pose<overdot::Number<kOrder + 1>> obstacle = SomePose(Time<kOrder + 1>(kTime), 6);
    const Pose<double> table = SomePose(0.0, 3);
    const Capsule shape{{0.0, 0.0, -0.2}, {0.0, 0.0, 0.2}, 0.1};
    BodyDistance<kOrder> distance(size_);
    LinearConstraints<kOrder> constraints(3, size_);
    EXPECT_EQ(CountAllocations([&] {
                ComputeDistance(frame, shape, other_frame, shape, distance);
                AvoidCollision(distance, 0.02, 10.0, constraints);
                ComputeDistance(frame, shape, obstacle, shape, distance);
                AvoidCollision(distance, 0.02, 10.0, constraints);
                ComputeDistance(frame, shape, overdot::Constant(table), shape, distance);
                AvoidCollision(distance, 0.02, 10.0, constraints);
              }),
              0);
  }

  /// Steered wheels with `kOrder` time derivatives.
  template <int kOrder>
  void ExpectNoAllocationsOfSteeredWheels() const {
    const Eigen::Vector3<NumberWith<kOrder>> chassis =
        SomeVelocity<kOrder>(size_).template head<3>();
    const Eigen::Matrix2Xd positions = SomeMatrix(0.0, 2, size_);
    VectorWith<kOrder> angles(size_);
    EXPECT_EQ(CountAllocations([&] {
                for (Index i = 0; i < size_; ++i) {
                  angles[i] = SteerWheel(positions.col(i), chassis, 0.0).angle;
                }
                EXPECT_TRUE(ChassisDirection(positions, angles));
                EXPECT_TRUE(ChassisDirection(positions.leftCols(4), angles.head(4)));
              }),
              0);
  }

  Index size_ = GetParam();
};

TEST_P(RealTimeTest, TasksDoNotAllocateMemory) {
  ExpectNoAllocationsOfTasks<0>();
  ExpectNoAllocationsOfTasks<1>();
  ExpectNoAllocationsOfTasks<2>();
  ExpectNoAllocationsOfTasks<3>();
  ExpectNoAllocationsOfTasks<4>();
}

TEST_P(RealTimeTest, ControlLawsDoNotAllocateMemory) {
  ExpectNoAllocationsOfControl<0>();
  ExpectNoAllocationsOfControl<1>();
  ExpectNoAllocationsOfControl<2>();
  ExpectNoAllocationsOfControl<3>();
}

TEST_P(RealTimeTest, EnergyControlDoesNotAllocateMemory) {
  ExpectNoAllocationsOfEnergyControl<0>();
  ExpectNoAllocationsOfEnergyControl<1>();
  ExpectNoAllocationsOfEnergyControl<2>();
  ExpectNoAllocationsOfEnergyControl<3>();
}

TEST_P(RealTimeTest, ElasticJointsDoNotAllocateMemory) {
  const MatrixXd matrix = 50.0 * MatrixXd::Identity(size_, size_);
  const ElasticTransmission transmission(
      {.stiffness = matrix, .damping = matrix, .motor_inertia = matrix});
  const VectorX<4> q = SomeMatrix(Time<4>(kTime), size_, 1, 2);
  const VectorX<4> r = SomeMatrix(Time<4>(kTime), size_, 1, 3);
  const VectorXd rest = VectorXd::Zero(size_);
  const ElasticEnergyGains gains{.stiffness = matrix, .damping = matrix, .energy = 1.0};
  VectorX<2> torques(size_);
  VectorX<2> motors(size_);
  VectorXd result(size_);
  VectorXd gravity_torques(size_);
  const auto gravity = [&](const VectorXd& x) -> const VectorXd& {
    gravity_torques = x.array().sin();
    return gravity_torques;
  };
  double energy = 0.0;
  EXPECT_EQ(CountAllocations([&] {
              transmission.SpringTorques(q, r, torques);
              transmission.SpringTorques(overdot::views::WithDerivatives(rest, rest),
                                         overdot::views::WithDerivatives(rest, rest), result);
              energy = transmission.SpringEnergy(q, r);
              transmission.MotorPositions(q, torques, motors);
              transmission.MotorTorques(r, torques, motors);
              transmission.MotorTorques(r, torques, result);
              Check(transmission.JointPositionsAtRest(rest, gravity, result));
              ControlElasticEnergy(rest, 1.0, rest, result - rest, rest, gains, result);
            }),
            0);
  EXPECT_GT(energy, 0.0);
}

TEST_P(RealTimeTest, AdaptiveFeedbackDoesNotAllocateMemory) {
  const VectorXd gain = VectorXd::Constant(size_, 2.0);
  const AdaptiveFeedbackGains gains{
      .linear = gain, .saturation = gain, .growth = gain, .shrinkage = gain};
  const VectorX<3> error = SomeMatrix(Time<3>(kTime), size_, 1, 2);
  VectorXd state = VectorXd::Ones(2 * size_);
  AdaptiveFeedback<3> outer(size_);
  AdaptiveFeedback<> inner(size_);
  EXPECT_EQ(CountAllocations([&] {
              outer.Update(gains, error, state.head(size_));
              inner.Update(gains, error - outer.value(), state.tail(size_));
              state.head(size_) += 1e-3 * outer.deviation_rate();
            }),
            0);
}

TEST_P(RealTimeTest, ConstraintsDoNotAllocateMemory) {
  ExpectNoAllocationsOfConstraints<0>();
  ExpectNoAllocationsOfConstraints<1>();
  ExpectNoAllocationsOfConstraints<2>();
  ExpectNoAllocationsOfConstraints<3>();
  ExpectNoAllocationsOfConstraints<4>();
}

TEST_P(RealTimeTest, DistancesDoNotAllocateMemory) {
  ExpectNoAllocationsOfDistances<0>();
  ExpectNoAllocationsOfDistances<1>();
  ExpectNoAllocationsOfDistances<2>();
  ExpectNoAllocationsOfDistances<3>();
  ExpectNoAllocationsOfDistances<4>();
}

TEST_P(RealTimeTest, SteeredWheelsDoNotAllocateMemory) {
  ExpectNoAllocationsOfSteeredWheels<0>();
  ExpectNoAllocationsOfSteeredWheels<1>();
  ExpectNoAllocationsOfSteeredWheels<2>();
  ExpectNoAllocationsOfSteeredWheels<3>();
  ExpectNoAllocationsOfSteeredWheels<4>();
}

TEST_P(RealTimeTest, CostsDoNotAllocateMemory) {
  const MatrixXd matrix = SomeMatrix(0.0, 40, size_);
  const VectorXd target = SomeMatrix(0.0, 40, 1);
  const VectorXd weights = VectorXd::Ones(40);
  LinearConstraints<1> constraints(40, size_);
  AddEquality(overdot::Constant(matrix), overdot::Constant(target), constraints);
  QuadraticCost cost(size_ + 12);
  EXPECT_EQ(CountAllocations([&] {
              cost.Clear();
              cost.AddLeastSquares(matrix, target, weights, 5);
              cost.AddLeastSquares(constraints.matrix(), constraints.lower(), 2.0 * weights);
              cost.AddDeviation(target.head(5), VectorXd::Constant(5, 1e-3), 2);
            }),
            0);
}

TEST_P(RealTimeTest, ContactForcesDoNotAllocateMemory) {
  const Eigen::Matrix3Xd points = SomeMatrix(0.0, 3, size_);
  MatrixXd matrix(6, 3 * size_);
  EXPECT_EQ(CountAllocations([&] {
              ResultantWrenchMatrix(points, points.col(0), matrix);
              EXPECT_TRUE(ZeroMomentPoint(matrix.col(2), points.col(0)));
            }),
            0);
}

TEST_P(RealTimeTest, ProductsInArgumentsDoNotAllocateMemory) {
  const MatrixXd a = SomeMatrix(0.0, size_, size_, 1);
  const MatrixXd j = SomeMatrix(0.0, 6, size_, 2);
  const VectorXd v = SomeMatrix(0.0, size_, 1, 3);
  const VectorXd force = VectorXd::Ones(6);
  const VectorX<1> desired = SomeMatrix(Time<1>(kTime), 6, 1, 4);
  const VectorXd gain = VectorXd::Constant(size_, 2.0);
  const AdaptiveFeedbackGains gains{
      .linear = gain, .saturation = gain, .growth = gain, .shrinkage = gain};
  TrackingTask<0> task(6 + size_, size_);
  LinearConstraints constraints(18, size_);
  Potential potential(size_);
  AdaptiveFeedback feedback(size_);
  EXPECT_EQ(CountAllocations([&] {
              TrackCoordinates(j * v, j * a, desired, task);
              TrackJoints(a * v, -2.0 * a * v, task);
              AddEquality(j * a, j * v, constraints);
              AddBounds(j * a, -j * v, force - j * v, constraints);
              KeepAtRest(j * a, constraints);
              potential.Add(1.0, j.transpose() * force);
              feedback.Update(gains, a * v, gain);
            }),
            0);
}

INSTANTIATE_TEST_SUITE_P(Sizes, RealTimeTest, testing::Values(7, 34, 48),
                         [](const auto& size) { return std::to_string(size.param); });

}  // namespace
}  // namespace axode

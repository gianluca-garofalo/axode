#include "sample_robots.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"
#include "textbook.h"

#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/types.h>
#include <axode/robot/configuration.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose_error.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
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

/// The result of `ConfigurationFromVelocity`.
template <int kOrder, typename Derived>
VectorX<kOrder> MotionFrom(const RobotModel& model, const VectorXd& q,
                           const Eigen::MatrixBase<Derived>& v) {
  VectorX<kOrder> motion(model.nq());
  ConfigurationFromVelocity(model, q, v, motion);
  return motion;
}

/// The result of `ConfigurationRate`.
VectorXd RateOf(const RobotModel& model, const VectorXd& q, const VectorXd& v) {
  VectorXd rate(model.nq());
  ConfigurationRate(model, q, v, rate);
  return rate;
}

/// The error after its update.
template <int kOrder, int kMore, typename Derived>
ConfigurationError<kOrder> ErrorAt(const Kinematics<kMore>& kinematics,
                                   const Eigen::MatrixBase<Derived>& desired) {
  ConfigurationError<kOrder> error(kinematics.model());
  error.Update(kinematics, desired);
  return error;
}

TEST(ConfigurationTest, VelocityBelongsToTheMotionOfTheBodies) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const VectorX<4> q = SomeMotion(model, Time<4>(kTime));
    const VectorX<3> v = VelocityOf(model, q);
    const textbook::Kinematics<Number<4>> reference(model, q);
    for (std::size_t i = 0; i < reference.poses.size(); ++i) {
      ExpectEqualDerivatives(Truncate<3>(reference.jacobians[i] * v),
                             BodyTwist(reference.poses[i]));
    }
    // The result decides how many derivatives are needed. It can also be a part of a vector
    VectorXd state = VectorXd::Zero(model.nv() + 1);
    Velocity(model, q, state.tail(model.nv()));
    EXPECT_TRUE(IsNear(state.tail(model.nv()), Value(v), 1e-14));
    EXPECT_EQ(state[0], 0.0);
  }
}

TEST(ConfigurationTest, ConstantConfigurationsHaveNoVelocity) {
  const RobotModel model = SomeRobot(0);
  VectorX<2> v = VectorX<2>::Constant(model.nv(), Time<2>(1.0));
  Velocity(model, Constant(SomeMotion(model, kTime)), v);
  ExpectEqualDerivatives(v, VectorX<2>::Zero(model.nv()).eval());
}

template <int kOrder>
void ExpectTheInverseOfVelocity() {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const VectorXd q = SomeMotion(model, kTime);
    const VectorX<kOrder> v = SomeMatrix(Time<kOrder>(kTime), model.nv(), 1, seed);
    const VectorX<kOrder + 1> motion = MotionFrom<kOrder + 1>(model, q, v);
    EXPECT_TRUE(IsNear(Value(motion), Normalized(model, q), 1e-14));
    ExpectEqualDerivatives(VelocityOf(model, motion), v, 1e-11);
  }
}

TEST(ConfigurationTest, FromVelocityIsTheInverseOfVelocity) {
  ExpectTheInverseOfVelocity<1>();
  ExpectTheInverseOfVelocity<2>();
  ExpectTheInverseOfVelocity<3>();
}

TEST(ConfigurationTest, FromVelocityNeedsOneDerivativeLess) {
  const RobotModel model = SomeRobot(0);
  const VectorXd q = SomeMotion(model, kTime);
  const VectorX<3> v = SomeMatrix(Time<3>(kTime), model.nv(), 1);
  const VectorX<4> expected = MotionFrom<4>(model, q, v);
  ExpectEqualDerivatives(MotionFrom<1>(model, q, Value(v)), Truncate<1>(expected), 1e-15);
  ExpectEqualDerivatives(MotionFrom<2>(model, q, v), Truncate<2>(expected), 1e-15);
  VectorX<2> longer = VectorX<2>::Zero(model.nq() + 1);
  ConfigurationFromVelocity(model, q, v, longer.head(model.nq()));
  ExpectEqualDerivatives(longer.head(model.nq()).eval(), Truncate<2>(expected), 1e-15);
}

TEST(ConfigurationTest, FromConstantVelocityIsTheSeriesOfIntegrate) {
  const RobotModel model = SomeRobot(0);
  const VectorXd q = Normalized(model, SomeMotion(model, kTime));
  const VectorXd v = SomeMatrix(0.0, model.nv(), 1);
  const VectorX<4> motion = MotionFrom<4>(model, q, Constant(v));
  constexpr double kStep = 1e-3;
  VectorXd sum = VectorXd::Zero(model.nq());
  for (int k = 4; k >= 0; --k) {
    sum = kStep * sum + motion.unaryExpr([k](const auto& x) { return x.coefficient(k); });
  }
  EXPECT_TRUE(IsNear(sum, Integrated(model, q, kStep * v), 1e-13));
}

TEST(ConfigurationTest, RateIsTheDerivativeOfTheConfiguration) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const VectorXd q = Normalized(model, SomeMotion(model, kTime));
    const VectorXd v = SomeMatrix(0.0, model.nv(), 1, seed);
    const VectorXd expected = Derivative<1>(MotionFrom<1>(model, q, v));
    EXPECT_TRUE(IsNear(RateOf(model, q, v), expected, 1e-14 * (1.0 + v.norm())));
    // Quaternions of any length turn in the same way
    VectorXd longer = q;
    VectorXd expected_of_longer = expected;
    for (const Body& body : model.bodies()) {
      const Joint::Type type = body.joint.type();
      if (type != Joint::Type::kSpherical && type != Joint::Type::kFree) continue;
      longer.segment<4>(body.q_index + body.joint.nq() - 4) *= 1.5;
      expected_of_longer.segment<4>(body.q_index + body.joint.nq() - 4) *= 1.5;
    }
    EXPECT_TRUE(IsNear(RateOf(model, longer, v), expected_of_longer, 1e-14 * (1.0 + v.norm())));
  }
}

/// The motion of a body that tumbles freely, after some time.
VectorXd Tumble(const RobotModel& model, int num_steps) {
  Kinematics<1> kinematics(model);
  ForwardDynamics forward_dynamics(model);
  const VectorXd no_torques = VectorXd::Zero(model.nv());
  const auto rate = [&](const VectorXd& x) {
    const auto q = x.head(model.nq());
    const auto v = x.tail(model.nv());
    kinematics.Update(q, v);
    forward_dynamics.Update(kinematics, no_torques);
    VectorXd result(x.size());
    ConfigurationRate(model, q, v, result.head(model.nq()));
    result.tail(model.nv()) = forward_dynamics.acceleration();
    return result;
  };
  VectorXd x(model.nq() + model.nv());
  x << model.NeutralConfiguration(), SomeMatrix(0.0, model.nv(), 1);
  const double step = 1.0 / num_steps;
  for (int i = 0; i < num_steps; ++i) {  // the classical method of Runge and Kutta
    const VectorXd k1 = rate(x);
    const VectorXd k2 = rate(x + step / 2.0 * k1);
    const VectorXd k3 = rate(x + step / 2.0 * k2);
    const VectorXd k4 = rate(x + step * k3);
    x += step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  }
  return x;
}

TEST(ConfigurationTest, RateKeepsTheOrderOfAnIntegrator) {
  const RobotModel model =
      RobotBuilder("body")
          .AddLink({.name = "body", .joint = Joint::Free(), .inertia = SomeInertia(0)})
          .Build();
  const VectorXd exact = Tumble(model, 1600);
  const double coarse = (Tumble(model, 50) - exact).norm();
  const double fine = (Tumble(model, 100) - exact).norm();
  EXPECT_LT(coarse, 1e-3);
  EXPECT_GT(coarse, 1e-10);  // more than rounding
  EXPECT_NEAR(std::log2(coarse / fine), 4.0, 0.3);
}

TEST(ConfigurationTest, PositionsOfTheDegreesOfFreedom) {
  const RobotModel model = RobotBuilder("robot")
                               .AddLink({.name = "a", .joint = Joint::Free()})
                               .AddLink({.name = "b", .parent = "a", .joint = SomeJoint(5, 0)})
                               .AddLink({.name = "c", .parent = "b", .joint = Joint::Spherical()})
                               .Build();
  const VectorX<2> q = SomeMotion(model, Time<2>(kTime));
  const Kinematics<2> kinematics = KinematicsAt<2>(model, q);
  VectorX<2> positions(model.nv());
  DofPositions(kinematics, positions);
  ExpectEqualDerivatives(positions.segment<2>(6), q.segment<2>(7));
  EXPECT_TRUE(Value(positions).head<6>().array().isNaN().all());
  EXPECT_TRUE(Value(positions).tail<3>().array().isNaN().all());
  EXPECT_TRUE(IsNear(Derivative<1>(positions), Value(kinematics.velocity()), 0.0));

  VectorXd values(model.nv());
  DofPositions(KinematicsAt<0>(model, q), values);
  EXPECT_EQ(values.segment<2>(6), Value(q.segment<2>(7)));
  EXPECT_TRUE(values.head<6>().array().isNaN().all());
  VectorX<1> first(model.nv());
  DofPositions(kinematics, first);
  ExpectEqualDerivatives(first.segment<2>(6), Truncate<1>(q.segment<2>(7)));
}

template <int kOrder>
void ExpectTheDifferenceOfTheCoordinates() {
  const RobotModel model = SomeRobot(8, 2);  // seven screws
  const VectorX<kOrder + 1> desired = SomeMotion(model, Time<kOrder + 1>(kTime), 1);
  const VectorX<kOrder + 1> q = SomeMotion(model, Time<kOrder + 1>(kTime));
  const auto result = ErrorAt<kOrder>(KinematicsAt<kOrder>(model, q), desired);
  ExpectEqualDerivatives(result.error(), Truncate<kOrder>(q - desired));
  ExpectEqualDerivatives(result.reference_velocity(), Dt(desired));
}

TEST(ConfigurationErrorTest, IsTheDifferenceOfTheCoordinates) {
  ExpectTheDifferenceOfTheCoordinates<0>();
  ExpectTheDifferenceOfTheCoordinates<1>();
  ExpectTheDifferenceOfTheCoordinates<2>();
  ExpectTheDifferenceOfTheCoordinates<3>();
  ExpectTheDifferenceOfTheCoordinates<4>();
}

template <int kOrder>
void ExpectTheErrorOfThePose() {
  const RobotModel model =
      RobotBuilder("free").AddLink({.name = "a", .joint = Joint::Free()}).Build();
  const BodyId body = model.FindBody("a").id;
  const VectorX<kOrder + 1> desired = SomeMotion(model, Time<kOrder + 1>(kTime), 1);
  const auto kinematics = KinematicsOf<kOrder>(model);
  const auto result = ErrorAt<kOrder>(kinematics, desired);
  const PoseWith<kOrder> goal = KinematicsAt<kOrder>(model, desired).PoseOf(body);
  ExpectEqualDerivatives(result.error(), PoseError(goal.inverse() * kinematics.PoseOf(body)));
}

TEST(ConfigurationErrorTest, IsTheErrorOfThePoseForAFreeJoint) {
  ExpectTheErrorOfThePose<0>();
  ExpectTheErrorOfThePose<1>();
  ExpectTheErrorOfThePose<2>();
  ExpectTheErrorOfThePose<3>();
  ExpectTheErrorOfThePose<4>();
}

TEST(ConfigurationErrorTest, DoesNotChangeWithTheReferenceVelocity) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const VectorX<3> desired = SomeMotion(model, Time<3>(kTime), 1);
    const VectorXd q = SomeMotion(model, kTime);
    // Each step adds a derivative of the reference velocity, which is then the one of the robot
    const VectorXd v = ErrorAt<0>(KinematicsAt<0>(model, q), desired).reference_velocity();
    const VectorX<1> v_and_rate =
        ErrorAt<1>(KinematicsAt<1>(model, q, v), desired).reference_velocity();
    EXPECT_TRUE(IsNear(Value(v_and_rate), v, 1e-13 * (1.0 + v.norm())));
    const VectorX<2> error = ErrorAt<2>(KinematicsAt<2>(model, q, v_and_rate), desired).error();
    EXPECT_GT(Value(error).norm(), 1.0);
    EXPECT_TRUE(IsNear(Derivative<1>(error), VectorXd::Zero(model.nv()), 1e-12));
    EXPECT_TRUE(IsNear(Derivative<2>(error), VectorXd::Zero(model.nv()), 1e-11));
  }
}

TEST(ConfigurationErrorTest, IsZeroAtTheGoal) {
  const RobotModel model = SomeRobot(0);
  const VectorXd home = SomeMotion(model, kTime);
  const VectorXd ones = VectorXd::Ones(model.nv());
  const auto result = ErrorAt<1>(KinematicsAt<1>(model, home, ones), Constant(home));
  EXPECT_TRUE(IsNear(Value(result.error()), VectorXd::Zero(model.nv()), 1e-14));
  EXPECT_TRUE(IsNear(Derivative<1>(result.error()), ones, 1e-14));
  EXPECT_TRUE(result.reference_velocity().isZero(0.0));
}

TEST(ConfigurationErrorTest, StartsWithZeros) {
  const RobotModel model = SomeRobot(0);
  const ConfigurationError<2> result(model);
  EXPECT_EQ(result.model(), model);
  EXPECT_EQ(result.error().size(), model.nv());
  EXPECT_TRUE(result.error().isZero(0.0));
  EXPECT_EQ(result.reference_velocity().size(), model.nv());
  EXPECT_TRUE(result.reference_velocity().isZero(0.0));
}

TEST(ConfigurationErrorTest, ArgumentsMayKnowMoreDerivativesThanNeeded) {
  const RobotModel model = SomeRobot(0);
  const VectorX<4> desired = SomeMotion(model, Time<4>(kTime), 1);
  const auto kinematics = KinematicsOf<3>(model);
  const auto expected = ErrorAt<3>(kinematics, desired);
  const auto result = ErrorAt<1>(kinematics, desired);
  ExpectEqualDerivatives(result.error(), Truncate<1>(expected.error()), 1e-13);
  ExpectEqualDerivatives(result.reference_velocity(), Truncate<1>(expected.reference_velocity()),
                         1e-13);
}

TEST(ConfigurationTest, ZerosAreNotAConfigurationWithAQuaternion) {
  const RobotModel model =
      RobotBuilder("ball").AddLink({.name = "ball", .joint = Joint::Spherical()}).Build();
  const VectorXd zeros = VectorXd::Zero(4);
  const VectorXd v = VectorXd::Zero(3);
  VectorXd velocity(3);
  EXPECT_THROW(Velocity(model, Constant(zeros), velocity), std::invalid_argument);
  EXPECT_THROW((void)MotionFrom<1>(model, zeros, v), std::invalid_argument);
  EXPECT_THROW((void)RateOf(model, zeros, v), std::invalid_argument);
  EXPECT_THROW((void)ErrorAt<1>(Kinematics<1>(model), Constant(zeros)), std::invalid_argument);
}

TEST(ConfigurationTest, ArgumentsThatDoNotBelongToTheModelAreRejected) {
  const RobotModel model = SomeRobot(0);
  const VectorX<1> motion = SomeMotion(model, Time<1>(kTime));
  VectorX<1> next = motion;
  VectorXd q = Value(motion);
  VectorXd v = VectorXd::Zero(model.nv());
  EXPECT_THROW(Velocity(model, Constant(v), v), std::invalid_argument);
  EXPECT_THROW(Velocity(model, motion, q), std::invalid_argument);
  EXPECT_THROW(ConfigurationFromVelocity(model, v, v, next), std::invalid_argument);
  EXPECT_THROW(ConfigurationFromVelocity(model, q, q, next), std::invalid_argument);
  EXPECT_THROW(ConfigurationFromVelocity(model, q, v, next.head(3)), std::invalid_argument);
  EXPECT_THROW(ConfigurationRate(model, v, v, q), std::invalid_argument);
  EXPECT_THROW(ConfigurationRate(model, q, q, q), std::invalid_argument);
  EXPECT_THROW(ConfigurationRate(model, q, v, v), std::invalid_argument);
  const Kinematics<1> kinematics(model);
  EXPECT_THROW(DofPositions(kinematics, q), std::invalid_argument);
  ConfigurationError<1> error(model);
  EXPECT_THROW(error.Update(kinematics, Constant(v)), std::invalid_argument);
  ExpectMessage("the kinematics belong to another robot model",
                [&] { error.Update(Kinematics<1>(SomeRobot(0)), Constant(q)); });
}

}  // namespace
}  // namespace axode

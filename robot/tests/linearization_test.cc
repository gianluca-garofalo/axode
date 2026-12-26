#include "sample_robots.h"
#include "test_support/is_near.h"

#include <axode/robot/forward_dynamics.h>
#include <axode/robot/inverse_dynamics.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/linearization.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <stdexcept>

namespace axode {
namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::Time;
using overdot::VectorX;
using test_support::IsNear;

/// The derivative of a function of a vector with `size` entries at zero, from a formula whose error
/// is of the fourth order.
template <typename Function>
MatrixXd JacobianAtZero(const Function& f, int size, double step = 1e-3) {
  MatrixXd jacobian(f(VectorXd::Zero(size)).size(), size);
  for (int i = 0; i < size; ++i) {
    const VectorXd x = step * VectorXd::Unit(size, i);
    jacobian.col(i) = (8.0 * (f(x) - f(-x)) - (f(2.0 * x) - f(-2.0 * x))) / (12.0 * step);
  }
  return jacobian;
}

/// A robot in motion.
struct Sample {
  explicit Sample(int seed)
      : model(SomeRobot(seed, 6)), q(SomeMotion(model, Time<2>(kTime))), v(VelocityOf(model, q)) {}

  RobotModel model;
  VectorX<2> q;
  VectorX<1> v;
};

/// The linearization after its update.
template <int kMore>
Linearization LinearizationAt(const Kinematics<kMore>& kinematics) {
  Linearization linearization(kinematics.model());
  linearization.Update(kinematics);
  return linearization;
}

/// The linear system after its update.
StateSpace StateSpaceOf(const Linearization& linearization) {
  StateSpace system(linearization.model().nv());
  system.Update(linearization);
  return system;
}

TEST(LinearizationTest, MatricesAreTheDerivativesOfTheInverseDynamics) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const Sample sample(seed);
    const RobotModel& model = sample.model;
    const VectorXd q = Value(sample.q);
    const VectorXd v = Value(sample.v);
    const VectorXd a = Derivative<1>(sample.v);
    InverseDynamics dynamics(model);
    const auto torques = [&](const VectorXd& configuration, const VectorXd& velocity,
                             const VectorXd& acceleration) -> VectorXd {
      dynamics.Update(configuration, velocity, acceleration);
      return dynamics.torques();
    };

    const Linearization linearization = LinearizationAt(KinematicsAt<2>(model, sample.q));
    const double tolerance = 1e-8 * (1.0 + linearization.stiffness_matrix().norm());
    EXPECT_TRUE(IsNear(
        linearization.stiffness_matrix(),
        JacobianAtZero([&](const VectorXd& x) { return torques(Integrated(model, q, x), v, a); },
                       model.nv()),
        tolerance));
    EXPECT_TRUE(
        IsNear(linearization.damping_matrix(),
               JacobianAtZero([&](const VectorXd& x) { return torques(q, v + x, a); }, model.nv()),
               tolerance));
    EXPECT_TRUE(
        IsNear(linearization.mass_matrix(),
               JacobianAtZero([&](const VectorXd& x) { return torques(q, v, a + x); }, model.nv()),
               tolerance));
  }
}

TEST(LinearizationTest, StateSpaceModelPredictsDeviations) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const Sample sample(seed);
    const RobotModel& model = sample.model;
    const int n = model.nv();
    const VectorXd q = Value(sample.q);
    const VectorXd v = Value(sample.v);
    InverseDynamics inverse(model);
    inverse.Update(sample.q);
    ForwardDynamics forward(model);

    // How fast the deviation x = [δq; δv] grows, if the forces deviate by δτ
    const auto rate = [&](const VectorXd& x_and_force) {
      const VectorXd dv = x_and_force.segment(n, n);
      const VectorXd other = Integrated(model, q, x_and_force.head(n));
      const auto deviation = [&](const VectorXd& time) {
        VectorXd difference(n);
        model.Difference(Integrated(model, q, time[0] * v),
                         Integrated(model, other, time[0] * (v + dv)), difference);
        return difference;
      };
      forward.Update(KinematicsAt<1>(model, other, v + dv),
                     inverse.torques() + x_and_force.tail(n));
      VectorXd result(2 * n);
      result << JacobianAtZero(deviation, 1), forward.acceleration() - Derivative<1>(sample.v);
      return result;
    };

    const StateSpace system = StateSpaceOf(LinearizationAt(KinematicsAt<2>(model, sample.q)));
    MatrixXd actual(2 * n, 3 * n);
    actual << system.state_matrix(), system.input_matrix();
    EXPECT_TRUE(IsNear(actual, JacobianAtZero(rate, 3 * n), 1e-7 * actual.norm()));
  }
}

TEST(LinearizationTest, RobotsFarAwayFromTheOriginOfTheWorld) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const RobotModel far = MoveFarAway(model);
    const VectorX<2> q = SomeMotion(model, Time<2>(kTime));
    const Linearization expected = LinearizationAt(KinematicsAt<2>(model, q));
    const Linearization actual = LinearizationAt(KinematicsAt<2>(far, q));
    EXPECT_TRUE(IsNear(actual.damping_matrix(), expected.damping_matrix(),
                       1e-8 * expected.damping_matrix().norm()));
    EXPECT_TRUE(IsNear(actual.stiffness_matrix(), expected.stiffness_matrix(),
                       1e-8 * expected.stiffness_matrix().norm()));
  }
}

TEST(LinearizationTest, KinematicsMayKnowMoreDerivativesThanNeeded) {
  const RobotModel model = SomeRobot(0);
  const VectorX<3> q = SomeMotion(model, Time<3>(kTime));
  const Linearization expected = LinearizationAt(KinematicsAt<2>(model, q));
  const Linearization actual = LinearizationAt(KinematicsAt<3>(model, q));
  EXPECT_TRUE(IsNear(actual.stiffness_matrix(), expected.stiffness_matrix(), 1e-12));
}

TEST(LinearizationTest, StartsAtRestInTheNeutralConfiguration) {
  const RobotModel model = SomeRobot(0);
  const Linearization linearization(model);
  EXPECT_TRUE(linearization.damping_matrix().isZero(1e-12));
  const Linearization expected =
      LinearizationAt(KinematicsAt<2>(model, overdot::Constant(model.NeutralConfiguration())));
  EXPECT_TRUE(IsNear(linearization.mass_matrix(), expected.mass_matrix(), 1e-12));
}

TEST(LinearizationTest, StateSpaceCanBeUpdatedAgain) {
  const RobotModel model = SomeRobot(0);  // the velocity of its free joint is a part of the matrix
  StateSpace system(model.nv());
  EXPECT_TRUE(system.state_matrix().isZero(0.0));
  EXPECT_TRUE(system.input_matrix().isZero(0.0));
  system.Update(LinearizationAt(KinematicsOf<2>(model)));
  system.Update(Linearization(model));
  const StateSpace expected = StateSpaceOf(Linearization(model));
  EXPECT_EQ(system.state_matrix(), expected.state_matrix());
  EXPECT_EQ(system.input_matrix(), expected.input_matrix());
}

TEST(LinearizationTest, RobotsWithoutInertiaHaveNoStateSpaceModel) {
  const RobotModel massless =
      RobotBuilder("robot").AddLink({.name = "a", .joint = Joint::Free()}).Build();
  EXPECT_THROW((void)StateSpaceOf(Linearization(massless)), std::invalid_argument);

  for (int seed = 0; seed < 100; ++seed) {
    for (const RobotModel& model : RobotsWithMassOnAnAxis(seed, 0.0)) {
      EXPECT_THROW((void)StateSpaceOf(Linearization(model)), std::invalid_argument) << seed;
    }
    for (const RobotModel& model : RobotsWithMassOnAnAxis(seed, 1e-9)) {
      EXPECT_NO_THROW((void)StateSpaceOf(Linearization(model))) << seed;
    }
  }
}

TEST(LinearizationTest, RobotsWithoutDegreesOfFreedom) {
  const StateSpace system = StateSpaceOf(Linearization(RobotModel()));
  EXPECT_EQ(system.state_matrix().size(), 0);
  EXPECT_EQ(system.input_matrix().size(), 0);
}

TEST(LinearizationTest, ArgumentsThatDoNotBelongToTheModelAreRejected) {
  Linearization linearization(SomeRobot(0));
  EXPECT_THROW(linearization.Update(Kinematics<2>(SomeRobot(0))), std::invalid_argument);
  StateSpace system(linearization.model().nv() + 1);
  EXPECT_THROW(system.Update(linearization), std::invalid_argument);
}

}  // namespace
}  // namespace axode

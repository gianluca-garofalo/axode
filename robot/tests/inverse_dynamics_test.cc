#include "sample_robots.h"
#include "test_support/expect_derivatives.h"
#include "test_support/samples.h"
#include "textbook.h"

#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/types.h>
#include <axode/robot/inverse_dynamics.h>
#include <axode/robot/joint.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <stdexcept>

namespace axode {
namespace {

using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Constant;
using overdot::Time;
using overdot::Truncate;
using overdot::VectorX;
using overdot::WithDerivatives;
using test_support::ExpectEqualDerivatives;
using test_support::SomePose;

/// Torques for the motion `SomeMotion` from the equation of motion of the textbook, with one time
/// derivative more than needed.
template <int kOrder>
VectorX<kOrder + 1> TorquesOfTheTextbook(const RobotModel& model) {
  const VectorX<kOrder + 3> q = SomeMotion(model, Time<kOrder + 3>(kTime));
  const VectorX<kOrder + 2> v = VelocityOf(model, q);
  const EquationOfMotion<kOrder + 1> equation =
      textbook::ComputeEquationOfMotion<kOrder + 2>(model, Truncate<kOrder + 2>(q));
  return equation.mass_matrix * Dt(v) + equation.coriolis_matrix * Truncate<kOrder + 1>(v) +
         equation.gravity_torques;
}

/// The torques after `Update(motion...)`.
template <int kOrder, typename... Motion>
VectorWith<kOrder> TorquesAt(const RobotModel& model, const Motion&... motion) {
  InverseDynamics<kOrder> dynamics(model);
  dynamics.Update(motion...);
  return dynamics.torques();
}

template <int kOrder>
VectorWith<kOrder> TorquesOf(const RobotModel& model) {
  return TorquesAt<kOrder>(model, SomeMotion(model, Time<kOrder + 2>(kTime)));
}

template <int kOrder>
void ExpectTorquesOfTheTextbook() {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    ExpectEqualDerivatives(TorquesOf<kOrder>(model),
                           Truncate<kOrder>(TorquesOfTheTextbook<kOrder>(model)), 1e-11);
  }
}

TEST(InverseDynamicsTest, TorquesAreThoseOfTheTextbook) {
  ExpectTorquesOfTheTextbook<0>();
  ExpectTorquesOfTheTextbook<1>();
  ExpectTorquesOfTheTextbook<2>();
  ExpectTorquesOfTheTextbook<3>();
}

TEST(InverseDynamicsTest, MotionCanBeGivenByTheVelocity) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const VectorX<4> q = SomeMotion(model, Time<4>(kTime));
    const VectorX<3> v = VelocityOf(model, q);
    const VectorX<2> torques = TorquesOf<2>(model);
    ExpectEqualDerivatives(TorquesAt<2>(model, Value(q), v), torques);

    const VectorXd expected = Value(torques);
    const VectorXd a = Derivative<1>(v);
    ExpectEqualDerivatives(TorquesAt<0>(model, Value(q), Value(v), a), expected);
    ExpectEqualDerivatives(TorquesAt<0>(model, Value(q), WithDerivatives(Value(v), a)), expected);
    // More derivatives than necessary
    ExpectEqualDerivatives(TorquesAt<0>(model, Value(q), v), expected);
    ExpectEqualDerivatives(TorquesAt<0>(model, q), expected);
  }
}

TEST(InverseDynamicsTest, StartsAtRestInTheNeutralConfiguration) {
  const RobotModel model = SomeRobot(2);
  const InverseDynamics<1> dynamics(model);
  ExpectEqualDerivatives(dynamics.torques(),
                         TorquesAt<1>(model, Constant(model.NeutralConfiguration())));
}

// A tiny rotation in addition to a translation is a rotation about an axis that is far away
TEST(InverseDynamicsTest, AxesFarAwayFromTheRobot) {
  for (const double distance : {1.0, 1e2, 1e3, 1e4, 1e6, 1e9, 1e12, 1e160, 1e200}) {
    Vector6<double> twist;
    twist << 0.3, 0.5, -0.4, Vector3d(0.6, 0.1, 0.5) / distance;
    RobotBuilder builder("robot");
    builder.AddLink({.name = "a",
                     .joint = Joint::Screws(twist),
                     .placement = SomePose(0.0, 1),
                     .inertia = SomeInertia(1)});
    builder.AddLink({.name = "b",
                     .parent = "a",
                     .joint = SomeJoint(1, 2),
                     .placement = SomePose(0.0, 2),
                     .inertia = SomeInertia(2)});
    const RobotModel model = builder.Build();
    ExpectEqualDerivatives(TorquesOf<2>(model), Truncate<2>(TorquesOfTheTextbook<2>(model)), 1e-11);
  }
}

TEST(InverseDynamicsTest, RobotsFarAwayFromTheOriginOfTheWorld) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    ExpectEqualDerivatives(TorquesOf<2>(MoveFarAway(model)), TorquesOf<2>(model), 1e-9);
  }
}

TEST(InverseDynamicsTest, RobotsWithoutDegreesOfFreedom) {
  EXPECT_EQ(TorquesAt<1>(RobotModel(), VectorXd(0), VectorX<2>(0)).size(), 0);
}

TEST(InverseDynamicsTest, NothingChangesIfTheMotionIsImpossible) {
  const RobotModel model = SomeRobot(0);
  InverseDynamics dynamics(model);
  const VectorXd before = dynamics.torques();
  const VectorXd q = VectorXd::Ones(model.nq());
  const VectorXd v = VectorXd::Ones(model.nv());
  EXPECT_THROW(dynamics.Update(v, v, v), std::invalid_argument);
  EXPECT_THROW(dynamics.Update(q, q, v), std::invalid_argument);
  EXPECT_THROW(dynamics.Update(q, v, q), std::invalid_argument);
  EXPECT_THROW(dynamics.Update(v, Constant(v)), std::invalid_argument);
  EXPECT_THROW(dynamics.Update(q, Constant(q)), std::invalid_argument);
  EXPECT_THROW(dynamics.Update(VectorXd::Zero(model.nq()), v, v), std::invalid_argument);
  EXPECT_EQ(dynamics.torques(), before);
}

}  // namespace
}  // namespace axode

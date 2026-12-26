#include "sample_robots.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"
#include "textbook.h"

#include <axode/mechanics/equation_of_motion.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/inertia.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace axode {
namespace {

using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Constant;
using overdot::Time;
using overdot::VectorX;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

VectorXd SomeTorques(const RobotModel& model) {
  return SomeMatrix(kTime, model.nv(), 1, 7) * 100.0;
}

VectorXd AccelerationOf(const RobotModel& model) {
  ForwardDynamics dynamics(model);
  dynamics.Update(KinematicsOf<1>(model), SomeTorques(model));
  return dynamics.acceleration();
}

/// The solution of the equation of motion of the textbook.
VectorXd AccelerationOfTheTextbook(const RobotModel& model) {
  const VectorX<1> q = SomeMotion(model, Time<1>(kTime));
  const EquationOfMotion<> equation = textbook::ComputeEquationOfMotion<1>(model, q);
  return equation.mass_matrix.llt().solve(SomeTorques(model) - equation.gravity_torques -
                                          equation.coriolis_matrix * VelocityOf(model, q));
}

TEST(ForwardDynamicsTest, AccelerationSolvesTheEquationOfMotion) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const VectorXd expected = AccelerationOfTheTextbook(model);
    EXPECT_TRUE(IsNear(AccelerationOf(model), expected, 1e-10 * expected.norm()));
    EXPECT_TRUE(IsNear(AccelerationOf(MoveFarAway(model)), expected, 1e-7 * expected.norm()));
  }
}

TEST(ForwardDynamicsTest, LinksWithoutMassInsideTheTree) {
  RobotBuilder builder("robot");
  std::string parent(kWorldName);
  for (int i = 0; i < 6; ++i) {
    builder.AddLink({.name = std::to_string(i),
                     .parent = parent,
                     .joint = SomeJoint(1, i),
                     .placement = SomePose(0.0, i),
                     .inertia = i < 5 ? Inertia() : SomeInertia(i)});
    parent = std::to_string(i);
  }
  const RobotModel model = builder.Build();
  const VectorXd expected = AccelerationOfTheTextbook(model);
  EXPECT_TRUE(IsNear(AccelerationOf(model), expected, 1e-8 * expected.norm()));
}

TEST(ForwardDynamicsTest, JointsWithoutInertiaAreRecognized) {
  for (int seed = 0; seed < 100; ++seed) {
    for (const RobotModel& model : RobotsWithMassOnAnAxis(seed, 0.0)) {
      EXPECT_THROW((void)AccelerationOf(model), std::invalid_argument) << seed;
    }
    for (const RobotModel& model : RobotsWithMassOnAnAxis(seed, 1e-9)) {
      EXPECT_NO_THROW((void)AccelerationOf(model)) << seed;
    }
  }
}

// Both joints move the second link in the same way, so nothing keeps the first one in its place
TEST(ForwardDynamicsTest, JointsThatDoTheSameAreRecognized) {
  for (int seed = 0; seed < 100; ++seed) {
    const Vector3d axis = SomeMatrix(0.0, 3, 1, seed);
    for (const Joint& joint : {Joint::Revolute(axis), Joint::Prismatic(axis)}) {
      const auto robot_with = [&](const Inertia& inertia_of_first_link) {
        return RobotBuilder("robot")
            .AddLink({.name = "a",
                      .joint = joint,
                      .placement = SomePose(0.0, seed),
                      .inertia = inertia_of_first_link})
            .AddLink({.name = "b", .parent = "a", .joint = joint, .inertia = SomeInertia(seed)});
      };
      // With such joints, the acceleration is computed in another way
      const auto add_followers = [&](RobotBuilder builder) {
        builder.AddLink({.name = "c", .joint = joint, .inertia = SomeInertia(seed + 1)});
        builder.AddLink({.name = "d",
                         .joint = joint,
                         .inertia = SomeInertia(seed + 2),
                         .mimic = {.joint = "c_joint", .multiplier = 3.0}});
        return builder;
      };
      const RobotBuilder without_inertia = robot_with(Inertia());
      const RobotBuilder with_inertia = robot_with(
          Inertia::FromCenterOfMass(1e-9, Vector3d::Zero(), 1e-9 * Eigen::Matrix3d::Identity()));
      for (const RobotBuilder& builder : {without_inertia, add_followers(without_inertia)}) {
        EXPECT_THROW((void)AccelerationOf(builder.Build()), std::invalid_argument) << seed;
      }
      for (const RobotBuilder& builder : {with_inertia, add_followers(with_inertia)}) {
        EXPECT_NO_THROW((void)AccelerationOf(builder.Build())) << seed;
      }
    }
  }
}

TEST(ForwardDynamicsTest, CopiesAreIndependent) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const ForwardDynamics original(model);
    ForwardDynamics copy = original;
    copy.Update(KinematicsOf<1>(model), SomeTorques(model));
    EXPECT_TRUE(IsNear(copy.acceleration(), AccelerationOf(model), 1e-12));
    EXPECT_TRUE(original.acceleration().isZero(0.0));
  }
}

TEST(ForwardDynamicsTest, ArgumentsMayKnowMoreDerivativesThanNeeded) {
  for (const int seed : {0, kFirstRobotWithFollowers}) {
    const RobotModel model = SomeRobot(seed);
    ForwardDynamics dynamics(model);
    EXPECT_TRUE(dynamics.acceleration().isZero(0.0));
    dynamics.Update(KinematicsOf<3>(model), Constant(SomeTorques(model)));
    const VectorXd expected = AccelerationOf(model);
    EXPECT_TRUE(IsNear(dynamics.acceleration(), expected, 1e-12 * expected.norm()));
  }
}

// For example, the torques can be a correction of the last acceleration
TEST(ForwardDynamicsTest, TorquesMayDependOnTheLastResult) {
  for (const int seed : {0, kFirstRobotWithFollowers}) {
    const RobotModel model = SomeRobot(seed);
    const Kinematics<1> kinematics = KinematicsOf<1>(model);
    ForwardDynamics dynamics(model);
    dynamics.Update(kinematics, SomeTorques(model));
    ForwardDynamics other(model);
    other.Update(kinematics, VectorXd(2.0 * dynamics.acceleration()));
    dynamics.Update(kinematics, 2.0 * dynamics.acceleration());
    EXPECT_TRUE(IsNear(dynamics.acceleration(), other.acceleration(), 1e-12));
  }
}

TEST(ForwardDynamicsTest, NothingChangesIfThereIsNoInertia) {
  const RobotModel model = RobotsWithMassOnAnAxis(0, 0.0).front();
  ForwardDynamics dynamics(model);
  const std::string joint = model.bodies().back().joint_name;
  ExpectMessage(
      "ForwardDynamics: the joint '" + joint + "' has a degree of freedom without inertia",
      [&] { dynamics.Update(KinematicsOf<1>(model), SomeTorques(model)); });
  EXPECT_TRUE(dynamics.acceleration().isZero(0.0));
}

TEST(ForwardDynamicsTest, ArgumentsThatDoNotBelongToTheModelAreRejected) {
  const RobotModel model = SomeRobot(0);
  const Kinematics<1> kinematics(model);
  const VectorXd torques = SomeTorques(model);
  EXPECT_THROW(ForwardDynamics(SomeRobot(0)).Update(kinematics, torques), std::invalid_argument);
  EXPECT_THROW(ForwardDynamics(model).Update(kinematics, torques.tail(3)), std::invalid_argument);
}

TEST(ForwardDynamicsTest, RobotsWithoutDegreesOfFreedom) {
  const RobotModel model;
  ForwardDynamics dynamics(model);
  dynamics.Update(Kinematics<1>(model), VectorXd(0));
  EXPECT_EQ(dynamics.acceleration().size(), 0);
}

}  // namespace
}  // namespace axode

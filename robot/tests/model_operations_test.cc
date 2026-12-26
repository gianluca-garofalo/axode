#include "sample_robots.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"
#include "textbook.h"

#include <axode/mechanics/equation_of_motion.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/model_operations.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace axode {
namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::Time;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomePose;

TEST(MergeFixedJointsTest, KeepsTheDynamicsAndAllNames) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed, 12);
    const RobotModel merged = MergeFixedJoints(model);
    EXPECT_LT(merged.num_bodies(), model.num_bodies());
    EXPECT_NEAR(merged.TotalMass(), model.TotalMass(), 1e-12);

    const VectorX<2> q = SomeMotion(model, Time<2>(kTime));
    const Kinematics<1> kinematics = KinematicsAt<1>(model, q);
    const Kinematics<1> merged_kinematics = KinematicsAt<1>(merged, q);
    ASSERT_EQ(merged.frames().size(), model.frames().size());
    for (const Body& body : model.bodies()) {
      if (body.parent == BodyId::kWorld || body.joint.nv() > 0) continue;
      const std::string& host = merged.body(merged.FindFrame(body.name).body).name;
      ExpectMessage("but a frame with this name; use FindFrame. It is fixed to the body '" + host,
                    [&] { (void)merged.FindBody(body.name); });
    }
    for (const Frame& frame : model.frames()) {
      ExpectEqualDerivatives(merged_kinematics.PoseOf(merged.FindFrame(frame.name)).matrix(),
                             kinematics.PoseOf(frame).matrix());
    }
    const EquationOfMotion<1> expected = textbook::ComputeEquationOfMotion<2>(model, q);
    const EquationOfMotion<1> actual = textbook::ComputeEquationOfMotion<2>(merged, q);
    ExpectEqualDerivatives(actual.mass_matrix, expected.mass_matrix);
    ExpectEqualDerivatives(actual.coriolis_matrix, expected.coriolis_matrix);
    ExpectEqualDerivatives(actual.gravity_torques, expected.gravity_torques);
  }
}

// Cameras, for example. Changed the last digits elsewhere, so that results were not reproducible:
// https://github.com/stack-of-tasks/pinocchio/pull/2929
TEST(MergeFixedJointsTest, LinksWithoutMassChangeNothing) {
  RobotBuilder builder("robot");
  for (const Link& link : SomeLinks(0)) {
    builder.AddLink(link);
    builder.AddLink(
        {.name = link.name + "_camera", .parent = link.name, .placement = SomePose(0.0)});
  }
  EXPECT_EQ(MergeFixedJoints(builder.Build()).InertialParameters(),
            MergeFixedJoints(SomeRobot(0)).InertialParameters());
}

TEST(LockJointsTest, RemovesTheirRowsAndColumns) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const std::vector<BodyId> locked = {model.FindBody("2").id, model.FindBody("7").id};
    const VectorXd q = SomeMotion(model, kTime);
    const RobotModel reduced = LockJoints(model, locked, q);
    EXPECT_EQ(reduced.num_bodies(), model.num_bodies());

    const auto is_locked = [&](const Body& body) {  // or shares its coordinate with one that is
      return std::ranges::any_of(locked, [&](BodyId id) {
        return model.body(id).v_index == body.v_index && model.body(id).joint.nv() > 0;
      });
    };
    std::vector<int> coordinates;
    std::vector<int> dofs;
    for (const Body& body : model.bodies()) {
      if (is_locked(body) || !body.mimic.joint.empty()) continue;
      for (int i = 0; i < body.joint.nq(); ++i) coordinates.push_back(body.q_index + i);
      for (int i = 0; i < body.joint.nv(); ++i) dofs.push_back(body.v_index + i);
    }
    const MatrixXd full = textbook::MassMatrix(textbook::Kinematics<double>(model, q));
    const MatrixXd actual =
        textbook::MassMatrix(textbook::Kinematics<double>(reduced, q(coordinates)));
    EXPECT_TRUE(IsNear(actual, full(dofs, dofs), 1e-12 * full.norm()));
  }
}

TEST(LockJointsTest, KeepsTheLimitsOfTheOtherJoints) {
  const RobotModel model =
      RobotBuilder("robot")
          .AddLink({.name = "a", .joint = SomeJoint(1, 0), .limits = {{.effort = 1.0}}})
          .AddLink(
              {.name = "b", .parent = "a", .joint = SomeJoint(3, 0), .limits = {{.effort = 2.0}}})
          .Build();
  const RobotModel reduced =
      LockJoints(model, {model.FindBody("a").id}, model.NeutralConfiguration());
  EXPECT_EQ(reduced.limits().effort, VectorXd::Constant(1, 2.0));
  EXPECT_THROW((void)LockJoints(model, {}, VectorXd::Zero(3)), std::invalid_argument);
}

TEST(WithInertialParametersTest, IsTheInverseOfInertialParameters) {
  const RobotModel model = SomeRobot(0);
  const VectorXd parameters = 2.0 * model.InertialParameters();
  const RobotModel heavier = WithInertialParameters(model, parameters);
  EXPECT_TRUE(IsNear(heavier.InertialParameters(), parameters, 1e-14 * parameters.norm()));
  EXPECT_EQ(heavier.nv(), model.nv());
  EXPECT_THROW((void)WithInertialParameters(model, parameters.head(10)), std::invalid_argument);
}

/// The configuration in which a robot after `Reroot` has the same shape as before.
VectorXd ConfigurationAfterReroot(const RobotModel& model, const RobotModel& rerooted,
                                  const VectorXd& q) {
  VectorXd result = rerooted.NeutralConfiguration();
  for (const Body& body : rerooted.bodies().subspan(1)) {
    const Body& old = model.FindJoint(body.joint_name);
    const VectorXd old_q = q.segment(old.q_index, old.joint.nq());
    auto new_q = result.segment(body.q_index, body.joint.nq());
    if (old.name == body.name) {
      new_q = old_q;
    } else if (body.parent == BodyId::kWorld) {
      continue;  // where the robot is does not matter for its shape
    } else if (old.joint.type() == Joint::Type::kScrews) {
      new_q = old_q.reverse();
    } else if (old.joint.type() != Joint::Type::kFixed) {
      new_q = body.joint.ConfigurationFromPose(
          old.placement * old.joint.Transform(old_q).inverse() * old.placement.inverse());
    }
  }
  return result;
}

/// Whether both bodies are connected without the world.
bool AreConnected(const RobotModel& model, BodyId a, BodyId b) {
  while (model.body(a).parent != BodyId::kWorld) a = model.body(a).parent;
  return model.IsAncestor(a, b);
}

TEST(RerootTest, IsTheSameRobot) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const VectorXd q = SomeMotion(model, kTime);
    for (const BodyId root : model.Leaves()) {
      const RobotModel rerooted = Reroot(model, root);
      const BodyId new_root = rerooted.FindBody(model.body(root).name).id;
      EXPECT_EQ(rerooted.body(new_root).parent, BodyId::kWorld);

      const Kinematics<0> neutral(model);
      const Kinematics<0> rerooted_neutral(rerooted);
      const Kinematics<0> bent = KinematicsAt<0>(model, q);
      const Kinematics<0> rerooted_bent =
          KinematicsAt<0>(rerooted, ConfigurationAfterReroot(model, rerooted, q));
      for (const Body& body : model.bodies().subspan(1)) {
        const Body& other = rerooted.FindBody(body.name);
        EXPECT_EQ(other.inertia.Matrix(), body.inertia.Matrix());
        EXPECT_TRUE(IsNear(rerooted_neutral.PoseOf(other.id).matrix(),
                           neutral.PoseOf(body.id).matrix(), 1e-12));
        if (!AreConnected(model, root, body.id)) continue;
        EXPECT_TRUE(IsNear(rerooted_bent.PoseOf(other.id, new_root).matrix(),
                           bent.PoseOf(body.id, root).matrix(), 1e-12));
      }
    }
  }
}

TEST(RerootTest, JointOfTheRootKeepsItsAxes) {
  const RobotModel model =
      RobotBuilder("robot")
          .AddLink({.name = "a", .joint = SomeJoint(8, 0), .placement = SomePose(0.0, 1)})
          .AddLink(
              {.name = "b", .parent = "a", .joint = SomeJoint(1, 2), .placement = SomePose(0.0, 3)})
          .Build();
  const RobotModel rerooted = Reroot(model, model.FindBody("b").id);
  const Eigen::Vector4d q(0.1, -0.2, 0.3, 0.0);  // only this joint moves
  const Kinematics<0> before = KinematicsAt<0>(model, q);
  const Kinematics<0> after = KinematicsAt<0>(rerooted, q);
  for (const std::string name : {"a", "b"}) {
    EXPECT_TRUE(IsNear(after.PoseOf(rerooted.FindFrame(name)).matrix(),
                       before.PoseOf(model.FindFrame(name)).matrix(), 1e-14));
  }
}

TEST(RerootTest, LimitsStayWithTheirCoordinates) {
  const RobotModel model = RobotBuilder("robot")
                               .AddLink({.name = "a"})
                               .AddLink({.name = "b",
                                         .parent = "a",
                                         .joint = SomeJoint(5, 0),
                                         .limits = {{.upper = 1.0}, {.upper = 2.0}}})
                               .Build();
  const RobotModel rerooted = Reroot(model, model.FindBody("b").id);
  EXPECT_EQ(rerooted.FindBody("a").parent, rerooted.FindBody("b").id);
  EXPECT_EQ(rerooted.limits().upper, Eigen::Vector2d(2.0, 1.0));
  EXPECT_THROW((void)Reroot(model, BodyId::kWorld), std::invalid_argument);
}

TEST(AttachTest, PutsTheAttachmentOnTheMount) {
  const RobotModel arm = SomeRobot(0);
  const RobotModel gripper = SomeRobot(4, 5);
  const RobotModel robot = Attach(arm, arm.FindFrame("tool"), gripper, "gripper_");
  EXPECT_EQ(robot.num_bodies(), 15);
  EXPECT_NEAR(robot.TotalMass(), arm.TotalMass() + gripper.TotalMass(), 1e-12);

  const VectorXd q_arm = SomeMotion(arm, kTime);
  const VectorXd q_gripper = SomeMotion(gripper, kTime);
  VectorXd q(robot.nq());
  q << q_arm, q_gripper;
  const Kinematics<0> gripper_kinematics = KinematicsAt<0>(gripper, q_gripper);
  const Kinematics<0> kinematics = KinematicsAt<0>(robot, q);
  const Pose<double> mount = KinematicsAt<0>(arm, q_arm).PoseOf(arm.FindFrame("tool"));
  for (const Frame& frame : gripper.frames().subspan(1)) {
    EXPECT_TRUE(IsNear(kinematics.PoseOf(robot.FindFrame("gripper_" + frame.name)).matrix(),
                       (mount * gripper_kinematics.PoseOf(frame)).matrix(), 1e-12));
  }
  for (const Frame& frame : arm.frames()) EXPECT_TRUE(robot.HasFrame(frame.name));
  ExpectMessage<ModelError>("choose another prefix",
                            [&] { (void)Attach(arm, arm.FindFrame("tool"), gripper); });
}

// A frame of the world, like the one of a tool that is mounted without a joint
TEST(AttachTest, FramesOfTheWorldBecomeFramesOfTheMount) {
  const RobotModel arm = RobotBuilder("arm").AddLink({.name = "link"}).Build();
  const Pose<double> offset = SomePose(0.0);
  const RobotModel tool = RobotBuilder("tool").AddFrame("tip", "world", offset).Build();
  const RobotModel robot = Attach(arm, Frame(arm.FindBody("link").id, offset), tool);
  EXPECT_EQ(robot.FindFrame("tip").body, robot.FindBody("link").id);
  EXPECT_TRUE(IsNear(robot.FindFrame("tip").offset.matrix(), (offset * offset).matrix(), 1e-14));
}

TEST(ModelOperationsTest, JointsStillFollowOthers) {
  const RobotModel model = SomeRobot(kFirstRobotWithFollowers);
  const auto expect_same = [&](const RobotModel& other, const std::string& prefix = {}) {
    for (const Body& body : model.bodies()) {
      if (body.mimic.joint.empty()) continue;
      const Mimic& mimic = other.FindJoint(prefix + body.joint_name).mimic;
      EXPECT_EQ(mimic.joint, prefix + body.mimic.joint);
      EXPECT_EQ(mimic.multiplier, body.mimic.multiplier);
      EXPECT_EQ(mimic.offset, body.mimic.offset);
    }
    EXPECT_EQ(other.nv(), model.nv());
  };
  expect_same(MergeFixedJoints(model));
  expect_same(LockJoints(model, {}, model.NeutralConfiguration()));
  expect_same(WithInertialParameters(model, model.InertialParameters()));
  for (const BodyId root : model.Leaves()) expect_same(Reroot(model, root));
  expect_same(Attach(RobotModel(), BodyId::kWorld, model, "left_"), "left_");
}

TEST(LockJointsTest, BlocksAllJointsThatFollowEachOther) {
  const RobotModel model = SomeRobot(kFirstRobotWithFollowers);
  const VectorXd q = SomeMotion(model, kTime);
  for (const Body& body : model.bodies()) {
    if (body.joint.nv() != 1) continue;
    const RobotModel reduced = LockJoints(model, {body.id}, q);
    EXPECT_EQ(reduced.nv(), model.nv() - 1);
    for (const Body& other : reduced.bodies()) EXPECT_NE(other.joint.nv(), 1);
  }
}

TEST(ModelOperationsTest, BodiesHaveToBelongToTheModel) {
  const RobotModel model = SomeRobot(0);
  const RobotModel other = MergeFixedJoints(model);
  const BodyId body = other.FindBody("0").id;
  const VectorXd q = model.NeutralConfiguration();
  EXPECT_THROW((void)LockJoints(model, {body}, q), std::invalid_argument);
  EXPECT_THROW((void)Reroot(model, body), std::invalid_argument);
  EXPECT_THROW((void)Attach(model, body, other, "other_"), std::invalid_argument);
}

TEST(ModelOperationsTest, GravityStaysTheSame) {
  const Eigen::Vector3d gravity(1.0, 2.0, 3.0);
  const RobotModel model = RobotBuilder("robot").AddLink({.name = "a"}).SetGravity(gravity).Build();
  const BodyId a = model.FindBody("a").id;
  EXPECT_EQ(MergeFixedJoints(model).gravity(), gravity);
  EXPECT_EQ(LockJoints(model, {a}, VectorXd(0)).gravity(), gravity);
  EXPECT_EQ(WithInertialParameters(model, VectorXd::Zero(10)).gravity(), gravity);
  EXPECT_EQ(Reroot(model, a).gravity(), gravity);
  EXPECT_EQ(Attach(model, a, RobotModel()).gravity(), gravity);
}

}  // namespace
}  // namespace axode

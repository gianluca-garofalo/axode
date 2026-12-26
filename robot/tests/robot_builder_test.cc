#include "test_support/expect_message.h"

#include <axode/robot/inertia.h>
#include <axode/robot/joint.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace axode {
namespace {

using Eigen::Matrix3d;
using Eigen::Vector3d;
using Eigen::VectorXd;
using test_support::ExpectMessage;

const Joint kHinge = Joint::Revolute(Vector3d::UnitZ());

/// Expects that the function throws a `ModelError` whose message contains the given words.
template <typename Function>
void ExpectError(const std::string& words, const Function& function) {
  test_support::ExpectMessage<ModelError>(words, function);
}

TEST(RobotBuilderTest, SortsTheLinksDepthFirst) {
  const RobotModel model = RobotBuilder("branched")
                               .AddLink({.name = "right_hand", .parent = "right_arm"})
                               .AddLink({.name = "base", .joint = Joint::Free()})
                               .AddLink({.name = "left_arm", .parent = "base", .joint = kHinge})
                               .AddLink({.name = "right_arm", .parent = "base", .joint = kHinge})
                               .AddLink({.name = "left_hand", .parent = "left_arm"})
                               .Build();
  std::vector<std::string> names;
  for (const Body& body : model.bodies()) {
    EXPECT_EQ(&model.body(body.id), &body);
    names.push_back(body.name);
  }
  EXPECT_EQ(names, (std::vector<std::string>{"world", "base", "left_arm", "left_hand", "right_arm",
                                             "right_hand"}));
}

// A rope of many links used all memory of the stack elsewhere:
// https://github.com/google-deepmind/mujoco/commit/e8b46346
TEST(RobotBuilderTest, AcceptsLongChains) {
  constexpr int kNumLinks = 20000;
  RobotBuilder builder("rope");
  std::string parent = "world";
  for (int i = 0; i < kNumLinks; ++i) {
    const std::string name = std::to_string(i);
    builder.AddLink({.name = name, .parent = std::exchange(parent, name), .joint = kHinge});
  }
  const RobotModel model = builder.Build();
  EXPECT_EQ(model.nv(), kNumLinks);
  EXPECT_EQ(model.bodies()[1].subtree_size, kNumLinks);
  EXPECT_EQ(model.bodies().back().name, std::to_string(kNumLinks - 1));
}

TEST(RobotBuilderTest, FillsInWhatIsNotGiven) {
  const RobotModel model = RobotBuilder("robot")
                               .AddLink({.name = "a"})
                               .AddLink({.name = "b", .joint = kHinge, .joint_name = "elbow"})
                               .Build();
  const Body& a = model.FindBody("a");
  EXPECT_EQ(a.joint.type(), Joint::Type::kFixed);
  EXPECT_EQ(a.joint_name, "a_joint");
  EXPECT_EQ(a.parent, BodyId::kWorld);
  EXPECT_EQ(a.placement.matrix(), Pose<double>::Identity().matrix());
  EXPECT_EQ(a.inertia.mass(), 0.0);
  EXPECT_EQ(model.FindBody("b").joint_name, "elbow");
  EXPECT_EQ(model.limits().upper[0], DofLimits::kNone);
  EXPECT_EQ(model.gravity(), Vector3d(0.0, 0.0, -9.81));
  EXPECT_EQ(model.name(), "robot");
}

TEST(RobotBuilderTest, KeepsWhatIsGiven) {
  const Pose<double> pose(Eigen::Translation3d(1.0, 2.0, 3.0));
  const Inertia inertia = Inertia::FromOrigin(2.0, {0.1, 0.0, 0.0}, Matrix3d::Identity());
  const RobotModel model =
      RobotBuilder("robot")
          .AddLink({.name = "a", .joint = kHinge})
          .AddLink({.name = "b",
                    .parent = "a",
                    .joint = kHinge,
                    .placement = pose,
                    .inertia = inertia,
                    .limits = {{.lower = -1.0, .upper = 2.0, .velocity = 3.0, .effort = 4.0}}})
          .AddFrame("tool", "b", pose)
          .AddFrame("table", "world", pose)
          .SetGravity({0.0, -1.62, 0.0})
          .Build();
  const Body& b = model.FindBody("b");
  EXPECT_EQ(b.placement.matrix(), pose.matrix());
  EXPECT_EQ(b.inertia.Matrix(), inertia.Matrix());
  EXPECT_EQ(model.limits().lower, Eigen::Vector2d(-DofLimits::kNone, -1.0));
  EXPECT_EQ(model.limits().upper, Eigen::Vector2d(DofLimits::kNone, 2.0));
  EXPECT_EQ(model.limits().velocity, Eigen::Vector2d(DofLimits::kNone, 3.0));
  EXPECT_EQ(model.limits().effort, Eigen::Vector2d(DofLimits::kNone, 4.0));
  EXPECT_EQ(model.FindFrame("tool").body, b.id);
  EXPECT_EQ(model.FindFrame("tool").offset.matrix(), pose.matrix());
  EXPECT_EQ(model.FindFrame("table").body, BodyId::kWorld);
  EXPECT_EQ(model.gravity(), Vector3d(0.0, -1.62, 0.0));
}

TEST(RobotBuilderTest, NamesHaveToBeUnique) {
  RobotBuilder builder("robot");
  builder.AddLink({.name = "a"});
  ExpectError("'a' is used more than once", [&] { builder.AddLink({.name = "a"}); });
  ExpectError("'world' is used", [&] { builder.AddLink({.name = "world"}); });
  ExpectError("no name", [&] { builder.AddLink({.name = ""}); });
  ExpectError("already a joint 'a_joint'",
              [&] { builder.AddLink({.name = "b", .joint_name = "a_joint"}); });
  ExpectError("the name 'a' of the new frame is used more than once",
              [&] { builder.AddFrame("a", "world", Pose<double>::Identity()); });
}

TEST(RobotBuilderTest, EveryLinkHasToBeConnectedToTheWorld) {
  const auto build = [](const std::vector<Link>& links) {
    RobotBuilder builder("robot");
    for (const Link& link : links) builder.AddLink(link);
    (void)builder.Build();
  };
  ExpectError("'b': there is no parent 'c'",
              [&] { build({{.name = "a"}, {.name = "b", .parent = "c"}}); });
  ExpectError("form a loop", [&] {
    build({{.name = "a", .parent = "b"}, {.name = "b", .parent = "a"}, {.name = "c"}});
  });
  ExpectError("there is no link 'b'", [] {
    (void)RobotBuilder("robot").AddFrame("a", "b", Pose<double>::Identity()).Build();
  });
}

TEST(RobotBuilderTest, MessagesBeginWithTheContext) {
  const auto new_builder = [] { return RobotBuilder("robot", "robot.xml: "); };
  const Vector3d not_finite = Vector3d::Constant(std::nan(""));
  ExpectError("robot.xml: a link or a frame has no name", [&] { new_builder().AddLink({}); });
  ExpectError("robot.xml: the gravity is", [&] { new_builder().SetGravity(not_finite); });
  ExpectError("robot.xml: the offset of the frame 'a'", [&] {
    new_builder().AddFrame("a", "world", Pose<double>(Eigen::Translation3d(not_finite)));
  });
  ExpectError("robot.xml: link 'a': there is no parent 'b'",
              [&] { (void)new_builder().AddLink({.name = "a", .parent = "b"}).Build(); });
  ExpectError("robot.xml: link 'a': the joint", [&] {
    (void)new_builder().AddLink({.name = "a", .joint = kHinge, .mimic = {.joint = "b"}}).Build();
  });
}

TEST(RobotBuilderTest, JointsThatFollowOthersShareTheirCoordinate) {
  const RobotModel model =
      RobotBuilder("gripper")
          .AddLink({.name = "right",
                    .joint = kHinge,
                    .mimic = {.joint = "left_joint", .multiplier = -2.0, .offset = 0.5}})
          .AddLink({.name = "tip",
                    .parent = "right",
                    .joint = kHinge,
                    .mimic = {.joint = "right_joint", .multiplier = 3.0, .offset = 0.1}})
          .AddLink({.name = "other", .joint = kHinge, .limits = {{.upper = 1.0}}})
          .AddLink({.name = "left", .joint = kHinge, .limits = {{.upper = 2.0}}})
          .Build();
  EXPECT_EQ(model.nq(), 2);
  EXPECT_EQ(model.nv(), 2);
  EXPECT_EQ(model.limits().upper, Eigen::Vector2d(1.0, 2.0));
  EXPECT_EQ(model.BodyOfDof(1), model.FindBody("left").id);
  for (const std::string name : {"left", "right", "tip"}) {
    EXPECT_EQ(model.FindBody(name).q_index, 1);
    EXPECT_EQ(model.FindBody(name).v_index, 1);
  }
  EXPECT_TRUE(model.FindBody("left").mimic.joint.empty());

  const Body& right = model.FindBody("right");
  EXPECT_EQ(right.mimic.joint, "left_joint");
  EXPECT_EQ(right.mimic.multiplier, -2.0);
  EXPECT_EQ(right.mimic.offset, 0.5);
  const Body& tip = model.FindBody("tip");  // 3 (-2 q + 0.5) + 0.1
  EXPECT_EQ(tip.mimic.joint, "left_joint");
  EXPECT_DOUBLE_EQ(tip.mimic.multiplier, -6.0);
  EXPECT_DOUBLE_EQ(tip.mimic.offset, 1.6);

  // Positions and limits by the names of the joints
  VectorXd q = Eigen::Vector2d(0.3, 0.7);
  EXPECT_DOUBLE_EQ(model.JointPosition("left_joint", q), 0.7);
  EXPECT_DOUBLE_EQ(model.JointPosition("right_joint", q), -0.9);
  EXPECT_DOUBLE_EQ(model.JointPosition("tip_joint", q), -2.6);
  model.SetJointPosition("right_joint", 0.1, q);
  EXPECT_TRUE(q.isApprox(Eigen::Vector2d(0.3, 0.2)));
  model.SetJointPosition("tip_joint", -2.6, q);
  EXPECT_TRUE(q.isApprox(Eigen::Vector2d(0.3, 0.7)));

  // They are already a part of the joint and of the placement
  EXPECT_EQ(right.joint.Twists(), -2.0 * kHinge.Twists());
  const Matrix3d turned = Eigen::AngleAxisd(0.5, Vector3d::UnitZ()).toRotationMatrix();
  EXPECT_TRUE(right.placement.linear().isApprox(turned, 1e-15));
}

TEST(RobotBuilderTest, LimitsOfAJointLimitTheOnesThatFollowIt) {
  const RobotModel model =
      RobotBuilder("gripper")
          .AddLink({.name = "left",
                    .joint = kHinge,
                    .limits = {{.lower = -1.0, .upper = 3.0, .velocity = 5.0, .effort = 8.0}}})
          .AddLink({.name = "right",
                    .joint = kHinge,
                    .mimic = {.joint = "left_joint", .multiplier = -2.0, .offset = 0.5}})
          .AddLink({.name = "other", .joint = kHinge})
          .AddLink({.name = "free", .joint = Joint::Free()})
          .Build();
  const DofLimits left = model.JointLimits("left_joint");
  EXPECT_EQ(left.lower, -1.0);
  EXPECT_EQ(left.upper, 3.0);
  EXPECT_EQ(left.velocity, 5.0);
  EXPECT_EQ(left.effort, 8.0);
  const DofLimits right = model.JointLimits("right_joint");
  EXPECT_EQ(right.lower, -5.5);
  EXPECT_EQ(right.upper, 2.5);
  EXPECT_EQ(right.velocity, 10.0);
  EXPECT_EQ(right.effort, 4.0);  // the same power, v * tau
  const DofLimits other = model.JointLimits("other_joint");
  EXPECT_EQ(other.lower, -std::numeric_limits<double>::infinity());
  EXPECT_EQ(other.upper, std::numeric_limits<double>::infinity());

  VectorXd q = model.NeutralConfiguration();
  ExpectMessage("the joint 'free_joint' has 7 coordinates instead of one",
                [&] { (void)model.JointPosition("free_joint", q); });
  ExpectMessage("the joint 'free_joint' has 7", [&] { (void)model.JointLimits("free_joint"); });
  ExpectMessage("has no joint 'middle'", [&] { model.SetJointPosition("middle", 1.0, q); });
  ExpectMessage("the configuration has size 2",
                [&] { (void)model.JointPosition("left_joint", q.head(2)); });
  ExpectMessage("the configuration has size 2",
                [&] { model.SetJointPosition("left_joint", 0.0, q.head(2)); });
}

TEST(RobotBuilderTest, JointsWithTheMultiplierZeroAreFixed) {
  const RobotModel model =
      RobotBuilder("robot")
          .AddLink({.name = "a", .joint = kHinge})
          .AddLink({.name = "b",
                    .joint = Joint::Prismatic(Vector3d::UnitX()),
                    .mimic = {.joint = "a_joint", .multiplier = 0.0, .offset = 0.5}})
          .Build();
  const Body& b = model.FindBody("b");
  EXPECT_EQ(b.joint.type(), Joint::Type::kFixed);
  EXPECT_EQ(b.placement.translation(), Vector3d(0.5, 0.0, 0.0));
  EXPECT_TRUE(b.mimic.joint.empty());
}

TEST(RobotBuilderTest, ImpossibleRelationsBetweenJointsAreRejected) {
  const auto expect_error = [](const std::string& words, const std::vector<Link>& links) {
    ExpectError(words, [&] {
      RobotBuilder builder("robot");
      for (const Link& link : links) builder.AddLink(link);
      (void)builder.Build();
    });
  };
  const Link a = {.name = "a", .joint = kHinge, .mimic = {.joint = "b_joint"}};
  expect_error("link 'a': the joint follows the joint 'b_joint', which does not exist", {a});
  expect_error("link 'a': the joint follows the joint 'b_joint', which does not have one degree",
               {a, {.name = "b"}});
  expect_error("link 'b': only a joint with one degree of freedom can follow another one",
               {{.name = "b", .joint = Joint::Free(), .mimic = {.joint = "c_joint"}}});
  expect_error("have to be finite",
               {{.name = "b", .joint = kHinge, .mimic = {.joint = "c_joint", .offset = NAN}}});
  expect_error("link 'b': a joint that follows another one has no limits",
               {{.name = "b", .joint = kHinge, .limits = {{}}, .mimic = {.joint = "c_joint"}}});

  expect_error("link 'b': the joint depends on joints that form a loop",
               {{.name = "b", .joint = kHinge, .mimic = {.joint = "b_joint"}}});
  expect_error("link 'a': the joint depends on joints that form a loop",
               {a,
                {.name = "b", .joint = kHinge, .mimic = {.joint = "c_joint"}},
                {.name = "c", .joint = kHinge, .mimic = {.joint = "b_joint"}}});
  // The more fundamental mistake is reported
  expect_error("'b': there is no parent 'c'", {a, {.name = "b", .parent = "c", .joint = kHinge}});
}

TEST(RobotBuilderTest, ImpossiblePropertiesAreRejected) {
  const auto expect_error = [](const std::string& words, const Link& link) {
    ExpectError(words, [&] { RobotBuilder("robot").AddLink(link); });
  };
  const Vector3d zero = Vector3d::Zero();
  const Matrix3d identity = Matrix3d::Identity();
  Matrix3d asymmetric = identity;
  asymmetric(0, 1) = 0.1;
  expect_error("mass is negative",
               {.name = "a", .inertia = Inertia::FromOrigin(-1.0, zero, identity)});
  expect_error("not finite", {.name = "a", .inertia = Inertia::FromOrigin(NAN, zero, identity)});
  expect_error("not symmetric",
               {.name = "a", .inertia = Inertia::FromOrigin(1.0, zero, asymmetric)});
  expect_error("is no rigid transformation",
               {.name = "a", .placement = Pose<double>(Matrix3d(2.0 * identity))});
  expect_error("is no rigid transformation",
               {.name = "a", .placement = Pose<double>(Matrix3d(-identity))});
  expect_error("one limit per degree of freedom",
               {.name = "a", .joint = kHinge, .limits = {{}, {}}});
  expect_error("limits contradict each other",
               {.name = "a", .joint = kHinge, .limits = {{.lower = 1.0, .upper = 0.0}}});
}

}  // namespace
}  // namespace axode

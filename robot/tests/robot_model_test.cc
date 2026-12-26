#include "sample_robots.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/robot/inertia.h>
#include <axode/robot/joint.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace axode {
namespace {

using Eigen::Matrix3d;
using Eigen::Vector3d;
using Eigen::Vector4d;
using Eigen::VectorXd;
using test_support::IsNear;
using test_support::SomeMatrix;

const Joint kHinge = Joint::Revolute(Vector3d::UnitZ());

/// A robot with a free base, a left arm and a right one with a spherical shoulder.
RobotModel Branched() {
  return RobotBuilder("branched")
      .AddLink({.name = "base",
                .joint = Joint::Free(),
                .inertia = Inertia::FromOrigin(5.0, {0.1, 0.2, 0.3}, Matrix3d::Identity()),
                .joint_name = "floating_base"})
      .AddLink({.name = "left_arm", .parent = "base", .joint = kHinge, .joint_name = "shoulder"})
      .AddLink({.name = "left_hand", .parent = "left_arm", .joint = kHinge})
      .AddLink({.name = "right_arm", .parent = "base", .joint = Joint::Spherical()})
      .AddLink({.name = "right_hand",
                .parent = "right_arm",
                .inertia = Inertia::FromOrigin(2.0, {0.0, 0.0, 0.1}, Matrix3d::Identity())})
      .AddLink({.name = "finger", .parent = "right_hand", .joint = kHinge})
      .AddFrame("tip", "finger", Pose<double>(Eigen::Translation3d(0.0, 0.0, 0.1)))
      .Build();
}

/// The message of the error that the function throws.
template <typename Function>
std::string ErrorOf(const Function& function) {
  try {
    function();
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return "";
}

TEST(RobotModelTest, ContainsNothingButTheWorldByDefault) {
  const RobotModel model;
  EXPECT_EQ(model.num_bodies(), 0);
  EXPECT_EQ(model.bodies().size(), 1U);
  EXPECT_EQ(model.FindFrame("world").body, BodyId::kWorld);
  EXPECT_EQ(model.NeutralConfiguration().size(), 0);
  EXPECT_EQ(model.TotalMass(), 0.0);
  EXPECT_TRUE(model.Leaves().empty());
}

TEST(RobotModelTest, CopiesShareTheirData) {
  const RobotModel model = Branched();
  const RobotModel copy = model;  // NOLINT(performance-unnecessary-copy-initialization)
  EXPECT_EQ(&copy.name(), &model.name());
  EXPECT_EQ(copy, model);
  EXPECT_NE(copy, Branched());
}

// A class takes a model, moves it into a member, and makes its calculations with the argument
TEST(RobotModelTest, CanBeUsedAfterItWasMoved) {
  RobotModel model = Branched();  // NOLINT(misc-const-correctness)
  const RobotModel first = std::move(model);
  EXPECT_EQ(model, first);  // NOLINT(bugprone-use-after-move)
  RobotModel second;
  second = std::move(model);
  EXPECT_EQ(model, second);  // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(model.name(), "branched");
  static_assert(std::is_nothrow_move_constructible_v<RobotModel>);
  static_assert(std::is_nothrow_move_assignable_v<RobotModel>);
}

TEST(RobotModelTest, LoopsCanUseATemporaryModel) {
  std::vector<std::string> names;
  for (const Body& body : Branched().bodies()) names.push_back(body.name);
  EXPECT_EQ(names, (std::vector<std::string>{"world", "base", "left_arm", "left_hand", "right_arm",
                                             "right_hand", "finger"}));
  names.clear();
  for (const Frame& frame : Branched().frames()) names.push_back(frame.name);
  EXPECT_EQ(names, (std::vector<std::string>{"world", "base", "left_arm", "left_hand", "right_arm",
                                             "right_hand", "finger", "tip"}));
}

TEST(RobotModelTest, BodiesKnowWhereTheirCoordinatesAre) {
  const RobotModel model = Branched();
  EXPECT_EQ(model.num_bodies(), 6);
  EXPECT_EQ(model.nq(), 7 + 1 + 1 + 4 + 1);
  EXPECT_EQ(model.nv(), 6 + 1 + 1 + 3 + 1);
  const Body& right_arm = model.FindBody("right_arm");
  EXPECT_EQ(right_arm.q_index, 9);
  EXPECT_EQ(right_arm.v_index, 8);
  for (int dof = 8; dof < 11; ++dof) EXPECT_EQ(model.BodyOfDof(dof), right_arm.id);
  EXPECT_THROW((void)model.BodyOfDof(-1), std::invalid_argument);
  EXPECT_THROW((void)model.BodyOfDof(12), std::invalid_argument);
}

TEST(RobotModelTest, BodiesKnowTheirModel) {
  const RobotModel model = Branched();
  const RobotModel other = Branched();  // the same description, but not the same model
  const Body& arm = model.FindBody("left_arm");
  EXPECT_EQ(arm.id.number(), 2);
  EXPECT_EQ(other.FindBody("left_arm").id.number(), 2);
  EXPECT_NE(other.FindBody("left_arm").id, arm.id);
  EXPECT_EQ(RobotModel(model).FindBody("left_arm").id, arm.id);
  EXPECT_EQ(other.body(BodyId::kWorld).id, model.body(BodyId()).id);

  test_support::ExpectMessage("use FindBody or FindFrame of this one",
                              [&] { (void)other.body(arm.id); });
  EXPECT_THROW((void)other.IsAncestor(arm.id, BodyId::kWorld), std::invalid_argument);
  EXPECT_THROW((void)other.IsAncestor(BodyId::kWorld, arm.id), std::invalid_argument);
}

TEST(RobotModelTest, SubtreesConsistOfConsecutiveBodies) {
  const RobotModel model = Branched();
  const auto id = [&](const std::string& name) { return model.FindBody(name).id; };
  EXPECT_EQ(model.body(BodyId::kWorld).subtree_size, 7);
  EXPECT_EQ(model.FindBody("left_arm").subtree_size, 2);
  EXPECT_EQ(model.FindBody("finger").subtree_size, 1);
  EXPECT_TRUE(model.IsAncestor(id("right_arm"), id("finger")));
  EXPECT_TRUE(model.IsAncestor(id("finger"), id("finger")));
  EXPECT_FALSE(model.IsAncestor(id("finger"), id("right_arm")));
  EXPECT_FALSE(model.IsAncestor(id("left_arm"), id("finger")));
  EXPECT_EQ(model.Leaves(), (std::vector<BodyId>{id("left_hand"), id("finger")}));
}

TEST(RobotModelTest, ThingsAreFoundByTheirNames) {
  const RobotModel model = Branched();
  EXPECT_EQ(model.FindBody("left_arm").name, "left_arm");
  EXPECT_EQ(model.FindJoint("shoulder").name, "left_arm");
  EXPECT_EQ(model.FindFrame("tip").body, model.FindBody("finger").id);
  EXPECT_EQ(model.FindFrame("finger").body, model.FindBody("finger").id);
  EXPECT_TRUE(model.HasFrame("world"));
  EXPECT_FALSE(model.HasFrame("nose"));
}

TEST(RobotModelTest, MessageForAnUnknownNameListsTheNamesThatExist) {
  const RobotModel model = Branched();
  EXPECT_EQ(ErrorOf([&] { (void)model.FindBody("nose"); }),
            "the robot 'branched' has no body 'nose'; there is 'world' 'base' 'left_arm' "
            "'left_hand' 'right_arm' 'right_hand' 'finger'");
  EXPECT_EQ(ErrorOf([&] { (void)model.FindBody("tip"); }),
            "the robot 'branched' has no body 'tip', but a frame with this name; use FindFrame. It "
            "is fixed to the body 'finger'");
  EXPECT_EQ(ErrorOf([&] { (void)model.FindJoint(""); }),
            "the robot 'branched' has no joint ''; there is 'floating_base' 'shoulder' "
            "'left_hand_joint' 'right_arm_joint' 'right_hand_joint' 'finger_joint'");
  EXPECT_NE(ErrorOf([&] { (void)model.FindFrame("nose"); }).find("'tip'"), std::string::npos);

  RobotBuilder builder("snake");
  for (int i = 0; i < 100; ++i) builder.AddLink({.name = std::to_string(i)});
  EXPECT_EQ(ErrorOf([&] { (void)builder.Build().FindBody("tip"); }),
            "the robot 'snake' has no body 'tip'");
}

TEST(RobotModelTest, PhysicalPropertiesOfAllBodies) {
  const RobotModel model = Branched();
  EXPECT_EQ(model.TotalMass(), 7.0);
  const VectorXd parameters = model.InertialParameters();
  ASSERT_EQ(parameters.size(), 60);
  EXPECT_EQ(parameters.head<10>(), model.FindBody("base").inertia.Parameters());
  const Body& hand = model.FindBody("right_hand");
  EXPECT_EQ(hand.parameter_index, 40);
  EXPECT_EQ(parameters.segment<10>(hand.parameter_index), hand.inertia.Parameters());
}

TEST(RobotModelTest, ConfigurationsConsistOfThoseOfTheJoints) {
  const RobotModel model = Branched();
  VectorXd neutral(14);
  neutral << 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0;
  EXPECT_EQ(model.NeutralConfiguration(), neutral);

  std::mt19937 generator(1);
  const VectorXd q = model.RandomConfiguration(generator);
  const VectorXd v = SomeMatrix(0.0, model.nv(), 1);
  VectorXd moved(model.nq());
  model.Integrate(q, v, 0.5, moved);
  const Body& arm = model.FindBody("right_arm");
  EXPECT_EQ(moved.segment<4>(arm.q_index),
            arm.joint.Integrate(q.segment<4>(arm.q_index), 0.5 * v.segment<3>(arm.v_index)));
  VectorXd difference(model.nv());
  model.Difference(q, moved, difference);
  EXPECT_TRUE(IsNear(difference, 0.5 * v, 1e-13));

  VectorXd longer = q;
  longer.segment<4>(arm.q_index) *= 1.1;
  model.Normalize(longer);
  EXPECT_TRUE(IsNear(longer, q, 1e-14));
}

// A joint that follows another one shares its coordinate, which must not change twice
TEST(RobotModelTest, ResultsCanTakeThePlaceOfTheArguments) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const VectorXd q = Normalized(model, SomeMotion(model, kTime));
    const VectorXd v = SomeMatrix(0.0, model.nv(), 1, seed);
    VectorXd expected(model.nq());
    model.Integrate(q, v, 0.3, expected);
    VectorXd actual = q;
    model.Integrate(actual, v, 0.3, actual);
    EXPECT_EQ(actual, expected);
    if (model.nq() > model.nv()) continue;
    actual = q;
    model.Difference(actual, expected, actual);
    EXPECT_TRUE(IsNear(actual, 0.3 * v, 1e-13));
  }
}

TEST(RobotModelTest, ConfigurationsOfAWrongSizeAreRejected) {
  const RobotModel model = Branched();
  VectorXd q = model.NeutralConfiguration();
  VectorXd v = VectorXd::Zero(model.nv());
  EXPECT_THROW(model.Integrate(v, v, 1.0, q), std::invalid_argument);
  EXPECT_THROW(model.Integrate(q, q, 1.0, q), std::invalid_argument);
  EXPECT_THROW(model.Integrate(q, v, 1.0, v), std::invalid_argument);
  EXPECT_THROW(model.Difference(v, q, v), std::invalid_argument);
  EXPECT_THROW(model.Difference(q, v, v), std::invalid_argument);
  EXPECT_THROW(model.Difference(q, q, q), std::invalid_argument);
  EXPECT_THROW(model.Normalize(v), std::invalid_argument);
  VectorXd zeros = VectorXd::Zero(model.nq());
  EXPECT_THROW(model.Normalize(zeros), std::invalid_argument);
}

TEST(RobotModelTest, RandomConfigurationsRespectTheLimits) {
  const RobotModel model =
      RobotBuilder("limited")
          .AddLink({.name = "a", .joint = kHinge, .limits = {{.lower = 0.2, .upper = 0.3}}})
          .AddLink({.name = "b", .joint = kHinge, .limits = {{.lower = 10.0}}})
          .AddLink({.name = "c", .joint = kHinge, .limits = {{.upper = -10.0}}})
          .AddLink({.name = "d", .joint = kHinge})
          .Build();
  constexpr double kTurn = 2.0 * std::numbers::pi;
  const Vector4d lower(0.2, 10.0, -10.0 - kTurn, -0.5 * kTurn);
  const Vector4d upper(0.3, 10.0 + kTurn, -10.0, 0.5 * kTurn);
  std::mt19937 generator(5);
  Vector4d smallest = upper;
  Vector4d largest = lower;
  for (int i = 0; i < 1000; ++i) {
    const VectorXd q = model.RandomConfiguration(generator);
    smallest = smallest.cwiseMin(q);
    largest = largest.cwiseMax(q);
  }
  // They use the whole range, but nothing beyond it
  EXPECT_GE((smallest - lower).minCoeff(), 0.0);
  EXPECT_GE((upper - largest).minCoeff(), 0.0);
  EXPECT_LE(((smallest - lower).array() / (upper - lower).array()).maxCoeff(), 0.02);
  EXPECT_LE(((upper - largest).array() / (upper - lower).array()).maxCoeff(), 0.02);
}

TEST(RobotModelTest, RandomOrientationsAreUniformlyDistributed) {
  const RobotModel model = Branched();
  const int index = model.FindBody("right_arm").q_index;
  std::mt19937 generator(5);
  constexpr int kCount = 10000;
  Eigen::Matrix4d second_moment = Eigen::Matrix4d::Zero();
  for (int i = 0; i < kCount; ++i) {
    const Vector4d x = model.RandomConfiguration(generator).segment<4>(index);
    EXPECT_NEAR(x.norm(), 1.0, 1e-14);
    second_moment += x * x.transpose() / kCount;
  }
  EXPECT_TRUE(IsNear(second_moment, 0.25 * Eigen::Matrix4d::Identity(), 0.02));
}

}  // namespace
}  // namespace axode

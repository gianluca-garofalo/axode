#include <axode/robot/graphviz.h>
#include <axode/robot/joint.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace axode {
namespace {

TEST(GraphvizTest, ShowsBodiesAndJoints) {
  const Joint hinge = Joint::Revolute(Eigen::Vector3d::UnitX());
  const RobotModel model =
      RobotBuilder("my \"robot\"")
          .AddLink({.name = "base", .joint = Joint::Free()})
          .AddLink({.name = "arm", .parent = "base", .joint_name = "shoulder"})
          .AddLink({.name = "left", .parent = "arm", .joint = hinge})
          .AddLink(
              {.name = "right", .parent = "arm", .joint = hinge, .mimic = {.joint = "left_joint"}})
          .Build();
  constexpr const char* kExpected = R"dot(digraph "my \"robot\"" {
  "world";
  "base";
  "arm";
  "left";
  "right";
  "world" -> "base" [label="base_joint (6)"];
  "base" -> "arm" [label="shoulder (0)"];
  "arm" -> "left" [label="left_joint (1)"];
  "arm" -> "right" [label="right_joint (follows left_joint)"];
}
)dot";
  EXPECT_EQ(ToGraphviz(model), kExpected);
}

}  // namespace
}  // namespace axode

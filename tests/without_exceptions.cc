#include <axode/control/capsule.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/urdf/urdf.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <exception>

#ifdef __cpp_exceptions
#error "this file has to be compiled without exceptions"
#endif

namespace axode {
namespace {

using Eigen::Vector2d;

constexpr const char* kSlider = R"(<robot name="slider">
  <link name="rail"/>
  <link name="cart"/>
  <joint name="motor" type="prismatic">
    <parent link="rail"/>
    <child link="cart"/>
    <axis xyz="1 0 0"/>
    <limit lower="-0.5" upper="0.5"/>
  </joint>
</robot>)";

TEST(WithoutExceptionsTest, RobotsWorkAsUsual) {
  const RobotModel model = ParseUrdf(kSlider);
  Kinematics<0> kinematics(model);
  kinematics.Update(Eigen::Vector<double, 1>(0.3));
  EXPECT_EQ(kinematics.PoseOf(model.FindFrame("cart")).translation().x(), 0.3);
}

TEST(WithoutExceptionsTest, WritesTheMessageAndEndsTheProgram) {
  const RobotModel model = ParseUrdf(kSlider);
  EXPECT_DEATH((void)EncloseInCapsule({}), "EncloseInCapsule: there are no points\n");
  EXPECT_DEATH(Kinematics<0>(model).Update(Vector2d(0.1, 0.2)), "has size 2 instead of 1\n");
  EXPECT_DEATH((void)model.FindFrame("hand"), "'slider' .*'hand'.*\n");
  EXPECT_DEATH(RobotBuilder("arm").AddLink({.name = "", .parent = "world"}),
               "a link or a frame has no name\n");
  EXPECT_DEATH((void)ParseUrdf("<robot>\n<link/></robot>"),
               "URDF, line 2: <link> needs the attribute 'name'\n");
  EXPECT_DEATH((void)ParseUrdf("<robot>"), "URDF, line 1: the XML is not valid, .*\n");
  EXPECT_DEATH((void)LoadUrdf("/no/such/file"), "the file '/no/such/file' cannot be read\n");
}

TEST(WithoutExceptionsTest, CallsTheTerminateHandlerOfTheProgram) {
  const auto read_after_installing_handler = [] {
    std::set_terminate([] {
      (void)std::fputs("the robot stops\n", stderr);
      std::_Exit(3);
    });
    (void)ParseUrdf("<table/>");
  };
  EXPECT_EXIT(read_after_installing_handler(), testing::ExitedWithCode(3),
              "URDF, line 1: there is no <robot>\nthe robot stops\n");
}

}  // namespace
}  // namespace axode

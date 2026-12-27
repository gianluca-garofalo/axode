#include "test_support/is_near.h"

#include <axode/robot/inertia.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/urdf/urdf.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <clocale>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <locale>
#include <random>
#include <string>

namespace axode {
namespace {

using Eigen::AngleAxisd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using test_support::IsNear;

/// A robot with every type of joint.
constexpr const char* kEverything = R"(<?xml version="1.0"?>
<robot name="everything">
  <link name="base">
    <inertial>
      <origin xyz="0.1 0.2 0.3" rpy="0 0 1.5707963267948966"/>
      <mass value="2"/>
      <inertia ixx="1" iyy="2" izz="2.5" ixy="0.1" ixz="0.2" iyz="0.3"/>
    </inertial>
  </link>
  <link name="flange">
    <inertial> <mass value="1"/> <inertia ixx="1" iyy="1" izz="1"/> </inertial>
  </link>
  <link name="arm"/> <link name="slider"/> <link name="wheel"/> <link name="ball"/>
  <link name="puck"/>
  <joint name="weld" type="fixed">
    <parent link="base"/> <child link="flange"/> <origin xyz="0 0 1"/> <axis xyz="0 0 0"/>
  </joint>
  <joint name="shoulder" type="revolute">
    <parent link="flange"/> <child link="arm"/>
    <origin xyz="0 0 0.5" rpy="0.1 0.2 0.3"/> <axis xyz="0 2 0"/>
    <limit lower="-1" upper="2" velocity="3" effort="40"/>
  </joint>
  <joint name="rail" type="prismatic">
    <parent link="arm"/> <child link="slider"/> <limit upper="0.5"/>
  </joint>
  <joint name="axle" type="continuous">
    <parent link="slider"/> <child link="wheel"/> <axis xyz="0 0 1"/>
    <limit lower="0" upper="0" velocity="5" effort="6"/>
  </joint>
  <joint name="air" type="floating"> <parent link="base"/> <child link="ball"/> </joint>
  <joint name="ice" type="planar">
    <parent link="base"/> <child link="puck"/> <axis xyz="0 0 1"/>
  </joint>
</robot>)";

TEST(UrdfTest, ReadsTheTree) {
  const RobotModel model = ParseUrdf(kEverything, {.merge_fixed_joints = false});
  EXPECT_EQ(model.name(), "everything");
  EXPECT_EQ(ParseUrdf("<robot> <link name=\"a\"/> </robot>").name(), "");  // it is optional
  EXPECT_EQ(model.num_bodies(), 7);
  EXPECT_EQ(model.nv(), 1 + 1 + 1 + 6 + 3);
  const Body& arm = model.FindJoint("shoulder");
  EXPECT_EQ(arm.name, "arm");
  EXPECT_EQ(arm.parent, model.FindBody("flange").id);
  EXPECT_EQ(model.FindBody("ball").joint.type(), Joint::Type::kFree);
  EXPECT_EQ(model.FindBody("base").joint.type(), Joint::Type::kFixed);
}

// Other programs sort by name: https://github.com/stack-of-tasks/pinocchio/issues/379
TEST(UrdfTest, NumbersTheJointsInTheOrderOfTheFile) {
  const RobotModel model = ParseUrdf(R"(<robot name="r">
    <link name="a_finger"/> <link name="left"/> <link name="right"/> <link name="torso"/>
    <joint name="z" type="revolute"> <parent link="torso"/> <child link="right"/> </joint>
    <joint name="y" type="revolute"> <parent link="torso"/> <child link="left"/> </joint>
    <joint name="x" type="revolute"> <parent link="right"/> <child link="a_finger"/> </joint>
    </robot>)");
  EXPECT_EQ(model.FindJoint("z").v_index, 0);
  EXPECT_EQ(model.FindJoint("x").v_index, 1);  // the whole branch comes before the next one
  EXPECT_EQ(model.FindJoint("y").v_index, 2);
}

TEST(UrdfTest, ReadsInertias) {
  const RobotModel model = ParseUrdf(kEverything, {.merge_fixed_joints = false});
  const Inertia& inertia = model.FindBody("base").inertia;
  EXPECT_EQ(inertia.mass(), 2.0);
  EXPECT_TRUE(IsNear(inertia.CenterOfMass(), Vector3d(0.1, 0.2, 0.3), 1e-14));
  // Its axes are turned by 90 degrees: its x-axis is the y-axis of the link
  Eigen::Matrix3d expected;
  expected << 2.0, -0.1, -0.3,  //
      -0.1, 1.0, 0.2,           //
      -0.3, 0.2, 2.5;
  EXPECT_TRUE(IsNear(inertia.InertiaAboutCenterOfMass(), expected, 1e-14));
  EXPECT_EQ(model.FindBody("wheel").inertia.mass(), 0.0);
}

TEST(UrdfTest, ReadsPlacementsAndAxes) {
  const RobotModel model = ParseUrdf(kEverything);
  VectorXd q = model.NeutralConfiguration();
  q[model.FindJoint("shoulder").q_index] = 0.7;
  q[model.FindJoint("rail").q_index] = 0.4;  // along the x-axis, unless the file says otherwise
  Kinematics<0> kinematics(model);
  kinematics.Update(q);
  const Pose<double> pose = kinematics.PoseOf(model.FindFrame("slider"));
  // Roll, pitch and yaw are rotations about fixed axes, so the last factor is the first rotation
  const Eigen::Matrix3d expected =
      (AngleAxisd(0.3, Vector3d::UnitZ()) * AngleAxisd(0.2, Vector3d::UnitY()) *
       AngleAxisd(0.1, Vector3d::UnitX()) * AngleAxisd(0.7, Vector3d::UnitY()))
          .toRotationMatrix();
  EXPECT_TRUE(IsNear(pose.linear(), expected, 1e-14));
  EXPECT_TRUE(IsNear(pose.translation(),
                     Vector3d(0.0, 0.0, 1.5) + expected * Vector3d(0.4, 0.0, 0.0), 1e-14));
}

TEST(UrdfTest, ReadsLimits) {
  const RobotModel model = ParseUrdf(kEverything);
  constexpr double kNone = DofLimits::kNone;
  // Shoulder, rail and axle
  EXPECT_EQ(model.limits().lower.head<3>(), Vector3d(-1.0, 0.0, -kNone));
  EXPECT_EQ(model.limits().upper.head<3>(), Vector3d(2.0, 0.5, kNone));
  EXPECT_EQ(model.limits().velocity.head<3>(), Vector3d(3.0, kNone, 5.0));
  EXPECT_EQ(model.limits().effort.head<3>(), Vector3d(40.0, kNone, 6.0));
}

/// A joint in line 2 that connects the links a and b, in the given version of the format.
std::string OneJoint(const std::string& version, const std::string& type,
                     const std::string& content) {
  return R"(<robot name="r" version=")" + version + R"("> <link name="a"/> <link name="b"/>
    <joint name="j" type=")" +
         type + R"("> <parent link="a"/> <child link="b"/>
    )" + content +
         "</joint> </robot>";
}

TEST(UrdfTest, OrientationsCanBeQuaternionsSinceVersion11) {
  for (const std::string version : {"1.1", "1.2"}) {
    const RobotModel model =
        ParseUrdf(OneJoint(version, "fixed", R"(<origin xyz="1 2 3" quat_xyzw="0 0 3 4"/>)"));
    const Pose<double> expected = Eigen::Translation3d(1.0, 2.0, 3.0) *
                                  AngleAxisd(2.0 * std::atan2(3.0, 4.0), Vector3d::UnitZ());
    EXPECT_TRUE(IsNear(model.FindFrame("b").offset.matrix(), expected.matrix(), 1e-14));
  }
}

TEST(UrdfTest, MergesLinksThatAreFixedToEachOther) {
  const RobotModel model = ParseUrdf(kEverything, {.root_joint = Joint::Free()});
  EXPECT_EQ(model.num_bodies(), 6);
  EXPECT_EQ(model.nv(), 6 + 12);
  EXPECT_EQ(model.FindBody("base").inertia.mass(), 3.0);
  EXPECT_EQ(model.FindFrame("flange").body, model.FindBody("base").id);
}

// Gave NaN elsewhere: https://github.com/gazebosim/sdformat/issues/105
TEST(UrdfTest, LinksThatAreFixedToEachOtherNeedNoMass) {
  const RobotModel model = ParseUrdf(OneJoint("1.0", "fixed", ""), {.root_joint = Joint::Free()});
  EXPECT_EQ(model.num_bodies(), 1);
  EXPECT_EQ(model.FindBody("a").inertia.mass(), 0.0);
  EXPECT_EQ(model.FindBody("a").inertia.rotational_inertia(), Eigen::Matrix3d::Zero());
}

TEST(UrdfTest, ALinkCalledWorldIsTheWorld) {
  constexpr const char* kText = R"(<robot name="r"> <link name="world"/> <link name="a"/>
    <joint name="j" type="revolute"> <parent link="world"/> <child link="a"/> </joint> </robot>)";
  const RobotModel model = ParseUrdf(kText);
  EXPECT_EQ(model.num_bodies(), 1);
  EXPECT_EQ(model.limits().upper[0], DofLimits::kNone);
  EXPECT_THROW((void)ParseUrdf(kText, {.root_joint = Joint::Free()}), ModelError);
}

TEST(UrdfTest, TheJointOfTheRootNeverHasTheNameOfAnotherJoint) {
  const auto robot_with = [](const std::string& joint) {
    return ParseUrdf(
        R"(<robot name="r"> <link name="base"/> <link name="a"/> <joint name=")" + joint +
        R"(" type="revolute"> <parent link="base"/> <child link="a"/> </joint> </robot>)");
  };
  EXPECT_EQ(robot_with("base_joint").FindJoint("root_joint").name, "base");
  EXPECT_EQ(robot_with("root_joint").FindJoint("root_joint").name, "a");
}

// Moved in another direction elsewhere: https://github.com/RobotLocomotion/drake/issues/20095
TEST(UrdfTest, PlanarJointsStayInThePlaneAcrossTheirAxis) {
  const RobotModel model = ParseUrdf(OneJoint("1.0", "planar", R"(<axis xyz="0 1 0"/>)"));
  const auto twists = model.FindBody("b").joint.Twists();
  EXPECT_EQ(twists.row(1), Eigen::RowVector3d::Zero());
  EXPECT_EQ(twists.col(2).tail<3>(), Vector3d::UnitY());
}

/// The numbers of a language in which one half is written 0,5.
class DecimalComma : public std::numpunct<char> {
 protected:
  // NOLINTNEXTLINE(readability-identifier-naming)
  [[nodiscard]] char do_decimal_point() const override { return ','; }
};

TEST(UrdfTest, NumbersCanBeWrittenInDifferentWays) {
  const RobotModel model =
      ParseUrdf(OneJoint("1.0", "fixed", "<origin xyz=\" +1.50e+0\t-.25  \r\n 4.E-1 \"/>"));
  EXPECT_EQ(model.FindFrame("b").offset.translation(), Vector3d(1.5, -0.25, 0.4));
}

// Lost its sign elsewhere: https://github.com/petercorke/robotics-toolbox-python/issues/1011
TEST(UrdfTest, OnlyTheDirectionOfAnAxisMatters) {
  // Even if the square of its length is too large for a number, as in a file that was damaged
  for (const std::string exponent : {"e-5", "e0", "e200"}) {
    const std::string content = "<axis xyz=\"0 -3" + exponent + " 4" + exponent +
                                "\"/> <origin quat_xyzw=\"0 0 1" + exponent + " 0\"/>";
    const RobotModel turning = ParseUrdf(OneJoint("1.1", "revolute", content));
    const RobotModel sliding = ParseUrdf(OneJoint("1.1", "prismatic", content));
    const Body& body = turning.FindBody("b");
    const Vector3d axis(0.0, -0.6, 0.8);
    EXPECT_TRUE(IsNear(body.joint.Twists().col(0).tail<3>(), axis, 1e-15));
    EXPECT_TRUE(IsNear(sliding.FindBody("b").joint.Twists().col(0).head<3>(), axis, 1e-15));
    EXPECT_EQ(body.placement.linear().diagonal(), Vector3d(-1.0, -1.0, 1.0));
  }
}

// Others need a line break at the end, or leave the names of extensions in the file:
// https://github.com/robotology/idyntree/issues/523, https://github.com/ros/xacro/issues/144
TEST(UrdfTest, XmlCanBeWrittenInDifferentWays) {
  const std::string name = "T\xC3\xBCr 1";  // with an umlaut in UTF-8 and a space
  const std::string link = "<link name='" + name + "'/>";
  for (const std::string& text : {
           "\xEF\xBB\xBF<robot name='r'>" + link + "</robot>",  // with a byte order mark
           "<?xml version='1.0' encoding='UTF-8'?>\r\n<!-- <robot> -->\r\n<robot name='r'>\r\n" +
               link + "\r\n</robot>\r\n",
           "<!DOCTYPE robot [<!ENTITY a 'b'>]> <robot name='r'>" + link + "</robot>",
           "<robot name='r' xmlns='http://ros.org' xmlns:xacro='http://ros.org/xacro'> text "
           "<![CDATA[<link/>]]> <!-- <xacro:arm/> -->" +
               link + "</robot>",
       }) {
    EXPECT_NO_THROW((void)ParseUrdf(text).FindBody(name)) << text;
  }
}

// 3.141 became 3 elsewhere: https://github.com/ros/urdfdom/issues/119
TEST(UrdfTest, NumbersDoNotDependOnTheLanguageOfTheUser) {
  const std::locale previous =
      std::locale::global(std::locale(std::locale::classic(), new DecimalComma));
  // The functions of C have a language of their own, which stays the same if this one is missing
  for (const char* const name : {"de_DE.UTF-8", "de-DE", "C"}) {
    (void)std::setlocale(LC_NUMERIC, name);  // NOLINT(concurrency-mt-unsafe)
    EXPECT_EQ(ParseUrdf(kEverything).limits().upper[1], 0.5) << name;
  }
  std::locale::global(previous);
}

// --- Mistakes -----------------------------------------------------------------------------------

/// The message of the error that a function throws.
template <typename Function>
std::string MessageOf(const Function& function) {
  try {
    function();
  } catch (const ModelError& error) {
    return error.what();
  }
  return "none";
}

/// The message for a robot that consists of the given text, which begins in line 2.
std::string MessageFor(const std::string& content, const UrdfOptions& options = {}) {
  return MessageOf(
      [&] { (void)ParseUrdf("<robot name=\"r\">\n" + content + "\n</robot>", options); });
}

/// The same for a joint in line 3 that connects the links a and b.
std::string MessageForJoint(const std::string& type, const std::string& content,
                            const UrdfOptions& options = {}) {
  return MessageFor("<link name=\"a\"/> <link name=\"b\"/>\n<joint name=\"j\" type=\"" + type +
                        "\"> <parent link=\"a\"/> <child link=\"b\"/>\n" + content + "</joint>",
                    options);
}

TEST(UrdfTest, MessagesSayWhatIsWrongAndWhere) {
  EXPECT_EQ(MessageForJoint("screw", ""), "URDF, line 3: <joint> 'j' has the unknown type 'screw'");
  EXPECT_EQ(MessageForJoint("", ""), "URDF, line 3: <joint> 'j' needs the attribute 'type'");
  for (const std::string axis : {"0 0 0", "0 0 1e-10"}) {
    EXPECT_EQ(MessageForJoint("revolute", "<axis xyz=\"" + axis + "\"/>"),
              "URDF, line 4: <axis> must not be zero");
  }
  for (const std::string axis : {"0 1", "0 0 1 1", "0 0 one", "0 0 nan", "0 0 1e999", "0 0 1e",
                                 "0 0 1,5", "0 0 +-1", "0 0-1", "0 0-1 0"}) {
    EXPECT_EQ(MessageForJoint("revolute", "<axis xyz=\"" + axis + "\"/>"),
              "URDF, line 4: <axis> has the attribute 'xyz' with the value '" + axis +
                  "' instead of 3 finite number(s)");
  }
  EXPECT_EQ(MessageForJoint("revolute", R"(<limit lower="1" upper="-1"/>)"),
            "URDF, line 4: <limit> has a lower limit above the upper one");
  EXPECT_EQ(MessageForJoint("revolute", R"(<limit effort="-1"/>)"),
            "URDF, line 4: <limit> has a negative 'effort'");
  EXPECT_EQ(MessageForJoint("revolute", R"(<limit effort="1" velocity="-1"/>)"),
            "URDF, line 4: <limit> has a negative 'velocity'");

  EXPECT_EQ(MessageFor(R"(<link name="a"> <inertial> <mass value="1"/> </inertial> </link>)"),
            "URDF, line 2: <inertial> needs <mass> and <inertia>");
  EXPECT_EQ(MessageFor(R"(<link name="a"> <inertial> <mass value="-1"/>
                          <inertia ixx="1" iyy="1" izz="1"/> </inertial> </link>)"),
            "URDF, line 2: <mass> must not be negative");
}

// Found by damaging a file at random: in a debug build, an assertion of Eigen ended the program
TEST(UrdfTest, EveryMomentOfInertiaIsNecessary) {
  const auto message_for = [](const std::string& attributes) {
    return MessageFor(R"(<link name="a"> <inertial> <mass value="1"/> <inertia )" + attributes +
                      "/> </inertial> </link>");
  };
  EXPECT_EQ(message_for(""), "URDF, line 2: <inertia> needs the attribute 'ixx'");
  EXPECT_EQ(message_for(R"(ixx="1" izz="1")"), "URDF, line 2: <inertia> needs the attribute 'iyy'");
  EXPECT_EQ(message_for(R"(ixx="1" iyy="1" izz="1" iyz="?")"),
            "URDF, line 2: <inertia> has the attribute 'iyz' with the value '?' instead of 1 "
            "finite number(s)");
  EXPECT_EQ(message_for(R"(ixx="1" iyy="1" izz="1")"), "none");
}

TEST(UrdfTest, MisspelledNamesAreRejected) {
  EXPECT_EQ(MessageFor("<link name=\"a\">\n<inertail/> </link>"),
            "URDF, line 3: <inertail> is unknown; did you mean <inertial>?");
  EXPECT_EQ(MessageForJoint("fixed", R"(<origin xzy="0 0 1"/>)"),
            "URDF, line 4: <origin> has the unknown attribute 'xzy'; did you mean 'xyz'?");

  const auto meant = [](const std::string& message) {
    const std::string question = "did you mean ";
    const std::size_t begin = message.find(question);
    return begin == std::string::npos ? message : message.substr(begin + question.size());
  };
  EXPECT_EQ(meant(MessageFor(R"(<Link name="a"/>)")), "<link>?");
  EXPECT_EQ(meant(MessageFor(R"(<link name="a"/> <joints/>)")), "<joint>?");
  EXPECT_EQ(meant(MessageFor(R"(<link nmae="a"/>)")), "'name'?");
  EXPECT_EQ(meant(MessageFor(R"(<link name="a"> <inertia/> </link>)")), "<inertial>?");
  const auto meant_in_inertial = [&](const std::string& content) {
    return meant(MessageFor(R"(<link name="a"> <inertial> )" + content + "</inertial> </link>"));
  };
  EXPECT_EQ(meant_in_inertial(R"(<mas value="1"/>)"), "<mass>?");
  EXPECT_EQ(meant_in_inertial(R"(<mass val="1"/> <inertia/>)"), "'value'?");
  EXPECT_EQ(meant_in_inertial(R"(<mass value="1"/> <inertia iyx="0"/>)"), "'ixy'?");
  const auto meant_in_joint = [&](const std::string& content) {
    return meant(MessageForJoint("revolute", content));
  };
  EXPECT_EQ(meant_in_joint(R"(<orgin xyz="0 0 1"/>)"), "<origin>?");
  EXPECT_EQ(meant_in_joint("<axes/>"), "<axis>?");
  EXPECT_EQ(meant_in_joint(R"(<axis XYZ="0 0 1"/>)"), "'xyz'?");
  EXPECT_EQ(meant_in_joint(R"(<origin ryp="0 0 1"/>)"), "'rpy'?");
  EXPECT_EQ(meant_in_joint(R"(<limits effort="1"/>)"), "<limit>?");
  EXPECT_EQ(meant_in_joint(R"(<limit velocty="1"/>)"), "'velocity'?");
  EXPECT_EQ(meant_in_joint(R"(<mimick joint="k"/>)"), "<mimic>?");
  EXPECT_EQ(meant_in_joint(R"(<mimic joint="j" multipler="2"/>)"), "'multiplier'?");
}

// From a real file: https://github.com/dartsim/dart/blob/main/data/urdf/wam/wam.urdf
TEST(UrdfTest, ANameNextToTheRightOneIsNoMistake) {
  // The complete matrix, and an attribute that belongs to another element
  const std::string content = R"(<link name="a"> <inertial> <mass value="1"/>
      <inertia ixx="1" ixy="0.1" ixz="0.2" iyx="0" iyy="2" iyz="0.3" izx="0" izy="0" izz="2.5"/>
      </inertial> </link>)";
  EXPECT_EQ(MessageFor(content), "none");
  const RobotModel model =
      ParseUrdf("<robot name=\"r\">" + content + "</robot>", {.root_joint = Joint::Free()});
  EXPECT_EQ(model.FindBody("a").inertia.rotational_inertia()(1, 0), 0.1);
  EXPECT_EQ(MessageForJoint("revolute", R"(<limit effort="1" k_velocity="0" velocity="1"/>)"),
            "none");
}

// From real files: the tips of some fingers have two inertias that differ, and the palm of a hand
// has its own next to the link. Programs disagree about which one counts, or ignore it without a
// notice. https://github.com/isaac-sim/IsaacGymEnvs/tree/main/assets/trifinger/robot_properties_fingers/urdf/pro
TEST(UrdfTest, EveryElementExistsOnlyOnceAndInItsPlace) {
  const std::string inertial =
      R"(<inertial> <mass value="1"/> <inertia ixx="1" iyy="1" izz="1"/> </inertial> )";
  EXPECT_EQ(MessageFor("<link name=\"a\">" + inertial + inertial + "</link>"),
            "URDF, line 2: <link> 'a' has more than one <inertial>");
  EXPECT_EQ(MessageFor("<link name=\"a\"/>" + inertial),
            "URDF, line 2: <inertial> has to be inside of a <link>");
  EXPECT_EQ(MessageFor(R"(<link name="a"> <inertial> <mass value="1"/> <mass value="2"/>
                          <inertia ixx="1" iyy="1" izz="1"/> </inertial> </link>)"),
            "URDF, line 2: <inertial> has more than one <mass>");
  for (const std::string name : {"origin", "axis", "limit", "mimic"}) {
    EXPECT_EQ(MessageForJoint("revolute", "<" + name + "/> <" + name + "/>"),
              "URDF, line 3: <joint> 'j' has more than one <" + name + ">");
  }
  for (const std::string name : {"parent", "child"}) {  // each of them is there already
    EXPECT_EQ(MessageForJoint("fixed", "<" + name + " link=\"a\"/>"),
              "URDF, line 3: <joint> 'j' has more than one <" + name + ">");
  }
}

// Names that the format or some programs know, but that do not matter here
TEST(UrdfTest, ExtensionsAreIgnored) {
  EXPECT_EQ(MessageFor(R"(<material name="blue"/> <transmission/> <gazebo/> <ros2_control/>
      <sensor/> <group/> <drake:joint/> <link name="a" type="arm" id="1"> <visual/> <collision/>
      <contact/> <origin/> <inertial/> </link>)"),
            "URDF, line 4: <inertial> needs <mass> and <inertia>");
  EXPECT_EQ(MessageForJoint("revolute", R"(<calibration/> <dynamics damping="1"/>
      <safety_controller/> <joint_properties/> <axis xyz="0 0 1" rpy="0 0 0"/>
      <limit effort="1" acceleration="1" deceleration="1" jerk="1" current="1"/>)"),
            "none");
}

// Without an error, the robot would lose all parts that come from macros. Such a file as the input
// of another reader: https://github.com/ros/urdfdom/issues/100
TEST(UrdfTest, InstructionsForXacroAreRejected) {
  const std::string advice =
      "is an instruction for xacro, which has to process this file first; if the robot is complete "
      "without it, remove it";
  EXPECT_EQ(MessageFor(R"(<link name="a"/> <xacro:arm parent="a"/>)"),
            "URDF, line 2: <xacro:arm> " + advice);
  EXPECT_EQ(MessageFor(R"(<link name="a"> <xacro:box_inertia mass="1"/> </link>)"),
            "URDF, line 2: <xacro:box_inertia> " + advice);
  EXPECT_EQ(MessageFor(R"(<link name="a"> <inertial> <xacro:steel/> </inertial> </link>)"),
            "URDF, line 2: <xacro:steel> " + advice);
  EXPECT_EQ(MessageForJoint("revolute", "<xacro:limits/>"),
            "URDF, line 4: <xacro:limits> " + advice);
  // A file without other instructions: https://robotics.stackexchange.com/questions/77221
  EXPECT_EQ(
      MessageForJoint("revolute", "<limit upper=\"${pi / 2}\"/>"),
      "URDF, line 4: <limit> has the attribute 'upper' with the value '${pi / 2}', which xacro "
      "has to replace first");
  EXPECT_EQ(MessageFor("<link name=\"$(arg prefix)hand\"/>"),
            "URDF, line 2: <link> '$(arg prefix)hand' has the attribute 'name' with the value "
            "'$(arg prefix)hand', which xacro has to replace first");
  // Not where the reader ignores everything, or in a comment
  EXPECT_EQ(MessageFor(R"(<link name="a"> <visual> <xacro:grey/> </visual> </link>
                          <!-- <xacro:arm parent="a"/> -->)"),
            "none");
}

TEST(UrdfTest, EveryVersionHasItsRules) {
  const auto message_for = [](const std::string& version, const std::string& content) {
    return MessageOf([&] { (void)ParseUrdf(OneJoint(version, "prismatic", content)); });
  };
  EXPECT_EQ(message_for("1.0", R"(<origin quat_xyzw="0 0 0 1"/>)"),
            "URDF, line 3: <origin> needs <robot version=\"1.1\"> to use 'quat_xyzw'");
  EXPECT_EQ(message_for("1.1", R"(<origin rpy="0 0 0" quat_xyzw="0 0 0 1"/>)"),
            "URDF, line 3: <origin> has both 'rpy' and 'quat_xyzw'");
  EXPECT_EQ(message_for("1.1", R"(<origin quat_xyzw="0 0 0 0"/>)"),
            "URDF, line 3: <origin> has a quaternion of length zero");

  EXPECT_EQ(message_for("1.1", R"(<limit upper="1"/>)"), "none");
  EXPECT_EQ(message_for("1.1", R"(<limit lower="1"/>)"),
            "URDF, line 3: <limit> has a lower limit above the upper one");  // which is zero
  EXPECT_EQ(message_for("1.2", R"(<limit upper="1"/>)"),
            "URDF, line 3: <limit> needs the attribute 'lower'");
  EXPECT_EQ(message_for("1.2", R"(<limit lower="1"/>)"),
            "URDF, line 3: <limit> needs the attribute 'upper'");
  EXPECT_EQ(message_for("1.2", R"(<limit lower="1" upper="2"/>)"), "none");
  EXPECT_EQ(MessageOf([] { (void)ParseUrdf(OneJoint("1.2", "continuous", "<limit/>")); }), "none");

  for (const std::string version : {"0.9", "1.3", "2.0"}) {
    EXPECT_EQ(message_for(version, ""), "URDF, line 1: <robot> 'r' has the unknown version '" +
                                            version + "', the known ones are 1.0 to 1.2");
  }
}

// A link that is its own parent was an endless loop: https://github.com/ros/urdfdom/issues/154
TEST(UrdfTest, LinksHaveToFormATree) {
  constexpr const char* kLinks = R"(<link name="a"/>
<link name="b"/>
<link name="c"/>
)";
  const auto joint = [](const std::string& name, const std::string& parent,
                        const std::string& child) {
    return R"(<joint name=")" + name + R"(" type="fixed"> <parent link=")" + parent +
           R"("/> <child link=")" + child + "\"/> </joint>\n";
  };
  EXPECT_EQ(MessageFor("<link name=\"world\"/>"),
            "URDF, line 1: <robot> 'r' has no link besides the world");
  // The most frequent reason, which is hard to find: https://robotics.stackexchange.com/questions/82001
  EXPECT_EQ(MessageFor(""),
            "URDF, line 1: <robot> 'r' has no links; if xacro wrote this file, its input only "
            "defines macros and never calls one");
  EXPECT_EQ(MessageFor("<link name=\"a\"/>\n<link name=\"a\"/>"),
            "URDF, line 3: <link> 'a' exists more than once");
  EXPECT_EQ(MessageFor(kLinks + joint("j", "a", "b")),
            "URDF, line 4: <link> 'c' is not connected to the root link 'a'");
  EXPECT_EQ(MessageFor(kLinks + joint("j", "a", "b") + joint("j", "b", "c")),
            "URDF, line 6: <joint> 'j' exists more than once");
  EXPECT_EQ(MessageFor(kLinks + joint("i", "a", "b") + joint("j", "c", "b")),
            "URDF, line 6: <joint> 'j' is the second joint that moves the link 'b'");
  EXPECT_EQ(MessageFor(kLinks + joint("j", "a", "x")),
            "URDF, line 5: <child> refers to the unknown link 'x'");
  EXPECT_EQ(
      MessageFor(kLinks + joint("j", "world", "a")),
      "URDF, line 5: <parent> refers to the unknown link 'world'; add <link name=\"world\"/>");
  EXPECT_EQ(
      MessageFor(kLinks + joint("i", "a", "b") + joint("j", "b", "c") + joint("k", "c", "a")),
      "URDF, line 1: <robot> 'r' has no root link, because every link is the child of a joint");
  const std::string loop = "is not connected to the world, because some links form a loop";
  EXPECT_EQ(MessageFor(kLinks + joint("i", "b", "c") + joint("j", "c", "b")),
            "URDF, line 1: <robot> 'r' is not valid: link 'c' " + loop);
  EXPECT_EQ(MessageFor(kLinks + joint("i", "a", "b") + joint("j", "c", "c")),
            "URDF, line 1: <robot> 'r' is not valid: link 'c' " + loop);
}

/// A robot whose joints `right` and `tip` follow `left`, which comes later in the file. The joint
/// `screw` is fixed, although it is said to follow another one.
constexpr const char* kGripper = R"(<robot name="gripper">
  <link name="palm"/> <link name="a"/> <link name="b"/> <link name="c"/> <link name="d"/>
  <joint name="right" type="prismatic"> <parent link="palm"/> <child link="a"/>
    <limit lower="-1" upper="1" velocity="0"/> <mimic joint="left" multiplier="-1" offset="0.1"/>
  </joint>
  <joint name="tip" type="revolute"> <parent link="a"/> <child link="b"/> <mimic joint="right"/>
  </joint>
  <joint name="left" type="prismatic"> <parent link="palm"/> <child link="c"/>
    <limit lower="0" upper="0.5" velocity="2"/> </joint>
  <joint name="screw" type="fixed"> <parent link="c"/> <child link="d"/> <mimic joint="left"/>
  </joint>
</robot>)";

TEST(UrdfTest, JointsCanFollowOthers) {
  const RobotModel model = ParseUrdf(kGripper);
  EXPECT_EQ(model.nv(), 1);
  EXPECT_EQ(model.BodyOfDof(0), model.FindBody("c").id);
  EXPECT_EQ(model.limits().lower[0], 0.0);  // only the limits of this joint count
  EXPECT_EQ(model.limits().upper[0], 0.5);
  EXPECT_EQ(model.limits().velocity[0], 2.0);
  Kinematics<0> kinematics(model);
  kinematics.Update(VectorXd::Constant(1, 0.3));
  const auto pose_of = [&](const std::string& link) {
    return kinematics.PoseOf(model.FindFrame(link));
  };
  EXPECT_TRUE(IsNear(pose_of("c").translation(), Vector3d(0.3, 0.0, 0.0), 1e-15));
  EXPECT_TRUE(IsNear(pose_of("a").translation(), Vector3d(-0.2, 0.0, 0.0), 1e-15));
  EXPECT_TRUE(
      IsNear(pose_of("b").linear(), AngleAxisd(-0.2, Vector3d::UnitX()).toRotationMatrix(), 1e-15));
}

TEST(UrdfTest, RelationsBetweenJointsCanBeIgnored) {
  const RobotModel model = ParseUrdf(kGripper, {.ignore_mimic = true});
  EXPECT_EQ(model.nv(), 3);
  EXPECT_EQ(model.limits().lower[model.FindJoint("right").v_index], -1.0);
  const std::string unknown = R"(<mimic joint="k"/>)";
  EXPECT_EQ(MessageForJoint("revolute", unknown, {.ignore_mimic = true}), "none");
  EXPECT_EQ(MessageForJoint("revolute", unknown),
            "URDF, line 4: <mimic> refers to the unknown joint 'k'; correct it, or see "
            "UrdfOptions::ignore_mimic");
  EXPECT_EQ(MessageForJoint("revolute", "<mimic/>"),
            "URDF, line 4: <mimic> needs the attribute 'joint'");
  EXPECT_EQ(MessageForJoint("floating", R"(<mimic joint="j"/>)"),
            "URDF, line 1: <robot> 'r' is not valid: link 'b': only a joint with one degree of "
            "freedom can follow another one");
}

TEST(UrdfTest, CanInsistOnPhysicalInertias) {
  constexpr const char* kLink = R"(<link name="a"> <inertial>
      <mass value="1"/> <inertia ixx="1" iyy="1" izz="3"/> </inertial> </link>)";
  EXPECT_EQ(MessageFor(kLink, {.root_joint = Joint::Free()}), "none");
  EXPECT_EQ(MessageFor(kLink, {.root_joint = Joint::Free(), .require_physical_inertias = true}),
            "URDF, line 2: <link> 'a' has an inertia that no rigid body can have");
  EXPECT_EQ(MessageFor(kLink, {.require_physical_inertias = true}), "none");  // it cannot move
  EXPECT_EQ(MessageFor(R"(<link name="a"/>)",
                       {.root_joint = Joint::Free(), .require_physical_inertias = true}),
            "none");  // it has no mass
  // Many programs write zeros for a link that is only a frame
  EXPECT_EQ(MessageFor(R"(<link name="a"> <inertial>
                <mass value="0"/> <inertia ixx="0" iyy="0" izz="0"/> </inertial> </link>)",
                       {.root_joint = Joint::Free(), .require_physical_inertias = true}),
            "none");
}

// The name of a file, not its text: https://github.com/ros/robot_state_publisher/issues/155
TEST(UrdfTest, OtherTextsAreRejected) {
  for (const char* text : {" ", "<robot>", "<sdf/>", "<?xml version=\"1.0\"?>"}) {
    EXPECT_THROW((void)ParseUrdf(text), ModelError) << text;
  }
  EXPECT_EQ(MessageOf([] { (void)ParseUrdf(""); }), "URDF, line 1: the text is empty");
  EXPECT_EQ(MessageOf([] { (void)ParseUrdf("arm.urdf"); }),
            "URDF, line 1: the text is no XML, but maybe the name of a file");
}

// Mistakes that people searched for: https://robotics.stackexchange.com/questions/82049,
// https://robotics.stackexchange.com/questions/103805 and https://robotics.stackexchange.com/questions/36539
TEST(UrdfTest, MistakesInTheXmlAreFound) {
  const std::string advice = "> has no end, or the name at its end is another one";
  EXPECT_EQ(MessageFor("<link name='a'>\n<visual>\n<geometry>\n</geomtry> </visual> </link>"),
            "URDF, line 4: <geometry" + advice);
  EXPECT_EQ(MessageFor("<gazebo>\n<camera>\n<fov>1</fov>\n<camera>\n</gazebo>"),
            "URDF, line 5: <camera" + advice);
  EXPECT_EQ(MessageFor("<link name='a'>\n"), "URDF, line 2: <link" + advice);
  EXPECT_EQ(MessageFor("<link name='a'>\n</ link>"),
            "URDF, line 3: the XML is not valid, XML_ERROR_PARSING");
}

// --- Files --------------------------------------------------------------------------------------

/// Tests with a file that has a random name and exists as long as the test runs.
class UrdfFileTest : public testing::Test {
 protected:
  void Write(const std::string& content) const { std::ofstream(path_) << content; }
  void TearDown() override { std::filesystem::remove(path_); }
  // In UTF-8, because `path::string` throws on Windows if the system does not know a character:
  // https://github.com/microsoft/STL/blob/main/stl/src/filesystem.cpp
  std::string Name() const {
    const std::u8string name = path_.u8string();
    return {name.begin(), name.end()};
  }

  const std::filesystem::path path_ =
      (std::filesystem::path(testing::TempDir()) / std::to_string(std::random_device()())) +=
      u8"\u03b1.urdf";
};

TEST_F(UrdfFileTest, DescribesARobot) {
  Write(kEverything);
  EXPECT_EQ(LoadUrdf(path_).name(), "everything");
}

TEST_F(UrdfFileTest, IsNamedInMessages) {
  Write("<robot>\n<link/> </robot>");
  EXPECT_EQ(MessageOf([&] { (void)LoadUrdf(path_); }),
            Name() + ", line 2: <link> needs the attribute 'name'");
  EXPECT_EQ(MessageOf([] { (void)LoadUrdf("/no/such/file"); }),
            "the file '/no/such/file' cannot be read");
  EXPECT_EQ(MessageOf([] { (void)LoadUrdf("/"); }), "the file '/' cannot be read");
}

// What is left if the program xacro fails: `xacro arm.xacro > arm.urdf`
TEST_F(UrdfFileTest, CanBeEmpty) {
  Write("");
  EXPECT_EQ(MessageOf([&] { (void)LoadUrdf(path_); }), Name() + ", line 1: the text is empty");
}

}  // namespace
}  // namespace axode

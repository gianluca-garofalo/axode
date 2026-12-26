#include "sample_robots.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/samples.h"
#include "textbook.h"

#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/model_operations.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cstddef>
#include <set>
#include <stdexcept>

namespace axode {
namespace {

using overdot::Number;
using overdot::Time;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::SomePose;

BodyId NumberedBody(const RobotModel& model, int number) {
  return model.bodies()[static_cast<std::size_t>(number)].id;
}

template <int kOrder>
void ExpectMotionOfTheTextbook() {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const Kinematics<kOrder> kinematics = KinematicsOf<kOrder>(model);
    const textbook::Kinematics<Number<kOrder>> expected(model,
                                                        SomeMotion(model, Time<kOrder>(kTime)));
    for (const Body& body : model.bodies()) {
      const auto i = static_cast<std::size_t>(body.id.number());
      const FrameMotion<kOrder> motion = MotionOf(kinematics, body.id);
      EXPECT_EQ(motion.pose.matrix(), kinematics.PoseOf(body.id).matrix());
      // The Jacobians of the textbook give the velocities along the axes of the bodies
      MatrixWith<kOrder> jacobian(6, model.nv());
      BodyJacobian(motion, jacobian);
      ExpectEqualDerivatives(jacobian, internal::WithOrder<kOrder>(expected.jacobians[i]).eval());
    }
  }
}

TEST(FrameMotionTest, JacobianIsThatOfTheTextbook) {
  ExpectMotionOfTheTextbook<0>();
  ExpectMotionOfTheTextbook<1>();
  ExpectMotionOfTheTextbook<2>();
  ExpectMotionOfTheTextbook<3>();
  ExpectMotionOfTheTextbook<4>();
}

TEST(FrameMotionTest, JacobianGivesTheVelocityOfTheFrame) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const Kinematics<3> kinematics = KinematicsOf<3>(model);
    const FrameMotion<3> tool =
        MotionOf(kinematics, model.FindFrame("tool"), NumberedBody(model, seed % 11));
    ExpectEqualDerivatives((tool.jacobian * kinematics.velocity()).eval(), Velocity(tool.pose));
  }
}

TEST(FrameMotionTest, WithRespectToAnotherFrame) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const Kinematics<2> kinematics = KinematicsOf<2>(model);
    for (int i = 0; i < 5; ++i) {
      const Frame frame(NumberedBody(model, (3 * i + seed) % 11), SomePose(0.0, i));
      const Frame reference(NumberedBody(model, (7 * i + 2 * seed) % 11), SomePose(0.0, i + 1));
      const FrameMotion<2> motion = MotionOf(kinematics, frame, reference);
      MovingFrame<2> expected(model.nv());
      Inverse(MotionOf(kinematics, reference), expected);
      Compose(expected, MotionOf(kinematics, frame), expected);
      ExpectEqualDerivatives(motion.pose.matrix(), expected.pose.matrix());
      ExpectEqualDerivatives(motion.jacobian, expected.jacobian);
      ExpectEqualDerivatives(motion.pose.matrix(), kinematics.PoseOf(frame, reference).matrix());

      // Joints that move both frames, or none of them, do not change the relative pose
      std::set<int> dofs_that_matter;
      for (const Body& body : model.bodies()) {
        if (model.IsAncestor(body.id, frame.body) == model.IsAncestor(body.id, reference.body)) {
          continue;
        }
        for (int j = 0; j < body.joint.nv(); ++j) dofs_that_matter.insert(body.v_index + j);
      }
      for (int dof = 0; dof < model.nv(); ++dof) {
        if (dofs_that_matter.contains(dof)) continue;
        EXPECT_TRUE(motion.jacobian.col(dof).isZero(0.0));
      }
    }
  }
}

TEST(FrameMotionTest, CanBeUpdatedAgain) {
  const RobotModel model = SomeRobot(0);
  FrameMotion<2> tool(model, "tool");
  tool.Update(KinematicsAt<2>(model, SomeMotion(model, Time<2>(kTime), 1)));
  tool.Update(KinematicsOf<2>(model));
  const FrameMotion<2> expected = MotionOf(KinematicsOf<2>(model), model.FindFrame("tool"));
  EXPECT_EQ(tool.pose.matrix(), expected.pose.matrix());
  EXPECT_EQ(tool.jacobian, expected.jacobian);
}

TEST(FrameMotionTest, FramesCanBeGivenByTheirNames) {
  const RobotModel model = SomeRobot(1);
  const Kinematics<1> kinematics = KinematicsOf<1>(model);
  FrameMotion<1> tool(model, "tool", "3");
  tool.Update(kinematics);
  const FrameMotion<1> expected =
      MotionOf(kinematics, model.FindFrame("tool"), model.FindFrame("3"));
  EXPECT_EQ(tool.pose.matrix(), expected.pose.matrix());
  EXPECT_EQ(tool.jacobian, expected.jacobian);
  EXPECT_EQ(tool.frame().body, model.FindFrame("tool").body);
  EXPECT_EQ(tool.reference().body, model.FindBody("3").id);
  EXPECT_THROW(FrameMotion<1>(model, "hammer"), std::invalid_argument);
  EXPECT_THROW(FrameMotion<1>(model, "tool", "hammer"), std::invalid_argument);
}

TEST(FrameMotionTest, StartsAtRestInTheNeutralConfiguration) {
  const RobotModel model = SomeRobot(2);
  const FrameMotion<1> tool(model, "tool", "3");
  const Kinematics<1> kinematics(model);
  ExpectEqualDerivatives(tool.pose.matrix(),
                         kinematics.PoseOf(model.FindFrame("tool"), model.FindFrame("3")).matrix());
  EXPECT_FALSE(Value(tool.jacobian).isZero());
  EXPECT_TRUE(Velocity(tool.pose).isZero(0.0));
}

TEST(FrameMotionTest, KinematicsMayKnowMoreDerivativesThanNeeded) {
  const RobotModel model = SomeRobot(3);
  FrameMotion<1> tool(model, "tool");
  tool.Update(KinematicsOf<4>(model));
  const FrameMotion<1> expected = MotionOf(KinematicsOf<1>(model), model.FindFrame("tool"));
  ExpectEqualDerivatives(tool.pose.matrix(), expected.pose.matrix());
  ExpectEqualDerivatives(tool.jacobian, expected.jacobian);
}

TEST(FrameMotionTest, FramesOfRobotsFarAwayFromTheOriginOfTheWorld) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const auto motion_of = [&](const RobotModel& robot) {
      const BodyId last = robot.Leaves().back();
      return MotionOf(KinematicsOf<2>(robot), last, robot.body(last).parent);
    };
    const FrameMotion<2> expected = motion_of(model);
    const FrameMotion<2> actual = motion_of(MoveFarAway(model));
    ExpectEqualDerivatives(actual.pose.matrix(), expected.pose.matrix(), 1e-8);
    ExpectEqualDerivatives(actual.jacobian, expected.jacobian, 1e-8);
  }
}

TEST(FrameMotionTest, EverythingHasToBelongToTheSameRobot) {
  const RobotModel model = SomeRobot(0);
  const Frame& own = model.FindFrame("tool");
  FrameMotion<1> tool(model, own);
  for (const RobotModel& other : {SomeRobot(0), Reroot(model, own.body)}) {
    EXPECT_THROW(FrameMotion<1>(model, other.FindFrame("tool")), std::invalid_argument);
    EXPECT_THROW(FrameMotion<1>(model, own, other.FindFrame("tool")), std::invalid_argument);
    EXPECT_THROW(tool.Update(Kinematics<1>(other)), std::invalid_argument);
  }
  ExpectMessage("the kinematics belong to another robot model",
                [&] { tool.Update(Kinematics<1>(SomeRobot(0))); });
}

}  // namespace
}  // namespace axode

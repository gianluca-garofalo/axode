#include "sample_robots.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"

#include <axode/robot/frame_motion.h>
#include <axode/robot/jacobian_partials.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>

namespace axode {
namespace {

using Eigen::VectorXd;
using test_support::ExpectMessage;
using test_support::IsNear;

/// Expects that the partial derivatives are the rates of the Jacobian for unit velocities.
void ExpectCorrectPartials(const JacobianPartials& actual, const VectorXd& q) {
  const RobotModel& model = actual.model();
  ASSERT_EQ(actual.partials().size(), static_cast<std::size_t>(model.nv()));
  Kinematics<1> kinematics(model);
  FrameMotion<1> motion(model, actual.frame());
  for (int k = 0; k < model.nv(); ++k) {
    kinematics.Update(q, VectorXd::Unit(model.nv(), k));
    motion.Update(kinematics);
    const Matrix6X<double> expected = Derivative<1>(motion.jacobian);
    EXPECT_TRUE(IsNear(actual.partials()[static_cast<std::size_t>(k)], expected, 1e-12));
  }
}

TEST(JacobianPartialsTest, AreTheRatesOfTheJacobianForUnitVelocities) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    JacobianPartials partials(model, "tool");
    ExpectCorrectPartials(partials, model.NeutralConfiguration());
    partials.Update(KinematicsOf<0>(model));
    ExpectCorrectPartials(partials, SomeMotion(model, kTime));
    // The kinematics may know derivatives, which do not matter. Nothing is left of the last update
    partials.Update(Kinematics<2>(model));
    ExpectCorrectPartials(partials, model.NeutralConfiguration());
  }
}

TEST(JacobianPartialsTest, ArgumentsHaveToBelongToTheRobot) {
  const RobotModel model = SomeRobot(0);
  const RobotModel other = SomeRobot(0);
  EXPECT_THROW(JacobianPartials(model, other.FindFrame("tool")), std::invalid_argument);
  ExpectMessage("has no frame 'nose'", [&] { (void)JacobianPartials(model, "nose"); });
  JacobianPartials partials(model, "tool");
  EXPECT_THROW(partials.Update(Kinematics<0>(other)), std::invalid_argument);
}

}  // namespace
}  // namespace axode

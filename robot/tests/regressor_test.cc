#include "sample_robots.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"
#include "textbook.h"

#include <axode/mechanics/equation_of_motion.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/regressor.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <stdexcept>

namespace axode {
namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::Time;
using overdot::VectorX;
using test_support::IsNear;
using test_support::SomeMatrix;

/// `torque()` for a motion.
MatrixXd TorqueRegressorAt(const Kinematics<1>& kinematics, const VectorXd& reference_velocity,
                           const VectorXd& reference_acceleration) {
  Regressor regressor(kinematics.model());
  regressor.UpdateTorque(kinematics, reference_velocity, reference_acceleration);
  return regressor.torque();
}

TEST(RegressorTest, TermsOfTheEquationOfMotionAreLinearInTheParameters) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const VectorX<1> q = SomeMotion(model, Time<1>(kTime));
    const Kinematics<1> kinematics = KinematicsAt<1>(model, q);
    const EquationOfMotion<> equation = textbook::ComputeEquationOfMotion<1>(model, q);
    const MatrixXd& m = equation.mass_matrix;
    const MatrixXd& c = equation.coriolis_matrix;
    const VectorXd& g = equation.gravity_torques;
    const VectorXd v = VelocityOf(model, q);
    const VectorXd vr = SomeMatrix(kTime, model.nv(), 1, seed);
    const VectorXd ar = SomeMatrix(kTime, model.nv(), 1, seed + 1);
    const VectorXd parameters = model.InertialParameters();
    const double tolerance = 1e-11 * (1.0 + m.norm() + c.norm() + g.norm());

    Regressor regressor(model);
    for (const MatrixXd* matrix : {&regressor.torque(), &regressor.momentum(), &regressor.gravity(),
                                   &regressor.coriolis_transposed()}) {
      EXPECT_EQ(matrix->rows(), model.nv());
      EXPECT_EQ(matrix->cols(), 10 * model.num_bodies());
      EXPECT_TRUE(matrix->isZero(0.0));
    }
    regressor.UpdateTorque(kinematics, vr, ar);
    EXPECT_TRUE(regressor.gravity().isZero(0.0));  // only one of them changes
    regressor.UpdateMomentum(kinematics);
    regressor.UpdateGravity(kinematics);
    regressor.UpdateCoriolisTransposed(kinematics);
    EXPECT_TRUE(IsNear(regressor.torque() * parameters, m * ar + c * vr + g, tolerance));
    EXPECT_TRUE(IsNear(regressor.momentum() * parameters, m * v, tolerance));
    EXPECT_TRUE(IsNear(regressor.gravity() * parameters, g, tolerance));
    EXPECT_TRUE(IsNear(regressor.coriolis_transposed() * parameters, c.transpose() * v, tolerance));
  }
}

TEST(RegressorTest, DoesNotDependOnTheInertiasInTheModel) {
  const RobotModel model = SomeRobot(1);
  RobotBuilder builder("robot without mass");
  for (const Body& body : model.bodies().subspan(1)) {
    builder.AddLink({.name = body.name,
                     .parent = model.body(body.parent).name,
                     .joint = body.joint,
                     .placement = body.placement});
  }
  const RobotModel massless = builder.Build();
  const VectorX<1> q = SomeMotion(model, Time<1>(kTime));
  const VectorXd vr = SomeMatrix(kTime, model.nv(), 1);
  EXPECT_TRUE(IsNear(TorqueRegressorAt(KinematicsAt<1>(massless, q), vr, vr),
                     TorqueRegressorAt(KinematicsAt<1>(model, q), vr, vr), 1e-12));
}

TEST(RegressorTest, RobotsFarAwayFromTheOriginOfTheWorld) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const RobotModel far = MoveFarAway(model);
    const VectorX<1> q = SomeMotion(model, Time<1>(kTime));
    const VectorXd vr = SomeMatrix(kTime, model.nv(), 1);
    const MatrixXd expected = TorqueRegressorAt(KinematicsAt<1>(model, q), vr, vr);
    const MatrixXd actual = TorqueRegressorAt(KinematicsAt<1>(far, q), vr, vr);
    EXPECT_TRUE(IsNear(actual, expected, 1e-8 * expected.norm()));
  }
}

TEST(RegressorTest, RobotsWithoutDegreesOfFreedom) {
  const RobotModel fixed = RobotBuilder("robot").AddLink({.name = "a"}).Build();
  Regressor regressor(fixed);
  regressor.UpdateGravity(Kinematics<1>(fixed));
  EXPECT_EQ(regressor.gravity().rows(), 0);
  EXPECT_EQ(regressor.gravity().cols(), 10);
}

TEST(RegressorTest, KinematicsMayKnowMoreDerivativesThanNeeded) {
  const RobotModel model = SomeRobot(0);
  Regressor expected(model);
  Regressor actual(model);
  const VectorX<2> q = SomeMotion(model, Time<2>(kTime));
  expected.UpdateMomentum(KinematicsAt<1>(model, q));
  actual.UpdateMomentum(KinematicsAt<2>(model, q));
  EXPECT_TRUE(IsNear(actual.momentum(), expected.momentum(), 1e-12));
}

TEST(RegressorTest, ArgumentsThatDoNotBelongToTheModelAreRejected) {
  const RobotModel model = SomeRobot(0);
  const Kinematics<1> kinematics(model);
  const VectorXd v = VectorXd::Zero(model.nv());
  EXPECT_THROW(Regressor(SomeRobot(0)).UpdateGravity(kinematics), std::invalid_argument);
  EXPECT_THROW(Regressor(model).UpdateTorque(kinematics, v, v.head(1)), std::invalid_argument);
  EXPECT_THROW(Regressor(model).UpdateTorque(kinematics, v.head(1), v), std::invalid_argument);
}

}  // namespace
}  // namespace axode

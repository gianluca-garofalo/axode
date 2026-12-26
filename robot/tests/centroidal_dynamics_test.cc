#include "sample_robots.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "textbook.h"

#include <axode/mechanics/types.h>
#include <axode/robot/centroidal_dynamics.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>

namespace axode {
namespace {

using Eigen::Matrix3Xd;
using Eigen::Vector3;
using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Constant;
using overdot::MatrixX;
using overdot::Number;
using overdot::Time;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;

template <int kOrder, int kMore>
CentroidalDynamics<kOrder> CentroidalDynamicsAt(const Kinematics<kMore>& kinematics) {
  CentroidalDynamics<kOrder> centroidal(kinematics.model());
  centroidal.Update(kinematics);
  return centroidal;
}

template <int kOrder>
CentroidalDynamics<kOrder> CentroidalDynamicsOf(const RobotModel& model) {
  return CentroidalDynamicsAt<kOrder>(KinematicsOf<kOrder>(model));
}

template <int kOrder>
MatrixWith<kOrder> JacobianOf(const CentroidalDynamics<kOrder>& centroidal) {
  MatrixWith<kOrder> jacobian(3, centroidal.model().nv());
  centroidal.CenterOfMassJacobian(jacobian);
  return jacobian;
}
template <int kOrder>
MatrixWith<kOrder> CentroidalMatrixOf(const CentroidalDynamics<kOrder>& centroidal) {
  MatrixWith<kOrder> matrix(6, centroidal.model().nv());
  centroidal.CentroidalMomentumMatrix(matrix);
  return matrix;
}
template <int kOrder>
MatrixWith<kOrder> SpatialMatrixOf(const CentroidalDynamics<kOrder>& centroidal) {
  MatrixWith<kOrder> matrix(6, centroidal.model().nv());
  centroidal.SpatialMomentumMatrix(matrix);
  return matrix;
}

/// Momentum matrix about the origin of the world, from the momenta `B J v` of the bodies.
template <int kOrder>
Matrix6X<Number<kOrder>> MomentumMatrixOfTheTextbook(const RobotModel& model) {
  const textbook::Kinematics<Number<kOrder>> kinematics(model,
                                                        SomeMotion(model, Time<kOrder>(kTime)));
  Matrix6X<Number<kOrder>> sum = Matrix6X<Number<kOrder>>::Zero(6, model.nv());
  for (const Body& body : model.bodies()) {
    const auto i = static_cast<std::size_t>(body.id.number());
    const Matrix6X<Number<kOrder>> momentum =
        Constant(body.inertia.Matrix()) * kinematics.jacobians[i];
    sum += Adjoint(kinematics.poses[i].inverse()).transpose() * momentum;
  }
  return sum;
}

TEST(CentroidalDynamicsTest, CenterOfMassIsTheMeanOfTheBodies) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const textbook::Kinematics<Number<3>> kinematics(model, SomeMotion(model, Time<3>(kTime)));
    Vector3<Number<3>> sum = Vector3<Number<3>>::Zero();
    for (const Body& body : model.bodies().subspan(1)) {
      sum += body.inertia.mass() *
             MapPoint(kinematics.poses[static_cast<std::size_t>(body.id.number())],
                      Constant(body.inertia.CenterOfMass()));
    }
    const CentroidalDynamics<3> centroidal = CentroidalDynamicsOf<3>(model);
    EXPECT_NEAR(centroidal.mass(), model.TotalMass(), 1e-13 * model.TotalMass());
    ExpectEqualDerivatives(centroidal.CenterOfMass(), (sum / model.TotalMass()).eval());
  }
}

TEST(CentroidalDynamicsTest, JacobianGivesTheVelocityOfTheCenterOfMass) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const Kinematics<3> kinematics = KinematicsOf<3>(model);
    const auto centroidal = CentroidalDynamicsAt<3>(kinematics);
    const MatrixX<3> jacobian = JacobianOf(centroidal);
    ExpectEqualDerivatives((jacobian * kinematics.velocity()).eval(),
                           Dt(centroidal.CenterOfMass()));

    // One column after the other
    Kinematics<1> in_direction(model);
    CentroidalDynamics<1> moving(model);
    Matrix3Xd expected(3, model.nv());
    for (int i = 0; i < model.nv(); ++i) {
      in_direction.Update(kinematics.configuration(), VectorXd::Unit(model.nv(), i));
      moving.Update(in_direction);
      expected.col(i) = Derivative<1>(moving.CenterOfMass());
    }
    EXPECT_TRUE(IsNear(Value(jacobian), expected, 1e-12));
  }
}

TEST(CentroidalDynamicsTest, MomentumMatrices) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const CentroidalDynamics<3> centroidal = CentroidalDynamicsOf<3>(model);
    Matrix6X<Number<3>> expected = MomentumMatrixOfTheTextbook<3>(model);
    ExpectEqualDerivatives(SpatialMatrixOf(centroidal), expected, 1e-11);
    expected.bottomRows<3>() -= Skew(centroidal.CenterOfMass()) * expected.topRows<3>();
    ExpectEqualDerivatives(CentroidalMatrixOf(centroidal), expected, 1e-11);
  }
}

TEST(CentroidalDynamicsTest, MomentumChangesBecauseOfExternalForces) {
  const RobotModel model = SomeRobot(0);  // a chain that begins with a free joint
  const Kinematics<2> kinematics = KinematicsOf<2>(model);
  const VectorX<1>& v = kinematics.velocity();
  const auto dynamics = DynamicsAt<1>(kinematics);
  const auto& [m, c, g] = dynamics.equation_of_motion();
  const CentroidalDynamics<2>& centroidal = dynamics.centroidal();
  const VectorXd torques = Value(m) * Derivative<1>(v) + Value(c) * Value(v) + Value(g);
  const Vector6<double> at_base = torques.head<6>();
  const Vector3d weight = centroidal.mass() * model.gravity();
  Vector6<double> expected = MapWrench(Value(kinematics.PoseOf(model.FindBody("0").id)), at_base);
  expected.head<3>() += weight;
  expected.tail<3>() += Value(centroidal.CenterOfMass()).cross(weight);
  const Vector6<double> rate =
      Derivative<1>((overdot::Truncate<1>(SpatialMatrixOf(centroidal)) * v).eval());
  EXPECT_TRUE(IsNear(rate, expected, 1e-12 * at_base.norm()));
}

TEST(CentroidalDynamicsTest, PotentialEnergy) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const Kinematics<3> kinematics = KinematicsOf<3>(model);
    const auto dynamics = DynamicsAt<2>(kinematics);
    const Number<3> energy = dynamics.centroidal().PotentialEnergy();
    const Number<3> expected = textbook::PotentialEnergy(
        textbook::Kinematics<Number<3>>(model, SomeMotion(model, Time<3>(kTime))));
    for (int k = 0; k <= 3; ++k) {
      EXPECT_NEAR(energy.coefficient(k), expected.coefficient(k), 1e-9);
    }
    const Number<2> power =
        dynamics.equation_of_motion().gravity_torques.dot(kinematics.velocity());
    EXPECT_NEAR(Derivative<1>(energy), power.value(), 1e-9);
  }
}

TEST(CentroidalDynamicsTest, KinematicsMayKnowMoreDerivativesThanNeeded) {
  const RobotModel model = SomeRobot(4);
  const Kinematics<3> kinematics = KinematicsOf<3>(model);
  ExpectEqualDerivatives(CentroidalMatrixOf(CentroidalDynamicsAt<1>(kinematics)),
                         CentroidalMatrixOf(CentroidalDynamicsOf<1>(model)));
  EXPECT_THROW(CentroidalDynamics<1>(SomeRobot(4)).Update(kinematics), std::invalid_argument);
}

TEST(CentroidalDynamicsTest, WithoutDerivatives) {
  const RobotModel model = SomeRobot(5);
  const auto centroidal = CentroidalDynamicsOf<0>(model);
  const auto expected = CentroidalDynamicsOf<2>(model);
  EXPECT_TRUE(IsNear(centroidal.CenterOfMass(), Value(expected.CenterOfMass()), 1e-14));
  EXPECT_TRUE(IsNear(JacobianOf(centroidal), Value(JacobianOf(expected)), 1e-14));
  EXPECT_TRUE(IsNear(CentroidalMatrixOf(centroidal), Value(CentroidalMatrixOf(expected)), 1e-14));
  EXPECT_TRUE(IsNear(SpatialMatrixOf(centroidal), Value(SpatialMatrixOf(expected)), 1e-14));
  EXPECT_DOUBLE_EQ(centroidal.PotentialEnergy(), expected.PotentialEnergy().value());
}

TEST(CentroidalDynamicsTest, ResultsNeedTheRightSize) {
  const CentroidalDynamics<0> centroidal(SomeRobot(0));
  const int nv = centroidal.model().nv();
  Eigen::MatrixXd matrix(3, nv + 1);
  ExpectMessage("CenterOfMassJacobian: the result has size 3 x 22 instead of 3 x 21",
                [&] { centroidal.CenterOfMassJacobian(matrix); });
  matrix.resize(5, nv);
  ExpectMessage("the momentum matrix has size 5 x 21 instead of 6 x 21",
                [&] { centroidal.CentroidalMomentumMatrix(matrix); });
  EXPECT_THROW(centroidal.SpatialMomentumMatrix(matrix), std::invalid_argument);
}

TEST(CentroidalDynamicsTest, RobotsWithoutMass) {
  const RobotModel model =
      RobotBuilder("massless").AddLink({.name = "a", .joint = Joint::Free()}).Build();
  const CentroidalDynamics<1> centroidal(model);
  EXPECT_EQ(centroidal.mass(), 0.0);
  EXPECT_THROW((void)centroidal.CenterOfMass(), std::invalid_argument);
  EXPECT_THROW((void)JacobianOf(centroidal), std::invalid_argument);
  EXPECT_THROW((void)CentroidalMatrixOf(centroidal), std::invalid_argument);
  EXPECT_TRUE(SpatialMatrixOf(centroidal).isZero(0.0));
  EXPECT_EQ(centroidal.PotentialEnergy().value(), 0.0);
}

}  // namespace
}  // namespace axode

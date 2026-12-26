#include "sample_robots.h"
#include "test_support/expect_derivatives.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"
#include "textbook.h"

#include <axode/mechanics/equation_of_motion.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace axode {
namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::Constant;
using overdot::Number;
using overdot::Time;
using overdot::Truncate;
using overdot::VectorX;
using overdot::WithDerivatives;
using test_support::ExpectEqualDerivatives;
using test_support::IsNear;
using test_support::SomePose;

constexpr std::array kFactorizations = {
    CoriolisFactorization::kChristoffel, CoriolisFactorization::kAdjoint,
    CoriolisFactorization::kMomentum, CoriolisFactorization::kRotational};

template <int kOrder>
void ExpectEqual(const EquationOfMotion<kOrder>& a, const EquationOfMotion<kOrder>& b,
                 double tolerance = 1e-11) {
  ExpectEqualDerivatives(a.mass_matrix, b.mass_matrix, tolerance);
  ExpectEqualDerivatives(a.coriolis_matrix, b.coriolis_matrix, tolerance);
  ExpectEqualDerivatives(a.gravity_torques, b.gravity_torques, tolerance);
}

template <int kOrder>
void ExpectMatricesOfTheTextbook() {
  for (const CoriolisFactorization factorization : kFactorizations) {
    for (int seed = 0; seed < kNumRobots; ++seed) {
      const RobotModel model = SomeRobot(seed);
      ExpectEqual(EquationOf<kOrder>(model, factorization),
                  textbook::ComputeEquationOfMotion<kOrder + 1>(
                      model, SomeMotion(model, Time<kOrder + 1>(kTime)), factorization));
    }
  }
}

TEST(DynamicMatricesTest, AreThoseOfTheTextbook) {
  ExpectMatricesOfTheTextbook<0>();
  ExpectMatricesOfTheTextbook<1>();
  ExpectMatricesOfTheTextbook<2>();
  ExpectMatricesOfTheTextbook<3>();
}

/// A robot whose velocities are the rates of its coordinates. Some of its joints can follow others.
RobotModel SomeRobotWithScrews(bool has_followers) {
  RobotBuilder builder("screws");
  std::string parent(kWorldName);
  for (const int kind : {5, 1, 7, 3, 6, 8}) {
    const std::string name = std::to_string(kind);
    const bool is_follower = has_followers && (kind == 1 || kind == 6);
    builder.AddLink({.name = name,
                     .parent = parent,
                     .joint = SomeJoint(kind, kind),
                     .placement = SomePose(0.0, kind),
                     .inertia = SomeInertia(kind),
                     .mimic = {.joint = is_follower ? "3_joint" : "", .multiplier = 0.1 * kind}});
    if (kind != 7) parent = name;
  }
  return builder.Build();
}

class ChristoffelTest : public testing::TestWithParam<bool> {};

TEST_P(ChristoffelTest, CoriolisMatrixConsistsOfTheirSymbols) {
  const RobotModel model = SomeRobotWithScrews(GetParam());
  const int n = model.nv();
  const VectorX<1> q = SomeMotion(model, Time<1>(kTime));
  const VectorXd v = Derivative<1>(q);
  std::vector<MatrixXd> partials;  // ∂M/∂qₖ
  for (int k = 0; k < n; ++k) {
    const VectorX<1> in_direction = WithDerivatives(Value(q), VectorXd::Unit(n, k));
    partials.push_back(
        Derivative<1>(textbook::MassMatrix(textbook::Kinematics<Number<1>>(model, in_direction))));
  }
  MatrixXd expected = MatrixXd::Zero(n, n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      for (int k = 0; k < n; ++k) {
        const auto partial = [&](int a, int b, int c) {
          return partials[static_cast<std::size_t>(c)](a, b);
        };
        expected(i, j) += 0.5 * (partial(i, j, k) + partial(i, k, j) - partial(j, k, i)) * v[k];
      }
    }
  }
  EXPECT_TRUE(IsNear(EquationOf<0>(model).coriolis_matrix, expected, 1e-11));
}

INSTANTIATE_TEST_SUITE_P(DynamicMatricesTest, ChristoffelTest, testing::Bool(),
                         [](const testing::TestParamInfo<bool>& test) {
                           return test.param ? "WithFollowers" : "WithoutFollowers";
                         });

TEST(DynamicMatricesTest, GravityTorquesAreTheGradientOfThePotentialEnergy) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    const int n = model.nv();
    const VectorX<1> q = Truncate<1>(Constant(SomeMotion(model, kTime)));
    VectorXd expected(n);
    for (int i = 0; i < n; ++i) {
      const VectorX<1> displacement = WithDerivatives(VectorXd::Zero(n), VectorXd::Unit(n, i));
      expected[i] = Derivative<1>(
          textbook::PotentialEnergy(textbook::Kinematics<Number<1>>(model, q, displacement)));
    }
    EXPECT_TRUE(IsNear(EquationOf<0>(model).gravity_torques, expected, 1e-11));
  }
}

// The power of the torques increases the kinetic and the potential energy
TEST(DynamicMatricesTest, ConservesEnergy) {
  for (const CoriolisFactorization factorization : kFactorizations) {
    for (int seed = 0; seed < kNumRobots; ++seed) {
      const RobotModel model = SomeRobot(seed);
      const Kinematics<2> kinematics = KinematicsOf<2>(model);
      const auto dynamics = DynamicsAt<1>(kinematics, factorization);
      const auto& [m, c, g] = dynamics.equation_of_motion();
      const VectorX<1>& v = kinematics.velocity();
      const Number<1> energy =
          0.5 * v.dot(m * v) + Truncate<1>(dynamics.centroidal().PotentialEnergy());
      const VectorXd torques = Value(m) * Derivative<1>(v) + Value(c) * Value(v) + Value(g);
      EXPECT_NEAR(torques.dot(Value(v)), Derivative<1>(energy), 1e-10 * std::abs(energy.value()));

      const MatrixXd difference = Derivative<1>(m) - 2.0 * Value(c);
      EXPECT_TRUE(IsNear(difference, -difference.transpose(), 1e-11));
    }
  }
}

TEST(DynamicMatricesTest, JointsWithoutInertiaAreRecognized) {
  const VectorXd zero = VectorXd::Zero(2);
  for (int seed = 0; seed < 100; ++seed) {
    for (const RobotModel& model : RobotsWithMassOnAnAxis(seed, 0.0)) {
      const EquationOfMotion<1> equation = EquationOf<1>(model);
      EXPECT_EQ(Value(equation.mass_matrix).col(1), zero) << seed;
      ExpectEqual(equation,
                  textbook::ComputeEquationOfMotion<2>(model, SomeMotion(model, Time<2>(kTime))));
    }
    for (const RobotModel& model : RobotsWithMassOnAnAxis(seed, 1e-9)) {
      EXPECT_GT(EquationOf<0>(model).mass_matrix(1, 1), 0.0) << seed;
    }
  }
}

TEST(DynamicMatricesTest, KinematicsMayKnowMoreDerivativesThanNeeded) {
  const RobotModel model = SomeRobot(0);
  DynamicMatrices dynamics(model);  // without derivatives
  dynamics.Update(KinematicsOf<4>(model));
  ExpectEqual(dynamics.equation_of_motion(), EquationOf<0>(model));
}

TEST(DynamicMatricesTest, StartsAtRestInTheNeutralConfiguration) {
  const RobotModel model = SomeRobot(2);
  const DynamicMatrices<1> dynamics(model);
  ExpectEqual(dynamics.equation_of_motion(),
              DynamicsAt<1>(Kinematics<2>(model)).equation_of_motion());
  EXPECT_TRUE(dynamics.equation_of_motion().coriolis_matrix.isZero(0.0));
}

TEST(DynamicMatricesTest, KinematicsOfAnotherModelAreRejected) {
  const RobotModel model = SomeRobot(0);
  DynamicMatrices<0> dynamics(model);
  EXPECT_THROW(dynamics.Update(Kinematics<1>(SomeRobot(0))), std::invalid_argument);
}

TEST(DynamicMatricesTest, RobotsWithoutDegreesOfFreedom) {
  const RobotModel model;
  const auto dynamics = DynamicsAt<1>(Kinematics<2>(model));
  const auto& [m, c, g] = dynamics.equation_of_motion();
  EXPECT_EQ(m.size(), 0);
  EXPECT_EQ(c.size(), 0);
  EXPECT_EQ(g.size(), 0);
}

TEST(DynamicMatricesTest, RobotsFarAwayFromTheOriginOfTheWorld) {
  for (int seed = 0; seed < kNumRobots; ++seed) {
    const RobotModel model = SomeRobot(seed);
    ExpectEqual(EquationOf<2>(MoveFarAway(model)), EquationOf<2>(model), 1e-9);
  }
}

}  // namespace
}  // namespace axode

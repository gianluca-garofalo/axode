#include "mechanics/tests/sample_system.h"
#include "test_support/expect_message.h"
#include "test_support/samples.h"

#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/internal/equation_coefficients.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/views.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <limits>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using test_support::ExpectMessage;
using test_support::SomeMatrix;

constexpr Index kSize = 5;

/// What every calculation does with its equation of motion.
template <int kOrder>
void Use(const EquationOfMotion<kOrder>& equation) {
  internal::EquationCoefficients<kOrder>(kSize).Set(equation);
}

TEST(EquationOfMotionTest, IsZeroAtFirst) {
  const EquationOfMotion plain(kSize);
  EXPECT_EQ(plain.mass_matrix, MatrixXd::Zero(kSize, kSize));
  EXPECT_EQ(plain.coriolis_matrix, MatrixXd::Zero(kSize, kSize));
  EXPECT_EQ(plain.gravity_torques, VectorXd::Zero(kSize));
  const EquationOfMotion<2> equation(kSize);
  EXPECT_EQ(equation.mass_matrix, overdot::MatrixX<2>::Zero(kSize, kSize));
}

// This is how models are written that nobody generated
TEST(EquationOfMotionTest, AcceptsMatricesOfFixedSizeAndFormulas) {
  const EquationOfMotion expected = SomeEquation<0>(kSize);
  const Eigen::Matrix<double, kSize, kSize> m = expected.mass_matrix;
  const Eigen::Matrix<double, kSize, kSize> c = expected.coriolis_matrix;
  const Eigen::Vector<double, kSize> g = expected.gravity_torques;
  const EquationOfMotion<> equation(m, 1.0 * c, g);
  EXPECT_EQ(equation.mass_matrix, expected.mass_matrix);
  EXPECT_EQ(equation.coriolis_matrix, expected.coriolis_matrix);
  EXPECT_EQ(equation.gravity_torques, expected.gravity_torques);
}

TEST(EquationOfMotionTest, MassMatrixOfWhichOnlyOneTriangleIsFilled) {
  EquationOfMotion equation = SomeEquation<0>(kSize);
  const MatrixXd expected = equation.mass_matrix;
  equation.mass_matrix.triangularView<Eigen::StrictlyLower>().setZero();
  ExpectMessage("the mass matrix is not symmetric", [&] { Use(equation); });
  const MatrixXd upper = equation.mass_matrix;
  equation.mass_matrix = upper.selfadjointView<Eigen::Upper>();
  EXPECT_EQ(equation.mass_matrix, expected);
  EXPECT_NO_THROW(Use(equation));
}

TEST(EquationOfMotionTest, RejectsNumbersThatAreNone) {
  EquationOfMotion equation = SomeEquation<0>(kSize);
  equation.mass_matrix(2, 2) = std::numeric_limits<double>::quiet_NaN();
  ExpectMessage("contains NaN", [&] { Use(equation); });
}

TEST(EquationOfMotionTest, RejectsMatricesThatDoNotFitTogether) {
  EquationOfMotion equation = SomeEquation<0>(kSize);
  equation.gravity_torques.resize(2);
  ExpectMessage("the vector of gravity torques has size 2 instead of 5", [&] { Use(equation); });
  equation = SomeEquation<0>(kSize);
  equation.coriolis_matrix.resize(kSize, 2);
  ExpectMessage("the Coriolis matrix has size 5 x 2 instead of 5 x 5", [&] { Use(equation); });
  equation = SomeEquation<0>(2);
  ExpectMessage("the mass matrix has size 2 x 2 instead of 5 x 5", [&] { Use(equation); });
}

// This happens if both come from different sources, and spoils every control law that relies on
// them
TEST(EquationOfMotionTest, RejectsACoriolisMatrixThatContradictsTheRateOfTheMassMatrix) {
  const EquationOfMotion<1> expected = SomeEquation<1>(kSize);
  EXPECT_NO_THROW(Use(expected));
  const auto expect_rejected = [&](const auto& coriolis_matrix) {
    EquationOfMotion<1> equation = expected;
    equation.coriolis_matrix = coriolis_matrix;
    ExpectMessage("dM/dt - 2 C is not skew-symmetric", [&] { Use(equation); });
  };
  // The same forces for this velocity, but another matrix
  const overdot::VectorX<1> v = SomeVelocity<1>(kSize);
  expect_rejected((expected.coriolis_matrix * v * v.transpose() / v.squaredNorm()).eval());
  expect_rejected((1.1 * expected.coriolis_matrix).eval());
  expect_rejected(overdot::MatrixX<1>::Zero(kSize, kSize));
}

TEST(EquationOfMotionTest, ToleratesTheErrorsOfANumericalDifferentiation) {
  const EquationOfMotion<1> expected = SomeEquation<1>(kSize);
  const MatrixXd m = Value(expected.mass_matrix);
  const MatrixXd rate = overdot::Derivative<1>(expected.mass_matrix);
  MatrixXd error = 1e-4 * rate.norm() * SomeMatrix(0.0, kSize, kSize, 3);
  error = (error + error.transpose()).eval();
  EquationOfMotion<1> equation = expected;
  equation.mass_matrix = overdot::views::WithDerivatives(m, rate + error);
  EXPECT_NO_THROW(Use(equation));
  // At rest, both are zero except for rounding errors
  equation.mass_matrix = overdot::views::WithDerivatives(m, MatrixXd::Zero(kSize, kSize));
  equation.coriolis_matrix = 1e-12 * expected.coriolis_matrix;
  EXPECT_NO_THROW(Use(equation));
}

}  // namespace
}  // namespace axode

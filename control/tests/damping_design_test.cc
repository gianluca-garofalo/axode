#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/damping_design.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <limits>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMassMatrix;
using test_support::SomeMatrix;

constexpr Index kSize = 6;

/// The poles of `M ẍ + D ẋ + K x = 0`.
Eigen::VectorXcd PolesOf(const MatrixXd& m, const MatrixXd& d, const MatrixXd& k) {
  MatrixXd system = MatrixXd::Zero(2 * kSize, 2 * kSize);
  system.topRightCorner(kSize, kSize).setIdentity();
  system.bottomLeftCorner(kSize, kSize) = -m.inverse() * k;
  system.bottomRightCorner(kSize, kSize) = -m.inverse() * d;
  return system.eigenvalues();
}

TEST(DampingDesignTest, GivesTheSameDampingRatioToAllModes) {
  constexpr double kRatio = 0.4;
  const MatrixXd inertia = 3.0 * SomeMassMatrix(0.0, kSize, 1);
  const MatrixXd stiffness = 50.0 * SomeMassMatrix(0.0, kSize, 2);
  DampingDesign design(kSize);
  EXPECT_EQ(design.rows(), kSize);
  EXPECT_EQ(design.matrix(), MatrixXd::Zero(kSize, kSize));
  design.Update(inertia, stiffness, kRatio);
  const MatrixXd& damping = design.matrix();
  EXPECT_TRUE(IsNear(damping, damping.transpose(), 1e-12));
  for (const std::complex<double>& pole : PolesOf(inertia, damping, stiffness)) {
    EXPECT_NEAR(-pole.real() / std::abs(pole), kRatio, 1e-10);
  }
}

TEST(DampingDesignTest, OfASingleMass) {
  DampingDesign design(1);
  design.Update(MatrixXd::Constant(1, 1, 2.0), MatrixXd::Constant(1, 1, 18.0), 0.5);
  EXPECT_NEAR(design.matrix()(0, 0), std::sqrt(2.0 * 18.0), 1e-13);
}

TEST(DampingDesignTest, OfATaskWithoutRows) {
  const MatrixXd empty(0, 0);
  DampingDesign design(0);
  design.Update(empty, empty, 0.5);
  EXPECT_EQ(design.matrix().size(), 0);
}

TEST(DampingDesignTest, AcceptsDiagonalStiffnessesAndNumbersWithDerivatives) {
  const Eigen::VectorXd stiffness = Eigen::VectorXd::LinSpaced(kSize, 1.0, 50.0);
  const overdot::MatrixX<2> inertia = SomeMassMatrix(overdot::Time<2>(0.0), kSize, 1);
  DampingDesign design(kSize);
  design.Update(inertia, stiffness.asDiagonal(), 0.7);
  DampingDesign expected(kSize);
  expected.Update(Value(inertia), MatrixXd(stiffness.asDiagonal()), 0.7);
  EXPECT_TRUE(IsNear(design.matrix(), expected.matrix(), 1e-12));
}

TEST(DampingDesignTest, DoesNotDependOnEarlierUpdates) {
  const MatrixXd inertia = SomeMassMatrix(0.0, kSize, 1);
  DampingDesign design(kSize);
  design.Update(SomeMassMatrix(0.0, kSize, 3), 7.0 * inertia, 0.2);
  design.Update(inertia, inertia, 0.7);
  DampingDesign expected(kSize);
  expected.Update(inertia, inertia, 0.7);
  EXPECT_EQ(design.matrix(), expected.matrix());
}

// A small flying robot: two of its moments of inertia are the same, so that only rounding errors
// connect two of its fast modes
TEST(DampingDesignTest, AcceptsRepeatedModesOfAnyFrequency) {
  const Eigen::VectorXd inertia{{0.027, 0.027, 0.027, 2.4e-5, 2.4e-5, 3.2e-5}};
  const Eigen::VectorXd stiffness{{1.0, 1.0, 1.0, 0.05, 0.05, 0.05}};
  const Eigen::VectorXd size = inertia.cwiseSqrt();
  const MatrixXd expected = (1.4 * size.cwiseProduct(stiffness.cwiseSqrt())).asDiagonal();
  DampingDesign design(kSize);
  for (int i = 0; i < 1000; ++i) {
    const MatrixXd some = 1e-16 * SomeMatrix(0.0, kSize, kSize, i);
    const MatrixXd errors = size.asDiagonal() * (some + some.transpose()) * size.asDiagonal();
    design.Update(MatrixXd(inertia.asDiagonal()) + errors, stiffness.asDiagonal(), 0.7);
    EXPECT_TRUE(IsNear(design.matrix(), expected, 1e-13));
  }
}

TEST(DampingDesignTest, StiffnessMayBeZeroInSomeDirections) {
  const MatrixXd inertia = SomeMassMatrix(0.0, kSize, 1);
  DampingDesign design(kSize);
  const MatrixXd& damping = design.matrix();
  for (int i = 0; i < 100; ++i) {
    const MatrixXd root = SomeMatrix(0.0, 2, kSize, i);
    const MatrixXd stiffness = root.transpose() * root;
    design.Update(inertia, stiffness, 1.0);
    // The damping acts in the same directions as the stiffness, because D M⁻¹ D = 4 ζ² K
    EXPECT_TRUE(IsNear(damping * inertia.inverse() * damping, 4.0 * stiffness, 1e-6));
  }
  design.Update(inertia, MatrixXd::Zero(kSize, kSize), 1.0);
  EXPECT_EQ(damping, MatrixXd::Zero(kSize, kSize));
}

TEST(DampingDesignTest, RejectsMatricesWithoutPhysicalMeaning) {
  const MatrixXd one = MatrixXd::Identity(kSize, kSize);
  const MatrixXd indefinite = Eigen::VectorXd::LinSpaced(kSize, -1.0, 3.0).asDiagonal();
  MatrixXd asymmetric = one;
  asymmetric(0, 1) = 0.5;
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  DampingDesign design(kSize);
  EXPECT_NO_THROW(design.Update(one, one, 0.0));
  const auto expect_message = [&](const char* message, const MatrixXd& inertia,
                                  const MatrixXd& stiffness, double ratio) {
    ExpectMessage(message, [&] { design.Update(inertia, stiffness, ratio); });
  };
  expect_message("the inertia is not positive definite", indefinite, one, 1.0);
  expect_message("the stiffness is negative in some direction", one, indefinite, 1.0);
  expect_message("the stiffness is negative in some direction", one, -one, 1.0);
  expect_message("a matrix is not symmetric or contains NaN", asymmetric, one, 1.0);
  expect_message("a matrix is not symmetric or contains NaN", one, asymmetric, 1.0);
  expect_message("a matrix is not symmetric or contains NaN", one, kNan * one, 1.0);
  expect_message("the stiffness is much too large", 1e-200 * one, 1e200 * one, 1.0);
  expect_message("the damping ratio is negative", one, one, -1.0);
  expect_message("the damping ratio is negative", one, one, kNan);
  expect_message("the stiffness has size 2 x 2 instead of 6 x 6", one, MatrixXd::Identity(2, 2),
                 1.0);
  expect_message("the inertia has size 2 x 2 instead of 6 x 6", MatrixXd::Identity(2, 2), one, 1.0);
}

}  // namespace
}  // namespace axode

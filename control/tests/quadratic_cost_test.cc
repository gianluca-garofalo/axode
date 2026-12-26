#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/linear_constraints.h>
#include <axode/control/quadratic_cost.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;

constexpr Index kSize = 5;

double Evaluate(const QuadraticCost& cost, const VectorXd& x) {
  return 0.5 * x.dot(cost.hessian() * x) + cost.gradient().dot(x);
}

/// Expects the weighted sum of the squares of `a y - b` without its constant term, where `y` are
/// the variables that begin with the given one.
void ExpectSumOfSquares(const QuadraticCost& cost, const MatrixXd& a, const VectorXd& b,
                        const VectorXd& weights, Index first) {
  const auto sum_of_squares = [&](const VectorXd& x) {
    return 0.5 * (a * x.segment(first, a.cols()) - b).cwiseAbs2().dot(weights);
  };
  const Index size = cost.num_variables();
  for (int seed = 0; seed < 5; ++seed) {
    const VectorXd x = SomeMatrix(0.0, size, 1, seed);
    const double expected = sum_of_squares(x) - sum_of_squares(VectorXd::Zero(size));
    EXPECT_NEAR(Evaluate(cost, x), expected, 1e-12 * (1.0 + std::abs(expected)));
  }
  EXPECT_EQ(cost.hessian(), cost.hessian().transpose());
}

TEST(QuadraticCostTest, IsZeroAtFirst) {
  const QuadraticCost cost(kSize);
  EXPECT_EQ(cost.num_variables(), kSize);
  EXPECT_EQ(cost.hessian(), MatrixXd::Zero(kSize, kSize));
  EXPECT_EQ(cost.gradient(), VectorXd::Zero(kSize));
}

TEST(QuadraticCostTest, IsTheWeightedSumOfSquaresWithoutItsConstantTerm) {
  for (const Index rows : {0, 1, 3, 16, 17, 40}) {
    const MatrixXd a = SomeMatrix(0.0, rows, kSize, 1);
    const VectorXd b = SomeMatrix(0.0, rows, 1, 2);
    VectorXd weights = SomeMatrix(0.0, rows, 1, 4).cwiseAbs();
    weights.head(rows / 3).setZero();
    QuadraticCost cost(kSize + 3);
    cost.AddLeastSquares(a, b, weights, 2);
    ExpectSumOfSquares(cost, a, b, weights, 2);
  }
}

TEST(QuadraticCostTest, ContainsTheDeviationOfSomeVariables) {
  const VectorXd values = SomeMatrix(0.0, 3, 1, 1);
  const Vector3d weights(0.5, 2.0, 0.0);
  QuadraticCost cost(kSize);
  cost.AddDeviation(values, weights, 1);
  ExpectSumOfSquares(cost, MatrixXd::Identity(3, 3), values, weights, 1);
}

TEST(QuadraticCostTest, OneWeightForAllRows) {
  const MatrixXd a = SomeMatrix(0.0, 20, kSize, 1);
  const VectorXd b = SomeMatrix(0.0, 20, 1, 2);
  QuadraticCost least_squares(kSize + 3);
  least_squares.AddLeastSquares(a, b, 0.7, 2);
  ExpectSumOfSquares(least_squares, a, b, VectorXd::Constant(20, 0.7), 2);
  QuadraticCost deviation(kSize + 3);
  deviation.AddDeviation(b.head(3), 0.7, 2);
  ExpectSumOfSquares(deviation, MatrixXd::Identity(3, 3), b.head(3), VectorXd::Constant(3, 0.7), 2);
}

TEST(QuadraticCostTest, CostsAddUpUntilTheyAreCleared) {
  const VectorXd x = SomeMatrix(0.0, kSize, 1, 3);
  const VectorXd one = VectorXd::Ones(3);
  const MatrixXd a = SomeMatrix(0.0, 3, kSize, 1);
  QuadraticCost first(kSize);
  first.AddLeastSquares(a, one, one);
  QuadraticCost second(kSize);
  second.AddLeastSquares(SomeMatrix(0.0, 3, kSize, 2), one, one);
  QuadraticCost third(kSize);
  third.AddDeviation(one, one);
  QuadraticCost sum(kSize);
  for (int i = 0; i < 2; ++i) {
    sum.Clear();
    sum.AddLeastSquares(a, one, one);
    sum.AddLeastSquares(SomeMatrix(0.0, 3, kSize, 2), one, one);
    sum.AddDeviation(one, one);
    EXPECT_NEAR(Evaluate(sum, x), Evaluate(first, x) + Evaluate(second, x) + Evaluate(third, x),
                1e-12);
  }
}

// The constraints for the reference of a task, for example, are also good as a target
TEST(QuadraticCostTest, AcceptsAnyKindOfMatrix) {
  const MatrixXd a = SomeMatrix(0.0, 3, kSize, 1);
  const VectorXd b = SomeMatrix(0.0, 3, 1, 2);
  const VectorXd one = VectorXd::Ones(3);
  QuadraticCost expected(kSize);
  expected.AddLeastSquares(a, b, one);
  LinearConstraints<1> constraints(3, kSize);
  AddEquality(overdot::Constant(a), overdot::Constant(b), constraints);
  const MatrixXd identity = MatrixXd::Identity(3, 3);
  QuadraticCost with_derivatives(kSize);
  with_derivatives.AddLeastSquares(constraints.matrix(), constraints.lower(), one);
  QuadraticCost with_products(kSize);
  with_products.AddLeastSquares(identity * a, identity * b, identity * one);
  for (const QuadraticCost& cost : {with_derivatives, with_products}) {
    EXPECT_TRUE(IsNear(cost.hessian(), expected.hessian(), 1e-15));
    EXPECT_TRUE(IsNear(cost.gradient(), expected.gradient(), 1e-15));
  }
  QuadraticCost deviation(kSize);
  deviation.AddDeviation(constraints.lower(), VectorXd::Constant(3, 2.0));
  EXPECT_TRUE(IsNear(deviation.gradient().head(3), -2.0 * b, 1e-15));
}

TEST(QuadraticCostTest, RejectsWrongArguments) {
  QuadraticCost cost(kSize);
  const MatrixXd a = MatrixXd::Zero(3, kSize);
  const VectorXd one = VectorXd::Ones(3);
  const VectorXd nan = VectorXd::Constant(3, std::numeric_limits<double>::quiet_NaN());
  ExpectMessage("AddLeastSquares: the vector b",
                [&] { cost.AddLeastSquares(a, VectorXd::Ones(2), one); });
  ExpectMessage("AddLeastSquares: the vector of weights",
                [&] { cost.AddLeastSquares(a, one, VectorXd::Ones(2)); });
  ExpectMessage("a weight is negative", [&] { cost.AddLeastSquares(a, one, -one); });
  ExpectMessage("a weight is negative", [&] { cost.AddLeastSquares(a, one, nan); });
  ExpectMessage("a weight is negative", [&] { cost.AddLeastSquares(a, one, -1.0); });
  ExpectMessage("not finite", [&] { cost.AddLeastSquares(a, one, kUnbounded); });
  ExpectMessage("too few variables", [&] { cost.AddLeastSquares(a, one, one, 1); });
  ExpectMessage("too few variables", [&] { cost.AddLeastSquares(a.leftCols(2), one, one, -1); });
  ExpectMessage("AddDeviation: the vector", [&] { cost.AddDeviation(one, VectorXd::Ones(2)); });
  ExpectMessage("a weight is negative", [&] { cost.AddDeviation(one, -one); });
  ExpectMessage("a weight is negative", [&] { cost.AddDeviation(one, nan); });
  ExpectMessage("a weight is negative", [&] { cost.AddDeviation(one, -1.0); });
  ExpectMessage("not finite", [&] { cost.AddDeviation(one, kUnbounded); });
  ExpectMessage("too few variables", [&] { cost.AddDeviation(one, one, 3); });
  EXPECT_EQ(cost.hessian(), MatrixXd::Zero(kSize, kSize));
}

}  // namespace
}  // namespace axode

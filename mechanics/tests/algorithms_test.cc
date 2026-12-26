#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/mechanics/internal/cholesky.h>
#include <axode/mechanics/internal/least_squares.h>
#include <overdot/solve.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/QR>
#include <gtest/gtest.h>

#include <algorithm>

namespace axode::internal {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using test_support::IsNear;
using test_support::SomeMatrix;

TEST(CholeskyTest, SolvesLinearSystems) {
  for (const Index size : {0, 1, 2, 7, 34}) {
    const MatrixXd a = test_support::SomeMassMatrix(0.0, size);
    const MatrixXd x = SomeMatrix(0.0, size, 3, 1);
    Cholesky cholesky(size);
    EXPECT_TRUE(cholesky.Compute(a));
    MatrixXd solution = a * x;
    cholesky.SolveLower(solution);
    cholesky.SolveUpper(solution);
    EXPECT_TRUE(IsNear(solution, x, 1e-11));
    VectorXd vector = a * x.col(0);
    cholesky.SolveLower(vector);
    cholesky.SolveUpper(vector);
    EXPECT_TRUE(IsNear(vector, x.col(0), 1e-11));
  }
}

TEST(CholeskyTest, FailsIfTheMatrixIsNotPositiveDefinite) {
  Cholesky cholesky(3);
  EXPECT_FALSE(cholesky.Compute(MatrixXd::Zero(3, 3)));
  EXPECT_FALSE(cholesky.Compute(-MatrixXd::Identity(3, 3)));
  EXPECT_EQ(cholesky.smallest_scaled_eigenvalue(), 0.0);
  const MatrixXd thin = SomeMatrix(0.0, 3, 2);
  EXPECT_FALSE(cholesky.Compute(thin * thin.transpose()));
}

TEST(CholeskyTest, SmallestEigenvalueDoesNotDependOnUnits) {
  const MatrixXd a = test_support::SomeMassMatrix(0.0, 3);
  const VectorXd units = Eigen::Vector3d(1e-6, 1.0, 1e6);
  Cholesky cholesky(3);
  EXPECT_TRUE(cholesky.Compute(a));
  const double smallest = cholesky.smallest_scaled_eigenvalue();
  EXPECT_NEAR(smallest, overdot::SmallestScaledEigenvalue(a.llt()), 1e-12);
  EXPECT_GT(smallest, 0.0);
  EXPECT_LT(smallest, 1.0);
  EXPECT_TRUE(cholesky.Compute(units.asDiagonal() * a * units.asDiagonal()));
  EXPECT_NEAR(cholesky.smallest_scaled_eigenvalue(), smallest, 1e-12);
}

/// Expects the same solutions as those of Eigen.
void ExpectPseudoInverse(const MatrixXd& a) {
  LeastSquares least_squares(a.rows(), a.cols());
  least_squares.Compute(a, 1e-10);
  Eigen::CompleteOrthogonalDecomposition<MatrixXd> reference(a.rows(), a.cols());
  reference.setThreshold(1e-10);
  reference.compute(a);
  const MatrixXd inverse = reference.pseudoInverse();
  const VectorXd b = SomeMatrix(0.0, a.cols(), 1, 3);
  VectorXd x(a.rows());
  VectorXd y(a.cols());
  least_squares.Solve(b, x, y);
  EXPECT_TRUE(IsNear(x, inverse.transpose() * b, 1e-10)) << a.rows() << " x " << a.cols();
  EXPECT_TRUE(IsNear(y, inverse * inverse.transpose() * b, 1e-10)) << a.rows() << " x " << a.cols();
}

TEST(LeastSquaresTest, AgreesWithEigenForAllSizesAndRanks) {
  for (const Index rows : {1, 2, 3, 6, 9}) {
    for (const Index cols : {1, 2, 3, 6, 9}) {
      ExpectPseudoInverse(SomeMatrix(0.0, rows, cols));
      for (Index rank = 0; rank < std::min(rows, cols); ++rank) {
        ExpectPseudoInverse(SomeMatrix(0.0, rows, rank, 1) * SomeMatrix(0.0, rank, cols, 2));
      }
    }
  }
}

// In a control loop, the rank can be another one in each cycle
TEST(LeastSquaresTest, CanBeUsedAgain) {
  LeastSquares least_squares(4, 3);
  const VectorXd b = SomeMatrix(0.0, 3, 1, 3);
  VectorXd expected_x(4);
  VectorXd expected_y(3);
  VectorXd x(4);
  VectorXd y(3);
  const MatrixXd deficient = SomeMatrix(0.0, 4, 1, 1) * SomeMatrix(0.0, 1, 3, 2);
  least_squares.Compute(deficient, 1e-10);
  least_squares.Solve(b, expected_x, expected_y);
  least_squares.Compute(SomeMatrix(0.0, 4, 3), 1e-10);
  least_squares.Solve(b, x, y);
  least_squares.Compute(deficient, 1e-10);
  least_squares.Solve(b, x, y);
  EXPECT_EQ(x, expected_x);
  EXPECT_EQ(y, expected_y);
}

}  // namespace
}  // namespace axode::internal

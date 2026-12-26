#include "mechanics/tests/sample_system.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/linear_constraints.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/internal/as_numbers.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <span>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::MatrixX;
using overdot::Time;
using overdot::Truncate;
using overdot::Value;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;

constexpr Index kRows = 3;
constexpr Index kSize = 5;
constexpr double kRate = 3.0;

template <int kOrder>
MatrixX<kOrder> Some(Index rows, Index cols, int seed) {
  return SomeMatrix(Time<kOrder>(kTime), rows, cols, seed);
}

/// The matrix and the bounds of `SomeConstraints`.
template <int kOrder>
struct Parts {
  MatrixX<kOrder> matrix = Some<kOrder>(kRows, kSize, 1);
  VectorX<kOrder> lower = Some<kOrder>(kRows, 1, 2);
  VectorX<kOrder> upper = Some<kOrder>(kRows, 1, 3);
};

template <int kOrder>
LinearConstraints<kOrder> SomeConstraints() {
  const Parts<kOrder> parts;
  LinearConstraints<kOrder> constraints(kRows, kSize);
  AddBounds(parts.matrix, parts.lower, parts.upper, constraints);
  return constraints;
}

/// Expects bounds that do not exist and never will.
template <typename Bounds>
void ExpectUnbounded(const Bounds& bounds, double sign) {
  for (Index i = 0; i < bounds.size(); ++i) EXPECT_EQ(bounds[i], sign * kUnbounded);
}

TEST(LinearConstraintsTest, HaveNoRowsAtFirst) {
  const LinearConstraints<2> constraints(kRows, kSize);
  EXPECT_EQ(constraints.rows(), 0);
  EXPECT_EQ(constraints.num_variables(), kSize);
  EXPECT_EQ(constraints.matrix().rows(), 0);
  EXPECT_EQ(constraints.matrix().cols(), kSize);
  EXPECT_EQ(constraints.lower().size(), 0);
  EXPECT_EQ(constraints.upper().size(), 0);
}

TEST(LinearConstraintsTest, AppendRowsThatAllowEverythingAndCanBeFilledIn) {
  LinearConstraints<1> constraints(kRows, kSize);
  for (int i = 0; i < 2; ++i) {  // also in the second cycle
    constraints.Clear();
    ConstraintRows<1> first = constraints.Append(1);
    EXPECT_EQ(first.matrix, MatrixX<1>(MatrixX<1>::Zero(1, kSize)));
    ExpectUnbounded(first.lower, -1.0);
    ExpectUnbounded(first.upper, 1.0);
    first.matrix(0, 2) = 4.0;
    first.lower[0] = 5.0;
    ConstraintRows<1> others = constraints.Append(2);
    others.matrix(1, 0) = 6.0;
    others.upper[1] = 7.0;
    ASSERT_EQ(constraints.rows(), 3);
    EXPECT_EQ(Value(constraints.matrix()).col(2), Vector3d(4.0, 0.0, 0.0));
    EXPECT_EQ(Value(constraints.matrix()).col(0), Vector3d(0.0, 0.0, 6.0));
    EXPECT_EQ(Value(constraints.lower()), Vector3d(5.0, -kUnbounded, -kUnbounded));
    EXPECT_EQ(Value(constraints.upper()), Vector3d(kUnbounded, kUnbounded, 7.0));
  }
}

TEST(LinearConstraintsTest, RejectMoreRowsThanThereIsRoomFor) {
  LinearConstraints<> constraints(4, kSize);
  const MatrixXd jacobian = MatrixXd::Ones(3, kSize);
  KeepAtRest(jacobian, constraints);
  ExpectMessage("there is no room for more rows; has Clear() been called?",
                [&] { KeepAtRest(jacobian, constraints); });
  EXPECT_EQ(constraints.rows(), 3);
  KeepAtRest(jacobian.topRows(1), constraints);
  ExpectMessage("LinearConstraints", [&] { (void)constraints.Append(1); });
  ExpectMessage("LinearConstraints", [&] { (void)constraints.Append(-1); });
  EXPECT_EQ(constraints.Append(0).lower.size(), 0);
}

// Solvers need plain arrays with one row after the other
TEST(LinearConstraintsTest, AreStoredRowByRow) {
  LinearConstraints<> constraints(10, kSize);
  const MatrixXd a = SomeMatrix(0.0, kRows, kSize, 1);
  AddEquality(a, a.col(0), constraints);
  AddEquality(a, a.col(1), constraints);
  ASSERT_EQ(constraints.rows(), 2 * kRows);
  const auto entries = constraints.matrix().reshaped<Eigen::RowMajor>();
  const double* matrix = constraints.matrix().data();
  EXPECT_TRUE(std::ranges::equal(entries, std::span(matrix, 2 * kRows * kSize)));
  EXPECT_EQ(matrix[kSize], a(1, 0));
  EXPECT_EQ(constraints.lower().data()[kRows], a(0, 1));
  EXPECT_EQ(constraints.matrix().data(), matrix);  // the access makes no copy
}

TEST(LinearConstraintsTest, BoundsOnOneSideAndOnBoth) {
  const Parts<2> parts;
  LinearConstraints<2> constraints(kRows, kSize);
  AddLowerBound(parts.matrix, parts.lower, constraints);
  ExpectEqualDerivatives(constraints.matrix(), parts.matrix);
  ExpectEqualDerivatives(constraints.lower(), parts.lower);
  ExpectUnbounded(constraints.upper(), 1.0);
  constraints.Clear();
  AddUpperBound(parts.matrix, parts.upper, constraints);
  ExpectEqualDerivatives(constraints.matrix(), parts.matrix);
  ExpectUnbounded(constraints.lower(), -1.0);
  ExpectEqualDerivatives(constraints.upper(), parts.upper);
  constraints.Clear();
  AddBounds(parts.matrix, parts.lower, parts.upper, constraints);
  ExpectEqualDerivatives(constraints.matrix(), parts.matrix);
  ExpectEqualDerivatives(constraints.lower(), parts.lower);
  ExpectEqualDerivatives(constraints.upper(), parts.upper);
  constraints.Clear();
  AddEquality(parts.matrix, parts.lower, constraints);
  ExpectEqualDerivatives(constraints.matrix(), parts.matrix);
  ExpectEqualDerivatives(constraints.lower(), parts.lower);
  ExpectEqualDerivatives(constraints.upper(), parts.lower);
  constraints.Clear();
  KeepAtRest(parts.matrix, constraints);
  ExpectEqualDerivatives(constraints.matrix(), parts.matrix);
  EXPECT_EQ(constraints.lower(), VectorX<2>(VectorX<2>::Zero(kRows)));
  EXPECT_EQ(constraints.upper(), VectorX<2>(VectorX<2>::Zero(kRows)));
}

TEST(LinearConstraintsTest, KnowHowMuchTheyAreViolated) {
  using Eigen::Vector2d;
  LinearConstraints<2> constraints(3, 2);
  EXPECT_EQ(LargestViolation(constraints, Vector2d(1.0, 2.0)), 0.0);
  LimitVariables(overdot::Constant(Vector2d(-1.0, -kUnbounded)),
                 overdot::Constant(Vector2d(3.0, 5.0)), 0, constraints);
  const MatrixXd sum = MatrixXd::Ones(1, 2);
  AddEquality(overdot::Constant(sum), overdot::Constant(VectorXd::Constant(1, 4.0)), constraints);
  EXPECT_EQ(LargestViolation(constraints, Vector2d(1.0, 3.0)), 0.0);
  EXPECT_EQ(LargestViolation(constraints, Vector2d(3.5, 0.5)), 0.5);
  EXPECT_EQ(LargestViolation(constraints, Vector2d(-3.0, 7.0)), 2.0);
  EXPECT_EQ(LargestViolation(constraints, Vector2d(1.0, 0.0)), 3.0);
  EXPECT_EQ(LargestViolation(constraints, overdot::Constant(Vector2d(1.0, 0.0))), 3.0);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(LargestViolation(constraints, Vector2d(nan, 1.0)), kUnbounded);
  EXPECT_EQ(LargestViolation(constraints, Vector2d(1.0, kUnbounded)), kUnbounded);
  ExpectMessage("LargestViolation: the vector of variables",
                [&] { (void)LargestViolation(constraints, Vector3d::Zero()); });
}

// Some solvers return NaN without a message: https://github.com/kevinzakka/mink/issues/104
TEST(LinearConstraintsTest, AreViolatedByEverythingThatIsNotFinite) {
  const MatrixXd one = MatrixXd::Identity(1, 1);
  for (const double wrong : {std::numeric_limits<double>::quiet_NaN(), kUnbounded, -kUnbounded}) {
    LinearConstraints<> constraints(1, 1);
    EXPECT_EQ(LargestViolation(constraints, VectorXd::Constant(1, wrong)), kUnbounded);
    AddLowerBound(one, VectorXd::Zero(1), constraints);
    EXPECT_EQ(LargestViolation(constraints, VectorXd::Constant(1, wrong)), kUnbounded);
  }
  const VectorXd nan = VectorXd::Constant(1, std::numeric_limits<double>::quiet_NaN());
  LinearConstraints<> lower(1, 1);
  AddLowerBound(one, nan, lower);
  EXPECT_EQ(LargestViolation(lower, VectorXd::Zero(1)), kUnbounded);
  LinearConstraints<> upper(1, 1);
  AddUpperBound(one, nan, upper);
  EXPECT_EQ(LargestViolation(upper, VectorXd::Zero(1)), kUnbounded);
}

TEST(LinearConstraintsTest, KnowAsManyDerivativesAsNeeded) {
  const Parts<3> parts;
  LinearConstraints<1> constraints(4 * kRows, kSize);
  AddBounds(parts.matrix, parts.lower, Truncate<2>(parts.upper), constraints);
  ExpectEqualDerivatives(constraints.matrix(), Truncate<1>(parts.matrix));
  ExpectEqualDerivatives(constraints.lower(), Truncate<1>(parts.lower));
  ExpectEqualDerivatives(constraints.upper(), Truncate<1>(parts.upper));
  constraints.Clear();
  const MatrixXd a = Value(parts.matrix);
  AddLowerBound(overdot::Constant(a), overdot::Constant(a.col(0)), constraints);
  AddUpperBound(overdot::Constant(a), overdot::Constant(a.col(0)), constraints);
  AddEquality(overdot::Constant(a), overdot::Constant(a.col(0)), constraints);
  EXPECT_EQ(constraints.lower()[0], a(0, 0));  // with derivatives that are zero
  EXPECT_EQ(constraints.upper()[2 * kRows], a(0, 0));
  LinearConstraints<> plain(4 * kRows, kSize);
  AddBounds(parts.matrix, parts.lower, parts.upper, plain);
  AddBounds(a, parts.lower, Value(parts.upper), plain);
  EXPECT_EQ(plain.matrix().topRows(kRows), a);
  EXPECT_EQ(plain.matrix().bottomRows(kRows), a);
  EXPECT_EQ(plain.lower().tail(kRows), Value(parts.lower));
  EXPECT_EQ(plain.upper().head(kRows), Value(parts.upper));
}

TEST(LinearConstraintsTest, LimitSomeOfTheVariables) {
  const VectorX<1> x = Some<1>(4, 1, 1);
  VectorX<1> lower = x;
  VectorX<1> upper = 2.0 * x;
  lower[1] = -kUnbounded;
  lower[2] = -kUnbounded;
  upper[2] = kUnbounded;
  upper[3] = kUnbounded;
  LinearConstraints<1> constraints(4, 7);
  LimitVariables(lower, upper, 2, constraints);
  MatrixXd selection = MatrixXd::Zero(3, 7);
  selection(0, 2) = selection(1, 3) = selection(2, 5) = 1.0;
  ExpectEqualDerivatives(constraints.matrix(), Truncate<1>(overdot::Constant(selection)));
  EXPECT_EQ(constraints.lower()[0], x[0]);
  EXPECT_EQ(constraints.lower()[1], -kUnbounded);
  EXPECT_EQ(constraints.lower()[2], x[3]);
  EXPECT_EQ(constraints.upper()[0], 2.0 * x[0]);
  EXPECT_EQ(constraints.upper()[1], 2.0 * x[1]);
  EXPECT_EQ(constraints.upper()[2], kUnbounded);
}

// A solver should fail rather than ignore a mistake
TEST(LinearConstraintsTest, DoNotIgnoreLimitsThatAreNan) {
  const VectorXd nan = VectorXd::Constant(1, std::numeric_limits<double>::quiet_NaN());
  LinearConstraints<> constraints(1, 1);
  LimitVariables(nan, VectorXd::Constant(1, kUnbounded), 0, constraints);
  EXPECT_EQ(constraints.rows(), 1);
}

/// A task with the rows of `SomeConstraints` and its bounds as the error and the reference.
TrackingTask<3> SomeTask() {
  const Parts<3> parts;
  TrackingTask<3> task(kRows, kSize);
  TrackingRows<3> rows = task.Append(kRows);
  rows.error = parts.lower;
  rows.jacobian = parts.matrix;
  rows.reference_velocity = parts.upper;
  return task;
}

TEST(FollowReferenceTest, LetsTheErrorDecayExponentially) {
  const Parts<2> parts;
  const auto expect_decay = [&](const auto& gain, const MatrixXd& as_matrix) {
    LinearConstraints<2> constraints(kRows, kSize);
    FollowReference(SomeTask(), gain, constraints);
    // ė = J v - r = -K e
    ExpectEqualDerivatives((constraints.lower() - parts.upper).eval(),
                           (-overdot::Constant(as_matrix) * parts.lower).eval());
    EXPECT_EQ(constraints.upper(), constraints.lower());
    ExpectEqualDerivatives(constraints.matrix(), parts.matrix);
  };
  const MatrixXd gain = SomeMatrix(0.0, kRows, kRows, 5);
  const Vector3d gains(2.0, 3.0, 4.0);
  expect_decay(gain, gain);
  expect_decay(gain * gain.transpose(), gain * gain.transpose());
  expect_decay(gains.asDiagonal(), gains.asDiagonal());
  expect_decay(kRate, kRate * MatrixXd::Identity(kRows, kRows));
}

/// Expects that a problem with more variables has nothing to do with the additional ones.
template <int kOrder>
void ExpectNoOtherVariables(const LinearConstraints<kOrder>& constraints, Index first, Index size) {
  const MatrixXd matrix = First<0>(constraints.matrix());
  EXPECT_TRUE(matrix.leftCols(first).isZero(0.0));
  EXPECT_TRUE(matrix.rightCols(matrix.cols() - first - size).isZero(0.0));
}

TEST(AddConstraintsTest, CopiesThemIntoALargerProblem) {
  const Parts<2> parts;
  LinearConstraints<1> all(2 * kRows, kSize + 3);
  AddConstraints(SomeConstraints<2>(), 2, all);
  ExpectNoOtherVariables(all, 2, kSize);
  ExpectEqualDerivatives(all.matrix().middleCols(2, kSize).eval(), Truncate<1>(parts.matrix));
  ExpectEqualDerivatives(all.lower(), Truncate<1>(parts.lower));
  ExpectEqualDerivatives(all.upper(), Truncate<1>(parts.upper));
  // Even from the same constraints
  AddConstraints(all, 0, all);
  ASSERT_EQ(all.rows(), 2 * kRows);
  EXPECT_EQ(Value(all.matrix()).topRows(kRows), Value(all.matrix()).bottomRows(kRows));
  EXPECT_EQ(Value(all.lower()).head(kRows), Value(all.lower()).tail(kRows));
  EXPECT_EQ(Value(all.upper()).head(kRows), Value(all.upper()).tail(kRows));
}

// With the slack `s = upper - A x`, the constraint on the rate is `ṡ + a s >= 0`
template <int kOrder>
void ExpectBoundsOnTheRateOfTheSlack() {
  const Parts<kOrder + 1> parts;
  const VectorX<kOrder + 1> x = Some<kOrder + 1>(kSize, 1, 4);
  LinearConstraints<kOrder> on_rate(kRows, kSize + 3);
  Differentiate(SomeConstraints<kOrder + 1>(), x, kRate, 1, on_rate);
  ExpectNoOtherVariables(on_rate, 1, kSize);
  const VectorX<kOrder> value = Truncate<kOrder>(parts.matrix) * Dt(x);
  const VectorX<kOrder> matrix_times_rate =
      overdot::Truncate<kOrder>(internal::AsNumbers(on_rate.matrix().middleCols(1, kSize).eval())) *
      Dt(x);
  ExpectEqualDerivatives(matrix_times_rate, value);
  const auto expected = [&](const VectorX<kOrder + 1>& bound) {
    const VectorX<kOrder + 1> slack = bound - parts.matrix * x;
    return (Dt(slack) + kRate * slack).eval();
  };
  ExpectEqualDerivatives((internal::AsNumbers(on_rate.upper()) - value).eval(),
                         expected(parts.upper), 1e-11);
  ExpectEqualDerivatives((internal::AsNumbers(on_rate.lower()) - value).eval(),
                         expected(parts.lower), 1e-11);
}

TEST(DifferentiateTest, BoundsTheRateAtWhichTheSlackDecreases) {
  ExpectBoundsOnTheRateOfTheSlack<0>();
  ExpectBoundsOnTheRateOfTheSlack<1>();
  ExpectBoundsOnTheRateOfTheSlack<2>();
  ExpectBoundsOnTheRateOfTheSlack<3>();
}

TEST(DifferentiateTest, KnowsAsManyDerivativesAsNeeded) {
  const VectorX<4> x = Some<4>(kSize, 1, 4);
  LinearConstraints<2> expected(kRows, kSize);
  Differentiate(SomeConstraints<3>(), x, kRate, 0, expected);
  LinearConstraints<> plain(kRows, kSize);
  Differentiate(SomeConstraints<4>(), Value(x), kRate, 0, plain);
  EXPECT_TRUE(IsNear(plain.matrix(), Value(expected.matrix()), 1e-15));
  EXPECT_TRUE(IsNear(plain.lower(), Value(expected.lower()), 1e-14));
  EXPECT_TRUE(IsNear(plain.upper(), Value(expected.upper()), 1e-14));
  plain.Clear();
  Differentiate(SomeConstraints<1>(), overdot::ValueOnly(Value(x)), kRate, 0, plain);
  EXPECT_TRUE(IsNear(plain.upper(), Value(expected.upper()), 1e-14));
  // The variables can be a formula
  const MatrixXd t = SomeMatrix(0.0, kSize, 2, 6);
  const Eigen::Vector2d y(0.3, 0.4);
  plain.Clear();
  Differentiate(SomeConstraints<1>(), t * y, kRate, 0, plain);
  LinearConstraints<> other(kRows, kSize);
  Differentiate(SomeConstraints<1>(), (t * y).eval(), kRate, 0, other);
  EXPECT_TRUE(IsNear(plain.upper(), other.upper(), 1e-14));
  EXPECT_TRUE(IsNear(plain.matrix(), other.matrix(), 1e-15));
}

// As close to the bound as allowed, at every instant
TEST(DifferentiateTest, KeepsTheConstraintSatisfied) {
  LinearConstraints<1> limit(1, 1);
  LimitVariables(overdot::Constant(VectorXd::Constant(1, -kUnbounded)),
                 overdot::Constant(VectorXd::Ones(1)), 0, limit);
  LinearConstraints<> on_rate(1, 1);
  constexpr double kStep = 1e-3;
  VectorXd x = VectorXd::Zero(1);
  for (int i = 0; i < 5000; ++i) {
    on_rate.Clear();
    Differentiate(limit, x, kRate, 0, on_rate);
    x += kStep * on_rate.upper().cwiseMin(10.0);
    ASSERT_LE(x[0], 1.0);
  }
  EXPECT_NEAR(x[0], 1.0, 1e-6);
}

template <int kOrder>
void ExpectTheSameDistanceToTheBounds() {
  const Parts<kOrder> parts;
  const MatrixX<kOrder> t = Some<kOrder>(kSize, 4, 5);
  const VectorX<kOrder> c = Some<kOrder>(kSize, 1, 6);
  const VectorX<kOrder> y = Some<kOrder>(4, 1, 7);
  LinearConstraints<kOrder> result(kRows, 6);
  Substitute(SomeConstraints<kOrder>(), t, c, 2, result);
  ExpectNoOtherVariables(result, 2, 4);
  const VectorX<kOrder> value = internal::AsNumbers(result.matrix().middleCols(2, 4).eval()) * y;
  const VectorX<kOrder> expected = parts.matrix * (t * y + c);
  ExpectEqualDerivatives((internal::AsNumbers(result.upper()) - value).eval(),
                         (parts.upper - expected).eval());
  ExpectEqualDerivatives((internal::AsNumbers(result.lower()) - value).eval(),
                         (parts.lower - expected).eval());
}

TEST(SubstituteTest, KeepsTheDistanceToTheBounds) {
  ExpectTheSameDistanceToTheBounds<0>();
  ExpectTheSameDistanceToTheBounds<1>();
  ExpectTheSameDistanceToTheBounds<2>();
  ExpectTheSameDistanceToTheBounds<3>();
  ExpectTheSameDistanceToTheBounds<4>();
}

TEST(SubstituteTest, AcceptsAnyKindOfMatrix) {
  const MatrixX<3> t = Some<3>(kSize, 4, 5);
  const VectorX<3> c = Some<3>(kSize, 1, 6);
  LinearConstraints<> expected(kRows, 4);
  Substitute(SomeConstraints<0>(), Value(t), Value(c), 0, expected);
  const auto expect_the_same = [&](const auto& constraints, const auto& matrix,
                                   const auto& offset) {
    LinearConstraints<> result(kRows, 4);
    Substitute(constraints, matrix, offset, 0, result);
    EXPECT_TRUE(IsNear(result.matrix(), expected.matrix(), 1e-14));
    EXPECT_TRUE(IsNear(result.lower(), expected.lower(), 1e-14));
    EXPECT_TRUE(IsNear(result.upper(), expected.upper(), 1e-14));
  };
  const MatrixXd identity = MatrixXd::Identity(kSize, kSize);
  expect_the_same(SomeConstraints<2>(), t, c);
  expect_the_same(SomeConstraints<2>(), Value(t), Value(c));
  expect_the_same(SomeConstraints<0>(), t, Value(c));
  expect_the_same(SomeConstraints<0>(), identity * Value(t), identity * Value(c));
  expect_the_same(SomeConstraints<1>(), identity * Value(t), identity * Value(c));
}

TEST(LinearConstraintsTest, MissingBoundsStayMissing) {
  const Parts<3> parts;
  LinearConstraints<3> constraints(kRows, kSize);
  ConstraintRows<3> rows = constraints.Append(kRows);
  rows.matrix = parts.matrix;
  rows.upper = parts.upper;
  rows.upper[1] = kUnbounded;
  const VectorX<3> x = Some<3>(kSize, 1, 4);
  LinearConstraints<2> once(kRows, kSize);
  Differentiate(constraints, x, kRate, 0, once);
  LinearConstraints<1> twice(kRows, kSize);
  Differentiate(once, Dt(x), kRate, 0, twice);
  ExpectUnbounded(twice.lower(), -1.0);
  EXPECT_EQ(twice.upper()[1], kUnbounded);
  EXPECT_TRUE(isfinite(twice.upper()[0]) && isfinite(twice.upper()[2]));
  LinearConstraints<2> shifted(kRows, kSize);
  Substitute(constraints, overdot::Constant(MatrixXd::Identity(kSize, kSize)), x, 0, shifted);
  ExpectUnbounded(shifted.lower(), -1.0);
  EXPECT_EQ(shifted.upper()[1], kUnbounded);
  EXPECT_TRUE(isfinite(shifted.upper()[0]) && isfinite(shifted.upper()[2]));
}

TEST(LinearConstraintsTest, WithoutRowsAreAlsoPossible) {
  const LinearConstraints<1> none(kRows, kSize);
  const VectorXd x = VectorXd::Zero(kSize);
  LinearConstraints<> result(kRows, kSize);
  AddConstraints(none, 0, result);
  Differentiate(none, x, kRate, 0, result);
  Substitute(none, MatrixXd::Identity(kSize, kSize), x, 0, result);
  KeepAtRest(MatrixXd::Zero(0, kSize), result);
  LimitVariables(-kUnbounded * VectorXd::Ones(kSize), kUnbounded * VectorXd::Ones(kSize), 0,
                 result);
  EXPECT_EQ(result.rows(), 0);
}

TEST(LinearConstraintsTest, RejectWrongSizes) {
  LinearConstraints<> result(20, kSize);
  const LinearConstraints<1> constraints = SomeConstraints<1>();
  const MatrixXd a = MatrixXd::Zero(kRows, kSize);
  const MatrixXd too_wide = MatrixXd::Zero(kRows, kSize + 1);
  const VectorXd b = VectorXd::Zero(kRows);
  const VectorXd x = VectorXd::Zero(kSize);
  ExpectMessage("AddEquality: the matrix has size 3 x 6 instead of 3 x 5",
                [&] { AddEquality(too_wide, b, result); });
  ExpectMessage("AddEquality: the vector", [&] { AddEquality(a, x, result); });
  ExpectMessage("AddLowerBound: the matrix", [&] { AddLowerBound(too_wide, b, result); });
  ExpectMessage("AddLowerBound: the vector", [&] { AddLowerBound(a, x, result); });
  ExpectMessage("AddUpperBound: the matrix", [&] { AddUpperBound(too_wide, b, result); });
  ExpectMessage("AddUpperBound: the vector", [&] { AddUpperBound(a, x, result); });
  ExpectMessage("AddBounds: the matrix", [&] { AddBounds(too_wide, b, b, result); });
  ExpectMessage("AddBounds: the vector of lower", [&] { AddBounds(a, x, b, result); });
  ExpectMessage("AddBounds: the vector of upper", [&] { AddBounds(a, b, x, result); });
  ExpectMessage("KeepAtRest", [&] { KeepAtRest(too_wide, result); });
  ExpectMessage("LimitVariables: the vector", [&] { LimitVariables(b, x, 0, result); });
  ExpectMessage("LimitVariables: there are", [&] { LimitVariables(b, b, 3, result); });
  ExpectMessage("LimitVariables: there are", [&] { LimitVariables(b, b, -1, result); });
  ExpectMessage("FollowReference: the Jacobian",
                [&] { FollowReference(TrackingTask<0>(1, 4), 1.0, result); });
  ExpectMessage("FollowReference: the gain",
                [&] { FollowReference(SomeTask(), MatrixXd::Identity(2, 2), result); });
  ExpectMessage("FollowReference: the rate", [&] { FollowReference(SomeTask(), -1.0, result); });
  ExpectMessage("AddConstraints", [&] { AddConstraints(constraints, 1, result); });
  ExpectMessage("Differentiate: the vector",
                [&] { Differentiate(constraints, b, kRate, 0, result); });
  ExpectMessage("Differentiate: the result",
                [&] { Differentiate(constraints, x, kRate, 1, result); });
  ExpectMessage("Differentiate: the rate", [&] { Differentiate(constraints, x, 0.0, 0, result); });
  const MatrixXd t = MatrixXd::Zero(kSize, 2);
  ExpectMessage("Substitute: the transformation",
                [&] { Substitute(constraints, a, x, 0, result); });
  ExpectMessage("Substitute: the offset", [&] { Substitute(constraints, t, b, 0, result); });
  ExpectMessage("Substitute: the result", [&] { Substitute(constraints, t, x, 4, result); });
  EXPECT_EQ(result.rows(), 0);
}

}  // namespace
}  // namespace axode

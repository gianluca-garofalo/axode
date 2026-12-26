#include "mechanics/tests/sample_system.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/mechanics/constrained_motion.h>
#include <axode/mechanics/equation_of_motion.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::Derivative;
using overdot::MatrixX;
using overdot::Time;
using overdot::Value;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;

constexpr Index kSize = 6;

class ConstrainedMotionTest : public testing::Test {
 protected:
  /// Expects that the motion satisfies the equation of motion.
  void ExpectMotion(const ConstrainedMotion& motion, const MatrixX<1>& jacobian) const {
    const VectorXd force = equation_.mass_matrix * motion.acceleration() +
                           equation_.coriolis_matrix * velocity_ + equation_.gravity_torques;
    EXPECT_TRUE(
        IsNear(force, torques_ + Value(jacobian).transpose() * motion.constraint_force(), 1e-11));
  }
  /// The rate of `J v`.
  [[nodiscard]] VectorXd RateOf(const MatrixX<1>& jacobian, const VectorXd& acceleration) const {
    return Value(jacobian) * acceleration + Derivative<1>(jacobian) * velocity_;
  }

  EquationOfMotion<> equation_ = SomeEquation<0>(kSize);
  VectorXd velocity_ = SomeVelocity<0>(kSize);
  VectorXd torques_ = SomeMatrix(kTime, kSize, 1, 7);
  MatrixX<1> jacobian_ = SomeMatrix(Time<1>(kTime), 2, kSize, 5);
};

TEST_F(ConstrainedMotionTest, SatisfiesTheConstraints) {
  ConstrainedMotion motion(2, kSize);
  motion.Update(equation_, velocity_, torques_, jacobian_);
  ExpectMotion(motion, jacobian_);
  EXPECT_TRUE(IsNear(RateOf(jacobian_, motion.acceleration()), VectorXd::Zero(2), 1e-12));
}

TEST_F(ConstrainedMotionTest, CanCorrectAViolation) {
  const VectorXd rate = -20.0 * Value(jacobian_) * velocity_;
  ConstrainedMotion motion(2, kSize);
  motion.Update(equation_, velocity_, torques_, jacobian_, rate);
  ExpectMotion(motion, jacobian_);
  EXPECT_TRUE(IsNear(RateOf(jacobian_, motion.acceleration()), rate, 1e-11));
}

TEST_F(ConstrainedMotionTest, AcceptsArgumentsThatKnowMore) {
  ConstrainedMotion expected(2, kSize);
  expected.Update(equation_, velocity_, torques_, jacobian_);
  ConstrainedMotion motion(2, kSize);
  motion.Update(SomeEquation<2>(kSize), SomeVelocity<2>(kSize), torques_,
                SomeMatrix(Time<3>(kTime), 2, kSize, 5));
  EXPECT_TRUE(IsNear(motion.acceleration(), expected.acceleration(), 1e-12));
}

TEST_F(ConstrainedMotionTest, RedundantConstraintsShareTheForce) {
  MatrixX<1> twice(4, kSize);
  twice << jacobian_, jacobian_;
  ConstrainedMotion redundant(4, kSize);
  redundant.Update(equation_, velocity_, torques_, twice);
  ConstrainedMotion expected(2, kSize);
  expected.Update(equation_, velocity_, torques_, jacobian_);
  ExpectMotion(redundant, twice);
  EXPECT_TRUE(IsNear(redundant.acceleration(), expected.acceleration(), 1e-12));
  const VectorXd half = expected.constraint_force() / 2.0;
  EXPECT_TRUE(IsNear(redundant.constraint_force().head(2), half, 1e-12));
  EXPECT_TRUE(IsNear(redundant.constraint_force().tail(2), half, 1e-12));
}

// Heavy and light bodies in one system, as in a robot with fingers, increase the rounding errors
TEST(ConstrainedMotionOfAnySystemTest, RedundantConstraintsDoNotLeadToHugeForces) {
  constexpr Index kMany = 18;
  const VectorXd weights =
      VectorXd::LinSpaced(kMany, 0.0, -2.5).unaryExpr([](double x) { return std::pow(10.0, x); });
  const VectorXd zero = VectorXd::Zero(kMany);
  ConstrainedMotion expected(1, kMany);
  ConstrainedMotion motion(2, kMany);
  for (int i = 0; i < 500; ++i) {
    const MatrixXd root = SomeMatrix(0.0, kMany, kMany, i) * weights.asDiagonal();
    const EquationOfMotion<> equation(root * root.transpose(), MatrixXd::Zero(kMany, kMany),
                                      SomeMatrix(0.0, kMany, 1, i + 1));
    const MatrixXd once = SomeMatrix(0.0, 1, kMany, i + 2);
    MatrixXd twice(2, kMany);
    twice << once, 0.7 * once;
    expected.Update(equation, zero, zero, overdot::Constant(once));
    motion.Update(equation, zero, zero, overdot::Constant(twice));
    const VectorXd force = twice.transpose() * motion.constraint_force();
    EXPECT_TRUE(IsNear(force, once.transpose() * expected.constraint_force(), 1e-6 * force.norm()));
  }
}

TEST_F(ConstrainedMotionTest, FindsACompromiseBetweenContradictions) {
  MatrixX<1> twice(2, kSize);
  twice << jacobian_.topRows(1), jacobian_.topRows(1);
  ConstrainedMotion motion(2, kSize);
  motion.Update(equation_, velocity_, torques_, twice, Eigen::Vector2d(1.0, 3.0));
  EXPECT_TRUE(IsNear(RateOf(twice, motion.acceleration()), VectorXd::Constant(2, 2.0), 1e-11));
}

TEST_F(ConstrainedMotionTest, AcceptsMoreConstraintsThanVelocities) {
  const MatrixX<1> many = SomeMatrix(Time<1>(kTime), kSize + 3, kSize, 5);
  ConstrainedMotion motion(kSize + 3, kSize);
  motion.Update(equation_, VectorXd::Zero(kSize), torques_, many);
  EXPECT_TRUE(IsNear(motion.acceleration(), VectorXd::Zero(kSize), 1e-11));
}

// Only rounding errors are left of the Jacobian if the points of contact lie on the axis of the
// joint that moves them. Led to huge speeds elsewhere: https://github.com/dartsim/dart/pull/3707
TEST_F(ConstrainedMotionTest, IgnoresConstraintsThatItCannotViolate) {
  ConstrainedMotion expected(0, kSize);
  expected.Update(equation_, velocity_, torques_);
  ConstrainedMotion motion(2, kSize);
  for (const double scale : {0.0, 1e-17, 1e-9}) {
    motion.Update(equation_, velocity_, torques_, scale * jacobian_);
    EXPECT_TRUE(IsNear(motion.acceleration(), expected.acceleration(), 1e-14));
    EXPECT_EQ(motion.constraint_force(), VectorXd::Zero(2));
  }
  // Short rows can have another reason, such as their units
  motion.Update(equation_, velocity_, torques_, 1e-6 * jacobian_);
  EXPECT_TRUE(IsNear(RateOf(jacobian_, motion.acceleration()), VectorXd::Zero(2), 1e-11));
}

// A robot walks: its feet lift off and touch down again
TEST_F(ConstrainedMotionTest, ConstraintsMayComeAndGo) {
  const MatrixX<1> both = SomeMatrix(Time<1>(kTime), 4, kSize, 5);
  const VectorXd rate = SomeMatrix(kTime, 4, 1, 6);
  MatrixX<1> left = both;
  left.bottomRows(2).setZero();
  ConstrainedMotion motion(4, kSize);
  motion.Update(equation_, velocity_, torques_, both, rate);
  const VectorXd acceleration = motion.acceleration();
  const VectorXd force = motion.constraint_force();

  motion.Update(equation_, velocity_, torques_, left, rate);
  ConstrainedMotion expected(2, kSize);
  expected.Update(equation_, velocity_, torques_, left.topRows(2), rate.head(2));
  EXPECT_TRUE(IsNear(motion.acceleration(), expected.acceleration(), 1e-12));
  EXPECT_TRUE(IsNear(motion.constraint_force().head(2), expected.constraint_force(), 1e-12));
  EXPECT_EQ(motion.constraint_force().tail(2), VectorXd::Zero(2));

  motion.Update(equation_, velocity_, torques_, both, rate);
  EXPECT_EQ(motion.acceleration(), acceleration);
  EXPECT_EQ(motion.constraint_force(), force);
}

// Comparisons with NaN are false, so a solver can take such a constraint for one without effect:
// https://github.com/google-deepmind/mujoco/commit/8d60957
TEST_F(ConstrainedMotionTest, PassesOnNumbersThatAreNone) {
  for (const double none : {std::nan(""), std::numeric_limits<double>::infinity()}) {
    for (const Index rows : {1, 2}) {
      ConstrainedMotion motion(rows, kSize);
      for (Index i = 0; i < rows * kSize; ++i) {
        MatrixX<1> jacobian = jacobian_.topRows(rows);
        jacobian(i) = none;
        motion.Update(equation_, velocity_, torques_, jacobian);
        EXPECT_FALSE(motion.acceleration().allFinite());
        EXPECT_FALSE(motion.constraint_force().allFinite());
      }
    }
  }
}

TEST_F(ConstrainedMotionTest, WithoutConstraints) {
  ConstrainedMotion motion(0, kSize);
  motion.Update(equation_, velocity_, torques_);
  const VectorXd expected = equation_.mass_matrix.llt().solve(
      torques_ - equation_.coriolis_matrix * velocity_ - equation_.gravity_torques);
  EXPECT_TRUE(IsNear(motion.acceleration(), expected, 1e-12));
  EXPECT_EQ(motion.constraint_force().size(), 0);
}

TEST_F(ConstrainedMotionTest, RejectsMassMatricesThatAreNotPositiveDefinite) {
  ConstrainedMotion motion(0, kSize);
  equation_.mass_matrix.diagonal()[0] = -1.0;
  ExpectMessage("the mass matrix is not positive definite",
                [&] { motion.Update(equation_, velocity_, torques_); });
  for (int i = 0; i < 100; ++i) {
    const MatrixXd root = SomeMatrix(0.0, kSize, kSize - 1, i);
    equation_.mass_matrix = root * root.transpose();
    ExpectMessage("the mass matrix is not positive definite",
                  [&] { motion.Update(equation_, velocity_, torques_); });
  }
}

TEST_F(ConstrainedMotionTest, RejectsWrongSizes) {
  ConstrainedMotion motion(2, kSize);
  const MatrixX<1> small = MatrixX<1>::Zero(2, 2);
  const VectorXd one = VectorXd::Ones(1);
  ExpectMessage("ConstrainedMotion: the Jacobian has size 2 x 2 instead of 2 x 6",
                [&] { motion.Update(equation_, velocity_, torques_, small); });
  ExpectMessage("ConstrainedMotion: the vector of torques has size 1 instead of 6",
                [&] { motion.Update(equation_, velocity_, one, jacobian_); });
  ExpectMessage("ConstrainedMotion: the velocity has size 1 instead of 6",
                [&] { motion.Update(equation_, one, torques_, jacobian_); });
  ExpectMessage("ConstrainedMotion: the rate has size 1 instead of 2",
                [&] { motion.Update(equation_, velocity_, torques_, jacobian_, one); });
  ExpectMessage("the constraints are missing",
                [&] { motion.Update(equation_, velocity_, torques_); });
}

}  // namespace
}  // namespace axode

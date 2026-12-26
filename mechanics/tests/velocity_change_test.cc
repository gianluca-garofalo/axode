#include "mechanics/tests/sample_system.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/velocity_change.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using overdot::MatrixX;
using overdot::Time;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;

constexpr Index kSize = 5;

TEST(VelocityChangeTest, KeepsTheMotion) {
  const EquationOfMotion<3> original = SomeEquation<3>(kSize);
  for (const Index size : {kSize, Index{2}}) {
    const MatrixX<4> t = SomeMatrix(Time<4>(kTime), kSize, size, 5);
    const VectorX<4> w = SomeVelocity<4>(size);
    VelocityChange<3> change(size, kSize);
    change.Update(original, t);
    const EquationOfMotion<3>& equation = change.equation_of_motion();
    ExpectEqualDerivatives(ForcesOf(equation, w),
                           (t.transpose() * ForcesOf(original, VectorX<4>(t * w))).eval(), 1e-10);
    // `Ṁ - 2 C` is still skew-symmetric
    const auto& c = equation.coriolis_matrix;
    ExpectEqualDerivatives(Dt(equation.mass_matrix), overdot::Truncate<2>(c + c.transpose()),
                           1e-11);
  }
}

TEST(VelocityChangeTest, KnowsAsManyDerivativesAsNeeded) {
  const EquationOfMotion<3> original = SomeEquation<3>(kSize);
  const MatrixX<4> t = SomeMatrix(Time<4>(kTime), kSize, 2, 5);
  VelocityChange<3> full(2, kSize);
  full.Update(original, t);
  const EquationOfMotion<3>& expected = full.equation_of_motion();
  VelocityChange plain(2, kSize);
  plain.Update(original, t);
  EXPECT_TRUE(IsNear(plain.equation_of_motion().mass_matrix, Value(expected.mass_matrix), 1e-14));
  EXPECT_TRUE(
      IsNear(plain.equation_of_motion().coriolis_matrix, Value(expected.coriolis_matrix), 1e-14));
  EXPECT_TRUE(
      IsNear(plain.equation_of_motion().gravity_torques, Value(expected.gravity_torques), 1e-14));
  VelocityChange<1> change(2, kSize);
  change.Update(SomeEquation<1>(kSize), overdot::Truncate<2>(t));
  ExpectEqualDerivatives(change.equation_of_motion().mass_matrix, First<1>(expected.mass_matrix));
  ExpectEqualDerivatives(change.equation_of_motion().coriolis_matrix,
                         First<1>(expected.coriolis_matrix));
}

TEST(VelocityChangeTest, ConstantTransformations) {
  const EquationOfMotion original = SomeEquation<0>(kSize);
  const MatrixXd t = SomeMatrix(0.0, kSize, 2, 5);
  VelocityChange change(2, kSize);
  change.Update(original, overdot::Constant(t));
  EXPECT_TRUE(IsNear(change.equation_of_motion().coriolis_matrix,
                     t.transpose() * original.coriolis_matrix * t, 1e-13));
}

TEST(VelocityChangeTest, CanBeAppliedToItsOwnResult) {
  const EquationOfMotion original = SomeEquation<0>(kSize);
  const MatrixX<1> t = SomeMatrix(Time<1>(kTime), kSize, kSize, 5);
  VelocityChange first(kSize, kSize);
  VelocityChange second(kSize, kSize);
  first.Update(original, t);
  second.Update(first.equation_of_motion(), t);
  first.Update(first.equation_of_motion(), t);
  EXPECT_EQ(first.equation_of_motion().coriolis_matrix,
            second.equation_of_motion().coriolis_matrix);
}

TEST(VelocityChangeTest, RejectsWrongSizes) {
  VelocityChange change(2, kSize);
  const EquationOfMotion equation = SomeEquation<0>(kSize);
  ExpectMessage("VelocityChange: the transformation has size 2 x 5 instead of 5 x 2", [&] {
    change.Update(equation, overdot::Constant(MatrixXd(MatrixXd::Zero(2, kSize))));
  });
  ExpectMessage("the mass matrix has size 2 x 2 instead of 5 x 5", [&] {
    change.Update(SomeEquation<0>(2), overdot::Constant(MatrixXd(MatrixXd::Zero(kSize, 2))));
  });
}

}  // namespace
}  // namespace axode

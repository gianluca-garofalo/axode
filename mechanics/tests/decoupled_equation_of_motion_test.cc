#include "mechanics/tests/sample_system.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/mechanics/decoupled_equation_of_motion.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/velocity_change.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::VectorXd;
using overdot::MatrixX;
using overdot::Time;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;

constexpr Index kSize = 9;
constexpr Index kBase = 6;

TEST(DecoupledEquationOfMotionTest, IsAChangeOfVelocity) {
  const EquationOfMotion<3> original = SomeEquation<3>(kSize);
  DecoupledEquationOfMotion<3> decoupled(kSize);
  decoupled.Update(original);
  MatrixX<4> t = MatrixX<4>::Identity(kSize, kSize);
  t.topRightCorner(kBase, kSize - kBase) = -decoupled.connection();
  VelocityChange<3> change(kSize, kSize);
  change.Update(original, t);
  const EquationOfMotion<3>& equation = decoupled.equation_of_motion();
  const EquationOfMotion<3>& expected = change.equation_of_motion();
  ExpectEqualDerivatives(equation.mass_matrix, expected.mass_matrix, 1e-10);
  ExpectEqualDerivatives(equation.coriolis_matrix, expected.coriolis_matrix, 1e-10);
  ExpectEqualDerivatives(equation.gravity_torques, expected.gravity_torques, 1e-10);
  // Not only up to rounding
  EXPECT_EQ(equation.mass_matrix.topRightCorner(kBase, kSize - kBase),
            MatrixX<3>::Zero(kBase, kSize - kBase));
}

TEST(DecoupledEquationOfMotionTest, KnowsAsManyDerivativesAsNeeded) {
  DecoupledEquationOfMotion<3> expected(kSize);
  expected.Update(SomeEquation<3>(kSize));
  DecoupledEquationOfMotion decoupled(kSize);
  decoupled.Update(SomeEquation<0>(kSize));
  EXPECT_TRUE(IsNear(decoupled.equation_of_motion().coriolis_matrix,
                     Value(expected.equation_of_motion().coriolis_matrix), 1e-12));
  ExpectEqualDerivatives(decoupled.connection(), First<1>(expected.connection()), 1e-12);
}

TEST(DecoupledEquationOfMotionTest, DecoupledVelocityCarriesTheWholeMomentum) {
  const EquationOfMotion<3> original = SomeEquation<3>(kSize);
  DecoupledEquationOfMotion<3> decoupled(kSize);
  decoupled.Update(original);
  const VectorX<3> v = SomeVelocity<3>(kSize);
  VectorX<3> w(kSize);
  decoupled.DecoupleVelocity(v, w);
  const auto locked_inertia = original.mass_matrix.topLeftCorner(kBase, kBase);
  ExpectEqualDerivatives((locked_inertia * w.head(kBase)).eval(),
                         (original.mass_matrix.topRows(kBase) * v).eval(), 1e-11);
  ExpectEqualDerivatives(w.tail(kSize - kBase).eval(), v.tail(kSize - kBase).eval());
}

TEST(DecoupledEquationOfMotionTest, DecoupledJacobianBelongsToTheDecoupledVelocity) {
  DecoupledEquationOfMotion<2> decoupled(kSize);
  decoupled.Update(SomeEquation<2>(kSize));
  VectorX<2> v = SomeVelocity<2>(kSize);
  MatrixX<3> j = SomeMatrix(Time<3>(kTime), 2, kSize, 6);
  const VectorX<2> expected = j * v;
  decoupled.DecoupleVelocity(v, v);  // in place
  decoupled.DecoupleJacobian(j, j);
  ExpectEqualDerivatives((j * v).eval(), expected, 1e-11);
}

TEST(DecoupledEquationOfMotionTest, PlainVelocities) {
  DecoupledEquationOfMotion decoupled(kSize);
  decoupled.Update(SomeEquation<0>(kSize));
  VectorXd plain(kSize);
  decoupled.DecoupleVelocity(SomeVelocity<0>(kSize), plain);
  const VectorXd rest = SomeVelocity<0>(kSize).tail(3);
  EXPECT_TRUE(IsNear(plain.head(kBase),
                     SomeVelocity<0>(kSize).head(kBase) + Value(decoupled.connection()) * rest,
                     1e-14));
}

TEST(DecoupledEquationOfMotionTest, OneOfTheBlocksCanBeEmpty) {
  const EquationOfMotion<1> original = SomeEquation<1>(kSize);
  const VectorX<1> v = SomeVelocity<1>(kSize);
  for (const Index size : {Index{0}, kSize}) {
    DecoupledEquationOfMotion<1> decoupled(kSize, size);
    decoupled.Update(original);
    const EquationOfMotion<1>& equation = decoupled.equation_of_motion();
    EXPECT_EQ(equation.mass_matrix, original.mass_matrix);
    EXPECT_EQ(equation.coriolis_matrix, original.coriolis_matrix);
    EXPECT_EQ(equation.gravity_torques, original.gravity_torques);
    VectorX<1> w(kSize);
    decoupled.DecoupleVelocity(v, w);
    EXPECT_EQ(w, v);
  }
}

TEST(DecoupledEquationOfMotionTest, RejectsWrongSizes) {
  ExpectMessage("fewer velocities than to be decoupled",
                [] { (void)DecoupledEquationOfMotion(kSize, kSize + 1); });
  DecoupledEquationOfMotion decoupled(kSize);
  ExpectMessage("the mass matrix has size 6 x 6 instead of 9 x 9",
                [&] { decoupled.Update(SomeEquation<0>(kBase)); });
  VectorXd w(kSize);
  ExpectMessage("DecoupleVelocity: the velocity has size 6 instead of 9",
                [&] { decoupled.DecoupleVelocity(SomeVelocity<0>(kBase), w); });
  MatrixX<1> j = MatrixX<1>::Zero(2, kBase);
  ExpectMessage("DecoupleJacobian: the Jacobian has size 2 x 6 instead of 2 x 9",
                [&] { decoupled.DecoupleJacobian(j, j); });
}

}  // namespace
}  // namespace axode

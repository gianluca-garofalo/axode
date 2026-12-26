#include "test_support/expect_derivatives.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/potential.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using internal::WithOrder;
using overdot::Time;
using overdot::Truncate;
using overdot::Value;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::IsNear;
using test_support::SomeMassMatrix;
using test_support::SomeMatrix;

constexpr Index kNv = 7;

/// Coordinates `x` of a system with the velocity `v`, and their Jacobian: `ẋ = J v`.
template <int kOrder>
struct Coordinates {
  VectorX<kOrder> x;
  overdot::MatrixX<kOrder> jacobian;
  VectorX<kOrder> velocity;
};

template <int kOrder>
Coordinates<kOrder> SomeCoordinates(Index size) {
  const auto time = Time<kOrder>(0.2);
  Coordinates<kOrder> c{{}, SomeMatrix(time, size, kNv, 1), SomeMatrix(time, kNv, 1, 2)};
  const auto rate = Truncate<kOrder - 1>((c.jacobian * c.velocity).eval());
  c.x = overdot::FromRate(SomeMatrix(0.0, size, 1, 3), rate);
  return c;
}

template <int kOrder>
void ExpectGradient(const Potential<kOrder>& potential, const VectorX<kOrder>& velocity) {
  ExpectEqualDerivatives(Truncate<kOrder - 1>(potential.gradient().dot(velocity)),
                         Dt(potential.value()), 1e-11);
}

TEST(PotentialTest, GradientDeterminesTheRateOfChange) {
  const auto c = SomeCoordinates<4>(4);
  const MatrixXd stiffness = SomeMassMatrix(0.0, 4);
  const SoftWall wall{.strength = 20.0, .sharpness = 3.0};
  Potential<4> spring(kNv);
  AddSpring(c.x, c.jacobian, stiffness, spring);
  EXPECT_NEAR(Value(spring.value()), 0.5 * Value(c.x).dot(stiffness * Value(c.x)), 1e-12);
  ExpectGradient(spring, c.velocity);

  Potential<4> walls(kNv);
  AddWall(c.x, c.jacobian, wall, walls);
  ExpectGradient(walls, c.velocity);

  Potential<4> sum(kNv);
  AddSpring(c.x, c.jacobian, stiffness, sum);
  AddWall(c.x, c.jacobian, wall, sum);
  ExpectEqualDerivatives(sum.value(), spring.value() + walls.value(), 1e-13);
  ExpectGradient(sum, c.velocity);
  walls.Add(spring.value(), spring.gradient());
  ExpectEqualDerivatives(walls.gradient(), sum.gradient(), 1e-13);

  sum.Clear();
  EXPECT_EQ(sum.value(), 0.0);
  EXPECT_EQ(Value(sum.gradient()), VectorXd::Zero(kNv));
}

// Every order is the beginning of the highest one
template <int kOrder>
void ExpectFirstDerivatives() {
  const auto c = SomeCoordinates<4>(3);
  const MatrixXd stiffness = SomeMassMatrix(0.0, 3);
  const SoftWall wall{.strength = 20.0, .sharpness = 3.0};
  Potential<4> exact(kNv);
  AddSpring(c.x, c.jacobian, stiffness, exact);
  AddWall(c.x, c.jacobian, wall, exact);
  Potential<kOrder> potential(kNv);
  AddSpring(c.x, c.jacobian, stiffness, potential);
  AddWall(c.x, c.jacobian, wall, potential);
  ExpectEqualDerivatives(potential.gradient(), WithOrder<kOrder>(exact.gradient()));
  if constexpr (kOrder == 0) {
    EXPECT_NEAR(potential.value(), Value(exact.value()), 1e-11);
  } else {
    ExpectEqualDerivatives(potential.value(), Truncate<kOrder>(exact.value()));
  }
}

TEST(PotentialTest, KnowsAsManyDerivativesAsNeeded) {
  ExpectFirstDerivatives<0>();
  ExpectFirstDerivatives<1>();
  ExpectFirstDerivatives<2>();
  ExpectFirstDerivatives<3>();
}

TEST(PotentialTest, AcceptsFormulas) {
  const MatrixXd jacobian = SomeMatrix(0.0, 3, kNv, 1);
  const VectorXd q = SomeMatrix(0.0, kNv, 1, 2);
  const VectorXd gains = VectorXd::LinSpaced(3, 1.0, 5.0);
  const VectorXd x = jacobian * q;
  Potential potential(kNv);
  AddSpring(jacobian * q, jacobian, gains.asDiagonal(), potential);
  EXPECT_NEAR(potential.value(), 0.5 * x.dot(gains.cwiseProduct(x)), 1e-13);
  EXPECT_TRUE(IsNear(potential.gradient(), jacobian.transpose() * gains.cwiseProduct(x), 1e-13));

  Potential other(kNv);
  AddSpring(x, jacobian.topRows<3>(), MatrixXd(gains.asDiagonal()), other);
  EXPECT_NEAR(other.value(), potential.value(), 1e-13);
  EXPECT_TRUE(IsNear(other.gradient(), potential.gradient(), 1e-13));
}

TEST(AddWallTest, PushesOnlyFromOneSide) {
  const auto wall_at = [](double x) {
    Potential wall(1);
    AddWall(VectorXd::Constant(1, x), MatrixXd::Identity(1, 1),
            {.strength = 10.0, .sharpness = 50.0}, wall);
    return wall;
  };
  const auto force_at = [&](double x) { return -wall_at(x).gradient()[0]; };
  EXPECT_NEAR(force_at(1.0), 0.0, 1e-12);
  EXPECT_NEAR(force_at(0.0), 5.0, 1e-12);
  EXPECT_NEAR(force_at(-1.0), 10.0, 1e-12);
  EXPECT_NEAR(force_at(-1e3), 10.0, 1e-12);  // no overflow
  EXPECT_NEAR(wall_at(-2.0).value(), 20.0, 1e-12);
}

TEST(PotentialTest, RejectsWrongArguments) {
  const VectorXd x = VectorXd::Zero(3);
  const MatrixXd jacobian = MatrixXd::Zero(3, kNv);
  const MatrixXd identity = MatrixXd::Identity(3, 3);
  const MatrixXd triangle = MatrixXd::Ones(3, 3).triangularView<Eigen::Upper>();
  const VectorXd nan = VectorXd::Constant(3, std::numeric_limits<double>::quiet_NaN());
  Potential potential(kNv);
  EXPECT_NO_THROW(AddSpring(x, jacobian, identity, potential));
  EXPECT_THROW(AddSpring(x, jacobian, triangle, potential), std::invalid_argument);
  EXPECT_THROW(AddSpring(x, jacobian, nan.asDiagonal(), potential), std::invalid_argument);
  EXPECT_THROW(AddSpring(x, jacobian, MatrixXd::Identity(4, 4), potential), std::invalid_argument);
  EXPECT_THROW(AddSpring(x, jacobian.topRows(2), identity, potential), std::invalid_argument);
  EXPECT_THROW(AddSpring(x, jacobian.leftCols(6), identity, potential), std::invalid_argument);
  const SoftWall wall{.strength = 1.0, .sharpness = 1.0};
  EXPECT_NO_THROW(AddWall(x, jacobian, wall, potential));
  EXPECT_THROW(AddWall(x, jacobian.topRows(2), wall, potential), std::invalid_argument);
  EXPECT_THROW(AddWall(x, jacobian.leftCols(6), wall, potential), std::invalid_argument);
  EXPECT_THROW(AddWall(x, jacobian, {.strength = -1.0, .sharpness = 1.0}, potential),
               std::invalid_argument);
  EXPECT_THROW(AddWall(x, jacobian, {.strength = 1.0}, potential), std::invalid_argument);
  EXPECT_THROW(potential.Add(1.0, VectorXd::Zero(6)), std::invalid_argument);
  EXPECT_EQ(potential.gradient(), VectorXd::Zero(kNv));
}

}  // namespace
}  // namespace axode

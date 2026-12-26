#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/elastic_joints.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/types.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace axode {
namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using internal::WithOrder;
using overdot::Number;
using overdot::Time;
using overdot::Truncate;
using overdot::Value;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMassMatrix;
using test_support::SomeMatrix;

constexpr Eigen::Index kSize = 3;
constexpr double kWeight = 5.0;

TransmissionParameters SomeParameters() {
  return {.stiffness = 20.0 * SomeMassMatrix(0.0, kSize, 1),
          .damping = SomeMassMatrix(0.0, kSize, 2),
          .motor_inertia = SomeMassMatrix(0.0, kSize, 3)};
}
ElasticTransmission TransmissionWithoutDamping() {
  return ElasticTransmission(
      {.stiffness = SomeParameters().stiffness, .motor_inertia = SomeParameters().motor_inertia});
}

// The gravity of three pendulums. Their mass matrix may be any constant one.
template <typename T>
auto Gravity(const Eigen::VectorX<T>& q) {
  return (kWeight * q.array().sin()).matrix().eval();
}
template <typename T>
T GravityEnergy(const Eigen::VectorX<T>& q) {
  return -kWeight * q.array().cos().sum();
}

VectorXd RestOf(const ElasticTransmission& transmission, const VectorXd& motor_positions) {
  VectorXd rest(kSize);
  Check(transmission.JointPositionsAtRest(motor_positions, Gravity<double>, rest));
  return rest;
}

template <int kOrder>
void ExpectSpringTorques() {
  const ElasticTransmission transmission(SomeParameters());
  const VectorX<4> q = SomeMatrix(Time<4>(0.0), kSize, 1, 4);
  const VectorX<4> r = SomeMatrix(Time<4>(0.0), kSize, 1, 5);
  VectorWith<kOrder> torques(kSize);
  transmission.SpringTorques(q, r, torques);
  const VectorX<3> expected = overdot::Constant(transmission.parameters().stiffness) * (r - q) +
                              overdot::Constant(transmission.parameters().damping) * Dt(r - q);
  ExpectEqualDerivatives(torques, VectorWith<kOrder>(WithOrder<kOrder>(expected)), 1e-13);
}

TEST(ElasticTransmissionTest, TheTorquesFollowFromTheDeflectionAndItsRate) {
  ExpectSpringTorques<0>();
  ExpectSpringTorques<1>();
  ExpectSpringTorques<2>();
  ExpectSpringTorques<3>();
}

TEST(ElasticTransmissionTest, SpringsWithoutDampersOnlyNeedPositions) {
  const VectorXd q = SomeMatrix(0.0, kSize, 1, 4);
  const VectorXd r = SomeMatrix(0.0, kSize, 1, 5);
  VectorXd torques(kSize);
  const ElasticTransmission transmission = TransmissionWithoutDamping();
  transmission.SpringTorques(q, r, torques);
  EXPECT_TRUE(IsNear(torques, transmission.parameters().stiffness * (r - q), 1e-13));
  const ElasticTransmission with_dampers(SomeParameters());
  with_dampers.SpringTorques(overdot::Constant(q), overdot::Constant(r), torques);  // at rest
  EXPECT_TRUE(IsNear(torques, with_dampers.parameters().stiffness * (r - q), 1e-13));
  ExpectMessage("the positions have to know one time derivative more",
                [&] { with_dampers.SpringTorques(q, r, torques); });
  ExpectMessage("the positions have to know one time derivative more", [&] {
    with_dampers.SpringTorques(overdot::ValueOnly(q), overdot::ValueOnly(r), torques);
  });
}

TEST(ElasticTransmissionTest, KnowsTheEnergyOfTheSprings) {
  const ElasticTransmission transmission(SomeParameters());
  const VectorXd q = SomeMatrix(0.0, kSize, 1, 4);
  const VectorXd r = SomeMatrix(0.0, kSize, 1, 5);
  const double energy = 0.5 * (r - q).dot(transmission.parameters().stiffness * (r - q));
  EXPECT_NEAR(transmission.SpringEnergy(q, r), energy, 1e-12);
  EXPECT_NEAR(transmission.SpringEnergy(overdot::Constant(q), r), energy, 1e-12);
}

// The formulas in the documentation of the file
TEST(ElasticTransmissionTest, ADesiredMotionDeterminesTheMotionOfTheMotors) {
  const ElasticTransmission transmission = TransmissionWithoutDamping();
  EXPECT_EQ(transmission.parameters().damping, MatrixXd::Zero(kSize, kSize));
  const VectorX<5> q = SomeMatrix(Time<5>(0.0), kSize, 1, 4);
  const auto mass = overdot::Constant(SomeMassMatrix(0.0, kSize, 6));
  const VectorX<3> joint_torques = mass * overdot::Dt<2>(q) + Gravity<Number<5>>(q);
  VectorX<3> r(kSize);
  transmission.MotorPositions(q, joint_torques, r);
  VectorX<2> spring_torques(kSize);
  transmission.SpringTorques(q, r, spring_torques);
  ExpectEqualDerivatives(spring_torques, overdot::Truncate<2>(joint_torques), 1e-12);

  VectorX<1> u(kSize);
  transmission.MotorTorques(r, joint_torques, u);
  const auto inertia = overdot::Constant(transmission.parameters().motor_inertia);
  ExpectEqualDerivatives(u, VectorX<1>(inertia * overdot::Dt<2>(r) + Truncate<1>(joint_torques)),
                         1e-12);
  VectorXd values(kSize);
  transmission.MotorTorques(r, joint_torques, values);
  EXPECT_TRUE(IsNear(values, Value(u), 1e-13));
}

TEST(ElasticTransmissionTest, PositionsAtRestBelongTogether) {
  const ElasticTransmission transmission(SomeParameters());
  const VectorXd q = SomeMatrix(0.0, kSize, 1, 4);
  VectorXd r(kSize);
  transmission.MotorPositions(q, Gravity(q), r);
  VectorXd torques(kSize);
  transmission.SpringTorques(overdot::Constant(q), overdot::Constant(r), torques);
  EXPECT_TRUE(IsNear(torques, Gravity(q), 1e-13));
  EXPECT_TRUE(IsNear(RestOf(transmission, r), q, 1e-12));
}

TEST(ElasticTransmissionTest, SoftSpringsCannotHoldTheJoints) {
  TransmissionParameters parameters = SomeParameters();
  parameters.stiffness *= 0.01;
  const ElasticTransmission transmission(parameters);
  VectorXd rest(kSize);
  const VectorXd upright = VectorXd::Constant(kSize, 3.0);
  EXPECT_FALSE(transmission.JointPositionsAtRest(upright, Gravity<double>, rest).ok());
  const VectorXd nan = std::numeric_limits<double>::quiet_NaN() * upright;
  EXPECT_FALSE(transmission.JointPositionsAtRest(nan, Gravity<double>, rest).ok());
}

// The derivative of the function in the documentation is exact, with the accelerations that follow
// from the equations of motion of joints and motors
TEST(ControlElasticEnergyTest, OnlyTheDampingOfTheMotorsChangesTheLyapunovFunction) {
  const ElasticTransmission transmission = TransmissionWithoutDamping();
  const MatrixXd& k = transmission.parameters().stiffness;
  const MatrixXd& b = transmission.parameters().motor_inertia;
  const MatrixXd mass = SomeMassMatrix(0.0, kSize, 6);
  const ElasticEnergyGains gains{.stiffness = SomeMassMatrix(0.0, kSize, 7),
                                 .damping = SomeMassMatrix(0.0, kSize, 8),
                                 .energy = 0.2};
  constexpr double kDesiredEnergy = 1.5;
  const VectorXd q = SomeMatrix(0.0, kSize, 1, 9);
  const VectorXd dq = SomeMatrix(0.0, kSize, 1, 10);
  const VectorXd r = q + 0.2 * SomeMatrix(0.0, kSize, 1, 11);
  const VectorXd dr = SomeMatrix(0.0, kSize, 1, 12);
  const VectorXd desired_r = VectorXd::Zero(kSize);

  // The energy is minimal at rest, so it does not matter to first order that this position moves
  const auto rest = overdot::Constant(RestOf(transmission, r));
  const auto potential_energy = [&](const VectorX<1>& joints, const VectorX<1>& motors) {
    const VectorX<1> deflection = motors - joints;
    return 0.5 * deflection.dot(overdot::Constant(k) * deflection) + GravityEnergy(joints);
  };
  const auto energy_error_for = [&](const VectorXd& ddq) {
    const auto joints = overdot::WithDerivatives(q, dq);
    const auto motors = overdot::WithDerivatives(r, dr);
    const auto velocity = overdot::WithDerivatives(dq, ddq);
    return Number<1>(0.5 * velocity.dot(overdot::Constant(mass) * velocity) +
                     potential_energy(joints, motors) -
                     potential_energy(rest.cast<Number<1>>(), motors) - kDesiredEnergy);
  };

  const VectorXd spring_torques = k * (r - q);
  const VectorXd ddq = mass.llt().solve(spring_torques - Gravity(q));
  const Number<1> energy_error = energy_error_for(ddq);
  VectorXd motor_torques(kSize);
  ControlElasticEnergy(spring_torques, Value(energy_error), Gravity(Value(rest)), r - desired_r, dr,
                       gains, motor_torques);
  const VectorXd ddr = b.llt().solve(motor_torques - spring_torques);

  const auto motor_error = overdot::WithDerivatives(VectorXd(r - desired_r), dr);
  const auto motor_velocity = overdot::WithDerivatives(dr, ddr);
  const Number<1> lyapunov_function =
      0.5 * (gains.energy * energy_error * energy_error +
             motor_error.dot(overdot::Constant(gains.stiffness) * motor_error) +
             motor_velocity.dot(overdot::Constant(b) * motor_velocity));
  EXPECT_GT(std::abs(Value(energy_error)), 0.1);
  EXPECT_NEAR(overdot::Derivative<1>(lyapunov_function), -dr.dot(gains.damping * dr), 1e-12);
}

TEST(ElasticTransmissionTest, RejectsWrongProperties) {
  const TransmissionParameters valid = SomeParameters();
  const auto expect_message = [](const char* message, const TransmissionParameters& parameters) {
    ExpectMessage(message, [&] { (void)ElasticTransmission(parameters); });
  };
  const MatrixXd smaller = MatrixXd::Identity(kSize - 1, kSize - 1);
  const MatrixXd triangle = valid.stiffness.triangularView<Eigen::Upper>();
  TransmissionParameters wrong = valid;
  wrong.stiffness = triangle;
  expect_message("the stiffness is not symmetric", wrong);
  wrong = valid;
  wrong.damping = smaller;
  expect_message("the damping has size 2 x 2", wrong);
  wrong.damping = triangle;
  expect_message("is not symmetric", wrong);
  wrong = valid;
  wrong.motor_inertia = smaller;
  expect_message("the inertia of the motors has size 2 x 2", wrong);
  expect_message("the inertia of the motors has size 0 x 0", {.stiffness = valid.stiffness});
  wrong = valid;
  for (int i = 0; i < 100; ++i) {
    const MatrixXd root = SomeMatrix(0.0, kSize - 1, kSize, i);
    wrong.stiffness = root.transpose() * root;
    expect_message("the stiffness is not symmetric and positive definite", wrong);
  }
}

TEST(ElasticJointsTest, RejectWrongArguments) {
  const ElasticTransmission transmission(SomeParameters());
  const VectorXd q = VectorXd::Zero(kSize);
  const VectorXd shorter = VectorXd::Zero(kSize - 1);
  const auto moving = [](const VectorXd& x) { return overdot::WithDerivatives(x, x, x); };
  VectorXd result(kSize);
  VectorXd wrong_result(kSize - 1);
  EXPECT_THROW(transmission.SpringTorques(moving(q), moving(shorter), result),
               std::invalid_argument);
  EXPECT_THROW(transmission.SpringTorques(moving(shorter), moving(q), result),
               std::invalid_argument);
  EXPECT_THROW(transmission.SpringTorques(moving(q), moving(q), wrong_result),
               std::invalid_argument);
  EXPECT_THROW((void)transmission.SpringEnergy(q, shorter), std::invalid_argument);
  EXPECT_THROW((void)transmission.SpringEnergy(shorter, q), std::invalid_argument);
  EXPECT_THROW(transmission.MotorPositions(q, shorter, result), std::invalid_argument);
  EXPECT_THROW(transmission.MotorPositions(shorter, q, result), std::invalid_argument);
  EXPECT_THROW(transmission.MotorPositions(q, q, wrong_result), std::invalid_argument);
  EXPECT_THROW(transmission.MotorTorques(moving(q), shorter, result), std::invalid_argument);
  EXPECT_THROW(transmission.MotorTorques(moving(shorter), q, result), std::invalid_argument);
  EXPECT_THROW(transmission.MotorTorques(moving(q), q, wrong_result), std::invalid_argument);
  const auto rest_with = [&](const VectorXd& r, const auto& gravity, VectorXd& rest) {
    (void)transmission.JointPositionsAtRest(r, gravity, rest);
  };
  const auto short_gravity = [](const VectorXd& x) { return x.head(1).eval(); };
  EXPECT_THROW(rest_with(q, short_gravity, result), std::invalid_argument);
  EXPECT_THROW(rest_with(shorter, Gravity<double>, result), std::invalid_argument);
  EXPECT_THROW(rest_with(q, Gravity<double>, wrong_result), std::invalid_argument);
  EXPECT_THROW(rest_with(result, Gravity<double>, result), std::invalid_argument);
  const MatrixXd k = MatrixXd::Identity(kSize, kSize);
  EXPECT_THROW(ControlElasticEnergy(q, 1.0, shorter, q, q, {k, k, 1.0}, result),
               std::invalid_argument);
  EXPECT_THROW(ControlElasticEnergy(q, 1.0, q, q, q, {k, k.topRows(2), 1.0}, result),
               std::invalid_argument);
  EXPECT_THROW(ControlElasticEnergy(q, 1.0, q, q, q, {k, k, 1.0}, wrong_result),
               std::invalid_argument);
}

// The first entry of the result would replace one that the second needs, which gave wrong torques
TEST(ElasticJointsTest, TheResultCannotReplaceAnArgument) {
  const ElasticTransmission transmission = TransmissionWithoutDamping();
  const VectorXd x = VectorXd::Zero(kSize);
  VectorXd same = x;
  EXPECT_THROW(transmission.SpringTorques(same, x, same), std::invalid_argument);
  EXPECT_THROW(transmission.SpringTorques(x, same, same), std::invalid_argument);
  EXPECT_THROW(transmission.MotorPositions(x, same, same), std::invalid_argument);
  const MatrixXd k = MatrixXd::Identity(kSize, kSize);
  EXPECT_THROW(ControlElasticEnergy(x, 1.0, x, same, x, {k, k, 1.0}, same), std::invalid_argument);
  EXPECT_THROW(ControlElasticEnergy(x, 1.0, x, x, same, {k, k, 1.0}, same), std::invalid_argument);
}

}  // namespace
}  // namespace axode

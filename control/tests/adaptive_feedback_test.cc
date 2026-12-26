#include "control/tests/expect_consistent.h"
#include "test_support/expect_derivatives.h"
#include "test_support/samples.h"

#include <axode/control/adaptive_feedback.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/order.h>
#include <overdot/views.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace axode {
namespace {

using Eigen::Vector2d;
using Eigen::VectorXd;
using overdot::Time;
using overdot::Value;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::SomeMatrix;

AdaptiveFeedbackGains SomeGains(Eigen::Index size) {
  return {.linear = VectorXd::Constant(size, 10.0),
          .saturation = VectorXd::Constant(size, 2.0),
          .growth = VectorXd::Constant(size, 3.0),
          .shrinkage = VectorXd::Constant(size, 9.0),
          .min_deviation = 0.01};
}

AdaptiveFeedback<> FeedbackFor(double error, double deviation) {
  AdaptiveFeedback<> feedback(1);
  feedback.Update(SomeGains(1), VectorXd::Constant(1, error), VectorXd::Constant(1, deviation));
  return feedback;
}
double ValueFor(double error, double deviation) { return FeedbackFor(error, deviation).value()[0]; }
double RateFor(double error, double deviation) {
  return FeedbackFor(error, deviation).deviation_rate()[0];
}

TEST(AdaptiveFeedbackTest, IsLinearInsideAndLimitedOutside) {
  EXPECT_NEAR(ValueFor(1e-3, 0.5), 1e-2, 1e-6);
  EXPECT_NEAR(ValueFor(30.0, 0.5), 2.0, 1e-12);
  EXPECT_NEAR(ValueFor(-30.0, 0.5), -2.0, 1e-12);
  // The weight of the linear part if the error is as large as the deviation
  const double weight = std::exp(-0.5);
  EXPECT_NEAR(ValueFor(0.5, 0.5), weight * 5.0 + (1.0 - weight) * 2.0 * std::tanh(0.5), 1e-3);
}

TEST(AdaptiveFeedbackTest, TheRangeFollowsTheError) {
  EXPECT_NEAR(RateFor(5.0, 0.1), 0.3, 1e-6);   // grows
  EXPECT_NEAR(RateFor(0.0, 0.1), -0.6, 1e-6);  // shrinks
  EXPECT_GT(RateFor(1.0, 0.0), 0.0);           // starts from zero
}

TEST(AdaptiveFeedbackTest, TheRangeMayVanish) {
  AdaptiveFeedbackGains gains = SomeGains(2);
  gains.min_deviation = gains.excitation = 0.0;
  // An error that is about to grow, and one that is outside of any range
  const VectorX<2> error =
      overdot::WithDerivatives(Vector2d(0.0, 1.0), Vector2d(1.0, 1.0), Vector2d(1.0, 1.0));
  AdaptiveFeedback<2> feedback(2);
  for (const double deviation : {1e-150, 1e-200, 0.0}) {
    feedback.Update(gains, error, VectorXd::Constant(2, deviation));
    EXPECT_EQ(Value(feedback.value()), Vector2d(0.0, 2.0 * std::tanh(1.0)));
    EXPECT_EQ(feedback.deviation_rate(), Vector2d(-6.0 * deviation, 3.0 * deviation));
    for (const auto& x : feedback.value()) EXPECT_TRUE(isfinite(x));
  }
}

TEST(AdaptiveFeedbackTest, DerivativesIncludeThoseOfTheDeviation) {
  constexpr double kTime = 0.2;
  constexpr Eigen::Index kSize = 4;
  const AdaptiveFeedbackGains gains = SomeGains(kSize);
  // The deviation at any time from the solution of its differential equation
  const auto feedback_at = [&](const auto& time) {
    constexpr int kOrder = overdot::kOrderOf<decltype(time)>;
    AdaptiveFeedback<> rate(kSize);
    VectorXd deviation = VectorXd::LinSpaced(kSize, 0.3, 1.5);
    constexpr int kSteps = 1000;
    const double step = Value(time) / kSteps;
    for (int i = 0; i < kSteps; ++i) {  // midpoint rule
      rate.Update(gains, SomeMatrix(i * step, kSize, 1), deviation);
      const VectorXd middle = deviation + 0.5 * step * rate.deviation_rate();
      rate.Update(gains, SomeMatrix((i + 0.5) * step, kSize, 1), middle);
      deviation += step * rate.deviation_rate();
    }
    AdaptiveFeedback<kOrder> feedback(kSize);
    feedback.Update(gains, SomeMatrix(time, kSize, 1), deviation);
    return feedback.value();
  };
  ExpectConsistentDerivatives<3>(feedback_at, kTime, 1e-5);
}

TEST(AdaptiveFeedbackTest, IgnoresFurtherDerivatives) {
  constexpr Eigen::Index kSize = 4;
  const VectorX<3> error = SomeMatrix(Time<3>(0.2), kSize, 1);
  const VectorXd deviation = VectorXd::LinSpaced(kSize, 0.3, 1.5);
  AdaptiveFeedback<3> exact(kSize);
  exact.Update(SomeGains(kSize), error, deviation);
  AdaptiveFeedback<1> feedback(kSize);
  feedback.Update(SomeGains(kSize), error, deviation);
  ExpectEqualDerivatives(feedback.value(), overdot::Truncate<1>(exact.value()));
  ExpectEqualDerivatives(feedback.deviation_rate(), exact.deviation_rate());
}

// The cascade in the documentation
TEST(AdaptiveFeedbackTest, ACascadeFollowsAReference) {
  constexpr double kStep = 1e-3;
  const AdaptiveFeedbackGains gains = SomeGains(1);
  AdaptiveFeedback<1> outer(1);
  AdaptiveFeedback<> inner(1);
  VectorXd position = VectorXd::Constant(1, 2.0);
  VectorXd velocity = VectorXd::Zero(1);
  VectorXd sigma = VectorXd::Constant(1, 0.1);
  VectorXd rho = VectorXd::Constant(1, 0.1);
  VectorX<1> v_d(1);
  for (int i = 0; i < 8000; ++i) {
    const VectorX<2> x_d = VectorX<2>::Constant(1, sin(Time<2>(i * kStep)));
    const VectorX<1> x = overdot::WithDerivatives(position, velocity);
    outer.Update(gains, x - x_d, sigma);
    v_d = overdot::views::Dt(x_d) - outer.value();
    inner.Update(gains, overdot::views::Dt(x) - v_d, rho);
    const VectorXd acceleration = overdot::views::Derivative<1>(v_d) - inner.value();
    position += kStep * velocity;
    velocity += kStep * acceleration;
    sigma += kStep * outer.deviation_rate();
    rho += kStep * inner.deviation_rate();
  }
  EXPECT_NEAR(position[0], std::sin(8.0), 1e-3);
}

TEST(AdaptiveFeedbackTest, RejectsWrongArguments) {
  const VectorXd error = VectorXd::Zero(2);
  const VectorXd deviation = VectorXd::Constant(2, 0.1);
  AdaptiveFeedback<> feedback(2);
  AdaptiveFeedbackGains gains = SomeGains(2);
  EXPECT_NO_THROW(feedback.Update(gains, error, deviation));
  EXPECT_NO_THROW(feedback.Update(gains, error, VectorXd::Zero(2)));
  EXPECT_THROW(feedback.Update(gains, error, -deviation), std::invalid_argument);
  EXPECT_THROW(feedback.Update(gains, error, std::numeric_limits<double>::quiet_NaN() * deviation),
               std::invalid_argument);
  EXPECT_THROW(feedback.Update(gains, error, VectorXd::Zero(3)), std::invalid_argument);
  EXPECT_THROW(feedback.Update(gains, VectorXd::Zero(3), deviation), std::invalid_argument);
  EXPECT_THROW(feedback.Update(SomeGains(3), error, deviation), std::invalid_argument);
  gains.min_deviation = -0.1;
  EXPECT_THROW(feedback.Update(gains, error, deviation), std::invalid_argument);
}

}  // namespace
}  // namespace axode

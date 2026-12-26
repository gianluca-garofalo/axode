// A motor drives a pendulum through an elastic gear. Which torque does it need for a given motion
// of the pendulum?
//
// The answer contains the fourth derivative of the motion. With numbers that know their
// derivatives, nobody has to work it out: the equations of motion are enough.
#include <knotwise/interpolate.h>
#include <knotwise/spline.h>
#include <overdot/functions.h>
#include <overdot/number.h>

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>

namespace {

using Eigen::VectorXd;
using overdot::Dt;
using overdot::Number;

constexpr double kInertia = 0.5;       // of the pendulum, in kg m²
constexpr double kMotorInertia = 0.1;  // in kg m²
constexpr double kWeight = 10.0;       // torque that holds the pendulum horizontally, in N m
constexpr double kDuration = 1.0;      // in s

/// The torque of the motor for the given motion of the pendulum.
double MotorTorque(const Number<4>& angle, double stiffness) {
  const Number<2> gear_torque = kInertia * Dt<2>(angle) + kWeight * sin(angle);
  const Number<2> motor_angle = angle + gear_torque / stiffness;
  const Number<0> motor_torque = kMotorInertia * Dt<2>(motor_angle) + gear_torque;
  return Value(motor_torque);
}

/// Applies the torque to a pendulum with a soft gear. Returns the largest deviation from the
/// motion.
double LargestDeviation(const knotwise::Spline& motion, double assumed_stiffness) {
  constexpr double kStiffness = 100.0;  // in N m / rad
  constexpr double kStep = 1e-3;        // in s
  // Angle and velocity of the pendulum, angle and velocity of the motor
  using State = Eigen::Vector4d;
  const auto rate = [&](double t, const State& x) {
    const double torque = MotorTorque(motion(overdot::Time<4>(t))[0], assumed_stiffness);
    const double gear_torque = kStiffness * (x[2] - x[0]);
    return State(x[1], (gear_torque - kWeight * std::sin(x[0])) / kInertia,  //
                 x[3], (torque - gear_torque) / kMotorInertia);
  };
  State x = State::Zero();
  double deviation = 0.0;
  for (int i = 0; i * kStep < kDuration; ++i) {  // method of Runge and Kutta
    const double t = i * kStep;
    const State k1 = rate(t, x);
    const State k2 = rate(t + kStep / 2, x + kStep / 2 * k1);
    const State k3 = rate(t + kStep / 2, x + kStep / 2 * k2);
    const State k4 = rate(t + kStep, x + kStep * k3);
    x += kStep / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
    deviation = std::max(deviation, std::abs(x[0] - motion(t + kStep)[0]));
  }
  return deviation;
}

}  // namespace

int main() {
  // From rest to rest, with four continuous derivatives
  const VectorXd zero = VectorXd::Zero(1);
  const VectorXd goal = VectorXd::Constant(1, std::numbers::pi / 2);
  const knotwise::Spline motion = knotwise::Interpolate(
      9, {{0.0, {zero, zero, zero, zero, zero}}, {kDuration, {goal, zero, zero, zero, zero}}});

  const double elastic = LargestDeviation(motion, 100.0);
  const double rigid = LargestDeviation(motion, 1e9);
  std::printf("The pendulum deviates by at most %.1e degrees.\n", elastic * 180 / std::numbers::pi);
  std::printf("If the torque is computed for a rigid gear, it is %.1f degrees.\n",
              rigid * 180 / std::numbers::pi);
  return elastic < 1e-6 && rigid > 1e-2 ? EXIT_SUCCESS : EXIT_FAILURE;
}

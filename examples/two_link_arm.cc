// The hand of an arm with two joints follows a path, although it starts beside it.
//
// The model of the arm is written by hand: its matrices are formulas of the joint angles `q` and
// their velocities `v`. The control laws need the rate of change of the Jacobian as well. Nobody has
// to derive a formula for it, because `q` knows its derivative here.
#include <axode/control/tracking_control.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/task_dynamics.h>
#include <knotwise/interpolate.h>
#include <knotwise/spline.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

using Eigen::Matrix2d;
using Eigen::Vector2d;
using overdot::Number;
using overdot::Time;
using overdot::Value;

constexpr double kLength1 = 0.4;  // in m
constexpr double kLength2 = 0.3;
constexpr double kMass1 = 2.0;  // in kg, at the end of each link
constexpr double kMass2 = 1.0;
constexpr double kGravity = 9.81;

/// Computes the matrices of the equation of motion.
void Update(const Vector2d& q, const Vector2d& v, axode::EquationOfMotion<>& equation) {
  constexpr double kInertia1 = (kMass1 + kMass2) * kLength1 * kLength1;
  constexpr double kInertia2 = kMass2 * kLength2 * kLength2;
  constexpr double kCoupling = kMass2 * kLength1 * kLength2;
  const double m = kInertia2 + kCoupling * std::cos(q[1]);
  const double h = kCoupling * std::sin(q[1]);
  equation.mass_matrix << kInertia1 + 2.0 * m - kInertia2, m,  //
      m, kInertia2;
  equation.coriolis_matrix << -h * v[1], -h * (v[0] + v[1]),  //
      h * v[0], 0.0;
  const double torque1 = (kMass1 + kMass2) * kGravity * kLength1 * std::cos(q[0]);
  const double torque2 = kMass2 * kGravity * kLength2 * std::cos(q[0] + q[1]);
  equation.gravity_torques << torque1 + torque2, torque2;
}

/// Computes the pose and the Jacobian of the hand. Both know their first time derivative, because
/// the angles do.
void Update(const Eigen::Vector2<Number<1>>& q, axode::MovingFrame<1>& hand) {
  using Vector = Eigen::Vector3<Number<1>>;
  const Number<1> angle = q[0] + q[1];
  const Vector link1 = kLength1 * Vector(cos(q[0]), sin(q[0]), 0.0);
  const Vector link2 = kLength2 * Vector(cos(angle), sin(angle), 0.0);
  const Vector z = Vector::UnitZ();
  hand.pose.linear() = Eigen::AngleAxis<Number<1>>(angle, z).toRotationMatrix();
  hand.pose.translation() = link1 + link2;
  hand.jacobian << z.cross(link1 + link2), z.cross(link2),  //
      z, z;
}

}  // namespace

int main() {
  const Eigen::Matrix<double, 2, 3> points{{0.5, 0.45, 0.2}, {0.0, 0.25, 0.35}};  // one per column
  const knotwise::Spline path = knotwise::InterpolateCubic({0.0, 1.0, 2.0}, points);

  // These objects reserve the memory for a system with two velocities and a task with two rows
  axode::EquationOfMotion equation(2);
  axode::MovingFrame<1> hand(2);
  axode::TrackingTask<1> task(2, 2);
  axode::TaskDynamics dynamics(2, 2);
  axode::PdPlus control(2, 2);

  const Matrix2d stiffness = 400.0 * Matrix2d::Identity();  // in N/m
  const Matrix2d damping = 60.0 * Matrix2d::Identity();     // in N s/m
  constexpr double kStep = 1e-3;                            // in s
  Vector2d q(-0.8, 1.9);
  Vector2d v = Vector2d::Zero();
  double distance = 0.0;
  std::puts("time | distance of the hand from the path");
  for (int i = 0; i <= 2000; ++i) {
    const double t = i * kStep;
    Update(q, v, equation);
    Update(overdot::WithDerivatives(q, v), hand);

    // Control: the hand moves as if a spring and a damper connected it with the path
    const auto desired = path(Time<2>(t));  // position, velocity and acceleration
    task.Clear();
    TrackCoordinates(hand.pose.translation().head<2>(), hand.jacobian.topRows<2>(), desired, task);
    Check(dynamics.Update(equation, task.jacobian()));
    control.Update(dynamics, task, v, stiffness, damping);

    distance = Value(task.error()).norm();
    if (i % 250 == 0) std::printf("%.2f | %.2e m\n", t, distance);

    // Simulation
    const Vector2d forces =
        control.torques() - equation.coriolis_matrix * v - equation.gravity_torques;
    v += kStep * equation.mass_matrix.llt().solve(forces);
    q += kStep * v;
  }
  return distance < 1e-3 ? EXIT_SUCCESS : EXIT_FAILURE;
}

// The goal of an arm changes several times while the arm is moving. Each time, the library Ruckig
// plans a new motion, which begins with the present velocity and acceleration. It is the fastest
// one within the limits of the velocity, the acceleration and the jerk.
//
// The controller receives the position together with its derivatives, so the arm follows the motion
// without delay. The limits of the positions and velocities come from the model of the arm.
#include <axode/control/damping_design.h>
#include <axode/control/tracking_control.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/robot/configuration.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/urdf/urdf.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <ruckig/ruckig.hpp>  // after Eigen, whose vectors it can use

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::Value;
using Vector7 = Eigen::Matrix<double, 7, 1>;
// Ruckig for seven joints
using Planner = ruckig::RuckigThrow<7, ruckig::EigenVector>;  // throws if there is no motion
using PlannerInput = ruckig::InputParameter<7, ruckig::EigenVector>;
using PlannerOutput = ruckig::OutputParameter<7, ruckig::EigenVector>;
using Motion = ruckig::Trajectory<7, ruckig::EigenVector>;

/// Goal of all joints, which becomes known at the given time.
struct Goal {
  double time;        // in s
  Vector7 positions;  // in rad
};

/// Whether no joint leaves its range. A goal within the range is not enough, because a joint that
/// is moving away from its new goal cannot turn back at once. The community version of Ruckig does
/// not check this.
bool StaysWithinRange(const Motion& motion, const axode::Limits& limits) {
  ruckig::EigenVector<ruckig::Bound, 7> extrema;
  motion.get_position_extrema(extrema);
  for (int i = 0; i < 7; ++i) {
    if (extrema[i].min < limits.lower[i] || extrema[i].max > limits.upper[i]) return false;
  }
  return true;
}

/// The largest value in relation to its limit.
double Usage(const VectorXd& values, const VectorXd& limits) {
  return values.cwiseQuotient(limits).lpNorm<Eigen::Infinity>();
}

}  // namespace

int main() {
  const std::vector<Goal> goals = {
      {0.0, Vector7(1.2, 1.0, 0.0, 1.0, 0.0, 0.8, 0.0)},
      {0.5, Vector7(-0.6, 0.4, 0.5, 1.8, -0.5, 0.6, 1.0)},
      {0.8, Vector7(-1.0, 0.7, 0.0, 2.5, 0.0, 0.4, 0.0)},  // joint 4 cannot go there
      {1.1, Vector7(0.5, -0.3, 0.8, 1.4, 1.0, 1.5, -1.0)},
      {1.9, Vector7(0.0, 0.5, 0.0, 1.6, 0.0, 1.0, 0.0)},
  };
  const axode::RobotModel robot = axode::LoadUrdf(ROBOTS "/arm.urdf");
  const axode::Limits& limits = robot.limits();
  axode::Kinematics<1> kinematics(robot);  // with one time derivative
  axode::DynamicMatrices dynamics(robot);
  axode::ConfigurationError<1> deviation(robot);
  axode::TrackingTask<1> task(7, 7);  // one row per joint
  axode::TaskDynamics task_dynamics(7, 7);
  axode::DampingDesign damping(7);
  axode::PdPlus control(7, 7);
  axode::ForwardDynamics forward_dynamics(robot);  // for the simulation
  constexpr double kStep = 1e-3;                   // in s
  VectorXd q = goals.back().positions;
  VectorXd v = VectorXd::Zero(7);

  Planner planner(kStep);
  PlannerOutput output;
  PlannerInput input;  // the velocities and accelerations of the start and the goal are zero
  input.current_position = q;
  input.target_position = q;
  input.max_velocity = limits.velocity;
  input.max_acceleration.setConstant(10.0);  // in rad/s²; a URDF file does not contain this limit
  input.max_jerk.setConstant(100.0);         // in rad/s³

  const MatrixXd stiffness = VectorXd::Constant(7, 100.0).asDiagonal();  // in N m/rad
  std::size_t num_goals = 0;
  int num_refused = 0;
  Vector7 last_acceleration = Vector7::Zero();
  double largest_error = 0.0;  // in rad
  double velocity_usage = 0.0;
  double acceleration_usage = 0.0;
  double jerk_usage = 0.0;
  double torque_usage = 0.0;
  bool is_within_range = true;
  for (int i = 0; i <= 4000; ++i) {
    const double t = i * kStep;
    if (num_goals < goals.size() && t >= goals[num_goals].time) {
      PlannerInput request = input;  // begins with the present position, velocity and acceleration
      request.target_position = goals[num_goals].positions;
      Motion motion;
      planner.calculate(request, motion);
      if (StaysWithinRange(motion, limits)) {
        input = request;
        std::printf("%.1f s: the arm needs %.2f s to its new goal\n", t, motion.get_duration());
      } else {
        ++num_refused;
        std::printf("%.1f s: the new goal is refused, because a joint would leave its range\n", t);
      }
      ++num_goals;
    }
    planner.update(input, output);  // one step along the motion
    output.pass_to_input(input);
    const auto desired =
        overdot::WithDerivatives(output.new_position, output.new_velocity, output.new_acceleration);

    // Control
    kinematics.Update(q, v);
    dynamics.Update(kinematics);
    deviation.Update(kinematics, desired);
    task.Clear();
    TrackJoints(deviation.error(), deviation.reference_velocity(), task);
    task_dynamics.Update(dynamics.equation_of_motion());
    damping.Update(task_dynamics.inertia(), stiffness, 1.0);
    control.Update(task_dynamics, task, v, stiffness, damping.matrix());

    largest_error = std::max(largest_error, Value(task.error()).lpNorm<Eigen::Infinity>());
    const VectorXd jerk = (output.new_acceleration - last_acceleration) / kStep;
    last_acceleration = output.new_acceleration;
    velocity_usage = std::max(velocity_usage, Usage(output.new_velocity, limits.velocity));
    acceleration_usage =
        std::max(acceleration_usage, Usage(output.new_acceleration, input.max_acceleration));
    jerk_usage = std::max(jerk_usage, Usage(jerk, input.max_jerk));
    torque_usage = std::max(torque_usage, Usage(control.torques(), limits.effort));
    is_within_range &= (q.array() >= limits.lower.array()).all();
    is_within_range &= (q.array() <= limits.upper.array()).all();

    // Simulation
    forward_dynamics.Update(kinematics, control.torques());
    const VectorXd& acceleration = forward_dynamics.acceleration();
    robot.Integrate(q, v + 0.5 * kStep * acceleration, kStep, q);
    v += kStep * acceleration;
  }
  const double distance = (q - goals.back().positions).lpNorm<Eigen::Infinity>();
  std::printf("Largest velocity: %.0f %% of its limit, acceleration: %.0f %%, jerk: %.0f %%, ",
              100.0 * velocity_usage, 100.0 * acceleration_usage, 100.0 * jerk_usage);
  std::printf("torque: %.0f %%\n", 100.0 * torque_usage);
  std::printf("Largest distance from the planned motion: %.1e rad, from the last goal: %.1e rad\n",
              largest_error, distance);
  if (!is_within_range) std::puts("A joint left its range");
  const double usage = std::max({velocity_usage, acceleration_usage, jerk_usage, torque_usage});
  const bool is_good = usage < 1.0 + 1e-6 && is_within_range && largest_error < 1e-3 &&
                       distance < 1e-3 && num_refused == 1;
  return is_good ? EXIT_SUCCESS : EXIT_FAILURE;
}

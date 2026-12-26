#include "control/tests/sample_frame.h"
#include "mechanics/tests/sample_system.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/energy_control.h>
#include <axode/control/potential.h>
#include <axode/control/tracking_control.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/internal/as_numbers.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/pose.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>
#include <overdot/null_space.h>
#include <overdot/number.h>
#include <overdot/solve.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::Vector2d;
using Eigen::VectorXd;
using internal::AsNumbers;
using overdot::MatrixX;
using overdot::Number;
using overdot::Time;
using overdot::Truncate;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMassMatrix;
using test_support::SomeMatrix;
using test_support::SomePose;

/// Numbers of velocities and of rows of a task.
struct Sizes {
  Index system;
  Index task;
};
constexpr std::array<Sizes, 6> kSizes{{{2, 1}, {7, 3}, {7, 6}, {12, 6}, {4, 0}, {4, 4}}};
constexpr EnergySettings kSettings{.desired_energy = 3.0, .energy_gain = 0.7, .transfer_gain = 2.5};

/// A system and a task with one time derivative more than the control laws need, which is
/// necessary for the closed loop.
template <int kOrder>
struct Example {
  explicit Example(const Sizes& sizes)
      : equation(SomeEquation<kOrder + 1>(sizes.system)),
        v(SomeVelocity<kOrder + 1>(sizes.system)),
        task(sizes.task, sizes.system),
        dynamics(sizes.task, sizes.system),
        stiffness(10.0 * SomeMassMatrix(0.0, sizes.task, 8)),
        damping(SomeMassMatrix(0.0, sizes.task, 9)),
        passive_torques(SomeMatrix(time, sizes.system, 1, 10)),
        potential(sizes.system) {
    TrackingRows<kOrder + 1> rows = task.Append(sizes.task);
    rows.error = SomeMatrix(time, sizes.task, 1, 6);
    rows.jacobian = SomeMatrix(time, sizes.task, sizes.system, 5);
    potential.Add(1.0 + sin(time), SomeMatrix(time, sizes.system, 1, 7));
    Check(dynamics.Update(equation, task.jacobian()));
  }

  Number<kOrder + 1> time = Time<kOrder + 1>(kTime);
  EquationOfMotion<kOrder + 1> equation;
  VectorX<kOrder + 1> v;
  TrackingTask<kOrder + 1> task;
  TaskDynamics<kOrder> dynamics;
  MatrixXd stiffness;
  MatrixXd damping;
  VectorX<kOrder + 1> passive_torques;
  Potential<kOrder + 1> potential;
};

/// Expects the closed loop
///
///     Λ ẍ + (μ + D + a |ν|²) ẋ + K x = J̄ᵀ τ_ext
///     Zᵀ M Z ν̇ + (C_ν + damping - a |ẋ|²) ν + Zᵀ gradient = Zᵀ τ_ext
///
/// where the external torques are those that force the system to move with `SomeVelocity`.
template <int kOrder>
void ExpectClosedLoop(const Example<kOrder>& example, const VectorX<kOrder>& torques,
                      const Number<kOrder>& damping, const VectorX<kOrder>& gradient) {
  const auto& [m, c, g] = example.equation;
  const VectorX<kOrder> external =
      ForcesOf(example.equation, SomeVelocity<kOrder + 2>(torques.size())) - torques;
  const double transfer = kSettings.transfer_gain;
  const VectorX<kOrder + 1> dx = example.task.jacobian() * example.v;
  const MatrixX<kOrder + 1> z =
      overdot::NullSpaceBasis(MatrixX<kOrder + 1>(example.task.jacobian()));
  const MatrixX<kOrder + 1> free_mass = z.transpose() * m * z;
  const VectorX<kOrder + 1> nu =
      SolvePositiveDefinite(free_mass, (z.transpose() * m * example.v).eval());
  const MatrixX<kOrder> free_coriolis = z.transpose() * (c * z + m * Dt(z));

  const TaskDynamics<kOrder>& dynamics = example.dynamics;
  const VectorX<kOrder> task_forces =
      AsNumbers(dynamics.inertia()) * Dt(dx) + AsNumbers(dynamics.coriolis_matrix()) * dx +
      overdot::Constant(example.damping) * dx + transfer * nu.squaredNorm() * dx +
      overdot::Constant(example.stiffness) * example.task.error();
  ExpectEqualDerivatives(
      task_forces, (AsNumbers(dynamics.jacobian_inverse()).transpose() * external).eval(), 1e-9);
  const VectorX<kOrder> free_forces = free_mass * Dt(nu) + free_coriolis * nu +
                                      (damping - transfer * dx.squaredNorm()) * nu +
                                      z.transpose() * gradient;
  ExpectEqualDerivatives(free_forces, (z.transpose() * external).eval(), 1e-9);
}

template <int kOrder>
void ExpectRegulation(const Sizes& sizes) {
  SCOPED_TRACE(testing::Message() << sizes.task << " x " << sizes.system << ", order " << kOrder);
  const Example<kOrder> e(sizes);
  TaskRegulation<kOrder> regulation(sizes.task, sizes.system);
  EXPECT_EQ(regulation.torques(), VectorWith<kOrder>::Zero(sizes.system));
  regulation.Update(e.dynamics, e.task, e.v, e.stiffness, e.damping, e.passive_torques,
                    kSettings.transfer_gain);
  const VectorX<kOrder> gravity = Truncate<kOrder>(e.equation.gravity_torques);
  const VectorX<kOrder> passive = Truncate<kOrder>(e.passive_torques);
  ExpectClosedLoop<kOrder>(e, AsNumbers(regulation.torques()) + passive, 0.0, gravity - passive);
}

TEST(TaskRegulationTest, LeavesGravityAndPassiveTorquesToTheFreeMotions) {
  for (const Sizes& sizes : kSizes) {
    ExpectRegulation<0>(sizes);
    ExpectRegulation<1>(sizes);
    ExpectRegulation<2>(sizes);
    ExpectRegulation<3>(sizes);
  }
}

TEST(TaskRegulationTest, DoesNotNeedPassiveTorques) {
  const Sizes sizes{7, 3};
  const Example<0> e(sizes);
  TaskRegulation regulation(sizes.task, sizes.system);
  regulation.Update(e.dynamics, e.task, e.v, e.stiffness, e.damping);
  const VectorXd torques = regulation.torques();
  regulation.Update(e.dynamics, e.task, e.v, e.stiffness, e.damping, VectorXd::Zero(7), 0.0);
  EXPECT_TRUE(IsNear(torques, regulation.torques(), 1e-12));
  regulation.Update(e.dynamics, e.task, e.v, e.stiffness, e.damping, 2.5);
  EXPECT_FALSE(IsNear(torques, regulation.torques(), 1e-3));
}

// Without velocities, there is nothing that could influence each other
TEST(TaskRegulationTest, IsPdPlusAtRest) {
  const Sizes sizes{7, 3};
  const Example<0> e(sizes);
  const VectorXd v = VectorXd::Zero(sizes.system);
  TaskRegulation regulation(sizes.task, sizes.system);
  regulation.Update(e.dynamics, e.task, v, e.stiffness, e.damping);
  PdPlus pd_plus(sizes.task, sizes.system);
  pd_plus.Update(e.dynamics, e.task, v, e.stiffness, e.damping, v);
  EXPECT_TRUE(IsNear(regulation.torques(), pd_plus.torques(), 1e-12));
}

template <int kOrder>
void ExpectEnergyControl(const Sizes& sizes) {
  SCOPED_TRACE(testing::Message() << sizes.task << " x " << sizes.system << ", order " << kOrder);
  const Example<kOrder> e(sizes);
  EnergyControl<kOrder> control(sizes.task, sizes.system);
  EXPECT_EQ(control.torques(), VectorWith<kOrder>::Zero(sizes.system));
  control.Update(e.dynamics, e.task, e.v, e.stiffness, e.damping, e.equation, e.potential,
                 kSettings);
  const Number<kOrder> energy =
      Truncate<kOrder>(0.5 * e.v.dot(e.equation.mass_matrix * e.v) + e.potential.value());
  ExpectEqualDerivatives(Number<kOrder>(control.energy()), energy, 1e-12);
  ExpectClosedLoop<kOrder>(e, AsNumbers(control.torques()),
                           kSettings.energy_gain * (energy - kSettings.desired_energy),
                           Truncate<kOrder>(e.potential.gradient()));
}

TEST(EnergyControlTest, MakesTheSystemOscillateInThePotential) {
  for (const Sizes& sizes : kSizes) {
    ExpectEnergyControl<0>(sizes);
    ExpectEnergyControl<1>(sizes);
    ExpectEnergyControl<2>(sizes);
    ExpectEnergyControl<3>(sizes);
  }
}

// A mass slides along a line, on which a spring pulls it to the origin
TEST(EnergyControlTest, LeadsToAPeriodicMotionWithTheDesiredEnergy) {
  constexpr double kMass = 2.0;
  constexpr double kStiffness = 8.0;
  constexpr double kStep = 1e-3;
  EquationOfMotion equation(2);
  equation.mass_matrix = kMass * MatrixXd::Identity(2, 2);
  equation.gravity_torques = Vector2d(0.0, 9.81 * kMass);
  const Eigen::RowVector2d along(0.6, 0.8);
  const Eigen::RowVector2d across(-0.8, 0.6);
  const MatrixXd stiffness = MatrixXd::Constant(1, 1, 200.0);
  const MatrixXd damping = MatrixXd::Constant(1, 1, 40.0);
  TrackingTask<1> task(1, 2);
  TaskDynamics dynamics(1, 2);
  Potential potential(2);
  EnergyControl control(1, 2);
  Vector2d position(0.1, 0.2);
  Vector2d velocity(0.0, 0.0);
  double farthest = 0.0;
  for (int i = 0; i < 10000; ++i) {
    task.Clear();
    TrackingRows<1> rows = task.Append(1);
    rows.error = overdot::Constant(across) * overdot::WithDerivatives(position, velocity);
    rows.jacobian = overdot::Constant(across);
    potential.Clear();
    AddSpring(along * position, along, MatrixXd::Constant(1, 1, kStiffness), potential);
    Check(dynamics.Update(equation, task.jacobian()));
    control.Update(dynamics, task, velocity, stiffness, damping, equation, potential,
                   {.desired_energy = 3.0, .energy_gain = 1.0});
    velocity += kStep / kMass * (control.torques() - equation.gravity_torques);
    position += kStep * velocity;
    if (i > 8000) {
      EXPECT_NEAR(control.energy(), 3.0, 0.02);
      EXPECT_NEAR(across.dot(position), 0.0, 1e-6);
      farthest = std::max(farthest, along.dot(position));
    }
  }
  EXPECT_NEAR(farthest, std::sqrt(2.0 * 3.0 / kStiffness), 2e-3);
}

TEST(EnergyControlTest, TheReferenceOfTheTaskHasToRest) {
  constexpr Index kNv = 7;
  const EquationOfMotion<> equation = SomeEquation<0>(kNv);
  const MovingFrame<1> frame = SomeFrame<1>(kNv, 1);
  const Pose<Number<2>> moving = SomePose(Time<2>(kTime), 6);
  const auto resting = overdot::Constant(SomePose(0.0, 3));
  const VectorXd v = SomeVelocity<0>(kNv);
  const auto regulate = [&](const TrackingTask<1>& task) {
    const Index rows = task.rows();
    const MatrixXd gain = MatrixXd::Identity(rows, rows);
    TaskDynamics dynamics(rows, kNv);
    Check(dynamics.Update(equation, task.jacobian()));
    TaskRegulation(rows, kNv).Update(dynamics, task, v, gain, gain);
  };
  TrackingTask<1> task(6, kNv);
  TrackPose(frame, resting, task);
  EXPECT_NO_THROW(regulate(task));
  task.Clear();
  TrackPoint(frame, resting.translation(), task);
  TrackDirection(frame, Eigen::Vector3d::UnitX(), resting.translation(), task);
  EXPECT_NO_THROW(regulate(task));
  task.Clear();
  TrackOrientation(frame, resting.linear(), task);
  EXPECT_NO_THROW(regulate(task));
  task.Clear();
  TrackPose(frame, moving, task);
  ExpectMessage("the reference of the task moves", [&] { regulate(task); });
}

TEST(EnergyControlTest, RejectsWrongArguments) {
  const Sizes sizes{7, 3};
  const Example<0> e(sizes);
  const VectorXd v = VectorXd::Zero(sizes.system);
  const MatrixXd gain = MatrixXd::Identity(3, 3);
  TaskRegulation regulation(sizes.task, sizes.system);
  EXPECT_NO_THROW(regulation.Update(e.dynamics, e.task, v, gain, gain));
  ExpectMessage("the TaskDynamics have another size",
                [&] { TaskRegulation(4, sizes.system).Update(e.dynamics, e.task, v, gain, gain); });
  ExpectMessage("the TrackingTask has another size",
                [&] { regulation.Update(e.dynamics, TrackingTask<0>(3, 7), v, gain, gain); });
  ExpectMessage("the TaskDynamics belong to another Jacobian", [&] {
    TaskDynamics other(sizes.task, sizes.system);
    Check(other.Update(e.equation, SomeMatrix(Time<1>(kTime), 3, 7, 12)));
    regulation.Update(other, e.task, v, gain, gain);
  });
  ExpectMessage("the velocity",
                [&] { regulation.Update(e.dynamics, e.task, v.head(6), gain, gain); });
  ExpectMessage("the stiffness",
                [&] { regulation.Update(e.dynamics, e.task, v, gain.leftCols(2), gain); });
  ExpectMessage("the damping",
                [&] { regulation.Update(e.dynamics, e.task, v, gain, gain.leftCols(2)); });
  ExpectMessage("the vector of passive torques",
                [&] { regulation.Update(e.dynamics, e.task, v, gain, gain, v.head(6)); });
  ExpectMessage("contains a number that is infinite or NaN", [&] {
    regulation.Update(e.dynamics, e.task, v, std::numeric_limits<double>::quiet_NaN() * gain, gain);
  });
  ExpectMessage("the TaskDynamics are not up to date", [&] {
    regulation.Update(TaskDynamics(sizes.task, sizes.system), e.task, v, gain, gain);
  });

  EnergyControl control(sizes.task, sizes.system);
  const auto update = [&](const EquationOfMotion<>& equation, const Potential<>& potential) {
    control.Update(e.dynamics, e.task, v, gain, gain, equation, potential, kSettings);
  };
  const EquationOfMotion<> equation = SomeEquation<0>(7);
  EXPECT_NO_THROW(update(equation, Potential(7)));
  ExpectMessage("the gradient of the potential", [&] { update(equation, Potential(6)); });
  ExpectMessage("the mass matrix", [&] { update(SomeEquation<0>(6), Potential(7)); });
}

}  // namespace
}  // namespace axode

#include "control/tests/sample_frame.h"
#include "mechanics/tests/sample_system.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/tracking_control.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/mechanics/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/solve.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::MatrixX;
using overdot::Time;
using overdot::Truncate;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMassMatrix;
using test_support::SomeMatrix;

/// Numbers of velocities and of rows of a task.
struct Sizes {
  Index system;
  Index task;
};
constexpr std::array<Sizes, 5> kSizes{{{1, 1}, {7, 1}, {7, 3}, {7, 7}, {12, 6}}};

/// A task that has nothing to do with the system, except for its size. This is enough here, because
/// the closed loop is an identity.
template <int kOrder>
TrackingTask<kOrder> SomeTask(const Sizes& sizes) {
  const auto time = Time<kOrder>(kTime);
  TrackingTask<kOrder> task(sizes.task, sizes.system);
  TrackingRows<kOrder> rows = task.Append(sizes.task);
  rows.error = First<kOrder>(SomeMatrix(time, sizes.task, 1, 5));
  rows.jacobian = First<kOrder>(SomeMatrix(time, sizes.task, sizes.system, 6));
  rows.reference_velocity = First<kOrder>(SomeMatrix(time, sizes.task, 1, 7));
  return task;
}

template <int kOrder, int kMore>
TaskDynamics<kOrder> DynamicsOf(const EquationOfMotion<kMore>& equation,
                                const TrackingTask<kOrder + 1>& task) {
  TaskDynamics<kOrder> dynamics(task.rows(), task.nv());
  Check(dynamics.Update(equation, task));
  return dynamics;
}

MatrixXd Stiffness(Index size) { return 20.0 * SomeMassMatrix(0.0, size, 8); }
MatrixXd Damping(Index size) { return 5.0 * SomeMassMatrix(0.0, size, 9); }
template <int kOrder>
VectorWith<kOrder> Others(Index size) {
  return First<kOrder>(SomeMatrix(Time<kOrder>(kTime), size, 1, 11));
}

auto NoOthers(Index size) { return overdot::Constant(VectorXd(VectorXd::Zero(size))); }

/// What the environment does to the task if the system moves like `SomeVelocity` with these torques
/// of the control law: it contributes the rest of the forces that this motion needs.
template <int kOrder>
VectorX<kOrder> ExternalForce(const TaskDynamics<kOrder>& dynamics,
                              const EquationOfMotion<kOrder>& equation,
                              const VectorX<kOrder>& torques) {
  const VectorX<kOrder + 1> v = SomeVelocity<kOrder + 1>(torques.size());
  return dynamics.jacobian_inverse().transpose() * (ForcesOf(equation, v) - torques);
}

VectorXd Acceleration(const EquationOfMotion<0>& equation, const VectorXd& v,
                      const VectorXd& torques) {
  return equation.mass_matrix.llt().solve(torques - equation.coriolis_matrix * v -
                                          equation.gravity_torques);
}

/// The relative acceleration `ẇ = d/dt (J v - r)` of the task if the torques act on the system.
VectorXd RelativeAcceleration(const EquationOfMotion<0>& equation, const TrackingTask<1>& task,
                              const VectorXd& v, const VectorXd& torques) {
  const VectorX<1> v_with_rate = overdot::WithDerivatives(v, Acceleration(equation, v, torques));
  const VectorX<1> w = task.jacobian() * v_with_rate - task.reference_velocity();
  return overdot::Derivative<1>(w);
}

TEST(PdPlusTest, MakesTheTaskAMassWithASpringAndADamper) {
  for (const Sizes& sizes : kSizes) {
    SCOPED_TRACE(testing::Message() << sizes.task << " x " << sizes.system);
    const EquationOfMotion<2> equation = SomeEquation<2>(sizes.system);
    const TrackingTask<3> task = SomeTask<3>(sizes);
    const VectorX<3> v = SomeVelocity<3>(sizes.system);
    const TaskDynamics<2> dynamics = DynamicsOf<2>(equation, task);
    const MatrixXd k = Stiffness(sizes.task);
    const MatrixXd d = Damping(sizes.task);
    PdPlus<2> control(sizes.task, sizes.system);
    control.Update(dynamics, task, v, k, d, NoOthers(sizes.system));
    const VectorX<3> w = task.jacobian() * v - task.reference_velocity();
    ExpectEqualDerivatives(
        (dynamics.inertia() * Dt(w) + (dynamics.coriolis_matrix() + overdot::Constant(d)) * w +
         overdot::Constant(k) * task.error())
            .eval(),
        ExternalForce(dynamics, equation, control.torques()), 1e-10);
  }
}

TEST(PdPlusTest, GivesTheSystemThisAcceleration) {
  for (const Sizes& sizes : kSizes) {
    SCOPED_TRACE(testing::Message() << sizes.task << " x " << sizes.system);
    const EquationOfMotion<> equation = SomeEquation<0>(sizes.system);
    const TrackingTask<1> task = SomeTask<1>(sizes);
    const VectorXd v = SomeVelocity<0>(sizes.system);
    const TaskDynamics<> dynamics = DynamicsOf<0>(equation, task);
    const MatrixXd k = Stiffness(sizes.task);
    const MatrixXd d = Damping(sizes.task);
    PdPlus control(sizes.task, sizes.system);
    control.Update(dynamics, task, v, k, d, NoOthers(sizes.system));
    const VectorXd w = Value(task.jacobian()) * v - Value(task.reference_velocity());
    const VectorXd acceleration = RelativeAcceleration(equation, task, v, control.torques());
    EXPECT_TRUE(IsNear(dynamics.inertia() * acceleration + (dynamics.coriolis_matrix() + d) * w +
                           k * Value(task.error()),
                       VectorXd::Zero(sizes.task), 1e-9));
  }
}

TEST(FeedbackLinearizationTest, MakesTheTaskALinearSystem) {
  for (const Sizes& sizes : kSizes) {
    SCOPED_TRACE(testing::Message() << sizes.task << " x " << sizes.system);
    const EquationOfMotion<2> equation = SomeEquation<2>(sizes.system);
    const TrackingTask<3> task = SomeTask<3>(sizes);
    const VectorX<3> v = SomeVelocity<3>(sizes.system);
    const TaskDynamics<2> dynamics = DynamicsOf<2>(equation, task);
    const MatrixXd k = Stiffness(sizes.task);
    const MatrixXd d = Damping(sizes.task);
    const MatrixXd inertia = SomeMassMatrix(0.0, sizes.task, 10);
    FeedbackLinearization<2> control(sizes.task, sizes.system);
    control.Update(dynamics, task, v, inertia, k, d, NoOthers(sizes.system));
    const VectorX<3> w = task.jacobian() * v - task.reference_velocity();
    const VectorX<2> external = ExternalForce(dynamics, equation, control.torques());
    ExpectEqualDerivatives(
        (overdot::Constant(inertia) * Dt(w) + overdot::Constant(d) * w +
         overdot::Constant(k) * task.error())
            .eval(),
        (overdot::Constant(inertia) * SolvePositiveDefinite(dynamics.inertia(), external)).eval(),
        1e-8);
  }
}

TEST(FeedbackLinearizationTest, GivesTheSystemThisAcceleration) {
  for (const Sizes& sizes : kSizes) {
    SCOPED_TRACE(testing::Message() << sizes.task << " x " << sizes.system);
    const EquationOfMotion<> equation = SomeEquation<0>(sizes.system);
    const TrackingTask<1> task = SomeTask<1>(sizes);
    const VectorXd v = SomeVelocity<0>(sizes.system);
    const MatrixXd k = Stiffness(sizes.task);
    const MatrixXd d = Damping(sizes.task);
    const MatrixXd inertia = SomeMassMatrix(0.0, sizes.task, 10);
    FeedbackLinearization control(sizes.task, sizes.system);
    control.Update(DynamicsOf<0>(equation, task), task, v, inertia, k, d, NoOthers(sizes.system));
    const VectorXd w = Value(task.jacobian()) * v - Value(task.reference_velocity());
    const VectorXd acceleration = RelativeAcceleration(equation, task, v, control.torques());
    EXPECT_TRUE(IsNear(inertia * acceleration + d * w + k * Value(task.error()),
                       VectorXd::Zero(sizes.task), 1e-9));
  }
}

// How a measured force enters: https://robotics.stackexchange.com/questions/20231
TEST(FeedbackLinearizationTest, CanReactToAMeasuredForceLikeTheDesiredInertia) {
  const Sizes sizes{7, 3};
  const EquationOfMotion<> equation = SomeEquation<0>(sizes.system);
  const TrackingTask<1> task = SomeTask<1>(sizes);
  const TaskDynamics<> dynamics = DynamicsOf<0>(equation, task);
  const VectorXd v = SomeVelocity<0>(sizes.system);
  const MatrixXd k = Stiffness(sizes.task);
  const MatrixXd d = Damping(sizes.task);
  const MatrixXd desired_inertia = SomeMassMatrix(0.0, sizes.task, 10);
  const MatrixXd jacobian = Value(task.jacobian());
  const VectorXd f = SomeMatrix(0.0, sizes.task, 1, 12);  // of the environment on the task
  FeedbackLinearization control(sizes.task, sizes.system);
  control.Update(dynamics, task, v, desired_inertia, k, d, NoOthers(sizes.system));
  const VectorXd torques =
      control.torques() +
      jacobian.transpose() * (dynamics.inertia() * desired_inertia.llt().solve(f) - f);
  const VectorXd acceleration =
      RelativeAcceleration(equation, task, v, torques + jacobian.transpose() * f);
  const VectorXd w = jacobian * v - Value(task.reference_velocity());
  EXPECT_TRUE(IsNear(desired_inertia * acceleration + d * w + k * Value(task.error()), f, 1e-9));
}

TEST(FeedbackLinearizationTest, OnlyNeedsTheSumOfCoriolisAndGravityTorques) {
  const Sizes sizes{7, 3};
  const EquationOfMotion<> equation = SomeEquation<0>(sizes.system);
  const TrackingTask<1> task = SomeTask<1>(sizes);
  const VectorXd v = SomeVelocity<0>(sizes.system);
  const auto torques_for = [&](const EquationOfMotion<>& model) {
    FeedbackLinearization control(sizes.task, sizes.system);
    control.Update(DynamicsOf<0>(model, task), task, v, MatrixXd::Identity(sizes.task, sizes.task),
                   Stiffness(sizes.task), Damping(sizes.task), Others<0>(sizes.system));
    return control.torques();
  };
  EquationOfMotion<> simpler(sizes.system);
  simpler.mass_matrix = equation.mass_matrix;
  simpler.gravity_torques = equation.coriolis_matrix * v + equation.gravity_torques;
  EXPECT_TRUE(IsNear(torques_for(simpler), torques_for(equation), 1e-11));
}

TEST(FeedbackLinearizationTest, RejectsASingularDesiredInertia) {
  const Sizes sizes{7, 3};
  const TrackingTask<1> task = SomeTask<1>(sizes);
  const TaskDynamics<> dynamics = DynamicsOf<0>(SomeEquation<0>(sizes.system), task);
  const MatrixXd gain = MatrixXd::Identity(sizes.task, sizes.task);
  FeedbackLinearization control(sizes.task, sizes.system);
  for (int i = 0; i < 100; ++i) {
    const MatrixXd root = SomeMatrix(0.0, 2, sizes.task, i);
    ExpectMessage("the desired inertia is not positive definite", [&] {
      control.Update(dynamics, task, VectorXd::Zero(sizes.system), root.transpose() * root, gain,
                     gain, NoOthers(sizes.system));
    });
  }
}

// The decomposition reads only the lower triangle, but some libraries fill only the upper one
TEST(FeedbackLinearizationTest, RejectsADesiredInertiaThatIsNotSymmetric) {
  const Sizes sizes{7, 3};
  const TrackingTask<1> task = SomeTask<1>(sizes);
  const TaskDynamics<> dynamics = DynamicsOf<0>(SomeEquation<0>(sizes.system), task);
  const MatrixXd gain = MatrixXd::Identity(sizes.task, sizes.task);
  FeedbackLinearization control(sizes.task, sizes.system);
  for (const double entry : {0.5, std::numeric_limits<double>::quiet_NaN()}) {
    MatrixXd desired_inertia = gain;
    desired_inertia(0, 2) = entry;
    ExpectMessage("the desired inertia is not symmetric or contains NaN", [&] {
      control.Update(dynamics, task, VectorXd::Zero(sizes.system), desired_inertia, gain, gain,
                     NoOthers(sizes.system));
    });
  }
}

TEST(TrackingControlTest, OfAllJoints) {
  constexpr Index kSize = 7;
  const EquationOfMotion<2> equation = SomeEquation<2>(kSize);
  TaskDynamics<2> dynamics(kSize, kSize);
  dynamics.Update(equation);
  const VectorX<3> v = SomeVelocity<3>(kSize);
  const TrackingTask<3> sample = SomeTask<3>({kSize, kSize});
  TrackingTask<3> task(kSize, kSize);
  TrackJoints(sample.error(), sample.reference_velocity(), task);
  const MatrixXd k = Stiffness(kSize);
  const MatrixXd d = Damping(kSize);
  PdPlus<2> control(kSize, kSize);
  control.Update(dynamics, task, v, k, d);
  const VectorX<3> w = v - task.reference_velocity();
  ExpectEqualDerivatives(
      (equation.mass_matrix * Dt(w) + (equation.coriolis_matrix + overdot::Constant(d)) * w +
       overdot::Constant(k) * task.error())
          .eval(),
      (ForcesOf(equation, v) - control.torques()).eval(), 1e-10);
}

TEST(TrackingControlTest, OtherTorquesDoNotAccelerateTheTask) {
  const Sizes sizes{7, 3};
  const EquationOfMotion<> equation = SomeEquation<0>(sizes.system);
  const TrackingTask<1> task = SomeTask<1>(sizes);
  const VectorXd v = SomeVelocity<0>(sizes.system);
  const TaskDynamics<> dynamics = DynamicsOf<0>(equation, task);
  const MatrixXd k = Stiffness(sizes.task);
  const MatrixXd d = Damping(sizes.task);
  const MatrixXd inertia = SomeMassMatrix(0.0, sizes.task, 10);
  PdPlus pd_plus(sizes.task, sizes.system);
  FeedbackLinearization linearization(sizes.task, sizes.system);
  pd_plus.Update(dynamics, task, v, k, d, NoOthers(sizes.system));
  linearization.Update(dynamics, task, v, inertia, k, d, NoOthers(sizes.system));
  const VectorXd torques = pd_plus.torques();
  const VectorXd linearizing_torques = linearization.torques();

  const VectorXd others = Others<0>(sizes.system);
  pd_plus.Update(dynamics, task, v, k, d, others);
  linearization.Update(dynamics, task, v, inertia, k, d, others);
  const VectorXd remaining = pd_plus.torques() - torques;
  EXPECT_GT(remaining.norm(), 0.1);
  EXPECT_TRUE(IsNear(linearization.torques() - linearizing_torques, remaining, 1e-11));
  EXPECT_TRUE(IsNear(RelativeAcceleration(equation, task, v, pd_plus.torques()),
                     RelativeAcceleration(equation, task, v, torques), 1e-11));
  // Nothing changes if this is done twice, and nothing remains of torques of the task
  pd_plus.Update(dynamics, task, v, k, d, remaining);
  EXPECT_TRUE(IsNear(pd_plus.torques(), torques + remaining, 1e-11));
  pd_plus.Update(dynamics, task, v, k, d,
                 Value(task.jacobian()).transpose() * VectorXd::Ones(sizes.task));
  EXPECT_TRUE(IsNear(pd_plus.torques(), torques, 1e-11));
}

// With the torques g - D v for the other motions, only the task and the dampers change the energy
TEST(TrackingControlTest, OtherTorquesCompensateGravityForTheRemainingMotions) {
  const Sizes sizes{7, 3};
  const EquationOfMotion<> equation = SomeEquation<0>(sizes.system);
  TrackingTask<1> task(sizes.task, sizes.system);
  task.Append(sizes.task).jacobian = SomeTask<1>(sizes).jacobian();
  const VectorXd at_rest = VectorXd::Zero(sizes.system);
  const MatrixXd k = Stiffness(sizes.task);
  const MatrixXd d = Damping(sizes.task);
  PdPlus control(sizes.task, sizes.system);
  control.Update(DynamicsOf<0>(equation, task), task, at_rest, k, d, NoOthers(sizes.system));
  EXPECT_GT(Acceleration(equation, at_rest, control.torques()).norm(), 0.1);
  control.Update(DynamicsOf<0>(equation, task), task, at_rest, k, d, equation.gravity_torques);
  EXPECT_TRUE(IsNear(Acceleration(equation, at_rest, control.torques()), at_rest, 1e-11));
}

TEST(TrackingControlTest, OtherTorquesHaveTimeDerivatives) {
  const Sizes sizes{7, 3};
  const TrackingTask<3> task = SomeTask<3>(sizes);
  const TaskDynamics<2> dynamics = DynamicsOf<2>(SomeEquation<2>(sizes.system), task);
  const VectorX<2> v = SomeVelocity<2>(sizes.system);
  const VectorX<2> others = Others<2>(sizes.system);
  const MatrixXd gain = MatrixXd::Identity(sizes.task, sizes.task);
  PdPlus<2> control(sizes.task, sizes.system);
  control.Update(dynamics, task, v, gain, gain, NoOthers(sizes.system));
  const VectorX<2> torques = control.torques();
  control.Update(dynamics, task, v, gain, gain, others);
  const VectorX<2> force = dynamics.jacobian_inverse().transpose() * others;
  ExpectEqualDerivatives(
      control.torques(),
      (torques + others - Truncate<2>(task.jacobian()).transpose() * force).eval(), 1e-11);
}

/// The torques of all control laws, for arguments that know `kMore` derivatives.
template <int kOrder, int kMore>
MatrixWith<kOrder> TorquesOfAllLaws(const Sizes& sizes) {
  const EquationOfMotion<kMore> equation = SomeEquation<kMore>(sizes.system);
  const TrackingTask<kMore + 1> task = SomeTask<kMore + 1>(sizes);
  const TaskDynamics<kMore> dynamics = DynamicsOf<kMore>(equation, task);
  const VectorWith<kMore> v = SomeVelocity<kMore>(sizes.system);
  const VectorWith<kMore> others = Others<kMore>(sizes.system);
  const MatrixXd k = Stiffness(sizes.task);
  const MatrixXd d = Damping(sizes.task);
  const MatrixXd inertia = SomeMassMatrix(0.0, sizes.task, 10);
  PdPlus<kOrder> pd_plus(sizes.task, sizes.system);
  FeedbackLinearization<kOrder> linearization(sizes.task, sizes.system);
  MatrixWith<kOrder> torques(sizes.system, 4);
  pd_plus.Update(dynamics, task, v, k, d, NoOthers(sizes.system));
  torques.col(0) = pd_plus.torques();
  pd_plus.Update(dynamics, task, v, k, d, others);
  torques.col(1) = pd_plus.torques();
  linearization.Update(dynamics, task, v, inertia, k, d, NoOthers(sizes.system));
  torques.col(2) = linearization.torques();
  linearization.Update(dynamics, task, v, inertia, k, d, others);
  torques.col(3) = linearization.torques();
  return torques;
}

template <int kOrder>
void ExpectTheFirstDerivatives() {
  const Sizes sizes{7, 3};
  const MatrixWith<kOrder> torques = TorquesOfAllLaws<kOrder, kOrder>(sizes);
  ExpectEqualDerivatives(torques, First<kOrder>(TorquesOfAllLaws<3, 3>(sizes)), 1e-11);
  ExpectEqualDerivatives(torques, TorquesOfAllLaws<kOrder, kOrder + 1>(sizes), 1e-11);
}

TEST(TrackingControlTest, KnowsAsManyDerivativesAsNeeded) {
  ExpectTheFirstDerivatives<0>();
  ExpectTheFirstDerivatives<1>();
  ExpectTheFirstDerivatives<2>();
}

// Both Jacobians have the same size and contain the same velocities, along different axes
TEST(TrackingControlTest, NoticesDynamicsForTheJacobianOfTheFrame) {
  constexpr Index kSize = 7;
  const EquationOfMotion<> equation = SomeEquation<0>(kSize);
  const MatrixXd gain = MatrixXd::Identity(6, 6);
  const VectorXd v = SomeVelocity<0>(kSize);
  TrackingTask<1> task(6, kSize);
  TaskDynamics dynamics(6, kSize);
  PdPlus pd_plus(6, kSize);
  FeedbackLinearization linearization(6, kSize);
  for (int i = 0; i < 100; ++i) {
    const MovingFrame<1> frame = SomeFrame<1>(kSize, i);
    task.Clear();
    TrackPose(frame, overdot::Constant(test_support::SomePose(0.0, i)), task);
    Check(dynamics.Update(equation, task));
    EXPECT_NO_THROW(pd_plus.Update(dynamics, task, v, gain, gain, v));
    EXPECT_NO_THROW(linearization.Update(dynamics, task, v, gain, gain, gain, v));
    Check(dynamics.Update(equation, frame.jacobian));
    ExpectMessage("the TaskDynamics belong to another Jacobian",
                  [&] { pd_plus.Update(dynamics, task, v, gain, gain, v); });
    ExpectMessage("the TaskDynamics belong to another Jacobian",
                  [&] { linearization.Update(dynamics, task, v, gain, gain, gain, v); });
  }
}

// Rounding errors grow there, but the control laws must not take them for another Jacobian
TEST(TrackingControlTest, WorksCloseToASingularity) {
  const Sizes sizes{7, 3};
  const EquationOfMotion<> equation = SomeEquation<0>(sizes.system);
  const VectorXd v = SomeVelocity<0>(sizes.system);
  const MatrixXd gain = MatrixXd::Identity(sizes.task, sizes.task);
  TaskDynamics dynamics(sizes.task, sizes.system);
  PdPlus control(sizes.task, sizes.system);
  double smallest_distance = 1.0;
  for (int i = 0; i < 100; ++i) {
    for (const double rest : {1e-2, 1e-4, 1e-5, 1e-6}) {
      MatrixX<1> jacobian = SomeMatrix(Time<1>(kTime), sizes.task, sizes.system, i);
      jacobian.row(2) = jacobian.row(0) - 2.0 * jacobian.row(1) + rest * jacobian.row(2);
      TrackingTask<1> task(sizes.task, sizes.system);
      TrackingRows<1> rows = task.Append(sizes.task);
      rows.jacobian = jacobian;
      rows.error = SomeTask<1>(sizes).error();
      rows.reference_velocity = SomeTask<1>(sizes).reference_velocity();
      if (!dynamics.Update(equation, task).ok()) continue;
      smallest_distance = std::min(smallest_distance, dynamics.distance_to_singularity());
      EXPECT_NO_THROW(control.Update(dynamics, task, v, gain, gain, v));
    }
  }
  EXPECT_LT(smallest_distance, 2e-6);
}

// A comparison of forces, whose entries have different units here, would take these dynamics for
// those of another task
TEST(TrackingControlTest, AcceptsRowsWithDifferentUnits) {
  const Sizes sizes{7, 3};
  const EquationOfMotion<> equation = SomeEquation<0>(sizes.system);
  const MatrixXd gain = MatrixXd::Identity(sizes.task, sizes.task);
  TaskDynamics dynamics(sizes.task, sizes.system, 0.0);  // without a limit
  PdPlus control(sizes.task, sizes.system);
  for (int i = 0; i < 100; ++i) {
    MatrixX<1> jacobian = SomeMatrix(Time<1>(kTime), sizes.task, sizes.system, i);
    jacobian.row(2) = jacobian.row(0) - 2.0 * jacobian.row(1) + 1e-5 * jacobian.row(2);
    jacobian.row(i % 3) *= 1e6;  // micrometers instead of meters
    TrackingTask<1> task(sizes.task, sizes.system);
    for (Index row = 0; row < sizes.task; ++row) {
      TrackingRows<1> rows = task.Append(1);
      rows.jacobian = jacobian.row(row);
      rows.error = SomeTask<1>(sizes).error().segment(row, 1);
      rows.reference_velocity.setZero();
    }
    ASSERT_TRUE(dynamics.Update(equation, task).ok());
    EXPECT_NO_THROW(control.Update(dynamics, task, VectorXd::Zero(sizes.system), gain, gain,
                                   equation.gravity_torques));
  }
}

TEST(TrackingControlTest, DoesNotForgetTheMotionsThatTheTaskDoesNotSee) {
  const Sizes sizes{7, 3};
  const TrackingTask<1> task = SomeTask<1>(sizes);
  const TaskDynamics<> dynamics = DynamicsOf<0>(SomeEquation<0>(sizes.system), task);
  const VectorXd v = SomeVelocity<0>(sizes.system);
  const MatrixXd gain = MatrixXd::Identity(sizes.task, sizes.task);
  ExpectMessage("there are motions that the task does not determine",
                [&] { PdPlus(sizes.task, sizes.system).Update(dynamics, task, v, gain, gain); });
  ExpectMessage("there are motions that the task does not determine", [&] {
    FeedbackLinearization(sizes.task, sizes.system).Update(dynamics, task, v, gain, gain, gain);
  });
}

TEST(TrackingControlTest, NeedsDynamicsThatAreUpToDate) {
  const Sizes sizes{7, 7};
  const EquationOfMotion<> equation = SomeEquation<0>(sizes.system);
  const TrackingTask<1> task = SomeTask<1>(sizes);
  const VectorXd v = SomeVelocity<0>(sizes.system);
  const MatrixXd gain = MatrixXd::Identity(sizes.task, sizes.task);
  const auto expect_error = [&](const TaskDynamics<>& dynamics) {
    ExpectMessage("the TaskDynamics are not up to date",
                  [&] { PdPlus(7, 7).Update(dynamics, task, v, gain, gain); });
    ExpectMessage("the TaskDynamics are not up to date",
                  [&] { FeedbackLinearization(7, 7).Update(dynamics, task, v, gain, gain, gain); });
  };
  expect_error(TaskDynamics(7, 7));
  TaskDynamics<> dynamics = DynamicsOf<0>(equation, task);
  EXPECT_NO_THROW(PdPlus(7, 7).Update(dynamics, task, v, gain, gain));
  EXPECT_FALSE(dynamics.Update(equation, MatrixX<1>(MatrixX<1>::Zero(7, 7))).ok());
  expect_error(dynamics);
}

TEST(TrackingControlTest, NeverReturnsNumbersThatAreNotFinite) {
  const Sizes sizes{7, 7};
  const TrackingTask<2> task = SomeTask<2>(sizes);
  const TaskDynamics<1> dynamics = DynamicsOf<1>(SomeEquation<1>(sizes.system), task);
  const VectorX<1> v = SomeVelocity<1>(sizes.system);
  const MatrixXd gain = MatrixXd::Identity(sizes.task, sizes.task);
  for (const double x :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    PdPlus<1> pd_plus(7, 7);
    FeedbackLinearization<1> linearization(7, 7);
    MatrixXd wrong_gain = gain;
    wrong_gain(1, 2) = x;
    VectorX<1> wrong_v = v;
    wrong_v[3].set_coefficient(1, x);  // the acceleration
    ExpectMessage("contains a number that is infinite or NaN",
                  [&] { pd_plus.Update(dynamics, task, v, wrong_gain, gain); });
    ExpectMessage("contains a number that is infinite or NaN",
                  [&] { pd_plus.Update(dynamics, task, wrong_v, gain, gain); });
    ExpectMessage("contains a number that is infinite or NaN",
                  [&] { linearization.Update(dynamics, task, v, gain, gain, wrong_gain); });
    ExpectMessage("contains a number that is infinite or NaN",
                  [&] { linearization.Update(dynamics, task, wrong_v, gain, gain, gain); });
  }
}

TEST(TrackingControlTest, TorquesAreZeroBeforeTheFirstUpdate) {
  EXPECT_EQ(PdPlus(3, 7).torques(), VectorXd::Zero(7));
  EXPECT_EQ(FeedbackLinearization(3, 7).torques(), VectorXd::Zero(7));
}

TEST(TrackingControlTest, RejectsWrongSizes) {
  const TrackingTask<1> task = SomeTask<1>({7, 3});
  const TaskDynamics<> dynamics = DynamicsOf<0>(SomeEquation<0>(7), task);
  const VectorXd v = VectorXd::Zero(7);
  const VectorXd shorter = VectorXd::Zero(6);
  const VectorXd others = VectorXd::Zero(7);
  const MatrixXd gain = MatrixXd::Identity(3, 3);
  const MatrixXd larger = MatrixXd::Identity(4, 4);
  PdPlus control(3, 7);
  EXPECT_NO_THROW(
      control.Update(dynamics, task, v, Eigen::Vector3d::Ones().asDiagonal(), gain, others));
  ExpectMessage("the stiffness has size 4 x 4 instead of 3 x 3",
                [&] { control.Update(dynamics, task, v, larger, gain, others); });
  ExpectMessage("the damping has size 4 x 4 instead of 3 x 3",
                [&] { control.Update(dynamics, task, v, gain, larger, others); });
  ExpectMessage("the velocity has size 6 instead of 7",
                [&] { control.Update(dynamics, task, shorter, gain, gain, others); });
  ExpectMessage("the vector of other torques has size 6 instead of 7",
                [&] { control.Update(dynamics, task, v, gain, gain, shorter); });
  ExpectMessage("the TrackingTask has another size than the control law",
                [&] { control.Update(dynamics, SomeTask<1>({7, 2}), v, gain, gain, others); });
  ExpectMessage("the TrackingTask has another size than the control law",
                [&] { control.Update(dynamics, SomeTask<1>({6, 3}), v, gain, gain, others); });
  ExpectMessage("the TaskDynamics have another size than the control law",
                [&] { control.Update(TaskDynamics(2, 7), task, v, gain, gain, others); });
  FeedbackLinearization linearization(3, 7);
  ExpectMessage("the desired inertia has size 4 x 4 instead of 3 x 3",
                [&] { linearization.Update(dynamics, task, v, larger, gain, gain, others); });
}

}  // namespace
}  // namespace axode

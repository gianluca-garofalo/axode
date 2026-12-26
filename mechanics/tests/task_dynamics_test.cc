#include "mechanics/tests/sample_system.h"
#include "test_support/expect_derivatives.h"
#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/mechanics/velocity_change.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/views.h>

#include <Eigen/Core>
#include <Eigen/SVD>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <vector>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using overdot::MatrixX;
using overdot::Time;
using overdot::Truncate;
using overdot::VectorX;
using test_support::ExpectEqualDerivatives;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;

constexpr Index kSize = 7;
constexpr Index kTask = 3;

/// The dynamics of a task that has no special properties.
template <int kOrder>
TaskDynamics<kOrder> SomeTask() {
  TaskDynamics<kOrder> dynamics(kTask, kSize);
  Check(dynamics.Update(SomeEquation<kOrder>(kSize),
                        SomeMatrix(Time<kOrder + 1>(kTime), kTask, kSize, 5)));
  return dynamics;
}

TEST(TaskDynamicsTest, DescribesTheAccelerationOfTheTask) {
  const MatrixX<4> j = SomeMatrix(Time<4>(kTime), kTask, kSize, 5);
  const VectorX<4> v = SomeVelocity<4>(kSize);
  const TaskDynamics<3> dynamics = SomeTask<3>();
  const VectorX<4> task_velocity = j * v;
  const VectorX<3> force =
      dynamics.jacobian_inverse().transpose() * ForcesOf(SomeEquation<3>(kSize), v);
  ExpectEqualDerivatives(
      (dynamics.inertia() * Dt(task_velocity) + dynamics.coriolis_matrix() * task_velocity +
       dynamics.coupling_matrix() * v + dynamics.gravity_force())
          .eval(),
      force, 1e-10);
  ExpectEqualDerivatives((j * dynamics.jacobian_inverse()).eval(),
                         MatrixX<3>(MatrixX<3>::Identity(kTask, kTask)), 1e-11);
}

TEST(TaskDynamicsTest, IsTheMotionThatTheTaskSees) {
  const TaskDynamics<3> dynamics = SomeTask<3>();
  // Without any motion that the task does not see, `v = J̄ ẋ`
  VelocityChange<2> visible(kTask, kSize);
  visible.Update(SomeEquation<2>(kSize), dynamics.jacobian_inverse());
  const EquationOfMotion<2>& expected = visible.equation_of_motion();
  ExpectEqualDerivatives(Truncate<2>(dynamics.inertia()), expected.mass_matrix, 1e-10);
  ExpectEqualDerivatives(Truncate<2>(dynamics.coriolis_matrix()), expected.coriolis_matrix, 1e-10);
  ExpectEqualDerivatives(Truncate<2>(dynamics.gravity_force()), expected.gravity_torques, 1e-10);
  ExpectEqualDerivatives((dynamics.coupling_matrix() * dynamics.jacobian_inverse()).eval(),
                         MatrixX<3>(MatrixX<3>::Zero(kTask, kTask)), 1e-10);
  // `Λ̇ - 2 μ` is skew-symmetric
  const auto& c = dynamics.coriolis_matrix();
  ExpectEqualDerivatives(Dt(dynamics.inertia()), Truncate<2>(c + c.transpose()), 1e-10);
}

template <int kOrder>
void ExpectTheFirstDerivatives(const TaskDynamics<3>& expected) {
  const TaskDynamics<kOrder> dynamics = SomeTask<kOrder>();
  const auto expect_equal = [](const auto& a, const auto& b) {
    if constexpr (kOrder == 0) {
      EXPECT_TRUE(IsNear(a, Value(b), 1e-12));
    } else {
      ExpectEqualDerivatives(a, Truncate<kOrder>(b), 1e-11);
    }
  };
  expect_equal(dynamics.inertia(), expected.inertia());
  expect_equal(dynamics.coriolis_matrix(), expected.coriolis_matrix());
  expect_equal(dynamics.coupling_matrix(), expected.coupling_matrix());
  expect_equal(dynamics.gravity_force(), expected.gravity_force());
  expect_equal(dynamics.jacobian_inverse(), expected.jacobian_inverse());
}

TEST(TaskDynamicsTest, KnowsAsManyDerivativesAsNeeded) {
  const TaskDynamics<3> expected = SomeTask<3>();
  ExpectTheFirstDerivatives<0>(expected);
  ExpectTheFirstDerivatives<1>(expected);
  ExpectTheFirstDerivatives<2>(expected);
}

TEST(TaskDynamicsTest, AcceptsArgumentsThatKnowMore) {
  const TaskDynamics expected = SomeTask<0>();
  TaskDynamics dynamics(kTask, kSize);
  Check(dynamics.Update(SomeEquation<3>(kSize), SomeMatrix(Time<3>(kTime), kTask, kSize, 5)));
  EXPECT_TRUE(IsNear(dynamics.coupling_matrix(), expected.coupling_matrix(), 1e-13));
}

// Another robot library provides plain matrices
TEST(TaskDynamicsTest, AcceptsAJacobianAndItsRateAsPlainMatrices) {
  const MatrixX<1> j = SomeMatrix(Time<1>(kTime), kTask, kSize, 5);
  const MatrixXd jacobian = Value(j);
  const MatrixXd rate = overdot::Derivative<1>(j);
  TaskDynamics dynamics(kTask, kSize);
  Check(dynamics.Update(SomeEquation<0>(kSize), overdot::views::WithDerivatives(jacobian, rate)));
  EXPECT_TRUE(IsNear(dynamics.coriolis_matrix(), SomeTask<0>().coriolis_matrix(), 1e-13));
}

TEST(TaskDynamicsTest, TaskThatDeterminesTheWholeMotion) {
  const MatrixX<3> j =
      SomeMatrix(Time<3>(kTime), kSize, kSize, 5) + 3.0 * MatrixX<3>::Identity(kSize, kSize);
  TaskDynamics<2> dynamics(kSize, kSize);
  Check(dynamics.Update(SomeEquation<2>(kSize), j));
  ExpectEqualDerivatives(dynamics.coupling_matrix(), MatrixX<2>(MatrixX<2>::Zero(kSize, kSize)),
                         1e-9);
}

TEST(TaskDynamicsTest, TaskThatIsTheVelocityItself) {
  const EquationOfMotion<2> equation = SomeEquation<2>(kSize);
  const MatrixXd identity = MatrixXd::Identity(kSize, kSize);
  TaskDynamics<2> expected(kSize, kSize);
  Check(expected.Update(equation, overdot::Constant(identity)));
  TaskDynamics<2> dynamics(kSize, kSize);
  dynamics.Update(equation);
  ExpectEqualDerivatives(dynamics.inertia(), expected.inertia(), 1e-10);
  ExpectEqualDerivatives(dynamics.coriolis_matrix(), expected.coriolis_matrix(), 1e-10);
  ExpectEqualDerivatives(dynamics.coupling_matrix(), expected.coupling_matrix(), 1e-9);
  ExpectEqualDerivatives(dynamics.gravity_force(), expected.gravity_force(), 1e-10);
  ExpectEqualDerivatives(dynamics.jacobian_inverse(), expected.jacobian_inverse(), 1e-10);
  EXPECT_EQ(dynamics.distance_to_singularity(), 1.0);
  EXPECT_TRUE(dynamics.status().ok());
}

// Whether the decomposition of a singular matrix fails depends on rounding errors
TEST(TaskDynamicsTest, NamesTheProblemOfSingularConfigurations) {
  const EquationOfMotion equation = SomeEquation<0>(kSize);
  TaskDynamics dynamics(kTask, kSize);
  for (int i = 0; i < 100; ++i) {
    MatrixX<1> j = SomeMatrix(Time<1>(kTime), kTask, kSize, i);
    j.row(2) = j.row(0) - 2.0 * j.row(1);
    const Status status = dynamics.Update(equation, j);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(std::string(status.message()).find("the rows of the Jacobian are not independent"),
              std::string::npos);
  }
}

/// The Jacobian of the tip of a flat arm with two links of the length one, at rest.
MatrixX<1> JacobianOfTwoLinks(double q1, double q2) {
  MatrixXd j(2, 2);
  j << -std::sin(q1) - std::sin(q1 + q2), -std::sin(q1 + q2),  //
      std::cos(q1) + std::cos(q1 + q2), std::cos(q1 + q2);
  return overdot::Constant(j);
}

// In most robots, the arm is stretched out along an axis of the world for some multiples of a
// quarter turn. One row of the Jacobian vanishes then, while the others stay independent.
TEST(TaskDynamicsTest, NoticesAnArmThatIsAlmostStretchedOutInAnyDirection) {
  const EquationOfMotion equation = SomeEquation<0>(2);
  TaskDynamics dynamics(2, 2, 0.02);
  for (const double bend : {1.0, 0.1, 0.01, 1e-4, 1e-8, 0.0}) {
    // The singular values of `[-e, -e; 2, 1]` for small angles, divided by `sqrt(5 / 2)`
    const double expected = bend / std::sqrt(5.0) / std::sqrt(2.5);
    for (int i = 0; i < 16; ++i) {
      const double direction = i * std::numbers::pi / 8.0;
      const Status status =
          dynamics.Update(equation, JacobianOfTwoLinks(direction - bend / 2.0, bend));
      EXPECT_EQ(status.ok(), bend >= 0.1);
      EXPECT_NEAR(dynamics.distance_to_singularity(), expected, 0.3 * expected + 1e-8);
    }
  }
}

// Only rounding errors are left of the row, for example because the cosine of pi / 2 is 6e-17, or
// because a file with the angles of a robot contains 1.57079632679
TEST(TaskDynamicsTest, RejectsRowsThatConsistOfRoundingErrors) {
  TaskDynamics two_rows(2, 2, 0.0);
  EXPECT_FALSE(
      two_rows.Update(SomeEquation<0>(2), JacobianOfTwoLinks(0.5 * std::numbers::pi, 0.0)).ok());
  EXPECT_LT(two_rows.distance_to_singularity(), 1e-15);
  TaskDynamics one_row(1, kSize, 0.0);
  const MatrixX<1> j = SomeMatrix(Time<1>(kTime), 1, kSize, 5);
  EXPECT_TRUE(one_row.Update(SomeEquation<0>(kSize), j).ok());
  for (const double error : {1e-16, 5e-12}) {
    EXPECT_FALSE(one_row.Update(SomeEquation<0>(kSize), MatrixX<1>(error * j)).ok());
    EXPECT_EQ(one_row.distance_to_singularity(), 0.0);
  }
}

TEST(TaskDynamicsTest, KeepsItsResultsIfItFails) {
  TaskDynamics<1> dynamics = SomeTask<1>();
  const TaskDynamics<1> expected = dynamics;
  MatrixX<2> j = MatrixX<2>::Zero(kTask, kSize);
  EXPECT_FALSE(dynamics.Update(SomeEquation<1>(kSize), j).ok());
  j(0, 0) = overdot::Constant(std::numeric_limits<double>::quiet_NaN());
  EXPECT_FALSE(dynamics.Update(SomeEquation<1>(kSize), j).ok());
  EXPECT_EQ(dynamics.inertia(), expected.inertia());
  EXPECT_EQ(dynamics.coriolis_matrix(), expected.coriolis_matrix());
  EXPECT_EQ(dynamics.coupling_matrix(), expected.coupling_matrix());
  EXPECT_EQ(dynamics.gravity_force(), expected.gravity_force());
  EXPECT_EQ(dynamics.jacobian_inverse(), expected.jacobian_inverse());
}

TEST(TaskDynamicsTest, CanBeUpdatedAgain) {
  const EquationOfMotion<1> equation = SomeEquation<1>(kSize);
  TaskDynamics<1> dynamics(kTask, kSize);
  Check(dynamics.Update(equation, SomeMatrix(Time<2>(kTime), kTask, kSize, 6)));
  EXPECT_FALSE(dynamics.Update(equation, MatrixX<2>::Zero(kTask, kSize)).ok());
  Check(dynamics.Update(equation, SomeMatrix(Time<2>(kTime), kTask, kSize, 5)));
  const TaskDynamics<1> expected = SomeTask<1>();
  EXPECT_EQ(dynamics.inertia(), expected.inertia());
  EXPECT_EQ(dynamics.coriolis_matrix(), expected.coriolis_matrix());
  EXPECT_EQ(dynamics.coupling_matrix(), expected.coupling_matrix());
  EXPECT_EQ(dynamics.gravity_force(), expected.gravity_force());
  EXPECT_EQ(dynamics.jacobian_inverse(), expected.jacobian_inverse());
}

TEST(TaskDynamicsTest, AcceptsConfigurationsCloseToASingularity) {
  MatrixX<1> j = SomeMatrix(Time<1>(kTime), kTask, kSize, 5);
  j.row(2) = j.row(0) - 2.0 * j.row(1) + 1e-4 * j.row(2);
  TaskDynamics dynamics(kTask, kSize);
  Check(dynamics.Update(SomeEquation<0>(kSize), j));
  EXPECT_TRUE(
      IsNear(Value(j) * dynamics.jacobian_inverse(), MatrixXd::Identity(kTask, kTask), 1e-5));
}

/// A task that knows which of its rows have the same unit.
struct GroupedTask {
  [[nodiscard]] const MatrixX<1>& jacobian() const { return matrix; }
  [[nodiscard]] std::span<const Index> group_sizes() const { return sizes; }

  MatrixX<1> matrix;
  std::vector<Index> sizes;
};

/// The definition in the documentation.
double ExactDistance(const GroupedTask& task) {
  MatrixXd scaled = Value(task.jacobian());
  Index first = 0;
  for (const Index size : task.group_sizes()) {
    auto group = scaled.middleRows(first, size);
    group *= std::sqrt(static_cast<double>(size)) / group.norm();
    first += size;
  }
  return Eigen::JacobiSVD<MatrixXd>(scaled).singularValues().minCoeff();
}

TEST(TaskDynamicsTest, MeasuresTheDistanceToASingularity) {
  constexpr Index kRows = 6;
  const EquationOfMotion equation = SomeEquation<0>(kSize);
  TaskDynamics dynamics(kRows, kSize);
  double smallest = 1.0;
  const auto measure = [&](const auto&... task) {
    const bool is_successful = dynamics.Update(equation, task...).ok();
    EXPECT_EQ(is_successful, dynamics.distance_to_singularity() > 1e-6);
    return dynamics.distance_to_singularity();
  };
  for (const std::vector<Index>& sizes :
       {std::vector<Index>{3, 3}, {6}, {1, 2, 3}, {2, 0, 4}, {1, 1, 1, 1, 1, 1}}) {
    for (int i = 0; i < 100; ++i) {
      GroupedTask task{SomeMatrix(Time<1>(kTime), kRows, kSize, i), sizes};
      task.matrix.row(5) =
          task.matrix.row(0) - 2.0 * task.matrix.row(3) + 0.02 * i * task.matrix.row(5);
      const double exact = ExactDistance(task);
      const double distance = measure(task);
      EXPECT_GE(distance, (1.0 - 1e-9) * exact - 1e-7);
      EXPECT_LE(distance, 1.2 * exact + 1e-7);
      smallest = std::min(smallest, distance);
      // It does not depend on the units of the groups
      task.matrix.topRows(sizes[0]) *= 1000.0;
      EXPECT_NEAR(measure(task), distance, 1e-9 + 1e-6 * distance);
    }
  }
  EXPECT_LT(smallest, 1e-6);
  // Six rows are those of a frame, and all others have the same unit
  const GroupedTask frame{SomeMatrix(Time<1>(kTime), kRows, kSize, 1), {3, 3}};
  EXPECT_EQ(measure(frame.matrix), measure(frame));
  const GroupedTask others{SomeMatrix(Time<1>(kTime), kTask, kSize, 1), {kTask}};
  TaskDynamics a(kTask, kSize);
  TaskDynamics b(kTask, kSize);
  Check(a.Update(equation, others));
  Check(b.Update(equation, others.matrix));
  EXPECT_EQ(a.distance_to_singularity(), b.distance_to_singularity());
}

TEST(TaskDynamicsTest, TaskWithoutRowsIsNeverSingular) {
  TaskDynamics dynamics(0, kSize, 0.5);
  EXPECT_TRUE(dynamics.Update(SomeEquation<0>(kSize), MatrixX<1>(0, kSize)).ok());
  EXPECT_TRUE(dynamics.Update(SomeEquation<0>(kSize), GroupedTask{MatrixX<1>(0, kSize), {}}).ok());
  EXPECT_EQ(dynamics.distance_to_singularity(), 1.0);
}

TEST(TaskDynamicsTest, KeepsTheChosenDistanceToSingularities) {
  const EquationOfMotion equation = SomeEquation<0>(kSize);
  const MatrixX<1> j = SomeMatrix(Time<1>(kTime), kTask, kSize, 5);
  const double distance = SomeTask<0>().distance_to_singularity();
  TaskDynamics close(kTask, kSize, 0.99 * distance);
  EXPECT_FALSE(close.status().ok());
  EXPECT_TRUE(close.Update(equation, j).ok());
  EXPECT_TRUE(close.status().ok());
  TaskDynamics far(kTask, kSize, 1.01 * distance);
  EXPECT_FALSE(far.Update(equation, j).ok());
  EXPECT_FALSE(far.status().ok());
  EXPECT_NEAR(far.distance_to_singularity(), distance, 1e-12);
  EXPECT_EQ(far.inertia(), MatrixXd::Zero(kTask, kTask));
  for (const double wrong : {-0.1, 1.0, std::numeric_limits<double>::quiet_NaN()}) {
    ExpectMessage("the smallest distance to a singularity",
                  [&] { (void)TaskDynamics(kTask, kSize, wrong); });
  }
}

TEST(TaskDynamicsTest, RejectsMassMatricesThatAreNotPositiveDefinite) {
  EquationOfMotion equation = SomeEquation<0>(kSize);
  equation.mass_matrix *= -1.0;
  TaskDynamics dynamics(kTask, kSize);
  ExpectMessage("the mass matrix is not positive definite", [&] {
    (void)dynamics.Update(equation, SomeMatrix(Time<1>(kTime), kTask, kSize, 5));
  });
}

TEST(TaskDynamicsTest, RejectsWrongSizes) {
  TaskDynamics dynamics(kTask, kSize);
  const EquationOfMotion equation = SomeEquation<0>(kSize);
  ExpectMessage("TaskDynamics: the Jacobian has size 2 x 2 instead of 3 x 7",
                [&] { (void)dynamics.Update(equation, MatrixX<1>(MatrixX<1>::Zero(2, 2))); });
  ExpectMessage("the sizes of the groups do not fit the number of rows", [&] {
    (void)dynamics.Update(equation,
                          GroupedTask{MatrixX<1>(MatrixX<1>::Zero(kTask, kSize)), {2, 2}});
  });
  ExpectMessage("one row per velocity", [&] { dynamics.Update(equation); });
  ExpectMessage("more rows than the system has velocities",
                [] { (void)TaskDynamics(kSize + 1, kSize); });
}

}  // namespace
}  // namespace axode

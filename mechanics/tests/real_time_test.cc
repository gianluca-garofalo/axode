// All memory is allocated by constructors. Nothing that belongs into a control loop allocates any,
// not even in the first cycle.
#include "mechanics/tests/sample_system.h"
#include "test_support/count_allocations.h"
#include "test_support/samples.h"

#include <axode/mechanics/constrained_motion.h>
#include <axode/mechanics/decoupled_equation_of_motion.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/mechanics/types.h>
#include <axode/mechanics/velocity_change.h>
#include <axode/spatial/pose.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/views.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <string>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::MatrixX;
using test_support::CountAllocations;
using test_support::SomeMatrix;

/// The parameter is the number of velocities. Eigen uses other algorithms for large matrices.
class RealTimeTest : public testing::TestWithParam<Index> {
 protected:
  void SetUp() override {
    if (!test_support::kCanCountAllocations) GTEST_SKIP() << "allocations cannot be counted here";
  }

  /// Equations of motion and tasks with `kOrder` time derivatives.
  template <int kOrder>
  void ExpectNoAllocations() const {
    const EquationOfMotion<kOrder> equation = SomeEquation<kOrder>(size_);
    const MatrixX<kOrder + 1> jacobian = SomeMatrix(overdot::Time<kOrder + 1>(kTime), 6, size_, 5);
    const MatrixX<kOrder + 1> transformation =
        SomeMatrix(overdot::Time<kOrder + 1>(kTime), size_, size_, 5);
    const VectorWith<kOrder> v = SomeVelocity<kOrder>(size_);
    TaskDynamics<kOrder> task_dynamics(6, size_);
    EXPECT_EQ(CountAllocations([&] { Check(task_dynamics.Update(equation, jacobian)); }), 0);
    TaskDynamics<kOrder> joint_dynamics(size_, size_);
    EXPECT_EQ(CountAllocations([&] { joint_dynamics.Update(equation); }), 0);
    VelocityChange<kOrder> change(size_, size_);
    EXPECT_EQ(CountAllocations([&] { change.Update(equation, transformation); }), 0);
    DecoupledEquationOfMotion<kOrder> decoupled(size_);
    EXPECT_EQ(CountAllocations([&] { decoupled.Update(equation); }), 0);
    VectorWith<kOrder> w(size_);
    EXPECT_EQ(CountAllocations([&] { decoupled.DecoupleVelocity(v, w); }), 0);
    MatrixX<kOrder + 1> j(6, size_);
    EXPECT_EQ(CountAllocations([&] { decoupled.DecoupleJacobian(jacobian, j); }), 0);
  }

  /// Frames with `kOrder` time derivatives.
  template <int kOrder>
  void ExpectNoAllocationsOfFrames() const {
    MovingFrame<kOrder> frame(size_);
    MovingFrame<kOrder> result(size_);
    MatrixWith<kOrder> jacobian(6, size_);
    const auto offset = overdot::Constant(Pose<double>::Identity());
    EXPECT_EQ(CountAllocations([&] {
                BodyJacobian(frame, jacobian);
                Compose(frame, frame, result);
                Compose(frame, offset, result);
                Compose(offset, frame, result);
                Inverse(frame, result);
              }),
              0);
  }

  Index size_ = GetParam();
};

TEST_P(RealTimeTest, EquationsAndTasksDoNotAllocateMemory) {
  ExpectNoAllocations<0>();
  ExpectNoAllocations<1>();
  ExpectNoAllocations<2>();
  ExpectNoAllocations<3>();
}

TEST_P(RealTimeTest, FramesDoNotAllocateMemory) {
  ExpectNoAllocationsOfFrames<0>();
  ExpectNoAllocationsOfFrames<1>();
  ExpectNoAllocationsOfFrames<2>();
  ExpectNoAllocationsOfFrames<3>();
  ExpectNoAllocationsOfFrames<4>();
}

TEST_P(RealTimeTest, ConstrainedMotionDoesNotAllocateMemory) {
  const EquationOfMotion<> equation = SomeEquation<0>(size_);
  const VectorXd v = SomeVelocity<0>(size_);
  MatrixX<1> jacobian = SomeMatrix(overdot::Time<1>(kTime), 6, size_, 5);
  const VectorXd rate = VectorXd::Ones(6);
  ConstrainedMotion motion(6, size_);
  EXPECT_EQ(CountAllocations([&] { motion.Update(equation, v, v, jacobian); }), 0);
  EXPECT_EQ(CountAllocations([&] { motion.Update(equation, v, v, jacobian, rate); }), 0);
  jacobian.row(3) = jacobian.row(1);
  EXPECT_EQ(CountAllocations([&] { motion.Update(equation, v, v, jacobian, -2.0 * rate); }), 0);
  // The arguments can be formulas with products
  const MatrixXd j = overdot::Value(jacobian);
  const VectorXd force = VectorXd::Ones(6);
  EXPECT_EQ(CountAllocations([&] {
              motion.Update(equation, equation.mass_matrix * v, j.transpose() * force, jacobian,
                            -20.0 * j * v);
            }),
            0);
  ConstrainedMotion free(0, size_);
  EXPECT_EQ(CountAllocations([&] { free.Update(equation, v, v - equation.gravity_torques); }), 0);
}

TEST_P(RealTimeTest, MatricesOfOtherLibraries) {
  const MatrixXd m = SomeEquation<0>(size_).mass_matrix;
  const MatrixXd j = SomeMatrix(0.0, 6, size_, 1);
  const MatrixXd dj = SomeMatrix(0.0, 6, size_, 2);
  const VectorXd v = SomeMatrix(0.0, size_, 1, 3);
  const Pose<double> pose = Pose<double>::Identity();
  EquationOfMotion equation(size_);
  MovingFrame<1> frame(size_);
  TaskDynamics task_dynamics(6, size_);
  EXPECT_EQ(CountAllocations([&] {
              equation.mass_matrix = m.selfadjointView<Eigen::Upper>();
              frame.pose = PoseFromVelocity(pose, j * v);
              frame.jacobian = overdot::views::WithDerivatives(j, dj);
              Check(task_dynamics.Update(equation, frame.jacobian));
              Check(task_dynamics.Update(equation, overdot::views::WithDerivatives(j, dj)));
            }),
            0);
}

INSTANTIATE_TEST_SUITE_P(Sizes, RealTimeTest, testing::Values(7, 34, 48),
                         [](const auto& size) { return std::to_string(size.param); });

}  // namespace
}  // namespace axode

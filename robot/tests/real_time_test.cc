#include "sample_robots.h"
#include "test_support/count_allocations.h"
#include "test_support/samples.h"

#include <axode/mechanics/types.h>
#include <axode/robot/centroidal_dynamics.h>
#include <axode/robot/configuration.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/external_wrench.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/inverse_dynamics.h>
#include <axode/robot/jacobian_partials.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/linearization.h>
#include <axode/robot/regressor.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/views.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <vector>

namespace axode {
namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::Number;
using overdot::Time;
using overdot::VectorX;
using test_support::CountAllocations;
using test_support::SomeMatrix;
namespace views = overdot::views;

/// Every function that a real-time loop can call is called only once: the memory has to be there
/// from the beginning.
class RealTimeTest : public testing::TestWithParam<int> {
 protected:
  RobotModel model_ = SomeRobot(GetParam());
  VectorX<5> path_ = SomeMotion(model_, Time<5>(kTime));
  VectorX<4> velocity_and_rates_ = VelocityOf(model_, path_);
  VectorXd q_ = Value(path_);
  VectorXd v_ = Value(velocity_and_rates_);
  VectorXd a_ = Derivative<1>(velocity_and_rates_);
  VectorXd torques_ = VectorXd::Ones(model_.nv());
};

TEST_P(RealTimeTest, Configurations) {
  VectorXd q = q_;
  VectorXd rate(model_.nq());
  VectorXd v(model_.nv());
  EXPECT_EQ(CountAllocations([&] { model_.Integrate(q, v_, 1e-3, q); }), 0);
  EXPECT_EQ(CountAllocations([&] { model_.Difference(q_, q, v); }), 0);
  EXPECT_EQ(CountAllocations([&] { model_.Normalize(q); }), 0);
  EXPECT_EQ(CountAllocations([&] { ConfigurationRate(model_, q_, v_, rate); }), 0);
}

/// For a number of derivatives.
template <int kOrder>
void ExpectNoAllocationsInConfigurations(const RobotModel& model, const VectorX<5>& path,
                                         const VectorX<4>& velocity) {
  const VectorXd q = Value(path);
  VectorWith<kOrder> v(model.nv());
  VectorWith<kOrder> positions(model.nv());
  VectorX<kOrder + 1> motion(model.nq());
  Kinematics<kOrder> kinematics(model);
  ConfigurationError<kOrder> error(model);
  EXPECT_EQ(CountAllocations([&] { kinematics.Update(path); }), 0);
  EXPECT_EQ(CountAllocations([&] { Velocity(model, path, v); }), 0);
  EXPECT_EQ(CountAllocations([&] { ConfigurationFromVelocity(model, q, velocity, motion); }), 0);
  EXPECT_EQ(CountAllocations([&] { DofPositions(kinematics, positions); }), 0);
  EXPECT_EQ(CountAllocations([&] { error.Update(kinematics, path); }), 0);
  EXPECT_EQ(CountAllocations([&] { error.Update(kinematics, views::Constant(q)); }), 0);
}

TEST_P(RealTimeTest, ConfigurationsWithDerivatives) {
  ExpectNoAllocationsInConfigurations<0>(model_, path_, velocity_and_rates_);
  ExpectNoAllocationsInConfigurations<1>(model_, path_, velocity_and_rates_);
  ExpectNoAllocationsInConfigurations<2>(model_, path_, velocity_and_rates_);
  ExpectNoAllocationsInConfigurations<3>(model_, path_, velocity_and_rates_);
}

/// For a number of derivatives.
template <int kOrder>
void ExpectNoAllocationsInKinematics(const RobotModel& model, const VectorX<5>& path) {
  const Frame& tool = model.FindFrame("tool");
  const Frame base = model.FindBody("0").id;
  const Vector6<Number<kOrder>> wrench = SomeMatrix(Time<kOrder>(kTime), 6, 1);
  Kinematics<kOrder> kinematics(model);
  FrameMotion<kOrder> motion(model, tool, base);
  CentroidalDynamics<kOrder> centroidal(model);
  MatrixWith<kOrder> matrix(6, model.nv());
  VectorWith<kOrder> torques = VectorWith<kOrder>::Zero(model.nv());
  EXPECT_EQ(CountAllocations([&] { kinematics.Update(path); }), 0);
  EXPECT_EQ(CountAllocations([&] { (void)kinematics.PoseOf(tool); }), 0);
  EXPECT_EQ(CountAllocations([&] { (void)kinematics.PoseOf(tool, base); }), 0);
  EXPECT_EQ(CountAllocations([&] { motion.Update(kinematics); }), 0);
  EXPECT_EQ(CountAllocations([&] { AddExternalWrench(kinematics, tool, wrench, torques); }), 0);
  EXPECT_EQ(CountAllocations([&] { centroidal.Update(kinematics); }), 0);
  EXPECT_EQ(CountAllocations([&] { (void)centroidal.CenterOfMass(); }), 0);
  EXPECT_EQ(CountAllocations([&] { (void)centroidal.PotentialEnergy(); }), 0);
  EXPECT_EQ(CountAllocations([&] { centroidal.CenterOfMassJacobian(matrix.topRows(3)); }), 0);
  EXPECT_EQ(CountAllocations([&] { centroidal.CentroidalMomentumMatrix(matrix); }), 0);
  EXPECT_EQ(CountAllocations([&] { centroidal.SpatialMomentumMatrix(matrix); }), 0);
}

TEST_P(RealTimeTest, Kinematics) {
  ExpectNoAllocationsInKinematics<0>(model_, path_);
  ExpectNoAllocationsInKinematics<1>(model_, path_);
  ExpectNoAllocationsInKinematics<2>(model_, path_);
  ExpectNoAllocationsInKinematics<3>(model_, path_);
  ExpectNoAllocationsInKinematics<4>(model_, path_);
}

TEST_P(RealTimeTest, MotionAsUsersDescribeIt) {
  Kinematics<0> kinematics(model_);
  Kinematics<1> first(model_);
  Kinematics<2> second(model_);
  Kinematics<3> third(model_);
  EXPECT_EQ(CountAllocations([&] { kinematics.Update(q_); }), 0);
  EXPECT_EQ(CountAllocations([&] { first.Update(q_, v_); }), 0);
  EXPECT_EQ(CountAllocations([&] { second.Update(q_, v_, a_); }), 0);
  EXPECT_EQ(CountAllocations([&] { second.Update(q_, views::WithDerivatives(v_, a_)); }), 0);
  EXPECT_EQ(CountAllocations([&] { third.Update(q_, velocity_and_rates_); }), 0);
  EXPECT_EQ(CountAllocations([&] { third.Update(views::Constant(q_)); }), 0);

  InverseDynamics torques(model_);
  InverseDynamics<1> torques_and_rates(model_);
  EXPECT_EQ(CountAllocations([&] { torques.Update(q_, v_, a_); }), 0);
  EXPECT_EQ(CountAllocations([&] { torques.Update(q_, views::WithDerivatives(v_, a_)); }), 0);
  EXPECT_EQ(CountAllocations([&] { torques_and_rates.Update(q_, velocity_and_rates_); }), 0);
}

/// For a number of derivatives.
template <int kOrder>
void ExpectNoAllocationsInDynamics(const RobotModel& model, const VectorX<5>& path) {
  Kinematics<kOrder + 1> kinematics(model);
  kinematics.Update(path);
  for (const auto factorization :
       {CoriolisFactorization::kChristoffel, CoriolisFactorization::kAdjoint,
        CoriolisFactorization::kMomentum, CoriolisFactorization::kRotational}) {
    DynamicMatrices<kOrder> dynamics(model, factorization);
    EXPECT_EQ(CountAllocations([&] { dynamics.Update(kinematics); }), 0);
  }
  InverseDynamics<kOrder> inverse_dynamics(model);
  EXPECT_EQ(CountAllocations([&] { inverse_dynamics.Update(path); }), 0);
}

TEST_P(RealTimeTest, Dynamics) {
  ExpectNoAllocationsInDynamics<0>(model_, path_);
  ExpectNoAllocationsInDynamics<1>(model_, path_);
  ExpectNoAllocationsInDynamics<2>(model_, path_);
  ExpectNoAllocationsInDynamics<3>(model_, path_);
}

TEST_P(RealTimeTest, CalculationsWithoutDerivatives) {
  const Kinematics<2> kinematics = KinematicsAt<2>(model_, path_);
  ForwardDynamics forward_dynamics(model_);
  Linearization linearization(model_);
  StateSpace system(model_.nv());
  JacobianPartials partials(model_, "tool");
  EXPECT_EQ(CountAllocations([&] { forward_dynamics.Update(kinematics, torques_); }), 0);
  EXPECT_EQ(CountAllocations([&] { forward_dynamics.Update(kinematics, torques_ - 2.0 * v_); }), 0);
  EXPECT_EQ(CountAllocations([&] { linearization.Update(kinematics); }), 0);
  EXPECT_EQ(CountAllocations([&] { system.Update(linearization); }), 0);
  EXPECT_EQ(CountAllocations([&] { partials.Update(kinematics); }), 0);

  Regressor regressor(model_);
  const VectorXd parameters = model_.InertialParameters();
  EXPECT_EQ(CountAllocations([&] { regressor.UpdateTorque(kinematics, v_, a_); }), 0);
  EXPECT_EQ(CountAllocations([&] { regressor.UpdateTorque(kinematics, 2.0 * v_, a_ - v_); }), 0);
  EXPECT_EQ(CountAllocations([&] { regressor.UpdateMomentum(kinematics); }), 0);
  EXPECT_EQ(CountAllocations([&] { regressor.UpdateGravity(kinematics); }), 0);
  EXPECT_EQ(CountAllocations([&] { regressor.UpdateCoriolisTransposed(kinematics); }), 0);
  EXPECT_EQ(CountAllocations([&] { torques_.noalias() = regressor.torque() * parameters; }), 0);
}

/// One object for every calculation.
class Calculations {
 public:
  explicit Calculations(const RobotModel& model)
      : kinematics_(model),
        tool_(model, "tool", "0"),
        centroidal_(model),
        inverse_dynamics_(model),
        forward_dynamics_(model),
        linearization_(model),
        system_(model.nv()),
        partials_(model, "tool"),
        regressor_(model),
        error_(model),
        neutral_(model.NeutralConfiguration()) {
    for (const auto factorization :
         {CoriolisFactorization::kChristoffel, CoriolisFactorization::kAdjoint,
          CoriolisFactorization::kMomentum, CoriolisFactorization::kRotational}) {
      dynamics_.emplace_back(model, factorization);
    }
  }

  /// Updates all of them for a motion, and returns their results.
  [[nodiscard]] std::vector<MatrixXd> ResultsFor(const VectorX<2>& path) {
    std::vector<MatrixXd> results;
    const auto add = [&](const MatrixXd& result) { results.push_back(result); };
    const auto add_with_rate = [&](const auto& result) {
      add(overdot::Value(result));
      add(overdot::Derivative<1>(result));
    };
    kinematics_.Update(path);
    tool_.Update(kinematics_);
    add_with_rate(tool_.pose.matrix());
    add_with_rate(tool_.jacobian);
    for (DynamicMatrices<1>& dynamics : dynamics_) {
      dynamics.Update(kinematics_);
      add_with_rate(dynamics.equation_of_motion().mass_matrix);
      add_with_rate(dynamics.equation_of_motion().coriolis_matrix);
      add_with_rate(dynamics.equation_of_motion().gravity_torques);
    }
    centroidal_.Update(kinematics_);
    MatrixWith<1> momentum(6, kinematics_.model().nv());
    centroidal_.CentroidalMomentumMatrix(momentum);
    add_with_rate(centroidal_.CenterOfMass());
    add_with_rate(momentum);
    inverse_dynamics_.Update(path);
    add(inverse_dynamics_.torques());
    const VectorXd v = overdot::Value(kinematics_.velocity());
    forward_dynamics_.Update(kinematics_, v);
    add(forward_dynamics_.acceleration());
    linearization_.Update(kinematics_);
    system_.Update(linearization_);
    add(linearization_.damping_matrix());
    add(linearization_.stiffness_matrix());
    add(system_.state_matrix());
    partials_.Update(kinematics_);
    for (const Matrix6X<double>& partial : partials_.partials()) add(partial);
    regressor_.UpdateTorque(kinematics_, v, v);
    regressor_.UpdateMomentum(kinematics_);
    regressor_.UpdateGravity(kinematics_);
    regressor_.UpdateCoriolisTransposed(kinematics_);
    add(regressor_.torque());
    add(regressor_.momentum());
    add(regressor_.gravity());
    add(regressor_.coriolis_transposed());
    error_.Update(kinematics_, views::Constant(neutral_));
    add_with_rate(error_.error());
    add_with_rate(error_.reference_velocity());
    return results;
  }

 private:
  Kinematics<2> kinematics_;
  FrameMotion<1> tool_;
  std::vector<DynamicMatrices<1>> dynamics_;
  CentroidalDynamics<1> centroidal_;
  InverseDynamics<> inverse_dynamics_;
  ForwardDynamics forward_dynamics_;
  Linearization linearization_;
  StateSpace system_;
  JacobianPartials partials_;
  Regressor regressor_;
  ConfigurationError<1> error_;
  VectorXd neutral_;
};

// An acceleration was always that of the first state elsewhere, because it was stored:
// https://github.com/robotology/idyntree/commit/5eec4d4
TEST_P(RealTimeTest, ResultsDoNotDependOnEarlierOnes) {
  const VectorX<2> path = SomeMotion(model_, Time<2>(kTime));
  Calculations used(model_);
  (void)used.ResultsFor(SomeMotion(model_, Time<2>(kTime), 1));
  EXPECT_EQ(used.ResultsFor(path), Calculations(model_).ResultsFor(path));
}

INSTANTIATE_TEST_SUITE_P(, RealTimeTest, testing::Values(0, kFirstRobotWithFollowers),
                         [](const testing::TestParamInfo<int>& test) {
                           return test.param == 0 ? "WithoutFollowers" : "WithFollowers";
                         });

}  // namespace
}  // namespace axode

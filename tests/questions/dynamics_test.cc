// Torques, forces and derivatives in docs/questions.md, which shows the code between "begin" and
// "end".
#include "test_support/is_near.h"
#include "tests/questions/arm.h"

#include <axode/mechanics/decoupled_equation_of_motion.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/robot/centroidal_dynamics.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/external_wrench.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/inertia.h>
#include <axode/robot/inverse_dynamics.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/linearization.h>
#include <axode/robot/model_operations.h>
#include <axode/robot/regressor.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <axode/urdf/urdf.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/transform.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <functional>
#include <numbers>
#include <random>
#include <thread>
#include <vector>

namespace {

using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Derivative;
using overdot::Value;
using questions::Arm;
using questions::RateAtZero;
using test_support::IsNear;

TEST(DynamicsTest, Torques) {
  const auto [model, q, v, a] = Arm();
  // begin torques
  axode::InverseDynamics inverse_dynamics(model);
  const VectorXd zero = VectorXd::Zero(model.nv());
  inverse_dynamics.Update(q, v, a);
  const VectorXd motion = inverse_dynamics.torques();  // M a + C v + g, for this motion
  inverse_dynamics.Update(q, v, zero);
  const VectorXd bias = inverse_dynamics.torques();  // C v + g, all that does not depend on a
  inverse_dynamics.Update(q, zero, zero);
  const VectorXd gravity = inverse_dynamics.torques();  // g, holds the robot where it is
  // end
  axode::Kinematics<1> kinematics(model);
  kinematics.Update(q, v);
  axode::DynamicMatrices dynamics(model);
  dynamics.Update(kinematics);
  const axode::EquationOfMotion<>& equation = dynamics.equation_of_motion();
  EXPECT_TRUE(IsNear(motion, equation.mass_matrix * a + bias, 1e-13));
  EXPECT_TRUE(IsNear(bias, equation.coriolis_matrix * v + gravity, 1e-13));
  // Virtual work: these torques are the slope of the potential energy
  for (int i = 0; i < model.nv(); ++i) {
    const VectorXd direction = VectorXd::Unit(model.nv(), i);
    const auto energy = [&](double t) {
      axode::Kinematics<0> other(model);
      other.Update((q + t * direction).eval());
      axode::CentroidalDynamics<0> robot(model);
      robot.Update(other);
      return VectorXd::Constant(1, robot.PotentialEnergy()).eval();
    };
    EXPECT_NEAR(gravity[i], RateAtZero(energy)(0, 0), 1e-9) << i;
  }
  // The same path with another speed
  const double c = 1.7;
  inverse_dynamics.Update(q, c * v, c * c * a);
  EXPECT_TRUE(IsNear(inverse_dynamics.torques(), gravity + c * c * (motion - gravity), 1e-12));
}

TEST(DynamicsTest, LoadThatComesAndGoes) {
  const auto [model, q, v, a] = Arm();
  const Vector3d center(0.0, 0.0, 0.05);
  const axode::Inertia load =
      axode::Inertia::FromCenterOfMass(2.0, center, Vector3d(0.004, 0.004, 0.002).asDiagonal());
  const axode::RobotModel loaded =
      axode::Attach(model, model.FindFrame("hand"),
                    axode::RobotBuilder("box").AddLink({.name = "box", .inertia = load}).Build());
  axode::InverseDynamics with_load(loaded);
  axode::InverseDynamics without_load(model);
  axode::Kinematics<1> kinematics(model);
  kinematics.Update(q, v);
  without_load.Update(q, v, a);
  VectorXd torques = without_load.torques();
  // begin load_by_regressor
  axode::Regressor regressor(model);
  const axode::Frame& hand = model.FindFrame("hand");
  const int index = model.body(hand.body).parameter_index;
  const axode::InertialParameters parameters = axode::MapInertia(hand.offset, load).Parameters();
  // In every cycle in which the hand holds the load
  regressor.UpdateTorque(kinematics, v, a);
  torques += regressor.torque().middleCols<10>(index) * parameters;
  // end
  with_load.Update(q, v, a);
  EXPECT_TRUE(IsNear(torques, with_load.torques(), 1e-13));

  const VectorXd zero = VectorXd::Zero(model.nv());
  without_load.Update(q, zero, zero);
  torques = without_load.torques();
  // begin load_as_force
  const Vector3d weight(0.0, 0.0, -2.0 * 9.81);
  const Vector3d lever = Value(kinematics.PoseOf(hand)).linear() * center;  // from the hand
  axode::Vector6<double> wrench;
  wrench << weight, lever.cross(weight);
  AddExternalWrench(kinematics, hand, -wrench, torques);  // what the motors need in addition
  // end
  with_load.Update(q, zero, zero);
  EXPECT_TRUE(IsNear(torques, with_load.torques(), 1e-13));
}

TEST(DynamicsTest, SimulationWithFriction) {
  const axode::RobotModel model = Arm().model;
  const VectorXd torques = VectorXd::Constant(7, 0.5);
  const VectorXd damping{{0.4, 0.4, 0.4, 0.4, 0.05, 0.05, 0.05}};
  const VectorXd friction{{0.3, 0.3, 0.3, 0.3, 0.02, 0.02, 0.02}};
  axode::Kinematics<1> kinematics(model);
  axode::ForwardDynamics forward_dynamics(model);
  const auto simulate = [&](double time_step) {
    VectorXd q = Arm().q;
    VectorXd v = VectorXd::Zero(7);
    for (int i = 0; i < std::lround(0.5 / time_step); ++i) {
      // begin losses
      // The function tanh avoids a jump of the dry friction at the velocity zero
      const VectorXd losses =
          damping.cwiseProduct(v) + friction.cwiseProduct((v / 0.01).array().tanh().matrix());
      // end
      // begin simulation
      kinematics.Update(q, v);
      forward_dynamics.Update(kinematics, torques - losses);
      v += time_step * forward_dynamics.acceleration();
      model.Integrate(q, v, time_step, q);
      // end
    }
    return q;
  };
  // The method of Euler, whose error shrinks with the time step
  const VectorXd coarse = simulate(1e-3) - simulate(5e-4);
  const VectorXd fine = simulate(5e-4) - simulate(2.5e-4);
  EXPECT_LT(coarse.norm(), 0.03);
  EXPECT_TRUE(IsNear(coarse, 2.0 * fine, 5e-4));
}

TEST(DynamicsTest, StrongDampingAndStiffSprings) {
  const axode::RobotModel model = Arm().model;
  const VectorXd rest = Arm().q;
  const VectorXd torques = VectorXd::Constant(7, 0.5);
  const VectorXd damping = VectorXd::Constant(7, 5.0);
  const double time_step = 1e-3;
  axode::Kinematics<1> kinematics(model);
  axode::DynamicMatrices dynamics(model);
  axode::ForwardDynamics forward_dynamics(model);
  const axode::EquationOfMotion<>& equation = dynamics.equation_of_motion();
  for (const double spring : {0.0, 1e6}) {
    const VectorXd stiffness = VectorXd::Constant(7, spring);
    VectorXd q = rest;
    VectorXd v = VectorXd::Zero(7);
    for (int i = 0; i < 1000; ++i) {
      kinematics.Update(q, v);
      dynamics.Update(kinematics);
      // begin implicit_step
      MatrixXd mass_matrix = equation.mass_matrix;
      mass_matrix.diagonal() += time_step * (damping + time_step * stiffness);
      const VectorXd acceleration = mass_matrix.llt().solve(
          torques - equation.coriolis_matrix * v - equation.gravity_torques -
          damping.cwiseProduct(v) - stiffness.cwiseProduct(q - rest + time_step * v));
      // end
      v += time_step * acceleration;
      model.Integrate(q, v, time_step, q);
    }
    EXPECT_LT(v.norm(), 10.0);
    if (spring > 0.0) {  // the springs carry the arm
      const VectorXd load = equation.gravity_torques - torques;
      EXPECT_TRUE(IsNear(stiffness.cwiseProduct(rest - q), load, 1e-3));
    }

    // Without them in the mass matrix, the velocity grows without a limit
    q = rest;
    v.setZero();
    for (int i = 0; i < 1000 && v.norm() < 1e3; ++i) {
      kinematics.Update(q, v);
      const VectorXd losses = damping.cwiseProduct(v) + stiffness.cwiseProduct(q - rest);
      forward_dynamics.Update(kinematics, torques - losses);
      v += time_step * forward_dynamics.acceleration();
      model.Integrate(q, v, time_step, q);
    }
    EXPECT_GT(v.norm(), 1e3) << spring;
  }
}

TEST(DynamicsTest, Drone) {
  const axode::Inertia frame = axode::Inertia::FromCenterOfMass(
      0.8, {0.01, 0.0, 0.02}, Vector3d(0.005, 0.006, 0.009).asDiagonal());
  const axode::Inertia load =
      axode::Inertia::FromCenterOfMass(0.2, {0.0, 0.0, -0.3}, 1e-4 * Matrix3d::Identity());
  const axode::RobotModel model =
      axode::RobotBuilder("drone")
          .AddLink({.name = "frame", .joint = axode::Joint::Free(), .inertia = frame})
          .AddLink({.name = "load",
                    .parent = "frame",
                    .joint = axode::Joint::Revolute(Vector3d::UnitY()),
                    .inertia = load})
          .Build();
  std::vector<axode::Pose<double>> propellers;
  propellers.reserve(4);
  for (const double turns : {0.0, 0.25, 0.5, 0.75}) {
    const Eigen::AngleAxisd turn(2.0 * std::numbers::pi * turns, Vector3d::UnitZ());
    propellers.emplace_back(turn * Eigen::Translation3d(0.15, 0.0, 0.03));
  }
  Eigen::Vector4d thrusts(2.0, 3.0, 1.0, 4.0);
  std::mt19937 generator(3);
  VectorXd q = model.RandomConfiguration(generator);
  const VectorXd v = VectorXd::Random(model.nv());
  axode::Kinematics<1> kinematics(model);
  kinematics.Update(q, v);
  axode::ForwardDynamics forward_dynamics(model);
  // begin propellers
  MatrixXd effect = MatrixXd::Zero(model.nv(), 4);  // of one newton from each propeller
  int column = 0;
  for (const axode::Pose<double>& propeller : propellers) {
    const double drag = column % 2 == 0 ? 0.02 : -0.02;  // neighbors turn in opposite directions
    const axode::Vector6<double> wrench{{0.0, 0.0, 1.0, 0.0, 0.0, drag}};
    effect.col(column++).head<6>() = axode::MapWrench(propeller, wrench);
  }
  // In every cycle
  forward_dynamics.Update(kinematics, effect * thrusts);
  // end
  VectorXd torques = VectorXd::Zero(model.nv());  // from the forces along the axes of the world
  for (Eigen::Index i = 0; i < 4; ++i) {
    const axode::Frame propeller(model.FindBody("frame").id,
                                 propellers[static_cast<std::size_t>(i)]);
    const Vector3d axis = Value(kinematics.PoseOf(propeller)).linear().col(2);
    axode::Vector6<double> wrench;
    wrench << thrusts[i] * axis, (i % 2 == 0 ? 0.02 : -0.02) * thrusts[i] * axis;
    AddExternalWrench(kinematics, propeller, wrench, torques);
  }
  EXPECT_TRUE(IsNear(effect * thrusts, torques, 1e-12));

  // It hovers if the thrusts carry its weight
  axode::InverseDynamics inverse_dynamics(model);
  const VectorXd zero = VectorXd::Zero(model.nv());
  q = model.NeutralConfiguration();
  inverse_dynamics.Update(q, zero, zero);
  thrusts = effect.colPivHouseholderQr().solve(inverse_dynamics.torques());
  EXPECT_NEAR(thrusts.sum(), 9.81, 1e-12);
  const auto acceleration = [&](const VectorXd& configuration) {
    kinematics.Update(configuration, zero);
    forward_dynamics.Update(kinematics, effect * thrusts);
    return VectorXd(forward_dynamics.acceleration());
  };
  EXPECT_TRUE(IsNear(acceleration(q), zero, 1e-11));

  // The effect does not depend on the configuration, so the matrix A of an LQR is that of the model
  axode::StateSpace system(model.nv());
  system.Update(axode::Linearization(model));
  for (int i = 0; i < model.nv(); ++i) {
    const MatrixXd rate = RateAtZero([&](double t) {
      VectorXd moved(model.nq());
      model.Integrate(q, VectorXd::Unit(model.nv(), i), t, moved);
      return acceleration(moved);
    });
    EXPECT_TRUE(IsNear(system.state_matrix().col(i).tail(model.nv()), rate, 1e-7)) << i;
  }
}

// The center of mass moved although nothing pushed: https://stackoverflow.com/questions/64513713
TEST(DynamicsTest, RobotInSpace) {
  const axode::RobotModel model =
      axode::LoadUrdf("humanoid.urdf", {.root_joint = axode::Joint::Free()});
  const int num_joints = model.nv() - 6;
  std::mt19937 generator(5);
  VectorXd v = VectorXd::Random(model.nv());
  axode::Kinematics<1> kinematics(model);
  axode::DynamicMatrices dynamics(model);
  kinematics.Update(model.RandomConfiguration(generator), v);
  dynamics.Update(kinematics);
  // begin drifting_base
  axode::DecoupledEquationOfMotion decoupled(model.nv());
  // In every cycle, after dynamics.Update(kinematics)
  decoupled.Update(dynamics.equation_of_motion());
  v.head<6>() = -Value(decoupled.connection()) * v.tail(num_joints);
  // end
  axode::CentroidalDynamics<0> centroidal(model);
  centroidal.Update(kinematics);
  MatrixXd momentum_matrix(6, model.nv());
  centroidal.CentroidalMomentumMatrix(momentum_matrix);
  EXPECT_TRUE(IsNear(momentum_matrix * v, VectorXd::Zero(6), 1e-12));
  EXPECT_GT(v.head<6>().norm(), 0.1);
}

TEST(DynamicsTest, ForceOnTheHand) {
  const axode::RobotModel model = Arm().model;
  VectorXd q = Arm().q;
  VectorXd v = VectorXd::Zero(7);
  const axode::Vector6<double> applied{{3.0, -5.0, 8.0, 0.2, -0.4, 0.1}};
  axode::Kinematics<1> kinematics(model);
  axode::DynamicMatrices dynamics(model);
  axode::FrameMotion<0> hand(model, "hand");
  kinematics.Update(q, v);
  dynamics.Update(kinematics);
  hand.Update(kinematics);
  const axode::EquationOfMotion<>& equation = dynamics.equation_of_motion();
  const VectorXd measured_torques = equation.gravity_torques - hand.jacobian.transpose() * applied;
  // begin force_at_rest
  const VectorXd difference = equation.gravity_torques - measured_torques;  // equal to Jᵀ [f; n]
  const axode::Vector6<double> wrench =
      hand.jacobian.transpose().colPivHouseholderQr().solve(difference);
  // end
  EXPECT_TRUE(IsNear(wrench, applied, 1e-12));

  // The same force while the arm moves
  axode::ForwardDynamics forward_dynamics(model);
  const double time_step = 1e-3;
  // begin observer
  const double rate = 100.0;                     // of the observer, in 1/s
  VectorXd momentum = equation.mass_matrix * v;  // that the model expects
  // end
  for (int i = 0; i < 1000; ++i) {
    kinematics.Update(q, v);
    dynamics.Update(kinematics);
    hand.Update(kinematics);
    const VectorXd torques = equation.gravity_torques -
                             40.0 * equation.mass_matrix.diagonal().cwiseProduct(v) +
                             std::sin(2e-3 * i) * VectorXd::Constant(7, 0.05);
    // begin observer_cycle
    const VectorXd external =
        rate * (equation.mass_matrix * v - momentum);  // the estimate of Jᵀ [f; n]
    momentum += time_step * (torques + equation.coriolis_matrix.transpose() * v -
                             equation.gravity_torques + external);
    // end
    VectorXd all_torques = torques;
    AddExternalWrench(kinematics, model.FindFrame("hand"), applied, all_torques);
    if (i > 100) {
      EXPECT_LT((external - (all_torques - torques)).norm(), 0.1) << i;
    }
    forward_dynamics.Update(kinematics, all_torques);
    v += time_step * forward_dynamics.acceleration();
    model.Integrate(q, v, time_step, q);
  }
  EXPECT_GT(v.norm(), 0.01);
}

TEST(DynamicsTest, ForceSensorInFrontOfATool) {
  const auto [model, q, v, a] = Arm();
  const Vector3d center(0.02, -0.01, 0.05);
  const Matrix3d moments = Vector3d(0.004, 0.005, 0.002).asDiagonal();
  const axode::Inertia inertia = axode::Inertia::FromCenterOfMass(2.0, center, moments);
  const axode::Frame& sensor = model.FindFrame("hand");
  axode::Kinematics<2> kinematics(model);
  kinematics.Update(q, v, a);
  // begin force_sensor
  const axode::Joint free = axode::Joint::Free();
  const axode::RobotModel tool = axode::RobotBuilder("tool")
                                     .AddLink({.name = "tool", .joint = free, .inertia = inertia})
                                     .Build();
  axode::InverseDynamics at_sensor(tool);
  // In every cycle, after the update of a Kinematics<2>
  const axode::Pose<overdot::Number<2>> pose = kinematics.PoseOf(sensor);
  const axode::Vector6<overdot::Number<1>> twist = axode::BodyTwist(pose);
  at_sensor.Update(free.ConfigurationFromPose(Value(pose)), Value(twist), Derivative<1>(twist));
  const VectorXd expected = at_sensor.torques();  // [f; n] along the axes of the sensor
  // end
  // The laws of Newton and Euler along the axes of the tool
  const Eigen::Vector3<overdot::Number<2>> path = axode::MapPoint(pose, overdot::Constant(center));
  const Vector3d force =
      2.0 * Value(pose).linear().transpose() * (Derivative<2>(path) + Vector3d(0.0, 0.0, 9.81));
  const Vector3d omega = Value(twist).tail<3>();
  const Vector3d moment =
      moments * Derivative<1>(twist).tail<3>() + omega.cross(moments * omega) + center.cross(force);
  EXPECT_TRUE(IsNear(expected.head<3>(), force, 1e-13));
  EXPECT_TRUE(IsNear(expected.tail<3>(), moment, 1e-13));
}

TEST(DynamicsTest, DerivativesForAnOptimization) {
  const auto [model, q, v, a] = Arm();
  // begin linearization
  axode::Kinematics<2> kinematics(model);
  axode::Linearization linearization(model);
  axode::StateSpace system(model.nv());
  // In every step of the optimization
  kinematics.Update(q, v, a);
  linearization.Update(kinematics);  // of the inverse dynamics: M, D and K
  system.Update(linearization);      // of the forward dynamics: A and B
  // end
  axode::InverseDynamics inverse_dynamics(model);
  inverse_dynamics.Update(q, v, a);
  const VectorXd torques = inverse_dynamics.torques();
  for (int i = 0; i < 7; ++i) {
    const VectorXd direction = VectorXd::Unit(7, i);
    const auto acceleration = [&](double by_q, double by_v, double by_torque) {
      axode::Kinematics<1> other(model);
      axode::ForwardDynamics forward_dynamics(model);
      other.Update((q + by_q * direction).eval(), (v + by_v * direction).eval());
      forward_dynamics.Update(other, torques + by_torque * direction);
      return VectorXd(forward_dynamics.acceleration());
    };
    const MatrixXd state_matrix = system.state_matrix().bottomRows(7);
    const MatrixXd by_q = RateAtZero([&](double t) { return acceleration(t, 0.0, 0.0); });
    EXPECT_TRUE(IsNear(state_matrix.col(i), by_q, 1e-6)) << i;
    const MatrixXd by_v = RateAtZero([&](double t) { return acceleration(0.0, t, 0.0); });
    EXPECT_TRUE(IsNear(state_matrix.col(7 + i), by_v, 1e-6)) << i;
    const MatrixXd by_torque = RateAtZero([&](double t) { return acceleration(0.0, 0.0, t); });
    EXPECT_TRUE(IsNear(system.input_matrix().bottomRows(7).col(i), by_torque, 1e-6)) << i;
  }
  // At rest, the stiffness is the gradient of the torques of gravity
  const VectorXd zero = VectorXd::Zero(7);
  kinematics.Update(q, zero, zero);
  linearization.Update(kinematics);
  for (int i = 0; i < 7; ++i) {
    const auto gravity = [&](double t) {
      inverse_dynamics.Update((q + t * VectorXd::Unit(7, i)).eval(), zero, zero);
      return VectorXd(inverse_dynamics.torques());
    };
    EXPECT_TRUE(IsNear(linearization.stiffness_matrix().col(i), RateAtZero(gravity), 1e-9)) << i;
  }
}

TEST(DynamicsTest, SeveralThreads) {
  // begin threads
  const axode::RobotModel model = axode::LoadUrdf("arm.urdf");
  const auto work = [&model](const VectorXd& q, double& height) {
    axode::Kinematics<0> kinematics(model);  // one for each thread
    kinematics.Update(q);
    height = kinematics.PoseOf(model.FindFrame("hand")).translation().z();
  };
  // end
  std::vector<double> heights(4);
  std::vector<std::thread> threads;
  for (std::size_t i = 0; i < heights.size(); ++i) {
    threads.emplace_back(work, VectorXd::Constant(7, 0.1 * static_cast<double>(i)),
                         std::ref(heights[i]));
  }
  for (std::thread& thread : threads) thread.join();
  for (std::size_t i = 0; i < heights.size(); ++i) {
    double expected = 0.0;
    work(VectorXd::Constant(7, 0.1 * static_cast<double>(i)), expected);
    EXPECT_EQ(heights[i], expected);
  }
}

}  // namespace

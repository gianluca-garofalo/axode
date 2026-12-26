/// @file
/// Robots for the tests, and how they move.
#ifndef AXODE_ROBOT_TESTS_SAMPLE_ROBOTS_H_
#define AXODE_ROBOT_TESTS_SAMPLE_ROBOTS_H_

#include "test_support/samples.h"

#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/types.h>
#include <axode/robot/configuration.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/inertia.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/model_operations.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <string>
#include <vector>

namespace axode {

inline constexpr double kTime = 0.3;
/// Every kind of joint is at the root of one of the first ten robots of `SomeRobot`. In the other
/// ones, some joints follow others.
inline constexpr int kNumRobots = 15;
inline constexpr int kFirstRobotWithFollowers = 10;

/// The ten kinds of joints in turns, with any axis, point and scale.
[[nodiscard]] inline Joint SomeJoint(int kind, int seed) {
  const Eigen::Matrix3d x = test_support::SomeMatrix(0.0, 3, 3, seed);
  switch (kind % 10) {
    case 0: return Joint::Free();
    case 1: return Joint::Revolute(x.col(0), x.col(1));
    case 2: return Joint::Spherical(x.col(0));
    case 3: return Joint::Prismatic(x.col(0));
    case 4: return Joint::Fixed();
    case 5: return Joint::Universal(x.col(0), x.col(1), x.col(2));
    case 6: return Joint::Helical(x.col(0), 0.3, x.col(1));
    case 7: return Joint::Planar(x.col(0));
    case 8: return Joint::Screws(test_support::SomeMatrix(0.0, 6, 3, seed));
    default: return Joint::Revolute(Eigen::Vector3d::UnitY());
  }
}

/// The inertia of a body that has no special shape.
[[nodiscard]] inline Inertia SomeInertia(int seed) {
  const Eigen::Matrix4d x = test_support::SomeMatrix(0.0, 4, 4, seed);
  return Inertia::FromPseudoInertia(x * x.transpose());
}

/// The links of a robot with all kinds of joints. They have long chains with a few branches, and
/// different kinds of joints at the root for different seeds. They are called `0`, `1` and so on.
///
/// Beginning with `kFirstRobotWithFollowers`, the joints with one degree of freedom follow each
/// other. The one that moves on its own is the first of them if the seed is even, and otherwise the
/// last.
[[nodiscard]] inline std::vector<Link> SomeLinks(int seed, int num_bodies = 10) {
  std::vector<Link> links;
  for (int i = 0; i < num_bodies; ++i) {
    const int parent = std::max(i - 1 - (i * seed) % 3, -1);
    links.push_back({.name = std::to_string(i),
                     .parent = parent < 0 ? "world" : std::to_string(parent),
                     .joint = SomeJoint(i + seed, 10 * seed + i),
                     .placement = test_support::SomePose(0.0, 10 * seed + i),
                     .inertia = SomeInertia(10 * seed + i)});
  }
  if (seed < kFirstRobotWithFollowers) return links;
  Link* previous = nullptr;
  for (Link& link : links) {
    if (link.joint.nv() != 1) continue;
    if (previous != nullptr) {
      Link& follower = seed % 2 == 0 ? link : *previous;
      const Link& leader = seed % 2 == 0 ? *previous : link;
      follower.mimic = {.joint = leader.name + "_joint", .multiplier = -0.7, .offset = 0.4};
    }
    previous = &link;
  }
  return links;
}

/// The robot that consists of `SomeLinks`.
[[nodiscard]] inline RobotModel SomeRobot(int seed, int num_bodies = 10) {
  RobotBuilder builder("robot " + std::to_string(seed));
  for (const Link& link : SomeLinks(seed, num_bodies)) builder.AddLink(link);
  builder.AddFrame("tool", std::to_string(num_bodies - 1), test_support::SomePose(0.0, seed));
  return builder.Build();
}

/// Robots with two degrees of freedom, where the masses that are moved by the second one are on the
/// axes of their joints. It has no other inertia than the given one, but the formulas add rounding
/// errors to it.
[[nodiscard]] inline std::vector<RobotModel> RobotsWithMassOnAnAxis(int seed, double inertia) {
  const Eigen::Matrix3d x = test_support::SomeMatrix(0.0, 3, 3, seed);
  const Pose<double> placement = test_support::SomePose(0.0, seed + 1);
  const auto robot_with = [&](const Joint& joint, const Eigen::Vector3d& center) {
    return RobotBuilder("robot")
        .AddLink({.name = "a",
                  .joint = SomeJoint(1, seed),
                  .placement = test_support::SomePose(0.0, seed),
                  .inertia = SomeInertia(seed)})
        .AddLink({.name = "b",
                  .parent = "a",
                  .joint = joint,
                  .placement = placement,
                  .inertia = Inertia::FromCenterOfMass(2.0, center,
                                                       inertia * Eigen::Matrix3d::Identity())});
  };
  const Eigen::Vector3d axis = x.col(0).normalized();
  const Eigen::Vector3d point = x.col(1);
  const Eigen::Vector3d to_first_link = placement.linear().transpose() * placement.translation();
  return {robot_with(Joint::Revolute(axis, point), point + axis).Build(),
          robot_with(Joint::Revolute(to_first_link), Eigen::Vector3d::Zero()).Build(),
          robot_with(Joint::Revolute(axis, point), point + axis)
              .AddLink({.name = "c",
                        .parent = "a",
                        .joint = Joint::Revolute(axis),
                        .placement = test_support::SomePose(0.0, seed + 2),
                        .inertia = Inertia::FromCenterOfMass(3.0, -2.0 * axis,
                                                             inertia * Eigen::Matrix3d::Identity()),
                        .mimic = {.joint = "b_joint", .multiplier = -2.0}})
              .Build()};
}

/// The same robot at a place far away from the origin of the world. The positions of its bodies
/// have errors of about 1e-10 m there, but they are not relevant for the dynamics.
[[nodiscard]] inline RobotModel MoveFarAway(const RobotModel& model) {
  const Pose<double> far_away(Eigen::Translation3d(1e6, -2e6, 3e6));
  return Attach(RobotModel(), Frame(BodyId::kWorld, far_away), model);
}

/// A smooth motion of a robot, for any type of time. The quaternions do not have the length one.
template <typename Time>
[[nodiscard]] Eigen::VectorX<Time> SomeMotion(const RobotModel& model, const Time& t,
                                              int seed = 0) {
  Eigen::VectorX<Time> q = test_support::SomeMatrix(t, model.nq(), 1, seed);
  for (const Body& body : model.bodies()) {
    const Joint::Type type = body.joint.type();
    if (type == Joint::Type::kSpherical) q[body.q_index] += 3.0;
    if (type == Joint::Type::kFree) q[body.q_index + 3] += 3.0;
  }
  return q;
}

/// Velocity of a robot, with one time derivative less than the configuration.
template <int kOrder>
[[nodiscard]] VectorWith<kOrder - 1> VelocityOf(const RobotModel& model,
                                                const overdot::VectorX<kOrder>& q) {
  VectorWith<kOrder - 1> v(model.nv());
  Velocity(model, q, v);
  return v;
}

/// The configuration that is reached with the velocity `v` after one unit of time.
[[nodiscard]] inline Eigen::VectorXd Integrated(const RobotModel& model, const Eigen::VectorXd& q,
                                                const Eigen::VectorXd& v) {
  Eigen::VectorXd result(model.nq());
  model.Integrate(q, v, 1.0, result);
  return result;
}

/// The same configuration with quaternions of unit length.
[[nodiscard]] inline Eigen::VectorXd Normalized(const RobotModel& model, Eigen::VectorXd q) {
  model.Normalize(q);
  return q;
}

/// Kinematics after `Update(motion...)`.
template <int kOrder, typename... Motion>
[[nodiscard]] Kinematics<kOrder> KinematicsAt(const RobotModel& model, const Motion&... motion) {
  Kinematics<kOrder> kinematics(model);
  kinematics.Update(motion...);
  return kinematics;
}

/// Kinematics of a robot that moves as in `SomeMotion`.
template <int kOrder>
[[nodiscard]] Kinematics<kOrder> KinematicsOf(const RobotModel& model) {
  return KinematicsAt<kOrder>(model, SomeMotion(model, overdot::Time<kOrder>(kTime)));
}

/// The motion of a frame after its update.
template <int kOrder>
[[nodiscard]] FrameMotion<kOrder> MotionOf(const Kinematics<kOrder>& kinematics, const Frame& frame,
                                           const Frame& reference = BodyId::kWorld) {
  FrameMotion<kOrder> motion(kinematics.model(), frame, reference);
  motion.Update(kinematics);
  return motion;
}

/// The matrices after their update.
template <int kOrder>
[[nodiscard]] DynamicMatrices<kOrder> DynamicsAt(
    const Kinematics<kOrder + 1>& kinematics,
    CoriolisFactorization factorization = CoriolisFactorization::kChristoffel) {
  DynamicMatrices<kOrder> dynamics(kinematics.model(), factorization);
  dynamics.Update(kinematics);
  return dynamics;
}

/// Equation of motion of a robot that moves as in `SomeMotion`.
template <int kOrder>
[[nodiscard]] EquationOfMotion<kOrder> EquationOf(
    const RobotModel& model,
    CoriolisFactorization factorization = CoriolisFactorization::kChristoffel) {
  return DynamicsAt<kOrder>(KinematicsOf<kOrder + 1>(model), factorization).equation_of_motion();
}

}  // namespace axode

#endif  // AXODE_ROBOT_TESTS_SAMPLE_ROBOTS_H_

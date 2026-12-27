// Inverse kinematics and control in docs/questions.md, which shows the code between "begin" and
// "end".
#include "test_support/is_near.h"
#include "tests/questions/arm.h"

#include <axode/control/damping_design.h>
#include <axode/control/tracking_control.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/external_wrench.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/inertia.h>
#include <axode/robot/inverse_dynamics.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/model_operations.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/interpolate.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/rotation.h>
#include <axode/spatial/types.h>
#include <axode/urdf/urdf.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/transform.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <deque>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;
using overdot::Derivative;
using overdot::Value;
using questions::Arm;
using test_support::IsNear;

axode::Pose<double> PoseOfHand(const axode::RobotModel& model, const VectorXd& q) {
  axode::Kinematics<0> kinematics(model);
  kinematics.Update(q);
  return kinematics.PoseOf(model.FindFrame("hand"));
}

/// An arm whose joints turn about an axis (x, y, z) or slide along it (X, Y, Z).
axode::RobotModel ArmWith(std::string_view joints) {
  const axode::Pose<double> link(Eigen::Translation3d(0.3, 0.0, 0.1));
  axode::RobotBuilder builder("arm");
  std::string parent = "world";
  for (const char letter : joints) {
    const bool slides = letter < 'a';
    const Vector3d axis = Vector3d::Unit(letter - (slides ? 'X' : 'x'));
    const std::string name = parent + letter;
    builder.AddLink({.name = name,
                     .parent = parent,
                     .joint = slides ? axode::Joint::Prismatic(axis) : axode::Joint::Revolute(axis),
                     .placement = link,
                     .limits = {{.lower = slides ? 0.0 : -2.5, .upper = slides ? 0.3 : 2.5}}});
    parent = name;
  }
  return builder.AddFrame("hand", parent, link).Build();
}

/// Arms with three to seven joints. The one with six joints is a gantry with a wrist.
std::vector<axode::RobotModel> ArmsWithThreeToSevenJoints() {
  return {ArmWith("yzy"), ArmWith("zyXy"), ArmWith("zyXyx"), ArmWith("XYZxyz"), Arm().model};
}

/// Close to the middle of the limits. Exactly there, many arms are stretched out.
VectorXd MiddleOfLimits(const axode::RobotModel& model) {
  return (0.5 * (model.limits().lower + model.limits().upper)).array() + 0.1;
}

/// The velocities of an arm with seven joints that do not move its hand are multiples of this one.
VectorXd ElbowMotion(const axode::RobotModel& model, const VectorXd& q) {
  axode::Kinematics<0> kinematics(model);
  axode::FrameMotion<0> hand(model, "hand");
  kinematics.Update(q);
  hand.Update(kinematics);
  return Eigen::FullPivLU<MatrixXd>(hand.jacobian).kernel().col(0).normalized();
}

bool IsWithinLimits(const axode::RobotModel& model, const VectorXd& q) {
  return (q.array() >= model.limits().lower.array()).all() &&
         (q.array() <= model.limits().upper.array()).all();
}

// begin inverse_kinematics
/// Returns nothing if the goal is out of reach, or if the search gets stuck on the way.
std::optional<VectorXd> FindConfiguration(const axode::RobotModel& model, const axode::Frame& frame,
                                          const axode::Pose<double>& goal, VectorXd q,
                                          double tolerance = 1e-9) {
  const VectorXd& lower = model.limits().lower;
  const VectorXd& upper = model.limits().upper;
  axode::Kinematics<0> kinematics(model);
  axode::FrameMotion<0> motion(model, frame);
  axode::TrackingTask<0> task(6, model.nv());
  for (int i = 0; i < 100; ++i) {
    kinematics.Update(q);
    motion.Update(kinematics);
    task.Clear();
    TrackPose(motion, overdot::Constant(goal), task);
    const VectorXd error = task.error();
    if (error.norm() < tolerance) return q;
    // A joint at its limit rests while the error pushes it outward
    MatrixXd j = task.jacobian();
    const VectorXd pushed = (q - j.transpose() * error).cwiseMax(lower).cwiseMin(upper);
    j = j * (pushed.array() != q.array()).cast<double>().matrix().asDiagonal();
    // Damped least squares. The damping vanishes close to the goal.
    MatrixXd a = j * j.transpose();
    a.diagonal().array() += 1e-9 + 1e-2 * error.squaredNorm();
    VectorXd step = -j.transpose() * a.llt().solve(error);
    step *= std::min(1.0, 0.5 / step.cwiseAbs().maxCoeff());  // at most half a radian
    q = (q + step).cwiseMax(lower).cwiseMin(upper);
  }
  return std::nullopt;
}
// end

TEST(InverseKinematicsTest, Pose) {
  constexpr int kNumGoals = 40;
  std::mt19937 generator(7);
  for (const axode::RobotModel& model : ArmsWithThreeToSevenJoints()) {
    const axode::Frame& hand = model.FindFrame("hand");
    const VectorXd start = MiddleOfLimits(model);
    int num_found_at_once = 0;
    int num_found = 0;
    for (int i = 0; i < kNumGoals; ++i) {
      const axode::Pose<double> goal = PoseOfHand(model, model.RandomConfiguration(generator));
      if (FindConfiguration(model, hand, goal, start)) ++num_found_at_once;
      // begin several_starts
      std::optional<VectorXd> q = FindConfiguration(model, hand, goal, start);
      for (int attempt = 0; !q && attempt < 20; ++attempt) {
        q = FindConfiguration(model, hand, goal, model.RandomConfiguration(generator));
      }
      // end
      if (!q) continue;
      ++num_found;
      EXPECT_TRUE(IsNear(PoseOfHand(model, *q).matrix(), goal.matrix(), 1e-8)) << i;
      EXPECT_TRUE(IsWithinLimits(model, *q)) << i;
    }
    EXPECT_GE(num_found_at_once, kNumGoals / 2) << model.nv() << " joints";
    EXPECT_GE(num_found, kNumGoals - 3) << model.nv() << " joints";  // other starts find the rest
    axode::Pose<double> too_far = axode::Pose<double>::Identity();
    too_far.translation() = Vector3d(5.0, 0.0, 0.0);
    EXPECT_FALSE(FindConfiguration(model, hand, too_far, start));
  }
}

// The step for a goal that is out of reach has to be small enough for the curvature of the motion:
// https://stackoverflow.com/questions/21373012
TEST(InverseKinematicsTest, GoalOutOfReach) {
  const axode::RobotModel model = Arm().model;
  axode::Kinematics<0> kinematics(model);
  axode::FrameMotion<0> motion(model, "hand");
  axode::TrackingTask<0> task(3, model.nv());
  const Vector3d shoulder(0.0, 0.0, 0.3);
  const Vector3d direction = Vector3d(1.0, -2.0, 1.5).normalized();
  VectorXd q = VectorXd::Constant(7, 0.3);
  for (int i = 0; i < 100; ++i) {
    kinematics.Update(q);
    motion.Update(kinematics);
    task.Clear();
    TrackPoint(motion, overdot::Constant(Vector3d(shoulder + 2.0 * direction)), task);
    const VectorXd error = task.error();
    const MatrixXd j = task.jacobian();
    MatrixXd a = j * j.transpose();
    // begin out_of_reach
    a.diagonal().array() += 1e-9 + 0.5 * error.norm();
    // end
    const VectorXd step = -j.transpose() * a.llt().solve(error);
    q += step * std::min(1.0, 0.5 / step.cwiseAbs().maxCoeff());
  }
  // The arm points at the goal, and the parts behind its shoulder are 0.88 m long
  EXPECT_TRUE(IsNear(motion.pose.translation(), shoulder + 0.88 * direction, 1e-8));
}

TEST(InverseKinematicsTest, RobotWithAFreeBase) {
  const axode::RobotModel model =
      axode::LoadUrdf("humanoid.urdf", {.root_joint = axode::Joint::Free()});
  const std::array names = {"pelvis", "left_foot", "right_foot"};
  axode::Kinematics<0> kinematics(model);
  axode::TrackingTask<0> task(18, model.nv());
  VectorXd start = model.NeutralConfiguration();
  for (const std::string side : {"left_", "right_"}) {
    model.SetJointPosition(side + "hip_pitch", -0.5, start);
    model.SetJointPosition(side + "knee", 1.0, start);
    model.SetJointPosition(side + "ankle_pitch", -0.5, start);
  }
  // The pelvis moves and turns, and the feet stay on the ground
  const VectorXd motion = VectorXd::Unit(model.nv(), 0) * 0.05 -
                          VectorXd::Unit(model.nv(), 2) * 0.1 + VectorXd::Unit(model.nv(), 5) * 0.2;
  VectorXd elsewhere = start;
  model.Integrate(start, motion, 1.0, elsewhere);
  std::vector<axode::Pose<double>> goals;
  for (const std::string name : names) {
    kinematics.Update(name == "pelvis" ? elsewhere : start);
    goals.push_back(kinematics.PoseOf(model.FindFrame(name)));
  }
  VectorXd q = start;
  for (int i = 0; i < 10; ++i) {
    kinematics.Update(q);
    task.Clear();
    for (std::size_t k = 0; k < names.size(); ++k) {
      axode::FrameMotion<0> frame(model, names[k]);
      frame.Update(kinematics);
      TrackPose(frame, overdot::Constant(goals[k]), task);
    }
    const MatrixXd j = task.jacobian();
    const VectorXd step = -j.completeOrthogonalDecomposition().solve(VectorXd(task.error()));
    model.Integrate(q, step, 1.0, q);
  }
  EXPECT_LT(task.error().norm(), 1e-12);
  EXPECT_TRUE(IsNear(q.head<7>(), elsewhere.head<7>(), 1e-12));
}

/// The same search for the place and the direction of a tool, or for its place only if the arm has
/// too few joints. The arm stays close to a posture.
std::optional<VectorXd> FindTool(const axode::RobotModel& model, const Vector3d& position,
                                 const Vector3d& direction, const VectorXd& posture, VectorXd q) {
  const VectorXd& lower = model.limits().lower;
  const VectorXd& upper = model.limits().upper;
  axode::Kinematics<0> kinematics(model);
  axode::FrameMotion<0> motion(model, "hand");
  axode::TrackingTask<0> task(5, model.nv());
  for (int i = 0; i < 100; ++i) {
    kinematics.Update(q);
    motion.Update(kinematics);
    if (model.nv() < 6) {
      task.Clear();
      TrackPoint(motion, overdot::Constant(position), task);
    } else {
      // begin point_and_direction
      task.Clear();
      TrackPoint(motion, overdot::Constant(position), task);
      TrackDirection(motion, Vector3d::UnitZ(), overdot::Constant(direction), task);
      // end
    }
    const VectorXd error = task.error();
    if (error.norm() < 1e-9) return q;
    MatrixXd j = task.jacobian();
    const VectorXd pushed = (q - j.transpose() * error).cwiseMax(lower).cwiseMin(upper);
    j = j * (pushed.array() != q.array()).cast<double>().matrix().asDiagonal();
    MatrixXd a = j * j.transpose();
    a.diagonal().array() += 1e-9 + 1e-2 * error.squaredNorm();
    VectorXd step = -j.transpose() * a.llt().solve(error);
    // begin posture
    // What is left of the motion towards a posture if it must not move the hand. The second half of
    // the search does without it, so that it cannot keep the hand from its goal.
    if (i < 50) {
      const VectorXd wish = 0.5 * (posture - q);
      step += wish - j.completeOrthogonalDecomposition().solve(j * wish);
    }
    // end
    step *= std::min(1.0, 0.5 / step.cwiseAbs().maxCoeff());
    q = (q + step).cwiseMax(lower).cwiseMin(upper);
  }
  return std::nullopt;
}

// With such lines for the posture, the hand once stopped next to its goal, so that nothing was found
TEST(InverseKinematicsTest, PointAndDirection) {
  constexpr int kNumGoals = 40;
  std::mt19937 generator(7);
  for (const axode::RobotModel& model : ArmsWithThreeToSevenJoints()) {
    const VectorXd posture = MiddleOfLimits(model);
    int num_found_at_once = 0;
    int num_found = 0;
    for (int i = 0; i < kNumGoals; ++i) {
      const axode::Pose<double> goal = PoseOfHand(model, model.RandomConfiguration(generator));
      const Vector3d position = goal.translation();
      const Vector3d direction = goal.linear().col(2);
      std::optional<VectorXd> q = FindTool(model, position, direction, posture, posture);
      if (q) ++num_found_at_once;
      for (int attempt = 0; !q && attempt < 20; ++attempt) {
        q = FindTool(model, position, direction, posture, model.RandomConfiguration(generator));
      }
      if (!q) continue;
      ++num_found;
      const axode::Pose<double> hand = PoseOfHand(model, *q);
      EXPECT_TRUE(IsNear(hand.translation(), position, 1e-8)) << i;
      if (model.nv() >= 6) {
        EXPECT_TRUE(IsNear(hand.linear().col(2), direction, 1e-8)) << i;
      }
      EXPECT_TRUE(IsWithinLimits(model, *q)) << i;
    }
    EXPECT_GE(num_found_at_once, kNumGoals / 2) << model.nv() << " joints";
    EXPECT_GE(num_found, kNumGoals - 3) << model.nv() << " joints";
  }

  // By moving its elbow, the arm cannot come closer to the posture
  const auto [model, start, unused_v, unused_a] = Arm();
  const VectorXd posture = VectorXd::Constant(7, 0.2);
  const VectorXd q = FindTool(model, Vector3d(0.4, 0.2, 0.5), -Vector3d::UnitZ(), posture, start)
                         .value_or(VectorXd::Zero(7));
  EXPECT_LT(std::abs(ElbowMotion(model, q).dot(posture - q)), 1e-3);
}

/// The hand goes to the position of the goal, and turns as far as possible.
void SearchClosest(const axode::RobotModel& model, const axode::Pose<double>& goal, VectorXd q,
                   double& smallest, VectorXd& closest) {
  const VectorXd& lower = model.limits().lower;
  const VectorXd& upper = model.limits().upper;
  axode::Kinematics<0> kinematics(model);
  axode::FrameMotion<0> motion(model, "hand");
  axode::TrackingTask<0> task(6, model.nv());
  for (int i = 0; i < 100; ++i) {
    kinematics.Update(q);
    motion.Update(kinematics);
    task.Clear();
    TrackPose(motion, overdot::Constant(goal), task);
    // begin small_weight
    VectorXd error = task.error();
    MatrixXd j = task.jacobian();
    // The position is a hundred times as important as the orientation
    error.tail(error.size() - 3) *= 0.01;
    j.bottomRows(error.size() - 3) *= 0.01;
    // The error does not vanish, so remember the closest configuration
    if (error.norm() < smallest) {
      smallest = error.norm();
      closest = q;
    }
    // end
    const VectorXd pushed = (q - j.transpose() * error).cwiseMax(lower).cwiseMin(upper);
    j = j * (pushed.array() != q.array()).cast<double>().matrix().asDiagonal();
    MatrixXd a = j * j.transpose();
    a.diagonal().array() += 1e-9 + 1e-2 * error.squaredNorm();
    VectorXd step = -j.transpose() * a.llt().solve(error);
    if (step.norm() < 1e-9) return;
    step *= std::min(1.0, 0.5 / step.cwiseAbs().maxCoeff());
    q = (q + step).cwiseMax(lower).cwiseMin(upper);
  }
}

TEST(InverseKinematicsTest, FewerThanSixJoints) {
  constexpr int kNumGoals = 10;
  std::mt19937 generator(3);
  // The last arm is a usual one: it turns about a vertical axis, bends in a plane, and turns its
  // tool about itself.
  for (const char* joints : {"yzy", "zyXy", "zyXyx", "zyyyx"}) {
    const axode::RobotModel model = ArmWith(joints);
    const axode::Frame& hand = model.FindFrame("hand");
    int num_found = 0;
    int num_close = 0;
    for (int i = 0; i < kNumGoals; ++i) {
      const VectorXd known = model.RandomConfiguration(generator);
      const axode::Pose<double> pose = PoseOfHand(model, known);
      // The same pose with three digits
      const auto round = [](double x) { return std::round(1e3 * x) / 1e3; };
      Eigen::Quaterniond orientation(pose.linear());
      orientation.coeffs() = orientation.coeffs().unaryExpr(round);
      axode::Pose<double> goal(orientation.normalized());
      goal.translation() = pose.translation().unaryExpr(round);
      EXPECT_FALSE(FindConfiguration(model, hand, goal, known)) << joints;
      std::optional<VectorXd> q;
      for (int attempt = 0; !q && attempt < 20; ++attempt) {
        q = FindConfiguration(model, hand, goal, model.RandomConfiguration(generator), 3e-3);
      }
      if (q) ++num_found;

      // The arm can reach this position, and an orientation that is 0.1 rad away
      goal = pose * Eigen::AngleAxisd(0.1, Vector3d(1.0, i - 4.5, 2.0).normalized());
      double smallest = std::numeric_limits<double>::infinity();
      VectorXd closest = VectorXd::Zero(model.nv());
      for (int attempt = 0; attempt < 20; ++attempt) {
        SearchClosest(model, goal, model.RandomConfiguration(generator), smallest, closest);
      }
      const axode::Pose<double> difference = goal.inverse() * PoseOfHand(model, closest);
      EXPECT_TRUE(IsWithinLimits(model, closest)) << joints;
      if (difference.translation().norm() < 1e-3 &&
          Eigen::AngleAxisd(difference.linear()).angle() < 0.1 + 1e-6) {
        ++num_close;
      }
    }
    EXPECT_GE(num_found, kNumGoals - 2) << joints;
    EXPECT_GE(num_close, kNumGoals - 2) << joints;
  }
}

TEST(InverseKinematicsTest, CameraLooksAtAPoint) {
  const auto [model, start, v, a] = Arm();
  axode::Kinematics<0> kinematics(model);
  axode::FrameMotion<0> camera(model, "hand");
  axode::MovingFrame<0> sight(model.nv());
  axode::TrackingTask<0> task(2, model.nv());
  const Vector3d point(0.6, 0.3, 0.4);
  double angle = 0.0;  // between the axis of the camera and the point
  const auto update = [&](const VectorXd& q) {
    kinematics.Update(q);
    camera.Update(kinematics);
    task.Clear();
    // begin camera
    // The line from the camera to the point, as the z axis of a frame that the camera sees turning
    const Vector3d line = point - camera.pose.translation();
    const Matrix3d to_camera = camera.pose.linear().transpose();
    sight.pose.linear() = Eigen::Quaterniond::FromTwoVectors(Vector3d::UnitZ(), to_camera * line)
                              .normalized()
                              .toRotationMatrix();
    sight.jacobian.bottomRows<3>() =
        -to_camera * (camera.jacobian.bottomRows<3>() +
                      axode::Skew(line) * camera.jacobian.topRows<3>() / line.squaredNorm());
    TrackDirection(sight, Vector3d::UnitZ(), overdot::Constant(Vector3d(0.0, 0.0, 1.0)), task);
    // end
    const Vector3d axis = camera.pose.linear().col(2);
    angle = std::atan2(axis.cross(line).norm(), axis.dot(line));
  };
  const MatrixXd rate_of_energy = questions::RateAtZero([&](double t) {
    update(start + t * v);
    return MatrixXd::Constant(1, 1, 4.0 * (1.0 - std::cos(angle / 2.0))).eval();
  });
  update(start);
  EXPECT_NEAR(task.error().dot(task.jacobian() * v), rate_of_energy.value(), 1e-9);

  std::mt19937 generator(3);
  for (int i = 0; i < 20; ++i) {
    VectorXd q = model.RandomConfiguration(generator);
    for (int step = 0; step < 100; ++step) {
      update(q);
      const MatrixXd j = task.jacobian();
      const Eigen::Matrix2d damped = j * j.transpose() + 1e-6 * Eigen::Matrix2d::Identity();
      const VectorXd change = -j.transpose() * damped.llt().solve(task.error());
      q += change * std::min(1.0, 0.5 / (1e-9 + change.cwiseAbs().maxCoeff()));
    }
    EXPECT_LT(angle, 1e-8) << i;  // the point is not behind the camera, where the angle would be π
  }
}

TEST(InverseKinematicsTest, JointVelocities) {
  const auto [model, q, unused_v, a] = Arm();
  axode::Kinematics<0> kinematics(model);
  axode::FrameMotion<0> hand(model, "hand");
  kinematics.Update(q);
  hand.Update(kinematics);
  const axode::Vector6<double> velocity{{0.1, 0.0, -0.05, 0.0, 0.2, 0.0}};
  // begin joint_velocities
  const VectorXd v = hand.jacobian.completeOrthogonalDecomposition().solve(velocity);
  // end
  EXPECT_TRUE(IsNear(hand.jacobian * v, velocity, 1e-13));
  EXPECT_NEAR(ElbowMotion(model, q).dot(v), 0.0, 1e-13);  // the smallest ones
}

TEST(InverseKinematicsTest, JointVelocitiesOfARedundantArm) {
  const auto [model, q, preferred, a] = Arm();
  axode::Kinematics<0> kinematics(model);
  axode::FrameMotion<0> hand(model, "hand");
  axode::FrameMotion<0> elbow(model, "link4");
  kinematics.Update(q);
  hand.Update(kinematics);
  elbow.Update(kinematics);
  for (const double speed : {0.0, 1.0}) {
    const axode::Vector6<double> velocity{{0.1 * speed, 0.0, -0.05 * speed, 0.0, 0.2 * speed, 0.0}};
    // begin preferred_velocities
    const auto solver = hand.jacobian.completeOrthogonalDecomposition();
    const VectorXd v = preferred + solver.solve(velocity - hand.jacobian * preferred);
    // end
    EXPECT_TRUE(IsNear(hand.jacobian * v, velocity, 1e-13));
    // No other velocity with the same motion of the hand is closer to the preferred one
    EXPECT_NEAR(ElbowMotion(model, q).dot(v - preferred), 0.0, 1e-13);
    EXPECT_GT((elbow.jacobian.topRows<3>() * v).norm(), 0.01);  // also while the hand is at rest
  }
}

TEST(InverseKinematicsTest, StraightLine) {
  using overdot::Constant;
  auto [model, q, unused_v, a] = Arm();
  axode::Kinematics<0> kinematics(model);
  axode::FrameMotion<0> hand(model, "hand");
  axode::TrackingTask<0> task(6, model.nv());
  const axode::Pose<double> start = PoseOfHand(model, q);
  axode::Pose<double> end = start * Eigen::AngleAxisd(0.8, Vector3d(1.0, 2.0, -1.0).normalized());
  const Vector3d way(-0.1, 0.25, -0.1);
  end.translation() += way;
  constexpr int kNumSteps = 200;
  constexpr double time_step = 2.0 / kNumSteps;
  for (int i = 0; i < kNumSteps; ++i) {
    const double time = i * time_step;
    kinematics.Update(q);
    hand.Update(kinematics);
    const Vector3d position = hand.pose.translation() - start.translation();
    EXPECT_LT(position.cross(way.normalized()).norm(), 3e-4);
    // begin straight_line
    const auto s = overdot::Time<1>(time) / 2.0;
    const auto progress = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);  // from 0 to 1
    auto goal = axode::Interpolate(start, end, progress);
    goal.translation() = Constant(start.translation()) +
                         progress * Constant(end.translation() - start.translation());
    task.Clear();
    TrackPose(hand, goal, task);
    // The velocity of the goal, and a correction of the error
    const VectorXd v = task.jacobian().completeOrthogonalDecomposition().solve(
        task.reference_velocity() - 5.0 * task.error());
    model.Integrate(q, v, time_step, q);
    // end
    if (i == 0) {
      EXPECT_LT(v.norm(), 1e-13);  // at rest
    }
  }
  const axode::Pose<double> difference = end.inverse() * PoseOfHand(model, q);
  EXPECT_LT(difference.translation().norm(), 3e-4);
  EXPECT_LT(Eigen::AngleAxisd(difference.linear()).angle(), 1e-3);
}

TEST(InverseKinematicsTest, SingularConfiguration) {
  auto [model, q, unused_v, a] = Arm();
  axode::Kinematics<0> kinematics(model);
  axode::FrameMotion<0> hand(model, "hand");
  for (const double elbow : {1.2, 0.01, 0.0}) {
    q[3] = elbow;
    kinematics.Update(q);
    hand.Update(kinematics);
    // begin singular_configuration
    const Eigen::JacobiSVD<MatrixXd> svd(hand.jacobian, Eigen::ComputeThinU);
    const double smallest = svd.singularValues().tail<1>().value();
    const axode::Vector6<double> direction = svd.matrixU().rightCols<1>();
    // end
    if (elbow > 0.0) {
      const VectorXd v = hand.jacobian.completeOrthogonalDecomposition().solve(direction);
      EXPECT_NEAR(v.norm() * smallest, 1.0, 1e-10);
      continue;
    }
    // The arm is stretched out. No joint moves the hand in this direction, which is that of a force
    // along the line from the shoulder to the wrist
    EXPECT_LT(smallest, 1e-14);
    EXPECT_LT((hand.jacobian.transpose() * direction).norm(), 1e-14);
    const Vector3d shoulder = kinematics.PoseOf(model.FindFrame("link2")).translation();
    const Vector3d wrist = kinematics.PoseOf(model.FindFrame("link6")).translation();
    const Vector3d force = direction.head<3>();
    EXPECT_LT(force.cross(wrist - shoulder).norm(), 1e-14);
    EXPECT_TRUE(IsNear(direction.tail<3>(), (wrist - hand.pose.translation()).cross(force), 1e-14));
  }
}

/// Lets an arm with a spring at its hand carry a load of one kilogram. Returns how far the hand
/// rests above its goal.
double HeightAboveGoal(bool model_contains_load, double integral_rate) {
  const auto [arm, home, unused_v, unused_a] = Arm();
  const Eigen::Index nv = arm.nv();
  const axode::RobotModel loaded = axode::Attach(
      arm, arm.FindFrame("hand"),
      axode::RobotBuilder("load")
          .AddLink({.name = "load",
                    .inertia = axode::Inertia::FromCenterOfMass(
                        1.0, Vector3d::Zero(), Vector3d(1e-3, 1e-3, 1e-3).asDiagonal())})
          .Build());
  const axode::RobotModel& model = model_contains_load ? loaded : arm;
  axode::Kinematics<1> kinematics(model);
  axode::DynamicMatrices dynamics(model);
  axode::FrameMotion<1> hand(model, "hand");
  axode::TrackingTask<1> task(6, nv);
  axode::TaskDynamics task_dynamics(6, nv, 0.02);
  axode::DampingDesign damping(6);
  axode::PdPlus control(6, nv);
  const axode::Vector6<double> stiffness{{400.0, 400.0, 400.0, 30.0, 30.0, 30.0}};
  axode::Kinematics<1> real_kinematics(loaded);
  axode::ForwardDynamics real_robot(loaded);

  const axode::Pose<double> goal = PoseOfHand(arm, home);
  const double time_step = 1e-3;
  VectorXd q = home;
  VectorXd v = VectorXd::Zero(nv);
  axode::Vector6<double> integral = axode::Vector6<double>::Zero();
  for (int i = 0; i < 5000; ++i) {
    kinematics.Update(q, v);
    dynamics.Update(kinematics);
    hand.Update(kinematics);
    const axode::EquationOfMotion<>& equation = dynamics.equation_of_motion();
    task.Clear();
    TrackPose(hand, overdot::Constant(goal), task);
    Check(task_dynamics.Update(equation, task));
    const VectorXd others = equation.gravity_torques - 0.5 * v;
    // begin damping
    damping.Update(task_dynamics.inertia(), stiffness.asDiagonal(), 1.0);  // the damping ratio
    control.Update(task_dynamics, task, v, stiffness.asDiagonal(), damping.matrix(), others);
    // end
    // begin gravity_once
    // The robot adds the torques of gravity on its own
    const VectorXd command = control.torques() - equation.gravity_torques;
    // end
    VectorXd torques = command + equation.gravity_torques;
    if (integral_rate > 0.0) {
      EXPECT_EQ(integral_rate, 2.0);
      // begin integral
      // 2.0 per second; with a much larger factor, the hand begins to swing
      integral += 2.0 * time_step * Value(task.error());
      torques -= Value(task.jacobian()).transpose() * stiffness.asDiagonal() * integral;
      // end
    }
    real_kinematics.Update(q, v);
    real_robot.Update(real_kinematics, torques);
    v += time_step * real_robot.acceleration();
    loaded.Integrate(q, v, time_step, q);
  }
  return (PoseOfHand(arm, q).translation() - goal.translation()).z();
}

TEST(ControlTest, JointsFollowAMotion) {
  const auto [model, start, amplitude, unused_a] = Arm();
  const auto path = [&](const auto& t) {
    return (overdot::Constant(start) + overdot::Constant(amplitude) * sin(2.0 * t)).eval();
  };
  axode::InverseDynamics inverse_dynamics(model);
  axode::Kinematics<1> kinematics(model);
  axode::ForwardDynamics robot(model);
  VectorXd q = start + VectorXd::Constant(7, 0.1);
  VectorXd v = 2.0 * amplitude;
  const double time_step = 1e-4;
  for (int i = 0; i < 3000; ++i) {
    const double t = i * time_step;
    // begin joints_follow
    // The positions as a function of time, for example a spline of Knotwise
    const overdot::VectorX<2> goal = path(overdot::Time<2>(t));
    const VectorXd corrected =
        Derivative<2>(goal) + 20.0 * (Derivative<1>(goal) - v) + 100.0 * (Value(goal) - q);
    inverse_dynamics.Update(q, v, corrected);
    const VectorXd torques = inverse_dynamics.torques();
    // end
    kinematics.Update(q, v);
    robot.Update(kinematics, torques);
    q += time_step * v + 0.5 * time_step * time_step * robot.acceleration();
    v += time_step * robot.acceleration();
  }
  // Every error decays like a mass with a spring and critical damping, up to the error of the steps
  const VectorXd error = q - Value(path(overdot::Time<2>(0.3)));
  const VectorXd expected = VectorXd::Constant(7, 0.1 * (1.0 + 3.0) * std::exp(-3.0));
  EXPECT_TRUE(IsNear(error, expected, time_step));
}

TEST(ControlTest, LoadInTheHand) {
  EXPECT_NEAR(HeightAboveGoal(false, 0.0), -9.81 / 400.0, 5e-4);
  EXPECT_NEAR(HeightAboveGoal(false, 2.0), 0.0, 5e-4);
  EXPECT_NEAR(HeightAboveGoal(true, 0.0), 0.0, 5e-4);
}

TEST(ControlTest, LargestDamping) {
  const axode::RobotModel model = Arm().model;
  axode::Kinematics<1> kinematics(model);
  axode::DynamicMatrices dynamics(model);
  kinematics.Update(Arm().q, VectorXd::Zero(7));
  dynamics.Update(kinematics);
  const MatrixXd& mass_matrix = dynamics.equation_of_motion().mass_matrix;
  const Eigen::SelfAdjointEigenSolver<MatrixXd> inertia(mass_matrix);
  const double unit = inertia.eigenvalues().minCoeff() / 1e-3;  // m / T
  const auto velocity_after_two_seconds = [&](double damping, std::size_t delay) {
    std::deque<VectorXd> v(delay + 1, VectorXd::Ones(7));  // of the last cycles, the newest first
    for (int i = 0; i < 2000; ++i) {
      v.push_front(v.front() - 1e-3 * damping * mass_matrix.llt().solve(v.back()));
      v.pop_back();
    }
    return v.front().norm();
  };
  // If the velocity is n cycles old, the limit is 2 sin(pi / (4 n + 2)) m / T
  const std::array<double, 3> limits{2.0, 1.0, 0.618};
  for (std::size_t delay = 0; delay < limits.size(); ++delay) {
    EXPECT_LT(velocity_after_two_seconds(0.97 * limits[delay] * unit, delay), 2.0) << delay;
    EXPECT_GT(velocity_after_two_seconds(1.03 * limits[delay] * unit, delay), 1e5) << delay;
  }
}

/// A robot that goes to the positions that it receives, ten cycles later.
class PositionControlledArm {
 public:
  explicit PositionControlledArm(const VectorXd& q) : positions_(10, q) {}
  void SendPositions(const VectorXd& q) {
    positions_.pop_front();
    positions_.push_back(q);
  }
  [[nodiscard]] const VectorXd& positions() const { return positions_.front(); }

 private:
  std::deque<VectorXd> positions_;
};

/// Lets such a robot press on a hard table, with a goal one centimeter below its surface. Returns
/// the smallest and the largest force in the last half second.
std::array<double, 2> ForcesOnATable(double additional_damping) {
  constexpr double kTableStiffness = 1e4;  // in N/m
  const auto [model, home, unused_v, unused_a] = Arm();
  const Eigen::Index nv = model.nv();
  const axode::Frame& hand = model.FindFrame("hand");
  axode::Kinematics<1> kinematics(model);
  axode::DynamicMatrices dynamics(model);
  axode::FrameMotion<1> motion(model, hand);
  axode::TrackingTask<1> task(3, nv);
  axode::TaskDynamics task_dynamics(3, nv, 0.02);
  axode::DampingDesign damping(3);
  axode::PdPlus control(3, nv);
  axode::ForwardDynamics robot(model);
  PositionControlledArm arm(home);

  const double table = PoseOfHand(model, home).translation().z() - 0.01;
  const Vector3d goal = PoseOfHand(model, home).translation() - Vector3d(0.0, 0.0, 0.02);
  const Matrix3d stiffness = 400.0 * Matrix3d::Identity();
  const double time_step = 1e-3;
  VectorXd q = home;
  VectorXd v = VectorXd::Zero(nv);
  std::array<double, 2> forces{1e9, 0.0};
  for (int i = 0; i < 2000; ++i) {
    const double depth = table - PoseOfHand(model, arm.positions()).translation().z();
    const axode::Vector6<double> measured{
        {0.0, 0.0, std::max(0.0, kTableStiffness * depth), 0.0, 0.0, 0.0}};
    if (i >= 1500) forces = {std::min(forces[0], measured[2]), std::max(forces[1], measured[2])};
    kinematics.Update(q, v);
    dynamics.Update(kinematics);
    motion.Update(kinematics);
    task.Clear();
    TrackPoint(motion, overdot::Constant(goal), task);
    Check(task_dynamics.Update(dynamics.equation_of_motion(), task));
    damping.Update(task_dynamics.inertia(), stiffness, 1.0);
    const Matrix3d d = damping.matrix() + additional_damping * Matrix3d::Identity();
    control.Update(task_dynamics, task, v, stiffness, d,
                   dynamics.equation_of_motion().gravity_torques - 0.5 * v);
    VectorXd torques = control.torques();
    // begin simulated_robot
    // q and v belong to the simulated robot, for which the control law calculates the torques
    AddExternalWrench(kinematics, hand, measured, torques);
    robot.Update(kinematics, torques);  // a ForwardDynamics
    v += time_step * robot.acceleration();
    model.Integrate(q, v, time_step, q);
    arm.SendPositions(q);
    // end
  }
  return forces;
}

// Asked, for example, here: https://robotics.stackexchange.com/questions/5059
TEST(ControlTest, RobotThatOnlyAcceptsPositions) {
  // The spring of the controller and the one of the table share the distance
  const double expected = 0.01 / (1.0 / 400.0 + 1.0 / 1e4);
  const auto [smallest, largest] = ForcesOnATable(60.0);  // in total about 130 N s/m
  EXPECT_NEAR(smallest, expected, 1e-3);
  EXPECT_NEAR(largest, expected, 1e-3);
  // The hand bounces if the damping is smaller than the stiffness of the table times the delay
  EXPECT_EQ(ForcesOnATable(0.0)[0], 0.0);
}

TEST(ControlTest, ShortestTurn) {
  const axode::RobotModel model = axode::ParseUrdf(
      R"(<robot name="r"> <link name="a"/> <link name="b"/> <joint name="wrist" type="continuous">
           <parent link="a"/> <child link="b"/> <axis xyz="0 0 1"/> </joint> </robot>)");
  const VectorXd q = VectorXd::Constant(1, -3.0);
  const double goal = 3.0;
  const int i = model.FindJoint("wrist").q_index;
  // begin shortest_turn
  const double error = std::remainder(q[i] - goal, 2.0 * std::numbers::pi);
  // end
  EXPECT_DOUBLE_EQ(error, 2.0 * std::numbers::pi - 6.0);
  VectorXd difference(1);
  model.Difference(VectorXd::Constant(1, goal), q, difference);
  EXPECT_DOUBLE_EQ(difference[0], -6.0);
}

}  // namespace

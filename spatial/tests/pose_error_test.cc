#include "test_support/is_near.h"

#include <axode/spatial/pose.h>
#include <axode/spatial/pose_error.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

namespace axode {
namespace {

using Eigen::AngleAxisd;
using Eigen::Matrix3d;
using Eigen::Vector3d;
using test_support::IsNear;

const Vector3d kAxis = Vector3d(1.0, -2.0, 0.5).normalized();

TEST(RotationErrorTest, GrowsWithTheAngleUpToHalfATurn) {
  for (const double angle : {-3.1, -1.0, -1e-9, 0.0, 1e-12, 1e-3, 1.0, 2.0, 3.0, 3.14159}) {
    const Matrix3d rotation = AngleAxisd(angle, kAxis).toRotationMatrix();
    EXPECT_TRUE(IsNear(RotationError(rotation), 2.0 * std::sin(0.5 * angle) * kAxis, 2e-15));
  }
}

TEST(RotationErrorTest, TakesTheShorterWay) {
  for (const double angle : {3.2, 4.0, 6.0}) {
    const Matrix3d rotation = AngleAxisd(angle, kAxis).toRotationMatrix();
    const double other_way = angle - 2.0 * std::numbers::pi;
    EXPECT_TRUE(IsNear(RotationError(rotation), 2.0 * std::sin(0.5 * other_way) * kAxis, 2e-15));
  }
}

TEST(PoseErrorTest, IsTheGradientOfAnEnergy) {
  const auto energy = [](const Pose<double>& pose) {
    const double half_angle = 0.5 * AngleAxisd(pose.linear()).angle();
    return 0.5 * pose.translation().squaredNorm() + 4.0 * (1.0 - std::cos(half_angle));
  };
  Pose<double> pose = Pose<double>::Identity();
  pose.linear() = AngleAxisd(2.5, kAxis).toRotationMatrix();
  pose.translation() = Vector3d(0.3, -0.7, 1.1);
  constexpr double kStep = 1e-5;
  for (int i = 0; i < 3; ++i) {
    // Displacements along the axes of the moving frame
    const Eigen::Translation3d shift(kStep * Vector3d::Unit(i));
    const AngleAxisd turn(kStep, Vector3d::Unit(i));
    const double linear = energy(pose * shift) - energy(pose * shift.inverse());
    const double angular = energy(pose * turn) - energy(pose * turn.inverse());
    EXPECT_NEAR(PoseError(pose)[i], linear / (2.0 * kStep), 1e-9);
    EXPECT_NEAR(PoseError(pose)[i + 3], angular / (2.0 * kStep), 1e-9);
  }
}

}  // namespace
}  // namespace axode

#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/spatial/exponential.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <unsupported/Eigen/AutoDiff>
#include <unsupported/Eigen/MatrixFunctions>

#include <numbers>
#include <vector>

namespace axode {
namespace {

using Eigen::AngleAxisd;
using Eigen::Matrix3d;
using Eigen::Matrix4d;
using Eigen::Vector3d;
using std::numbers::pi;
using test_support::IsNear;
using test_support::SomeMatrix;

/// Twist with the given angle.
Vector6<double> SomeTwist(double angle, int seed = 0) {
  Vector6<double> twist = SomeMatrix(0.0, 6, 1, seed);
  twist.tail<3>() = angle * twist.tail<3>().normalized();
  return twist;
}

TEST(ExponentialTest, IsTheExponentialOfMatrices) {
  for (const double angle : {0.0, 1e-5, 0.1, 1.0, 3.0, 3.16, 3.17, 6.0, 15.0}) {
    const Vector6<double> twist = SomeTwist(angle);
    EXPECT_TRUE(IsNear(Exp(twist).matrix(), Matrix4d(Hat(twist).exp()), 1e-12)) << angle;
    const Vector3d phi = twist.tail<3>();
    const Matrix3d rotation = AngleAxisd(angle, phi.stableNormalized()).toRotationMatrix();
    EXPECT_TRUE(IsNear(Exp(phi), rotation, 1e-14)) << angle;
  }
}

TEST(ExponentialTest, LogarithmIsTheInverse) {
  for (const double angle : {0.0, 1e-300, 1e-12, 1e-6, 1e-3, 0.1, 1.0, 2.0, 2.2, 3.0, pi - 1e-7}) {
    for (int seed = 0; seed < 8; ++seed) {
      const Vector6<double> twist = SomeTwist(angle, seed);
      EXPECT_TRUE(IsNear(Log(Exp(twist)), twist, 1e-14)) << angle;
      EXPECT_TRUE(IsNear(Log(Exp(twist.tail<3>())), twist.tail<3>(), 1e-14)) << angle;
    }
  }
}

TEST(ExponentialTest, TinyAnglesKeepAllDigits) {
  Vector6<double> twist;
  twist << Vector3d::Zero(), 1e-9, -2e-9, 3e-9;
  EXPECT_TRUE(IsNear(Log(Exp(twist)), twist, 1e-24));
}

// The signs of an axis with equal or opposite entries were lost elsewhere:
// https://github.com/stack-of-tasks/pinocchio/issues/1647
TEST(ExponentialTest, LogarithmOfHalfATurn) {
  std::vector<Vector3d> axes = {{1, 0, 0},  {0, 1, 0},  {0, 0, 1}, {1, -1, 0},
                                {1, 0, -1}, {0, -1, 1}, {1, -1, 1}};
  for (int seed = 0; seed < 10; ++seed) axes.emplace_back(SomeTwist(1.0, seed).tail<3>());
  for (Vector3d axis : axes) {
    axis.normalize();
    const Matrix3d rotation = 2.0 * axis * axis.transpose() - Matrix3d::Identity();
    const Vector3d phi = Log(rotation);  // the sign is arbitrary
    EXPECT_NEAR(phi.norm(), pi, 1e-14);
    EXPECT_NEAR(std::abs(phi.dot(axis)), pi, 1e-14);
  }
}

// Rounding errors made the angle much larger than half a turn elsewhere:
// https://github.com/borglab/gtsam/issues/886
TEST(ExponentialTest, LogarithmOfARoundedMatrix) {
  for (const double angle : {0.0, 1e-3, 1.0, 3.0, pi - 1e-3, pi - 1e-4}) {
    for (int seed = 0; seed < 8; ++seed) {
      const Vector3d phi = SomeTwist(angle, seed).tail<3>();
      const Matrix3d rounded = 1e-6 * (1e6 * Exp(phi)).array().round();
      EXPECT_TRUE(IsNear(Log(rounded), phi, 2e-6)) << angle;
    }
  }
}

TEST(ExponentialTest, LogarithmTakesTheShortWay) {
  for (const double angle : Eigen::VectorXd(Eigen::VectorXd::LinSpaced(34, pi + 0.1, 19.8))) {
    const Matrix3d rotation = Exp(SomeTwist(angle).tail<3>());
    EXPECT_LE(Log(rotation).norm(), pi + 1e-14);
    EXPECT_TRUE(IsNear(Exp(Log(rotation)), rotation, 1e-14));
  }
}

TEST(ExponentialTest, PureTranslation) {
  Vector6<double> twist;
  twist << 1.0, 2.0, 3.0, 0.0, 0.0, 0.0;
  const Pose<double> pose(Eigen::Translation3d(1.0, 2.0, 3.0));
  EXPECT_EQ(Exp(twist).matrix(), pose.matrix());
  EXPECT_EQ(Log(pose), twist);
}

// The derivatives also exist where the angle and the axis have none
TEST(ExponentialTest, CanBeDifferentiatedAtTheIdentity) {
  using Number = Eigen::AutoDiffScalar<Vector6<double>>;
  for (const double angle : {0.0, 1e-300, 1e-9, 1e-3, 1.0, 3.0}) {
    const Vector6<double> value = SomeTwist(angle);
    Vector6<Number> twist;
    for (int i = 0; i < 6; ++i) twist[i] = Number(value[i], 6, i);
    const Vector6<Number> same = Log(Exp(twist));
    for (int i = 0; i < 6; ++i) {
      EXPECT_TRUE(IsNear(same[i].derivatives(), Vector6<double>::Unit(i), 1e-14)) << angle;
    }
  }
}

TEST(ExponentialTest, SinglePrecision) {
  const Vector6<float> twist = SomeTwist(1.0).cast<float>();
  EXPECT_TRUE(IsNear(Log(Exp(twist)), twist, 1e-6));
}

}  // namespace
}  // namespace axode

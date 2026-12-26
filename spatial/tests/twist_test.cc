#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

namespace axode {
namespace {

using Eigen::Matrix3d;
using Eigen::Matrix4d;
using Eigen::Vector3d;
using test_support::IsNear;
using test_support::SomeMatrix;

const Vector6<double> kX = SomeMatrix(0.0, 6, 1, 1);
const Vector6<double> kY = SomeMatrix(0.0, 6, 1, 2);
const Vector6<double> kP = SomeMatrix(0.0, 6, 1, 3);

TEST(TwistTest, SkewIsTheCrossProduct) {
  const Vector3d a = kX.head<3>();
  const Vector3d b = kY.head<3>();
  EXPECT_TRUE(IsNear(Skew(a) * b, a.cross(b), 1e-14));
  EXPECT_EQ(Unskew(Skew(a)), a);
}

TEST(TwistTest, UnskewIgnoresTheSymmetricPart) {
  const Matrix3d m = SomeMatrix(0.0, 3, 3);
  EXPECT_TRUE(IsNear(Unskew(m + m.transpose()), Vector3d::Zero(), 1e-14));
}

TEST(TwistTest, CrossMotionIsTheCommutatorOfMatrices) {
  const Matrix4d commutator = Hat(kX) * Hat(kY) - Hat(kY) * Hat(kX);
  EXPECT_TRUE(IsNear(CrossMotion(kX, kY), Vee(commutator), 1e-14));
  EXPECT_TRUE(IsNear(CrossMotionMatrix(kX) * kY, CrossMotion(kX, kY), 1e-14));
  EXPECT_EQ(Vee(Hat(kX)), kX);
}

TEST(TwistTest, CrossForceIsDualToCrossMotion) {
  EXPECT_TRUE(IsNear(CrossForce(kX, kP), -CrossMotionMatrix(kX).transpose() * kP, 1e-14));
  EXPECT_NEAR(CrossForce(kX, kP).dot(kY), -kP.dot(CrossMotion(kX, kY)), 1e-14);
}

TEST(TwistTest, AcceptsFormulas) {
  const Matrix6<double> m = SomeMatrix(0.0, 6, 6);
  const Vector6<double> product = m * kX;
  EXPECT_TRUE(IsNear(CrossMotion(m * kX, 2.0 * kY), CrossMotion(product, kY + kY), 1e-14));
  EXPECT_TRUE(IsNear(CrossForce(m * kX, 2.0 * kP), CrossForce(product, kP + kP), 1e-14));
  EXPECT_EQ(Skew(2.0 * kX.head<3>()), 2.0 * Skew(kX.head<3>()));
}

}  // namespace
}  // namespace axode

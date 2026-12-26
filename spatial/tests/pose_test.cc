#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <concepts>

namespace axode {
namespace {

using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

static_assert(std::same_as<Pose<double>, Eigen::Isometry3d>);

const Pose<double> kPose = SomePose(0.0);
const Vector6<double> kTwist = SomeMatrix(0.0, 6, 1, 1);
const Vector6<double> kWrench = SomeMatrix(0.0, 6, 1, 2);

TEST(PoseTest, MapPointIsTheProduct) {
  const Eigen::Vector3d point = kTwist.head<3>();
  static_assert(
      std::same_as<decltype(MapPoint(kPose, 2.0 * point)), Eigen::Vector3d>);  // no formula
  EXPECT_TRUE(IsNear(MapPoint(kPose, point), kPose * point, 1e-14));
}

TEST(PoseTest, MapTwistIsASimilarityOfMatrices) {
  const Eigen::Matrix4d matrix = kPose.matrix() * Hat(kTwist) * kPose.inverse().matrix();
  EXPECT_TRUE(IsNear(MapTwist(kPose, kTwist), Vee(matrix), 1e-14));
  EXPECT_TRUE(IsNear(MapTwist(kPose.inverse(), MapTwist(kPose, kTwist)), kTwist, 1e-14));
}

TEST(PoseTest, AdjointIsTheMatrixOfTheMaps) {
  EXPECT_TRUE(IsNear(Adjoint(kPose) * kTwist, MapTwist(kPose, kTwist), 1e-14));
  EXPECT_TRUE(
      IsNear(Adjoint(kPose.inverse()).transpose() * kWrench, MapWrench(kPose, kWrench), 1e-14));
}

TEST(PoseTest, MapsKeepThePower) {
  const double power = MapWrench(kPose, kWrench).dot(MapTwist(kPose, kTwist));
  EXPECT_NEAR(power, kWrench.dot(kTwist), 1e-14);
}

TEST(PoseTest, ComposeIsTheProduct) {
  const Pose<double> other = SomePose(0.0, 1);
  EXPECT_TRUE(IsNear(Compose(kPose, other).matrix(), (kPose * other).matrix(), 1e-14));
}

}  // namespace
}  // namespace axode

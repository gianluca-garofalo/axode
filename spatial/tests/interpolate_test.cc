#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/spatial/exponential.h>
#include <axode/spatial/interpolate.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <gtest/gtest.h>
#include <unsupported/Eigen/AutoDiff>

#include <concepts>

namespace axode {
namespace {

using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

const Pose<double> kFrom = SomePose(0.0, 1);
const Pose<double> kTo = SomePose(0.0, 2);

TEST(InterpolateTest, ConnectsThePoses) {
  EXPECT_TRUE(IsNear(Interpolate(kFrom, kTo, 0.0).matrix(), kFrom.matrix(), 1e-14));
  EXPECT_TRUE(IsNear(Interpolate(kFrom, kTo, 1.0).matrix(), kTo.matrix(), 1e-14));
  EXPECT_TRUE(
      IsNear(Interpolate(kFrom, kTo, 0.3).matrix(), Interpolate(kTo, kFrom, 0.7).matrix(), 1e-14));
}

TEST(InterpolateTest, IsAScrewMotion) {
  // The twist along the axes of the moving frame is constant
  using Number = Eigen::AutoDiffScalar<Eigen::Matrix<double, 1, 1>>;
  const Vector6<double> screw = Log(kFrom.inverse() * kTo);
  for (const double progress : {-0.5, 0.0, 0.4, 1.0, 2.0}) {
    const Number number(progress, Eigen::Matrix<double, 1, 1>(3.0));
    const Pose<Number> pose = Interpolate(kFrom, kTo, number);
    const Eigen::Matrix4d rate =
        pose.matrix().unaryExpr([](const Number& x) { return x.derivatives()[0]; });
    const Eigen::Matrix4d twist = Interpolate(kFrom, kTo, progress).inverse().matrix() * rate;
    EXPECT_TRUE(IsNear(Vee(twist), 3.0 * screw, 1e-13));
  }
}

TEST(InterpolateTest, AnIntegerIsNotASpecialCase) {
  static_assert(std::same_as<decltype(Interpolate(kFrom, kTo, 1)), Pose<double>>);
  static_assert(std::same_as<decltype(Interpolate(kFrom, kTo, 1.0F)), Pose<double>>);
  EXPECT_TRUE(
      IsNear(Interpolate(kFrom, kTo, 1).matrix(), Interpolate(kFrom, kTo, 1.0).matrix(), 1e-14));
}

TEST(InterpolateTest, IsALowPassFilterForMeasurements) {
  Pose<double> estimate = kFrom;
  for (int i = 0; i < 400; ++i) {
    const Vector6<double> error = 0.03 * SomeMatrix(0.0, 6, 1, i);
    estimate = Interpolate(estimate, Pose<double>(kTo * Exp(error)), 0.05);
  }
  EXPECT_TRUE(IsNear(estimate.matrix(), kTo.matrix(), 0.03));
}

}  // namespace
}  // namespace axode

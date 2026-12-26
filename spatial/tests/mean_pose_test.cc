#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/spatial/exponential.h>
#include <axode/spatial/mean_pose.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

namespace axode {
namespace {

using Eigen::AngleAxisd;
using Eigen::Vector3d;
using std::numbers::pi;
using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

TEST(MeanPoseTest, IsTheMiddleOfTwoPoses) {
  const Pose<double> a = SomePose(0.0);
  const Vector3d turn(0.4, -0.9, 0.2);
  Pose<double> b = a;
  b.linear() = a.linear() * Exp(turn);
  b.translation() += Vector3d(1.0, 2.0, 3.0);
  const Pose<double> mean = MeanPose(std::vector{a, b});
  EXPECT_TRUE(IsNear(mean.translation(), a.translation() + Vector3d(0.5, 1.0, 1.5), 1e-14));
  EXPECT_TRUE(IsNear(mean.linear(), a.linear() * Exp(0.5 * turn), 1e-14));
}

TEST(MeanPoseTest, RespectsWeights) {
  std::vector<Pose<double>> poses;
  std::vector<double> weights;
  for (int i = 0; i < 20; ++i) {
    const Vector6<double> deviation = 0.4 * SomeMatrix(0.0, 6, 1, i);
    poses.push_back(SomePose(0.0) * Exp(deviation));
    weights.push_back(0.1 * i);
  }
  const Pose<double> mean = MeanPose(poses, weights);
  const Pose<double> reversed = MeanPose(std::vector(poses.rbegin(), poses.rend()),
                                         std::vector(weights.rbegin(), weights.rend()));
  EXPECT_TRUE(IsNear(reversed.matrix(), mean.matrix(), 1e-14));

  // Twice the weight has the same effect as a second pose
  std::vector<double> doubled = weights;
  doubled[5] *= 2.0;
  poses.push_back(poses[5]);
  weights.push_back(weights[5]);
  EXPECT_TRUE(IsNear(MeanPose(std::span(poses).first(20), doubled).matrix(),
                     MeanPose(poses, weights).matrix(), 1e-14));
}

// The iteration once started from the first pose. If this was a wrong measurement, the result could be
// far away from all others, even if this pose had the weight zero.
TEST(MeanPoseTest, DoesNotDependOnTheFirstPose) {
  const Pose<double> center = SomePose(0.0);
  const auto turned = [&](double angle) {
    return Pose<double>(center * AngleAxisd(angle, Vector3d(1.0, 2.0, -2.0) / 3.0));
  };
  const std::vector<Pose<double>> poses{turned(pi), turned(-0.2), turned(0.4)};
  const std::vector<Pose<double>> reversed(poses.rbegin(), poses.rend());
  const Eigen::Matrix4d mean = turned((pi + 0.2) / 3.0).matrix();
  EXPECT_TRUE(IsNear(MeanPose(poses).matrix(), mean, 1e-14));
  EXPECT_TRUE(IsNear(MeanPose(reversed).matrix(), mean, 1e-14));
  const std::vector<double> weights{0.0, 1.0, 1.0};
  EXPECT_TRUE(IsNear(MeanPose(poses, weights).matrix(), turned(0.1).matrix(), 1e-14));
}

TEST(MeanPoseTest, RejectsUnsuitableWeights) {
  using Weights = std::vector<double>;
  const std::vector<Pose<double>> poses(2, Pose<double>::Identity());
  EXPECT_THROW((void)MeanPose({}), std::invalid_argument);
  EXPECT_THROW((void)MeanPose(poses, Weights{1.0}), std::invalid_argument);
  EXPECT_THROW((void)MeanPose(poses, Weights{0.0, 0.0}), std::invalid_argument);
  EXPECT_THROW((void)MeanPose(poses, Weights{2.0, -1.0}), std::invalid_argument);
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  EXPECT_THROW((void)MeanPose(poses, Weights{1.0, kInfinity}), std::invalid_argument);
  EXPECT_THROW((void)MeanPose(poses, Weights{1.0, std::nan("")}), std::invalid_argument);
}

}  // namespace
}  // namespace axode

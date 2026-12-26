/// @file
/// Average of several poses.
#ifndef AXODE_SPATIAL_MEAN_POSE_H_
#define AXODE_SPATIAL_MEAN_POSE_H_

#include <axode/spatial/exponential.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <cstddef>
#include <span>

namespace axode {

/// Mean of poses, for example of repeated measurements: the mean position, and the orientation with
/// the smallest sum of squared angles to all others.
///
/// All poses have the same weight if no weights are given. The result is unique if all orientations
/// are within a quarter turn of each other.
///
/// Throws `std::invalid_argument` if there is no pose, or if the weights are not suitable.
[[nodiscard]] inline Pose<double> MeanPose(std::span<const Pose<double>> poses,
                                           std::span<const double> weights = {}) {
  internal::Require(!poses.empty(), "MeanPose: there are no poses");
  internal::Require(weights.empty() || weights.size() == poses.size(),
                    "MeanPose: there has to be one weight per pose");
  const auto weight = [&](std::size_t i) { return weights.empty() ? 1.0 : weights[i]; };

  double total = 0.0;
  Eigen::Affine3d sum(Eigen::Matrix4d::Zero());
  for (std::size_t i = 0; i < poses.size(); ++i) {
    internal::Require(weight(i) >= 0.0, "MeanPose: a weight is negative or not a number");
    total += weight(i);
    sum.matrix() += weight(i) * poses[i].matrix();
  }
  internal::Require(total > 0.0, "MeanPose: all weights are zero");
  internal::Require(std::isfinite(total), "MeanPose: a weight is infinite");

  // The rotation that is closest to the sum of the matrices is already a good mean. Any of the
  // poses could be far away from all others, where the iteration would end in another minimum.
  Eigen::Matrix3d rotation = sum.rotation();

  // Gradient descent with a unit step size, which converges within a few steps unless the
  // orientations are far apart
  constexpr int kMaxIterations = 100;
  constexpr double kTolerance = 1e-14;
  for (int iteration = 0; iteration < kMaxIterations; ++iteration) {
    Eigen::Vector3d step = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < poses.size(); ++i) {
      step += weight(i) / total * Log(rotation.transpose() * poses[i].linear());
    }
    rotation = rotation * Exp(step);
    if (step.norm() < kTolerance) break;
  }
  Pose<double> mean = Pose<double>::Identity();
  mean.linear() = rotation;
  mean.translation() = sum.translation() / total;
  return mean;
}

}  // namespace axode

#endif  // AXODE_SPATIAL_MEAN_POSE_H_

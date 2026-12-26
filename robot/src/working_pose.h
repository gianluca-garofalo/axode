/// @file
/// Poses of frames as algorithms need them.
#ifndef AXODE_ROBOT_SRC_WORKING_POSE_H_
#define AXODE_ROBOT_SRC_WORKING_POSE_H_

#include <axode/mechanics/types.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>

#include <Eigen/Core>

namespace axode::internal {

/// Pose of a frame in the working frame of the kinematics, as coefficients of Taylor series.
template <int kOrder>
class WorkingPose {
 public:
  /// Throws `std::invalid_argument` if the frame belongs to another model.
  WorkingPose(const KinematicsView<kOrder>& kinematics, const RobotModel& model,
              const Frame& frame) {
    const BodyId body = model.body(frame.body).id;  // checks that it belongs to the model
    is_at_rest_ = body == BodyId::kWorld;
    const Pose<double> value = kinematics.pose(body) * frame.offset;
    axes_[0] = value.linear();
    origin_[0] = value.translation();
    // Ṙ = ω × R and ṗ = v + ω × p for the twist [v; ω]
    for (int k = 0; k < kOrder; ++k) {
      Eigen::Matrix3d axes_rate = Eigen::Matrix3d::Zero();
      Eigen::Vector3d origin_rate = Linear(kinematics.twist(body, k));
      for (int i = 0; i <= k; ++i) {
        const Eigen::Vector3d angular = Angular(kinematics.twist(body, i));
        axes_rate += Skew(angular) * axes_[k - i];
        origin_rate += angular.cross(origin_[k - i]);
      }
      axes_[k + 1] = axes_rate / (k + 1);
      origin_[k + 1] = origin_rate / (k + 1);
    }
  }

  [[nodiscard]] const Eigen::Vector3d& origin(int k) const { return origin_[k]; }

  /// Coefficient `k` of vectors along the axes of this frame, from the ones along the axes of the
  /// working frame.
  template <typename Matrix>
  [[nodiscard]] Matrix AlongAxes(const Taylor<Matrix, kOrder>& vectors, int k) const {
    Matrix result = axes_[0].transpose() * vectors[k];
    for (int i = 1; i <= k && !is_at_rest_; ++i) result += axes_[i].transpose() * vectors[k - i];
    return result;
  }

  /// Pose of another frame with respect to this one.
  [[nodiscard]] PoseWith<kOrder> Relative(const WorkingPose& frame) const {
    Taylor<Eigen::Vector3d, kOrder> distance;
    for (int k = 0; k <= kOrder; ++k) distance[k] = frame.origin_[k] - origin_[k];
    PoseWith<kOrder> pose = PoseWith<kOrder>::Identity();
    for (int k = 0; k <= kOrder; ++k) {
      SetCoefficients(pose.linear(), k, AlongAxes(frame.axes_, k));
      SetCoefficients(pose.translation(), k, AlongAxes(distance, k));
    }
    return pose;
  }

 private:
  Taylor<Eigen::Matrix3d, kOrder> axes_;
  Taylor<Eigen::Vector3d, kOrder> origin_;
  bool is_at_rest_ = false;  // like the world, so that all derivatives are zero
};

}  // namespace axode::internal

#endif  // AXODE_ROBOT_SRC_WORKING_POSE_H_

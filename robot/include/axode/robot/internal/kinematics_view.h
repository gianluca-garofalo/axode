/// @file
/// What an algorithm sees of the kinematics.
#ifndef AXODE_ROBOT_INTERNAL_KINEMATICS_VIEW_H_
#define AXODE_ROBOT_INTERNAL_KINEMATICS_VIEW_H_

#include <axode/robot/internal/arrays.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

namespace axode::internal {

/// The first `kOrder` time derivatives of the kinematics, which may know more of them. Everything
/// is given in the working frame that is explained in `Kinematics`, as coefficients of Taylor
/// series.
template <int kOrder>
class KinematicsView {
 public:
  /// Throws `std::invalid_argument` if the kinematics belong to another model than the algorithm.
  template <int kMore>
  KinematicsView(const Kinematics<kMore>& kinematics, const RobotModel& model)
      : origin_(kinematics.origin_),
        poses_(kinematics.poses_),
        twists_(kinematics.twists_.data()),
        screws_(kinematics.screws_.data()) {
    static_assert(kMore >= kOrder,
                  "this algorithm needs the kinematics with at least kOrder time derivatives");
    Require(kinematics.model() == model, "the kinematics belong to another robot model");
  }

  /// Position of the working frame in the world.
  [[nodiscard]] const Eigen::Vector3d& origin() const { return origin_; }
  [[nodiscard]] const Pose<double>& pose(BodyId body) const { return poses_[body]; }
  /// Twist of a body, for `k < kOrder`.
  [[nodiscard]] const Vector6<double>& twist(BodyId body, int k) const { return twists_[k][body]; }
  /// The present twists of all screws of the robot, one per column. Those between the world and a
  /// body add up to its twist, each multiplied by the velocity of its degree of freedom.
  [[nodiscard]] const Matrix6X<double>& screws(int k) const { return screws_[k]; }

 private:
  const Eigen::Vector3d& origin_;
  const BodyArray<Pose<double>>& poses_;
  const BodyArray<Vector6<double>>* twists_;
  const Matrix6X<double>* screws_;
};

}  // namespace axode::internal

#endif  // AXODE_ROBOT_INTERNAL_KINEMATICS_VIEW_H_

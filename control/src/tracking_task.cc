#include <axode/control/tracking_task.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/is_rigid.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/pose_error.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/transform.h>
#include <overdot/views.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>

namespace axode::internal {

namespace {

/// `Rᵀ x` for the velocities `x` in some columns.
template <int kOrder, typename Block>
void ChangeAxes(const Eigen::Matrix3<NumberWith<kOrder>>& rotation, Block&& velocities) {
  const Eigen::Matrix3<NumberWith<kOrder>> to_frame = rotation.transpose();
  for (Eigen::Index j = 0; j < velocities.cols(); ++j) {
    const Eigen::Vector3<NumberWith<kOrder>> velocity = velocities.col(j);
    velocities.col(j).noalias() = to_frame * velocity;
  }
}

}  // namespace

template <int kOrder>
void ComputePoseError(const PoseWith<kOrder>& pose,
                      const Pose<overdot::Number<kOrder + 1>>& desired_pose,
                      TrackingRows<kOrder>& rows) {
  Require(IsRigid(Value(desired_pose)),
          "TrackPose: the desired pose is no rigid transformation; its rotation matrix has to "
          "consist of orthogonal unit vectors that form a right-handed frame");
  const PoseWith<kOrder> relative_pose = Compose(WithOrder<kOrder>(desired_pose).inverse(), pose);
  rows.error = PoseError(relative_pose);
  ChangeAxes<kOrder>(pose.linear(), rows.jacobian.template topRows<3>());
  ChangeAxes<kOrder>(pose.linear(), rows.jacobian.template bottomRows<3>());
  const Vector6<NumberWith<kOrder>> twist = WithOrder<kOrder>(BodyTwist(desired_pose));
  rows.reference_velocity = MapTwist(relative_pose.inverse(), twist);
}

template <int kOrder>
void ComputeOrientationError(const Eigen::Matrix3<NumberWith<kOrder>>& rotation,
                             const Eigen::Matrix3<overdot::Number<kOrder + 1>>& desired_rotation,
                             TrackingRows<kOrder>& rows) {
  Require(IsRotation(Value(desired_rotation)),
          "TrackOrientation: the desired orientation is no rotation; its columns have to be "
          "orthogonal unit vectors that form a right-handed frame");
  const Eigen::Matrix3<NumberWith<kOrder>> desired = WithOrder<kOrder>(desired_rotation);
  rows.error = RotationError((desired.transpose() * rotation).eval());
  ChangeAxes<kOrder>(rotation, rows.jacobian);
  const Eigen::Vector3<NumberWith<kOrder>> angular_velocity =
      WithOrder<kOrder>(AngularVelocity(desired_rotation, Dt(desired_rotation)));
  rows.reference_velocity = rotation.transpose() * angular_velocity;
}

template <int kOrder>
Eigen::Matrix<NumberWith<kOrder>, 2, 3> ComputeDirectionError(
    const Eigen::Matrix3<NumberWith<kOrder>>& rotation, const Eigen::Vector3d& axis,
    const Eigen::Vector3<overdot::Number<kOrder + 1>>& desired_direction,
    TrackingRows<kOrder>& rows) {
  using Entry = NumberWith<kOrder>;
  using Vector = Eigen::Vector3<Entry>;
  const Eigen::Vector3d desired_value = Value(desired_direction);
  Require(axis.allFinite() && axis.norm() > 0.0, "TrackDirection: the axis is zero or not finite");
  Require(desired_value.allFinite() && desired_value.norm() > 0.0,
          "TrackDirection: the desired direction is zero or not finite");
  const Eigen::Vector3d a = axis.normalized();
  const Eigen::Vector3d b1 = a.unitOrthogonal();  // b1, b2 and a form a right-handed frame
  const Eigen::Vector3d b2 = a.cross(b1);
  const Eigen::Vector3<overdot::Number<kOrder + 1>> desired =
      desired_direction / sqrt(desired_direction.squaredNorm());
  const Vector direction = WithOrder<kOrder>(desired);

  // The direction u halfway between both, seen from the frame. The error is 2 u × a
  Vector halfway = a.cast<Entry>() + rotation.transpose() * direction;
  using std::sqrt;
  const Entry length = sqrt(halfway.squaredNorm());
  if (CoefficientOf(length, 0) > 1e-9) {
    halfway /= length;
  } else {
    halfway = b1.cast<Entry>();  // opposite directions: all ways are the same
  }
  rows.error[0] = 2.0 * b2.cast<Entry>().dot(halfway);
  rows.error[1] = -2.0 * b1.cast<Entry>().dot(halfway);

  Eigen::Matrix<Entry, 2, 3> axes;
  axes.row(0) = (rotation * b1.cast<Entry>()).transpose();
  axes.row(1) = (rotation * b2.cast<Entry>()).transpose();
  const Vector change = WithOrder<kOrder>(Dt(desired));
  rows.reference_velocity = axes * direction.cross(change);
  return axes;
}

#define AXODE_INSTANTIATE(kOrder)                                                                  \
  template void ComputePoseError(                                                                  \
      const PoseWith<kOrder>&, const Pose<overdot::Number<(kOrder) + 1>>&, TrackingRows<kOrder>&); \
  template void ComputeOrientationError(const Eigen::Matrix3<NumberWith<(kOrder)>>&,               \
                                        const Eigen::Matrix3<overdot::Number<(kOrder) + 1>>&,      \
                                        TrackingRows<kOrder>&);                                    \
  template Eigen::Matrix<NumberWith<kOrder>, 2, 3> ComputeDirectionError(                          \
      const Eigen::Matrix3<NumberWith<(kOrder)>>&, const Eigen::Vector3d&,                         \
      const Eigen::Vector3<overdot::Number<(kOrder) + 1>>&, TrackingRows<kOrder>&)

AXODE_INSTANTIATE(0);
AXODE_INSTANTIATE(1);
AXODE_INSTANTIATE(2);
AXODE_INSTANTIATE(3);
AXODE_INSTANTIATE(4);

#undef AXODE_INSTANTIATE

}  // namespace axode::internal

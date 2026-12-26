#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/types.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/quaternion.h>
#include <axode/robot/internal/quaternion_motion.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace axode::internal {

template <int kOrder>
QuaternionMotion<kOrder>::QuaternionMotion(const Eigen::Ref<const Eigen::VectorXd>& coordinates,
                                           const Taylor<Vector6<double>, kOrder - 1>& twist) {
  const Eigen::Quaterniond unit = UnitQuaternion(coordinates.tail<4>());
  quaternion_[0] = CoordinatesOf(unit);
  rotation_[0] = unit.toRotationMatrix();
  position_[0].setZero();
  if (coordinates.size() == 7) position_[0] = coordinates.head<3>();

  // For the quaternion x = [w; u], it is ẇ = -½ uᵀ ω and u̇ = ½ (w ω + u × ω). In addition,
  // Ṙ = R S(ω) and ṗ = R v
  for (int k = 0; k < kOrder; ++k) {
    Eigen::Vector4d quaternion_rate = Eigen::Vector4d::Zero();
    Eigen::Matrix3d rotation_rate = Eigen::Matrix3d::Zero();
    Eigen::Vector3d position_rate = Eigen::Vector3d::Zero();
    for (int i = 0; i <= k; ++i) {
      const Eigen::Vector3d v = Linear(twist[k - i]);
      const Eigen::Vector3d w = Angular(twist[k - i]);
      const Eigen::Vector4d& x = quaternion_[i];
      quaternion_rate[0] -= 0.5 * x.tail<3>().dot(w);
      quaternion_rate.tail<3>() += 0.5 * (x[0] * w + x.tail<3>().cross(w));
      rotation_rate += rotation_[i] * Skew(w);
      position_rate += rotation_[i] * v;
    }
    quaternion_[k + 1] = quaternion_rate / (k + 1);
    rotation_[k + 1] = rotation_rate / (k + 1);
    position_[k + 1] = position_rate / (k + 1);
  }
}

template <int kOrder>
PoseWith<kOrder> QuaternionMotion<kOrder>::ToPose() const {
  PoseWith<kOrder> pose = PoseWith<kOrder>::Identity();
  for (int k = 0; k <= kOrder; ++k) {
    SetCoefficients(pose.linear(), k, rotation_[k]);
    SetCoefficients(pose.translation(), k, position_[k]);
  }
  return pose;
}

template class QuaternionMotion<0>;
template class QuaternionMotion<1>;
template class QuaternionMotion<2>;
template class QuaternionMotion<3>;
template class QuaternionMotion<4>;

}  // namespace axode::internal

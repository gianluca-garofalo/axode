/// @file
/// Motion of joints whose configuration contains a quaternion.
#ifndef AXODE_ROBOT_INTERNAL_QUATERNION_MOTION_H_
#define AXODE_ROBOT_INTERNAL_QUATERNION_MOTION_H_

#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

namespace axode::internal {

/// How the child of a spherical or a free joint moves with respect to the placement of the joint,
/// as coefficients of Taylor series.
template <int kOrder>
class QuaternionMotion {
 public:
  /// The coordinates of the joint are `[p; w; x; y; z]` or, for a spherical one, `[w; x; y; z]`.
  /// `twist` contains the coefficients of its velocity `[v; ω]` along the axes of the child, where
  /// `v` is zero for a spherical joint.
  ///
  /// Throws `std::invalid_argument` if the quaternion has the length zero.
  QuaternionMotion(const Eigen::Ref<const Eigen::VectorXd>& coordinates,
                   const Taylor<Vector6<double>, kOrder - 1>& twist);

  /// `p`
  [[nodiscard]] const Eigen::Vector3d& position(int k) const { return position_[k]; }
  /// `[w; x; y; z]`, which has the length one.
  [[nodiscard]] const Eigen::Vector4d& quaternion(int k) const { return quaternion_[k]; }
  /// The same motion as a pose.
  [[nodiscard]] PoseWith<kOrder> ToPose() const;

 private:
  Taylor<Eigen::Vector3d, kOrder> position_;
  Taylor<Eigen::Vector4d, kOrder> quaternion_;
  Taylor<Eigen::Matrix3d, kOrder> rotation_;
};

extern template class QuaternionMotion<0>;
extern template class QuaternionMotion<1>;
extern template class QuaternionMotion<2>;
extern template class QuaternionMotion<3>;
extern template class QuaternionMotion<4>;

}  // namespace axode::internal

#endif  // AXODE_ROBOT_INTERNAL_QUATERNION_MOTION_H_

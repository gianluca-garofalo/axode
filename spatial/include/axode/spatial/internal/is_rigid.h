/// @file
/// Check of poses.
#ifndef AXODE_SPATIAL_INTERNAL_IS_RIGID_H_
#define AXODE_SPATIAL_INTERNAL_IS_RIGID_H_

#include <axode/spatial/pose.h>

#include <Eigen/Core>
#include <Eigen/LU>

namespace axode::internal {

/// Whether a matrix describes a rotation, apart from rounding errors: its columns are orthogonal,
/// have unit length and form a right-handed frame.
///
/// The tolerance accepts every rotation that is given with six digits or in single precision, also
/// if it is the product of a hundred others.
[[nodiscard]] inline bool IsRotation(const Eigen::Matrix3d& matrix) {
  return matrix.allFinite() && matrix.isUnitary(1e-5) && matrix.determinant() > 0.0;
}

/// Whether a pose describes the place of a rigid body. The type of a pose does not guarantee it,
/// because every entry can be set on its own.
[[nodiscard]] inline bool IsRigid(const Pose<double>& pose) {
  return pose.translation().allFinite() && IsRotation(pose.linear());
}

}  // namespace axode::internal

#endif  // AXODE_SPATIAL_INTERNAL_IS_RIGID_H_

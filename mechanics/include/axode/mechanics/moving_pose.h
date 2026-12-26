/// @file
/// Poses with time derivatives.
///
/// A pose whose entries are numbers with derivatives describes a moving frame. Its velocity is
/// `[ṗ; ω]`, the velocity of the origin and the angular velocity, both along the axes of the frame
/// of reference.
#ifndef AXODE_MECHANICS_MOVING_POSE_H_
#define AXODE_MECHANICS_MOVING_POSE_H_

#include <axode/mechanics/internal/as_numbers.h>
#include <axode/spatial/internal/is_rigid.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/rotation.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/order.h>
#include <overdot/transform.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace axode {

/// Explains why a moving pose cannot be combined with a plain one.
template <int kOrder>
[[nodiscard]] auto Compose(const Pose<overdot::Number<kOrder>>& ab, const Pose<double>& bc) {
  static_assert(kOrder < 0,
                "the plain pose does not tell how it moves: use overdot::Constant(pose) if it does "
                "not, or PoseFromVelocity(pose, velocity)");
  return Compose(ab, overdot::Constant(bc));
}
template <int kOrder>
[[nodiscard]] auto Compose(const Pose<double>& ab, const Pose<overdot::Number<kOrder>>& bc) {
  static_assert(kOrder < 0,
                "the plain pose does not tell how it moves: use overdot::Constant(pose) if it does "
                "not, or PoseFromVelocity(pose, velocity)");
  return Compose(overdot::Constant(ab), bc);
}

/// Velocity `[ṗ; ω]` of a pose. It knows one derivative less than the pose, and
/// `Derivative<1>(Velocity(pose))` is the acceleration.
///
/// For a point that is fixed to the moving frame, use
/// `Dt(MapPoint(pose, overdot::Constant(point)))`.
template <int kOrder>
[[nodiscard]] auto Velocity(const Pose<overdot::Number<kOrder>>& pose) {
  const auto rotation_rate = Dt(pose.linear());
  Vector6<typename decltype(rotation_rate)::Scalar> velocity;
  velocity.template head<3>() = Dt(pose.translation());
  velocity.template tail<3>() = AngularVelocity(pose.linear(), rotation_rate);
  return velocity;
}

/// The same velocity along the axes of the moving frame, `[Rᵀ ṗ; Rᵀ ω]`. This is the twist `V` in
/// `Ḣ = H Hat(V)`.
///
/// The derivative of `Rᵀ ṗ` is not the acceleration `Rᵀ p̈` of the origin along these axes, because
/// the axes turn.
template <int kOrder>
[[nodiscard]] auto BodyTwist(const Pose<overdot::Number<kOrder>>& pose) {
  const auto velocity = Velocity(pose);
  Vector6<typename decltype(velocity)::Scalar> twist;
  twist.template head<3>() = pose.linear().transpose() * velocity.template head<3>();
  twist.template tail<3>() = pose.linear().transpose() * velocity.template tail<3>();
  return twist;
}

/// The pose with the given value and velocity `[ṗ; ω]`; the inverse of `Velocity`. It knows one
/// derivative more than the velocity, and only the first one if the velocity is plain. Throws
/// `std::invalid_argument` if the value is no rigid transformation.
template <typename Derived>
[[nodiscard]] auto PoseFromVelocity(const Pose<double>& value,
                                    const Eigen::MatrixBase<Derived>& velocity) {
  internal::RequireSize(velocity, 6, "PoseFromVelocity: the velocity");
  internal::Require(internal::IsRigid(value),
                    "PoseFromVelocity: the pose is no rigid transformation; its rotation matrix "
                    "has to consist of orthogonal unit vectors that form a right-handed frame");
  const Vector6<typename Derived::Scalar> twist = velocity;  // does not allocate memory
  const auto v = internal::AsNumbers(twist);
  const auto translation = FromRate(value.translation(), v.template head<3>());
  constexpr int kOrder = overdot::kOrderOf<decltype(translation)>;
  const auto angular_velocity = Skew(v.template tail<3>());
  Pose<overdot::Number<kOrder>> pose;
  pose.setIdentity();
  pose.linear() = overdot::FromRate<kOrder>(
      value.linear(), [&](const auto& rotation) { return (angular_velocity * rotation).eval(); });
  pose.translation() = translation;
  return pose;
}

}  // namespace axode

#endif  // AXODE_MECHANICS_MOVING_POSE_H_

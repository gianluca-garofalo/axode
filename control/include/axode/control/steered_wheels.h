/// @file
/// Vehicles with wheels that are steered independently.
///
/// The motion of the chassis is `[v_x; v_y; ω]`, the velocity of its origin along its own axes and
/// its rate of rotation.
#ifndef AXODE_CONTROL_STEERED_WHEELS_H_
#define AXODE_CONTROL_STEERED_WHEELS_H_

#include <axode/control/internal/arguments.h>
#include <axode/mechanics/internal/as_numbers.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <overdot/functions.h>
#include <overdot/number.h>
#include <overdot/order.h>

#include <Eigen/Core>

#include <cmath>
#include <numbers>
#include <optional>
#include <type_traits>

namespace axode {

/// Motion of a steered wheel with respect to the chassis, with `kOrder` time derivatives.
template <int kOrder>
struct WheelMotion {
  /// About the vertical axis. It is zero if the wheel points along the x-axis of the chassis.
  NumberWith<kOrder> angle = 0.0;
  /// Of the center of the wheel, negative if it rolls backwards.
  NumberWith<kOrder> speed = 0.0;
};

/// Steering angle and speed of a wheel for the given motion of the chassis.
///
/// As a wheel can roll in both directions, two angles in every turn are possible. The result is the
/// one next to the present angle, which may be larger than one turn.
///
/// A wheel that moves more slowly than `min_speed` keeps its present angle, because a vanishing
/// velocity has no direction. The speed is then the part of the velocity along this angle.
///
/// The drives need some time to turn the wheel. Until then, multiply the speed by the cosine of the
/// remaining angle, so that the wheels do not push the chassis in different directions. If a wheel
/// is too fast for its drive, make the whole motion of the chassis slower. That changes none of the
/// angles, so the vehicle stays on its path.
///
/// The motion of the chassis may be plain or have time derivatives. Those of the results are useful
/// as feedforward for the drives. A slow wheel turns fast if the direction of its velocity changes,
/// so limit the rate of the angle.
template <typename Derived>
[[nodiscard]] auto SteerWheel(const Eigen::Vector2d& position,
                              const Eigen::MatrixBase<Derived>& chassis_velocity,
                              double present_angle, double min_speed = 1e-4) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 3);
  internal::Require(min_speed > 0.0, "SteerWheel: the smallest speed has to be positive");
  const auto chassis = internal::AsNumbers(chassis_velocity);
  constexpr int kOrder = overdot::kOrderOf<decltype(chassis)>;
  const auto vx = chassis[0] - position.y() * chassis[2];
  const auto vy = chassis[1] + position.x() * chassis[2];
  if (std::hypot(Value(vx), Value(vy)) < min_speed) {
    const auto speed = std::cos(present_angle) * vx + std::sin(present_angle) * vy;
    return WheelMotion<kOrder>{present_angle, internal::NumberWithOrder<kOrder>(speed)};
  }
  const auto angle = atan2(vy, vx);
  const auto speed = sqrt(vx * vx + vy * vy);
  const double half_turns = std::round((present_angle - Value(angle)) / std::numbers::pi);
  const bool is_backwards = std::fmod(half_turns, 2.0) != 0.0;
  return WheelMotion<kOrder>{
      internal::NumberWithOrder<kOrder>(angle + half_turns * std::numbers::pi),
      internal::NumberWithOrder<kOrder>(is_backwards ? -speed : speed)};
}

namespace internal {

/// The unit vector `x` for which `xᵀ S x` is smallest and `rᵀ x` is not negative, or nothing if
/// there are several.
template <int kOrder>
[[nodiscard]] std::optional<Eigen::Vector3<NumberWith<kOrder>>> SmallestDirection(
    const Eigen::Matrix3<overdot::Number<kOrder>>& s,
    const Eigen::Vector3<overdot::Number<kOrder>>& r);

}  // namespace internal

/// Motion of a chassis whose wheels have the given steering angles, as a vector of unit length.
///
/// No wheel can move sideways, which determines the motion up to its magnitude and its sign. The
/// wheels roll forwards on average. If the angles do not fit together, the velocities to the side
/// are as small as possible.
///
/// The direction of travel is `atan2(v_y, v_x)`, and the vehicle turns about the point
/// `[-v_y; v_x] / ω`. In contrast to this point, the result also exists for parallel wheels.
///
/// The positions of the wheels are given with respect to the chassis, one per column. The result is
/// a vector `std::optional<...>` that is empty if the angles leave more than one motion, for
/// example if there are only two wheels and both have the same axis. It has as many time
/// derivatives as the angles.
template <typename Derived>
[[nodiscard]] auto ChassisDirection(const Eigen::Ref<const Eigen::Matrix2Xd>& positions,
                                    const Eigen::MatrixBase<Derived>& angles) {
  internal::Require(positions.cols() == angles.size() && positions.cols() >= 2,
                    "ChassisDirection: at least two wheels with one angle each are necessary");
  constexpr int kOrder = [] {
    if constexpr (std::is_arithmetic_v<typename Derived::Scalar>) {
      return 0;
    } else {
      return overdot::kOrderOf<Derived>;
    }
  }();
  static_assert(kOrder <= 4, "ChassisDirection is available with up to four time derivatives");
  using Entry = overdot::Number<kOrder>;
  const auto& evaluated_angles = internal::Evaluate(angles);
  Eigen::Matrix3<Entry> sideways = Eigen::Matrix3<Entry>::Zero();
  Eigen::Vector3<Entry> forwards = Eigen::Vector3<Entry>::Zero();
  for (Eigen::Index i = 0; i < positions.cols(); ++i) {
    const double x = positions(0, i);
    const double y = positions(1, i);
    const Entry angle = evaluated_angles[i];
    internal::Require(isfinite(angle), "ChassisDirection: an angle is NaN or infinite");
    const auto [sine, cosine] = SinCos(angle);
    // The velocity of the wheel is `across.dot(motion)` along its axis and `along.dot(motion)` in
    // the direction in which it rolls
    const Eigen::Vector3<Entry> across(-sine, cosine, x * cosine + y * sine);
    const Eigen::Vector3<Entry> along(cosine, sine, x * sine - y * cosine);
    sideways += across * across.transpose();
    forwards += along;
  }
  return internal::SmallestDirection<kOrder>(sideways, forwards);
}

}  // namespace axode

#endif  // AXODE_CONTROL_STEERED_WHEELS_H_

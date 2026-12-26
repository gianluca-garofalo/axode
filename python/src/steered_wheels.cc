#include "python/src/arguments.h"
#include "python/src/module.h"
#include "python/src/types.h"

#include <axode/control/steered_wheels.h>
#include <overdot/matrix.h>
#include <overdot/order.h>

#include <Eigen/Core>
#include <nanobind/nanobind.h>

#include <algorithm>
#include <optional>

namespace axode::python {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using Eigen::Vector2d;
using Eigen::Vector3d;
using Eigen::VectorXd;

void AddSteeredWheels(nb::module_& m) {
  m.def(
      "steer_wheel",
      [](const Vector2d& position, const AnyArray& any_velocity, double present_angle,
         double min_speed) {
        const auto steer = [&](const auto& velocity) {
          const auto motion = SteerWheel(position, velocity, present_angle, min_speed);
          return nb::make_tuple(ToPython(motion.angle), ToPython(motion.speed));
        };
        if (!any_velocity.has_derivatives()) {
          return steer(FromPython<Vector3d, 0>(any_velocity, "chassis_velocity"));
        }
        const Array& array = *nb::inst_ptr<Array>(any_velocity.object);
        return overdot::python::WithOrder(array.order(), [&](auto k) {
          return steer(overdot::python::FromArray<Vector3d, k>(array));
        });
      },
      "position"_a, "chassis_velocity"_a, "present_angle"_a, "min_speed"_a = 1e-4,
      nb::sig("def steer_wheel(position: numpy.typing.ArrayLike, chassis_velocity: overdot.Array | "
              "numpy.typing.ArrayLike, present_angle: float, min_speed: float = 0.0001) -> "
              "tuple[float | overdot.Array, float | overdot.Array]"),
      R"(Steering angle and speed of a wheel for the given motion of the chassis::

    angle, speed = axode.steer_wheel([0.3, 0.2], [vx, vy, omega], angle)

As a wheel can roll in both directions, two angles in every turn are possible. The result is the one
next to the present angle, which may be larger than one turn. It is zero if the wheel points along
the x-axis of the chassis. The speed is the one of the center of the wheel, which is negative if it
rolls backwards.

A wheel that moves more slowly than ``min_speed`` keeps its present angle, because a vanishing
velocity has no direction. The speed is then the part of the velocity along this angle.

The drives need some time to turn the wheel. Until then, multiply the speed by the cosine of the
remaining angle, so that the wheels do not push the chassis in different directions. If a wheel is
too fast for its drive, make the whole motion of the chassis slower. That changes none of the angles,
so the vehicle stays on its path.

The motion of the chassis may be plain or have time derivatives. Those of the results are useful as
feedforward for the drives. A slow wheel turns fast if the direction of its velocity changes, so
limit the rate of the angle.)");
  m.def(
      "chassis_direction",
      [](const Eigen::Matrix<double, Eigen::Dynamic, 2>& positions,
         const AnyArray& any_angles) -> std::optional<AnyResult> {
        // The derivatives of a constant are zero, so there is no reason to compute them
        const bool is_constant = OrderOf(any_angles) == overdot::kConstant;
        const int order = is_constant ? 0 : OrderOf(any_angles);
        return WithOrder<kMaxMotionOrder>(order, [&](auto k) -> std::optional<AnyResult> {
          const auto angles = FromPython<VectorXd, k>(any_angles, "angles");
          const auto direction = ChassisDirection(positions.transpose(), angles);
          if (!direction) return std::nullopt;
          if constexpr (k == 0) {
            if (is_constant) return Result(overdot::Constant(*direction));
          }
          return Result(*direction);
        });
      },
      "positions"_a, "angles"_a,
      R"(Motion ``[vx, vy, omega]`` of a chassis whose wheels have the given steering angles, as a
vector of unit length.

No wheel can move sideways, which determines the motion up to its magnitude and its sign. The wheels
roll forwards on average. If the angles do not fit together, the velocities to the side are as small
as possible.

The direction of travel is ``atan2(vy, vx)``, and the vehicle turns about the point
``[-vy, vx] / omega``. In contrast to this point, the result also exists for parallel wheels.

The positions of the wheels are given with respect to the chassis, one per row. The result is
``None`` if the angles leave more than one motion, for example if there are only two wheels and both
have the same axis. It has as many time derivatives as the angles.)");
}

}  // namespace axode::python

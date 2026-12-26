/// @file
/// The accuracy of inertias.
#ifndef AXODE_ROBOT_INTERNAL_INERTIA_SIZE_H_
#define AXODE_ROBOT_INTERNAL_INERTIA_SIZE_H_

#include <axode/robot/inertia.h>
#include <axode/robot/internal/arrays.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

#include <limits>

namespace axode::internal {

/// The size of the terms that make up the inertia of one or several bodies.
///
/// They can cancel each other. If the mass of a link is on the axis of its joint, the joint has no
/// inertia, but rounding errors remain. They must not be taken for a small inertia, which would
/// lead to huge accelerations instead of an error.
class InertiaSize {
 public:
  /// No mass.
  InertiaSize() = default;
  /// One body at the given pose.
  InertiaSize(const Pose<double>& pose, const Inertia& inertia)
      : mass_(inertia.mass()),
        angular_(inertia.rotational_inertia().trace() +
                 inertia.mass() * pose.translation().squaredNorm()) {}

  InertiaSize& operator+=(const InertiaSize& other) {
    mass_ += other.mass_;
    angular_ += other.angular_;
    return *this;
  }

  /// How large the rounding errors may be in the inertia of a motion with the twist `[v; ω]`, if it
  /// is computed in a number of steps, for example one per degree of freedom.
  [[nodiscard]] double RoundingError(const Vector6<double>& twist, int num_steps) const {
    return 10.0 * num_steps * std::numeric_limits<double>::epsilon() *
           (mass_ * Linear(twist).squaredNorm() + angular_ * Angular(twist).squaredNorm());
  }

 private:
  double mass_ = 0.0;
  double angular_ = 0.0;
};

}  // namespace axode::internal

#endif  // AXODE_ROBOT_INTERNAL_INERTIA_SIZE_H_

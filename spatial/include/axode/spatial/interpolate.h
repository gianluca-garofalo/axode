/// @file
/// Motion from one pose to another.
#ifndef AXODE_SPATIAL_INTERPOLATE_H_
#define AXODE_SPATIAL_INTERPOLATE_H_

#include <axode/spatial/exponential.h>
#include <axode/spatial/internal/scalar.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>

namespace axode {

/// Pose on the screw motion between two poses, where `progress` is 0 at `from` and 1 at `to`.
///
/// The progress is the only thing that depends on time. If it is a number with time derivatives,
/// the result is a pose with time derivatives, which can serve as the reference of a controller.
/// With a constant progress, the function is a low-pass filter for poses that are measured one
/// after the other: `estimate = Interpolate(estimate, measurement, 0.1)`.
template <typename Scalar, typename Progress>
[[nodiscard]] auto Interpolate(const Pose<Scalar>& from, const Pose<Scalar>& to,
                               const Progress& progress) {
  using Result = internal::ResultScalar<Scalar, Progress>;
  using Fixed = internal::FixedScalar<Scalar, Progress>;
  const Vector6<Scalar> screw = Log(Pose<Scalar>(from.inverse() * to));
  const Vector6<Result> twist = screw.template cast<Fixed>() * static_cast<Result>(progress);
  return Compose(Pose<Fixed>(from.template cast<Fixed>()), Exp(twist));
}

}  // namespace axode

#endif  // AXODE_SPATIAL_INTERPOLATE_H_

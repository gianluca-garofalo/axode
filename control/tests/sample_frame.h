/// @file
/// Frames of a mechanical system for the tests.
#ifndef AXODE_CONTROL_TESTS_SAMPLE_FRAME_H_
#define AXODE_CONTROL_TESTS_SAMPLE_FRAME_H_

#include "mechanics/tests/sample_system.h"
#include "test_support/samples.h"

#include <axode/mechanics/internal/as_numbers.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/moving_pose.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>

namespace axode {

/// A frame that moves with the system whose velocity is `SomeVelocity`. Its Jacobian has no special
/// properties, except that it belongs to this motion.
template <int kOrder>
[[nodiscard]] MovingFrame<kOrder> SomeFrame(Eigen::Index size, int seed) {
  const auto pose = test_support::SomePose(overdot::Time<kOrder + 1>(kTime), seed);
  const overdot::VectorX<kOrder> v = internal::AsNumbers(SomeVelocity<kOrder>(size));
  overdot::MatrixX<kOrder> jacobian =
      test_support::SomeMatrix(overdot::Time<kOrder>(kTime), 6, size, seed + 20);
  jacobian += (Velocity(pose) - jacobian * v).eval() * v.transpose() / v.squaredNorm();
  return {internal::WithOrder<kOrder>(pose), First<kOrder>(jacobian)};
}

}  // namespace axode

#endif  // AXODE_CONTROL_TESTS_SAMPLE_FRAME_H_

/// @file
/// Frames that move with a mechanical system, such as the hand of a robot.
#ifndef AXODE_MECHANICS_MOVING_FRAME_H_
#define AXODE_MECHANICS_MOVING_FRAME_H_

#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/pose.h>
#include <overdot/number.h>
#include <overdot/order.h>
#include <overdot/transform.h>

#include <Eigen/Core>

#include <utility>

namespace axode {

/// Pose of a frame, and how its velocity depends on the velocity `v` of the system:
///
///     [ṗ; ω] = J v
///
/// A force `f` and a moment `n` that act at the origin of the frame have the same effect on the
/// system as the generalized forces `Jᵀ [f; n]`. The frame of reference may move with the system as
/// well, like one hand that is seen from the other one.
///
/// Pose and Jacobian know `kOrder` time derivatives. `FrameMotion` computes them for a robot. Those
/// of a hand-written model or of another library can be filled in, where the Jacobian and the
/// velocity of the system determine how the pose changes:
///
/// @code
/// axode::MovingFrame<1> hand(nv);  // allocates the memory
/// // In every cycle, from the pose, the Jacobian and its rate of change as plain matrices
/// hand.pose = axode::PoseFromVelocity(pose, jacobian * v);
/// hand.jacobian = overdot::views::WithDerivatives(jacobian, jacobian_rate);
/// @endcode
///
/// Do not leave out the rate by declaring the Jacobian as `overdot::Constant`: it changes whenever
/// the system moves. If the rate is unknown, take the difference to the previous cycle, divided by
/// the time step.
template <int kOrder>
struct MovingFrame {
  static_assert(0 <= kOrder && kOrder <= 4,
                "MovingFrame is available with up to four time derivatives");

  /// A frame that does not move, for a system with `nv` velocities. To place it somewhere else than
  /// at the origin, use `frame.pose = pose.cast<overdot::Number<kOrder>>()`.
  EIGEN_ALWAYS_INLINE explicit MovingFrame(Eigen::Index nv)
      : jacobian(Matrix6XWith<kOrder>::Zero(6, nv)) {
    internal::CheckBinaryCompatibility();
  }
  EIGEN_ALWAYS_INLINE MovingFrame(const PoseWith<kOrder>& h, Matrix6XWith<kOrder> j)
      : pose(h), jacobian(std::move(j)) {
    internal::CheckBinaryCompatibility();
  }

  PoseWith<kOrder> pose = PoseWith<kOrder>::Identity();
  Matrix6XWith<kOrder> jacobian;
};

/// Writes the Jacobian of the `BodyTwist` of a frame, `[Rᵀ ṗ; Rᵀ ω] = result * v`.
///
/// The stride is the usual one. If it is left out, GCC and Clang give this function different names
/// in the compiled library.
template <int kOrder>
void BodyJacobian(const MovingFrame<kOrder>& frame,
                  Eigen::Ref<MatrixWith<kOrder>, 0, Eigen::OuterStride<>> result);

/// Writes the frame `c` with respect to `a`, from `b` with respect to `a` and `c` with respect to
/// `b`.
///
/// In this and the following functions, the result needs a Jacobian of the right size, and it can
/// be one of the arguments.
template <int kOrder>
void Compose(const MovingFrame<kOrder>& ab, const MovingFrame<kOrder>& bc, MovingFrame<kOrder>& ac);

/// The same for a frame `c` that is fixed to `b`: `Compose(hand, overdot::Constant(tool), result)`.
template <int kOrder>
void Compose(const MovingFrame<kOrder>& ab, const Pose<overdot::Number<overdot::kConstant>>& bc,
             MovingFrame<kOrder>& ac);

/// The same for a frame `b` that is fixed to `a`: `Compose(overdot::Constant(base), hand, result)`.
template <int kOrder>
void Compose(const Pose<overdot::Number<overdot::kConstant>>& ab, const MovingFrame<kOrder>& bc,
             MovingFrame<kOrder>& ac);

/// Writes the frame `a` with respect to `b`, from `b` with respect to `a`.
template <int kOrder>
void Inverse(const MovingFrame<kOrder>& ab, MovingFrame<kOrder>& ba);

/// A plain pose can only be used if nothing is said about derivatives. Otherwise, this explains
/// why.
template <int kOrder>
void Compose(const MovingFrame<kOrder>& ab, const Pose<double>& bc, MovingFrame<kOrder>& ac) {
  static_assert(kOrder == 0, "the plain pose does not tell how it moves: use overdot::Constant");
  Compose(ab, overdot::Constant(bc), ac);
}
template <int kOrder>
void Compose(const Pose<double>& ab, const MovingFrame<kOrder>& bc, MovingFrame<kOrder>& ac) {
  static_assert(kOrder == 0, "the plain pose does not tell how it moves: use overdot::Constant");
  Compose(overdot::Constant(ab), bc, ac);
}

}  // namespace axode

#endif  // AXODE_MECHANICS_MOVING_FRAME_H_

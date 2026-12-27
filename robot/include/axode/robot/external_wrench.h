/// @file
/// Generalized forces of a wrench that acts on a robot.
#ifndef AXODE_ROBOT_EXTERNAL_WRENCH_H_
#define AXODE_ROBOT_EXTERNAL_WRENCH_H_

#include <axode/mechanics/internal/order_of_result.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/types.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

namespace axode {

namespace internal {

/// `AddExternalWrench` for the coefficients of a wrench.
///
/// The stride is the usual one. If it is left out, GCC and Clang give this function different names
/// in the compiled library.
template <int kOrder>
void AddWrench(const KinematicsView<kOrder>& kinematics, const RobotModel& model,
               const Frame& frame, const Taylor<Vector6<double>, kOrder>& wrench,
               Eigen::Ref<VectorWith<kOrder>, 0, Eigen::InnerStride<1>> torques);

}  // namespace internal

/// Adds the generalized forces `Jᵀ [f; n]` of a force `f` at the origin of a frame and a moment `n`
/// to the last argument. Both are given along the axes of the world. `J` is the Jacobian of
/// `FrameMotion(model, frame)`, but it is not needed.
///
/// A force at another point, for example at a point of contact, also has the moment `r × f`, where
/// `r` leads from the origin of the frame to this point.
///
/// @code
/// const axode::Frame& hand = model.FindFrame("hand");
/// // In every cycle
/// total_torques = motor_torques;
/// AddExternalWrench(kinematics, hand, wrench, total_torques);
/// forward_dynamics.Update(kinematics, total_torques);
/// @endcode
///
/// If the generalized forces know time derivatives, up to four of them, the kinematics and the
/// wrench have to know at least as many. `overdot::views::Constant` is the right choice for a
/// wrench that does not change.
///
/// This does not allocate memory, so it can be used in a real-time loop.
template <int kMore, typename Derived, typename Torques>
void AddExternalWrench(const Kinematics<kMore>& kinematics, const Frame& frame,
                       const Eigen::MatrixBase<Derived>& wrench, Torques&& torques) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 6);
  constexpr int kOrder = internal::kOrderOfResult<Torques>;
  static_assert(kOrder <= 4, "AddExternalWrench is available with up to four time derivatives");
  const RobotModel& model = kinematics.model();
  internal::RequireSize(torques, model.nv(), "AddExternalWrench: the vector of torques");
  internal::Taylor<Vector6<double>, kOrder> coefficients;
  internal::CopyCoefficients(wrench, coefficients);
  internal::AddWrench<kOrder>(internal::KinematicsView<kOrder>(kinematics, model), model, frame,
                              coefficients, torques);
}

}  // namespace axode

#endif  // AXODE_ROBOT_EXTERNAL_WRENCH_H_

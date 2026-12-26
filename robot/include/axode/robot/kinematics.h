/// @file
/// Kinematics of a robot with time derivatives.
#ifndef AXODE_ROBOT_KINEMATICS_H_
#define AXODE_ROBOT_KINEMATICS_H_

#include <axode/mechanics/types.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/robot_state.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

namespace axode {

namespace internal {
template <int kOrder>
class KinematicsView;
}  // namespace internal

/// Motion of all bodies of a robot, with `kOrder` time derivatives.
///
/// It is updated once for every state of the robot. Afterwards, it is the input of all other
/// calculations, such as `FrameMotion` and `DynamicMatrices`:
///
/// @code
/// axode::Kinematics<1> kinematics(model);
/// axode::FrameMotion<1> hand(model, "hand");
/// // In every cycle
/// kinematics.Update(q, v);
/// hand.Update(kinematics);
/// const axode::Vector6<double> velocity = Value(hand.jacobian) * v;  // [ṗ; ω]
/// @endcode
///
/// The derivatives of the results depend on those of the motion, which can be given in two ways:
///
/// @code
/// axode::Kinematics<2> kinematics(model);
/// kinematics.Update(q, v, a);
/// kinematics.Update(path(overdot::Time<2>(t)));  // q as a function of time
/// @endcode
///
/// More derivatives than the acceleration can be given with
/// `Update(q, WithDerivatives(v, a, ...))`. Before the first update, the robot is at rest in its
/// neutral configuration.
///
/// All memory is allocated by the constructor, so the other functions can be used in a real-time
/// loop. An object belongs to one thread, but the model can be shared.
template <int kOrder>
class Kinematics {
  static_assert(0 <= kOrder && kOrder <= 4,
                "Kinematics is available with up to four time derivatives");

 public:
  /// At rest in the neutral configuration.
  explicit Kinematics(RobotModel model);

  /// Evaluates everything for a configuration that knows at least `kOrder` time derivatives. For
  /// `Kinematics<0>`, it can be a plain vector.
  ///
  /// Quaternions are normalized. Throws `std::invalid_argument` if one of them has the length zero,
  /// or if a number is not finite; then nothing changes.
  template <typename Derived>
  void Update(const Eigen::MatrixBase<Derived>& q) {
    state_.Set(q);
    Compute();
  }
  /// The same for a plain configuration and a velocity that knows at least `kOrder - 1` time
  /// derivatives. For `Kinematics<1>`, it can be a plain vector.
  template <typename Configuration, typename Velocity>
  void Update(const Eigen::MatrixBase<Configuration>& q, const Eigen::MatrixBase<Velocity>& v) {
    state_.Set(q, v);
    Compute();
  }
  /// The same for a plain configuration, velocity and acceleration; only for `Kinematics<2>`.
  template <typename Configuration, typename Velocity, typename Acceleration>
  void Update(const Eigen::MatrixBase<Configuration>& q, const Eigen::MatrixBase<Velocity>& v,
              const Eigen::MatrixBase<Acceleration>& a) {
    state_.Set(q, v, a);
    Compute();
  }

  [[nodiscard]] const RobotModel& model() const { return state_.model(); }
  /// Configuration of the last update, with quaternions of unit length.
  [[nodiscard]] const Eigen::VectorXd& configuration() const { return state_.configuration(); }
  /// Velocity of the last update with `kOrder - 1` time derivatives. `Kinematics<0>` does not know
  /// it.
  template <int kKnown = kOrder>  // a template is only compiled if it is used
  [[nodiscard]] const VectorWith<kKnown - 1>& velocity() const {
    static_assert(kKnown > 0, "Kinematics<0> does not know the velocity: use Kinematics<1>");
    return state_.velocity();
  }

  /// Pose of a frame with respect to a frame of reference, which is the world or any other frame
  /// of the robot. `FrameMotion` computes the Jacobian as well.
  [[nodiscard]] PoseWith<kOrder> PoseOf(const Frame& frame,
                                        const Frame& reference = BodyId::kWorld) const;

 private:
  template <int kLess>
  friend class internal::KinematicsView;

  void Compute();

  // Everything is given in the *working frame*: an inertial frame with the axes of the world, whose
  // origin currently coincides with that of the first body. Twists and wrenches are simplest in an
  // inertial frame, and one near the robot keeps them accurate if the robot is far away from the
  // origin of the world.
  internal::RobotState<kOrder> state_;
  Eigen::Vector3d origin_ = Eigen::Vector3d::Zero();  // of the working frame in the world
  internal::BodyArray<Pose<double>> poses_;
  internal::Taylor<internal::BodyArray<Vector6<double>>, kOrder - 1> twists_;
  // The twists of all screws, one per column
  internal::Taylor<Matrix6X<double>, kOrder> screws_;
};

extern template class Kinematics<0>;
extern template class Kinematics<1>;
extern template class Kinematics<2>;
extern template class Kinematics<3>;
extern template class Kinematics<4>;

}  // namespace axode

#endif  // AXODE_ROBOT_KINEMATICS_H_

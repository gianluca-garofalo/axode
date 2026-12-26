/// @file
/// Torques that a robot needs for a given motion.
#ifndef AXODE_ROBOT_INVERSE_DYNAMICS_H_
#define AXODE_ROBOT_INVERSE_DYNAMICS_H_

#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/types.h>
#include <axode/robot/inertia.h>
#include <axode/robot/internal/robot_state.h>
#include <axode/robot/joint.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>

#include <Eigen/Core>

#include <cstddef>
#include <type_traits>
#include <vector>

namespace axode {

/// The generalized forces `τ = M v̇ + C v + g` for a given motion, with `kOrder` time derivatives.
///
/// This takes much less time than to compute the matrices, and it does not need the `Kinematics`:
///
/// @code
/// axode::InverseDynamics inverse_dynamics(model);
/// // In every cycle
/// inverse_dynamics.Update(q, v, a);
/// const Eigen::VectorXd& torques = inverse_dynamics.torques();
/// @endcode
///
/// The time derivatives of the torques are needed, for example, for robots with elastic joints.
/// They depend on more derivatives of the motion, which are given by a configuration or a velocity
/// that knows them: `Update(path(overdot::Time<kOrder + 2>(t)))`.
///
/// For the wrench that a force-torque sensor measures, describe the sensor as a `Joint::Free` that
/// does not move: its torques are the force and the moment on everything behind it, along its axes.
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop. An
/// object belongs to one thread, but the model can be shared.
template <int kOrder = 0>
class InverseDynamics {
  static_assert(0 <= kOrder && kOrder <= 3,
                "InverseDynamics is available with up to three time derivatives");

 public:
  /// At rest in the neutral configuration.
  explicit InverseDynamics(RobotModel model);

  /// For a plain configuration, velocity and acceleration; only without time derivatives. Zeros for
  /// `v` and `a` give the torques that compensate gravity.
  ///
  /// Quaternions are normalized. Throws `std::invalid_argument` if one of them has the length zero,
  /// or if a number is not finite; then nothing changes.
  template <typename Configuration, typename Velocity, typename Acceleration>
  void Update(const Eigen::MatrixBase<Configuration>& q, const Eigen::MatrixBase<Velocity>& v,
              const Eigen::MatrixBase<Acceleration>& a) {
    state_.Set(q, v, a);
    Compute();
  }
  /// The same for a velocity that knows at least `kOrder + 1` time derivatives.
  template <typename Configuration, typename Velocity>
  void Update(const Eigen::MatrixBase<Configuration>& q, const Eigen::MatrixBase<Velocity>& v) {
    static_assert(kOrder > 0 || !std::is_same_v<typename Velocity::Scalar, double>,
                  "the torques also depend on the acceleration: use Update(q, v, a). Zeros for v "
                  "and a give the torques of gravity");
    state_.Set(q, v);
    Compute();
  }
  /// The same for a configuration that knows at least `kOrder + 2` time derivatives.
  template <typename Derived>
  void Update(const Eigen::MatrixBase<Derived>& q) {
    static_assert(kOrder > 0 || !std::is_same_v<typename Derived::Scalar, double>,
                  "the torques also depend on the velocity and the acceleration: use "
                  "Update(q, v, a). Zeros for v and a give the torques of gravity");
    state_.Set(q);
    Compute();
  }

  [[nodiscard]] const RobotModel& model() const { return state_.model(); }
  /// Result of the last update, or gravity compensation in the neutral configuration before the
  /// first one.
  [[nodiscard]] const VectorWith<kOrder>& torques() const { return torques_; }

 private:
  template <int kLast>
  using Vectors = internal::Taylor<Eigen::Vector3d, kLast>;
  static constexpr int kTwistOrder = kOrder + 1;

  // Bodies that cannot move with respect to each other, and the joint in front of them. It has one
  // degree of freedom, or it is a spherical or a free joint. The vectors are given in a frame that
  // is fixed to the bodies. The first segment is the world.
  struct Segment {
    std::size_t parent = 0;
    Pose<double> placement = Pose<double>::Identity();  // in the parent if the joint is neutral
    Joint joint = {};
    int q_index = 0;
    int v_index = 0;
    Inertia inertia = {};
    // Whether the joint slides along the z-axis of the frame and turns about it. This is the usual
    // case, and it saves many operations.
    bool is_along_z = false;
    double slide = 0.0;
    double turn = 0.0;

    // Present pose and twist with respect to the parent
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Vectors<kTwistOrder> joint_linear = {};
    Vectors<kTwistOrder> joint_angular = {};
    // Twist, and the wrench on this segment and all that follow
    Vectors<kTwistOrder> linear = {};
    Vectors<kTwistOrder> angular = {};
    Vectors<kOrder> force = {};
    Vectors<kOrder> moment = {};
  };

  [[nodiscard]] static std::vector<Segment> MakeSegments(const RobotModel& model);
  void Compute();
  template <bool kAlongZ>
  void ComputeMotion(Segment& segment) const;
  template <bool kAlongZ>
  void ComputeTorques(Segment& segment);

  internal::RobotState<kOrder + 2> state_;
  std::vector<Segment> segments_;
  VectorWith<kOrder> torques_;
};

extern template class InverseDynamics<0>;
extern template class InverseDynamics<1>;
extern template class InverseDynamics<2>;
extern template class InverseDynamics<3>;

}  // namespace axode

#endif  // AXODE_ROBOT_INVERSE_DYNAMICS_H_

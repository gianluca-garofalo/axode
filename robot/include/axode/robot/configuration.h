/// @file
/// Configurations of robots that change over time.
///
/// Their derivatives are not simply velocities, because spherical and free joints describe
/// orientations by quaternions. `Joint` explains the configuration and the velocity of every joint.
///
/// The functions write into their last argument, which has to have the right size. They do not
/// allocate memory. The type of this argument says how many time derivatives are needed: none for
/// `Eigen::VectorXd`, and two for `overdot::VectorX<2>`.
#ifndef AXODE_ROBOT_CONFIGURATION_H_
#define AXODE_ROBOT_CONFIGURATION_H_

#include <axode/mechanics/internal/order_of_result.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/types.h>
#include <axode/robot/internal/quaternion_motion.h>
#include <axode/robot/internal/robot_state.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/types.h>
#include <overdot/number.h>
#include <overdot/order.h>

#include <Eigen/Core>

#include <limits>

namespace axode {

/// The velocity of a robot from its configuration, which has to know one time derivative more than
/// the result.
///
/// The velocities of spherical and free joints are given along the axes of the body itself; see
/// `Joint`. This is different for `Velocity(pose)`, which is given along the axes of the reference.
///
/// The quaternions of these joints do not have to be exactly of unit length, so the configuration
/// can come from an interpolation that does not care about them.
///
/// @code
/// Eigen::VectorXd v(model.nv());
/// Velocity(model, path(overdot::Time<1>(t)), v);
/// @endcode
template <typename Derived, typename Result>
void Velocity(const RobotModel& model, const Eigen::MatrixBase<Derived>& q, Result&& result) {
  internal::RequireSize(q, model.nq(), "Velocity: the configuration");
  internal::RequireSize(result, model.nv(), "Velocity: the result");
  internal::ComputeVelocity<internal::kOrderOfResult<Result>>(model, q, result);
}

/// The configuration that has the value `q` and changes with the given velocity; the inverse of
/// `Velocity`. Quaternions are normalized.
///
/// The velocity may know one time derivative less than the result, which knows one to four of them.
/// It can therefore be a plain vector for a result with a single one:
///
/// @code
/// overdot::VectorX<1> motion(model.nq());
/// ConfigurationFromVelocity(model, q, v, motion);
/// @endcode
template <typename Derived, typename Result>
void ConfigurationFromVelocity(const RobotModel& model, const Eigen::Ref<const Eigen::VectorXd>& q,
                               const Eigen::MatrixBase<Derived>& velocity, Result&& result) {
  constexpr int kOrder = internal::kOrderOfResult<Result>;
  static_assert(1 <= kOrder && kOrder <= 4,
                "ConfigurationFromVelocity is available with one to four time derivatives");
  internal::RequireSize(q, model.nq(), "ConfigurationFromVelocity: the configuration");
  internal::RequireSize(velocity, model.nv(), "ConfigurationFromVelocity: the velocity");
  internal::RequireSize(result, model.nq(), "ConfigurationFromVelocity: the result");
  const auto& v = internal::WithOrder<kOrder - 1>(velocity);
  for (const Body& body : model.bodies()) {
    const int nv = body.joint.nv();
    if (internal::HasQuaternion(body.joint)) {
      internal::Taylor<Vector6<double>, kOrder - 1> twist(Vector6<double>::Zero());
      for (int k = 0; k < kOrder; ++k) {
        twist[k].tail(nv) = internal::CoefficientsOf(v.segment(body.v_index, nv), k);
      }
      const internal::QuaternionMotion<kOrder> motion(q.segment(body.q_index, nv + 1), twist);
      for (int k = 0; k <= kOrder; ++k) {
        const int i = body.q_index + nv - 3;  // where the quaternion begins
        internal::SetCoefficients(result.template segment<4>(i), k, motion.quaternion(k));
        if (i == body.q_index) continue;
        internal::SetCoefficients(result.template segment<3>(i - 3), k, motion.position(k));
      }
      continue;
    }
    for (int i = 0; i < nv; ++i) {
      auto& position = result[body.q_index + i];
      internal::SetCoefficient(position, 0, q[body.q_index + i]);
      for (int k = 0; k < kOrder; ++k) {
        const double rate = internal::CoefficientOf(v[body.v_index + i], k);
        internal::SetCoefficient(position, k + 1, rate / (k + 1));
      }
    }
  }
}

/// The time derivative `q̇` of the configuration for the velocity `v`.
///
/// It is simply `v` if every joint has one coordinate per degree of freedom. It has another size if
/// there are spherical or free joints, whose quaternions change differently. This is what
/// integrators need that only know vectors, such as those of Runge and Kutta:
///
/// @code
/// // The rate of change of the state x = [q; v]
/// const auto rate = [&](const Eigen::VectorXd& x, Eigen::VectorXd& result) {
///   kinematics.Update(x.head(model.nq()), x.tail(model.nv()));
///   forward_dynamics.Update(kinematics, torques);
///   ConfigurationRate(model, x.head(model.nq()), x.tail(model.nv()), result.head(model.nq()));
///   result.tail(model.nv()) = forward_dynamics.acceleration();
/// };
/// @endcode
///
/// The quaternions keep their lengths, apart from the errors of the integrator. These do no harm,
/// because everything in this library normalizes quaternions.
void ConfigurationRate(const RobotModel& model, const Eigen::Ref<const Eigen::VectorXd>& q,
                       const Eigen::Ref<const Eigen::VectorXd>& v,
                       Eigen::Ref<Eigen::VectorXd> result);

/// Positions of the degrees of freedom, one entry for each, with the velocity as their rate of
/// change. They belong to the `Limits` of a robot.
///
/// The value is NaN for spherical and free joints, which have no coordinate per degree of freedom.
template <int kMore, typename Result>
void DofPositions(const Kinematics<kMore>& kinematics, Result&& result) {
  constexpr int kOrder = internal::kOrderOfResult<Result>;
  static_assert(kMore >= kOrder, "the kinematics know too few time derivatives");
  const RobotModel& model = kinematics.model();
  internal::RequireSize(result, model.nv(), "DofPositions: the result");
  for (const Body& body : model.bodies()) {
    const bool has_position = body.joint.type() == Joint::Type::kScrews;
    for (int i = 0; i < body.joint.nv(); ++i) {
      const int dof = body.v_index + i;
      auto& position = result[dof];
      internal::SetCoefficient(position, 0,
                               has_position ? kinematics.configuration()[body.q_index + i]
                                            : std::numeric_limits<double>::quiet_NaN());
      if constexpr (kOrder > 0) {
        for (int k = 0; k < kOrder; ++k) {
          const double rate = internal::CoefficientOf(kinematics.velocity()[dof], k);
          internal::SetCoefficient(position, k + 1, rate / (k + 1));
        }
      }
    }
  }
}

/// How far a robot is from a desired configuration, with `kOrder` time derivatives and with one
/// entry per degree of freedom.
///
/// If a joint has one coordinate per degree of freedom, the error is `q - q_d`, and the reference
/// velocity is `q̇_d`. For spherical and free joints, the error is the `RotationError` or the
/// `PoseError` of the pose of the child with respect to the desired one. The reference velocity is
/// then the twist of the desired pose, given in the frame of the child.
///
/// @code
/// const auto home = overdot::Constant(model.NeutralConfiguration());
/// axode::ConfigurationError<1> posture(model);
/// // In every cycle
/// kinematics.Update(q, v);
/// posture.Update(kinematics, home);
/// TrackJoints(posture.error(), posture.reference_velocity(), task);
/// @endcode
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
template <int kOrder>
class ConfigurationError {
  static_assert(0 <= kOrder && kOrder <= 4,
                "ConfigurationError is available with up to four time derivatives");

 public:
  explicit ConfigurationError(RobotModel model);

  /// The kinematics may know more than `kOrder` time derivatives. The desired configuration has to
  /// know at least one more than that, or to be constant.
  ///
  /// Throws `std::invalid_argument` if one of its quaternions has the length zero.
  template <int kMore, typename Derived>
  void Update(const Kinematics<kMore>& kinematics, const Eigen::MatrixBase<Derived>& desired) {
    static_assert(kMore >= kOrder, "the kinematics know too few time derivatives");
    static_assert(overdot::kOrderOf<Derived> > kOrder,
                  "the desired configuration has to know its velocity, that is, one time "
                  "derivative more than ConfigurationError");
    internal::Require(kinematics.model() == model_, "the kinematics belong to another robot model");
    internal::RequireSize(desired, model_.nq(), "ConfigurationError: the desired configuration");
    if constexpr (kOrder > 0) internal::CopyCoefficients(kinematics.velocity(), velocity_);
    internal::CopyCoefficients(desired, desired_);
    Compute(kinematics.configuration());
  }

  [[nodiscard]] const RobotModel& model() const { return model_; }
  /// Zero before the first update, and so is the reference velocity.
  [[nodiscard]] const VectorWith<kOrder>& error() const { return error_; }
  /// With this velocity, the robot would follow the motion of the desired configuration, and the
  /// error would not change.
  [[nodiscard]] const VectorWith<kOrder>& reference_velocity() const { return reference_velocity_; }

 private:
  void Compute(const Eigen::VectorXd& configuration);
  void ComputeQuaternionJoint(const Body& body, const Eigen::VectorXd& configuration);

  RobotModel model_;
  internal::Taylor<Eigen::VectorXd, kOrder - 1> velocity_;
  internal::Taylor<Eigen::VectorXd, kOrder + 1> desired_;
  VectorWith<kOrder> error_;
  VectorWith<kOrder> reference_velocity_;
};

extern template class ConfigurationError<0>;
extern template class ConfigurationError<1>;
extern template class ConfigurationError<2>;
extern template class ConfigurationError<3>;
extern template class ConfigurationError<4>;

}  // namespace axode

#endif  // AXODE_ROBOT_CONFIGURATION_H_

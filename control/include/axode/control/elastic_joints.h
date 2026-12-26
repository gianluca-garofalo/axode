/// @file
/// Systems whose motors drive the joints through springs.
///
/// With the positions `q` of the joints and `r` of the motors, both as seen from the joints, the
/// system and its motors satisfy
///
///     M(q) q̈ + C(q, q̇) q̇ + g(q) = τ
///     B r̈ + τ = u
///     τ = K (r - q) + D (ṙ - q̇)
///
/// with the torques `τ` of the springs and `u` of the motors.
///
/// A desired motion of the joints determines the one of the motors, and hence their torques. If the
/// springs have no damping, all of this can be calculated:
///
/// @code
/// axode::InverseDynamics<2> joints(model);
/// overdot::VectorX<2> r(model.nv());
/// Eigen::VectorXd u(model.nv());
/// // In every cycle, for a desired motion that knows four time derivatives
/// joints.Update(q);
/// transmission.MotorPositions(q, joints.torques(), r);
/// transmission.MotorTorques(r, joints.torques(), u);
/// @endcode
///
/// If the joints start at rest, they also have to start without acceleration and jerk. Otherwise,
/// the motors would have to start with another deflection of the springs, or with a velocity. The
/// usual polynomial of degree 5 does not satisfy this. One of degree 7 does, and one of degree 9
/// also avoids that the torques of the motors jump.
#ifndef AXODE_CONTROL_ELASTIC_JOINTS_H_
#define AXODE_CONTROL_ELASTIC_JOINTS_H_

#include <axode/control/internal/arguments.h>
#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/mechanics/internal/order_of_result.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/status.h>
#include <axode/spatial/internal/require.h>
#include <overdot/order.h>
#include <overdot/views.h>

#include <Eigen/Core>

#include <utility>

namespace axode {

/// Properties of an `ElasticTransmission`. All of them are symmetric matrices as seen from the
/// joints, with one row for each.
struct TransmissionParameters {
  Eigen::MatrixXd stiffness = {};      ///< `K`, positive definite
  Eigen::MatrixXd damping = {};        ///< `D`. It is zero if it is left out.
  Eigen::MatrixXd motor_inertia = {};  ///< `B`
};

namespace internal {

/// Throws `std::invalid_argument` if a function would write its result into a vector that it still
/// has to read. A formula that contains the result is not recognized.
template <typename Derived, typename Result>
void RequireOtherResult(const Eigen::MatrixBase<Derived>& argument, const Result& result,
                        const char* message) {
  if constexpr ((Derived::Flags & Eigen::DirectAccessBit) != 0) {
    const void* const read = argument.derived().data();
    const void* const written = result.data();
    Require(result.size() == 0 || read != written, message);
  }
}

}  // namespace internal

/// The springs and dampers between the motors of a system and its joints.
///
/// @code
/// const axode::ElasticTransmission transmission({.stiffness = k, .motor_inertia = b});
/// @endcode
///
/// An object never changes, so several threads can share it. The functions write into their last
/// argument, which has to have the right size and cannot take the place of another argument. They
/// do not allocate memory, so they can be used in a real-time loop. The type of the last argument
/// says how many time derivatives are needed: none for `Eigen::VectorXd`, and two for
/// `overdot::VectorX<2>`.
class ElasticTransmission {
 public:
  /// Throws `std::invalid_argument` if the matrices have different sizes, or if the stiffness is
  /// not symmetric and positive definite.
  EIGEN_ALWAYS_INLINE explicit ElasticTransmission(TransmissionParameters parameters)
      : parameters_(std::move(parameters)) {
    internal::CheckBinaryCompatibility();
    Initialize();
  }

  /// Number of joints.
  [[nodiscard]] Eigen::Index size() const { return compliance_.rows(); }
  [[nodiscard]] const TransmissionParameters& parameters() const { return parameters_; }
  /// `K⁻¹`
  [[nodiscard]] const Eigen::MatrixXd& compliance() const { return compliance_; }

  /// The torques `τ` of the springs and dampers. If there are dampers, the positions have to know
  /// one time derivative more than the result:
  ///
  /// @code
  /// transmission.SpringTorques(overdot::views::WithDerivatives(q, dq),
  ///                            overdot::views::WithDerivatives(r, dr), tau);
  /// @endcode
  ///
  /// Otherwise, `transmission.SpringTorques(q, r, tau)` is enough. Throws `std::invalid_argument`
  /// if this derivative is missing in spite of dampers.
  template <typename Joints, typename Motors, typename Result>
  void SpringTorques(const Eigen::MatrixBase<Joints>& joint_positions,
                     const Eigen::MatrixBase<Motors>& motor_positions, Result&& result) const {
    constexpr int kOrder = internal::kOrderOfResult<Result>;
    internal::RequireSize(joint_positions, size(), "SpringTorques: the vector of joint positions");
    internal::RequireSize(motor_positions, size(), "SpringTorques: the vector of motor positions");
    internal::RequireSize(result, size(), "SpringTorques: the result");
    constexpr const char* kSame = "SpringTorques: the result cannot replace the positions";
    internal::RequireOtherResult(joint_positions, result, kSame);
    internal::RequireOtherResult(motor_positions, result, kSame);
    const auto& motors = internal::Evaluate(motor_positions);
    const auto& joints = internal::Evaluate(joint_positions);
    const auto deflection = motors - joints;
    for (Eigen::Index i = 0; i < size(); ++i) {
      result[i] = internal::EntryOfProduct<kOrder>(parameters_.stiffness, deflection, i);
    }
    if constexpr (internal::KnowsMoreThan<kOrder, Joints>() &&
                  internal::KnowsMoreThan<kOrder, Motors>()) {
      const auto rate = overdot::views::Dt(deflection);
      for (Eigen::Index i = 0; i < size(); ++i) {
        result[i] += internal::EntryOfProduct<kOrder>(parameters_.damping, rate, i);
      }
    } else {
      internal::Require(!has_damping_,
                        "SpringTorques: because of the dampers, the positions have to know one "
                        "time derivative more: use overdot::views::WithDerivatives(q, dq)");
    }
  }

  /// The energy `½ (r - q)ᵀ K (r - q)` of the springs.
  template <typename Joints, typename Motors>
  [[nodiscard]] double SpringEnergy(const Eigen::MatrixBase<Joints>& joint_positions,
                                    const Eigen::MatrixBase<Motors>& motor_positions) const {
    internal::RequireSize(joint_positions, size(), "SpringEnergy: the vector of joint positions");
    internal::RequireSize(motor_positions, size(), "SpringEnergy: the vector of motor positions");
    const auto& motors = internal::Evaluate(motor_positions);
    const auto& joints = internal::Evaluate(joint_positions);
    const auto deflection = internal::WithOrder<0>(motors) - internal::WithOrder<0>(joints);
    double energy = 0.0;
    for (Eigen::Index i = 0; i < size(); ++i) {
      energy += 0.5 * deflection[i] * parameters_.stiffness.row(i).dot(deflection);
    }
    return energy;
  }

  /// The positions `r = q + K⁻¹ τ` of the motors for which the springs have the torques `τ`. This
  /// neglects the dampers, so if there are any, it is only exact while nothing moves.
  ///
  /// With the gravity torques for the positions `q`, the springs hold the joints at rest there.
  template <typename Joints, typename Torques, typename Result>
  void MotorPositions(const Eigen::MatrixBase<Joints>& joint_positions,
                      const Eigen::MatrixBase<Torques>& spring_torques, Result&& result) const {
    constexpr int kOrder = internal::kOrderOfResult<Result>;
    internal::RequireSize(joint_positions, size(), "MotorPositions: the vector of joint positions");
    internal::RequireSize(spring_torques, size(), "MotorPositions: the vector of spring torques");
    internal::RequireSize(result, size(), "MotorPositions: the result");
    internal::RequireOtherResult(spring_torques, result,
                                 "MotorPositions: the result cannot replace the spring torques");
    const auto& joints = internal::Evaluate(joint_positions);
    const auto& torques = internal::Evaluate(spring_torques);
    for (Eigen::Index i = 0; i < size(); ++i) {
      result[i] = internal::EntryOf<kOrder>(joints, i) +
                  internal::EntryOfProduct<kOrder>(compliance_, torques, i);
    }
  }

  /// The torques `u = B r̈ + τ` of the motors for a motion that is known with two time derivatives
  /// more than the result.
  template <typename Motors, typename Torques, typename Result>
  void MotorTorques(const Eigen::MatrixBase<Motors>& motor_positions,
                    const Eigen::MatrixBase<Torques>& spring_torques, Result&& result) const {
    constexpr int kOrder = internal::kOrderOfResult<Result>;
    internal::RequireSize(motor_positions, size(), "MotorTorques: the vector of motor positions");
    internal::RequireSize(spring_torques, size(), "MotorTorques: the vector of spring torques");
    internal::RequireSize(result, size(), "MotorTorques: the result");
    const auto& motors = internal::Evaluate(motor_positions);
    const auto& torques = internal::Evaluate(spring_torques);
    const auto acceleration = overdot::views::Dt<2>(motors);
    for (Eigen::Index i = 0; i < size(); ++i) {
      result[i] = internal::EntryOfProduct<kOrder>(parameters_.motor_inertia, acceleration, i) +
                  internal::EntryOf<kOrder>(torques, i);
    }
  }

  /// Positions of the joints at which the springs balance gravity while the motors hold the given
  /// positions.
  ///
  /// The function `gravity` gets positions of the joints and returns the gravity torques there:
  ///
  /// @code
  /// const auto gravity = [&](const Eigen::VectorXd& q) -> const Eigen::VectorXd& {
  ///   kinematics.Update(q, Eigen::VectorXd::Zero(model.nv()));
  ///   dynamics.Update(kinematics);
  ///   return dynamics.equation_of_motion().gravity_torques;
  /// };
  /// const axode::Status status = transmission.JointPositionsAtRest(r, gravity, q);
  /// @endcode
  ///
  /// The solution is found by the iteration `q ← r - K⁻¹ g(q)`, which takes at most 100 steps. It
  /// fails if the springs are not clearly stiffer than gravity, so if `K⁻¹ ∂g/∂q` is not clearly
  /// smaller than one. Such springs cannot hold joints that stand upright. Joints that hang may
  /// still have a position at rest, but this function does not find it.
  template <typename Gravity>
  Status JointPositionsAtRest(const Eigen::Ref<const Eigen::VectorXd>& motor_positions,
                              const Gravity& gravity, Eigen::VectorXd& result) const {
    internal::RequireSize(motor_positions, size(),
                          "JointPositionsAtRest: the vector of motor positions");
    internal::RequireSize(result, size(), "JointPositionsAtRest: the result");
    internal::Require(size() == 0 || motor_positions.data() != result.data(),
                      "JointPositionsAtRest: the result cannot replace the motor positions");
    result = motor_positions;
    for (int step = 0; step < 100; ++step) {
      const auto& torques = gravity(std::as_const(result));
      internal::RequireSize(torques, size(), "JointPositionsAtRest: the vector of gravity torques");
      double squared_change = 0.0;
      for (Eigen::Index i = 0; i < size(); ++i) {
        const double next = motor_positions[i] - compliance_.row(i).dot(torques);
        squared_change += (next - result[i]) * (next - result[i]);
        result[i] = next;
      }
      if (squared_change <= 1e-24 * (1.0 + result.squaredNorm())) return Status();
    }
    return Status("JointPositionsAtRest: the springs are too soft compared with gravity");
  }

 private:
  void Initialize();

  TransmissionParameters parameters_;
  bool has_damping_ = false;
  Eigen::MatrixXd compliance_;
};

/// Gains of `ControlElasticEnergy`.
struct ElasticEnergyGains {
  Eigen::MatrixXd stiffness = {};  ///< `K_r` for the positions of the motors
  Eigen::MatrixXd damping = {};    ///< `D_r` for their velocities
  double energy = 0.0;             ///< `k`
};

/// Computes torques of the motors that let the joints swing with a given energy.
///
/// The motors stay close to the positions `r₀`, and the joints swing about the positions `q̄(r)` at
/// which the springs balance gravity. The energy is measured from there,
///
///     H = ½ q̇ᵀ M(q) q̇ + U(q, r) - U(q̄(r), r)
///
/// where `U` is the energy of the springs and of gravity. Its deviation `H̃` from the desired one
/// is fed back with
///
///     u = τ - k H̃ (τ - g(q̄)) - K_r (r - r₀) - D_r ṙ
///
/// If the springs have no damping, `½ (k H̃² + (r - r₀)ᵀ K_r (r - r₀) + ṙᵀ B ṙ)` decreases at the
/// rate `ṙᵀ D_r ṙ`.
///
/// The arguments are `τ`, `H̃`, `g(q̄)`, `r - r₀` and `ṙ`; see `ElasticTransmission`. The result
/// cannot take the place of the last two. This does not allocate memory, so it can be used in a
/// real-time loop.
template <typename Torques, typename Gravity, typename Error, typename Velocity>
void ControlElasticEnergy(const Eigen::MatrixBase<Torques>& spring_torques, double energy_error,
                          const Eigen::MatrixBase<Gravity>& gravity_at_rest,
                          const Eigen::MatrixBase<Error>& motor_error,
                          const Eigen::MatrixBase<Velocity>& motor_velocity,
                          const ElasticEnergyGains& gains, Eigen::Ref<Eigen::VectorXd> result) {
  const Eigen::Index size = result.size();
  internal::RequireSize(spring_torques, size, "ControlElasticEnergy: the vector of spring torques");
  internal::RequireSize(gravity_at_rest, size, "ControlElasticEnergy: the gravity at rest");
  internal::RequireSize(motor_error, size, "ControlElasticEnergy: the error of the motors");
  internal::RequireSize(motor_velocity, size, "ControlElasticEnergy: the velocity of the motors");
  internal::RequireSize(gains.stiffness, size, size, "ElasticEnergyGains: the stiffness");
  internal::RequireSize(gains.damping, size, size, "ElasticEnergyGains: the damping");
  constexpr const char* kSame =
      "ControlElasticEnergy: the result cannot replace the error or the velocity of the motors";
  internal::RequireOtherResult(motor_error, result, kSame);
  internal::RequireOtherResult(motor_velocity, result, kSame);
  const auto& torques = internal::Evaluate(spring_torques);
  const auto& gravity = internal::Evaluate(gravity_at_rest);
  const auto& error = internal::Evaluate(motor_error);
  const auto& velocity = internal::Evaluate(motor_velocity);
  for (Eigen::Index i = 0; i < size; ++i) {
    const double torque = internal::EntryOf<0>(torques, i);
    const double deviation = torque - internal::EntryOf<0>(gravity, i);
    result[i] = torque - gains.energy * energy_error * deviation -
                internal::EntryOfProduct<0>(gains.stiffness, error, i) -
                internal::EntryOfProduct<0>(gains.damping, velocity, i);
  }
}

}  // namespace axode

#endif  // AXODE_CONTROL_ELASTIC_JOINTS_H_

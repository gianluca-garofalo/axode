/// @file
/// The motion of a robot as a user describes it to an algorithm.
#ifndef AXODE_ROBOT_INTERNAL_ROBOT_STATE_H_
#define AXODE_ROBOT_INTERNAL_ROBOT_STATE_H_

#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/types.h>
#include <axode/robot/internal/quaternion.h>
#include <axode/robot/joint.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/order.h>
#include <overdot/views.h>

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace axode::internal {

/// Whether the configuration of a joint ends with a quaternion.
[[nodiscard]] inline bool HasQuaternion(const Joint& joint) { return joint.nq() > joint.nv(); }

/// The velocity of a robot, with `kRate` time derivatives. The configuration has to know one more.
template <int kRate, typename Derived>
void ComputeVelocity(const RobotModel& model, const Eigen::MatrixBase<Derived>& q,
                     Eigen::Ref<VectorWith<kRate>> velocity) {
  for (const Body& body : model.bodies()) {
    const int nv = body.joint.nv();
    if (HasQuaternion(body.joint)) {
      const auto twist = BodyTwist(PoseFromCoordinates(q.segment(body.q_index, body.joint.nq())));
      velocity.segment(body.v_index, nv) = WithOrder<kRate>(twist).tail(nv);
    } else {
      velocity.segment(body.v_index, nv) =
          WithOrder<kRate>(overdot::views::Dt(q.segment(body.q_index, nv)));
    }
  }
}

/// Configuration and velocity of a robot, as far as an algorithm needs them that differentiates
/// the configuration `kOrder` times.
///
/// Throws `std::invalid_argument` if one of them has a wrong size, contains a number that is not
/// finite, or a quaternion of the length zero. Then nothing changes.
template <int kOrder>
class RobotState {
  static constexpr int kRate = (std::max)(kOrder - 1, 0);  // derivatives of the velocity

 public:
  /// At rest in the neutral configuration. Messages begin with the name of the algorithm.
  RobotState(RobotModel model, const char* algorithm)
      : model_(std::move(model)),
        algorithm_(algorithm),
        configuration_(model_.NeutralConfiguration()),
        next_configuration_(configuration_),
        velocity_(VectorWith<kRate>::Zero(model_.nv())),
        next_velocity_(velocity_) {}

  /// A configuration that knows its time derivatives. It can be a plain vector if none is needed.
  template <typename Derived>
  void Set(const Eigen::MatrixBase<Derived>& q) {
    EIGEN_STATIC_ASSERT_VECTOR_ONLY(Derived);
    if constexpr (std::is_same_v<typename Derived::Scalar, double>) {
      static_assert(kOrder != 1,
                    "a plain configuration does not tell how it changes: use Update(q, v)");
      static_assert(kOrder < 2,
                    "a plain configuration does not tell how it changes: use Update(q, v, a), or "
                    "Update(q, WithDerivatives(v, a, ...)) if more derivatives are needed");
      PrepareConfiguration(q);
    } else {
      static_assert(overdot::kOrderOf<Derived> >= kOrder,
                    "the configuration knows too few time derivatives");
      PrepareConfiguration(overdot::views::Value(q.derived()));
      if constexpr (kOrder > 0) ComputeVelocity<kRate>(model_, q, next_velocity_);
    }
    Accept();
  }

  /// A plain configuration, and a velocity that knows its time derivatives. It can be a plain
  /// vector if none of them is needed.
  template <typename Configuration, typename Derived>
  void Set(const Eigen::MatrixBase<Configuration>& q, const Eigen::MatrixBase<Derived>& v) {
    EIGEN_STATIC_ASSERT_VECTOR_ONLY(Configuration);
    EIGEN_STATIC_ASSERT_VECTOR_ONLY(Derived);
    static_assert(kOrder > 0, "the velocity is not needed: use Update(q)");
    static_assert(std::is_same_v<typename Configuration::Scalar, double>,
                  "the velocity already tells how the configuration changes, which therefore has "
                  "to be a plain vector: use Update(q) or Update(Value(q), v)");
    if constexpr (std::is_same_v<typename Derived::Scalar, double>) {
      static_assert(kOrder == 1,
                    "a plain velocity does not tell how it changes: use Update(q, v, a), or "
                    "WithDerivatives(v, a, ...) if more derivatives are needed");
    } else {
      static_assert(overdot::kOrderOf<Derived> >= kOrder - 1,
                    "the velocity knows too few time derivatives");
    }
    if constexpr (kOrder > 0) {
      RequireSizeOf(v, model_.nv(), ": the velocity");
      PrepareConfiguration(q);
      next_velocity_.noalias() = WithOrder<kRate>(v);
      Accept();
    }
  }

  /// A plain configuration, velocity and acceleration.
  template <typename Configuration, typename Derived, typename Acceleration>
  void Set(const Eigen::MatrixBase<Configuration>& q, const Eigen::MatrixBase<Derived>& v,
           const Eigen::MatrixBase<Acceleration>& a) {
    EIGEN_STATIC_ASSERT_VECTOR_ONLY(Configuration);
    EIGEN_STATIC_ASSERT_VECTOR_ONLY(Derived);
    EIGEN_STATIC_ASSERT_VECTOR_ONLY(Acceleration);
    static_assert(kOrder >= 2, "the acceleration is not needed: use Update(q, v)");
    static_assert(kOrder <= 2,
                  "a plain acceleration does not tell how it changes: use "
                  "Update(q, WithDerivatives(v, a, ...))");
    static_assert(std::is_same_v<typename Configuration::Scalar, double> &&
                      std::is_same_v<typename Derived::Scalar, double> &&
                      std::is_same_v<typename Acceleration::Scalar, double>,
                  "Update(q, v, a) needs plain vectors");
    RequireSizeOf(v, model_.nv(), ": the velocity");
    RequireSizeOf(a, model_.nv(), ": the acceleration");
    PrepareConfiguration(q);
    if constexpr (kOrder == 2) next_velocity_ = overdot::views::WithDerivatives(v, a);
    Accept();
  }

  [[nodiscard]] const RobotModel& model() const { return model_; }
  /// With quaternions of unit length.
  [[nodiscard]] const Eigen::VectorXd& configuration() const { return configuration_; }
  [[nodiscard]] const VectorWith<kRate>& velocity() const { return velocity_; }

 private:
  template <typename Derived>
  void RequireSizeOf(const Eigen::MatrixBase<Derived>& x, Eigen::Index size,
                     const char* what) const {
    if (x.size() != size) ThrowWrongSize((algorithm_ + std::string(what)).c_str(), x.size(), size);
  }
  void RequireFinite(bool is_finite, const char* what) const {
    if (is_finite) return;
    Throw<std::invalid_argument>(algorithm_ + std::string(what) +
                                 " a number that is infinite or NaN");
  }

  // The next state is stored apart from the present one, which the expressions for it may still
  // need: Update(q, (q - configuration()) / time_step)
  template <typename Derived>
  void PrepareConfiguration(const Eigen::MatrixBase<Derived>& q) {
    RequireSizeOf(q, model_.nq(), ": the configuration");
    next_configuration_.noalias() = q.derived();
    RequireFinite(next_configuration_.allFinite(), ": the configuration contains");
    for (const Body& body : model_.bodies()) {
      if (!HasQuaternion(body.joint)) continue;
      auto x = next_configuration_.segment<4>(body.q_index + body.joint.nq() - 4);
      x = CoordinatesOf(UnitQuaternion(x));
    }
  }

  void Accept() {
    using std::isfinite;
    RequireFinite(std::ranges::all_of(next_velocity_, [](const auto& x) { return isfinite(x); }),
                  ": the velocity or one of its derivatives contains");
    configuration_.swap(next_configuration_);
    velocity_.swap(next_velocity_);
  }

  RobotModel model_;
  const char* algorithm_;
  Eigen::VectorXd configuration_;
  Eigen::VectorXd next_configuration_;
  VectorWith<kRate> velocity_;
  VectorWith<kRate> next_velocity_;
};

}  // namespace axode::internal

#endif  // AXODE_ROBOT_INTERNAL_ROBOT_STATE_H_

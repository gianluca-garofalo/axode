/// @file
/// Inertia of moving bodies in an inertial frame.
#ifndef AXODE_ROBOT_INTERNAL_MOVING_INERTIA_H_
#define AXODE_ROBOT_INTERNAL_MOVING_INERTIA_H_

#include <axode/robot/inertia.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/inertia_size.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace axode::internal {

/// Inertia of one or several moving bodies with respect to an *inertial* frame, and their momentum,
/// as coefficients of Taylor series.
///
/// In a frame that does not move with a body, its inertia is not constant, but the rate of change
/// has a simple form. For a body with the twist `[v; ω]`, it is
///
///     ḣ = m v + ω × h                                 which is also the linear momentum
///     İ = S(ω) I - I S(ω) - S(h) S(v) - S(v) S(h)
///
/// In return, the inertias and the momenta of several bodies can be added up, no matter how they
/// move with respect to each other.
template <int kOrder>
class MovingInertia {
 public:
  /// No mass.
  MovingInertia() {
    for (auto& h : first_moment_) h.setZero();
    for (auto& i : rotational_inertia_) i.setZero();
    for (auto& l : angular_momentum_) l.setZero();
  }

  /// Of a single body, in the working frame of the kinematics.
  MovingInertia(const KinematicsView<kOrder>& kinematics, const Body& body);

  MovingInertia& operator+=(const MovingInertia& other) {
    size_ += other.size_;
    mass_ += other.mass_;
    for (int k = 0; k <= kOrder; ++k) {
      first_moment_[k] += other.first_moment_[k];
      rotational_inertia_[k] += other.rotational_inertia_[k];
    }
    for (int k = 0; k < kOrder; ++k) angular_momentum_[k] += other.angular_momentum_[k];
    return *this;
  }

  [[nodiscard]] const InertiaSize& size() const { return size_; }
  [[nodiscard]] double mass() const { return mass_; }
  /// Mass times center of mass.
  [[nodiscard]] const Eigen::Vector3d& first_moment(int k) const { return first_moment_[k]; }
  /// Rotational inertia about the origin.
  [[nodiscard]] const Eigen::Matrix3d& rotational_inertia(int k) const {
    return rotational_inertia_[k];
  }
  /// For `k < kOrder`.
  [[nodiscard]] Eigen::Vector3d LinearMomentum(int k) const {
    return (k + 1) * first_moment_[k + 1];
  }
  /// About the origin, for `k < kOrder`.
  [[nodiscard]] const Eigen::Vector3d& angular_momentum(int k) const {
    return angular_momentum_[k];
  }

  /// Product of a coefficient of the matrix `[m E, -S(h); S(h), I]` with a twist.
  [[nodiscard]] Vector6<double> Multiply(int k, const Vector6<double>& twist) const {
    const auto v = Linear(twist);
    const auto w = Angular(twist);
    Vector6<double> result;
    Linear(result) = w.cross(first_moment_[k]);
    if (k == 0) Linear(result) += mass_ * v;
    Angular(result) = first_moment_[k].cross(v) + rotational_inertia_[k] * w;
    return result;
  }

 private:
  InertiaSize size_;
  double mass_ = 0.0;
  Taylor<Eigen::Vector3d, kOrder> first_moment_;
  Taylor<Eigen::Matrix3d, kOrder> rotational_inertia_;
  Taylor<Eigen::Vector3d, kOrder - 1> angular_momentum_;
};

/// Computes the inertias of all subtrees. Each of them is stored at the body where it begins, the
/// one of the whole robot at the world.
template <int kOrder>
void ComputeSubtrees(const KinematicsView<kOrder>& kinematics, const RobotModel& model,
                     BodyArray<MovingInertia<kOrder>>& subtrees);

}  // namespace axode::internal

#endif  // AXODE_ROBOT_INTERNAL_MOVING_INERTIA_H_

/// @file
/// Potential energies for control laws, such as those of virtual springs and walls.
#ifndef AXODE_CONTROL_POTENTIAL_H_
#define AXODE_CONTROL_POTENTIAL_H_

#include <axode/control/internal/arguments.h>
#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>

#include <Eigen/Core>

namespace axode {

/// An energy `U` that depends on the configuration of a system, and its gradient with respect to
/// the velocity `v` of the system: `U̇ = gradientᵀ v`.
///
/// With the torques `-gradient`, the system behaves as if it had this energy. It is the sum of all
/// energies that have been added since the last `Clear`:
///
/// @code
/// axode::Potential potential(nv);
/// // In every cycle
/// potential.Clear();
/// AddSpring(height, height_jacobian, stiffness, potential);
/// AddWall(distance, distance_jacobian, {.strength = 20.0, .sharpness = 50.0}, potential);
/// torques -= potential.gradient();
/// @endcode
///
/// All memory is allocated by the constructor, so everything else can be used in a real-time loop.
template <int kOrder = 0>
class Potential {
  static_assert(0 <= kOrder && kOrder <= 4,
                "Potential is available with up to four time derivatives");

 public:
  /// No energy at all, for a system with `nv` velocities.
  EIGEN_ALWAYS_INLINE explicit Potential(Eigen::Index nv)
      : gradient_(VectorWith<kOrder>::Zero(nv)) {
    internal::CheckBinaryCompatibility();
  }

  /// Removes all energies.
  void Clear() {
    value_ = NumberWith<kOrder>(0.0);
    gradient_.setZero();
  }
  /// Adds any other energy.
  template <typename Derived>
  void Add(const NumberWith<kOrder>& value, const Eigen::MatrixBase<Derived>& gradient) {
    internal::RequireSize(gradient, nv(), "Potential: the gradient");
    value_ += value;
    gradient_.noalias() += internal::WithOrder<kOrder>(gradient);
  }

  /// Number of velocities of the system.
  [[nodiscard]] Eigen::Index nv() const { return gradient_.size(); }
  /// `U`
  [[nodiscard]] const NumberWith<kOrder>& value() const { return value_; }
  /// `∂U`
  [[nodiscard]] const VectorWith<kOrder>& gradient() const { return gradient_; }

 private:
  NumberWith<kOrder> value_ = NumberWith<kOrder>(0.0);
  VectorWith<kOrder> gradient_;
};

namespace internal {

template <typename Stiffness>
[[nodiscard]] bool IsSymmetricStiffness(const Eigen::MatrixBase<Stiffness>& stiffness) {
  return overdot::IsSymmetric(stiffness);
}
template <typename Stiffness>
[[nodiscard]] bool IsSymmetricStiffness(const Eigen::DiagonalBase<Stiffness>& stiffness) {
  return stiffness.diagonal().allFinite();
}

}  // namespace internal

/// Adds the energy `½ xᵀ K x` of a spring that pulls the coordinates `x` with the velocity
/// `ẋ = J v` to zero.
///
/// The stiffness can be any symmetric matrix, for example `gains.asDiagonal()`. Throws
/// `std::invalid_argument` if it is not symmetric: no energy belongs to it.
template <typename X, typename Jacobian, typename Stiffness, int kOrder>
void AddSpring(const Eigen::MatrixBase<X>& x, const Eigen::MatrixBase<Jacobian>& jacobian,
               const Eigen::EigenBase<Stiffness>& stiffness, Potential<kOrder>& potential) {
  EIGEN_STATIC_ASSERT_VECTOR_ONLY(X);
  internal::RequireSize(jacobian, x.size(), potential.nv(), "AddSpring: the Jacobian");
  internal::RequireSize(stiffness, x.size(), x.size(), "AddSpring: the stiffness");
  const auto& coordinates = internal::Evaluate(x);
  const auto& velocity_map = internal::Evaluate(jacobian);
  const auto& gain = internal::Evaluate(stiffness.derived());
  internal::Require(internal::IsSymmetricStiffness(gain),
                    "AddSpring: the stiffness is not symmetric or contains NaN");
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    const NumberWith<kOrder> force = internal::EntryOfProduct<kOrder>(gain, coordinates, i);
    potential.Add(0.5 * internal::EntryOf<kOrder>(coordinates, i) * force,
                  internal::WithOrder<kOrder>(velocity_map).row(i).transpose() * force);
  }
}

/// Properties of a soft wall, see `AddWall`.
struct SoftWall {
  double strength = 0.0;   ///< Upper limit of its force
  double sharpness = 0.0;  ///< The force acts within about `4 / sharpness` of the wall
};

/// Adds the energy of soft walls that keep the coordinates `x` with the velocity `ẋ = J v`
/// positive.
///
/// Every coordinate contributes `strength * log(1 + exp(-sharpness * x)) / sharpness`, a smooth
/// version of `strength * max(0, -x)`. The force of a wall is half of the strength at `x = 0` and
/// never exceeds it. A measure of the distance to a singular configuration is a possible
/// coordinate, too.
template <typename X, typename Jacobian, int kOrder>
void AddWall(const Eigen::MatrixBase<X>& x, const Eigen::MatrixBase<Jacobian>& jacobian,
             const SoftWall& wall, Potential<kOrder>& potential) {
  EIGEN_STATIC_ASSERT_VECTOR_ONLY(X);
  internal::RequireSize(jacobian, x.size(), potential.nv(), "AddWall: the Jacobian");
  internal::Require(wall.strength >= 0.0 && wall.sharpness > 0.0,
                    "AddWall: the strength is negative, or the sharpness is not positive");
  const auto& coordinates = internal::Evaluate(x);
  const auto& velocity_map = internal::Evaluate(jacobian);
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    const NumberWith<kOrder> depth = -wall.sharpness * internal::EntryOf<kOrder>(coordinates, i);
    const NumberWith<kOrder> slope = -wall.strength * overdot::Logistic(depth);
    potential.Add(wall.strength / wall.sharpness * overdot::Softplus(depth),
                  internal::WithOrder<kOrder>(velocity_map).row(i).transpose() * slope);
  }
}

}  // namespace axode

#endif  // AXODE_CONTROL_POTENTIAL_H_

/// @file
/// The equation of motion of a mechanical system.
#ifndef AXODE_MECHANICS_EQUATION_OF_MOTION_H_
#define AXODE_MECHANICS_EQUATION_OF_MOTION_H_

#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/mechanics/types.h>

#include <Eigen/Core>

#include <utility>

namespace axode {

/// The matrices of the equation of motion
///
///     M(q) v̇ + C(q, v) v + g(q) = τ
///
/// with the velocity `v` and the generalized forces `τ`, and their first `kOrder` time derivatives.
/// `DynamicMatrices` computes them for a robot. Those of a hand-written model or of another library
/// can be filled in:
///
/// @code
/// axode::EquationOfMotion equation(nv);  // allocates the memory
/// equation.mass_matrix = m;
/// equation.coriolis_matrix = c;
/// equation.gravity_torques = g;
/// @endcode
///
/// `C` is not unique. It has to be one for which `Ṁ - 2 C` is skew-symmetric, that is, for which
/// `Ṁ = C + Cᵀ`. Control laws that are based on passivity need this property, and all functions of
/// this library preserve it. It can only be checked if all matrices come with their derivatives.
/// `Ṁ / 2` also has this property, but its torques `C v` are wrong; docs/questions.md shows how to
/// check matrices that are derived by hand.
///
/// If a library provides nothing but the sum `C v + g`, it can take the place of `g`, with a `C`
/// that is zero. This is enough for `FeedbackLinearization` and `ConstrainedMotion`.
///
/// The mass matrix has to be complete. Some libraries fill only its upper triangle; then use
/// `m.selfadjointView<Eigen::Upper>()`.
template <int kOrder = 0>
struct EquationOfMotion {
  /// For a system with `nv` velocities. All matrices are zero.
  EIGEN_ALWAYS_INLINE explicit EquationOfMotion(Eigen::Index nv)
      : mass_matrix(MatrixWith<kOrder>::Zero(nv, nv)),
        coriolis_matrix(MatrixWith<kOrder>::Zero(nv, nv)),
        gravity_torques(VectorWith<kOrder>::Zero(nv)) {
    internal::CheckBinaryCompatibility();
  }
  EIGEN_ALWAYS_INLINE EquationOfMotion(MatrixWith<kOrder> m, MatrixWith<kOrder> c,
                                       VectorWith<kOrder> g)
      : mass_matrix(std::move(m)), coriolis_matrix(std::move(c)), gravity_torques(std::move(g)) {
    internal::CheckBinaryCompatibility();
  }

  MatrixWith<kOrder> mass_matrix;      ///< `M`
  MatrixWith<kOrder> coriolis_matrix;  ///< `C`
  VectorWith<kOrder> gravity_torques;  ///< `g`
};

}  // namespace axode

#endif  // AXODE_MECHANICS_EQUATION_OF_MOTION_H_

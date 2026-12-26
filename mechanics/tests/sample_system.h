/// @file
/// A mechanical system for the tests.
#ifndef AXODE_MECHANICS_TESTS_SAMPLE_SYSTEM_H_
#define AXODE_MECHANICS_TESTS_SAMPLE_SYSTEM_H_

#include "test_support/samples.h"

#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>

namespace axode {

inline constexpr double kTime = 0.3;

/// The first derivatives of a matrix: `First<2>(x)`. It is plain for the order zero.
template <int kOrder, typename Derived>
[[nodiscard]] MatrixWith<kOrder> First(const Eigen::MatrixBase<Derived>& x) {
  return internal::WithOrder<kOrder>(x);
}

/// The equation of motion along the motion `SomeVelocity`. It has no special properties, except
/// that `Ṁ - 2 C` is skew-symmetric.
template <int kOrder>
[[nodiscard]] EquationOfMotion<kOrder> SomeEquation(Eigen::Index size) {
  const auto time = overdot::Time<kOrder + 1>(kTime);
  const overdot::MatrixX<kOrder + 1> root = test_support::SomeMatrix(time, size, size, 1);
  const overdot::MatrixX<kOrder + 1> other = test_support::SomeMatrix(time, size, size, 2);
  const overdot::MatrixX<kOrder + 1> m =
      root.transpose() * root + overdot::MatrixX<kOrder + 1>::Identity(size, size);
  const overdot::MatrixX<kOrder> c =
      root.transpose() * Dt(root) + overdot::Truncate<kOrder>(other - other.transpose());
  return {First<kOrder>(m), First<kOrder>(c),
          First<kOrder>(test_support::SomeMatrix(time, size, 1, 3))};
}

template <int kOrder>
[[nodiscard]] VectorWith<kOrder> SomeVelocity(Eigen::Index size) {
  return First<kOrder>(test_support::SomeMatrix(overdot::Time<kOrder + 1>(kTime), size, 1, 4));
}

/// The generalized forces for a motion with the velocity `v`, `M v̇ + C v + g`.
template <int kOrder>
[[nodiscard]] overdot::VectorX<kOrder> ForcesOf(const EquationOfMotion<kOrder>& equation,
                                                const overdot::VectorX<kOrder + 1>& v) {
  return equation.mass_matrix * Dt(v) + equation.coriolis_matrix * v + equation.gravity_torques;
}

}  // namespace axode

#endif  // AXODE_MECHANICS_TESTS_SAMPLE_SYSTEM_H_

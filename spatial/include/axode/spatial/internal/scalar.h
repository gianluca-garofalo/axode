/// @file
/// Types of numbers in formulas.
#ifndef AXODE_SPATIAL_INTERNAL_SCALAR_H_
#define AXODE_SPATIAL_INTERNAL_SCALAR_H_

#include <Eigen/Core>

#include <type_traits>

namespace axode::internal {

/// Type of the product of two entries of matrices.
template <typename A, typename B>
using ProductScalar =
    typename Eigen::ScalarBinaryOpTraits<typename A::Scalar, typename B::Scalar>::ReturnType;

/// Type of a function of `T` that is also computed from `Scalar`. An integer or a single-precision
/// number does not reduce the precision of the result.
template <typename Scalar, typename T>
using ResultScalar =
    typename std::conditional_t<std::is_arithmetic_v<T>,  //
                                std::common_type<Scalar, T>, std::type_identity<T>>::type;

/// Type for the constants in a formula, for example `double` for numbers with derivatives.
template <typename Scalar>
using Literal = typename Eigen::NumTraits<Scalar>::Literal;

/// Type for a value of type `Scalar` that does not change in a function of `T`. It takes less
/// effort than `ResultScalar`.
template <typename Scalar, typename T>
using FixedScalar = std::conditional_t<std::is_arithmetic_v<Scalar>,
                                       Literal<ResultScalar<Scalar, T>>, ResultScalar<Scalar, T>>;

}  // namespace axode::internal

#endif  // AXODE_SPATIAL_INTERNAL_SCALAR_H_

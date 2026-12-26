/// @file
/// Vectors and matrices with six rows: twists, wrenches and Jacobians.
#ifndef AXODE_SPATIAL_TYPES_H_
#define AXODE_SPATIAL_TYPES_H_

#include <Eigen/Core>

namespace axode {

template <typename Scalar>
using Vector6 = Eigen::Matrix<Scalar, 6, 1>;
template <typename Scalar>
using Matrix6 = Eigen::Matrix<Scalar, 6, 6>;
template <typename Scalar>
using Matrix6X = Eigen::Matrix<Scalar, 6, Eigen::Dynamic>;

}  // namespace axode

#endif  // AXODE_SPATIAL_TYPES_H_

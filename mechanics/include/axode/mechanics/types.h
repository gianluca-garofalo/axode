/// @file
/// Matrices, vectors and poses with a number of known time derivatives.
#ifndef AXODE_MECHANICS_TYPES_H_
#define AXODE_MECHANICS_TYPES_H_

#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <overdot/number.h>

#include <Eigen/Core>

#include <type_traits>

namespace axode {

/// A number that knows `kOrder` time derivatives. Without any, it is a plain `double`.
///
/// The calculations of this library have the same parameter: `TaskDynamics<2>` knows two time
/// derivatives of all of its results, while the ones of `TaskDynamics<>` are plain matrices.
template <int kOrder>
using NumberWith = std::conditional_t<kOrder == 0, double, overdot::Number<kOrder>>;

/// `Eigen::MatrixXd`, or `overdot::MatrixX<kOrder>` if there are derivatives.
template <int kOrder>
using MatrixWith = Eigen::MatrixX<NumberWith<kOrder>>;
/// `Eigen::VectorXd`, or `overdot::VectorX<kOrder>` if there are derivatives.
template <int kOrder>
using VectorWith = Eigen::VectorX<NumberWith<kOrder>>;
/// The same for matrices with six rows, such as the Jacobian of a frame.
template <int kOrder>
using Matrix6XWith = Matrix6X<NumberWith<kOrder>>;
/// The same for poses.
template <int kOrder>
using PoseWith = Pose<NumberWith<kOrder>>;

}  // namespace axode

#endif  // AXODE_MECHANICS_TYPES_H_

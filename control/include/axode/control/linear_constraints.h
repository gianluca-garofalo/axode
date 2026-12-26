/// @file
/// Linear constraints, for example on the velocities, the accelerations or the torques of a robot.
#ifndef AXODE_CONTROL_LINEAR_CONSTRAINTS_H_
#define AXODE_CONTROL_LINEAR_CONSTRAINTS_H_

#include <axode/control/internal/arguments.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <overdot/number.h>

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace axode {

/// Bound that does not exist. The lower one is `-kUnbounded`.
inline constexpr double kUnbounded = std::numeric_limits<double>::infinity();

/// `MatrixWith<kOrder>`, but stored row by row.
template <int kOrder>
using RowMajorMatrixWith =
    Eigen::Matrix<NumberWith<kOrder>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/// Some rows of `LinearConstraints` that can be filled in.
template <int kOrder>
struct ConstraintRows {
  Eigen::Ref<RowMajorMatrixWith<kOrder>> matrix;  ///< `A`
  Eigen::Ref<VectorWith<kOrder>> lower;           ///< `-kUnbounded` where there is no lower bound
  Eigen::Ref<VectorWith<kOrder>> upper;           ///< `kUnbounded` where there is no upper bound
};

/// Constraints `lower <= A x <= upper` on some variables `x`, with `kOrder` time derivatives of all
/// three terms.
///
/// Together with a `QuadraticCost`, they are the input of a solver for quadratic programs. This
/// library does not contain one. `A` is stored row by row, as most solvers need it, so without
/// derivatives, `matrix().data()`, `lower().data()` and `upper().data()` are plain arrays for them.
/// If a solver has a number of its own for bounds that do not exist, such as `1e30`, pass
/// `upper().cwiseMin(1e30)`.
///
/// Functions such as `LimitMotion` add their rows to the constraints, which have to be cleared
/// in every cycle. In this example, the foot of a robot stands still, and its joints respect their
/// limits. `Differentiate` turns these constraints on the velocity `v` into some on the
/// acceleration, which needs their time derivatives. The variables of the solver are `[v̇; f]`, the
/// accelerations and the force that acts on the foot:
///
/// @code
/// axode::LinearConstraints<1> on_velocity(6 + 2 * nv, nv);  // has room for so many rows
/// axode::LinearConstraints constraints(6 + 2 * nv + 5, nv + 3);
/// // In every cycle
/// on_velocity.Clear();
/// KeepAtRest(foot.jacobian, on_velocity);
/// LimitMotion(q, limits.lower, limits.upper, limits.velocity, 10.0, on_velocity);
/// constraints.Clear();
/// Differentiate(on_velocity, v, 10.0, 0, constraints);
/// LimitContactForce({.friction = 0.6}, nv, constraints);
/// @endcode
///
/// If a problem has several kinds of variables, like this one, the argument `first_variable` tells
/// where those of a function begin.
///
/// All memory is allocated by the constructor, so the other functions can be used in a real-time
/// loop. Their arguments can be formulas, but one with a product, such as `rotation * jacobian`,
/// may need memory for its result, so calculate the product before.
template <int kOrder = 0>
class LinearConstraints {
  static_assert(0 <= kOrder && kOrder <= 4,
                "LinearConstraints are available with up to four time derivatives");

 public:
  /// Constraints without rows. There is room for `max_rows` of them.
  EIGEN_ALWAYS_INLINE LinearConstraints(Eigen::Index max_rows, Eigen::Index num_variables)
      : matrix_(max_rows, num_variables), lower_(max_rows), upper_(max_rows) {
    internal::CheckBinaryCompatibility();
  }

  /// Removes all rows.
  void Clear() { rows_ = 0; }
  /// Adds rows that allow everything, and returns them. Their matrix is zero, and their bounds do
  /// not exist. Throws `std::invalid_argument` if there is no room for them.
  ///
  /// @code
  /// axode::ConstraintRows<0> row = constraints.Append(1);  // the fingers move together
  /// row.matrix(0, thumb) = 1.0;
  /// row.matrix(0, index_finger) = -1.0;
  /// row.lower[0] = row.upper[0] = 0.0;
  /// @endcode
  [[nodiscard]] ConstraintRows<kOrder> Append(Eigen::Index rows) {
    internal::Require(
        0 <= rows && rows <= lower_.size() - rows_,
        "LinearConstraints: there is no room for more rows; has Clear() been called?");
    ConstraintRows<kOrder> added{matrix_.middleRows(rows_, rows), lower_.segment(rows_, rows),
                                 upper_.segment(rows_, rows)};
    added.matrix.setZero();
    added.lower.setConstant(-kUnbounded);
    added.upper.setConstant(kUnbounded);
    rows_ += rows;
    return added;
  }

  /// Number of rows since the last `Clear`.
  [[nodiscard]] Eigen::Index rows() const { return rows_; }
  [[nodiscard]] Eigen::Index num_variables() const { return matrix_.cols(); }

  /// `A`
  [[nodiscard]] Eigen::Map<const RowMajorMatrixWith<kOrder>> matrix() const {
    return {matrix_.data(), rows_, matrix_.cols()};
  }
  [[nodiscard]] Eigen::Map<const VectorWith<kOrder>> lower() const {
    return {lower_.data(), rows_};
  }
  [[nodiscard]] Eigen::Map<const VectorWith<kOrder>> upper() const {
    return {upper_.data(), rows_};
  }

 private:
  Eigen::Index rows_ = 0;
  RowMajorMatrixWith<kOrder> matrix_;
  VectorWith<kOrder> lower_;
  VectorWith<kOrder> upper_;
};

// ---------------------------------------------------------------------------------------------
// Constraints
// ---------------------------------------------------------------------------------------------

/// Adds `A x = value`.
template <typename Matrix, typename Value, int kOrder>
void AddEquality(const Eigen::MatrixBase<Matrix>& matrix, const Eigen::MatrixBase<Value>& value,
                 LinearConstraints<kOrder>& constraints);

/// Adds `A x >= lower`.
template <typename Matrix, typename Lower, int kOrder>
void AddLowerBound(const Eigen::MatrixBase<Matrix>& matrix, const Eigen::MatrixBase<Lower>& lower,
                   LinearConstraints<kOrder>& constraints);

/// Adds `A x <= upper`.
template <typename Matrix, typename Upper, int kOrder>
void AddUpperBound(const Eigen::MatrixBase<Matrix>& matrix, const Eigen::MatrixBase<Upper>& upper,
                   LinearConstraints<kOrder>& constraints);

/// Adds `lower <= A x <= upper`. If the bounds contradict each other, the solver will report it.
template <typename Matrix, typename Lower, typename Upper, int kOrder>
void AddBounds(const Eigen::MatrixBase<Matrix>& matrix, const Eigen::MatrixBase<Lower>& lower,
               const Eigen::MatrixBase<Upper>& upper, LinearConstraints<kOrder>& constraints);

/// Adds bounds for the variables themselves, `lower <= x <= upper`. There is no row for a variable
/// that has neither of them.
///
/// Some robots stop if the torques jump. Bounds around those of the last cycle, `torques - step`
/// and `torques + step`, limit how fast they change.
template <typename Lower, typename Upper, int kOrder>
void LimitVariables(const Eigen::MatrixBase<Lower>& lower, const Eigen::MatrixBase<Upper>& upper,
                    Eigen::Index first_variable, LinearConstraints<kOrder>& constraints);

/// Adds `J v = 0`, for example for a foot that stands on the ground.
///
/// This does not correct positions. If a robot is moved by integrating the velocities, the foot
/// drifts a little in every time step. To keep it in place, use `FollowReference` with a task that
/// tracks the pose that it had in the beginning.
template <typename Jacobian, int kOrder>
void KeepAtRest(const Eigen::MatrixBase<Jacobian>& jacobian,
                LinearConstraints<kOrder>& constraints);

/// How much the variables `x` violate a constraint, at most. It is zero if they satisfy all of
/// them, and infinite if a variable is not finite or a bound is NaN.
///
/// This is a good last check of what a solver returns before it moves a robot. Solvers have a
/// tolerance, and some return their last guess if there is no solution or not enough time.
template <int kOrder, typename Derived>
[[nodiscard]] double LargestViolation(const LinearConstraints<kOrder>& constraints,
                                      const Eigen::MatrixBase<Derived>& x);

/// Adds `J v = r - K e`. With this velocity, a task approaches its reference, and its error
/// vanishes exponentially. The gain can also be diagonal, such as `rates.asDiagonal()`.
template <int kMore, typename Gain, int kOrder>
void FollowReference(const TrackingTask<kMore>& task, const Eigen::EigenBase<Gain>& gain,
                     LinearConstraints<kOrder>& constraints);
/// The same with one rate for all rows of the task.
template <int kMore, int kOrder>
void FollowReference(const TrackingTask<kMore>& task, double rate,
                     LinearConstraints<kOrder>& constraints);

// ---------------------------------------------------------------------------------------------
// Constraints from other constraints
// ---------------------------------------------------------------------------------------------

/// Adds the constraints of a smaller problem, whose variables are some of those of the larger one.
template <int kMore, int kOrder>
void AddConstraints(const LinearConstraints<kMore>& constraints, Eigen::Index first_variable,
                    LinearConstraints<kOrder>& result);

/// Adds constraints on `ẋ` that keep the ones on `x` satisfied. For the rate `a > 0`, they are
///
///     d/dt lower - Ȧ x + a (lower - A x)  <=  A ẋ  <=  d/dt upper - Ȧ x + a (upper - A x)
///
/// `A x` cannot approach a bound faster than exponentially with this rate, so it never passes it.
/// In a control loop, this needs a time step of at most `1 / a`. If a bound is violated from the
/// beginning, the violation decays with this rate. An equality remains an equality.
///
/// The constraints of `LimitMotion` and `AvoidCollision` already contain a rate `b`. Then `a`
/// should not be smaller than `b`, and the time step may be at most `1 / (a + b)`.
///
/// If the bounds on `x` approach each other faster than with this rate, those on `ẋ` contradict
/// each other, for example while somebody pushes a joint out of its range faster than its limit
/// permits. Then only the bound counts that `A x` violates or is closer to.
///
/// The constraints on `x` have to know one time derivative more than the result.
template <int kMore, typename Derived, int kOrder>
void Differentiate(const LinearConstraints<kMore>& constraints, const Eigen::MatrixBase<Derived>& x,
                   double rate, Eigen::Index first_variable, LinearConstraints<kOrder>& result);

/// Adds the same constraints in terms of `y`, where `x = T y + c`. With `T = M⁻¹` and
/// `c = -M⁻¹ (C v + g)`, for example, constraints on the acceleration become some on the torques.
template <int kMore, typename Transformation, typename Offset, int kOrder>
void Substitute(const LinearConstraints<kMore>& constraints,
                const Eigen::MatrixBase<Transformation>& transformation,
                const Eigen::MatrixBase<Offset>& offset, Eigen::Index first_variable,
                LinearConstraints<kOrder>& result);

// ---------------------------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------------------------

namespace internal {

/// Adds rows with the given matrix and without bounds.
template <typename Matrix, int kOrder>
[[nodiscard]] ConstraintRows<kOrder> AppendMatrix(const Eigen::MatrixBase<Matrix>& matrix,
                                                  LinearConstraints<kOrder>& constraints) {
  ConstraintRows<kOrder> rows = constraints.Append(matrix.rows());
  rows.matrix.noalias() = WithOrder<kOrder>(matrix);
  return rows;
}

/// `ẏ + rate * y`, which knows one time derivative less than `y`.
template <int kOrder, int kMore>
[[nodiscard]] NumberWith<kOrder> RateAndDecay(const overdot::Number<kMore>& y, double rate) {
  NumberWith<kOrder> result = 0.0;
  for (int k = 0; k <= kOrder; ++k) {
    SetCoefficient(result, k, (k + 1) * y.coefficient(k + 1) + rate * y.coefficient(k));
  }
  return result;
}

}  // namespace internal

template <typename Matrix, typename Value, int kOrder>
void AddEquality(const Eigen::MatrixBase<Matrix>& matrix, const Eigen::MatrixBase<Value>& value,
                 LinearConstraints<kOrder>& constraints) {
  internal::RequireSize(matrix, matrix.rows(), constraints.num_variables(),
                        "AddEquality: the matrix");
  internal::RequireSize(value, matrix.rows(), "AddEquality: the vector of values");
  ConstraintRows<kOrder> rows = internal::AppendMatrix(matrix, constraints);
  rows.lower.noalias() = internal::WithOrder<kOrder>(value);
  rows.upper = rows.lower;
}

template <typename Matrix, typename Lower, int kOrder>
void AddLowerBound(const Eigen::MatrixBase<Matrix>& matrix, const Eigen::MatrixBase<Lower>& lower,
                   LinearConstraints<kOrder>& constraints) {
  internal::RequireSize(matrix, matrix.rows(), constraints.num_variables(),
                        "AddLowerBound: the matrix");
  internal::RequireSize(lower, matrix.rows(), "AddLowerBound: the vector of bounds");
  ConstraintRows<kOrder> rows = internal::AppendMatrix(matrix, constraints);
  rows.lower.noalias() = internal::WithOrder<kOrder>(lower);
}

template <typename Matrix, typename Upper, int kOrder>
void AddUpperBound(const Eigen::MatrixBase<Matrix>& matrix, const Eigen::MatrixBase<Upper>& upper,
                   LinearConstraints<kOrder>& constraints) {
  internal::RequireSize(matrix, matrix.rows(), constraints.num_variables(),
                        "AddUpperBound: the matrix");
  internal::RequireSize(upper, matrix.rows(), "AddUpperBound: the vector of bounds");
  ConstraintRows<kOrder> rows = internal::AppendMatrix(matrix, constraints);
  rows.upper.noalias() = internal::WithOrder<kOrder>(upper);
}

template <typename Matrix, typename Lower, typename Upper, int kOrder>
void AddBounds(const Eigen::MatrixBase<Matrix>& matrix, const Eigen::MatrixBase<Lower>& lower,
               const Eigen::MatrixBase<Upper>& upper, LinearConstraints<kOrder>& constraints) {
  internal::RequireSize(matrix, matrix.rows(), constraints.num_variables(),
                        "AddBounds: the matrix");
  internal::RequireSize(lower, matrix.rows(), "AddBounds: the vector of lower bounds");
  internal::RequireSize(upper, matrix.rows(), "AddBounds: the vector of upper bounds");
  ConstraintRows<kOrder> rows = internal::AppendMatrix(matrix, constraints);
  rows.lower.noalias() = internal::WithOrder<kOrder>(lower);
  rows.upper.noalias() = internal::WithOrder<kOrder>(upper);
}

template <typename Lower, typename Upper, int kOrder>
void LimitVariables(const Eigen::MatrixBase<Lower>& lower, const Eigen::MatrixBase<Upper>& upper,
                    Eigen::Index first_variable, LinearConstraints<kOrder>& constraints) {
  internal::RequireSize(upper, lower.size(), "LimitVariables: the vector of upper bounds");
  internal::RequireVariables(first_variable, lower.size(), constraints.num_variables(),
                             "LimitVariables: there are more bounds than variables");
  const auto& evaluated_lower = internal::Evaluate(lower);
  const auto& evaluated_upper = internal::Evaluate(upper);
  const auto& lower_bounds = internal::WithOrder<kOrder>(evaluated_lower);
  const auto& upper_bounds = internal::WithOrder<kOrder>(evaluated_upper);
  for (Eigen::Index i = 0; i < lower.size(); ++i) {
    const NumberWith<kOrder> from = lower_bounds[i];
    const NumberWith<kOrder> to = upper_bounds[i];
    const bool has_bounds = internal::CoefficientOf(from, 0) != -kUnbounded ||
                            internal::CoefficientOf(to, 0) != kUnbounded;
    if (!has_bounds) continue;
    ConstraintRows<kOrder> row = constraints.Append(1);
    row.matrix(0, first_variable + i) = 1.0;
    row.lower[0] = from;
    row.upper[0] = to;
  }
}

template <typename Jacobian, int kOrder>
void KeepAtRest(const Eigen::MatrixBase<Jacobian>& jacobian,
                LinearConstraints<kOrder>& constraints) {
  internal::RequireSize(jacobian, jacobian.rows(), constraints.num_variables(),
                        "KeepAtRest: the Jacobian");
  ConstraintRows<kOrder> rows = internal::AppendMatrix(jacobian, constraints);
  rows.lower.setZero();
  rows.upper.setZero();
}

template <int kOrder, typename Derived>
double LargestViolation(const LinearConstraints<kOrder>& constraints,
                        const Eigen::MatrixBase<Derived>& x) {
  EIGEN_STATIC_ASSERT_VECTOR_ONLY(Derived);
  internal::RequireSize(x, constraints.num_variables(),
                        "LargestViolation: the vector of variables");
  const auto& evaluated_x = internal::Evaluate(x);
  const auto& variables = internal::WithOrder<0>(evaluated_x);
  const auto matrix = constraints.matrix();
  if (!variables.allFinite()) return kUnbounded;
  double result = 0.0;
  for (Eigen::Index i = 0; i < constraints.rows(); ++i) {
    const double value = internal::WithOrder<0>(matrix.row(i)).dot(variables);
    const double below = internal::CoefficientOf(constraints.lower()[i], 0) - value;
    const double above = value - internal::CoefficientOf(constraints.upper()[i], 0);
    if (std::isnan(below) || std::isnan(above)) return kUnbounded;
    result = (std::max)({result, below, above});
  }
  return result;
}

template <int kMore, typename Gain, int kOrder>
void FollowReference(const TrackingTask<kMore>& task, const Eigen::EigenBase<Gain>& gain,
                     LinearConstraints<kOrder>& constraints) {
  internal::RequireSize(task.jacobian(), task.rows(), constraints.num_variables(),
                        "FollowReference: the Jacobian of the task");
  internal::RequireSize(gain, task.rows(), task.rows(), "FollowReference: the gain");
  const Eigen::Ref<const VectorWith<kMore>> task_error = task.error();
  const Eigen::Ref<const VectorWith<kMore>> task_reference = task.reference_velocity();
  const auto& reference = internal::WithOrder<kOrder>(task_reference);
  const auto& evaluated_gain = internal::Evaluate(gain.derived());
  ConstraintRows<kOrder> rows = internal::AppendMatrix(task.jacobian(), constraints);
  for (Eigen::Index i = 0; i < task.rows(); ++i) {
    rows.lower[i] = reference[i] - internal::EntryOfProduct<kOrder>(evaluated_gain, task_error, i);
  }
  rows.upper = rows.lower;
}

template <int kMore, int kOrder>
void FollowReference(const TrackingTask<kMore>& task, double rate,
                     LinearConstraints<kOrder>& constraints) {
  internal::Require(rate >= 0.0, "FollowReference: the rate is negative or NaN");
  FollowReference(task, Eigen::VectorXd::Constant(task.rows(), rate).asDiagonal(), constraints);
}

template <int kMore, int kOrder>
void AddConstraints(const LinearConstraints<kMore>& constraints, Eigen::Index first_variable,
                    LinearConstraints<kOrder>& result) {
  const Eigen::Index size = constraints.num_variables();
  internal::RequireVariables(first_variable, size, result.num_variables(),
                             "AddConstraints: the result has too few variables");
  const auto matrix = constraints.matrix();
  const auto lower = constraints.lower();
  const auto upper = constraints.upper();
  ConstraintRows<kOrder> rows = result.Append(matrix.rows());
  rows.matrix.middleCols(first_variable, size) = internal::WithOrder<kOrder>(matrix);
  rows.lower = internal::WithOrder<kOrder>(lower);
  rows.upper = internal::WithOrder<kOrder>(upper);
}

template <int kMore, typename Derived, int kOrder>
void Differentiate(const LinearConstraints<kMore>& constraints, const Eigen::MatrixBase<Derived>& x,
                   double rate, Eigen::Index first_variable, LinearConstraints<kOrder>& result) {
  static_assert(kMore > kOrder,
                "the constraints have to know one time derivative more than the result");
  const Eigen::Index size = constraints.num_variables();
  internal::RequireSize(x, size, "Differentiate: the vector of variables");
  internal::RequireVariables(first_variable, size, result.num_variables(),
                             "Differentiate: the result has too few variables");
  internal::Require(rate > 0.0, "Differentiate: the rate has to be positive");
  ConstraintRows<kOrder> rows = result.Append(constraints.rows());
  if (constraints.rows() == 0) return;
  // The first row is still empty, so it can hold the variables. This way, these can be a formula
  auto variables = rows.matrix.row(0).segment(first_variable, size).transpose();
  variables.noalias() = internal::WithOrder<kOrder>(x);
  const auto matrix = constraints.matrix();
  const auto lower = constraints.lower();
  const auto upper = constraints.upper();
  for (Eigen::Index i = 0; i < constraints.rows(); ++i) {
    NumberWith<kOrder> drift = 0.0;
    for (Eigen::Index j = 0; j < size; ++j) {
      drift += internal::RateAndDecay<kOrder>(matrix(i, j), rate) * variables[j];
    }
    // A bound that does not exist remains infinite, and its derivatives are zero
    if (!std::isinf(lower[i].value())) {
      rows.lower[i] = internal::RateAndDecay<kOrder>(lower[i], rate) - drift;
    }
    if (!std::isinf(upper[i].value())) {
      rows.upper[i] = internal::RateAndDecay<kOrder>(upper[i], rate) - drift;
    }
    // Bounds that approach each other too fast permit nothing. Then only the closer one counts
    if (lower[i] <= upper[i] && rows.lower[i] > rows.upper[i]) {
      const double value =
          internal::WithOrder<0>(matrix.row(i).transpose()).dot(internal::WithOrder<0>(variables));
      if (2.0 * value > lower[i].value() + upper[i].value()) {
        rows.lower[i] = rows.upper[i];
      } else {
        rows.upper[i] = rows.lower[i];
      }
    }
  }
  rows.matrix.middleCols(first_variable, size) = internal::WithOrder<kOrder>(matrix);
}

template <int kMore, typename Transformation, typename Offset, int kOrder>
void Substitute(const LinearConstraints<kMore>& constraints,
                const Eigen::MatrixBase<Transformation>& transformation,
                const Eigen::MatrixBase<Offset>& offset, Eigen::Index first_variable,
                LinearConstraints<kOrder>& result) {
  const Eigen::Index size = transformation.cols();
  internal::RequireSize(transformation, constraints.num_variables(), size,
                        "Substitute: the transformation");
  internal::RequireSize(offset, constraints.num_variables(), "Substitute: the offset");
  internal::RequireVariables(first_variable, size, result.num_variables(),
                             "Substitute: the result has too few variables");
  const auto matrix = constraints.matrix();
  const auto lower = constraints.lower();
  const auto upper = constraints.upper();
  const auto& evaluated_transformation = internal::Evaluate(transformation);
  const auto& evaluated_offset = internal::Evaluate(offset);
  const auto& a = internal::WithOrder<kOrder>(matrix);
  const auto& t = internal::WithOrder<kOrder>(evaluated_transformation);
  const auto& c = internal::WithOrder<kOrder>(evaluated_offset);
  ConstraintRows<kOrder> rows = result.Append(a.rows());
  for (Eigen::Index i = 0; i < a.rows(); ++i) {
    const NumberWith<kOrder> shift = a.row(i).transpose().dot(c);
    if (!std::isinf(internal::CoefficientOf(lower[i], 0))) {
      rows.lower[i] = internal::WithOrder<kOrder>(lower)[i] - shift;
    }
    if (!std::isinf(internal::CoefficientOf(upper[i], 0))) {
      rows.upper[i] = internal::WithOrder<kOrder>(upper)[i] - shift;
    }
  }
  // The product `a * t` of Eigen is hardly faster, and it would need additional memory
  for (Eigen::Index j = 0; j < size; ++j) {
    for (Eigen::Index i = 0; i < a.rows(); ++i) {
      rows.matrix(i, first_variable + j) = a.row(i).transpose().dot(t.col(j));
    }
  }
}

}  // namespace axode

#endif  // AXODE_CONTROL_LINEAR_CONSTRAINTS_H_

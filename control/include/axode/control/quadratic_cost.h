/// @file
/// Quadratic functions, which solvers for quadratic programs minimize.
#ifndef AXODE_CONTROL_QUADRATIC_COST_H_
#define AXODE_CONTROL_QUADRATIC_COST_H_

#include <axode/control/internal/arguments.h>
#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/spatial/internal/require.h>

#include <Eigen/Core>

#include <algorithm>

namespace axode {

/// The function `½ xᵀ H x + gᵀ x` of some variables `x`, as a sum of weighted squares without their
/// constant terms.
///
/// The variables are those of the `LinearConstraints` that belong to the same problem. In this
/// example, they are `[v̇; f]`, the accelerations of a robot and the forces that act on its feet.
/// The hand follows its reference as well as the constraints allow it, and the forces are small:
///
/// @code
/// axode::LinearConstraints<1> velocity(6, nv);
/// axode::LinearConstraints acceleration(6, nv);
/// axode::QuadraticCost cost(nv + num_forces);
/// // In every cycle
/// velocity.Clear();
/// FollowReference(hand_task, 10.0, velocity);
/// acceleration.Clear();
/// Differentiate(velocity, v, 10.0, 0, acceleration);
/// cost.Clear();
/// cost.AddLeastSquares(acceleration.matrix(), acceleration.lower(), 1.0);
/// cost.AddDeviation(VectorXd::Zero(num_forces), 1e-6, nv);
/// @endcode
///
/// All memory is allocated by the constructor, so the other functions can be used in a real-time
/// loop.
class QuadraticCost {
 public:
  /// The function is zero at first.
  EIGEN_ALWAYS_INLINE explicit QuadraticCost(Eigen::Index num_variables)
      : hessian_(Eigen::MatrixXd::Zero(num_variables, num_variables)),
        gradient_(Eigen::VectorXd::Zero(num_variables)),
        rows_(num_variables, kMaxRows) {
    internal::CheckBinaryCompatibility();
  }

  /// Removes everything.
  void Clear();

  /// Adds `½ Σ wᵢ (aᵢ x - bᵢ)²`, the deviation from `A x = b`, with one weight per row. The matrix
  /// belongs to the variables that begin with the given one.
  template <typename Matrix, typename Target, typename Weights>
  void AddLeastSquares(const Eigen::MatrixBase<Matrix>& matrix,
                       const Eigen::MatrixBase<Target>& target,
                       const Eigen::MatrixBase<Weights>& weights, Eigen::Index first_variable = 0) {
    const Eigen::Index size = matrix.cols();
    internal::RequireVariables(first_variable, size, num_variables(),
                               "AddLeastSquares: the cost has too few variables");
    internal::RequireSize(target, matrix.rows(), "AddLeastSquares: the vector b");
    internal::RequireSize(weights, matrix.rows(), "AddLeastSquares: the vector of weights");
    internal::Require((weights.derived().array() >= 0.0).all() && weights.derived().allFinite(),
                      "AddLeastSquares: a weight is negative or not finite");
    const auto& a = internal::Evaluate(matrix);
    const auto& b = internal::Evaluate(target);
    const auto& w = internal::Evaluate(weights);
    for (Eigen::Index i = 0; i < a.rows(); i += kMaxRows) {
      const Eigen::Index num_rows = (std::min)(kMaxRows, a.rows() - i);
      rows_.topLeftCorner(size, num_rows) =
          internal::WithOrder<0>(a.middleRows(i, num_rows).transpose());
      target_.head(num_rows) = internal::WithOrder<0>(b.segment(i, num_rows));
      weights_.head(num_rows) = w.segment(i, num_rows);
      AddRows(first_variable, size, num_rows);
    }
  }

  /// The same with one weight for all rows.
  template <typename Matrix, typename Target>
  void AddLeastSquares(const Eigen::MatrixBase<Matrix>& matrix,
                       const Eigen::MatrixBase<Target>& target, double weight,
                       Eigen::Index first_variable = 0) {
    AddLeastSquares(matrix, target, Eigen::VectorXd::Constant(matrix.rows(), weight),
                    first_variable);
  }

  /// Adds `½ Σ wᵢ (xᵢ - cᵢ)²`, the deviation of some variables from the given values. These
  /// variables begin with the given one.
  ///
  /// If the variables are the velocities of an arm whose goal is out of reach, the arm trembles in
  /// its stretched configuration. It comes to rest with a weight that grows with the square of the
  /// error, and still reaches the goals that are within reach:
  ///
  /// @code
  /// cost.AddLeastSquares(velocity.matrix(), velocity.lower(), 1.0);
  /// cost.AddDeviation(VectorXd::Zero(nv), 1e-8 + 0.01 * velocity.lower().squaredNorm());
  /// @endcode
  template <typename Values, typename Weights>
  void AddDeviation(const Eigen::MatrixBase<Values>& values,
                    const Eigen::MatrixBase<Weights>& weights, Eigen::Index first_variable = 0) {
    const Eigen::Index size = values.size();
    internal::RequireVariables(first_variable, size, num_variables(),
                               "AddDeviation: the cost has too few variables");
    internal::RequireSize(weights, size, "AddDeviation: the vector of weights");
    internal::Require((weights.derived().array() >= 0.0).all() && weights.derived().allFinite(),
                      "AddDeviation: a weight is negative or not finite");
    hessian_.diagonal().segment(first_variable, size) += weights;
    gradient_.segment(first_variable, size) -= weights.cwiseProduct(internal::WithOrder<0>(values));
  }

  /// The same with one weight for all of these variables.
  template <typename Values>
  void AddDeviation(const Eigen::MatrixBase<Values>& values, double weight,
                    Eigen::Index first_variable = 0) {
    AddDeviation(values, Eigen::VectorXd::Constant(values.size(), weight), first_variable);
  }

  [[nodiscard]] Eigen::Index num_variables() const { return gradient_.size(); }
  /// `H`, a symmetric matrix
  [[nodiscard]] const Eigen::MatrixXd& hessian() const { return hessian_; }
  /// `g`, the gradient at `x = 0`
  [[nodiscard]] const Eigen::VectorXd& gradient() const { return gradient_; }

 private:
  /// The rows of a matrix are added in groups of this size.
  static constexpr Eigen::Index kMaxRows = 16;

  void AddRows(Eigen::Index first_variable, Eigen::Index size, Eigen::Index num_rows);

  Eigen::MatrixXd hessian_;
  Eigen::VectorXd gradient_;
  // Arguments of `AddRows`, where every row of the matrix is a column
  Eigen::Matrix<double, Eigen::Dynamic, kMaxRows> rows_;
  Eigen::Vector<double, kMaxRows> target_;
  Eigen::Vector<double, kMaxRows> weights_;
};

}  // namespace axode

#endif  // AXODE_CONTROL_QUADRATIC_COST_H_

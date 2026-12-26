/// @file
/// Choice of the damping for a given stiffness.
#ifndef AXODE_CONTROL_DAMPING_DESIGN_H_
#define AXODE_CONTROL_DAMPING_DESIGN_H_

#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/mechanics/internal/cholesky.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/spatial/internal/require.h>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>

namespace axode {

/// The symmetric damping matrix that gives the same damping ratio to all modes of
///
///     M ẍ + D ẋ + K x = 0
///
/// With a ratio of one, the error of a task vanishes as fast as possible without overshooting. The
/// inertia depends on the configuration, so the damping is usually computed in every control cycle:
///
/// @code
/// axode::DampingDesign damping(6);
/// // In every cycle
/// damping.Update(task_dynamics.inertia(), stiffness, 0.7);
/// control.Update(task_dynamics, task, v, stiffness, damping.matrix());
/// @endcode
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
class DampingDesign {
 public:
  /// For matrices with the given number of rows. The damping is zero until the first update.
  EIGEN_ALWAYS_INLINE explicit DampingDesign(Eigen::Index rows) : DampingDesign(rows, Private()) {
    internal::CheckBinaryCompatibility();
  }

  /// The inertia has to be positive definite. The stiffness may be zero in some directions, but not
  /// negative. If the inertia has time derivatives, they are ignored.
  template <typename Inertia, typename Stiffness>
  void Update(const Eigen::MatrixBase<Inertia>& inertia,
              const Eigen::EigenBase<Stiffness>& stiffness, double damping_ratio) {
    internal::RequireSize(inertia, rows(), rows(), "DampingDesign: the inertia");
    internal::RequireSize(stiffness, rows(), rows(), "DampingDesign: the stiffness");
    inertia_.noalias() = internal::WithOrder<0>(inertia);
    stiffness_ = stiffness;
    Compute(damping_ratio);
  }

  [[nodiscard]] Eigen::Index rows() const { return damping_.rows(); }
  /// `D`
  [[nodiscard]] const Eigen::MatrixXd& matrix() const { return damping_; }

 private:
  struct Private {};
  DampingDesign(Eigen::Index rows, Private /*unused*/);

  void Compute(double damping_ratio);

  Eigen::MatrixXd inertia_;
  Eigen::MatrixXd stiffness_;
  Eigen::MatrixXd damping_;
  // Workspace
  internal::Cholesky decomposition_;  // of the inertia
  Eigen::Tridiagonalization<Eigen::MatrixXd> tridiagonal_;
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> modes_;
  Eigen::MatrixXd transformation_;
  Eigen::MatrixXd scaled_;
  Eigen::VectorXd diagonal_;
  Eigen::VectorXd subdiagonal_;
  Eigen::VectorXd workspace_;
};

}  // namespace axode

#endif  // AXODE_CONTROL_DAMPING_DESIGN_H_

#include <axode/mechanics/decoupled_equation_of_motion.h>
#include <axode/mechanics/internal/equation_coefficients.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <overdot/matrix.h>

#include <Eigen/Core>

namespace axode {

using Eigen::Index;
using Eigen::MatrixXd;

namespace {

/// Checks the sizes before anything is allocated for them.
Index NumOthers(Index nv, Index size) {
  internal::Require(0 <= size && size <= nv,
                    "DecoupledEquationOfMotion: there are fewer velocities than to be decoupled");
  return nv - size;
}

}  // namespace

template <int kOrder>
DecoupledEquationOfMotion<kOrder>::DecoupledEquationOfMotion(Index nv, Index size)
    : size_(size),
      original_(nv),
      result_(nv),
      connection_(MatrixXd::Zero(size, NumOthers(nv, size))),
      locked_inertia_(size),
      locked_(MatrixXd::Zero(size, size)),
      coupling_(MatrixXd::Zero(size, nv - size)) {}

// The new velocity w satisfies v = T w with T = [I, -A; 0, I]. The result is Tᵀ M T and
// Tᵀ (C T + M Ṫ), but without products of large matrices
template <int kOrder>
void DecoupledEquationOfMotion<kOrder>::Compute() {
  const auto& [m, c, g] = original_;
  const Index n1 = size_;
  const Index n2 = m[0].rows() - n1;
  // The equation determines one more derivative of the mass matrix, Ṁ = C + Cᵀ
  for (int k = 0; k <= kOrder; ++k) {
    locked_[k] = m[k].topLeftCorner(n1, n1);
    coupling_[k] = m[k].topRightCorner(n1, n2);
  }
  locked_[kOrder + 1] = c[kOrder].topLeftCorner(n1, n1);
  locked_[kOrder + 1] += c[kOrder].topLeftCorner(n1, n1).transpose();
  locked_[kOrder + 1] /= kOrder + 1.0;
  coupling_[kOrder + 1] = c[kOrder].topRightCorner(n1, n2);
  coupling_[kOrder + 1] += c[kOrder].bottomLeftCorner(n2, n1).transpose();
  coupling_[kOrder + 1] /= kOrder + 1.0;

  // M₁₁ A = M₁₂
  internal::Require(locked_inertia_.Compute(locked_[0]), internal::kSingularMassMatrix);
  auto& a = connection_;
  for (int k = 0; k <= kOrder + 1; ++k) {
    a[k] = coupling_[k];
    for (int i = 1; i <= k; ++i) a[k].noalias() -= locked_[i] * a[k - i];
    locked_inertia_.SolveLower(a[k]);
    locked_inertia_.SolveUpper(a[k]);
  }

  for (int k = 0; k <= kOrder; ++k) {
    MatrixXd& new_m = result_.m(k);
    new_m.setZero();
    new_m.topLeftCorner(n1, n1) = locked_[k];
    auto reduced = new_m.bottomRightCorner(n2, n2);
    reduced = m[k].bottomRightCorner(n2, n2);
    for (int i = 0; i <= k; ++i) reduced.noalias() -= coupling_[i].transpose() * a[k - i];

    MatrixXd& new_c = result_.c(k);
    new_c = c[k];
    for (int i = 0; i <= k; ++i) {
      new_c.rightCols(n2).noalias() -= c[i].leftCols(n1) * a[k - i];
      new_c.rightCols(n2).noalias() -= (i + 1.0) * m[k - i].leftCols(n1) * a[i + 1];
    }
    result_.g(k) = g[k];
    for (int i = 0; i <= k; ++i) {
      new_c.bottomRows(n2).noalias() -= a[i].transpose() * result_.c(k - i).topRows(n1);
      result_.g(k).tail(n2).noalias() -= a[i].transpose() * g[k - i].head(n1);
    }
  }
  result_.Publish();
  connection_.Publish();
}

template <int kOrder>
void DecoupledEquationOfMotion<kOrder>::AddConnection(
    Eigen::Ref<VectorWith<kOrder>> velocity) const {
  const Index n2 = velocity.size() - size_;
  if constexpr (kOrder == 0) {
    velocity.head(size_).noalias() += connection_[0] * velocity.tail(n2);
  } else {
    velocity.head(size_).noalias() += connection() * velocity.tail(n2);
  }
}

template <int kOrder>
void DecoupledEquationOfMotion<kOrder>::SubtractConnection(
    Eigen::Ref<overdot::MatrixX<kOrder + 1>> jacobian) const {
  const auto& a = connection();
  // Column by column, because the product of two matrices of numbers would allocate memory
  for (Index j = 0; j < a.cols(); ++j) {
    jacobian.col(size_ + j).noalias() -= jacobian.leftCols(size_) * a.col(j);
  }
}

template class DecoupledEquationOfMotion<0>;
template class DecoupledEquationOfMotion<1>;
template class DecoupledEquationOfMotion<2>;
template class DecoupledEquationOfMotion<3>;

}  // namespace axode

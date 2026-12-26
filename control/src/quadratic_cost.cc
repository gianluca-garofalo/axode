#include <axode/control/quadratic_cost.h>

#include <Eigen/Core>

#include <cmath>

namespace axode {

using Eigen::Index;

void QuadraticCost::Clear() {
  hessian_.setZero();
  gradient_.setZero();
}

void QuadraticCost::AddRows(Index first_variable, Index size, Index num_rows) {
  auto rows = rows_.topLeftCorner(size, num_rows);
  auto target = target_.head(num_rows);  // nothing has been written to the entries after it
  target.array() *= weights_.head(num_rows).array();
  gradient_.segment(first_variable, size).noalias() -= rows * target;
  for (Index i = 0; i < num_rows; ++i) rows.col(i) *= std::sqrt(weights_[i]);
  auto hessian = hessian_.block(first_variable, first_variable, size, size);
  hessian.selfadjointView<Eigen::Lower>().rankUpdate(rows);
  hessian.triangularView<Eigen::StrictlyUpper>() = hessian.transpose();
}

}  // namespace axode

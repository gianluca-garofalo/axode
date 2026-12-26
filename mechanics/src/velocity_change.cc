#include <axode/mechanics/velocity_change.h>

#include <Eigen/Core>

namespace axode {

using Eigen::MatrixXd;

template <int kOrder>
VelocityChange<kOrder>::VelocityChange(Eigen::Index new_nv, Eigen::Index nv)
    : original_(nv),
      transformation_(MatrixXd::Zero(nv, new_nv)),
      result_(new_nv),
      inertial_(MatrixXd::Zero(nv, new_nv)),
      coriolis_(MatrixXd::Zero(nv, new_nv)) {}

// The mass matrix is Tᵀ M T, the Coriolis matrix Tᵀ (C T + M Ṫ)
template <int kOrder>
void VelocityChange<kOrder>::Compute() {
  const auto& [m, c, g] = original_;
  const auto& t = transformation_;
  for (int k = 0; k <= kOrder; ++k) {
    inertial_[k].noalias() = m[0] * t[k];
    coriolis_[k].noalias() = c[0] * t[k];
    for (int i = 1; i <= k; ++i) {
      inertial_[k].noalias() += m[i] * t[k - i];
      coriolis_[k].noalias() += c[i] * t[k - i];
    }
    for (int i = 0; i <= k; ++i) coriolis_[k].noalias() += (i + 1.0) * m[k - i] * t[i + 1];

    result_.m(k).noalias() = t[0].transpose() * inertial_[k];
    result_.c(k).noalias() = t[0].transpose() * coriolis_[k];
    result_.g(k).noalias() = t[0].transpose() * g[k];
    for (int i = 1; i <= k; ++i) {
      result_.m(k).noalias() += t[i].transpose() * inertial_[k - i];
      result_.c(k).noalias() += t[i].transpose() * coriolis_[k - i];
      result_.g(k).noalias() += t[i].transpose() * g[k - i];
    }
  }
  result_.Publish();
}

template class VelocityChange<0>;
template class VelocityChange<1>;
template class VelocityChange<2>;
template class VelocityChange<3>;

}  // namespace axode

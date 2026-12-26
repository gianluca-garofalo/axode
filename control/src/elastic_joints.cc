#include <axode/control/elastic_joints.h>
#include <axode/spatial/internal/require.h>
#include <overdot/matrix.h>
#include <overdot/solve.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>

namespace axode {

using Eigen::Index;
using Eigen::MatrixXd;

void ElasticTransmission::Initialize() {
  auto& [stiffness, damping, motor_inertia] = parameters_;
  const Index size = stiffness.rows();
  if (damping.size() == 0) damping = MatrixXd::Zero(size, size);
  internal::RequireSize(stiffness, size, size, "ElasticTransmission: the stiffness");
  internal::RequireSize(damping, size, size, "ElasticTransmission: the damping");
  internal::RequireSize(motor_inertia, size, size,
                        "ElasticTransmission: the inertia of the motors");
  internal::Require(
      overdot::IsSymmetric(damping) && overdot::IsSymmetric(motor_inertia),
      "ElasticTransmission: the damping or the inertia of the motors is not symmetric");
  has_damping_ = !damping.isZero(0.0);
  const Eigen::LLT<MatrixXd> decomposition(stiffness);
  internal::Require(overdot::IsSymmetric(stiffness) && overdot::IsPositiveDefinite(decomposition),
                    "ElasticTransmission: the stiffness is not symmetric and positive definite");
  compliance_ = decomposition.solve(MatrixXd::Identity(size, size));
}

}  // namespace axode

#include <axode/mechanics/types.h>
#include <axode/robot/centroidal_dynamics.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/internal/moving_inertia.h>
#include <axode/robot/internal/screw_tree.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstddef>
#include <span>
#include <utility>

namespace axode {

template <int kOrder>
DynamicMatrices<kOrder>::DynamicMatrices(RobotModel model, CoriolisFactorization factorization)
    : factorization_(factorization),
      centroidal_(std::move(model)),
      equation_(centroidal_.model().nv()),
      rounding_errors_(Eigen::VectorXd::Zero(centroidal_.model().nv())) {
  if (factorization_ != CoriolisFactorization::kChristoffel) {
    for (auto& array : differences_) array = {centroidal_.model(), Matrix6<double>::Zero()};
  }
  Update(Kinematics<kOrder + 1>(centroidal_.model()));
}

// Let B be the inertia of the subtree that is moved by the screw j, [p; l] its momentum, and S the
// screws. For all i on the way from the world to j, it is
//
//     Mᵢⱼ = Sᵢᵀ B Sⱼ
//     Cᵢⱼ = Sᵢᵀ (B Ṡⱼ + K Sⱼ)         K = [0, -S(p); 0, (İ - S(l)) / 2]
//     Cⱼᵢ = (B Sⱼ)ᵀ Ṡᵢ + (Kᵀ Sⱼ)ᵀ Sᵢ
//     Ṁᵢⱼ = Cᵢⱼ + Cⱼᵢ
//
// If several screws share a degree of freedom, their rows and columns are added up. This is what
// becomes of the matrices for new velocities, because the relation between the two is constant.
template <int kOrder>
void DynamicMatrices<kOrder>::Compute(const internal::KinematicsView<kOrder + 1>& kinematics) {
  using internal::Angular;
  using internal::Linear;
  using internal::SetCoefficient;
  using Entry = NumberWith<kOrder>;
  centroidal_.Compute(kinematics);
  const auto& momentum = centroidal_.momentum_matrix_;  // B S
  const internal::ScrewTree tree(model());
  tree.Prepare(equation_.mass_matrix);
  tree.Prepare(equation_.coriolis_matrix);
  tree.Prepare(equation_.gravity_torques);
  tree.Prepare(rounding_errors_);

  for (int j = tree.size() - 1; j >= 0; --j) {
    const int dof_j = tree[j].dof;
    const internal::MovingInertia<kOrder + 1>& inertia = centroidal_.subtrees_[tree[j].body];
    internal::Taylor<Vector6<double>, kOrder> right;  // B Ṡⱼ + K Sⱼ
    internal::Taylor<Eigen::Vector3d, kOrder> left;   // Kᵀ Sⱼ, whose linear part is zero
    for (int k = 0; k <= kOrder; ++k) {
      right[k].setZero();
      left[k].setZero();
      for (int a = 0; a <= k; ++a) {
        const Vector6<double> screw = kinematics.screws(k - a).col(j);
        const Eigen::Vector3d p = inertia.LinearMomentum(a);
        const Eigen::Vector3d turned = inertia.angular_momentum(a).cross(Angular(screw));
        const Eigen::Vector3d stretched =
            (a + 1) * (inertia.rotational_inertia(a + 1) * Angular(screw));
        right[k] += (k - a + 1) * inertia.Multiply(a, kinematics.screws(k - a + 1).col(j));
        Linear(right[k]) += Angular(screw).cross(p);
        Angular(right[k]) += 0.5 * (stretched - turned);
        left[k] += p.cross(Linear(screw)) + 0.5 * (stretched + turned);
      }
    }

    Entry g;
    for (int k = 0; k <= kOrder; ++k) {
      SetCoefficient(g, k, -model().gravity().dot(Linear(momentum[k].col(j))));
    }
    tree.Add(g, equation_.gravity_torques[dof_j]);
    for (int i = j; i >= 0; i = tree[i].parent) {
      Entry m;
      Entry c_ij;
      Entry c_ji;
      SetCoefficient(m, 0, kinematics.screws(0).col(i).dot(momentum[0].col(j)));
      for (int k = 0; k <= kOrder; ++k) {
        double upper = 0.0;
        double lower = 0.0;
        for (int a = 0; a <= k; ++a) {
          const auto screw = kinematics.screws(a).col(i);
          const auto screw_rate = kinematics.screws(a + 1).col(i);  // divided by a + 1
          upper += screw.dot(right[k - a]);
          lower +=
              (a + 1) * screw_rate.dot(momentum[k - a].col(j)) + Angular(screw).dot(left[k - a]);
        }
        SetCoefficient(c_ij, k, upper);
        SetCoefficient(c_ji, k, lower);
        if (k < kOrder) SetCoefficient(m, k + 1, (upper + lower) / (k + 1));
      }
      const int dof_i = tree[i].dof;
      tree.Add(m, equation_.mass_matrix(dof_j, dof_i));
      tree.Add(c_ji, equation_.coriolis_matrix(dof_j, dof_i));
      if (i == j) continue;
      tree.Add(m, equation_.mass_matrix(dof_i, dof_j));
      tree.Add(c_ij, equation_.coriolis_matrix(dof_i, dof_j));
    }
    // The error of the sum of n² terms is not larger than n times that of the ones on the diagonal
    const int num_steps = tree.size() * tree.MaxNumSharing();
    tree.Add(inertia.size().RoundingError(kinematics.screws(0).col(j), num_steps),
             rounding_errors_[dof_j]);
  }

  // Without inertia, the whole row is zero
  for (int j = 0; j < model().nv(); ++j) {
    if (internal::CoefficientOf(equation_.mass_matrix(j, j), 0) > rounding_errors_[j]) continue;
    for (int i = 0; i < model().nv(); ++i) {
      SetCoefficient(equation_.mass_matrix(i, j), 0, 0.0);
      SetCoefficient(equation_.mass_matrix(j, i), 0, 0.0);
    }
  }
  if (factorization_ != CoriolisFactorization::kChristoffel) ChangeFactorization(kinematics);
}

// The difference D of the matrices Ψ of a body is skew-symmetric, and D V = 0. Along the axes of
// the working frame, the one of the adjoint factorization is
//
//     ½ (B ad(V) - ad(V)ᵀ B + [0, S(p); S(p), S(l)]) = [S(a), S(b) - T; S(b) + T, S(c)]
//
//     a = m ω            c = h × v + ½ tr(I) ω
//     b = ½ (m v + p)    T = ½ (S(h) S(ω) + S(ω) S(h))
template <int kOrder>
void DynamicMatrices<kOrder>::ChangeFactorization(
    const internal::KinematicsView<kOrder + 1>& kinematics) {
  using internal::Angular;
  using internal::Linear;
  const std::span<const Body> bodies = model().bodies();
  for (const Body& body : bodies.subspan(1)) {
    const internal::MovingInertia<kOrder + 1> inertia(kinematics, body);
    for (int k = 0; k <= kOrder; ++k) {
      Matrix6<double>& difference = differences_[k][body.id];
      if (factorization_ == CoriolisFactorization::kRotational) {
        const double half_trace = 0.5 * body.inertia.rotational_inertia().trace();
        difference.setZero();
        difference.bottomRightCorner<3, 3>() =
            Skew(half_trace * Angular(kinematics.twist(body.id, k)));
        continue;
      }
      const Eigen::Vector3d a = inertia.mass() * Angular(kinematics.twist(body.id, k));
      const Eigen::Vector3d b =
          0.5 * (inertia.mass() * Linear(kinematics.twist(body.id, k)) + inertia.LinearMomentum(k));
      Eigen::Vector3d c = Eigen::Vector3d::Zero();
      Eigen::Matrix3d t = Eigen::Matrix3d::Zero();
      for (int i = 0; i <= k; ++i) {
        const Eigen::Vector3d& h = inertia.first_moment(i);
        const auto v = Linear(kinematics.twist(body.id, k - i));
        const auto w = Angular(kinematics.twist(body.id, k - i));
        c += h.cross(v) + 0.5 * inertia.rotational_inertia(i).trace() * w;
        t += 0.5 * (h * w.transpose() + w * h.transpose());
        t.diagonal().array() -= h.dot(w);
      }
      difference << Skew(a), Skew(b) - t, Skew(b) + t, Skew(c);
      if (factorization_ == CoriolisFactorization::kMomentum) difference = -difference;
    }
  }
  for (int k = 0; k <= kOrder; ++k) {
    differences_[k][BodyId::kWorld].setZero();
    for (std::size_t i = bodies.size() - 1; i > 0; --i) {
      differences_[k][bodies[i].parent] += differences_[k][bodies[i].id];
    }
  }

  const internal::ScrewTree tree(model());
  for (int j = 0; j < tree.size(); ++j) {
    internal::Taylor<Vector6<double>, kOrder> right;  // D Sⱼ
    for (int k = 0; k <= kOrder; ++k) {
      right[k].setZero();
      for (int a = 0; a <= k; ++a) {
        right[k].noalias() += differences_[a][tree[j].body] * kinematics.screws(k - a).col(j);
      }
    }
    for (int i = tree[j].parent; i >= 0; i = tree[i].parent) {
      NumberWith<kOrder> difference;
      for (int k = 0; k <= kOrder; ++k) {
        double sum = 0.0;
        for (int a = 0; a <= k; ++a) sum += kinematics.screws(a).col(i).dot(right[k - a]);
        internal::SetCoefficient(difference, k, sum);
      }
      equation_.coriolis_matrix(tree[i].dof, tree[j].dof) += difference;
      equation_.coriolis_matrix(tree[j].dof, tree[i].dof) -= difference;
    }
  }
}

template class DynamicMatrices<0>;
template class DynamicMatrices<1>;
template class DynamicMatrices<2>;
template class DynamicMatrices<3>;

}  // namespace axode

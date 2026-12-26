#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/internal/screw_tree.h>
#include <axode/robot/jacobian_partials.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstddef>
#include <utility>

namespace axode {

using internal::Angular;
using internal::Linear;

JacobianPartials::JacobianPartials(RobotModel model, Frame frame)
    : model_(std::move(model)),
      frame_(std::move(frame)),
      jacobian_(6, internal::ScrewTree(model_).size()),
      partials_(static_cast<std::size_t>(model_.nv()), Matrix6X<double>::Zero(6, model_.nv())) {
  (void)model_.body(frame_.body);  // throws if it belongs to another model
  Update(Kinematics<0>(model_));
}

void JacobianPartials::Compute(const internal::KinematicsView<0>& kinematics) {
  const internal::ScrewTree tree(model_);
  const int last = tree.Last(frame_.body);
  const Eigen::Vector3d position = kinematics.pose(frame_.body) * frame_.offset.translation();
  for (int j = last; j >= 0; j = tree[j].parent) {
    const Vector6<double> screw = kinematics.screws(0).col(j);
    Linear(jacobian_.col(j)) = Linear(screw) + Angular(screw).cross(position);
    Angular(jacobian_.col(j)) = Angular(screw);
    tree.Prepare(partials_[static_cast<std::size_t>(tree[j].dof)]);
  }

  for (int k = last; k >= 0; k = tree[k].parent) {
    Matrix6X<double>& partial = partials_[static_cast<std::size_t>(tree[k].dof)];
    const Vector6<double> by = jacobian_.col(k);
    for (int i = last; i >= 0; i = tree[i].parent) {
      const Vector6<double> screw = jacobian_.col(i);
      Vector6<double> rate;
      if (tree.Moves(k, i)) {  // the axis turns together with the frame
        Linear(rate) = Angular(by).cross(Linear(screw));
        Angular(rate) = Angular(by).cross(Angular(screw));
      } else {  // the frame moves away from the axis
        Linear(rate) = Angular(screw).cross(Linear(by));
        Angular(rate).setZero();
      }
      tree.Add(rate, partial.col(tree[i].dof));
    }
  }
}

}  // namespace axode

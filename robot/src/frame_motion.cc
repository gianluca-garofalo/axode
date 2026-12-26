#include "robot/src/working_pose.h"

#include <axode/mechanics/moving_frame.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/internal/screw_tree.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

#include <utility>

namespace axode {

template <int kOrder>
FrameMotion<kOrder>::FrameMotion(RobotModel model, Frame frame, Frame reference)
    : MovingFrame<kOrder>(model.nv()),
      model_(std::move(model)),
      frame_(std::move(frame)),
      reference_(std::move(reference)) {
  Update(Kinematics<kOrder>(model_));
}

template <int kOrder>
void FrameMotion<kOrder>::Compute(const internal::KinematicsView<kOrder>& kinematics) {
  using internal::Angular;
  using internal::Linear;
  const internal::WorkingPose<kOrder> frame(kinematics, model_, frame_);
  const internal::WorkingPose<kOrder> reference(kinematics, model_, reference_);
  this->pose = reference.Relative(frame);

  // From both frames towards the world, until they move with the same screw. The other columns stay
  // zero
  const internal::ScrewTree tree(model_);
  tree.Prepare(this->jacobian);
  int screw_of_frame = tree.Last(frame_.body);
  int screw_of_reference = tree.Last(reference_.body);
  while (screw_of_frame != screw_of_reference) {
    const bool moves_frame = screw_of_frame > screw_of_reference;
    int& screw = moves_frame ? screw_of_frame : screw_of_reference;
    const double sign = moves_frame ? 1.0 : -1.0;
    internal::Taylor<Eigen::Vector3d, kOrder> linear;  // velocity v + ω × p of the origin
    internal::Taylor<Eigen::Vector3d, kOrder> angular;
    for (int k = 0; k <= kOrder; ++k) {
      linear[k] = sign * Linear(kinematics.screws(k).col(screw));
      angular[k] = sign * Angular(kinematics.screws(k).col(screw));
      for (int i = 0; i <= k; ++i) linear[k] += angular[i].cross(frame.origin(k - i));
    }
    Vector6<NumberWith<kOrder>> column;
    for (int k = 0; k <= kOrder; ++k) {
      internal::SetCoefficients(Linear(column), k, reference.AlongAxes(linear, k));
      internal::SetCoefficients(Angular(column), k, reference.AlongAxes(angular, k));
    }
    tree.Add(column, this->jacobian.col(tree[screw].dof));
    screw = tree[screw].parent;
  }
}

template class FrameMotion<0>;
template class FrameMotion<1>;
template class FrameMotion<2>;
template class FrameMotion<3>;
template class FrameMotion<4>;

}  // namespace axode

#include "robot/src/working_pose.h"

#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/types.h>
#include <axode/robot/external_wrench.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/internal/screw_tree.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace axode::internal {

template <int kOrder>
void AddWrench(const KinematicsView<kOrder>& kinematics, const RobotModel& model,
               const Frame& frame, const Taylor<Vector6<double>, kOrder>& wrench,
               Eigen::Ref<VectorWith<kOrder>, 0, Eigen::InnerStride<1>> torques) {
  // The same wrench with the moment about the origin of the working frame
  const WorkingPose<kOrder> pose(kinematics, model, frame);
  Taylor<Vector6<double>, kOrder> moved = wrench;
  for (int k = 0; k <= kOrder; ++k) {
    for (int i = 0; i <= k; ++i) Angular(moved[k]) += pose.origin(i).cross(Linear(wrench[k - i]));
  }

  const ScrewTree tree(model);
  for (int j = tree.Last(frame.body); j >= 0; j = tree[j].parent) {
    NumberWith<kOrder> torque;
    for (int k = 0; k <= kOrder; ++k) {
      double sum = 0.0;
      for (int i = 0; i <= k; ++i) sum += kinematics.screws(i).col(j).dot(moved[k - i]);
      SetCoefficient(torque, k, sum);
    }
    torques[tree[j].dof] += torque;
  }
}

template void AddWrench<0>(const KinematicsView<0>&, const RobotModel&, const Frame&,
                           const Taylor<Vector6<double>, 0>&,
                           Eigen::Ref<VectorWith<0>, 0, Eigen::InnerStride<1>>);
template void AddWrench<1>(const KinematicsView<1>&, const RobotModel&, const Frame&,
                           const Taylor<Vector6<double>, 1>&,
                           Eigen::Ref<VectorWith<1>, 0, Eigen::InnerStride<1>>);
template void AddWrench<2>(const KinematicsView<2>&, const RobotModel&, const Frame&,
                           const Taylor<Vector6<double>, 2>&,
                           Eigen::Ref<VectorWith<2>, 0, Eigen::InnerStride<1>>);
template void AddWrench<3>(const KinematicsView<3>&, const RobotModel&, const Frame&,
                           const Taylor<Vector6<double>, 3>&,
                           Eigen::Ref<VectorWith<3>, 0, Eigen::InnerStride<1>>);
template void AddWrench<4>(const KinematicsView<4>&, const RobotModel&, const Frame&,
                           const Taylor<Vector6<double>, 4>&,
                           Eigen::Ref<VectorWith<4>, 0, Eigen::InnerStride<1>>);

}  // namespace axode::internal

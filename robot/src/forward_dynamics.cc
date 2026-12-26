#include <axode/mechanics/equation_of_motion.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/inertia.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/internal/screw_tree.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>

namespace axode {

namespace {

[[noreturn]] void ThrowNoInertia(const Body& body) {
  internal::Throw<std::invalid_argument>("ForwardDynamics: the joint '" + body.joint_name +
                                         "' has a degree of freedom without inertia");
}

}  // namespace

ForwardDynamics::ForwardDynamics(RobotModel model)
    : model_(std::move(model)),
      torques_(Eigen::VectorXd::Zero(model_.nv())),
      velocity_(torques_),
      bodies_(model_),
      dofs_(static_cast<std::size_t>(model_.nv())),
      acceleration_(Eigen::VectorXd::Zero(model_.nv())) {
  if (internal::ScrewTree(model_).has_shared_dofs()) coupled_.emplace(model_);
}

void ForwardDynamics::Compute(const internal::KinematicsView<1>& kinematics) {
  using internal::Angular;
  using internal::Linear;
  const Eigen::VectorXd& torques = torques_[0];
  const Eigen::VectorXd& velocity = velocity_[0];
  const std::span<const Body> bodies = model_.bodies().subspan(1);
  const Eigen::Vector3d& gravity = model_.gravity();
  for (const Body& body : bodies) {
    ArticulatedBody& state = bodies_[body.id];
    const Pose<double>& pose = kinematics.pose(body.id);
    const Vector6<double>& twist = kinematics.twist(body.id, 0);
    const Inertia inertia = MapInertia(pose, body.inertia);
    state.inertia = inertia.Matrix();
    state.bias = CrossForce(twist, inertia * twist);
    Linear(state.bias) -= inertia.mass() * gravity;
    Angular(state.bias) -= inertia.first_moment().cross(gravity);
    state.size = {pose, body.inertia};
  }

  // From the tips to the world: what is behind a joint appears lighter, because the joint yields
  for (std::size_t i = bodies.size(); i-- > 0;) {
    const Body& body = bodies[i];
    ArticulatedBody& state = bodies_[body.id];
    for (int j = body.v_index + body.joint.nv() - 1; j >= body.v_index; --j) {
      const Vector6<double> screw = kinematics.screws(0).col(j);
      Dof& dof = dofs_[static_cast<std::size_t>(j)];
      dof.wrench.noalias() = state.inertia * screw;
      dof.inertia = screw.dot(dof.wrench);
      dof.force = torques[j] - screw.dot(state.bias);
      if (!(dof.inertia > state.size.RoundingError(screw, model_.nv()))) ThrowNoInertia(body);
      state.inertia.noalias() -= dof.wrench / dof.inertia * dof.wrench.transpose();
      state.bias.noalias() += state.inertia * (kinematics.screws(1).col(j) * velocity[j]);
      state.bias += dof.force / dof.inertia * dof.wrench;
    }
    if (body.parent != BodyId::kWorld) {
      ArticulatedBody& parent = bodies_[body.parent];
      parent.inertia += state.inertia;
      parent.bias += state.bias;
      parent.size += state.size;
    }
  }

  // From the world to the tips
  bodies_[BodyId::kWorld].acceleration.setZero();
  for (const Body& body : bodies) {
    Vector6<double> acceleration = bodies_[body.parent].acceleration;
    for (int j = body.v_index; j < body.v_index + body.joint.nv(); ++j) {
      const Dof& dof = dofs_[static_cast<std::size_t>(j)];
      acceleration += kinematics.screws(1).col(j) * velocity[j];
      acceleration_[j] = (dof.force - dof.wrench.dot(acceleration)) / dof.inertia;
      acceleration += kinematics.screws(0).col(j) * acceleration_[j];
    }
    bodies_[body.id].acceleration = acceleration;
  }
}

void ForwardDynamics::ComputeCoupled(CoupledJoints& joints) {
  const EquationOfMotion<>& equation = joints.dynamics.equation_of_motion();
  internal::Require(joints.mass_matrix.Compute(equation.mass_matrix),
                    "ForwardDynamics: there is a degree of freedom without inertia");
  acceleration_ = torques_[0] - equation.gravity_torques;
  acceleration_.noalias() -= equation.coriolis_matrix * velocity_[0];
  joints.mass_matrix.SolveLower(acceleration_);
  joints.mass_matrix.SolveUpper(acceleration_);
}

}  // namespace axode

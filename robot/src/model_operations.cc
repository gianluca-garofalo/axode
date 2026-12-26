#include <axode/robot/inertia.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/screw_motion.h>
#include <axode/robot/joint.h>
#include <axode/robot/model_operations.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

#include <algorithm>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace axode {

namespace {

/// The link from which `RobotBuilder` makes the given body.
Link LinkOf(const RobotModel& model, const Body& body) {
  Link link{.name = body.name,
            .parent = model.body(body.parent).name,
            .joint = body.joint,
            .placement = body.placement,
            .inertia = body.inertia,
            .joint_name = body.joint_name,
            .mimic = body.mimic};
  if (!body.mimic.joint.empty()) {  // the builder will include the relation again
    const Vector6<double> twist = body.joint.Twists() / body.mimic.multiplier;
    link.joint = Joint::Screws(twist);
    link.placement = body.placement * internal::ScrewMotion(twist, -body.mimic.offset);
    return link;
  }
  for (int dof = body.v_index; dof < body.v_index + body.joint.nv(); ++dof) {
    link.limits.push_back({.lower = model.limits().lower[dof],
                           .upper = model.limits().upper[dof],
                           .velocity = model.limits().velocity[dof],
                           .effort = model.limits().effort[dof]});
  }
  return link;
}

/// Frames other than those of the bodies.
std::span<const Frame> ExtraFrames(const RobotModel& model) {
  return model.frames().subspan(model.bodies().size());
}

/// A builder for the same robot, after `change(link, body)` has been applied to every link.
template <typename Change>
RobotBuilder CopyWith(const RobotModel& model, const Change& change,
                      const std::string& context = {}) {
  RobotBuilder builder(model.name(), context);
  builder.SetGravity(model.gravity());
  for (const Body& body : model.bodies().subspan(1)) {
    Link link = LinkOf(model, body);
    change(link, body);
    builder.AddLink(std::move(link));
  }
  for (const Frame& frame : ExtraFrames(model)) {
    builder.AddFrame(frame.name, model.body(frame.body).name, frame.offset);
  }
  return builder;
}

/// The same motion for a child whose frame is `a` instead of `b`, for the pose `H_ab`.
Joint MapJoint(const Pose<double>& pose, const Joint& joint) {
  if (joint.type() == Joint::Type::kScrews) {
    return Joint::Screws(Adjoint(pose) * joint.Twists());
  }
  if (joint.type() == Joint::Type::kSpherical) {
    return Joint::Spherical(pose * Unskew(joint.Twists().topLeftCorner<3, 3>()));
  }
  return joint;
}

}  // namespace

RobotModel MergeFixedJoints(const RobotModel& model) {
  // Every body is either kept, or described by its pose in another one that is kept
  internal::BodyArray<BodyId> host(model, BodyId::kWorld);
  internal::BodyArray<Pose<double>> pose_in_host(model, Pose<double>::Identity());
  internal::BodyArray<Inertia> inertia(model);
  for (const Body& body : model.bodies().subspan(1)) {
    if (body.joint.nv() > 0 || host[body.parent] == BodyId::kWorld) {
      host[body.id] = body.id;
    } else {
      host[body.id] = host[body.parent];
      pose_in_host[body.id] = pose_in_host[body.parent] * body.placement;
    }
    inertia[host[body.id]] += MapInertia(pose_in_host[body.id], body.inertia);
  }

  RobotBuilder builder(model.name());
  builder.SetGravity(model.gravity());
  for (const Body& body : model.bodies().subspan(1)) {
    if (host[body.id] != body.id) {
      builder.AddFrame(body.name, model.body(host[body.id]).name, pose_in_host[body.id]);
      continue;
    }
    Link link = LinkOf(model, body);
    link.parent = model.body(host[body.parent]).name;
    link.placement = pose_in_host[body.parent] * link.placement;
    link.inertia = inertia[body.id];
    builder.AddLink(std::move(link));
  }
  for (const Frame& frame : ExtraFrames(model)) {
    builder.AddFrame(frame.name, model.body(host[frame.body]).name,
                     pose_in_host[frame.body] * frame.offset);
  }
  return builder.Build();
}

RobotModel LockJoints(const RobotModel& model, const std::vector<BodyId>& bodies,
                      const Eigen::Ref<const Eigen::VectorXd>& q) {
  internal::RequireSize(q, model.nq(), "LockJoints: the configuration");
  // Joints that follow each other share a degree of freedom
  std::vector<bool> is_locked(static_cast<std::size_t>(model.nv()), false);
  for (const BodyId id : bodies) {
    const Body& body = model.body(id);  // throws if it belongs to another model
    if (body.joint.nv() > 0) is_locked[static_cast<std::size_t>(body.v_index)] = true;
  }
  const auto lock = [&](Link& link, const Body& body) {
    if (body.joint.nv() == 0 || !is_locked[static_cast<std::size_t>(body.v_index)]) return;
    const auto q_joint = q.segment(body.q_index, body.joint.nq());
    link.placement = body.placement * body.joint.Transform(q_joint);
    link.joint = Joint::Fixed();
    link.limits.clear();
    link.mimic = {};
  };
  return CopyWith(model, lock).Build();
}

RobotModel WithInertialParameters(const RobotModel& model,
                                  const Eigen::Ref<const Eigen::VectorXd>& parameters) {
  internal::RequireSize(parameters, 10 * model.num_bodies(),
                        "WithInertialParameters: the vector with ten parameters per body");
  const auto set_inertia = [&](Link& link, const Body& body) {
    link.inertia = Inertia::FromParameters(parameters.segment<10>(body.parameter_index));
  };
  return CopyWith(model, set_inertia).Build();
}

RobotModel Reroot(const RobotModel& model, BodyId new_root) {
  internal::Require(new_root != BodyId::kWorld, "Reroot: the world cannot be the root of a robot");
  std::vector<BodyId> path;  // from the new root to the old one
  for (BodyId id = new_root; id != BodyId::kWorld; id = model.body(id).parent) path.push_back(id);
  Pose<double> new_in_old = Pose<double>::Identity();  // in the neutral configuration
  for (const BodyId id : path) {
    if (id != path.back()) new_in_old = model.body(id).placement * new_in_old;
  }

  const auto reverse = [&](Link& link, const Body& body) {
    const auto position = std::ranges::find(path, body.id);
    if (position == path.end()) return;
    // The joint that moves the body from now on
    const bool is_root = position == path.begin();
    const Link old = LinkOf(model, model.body(is_root ? path.back() : *(position - 1)));
    link.joint_name = old.joint_name;
    link.limits = old.limits;
    link.mimic = old.mimic;
    if (is_root) {
      link.parent = kWorldName;
      link.placement = old.placement * new_in_old;
      link.joint = MapJoint(new_in_old.inverse(), old.joint);
      return;
    }
    link.parent = old.name;
    link.placement = old.placement.inverse();
    link.joint = MapJoint(old.placement, old.joint);
    if (link.joint.type() == Joint::Type::kScrews) {
      // (H exp(ξ₁ q₁) exp(ξ₂ q₂))⁻¹ = H⁻¹ exp(-Ad(H) ξ₂ q₂) exp(-Ad(H) ξ₁ q₁)
      link.joint = Joint::Screws(-link.joint.Twists().rowwise().reverse());
      std::ranges::reverse(link.limits);
    }
  };
  return CopyWith(model, reverse).Build();
}

RobotModel Attach(const RobotModel& base, const Frame& mount, const RobotModel& attachment,
                  const std::string& prefix) {
  const std::string& host = base.body(mount.body).name;
  const auto change_nothing = [](Link& /*link*/, const Body& /*body*/) {};
  RobotBuilder builder =
      CopyWith(base, change_nothing,
               "Attach: choose another prefix for the names of the attachment, because ");
  for (const Body& body : attachment.bodies().subspan(1)) {
    Link link = LinkOf(attachment, body);
    link.name = prefix + link.name;
    link.joint_name = prefix + link.joint_name;
    if (!link.mimic.joint.empty()) link.mimic.joint = prefix + link.mimic.joint;
    if (body.parent == BodyId::kWorld) {
      link.parent = host;
      link.placement = mount.offset * link.placement;
    } else {
      link.parent = prefix + link.parent;
    }
    builder.AddLink(std::move(link));
  }
  for (const Frame& frame : ExtraFrames(attachment)) {
    if (frame.body == BodyId::kWorld) {
      builder.AddFrame(prefix + frame.name, host, mount.offset * frame.offset);
    } else {
      builder.AddFrame(prefix + frame.name, prefix + attachment.body(frame.body).name,
                       frame.offset);
    }
  }
  return builder.Build();
}

}  // namespace axode

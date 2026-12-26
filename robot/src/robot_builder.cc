#include <axode/robot/inertia.h>
#include <axode/robot/internal/screw_motion.h>
#include <axode/robot/joint.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/is_rigid.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace axode {

using Eigen::Vector3d;
using Eigen::VectorXd;

namespace {

// --- Checks -------------------------------------------------------------------------------------

void Check(bool condition, const std::string& message) {
  if (!condition) internal::Throw<ModelError>(message);
}

void CheckPose(const Pose<double>& pose, const std::string& what) {
  Check(internal::IsRigid(pose),
        what +
            " is no rigid transformation; its rotation matrix has to consist of orthogonal unit "
            "vectors that form a right-handed frame");
}

void CheckInertia(const Inertia& inertia, const std::string& what) {
  Check(inertia.Matrix().allFinite(), what + "the inertia is not finite");
  Check(inertia.mass() >= 0.0, what + "the mass is negative");
  const Eigen::Matrix3d& i = inertia.rotational_inertia();
  Check((i - i.transpose()).norm() <= 1e-9 * i.norm(),
        what + "the rotational inertia is not symmetric");
}

void CheckLimits(const std::vector<DofLimits>& limits, int nv, const std::string& what) {
  Check(limits.empty() || limits.size() == static_cast<std::size_t>(nv),
        what + "there has to be one limit per degree of freedom");
  for (const DofLimits& limit : limits) {
    Check(limit.lower <= limit.upper && limit.velocity >= 0.0 && limit.effort >= 0.0,
          what + "the limits contradict each other");
  }
}

/// Whether the joint of a link follows another one.
bool IsFollower(const Link& link) { return !link.mimic.joint.empty(); }

void CheckMimic(const Link& link, const std::string& what) {
  if (!IsFollower(link)) return;
  Check(link.joint.nv() == 1,
        what + "only a joint with one degree of freedom can follow another one");
  Check(
      std::isfinite(link.mimic.multiplier) && std::isfinite(link.mimic.offset),
      what + "the multiplier and the offset of a joint that follows another one have to be finite");
  Check(link.limits.empty(),
        what + "a joint that follows another one has no limits; give those of the other one");
}

/// A number that no other model has.
std::uint32_t NextSerialNumber() {
  // A processor without atomic instructions, such as a Cortex-M0, would need a library for them
  using Atomic = std::atomic<std::uint32_t>;
  static std::conditional_t<Atomic::is_always_lock_free, Atomic, std::uint32_t> last = 0;
  return ++last;
}

}  // namespace

// --- Assembly -----------------------------------------------------------------------------------

/// Numbers the links depth first, beginning with the children of the world.
class RobotBuilder::TreeAssembler {
 public:
  TreeAssembler(const std::vector<Link>& links, const std::string& context) : context_(context) {
    for (const Link& link : links) {
      children_[link.parent].push_back(&link);
      joints_[link.joint_name] = &link;
    }
    AppendLinks();
    ShareCoordinates();
    data_.limits = {.lower = Collect(&DofLimits::lower),
                    .upper = Collect(&DofLimits::upper),
                    .velocity = Collect(&DofLimits::velocity),
                    .effort = Collect(&DofLimits::effort)};
  }

  [[nodiscard]] internal::RobotData& data() { return data_; }

 private:
  Body& body(BodyId id) { return data_.bodies[static_cast<std::size_t>(id.number())]; }
  [[nodiscard]] int num_bodies() const { return static_cast<int>(data_.bodies.size()); }

  /// Appends all links that are connected to the world. This is not a recursion, because a long
  /// rope would need more memory than there is on the stack.
  void AppendLinks() {
    std::vector<std::pair<const Link*, BodyId>> waiting;  // with their parents, the next one last
    const auto add_children = [&](BodyId parent) {
      const auto found = children_.find(body(parent).name);
      if (found == children_.end()) return;
      for (const Link* child : std::ranges::reverse_view(found->second)) {
        waiting.emplace_back(child, parent);
      }
    };
    add_children(BodyId::kWorld);
    while (!waiting.empty()) {
      const auto [link, parent] = waiting.back();
      waiting.pop_back();
      Append(*link, parent);
      add_children(data_.bodies.back().id);
    }
    for (auto child = data_.bodies.rbegin(); child->id != BodyId::kWorld; ++child) {
      body(child->parent).subtree_size += child->subtree_size;
    }
  }

  void Append(const Link& link, BodyId parent) {
    const BodyId id(num_bodies(), serial_number_);
    data_.bodies.push_back({.id = id,
                            .name = link.name,
                            .joint_name = link.joint_name,
                            .parent = parent,
                            .joint = link.joint,
                            .placement = link.placement,
                            .inertia = link.inertia,
                            .q_index = data_.nq,
                            .v_index = data_.nv,
                            .parameter_index = 10 * (id.number() - 1)});
    if (IsFollower(link)) IncludeMimic(FindLeader(link), data_.bodies.back());
    const Body& added = data_.bodies.back();

    int last_screw = data_.last_screws[static_cast<std::size_t>(parent.number())];
    for (int i = 0; i < added.joint.nv(); ++i) {
      const int screw = static_cast<int>(data_.screws.size());
      data_.screws.push_back(
          {.body = id, .parent = std::exchange(last_screw, screw), .dof = added.v_index + i});
    }
    data_.last_screws.push_back(last_screw);

    if (added.mimic.joint.empty()) {
      data_.nq += added.joint.nq();
      data_.nv += added.joint.nv();
      data_.body_of_dof.resize(static_cast<std::size_t>(data_.nv), id);
      limits_.insert(limits_.end(), link.limits.begin(), link.limits.end());
      limits_.resize(static_cast<std::size_t>(data_.nv));
    }
  }

  /// The joint on which another one depends in the end. It is a different one than the link says if
  /// that one follows a third joint.
  [[nodiscard]] Mimic FindLeader(const Link& link) const {
    Mimic relation = link.mimic;
    std::unordered_set<std::string> visited = {link.joint_name};
    while (true) {
      const std::string what = context_ + "link '" + link.name + "': the joint ";
      const auto leader = joints_.find(relation.joint);
      Check(leader != joints_.end(),
            what + "follows the joint '" + relation.joint + "', which does not exist");
      Check(leader->second->joint.nv() == 1, what + "follows the joint '" + relation.joint +
                                                 "', which does not have one degree of freedom");
      Check(visited.insert(relation.joint).second, what + "depends on joints that form a loop");
      const Mimic& next = leader->second->mimic;
      if (next.joint.empty()) return relation;
      relation = {.joint = next.joint,
                  .multiplier = relation.multiplier * next.multiplier,
                  .offset = relation.multiplier * next.offset + relation.offset};
    }
  }

  /// Describes a joint by the coordinate of the one that it follows:
  /// `exp(ξ (multiplier q + offset)) = exp(ξ offset) exp(multiplier ξ q)`.
  static void IncludeMimic(const Mimic& mimic, Body& body) {
    const Vector6<double> twist = body.joint.Twists();
    body.placement = body.placement * internal::ScrewMotion(twist, mimic.offset);
    if (mimic.multiplier == 0.0) {
      body.joint = Joint::Fixed();
    } else {
      body.joint = Joint::Screws(mimic.multiplier * twist);
      body.mimic = mimic;
    }
  }

  /// Gives the joints that follow others the indices of those, which can come later in the tree.
  void ShareCoordinates() {
    std::unordered_map<std::string, const Body*> bodies;
    for (const Body& body : data_.bodies) bodies[body.joint_name] = &body;
    for (Body& body : data_.bodies) {
      const auto leader = bodies.find(body.mimic.joint);
      // If it is not connected to the world, `Assemble` will complain
      if (body.mimic.joint.empty() || leader == bodies.end()) continue;
      body.q_index = leader->second->q_index;
      body.v_index = leader->second->v_index;
      const int screw = data_.last_screws[static_cast<std::size_t>(body.id.number())];
      data_.screws[static_cast<std::size_t>(screw)].dof = body.v_index;
    }
  }

  [[nodiscard]] VectorXd Collect(double DofLimits::*member) const {
    VectorXd values(data_.nv);
    std::ranges::transform(limits_, values.begin(), member);
    return values;
  }

  const std::string& context_;
  std::uint32_t serial_number_ = NextSerialNumber();
  internal::RobotData data_;
  std::unordered_map<std::string, std::vector<const Link*>> children_;
  std::unordered_map<std::string, const Link*> joints_;
  std::vector<DofLimits> limits_;
};

RobotBuilder::RobotBuilder(std::string name, std::string context)
    : name_(std::move(name)),
      context_(std::move(context)),
      gravity_(internal::RobotData().gravity) {}

RobotBuilder& RobotBuilder::AddLink(Link link) {
  if (link.joint_name.empty()) link.joint_name = link.name + "_joint";
  const std::string what = context_ + "link '" + link.name + "': ";
  CheckName(link.name);
  Check(!joint_names_.contains(link.joint_name),
        what + "there is already a joint '" + link.joint_name + "'");
  CheckPose(link.placement, what + "the placement");
  CheckInertia(link.inertia, what);
  CheckMimic(link, what);
  CheckLimits(link.limits, link.joint.nv(), what);
  names_.insert(link.name);
  joint_names_.insert(link.joint_name);
  links_.push_back(std::move(link));
  return *this;
}

RobotBuilder& RobotBuilder::AddFrame(std::string name, std::string link,
                                     const Pose<double>& offset) {
  Check(!names_.contains(name), context_ + "the name '" + name +
                                    "' of the new frame is used more than once; the name of its "
                                    "link comes second");
  CheckName(name);
  CheckPose(offset, context_ + "the offset of the frame '" + name + "'");
  names_.insert(name);
  frames_.push_back({std::move(name), std::move(link), offset});
  return *this;
}

RobotBuilder& RobotBuilder::SetGravity(const Vector3d& acceleration) {
  Check(acceleration.allFinite(), context_ + "the gravity is not finite");
  gravity_ = acceleration;
  return *this;
}

void RobotBuilder::CheckName(const std::string& name) const {
  Check(!name.empty(), context_ + "a link or a frame has no name");
  Check(!names_.contains(name), context_ + "the name '" + name + "' is used more than once");
}

RobotModel RobotBuilder::Assemble() const {
  internal::RobotData data = std::move(TreeAssembler(links_, context_).data());
  data.name = name_;
  data.gravity = gravity_;

  std::unordered_set<std::string_view> links = {kWorldName};
  for (const Link& link : links_) links.insert(link.name);
  std::unordered_map<std::string_view, BodyId> bodies;  // that are connected to the world
  for (const Body& body : data.bodies) bodies[body.name] = body.id;
  for (const Link& link : links_) {
    Check(links.contains(link.parent),
          context_ + "link '" + link.name + "': there is no parent '" + link.parent + "'");
    Check(bodies.contains(link.name),
          context_ + "link '" + link.name +
              "' is not connected to the world, because some links form a loop");
  }

  for (const Body& body : std::span(data.bodies).subspan(1)) {
    data.frames.emplace_back(body.id, Pose<double>::Identity(), body.name);
  }
  for (const NamedFrame& frame : frames_) {
    const auto body = bodies.find(frame.link);
    Check(body != bodies.end(),
          context_ + "frame '" + frame.name + "': there is no link '" + frame.link + "'");
    data.frames.emplace_back(body->second, frame.offset, frame.name);
  }
  return RobotModel(std::move(data));
}

}  // namespace axode

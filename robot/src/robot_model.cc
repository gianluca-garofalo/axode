#include <axode/robot/joint.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace axode {

using Eigen::VectorXd;
using internal::Require;
using internal::RequireSize;
using ConstRef = Eigen::Ref<const VectorXd>;
using Ref = Eigen::Ref<VectorXd>;

namespace {

/// The element with the given name. If there is none, the message lists the names that exist.
template <typename T>
const T& Find(std::string_view name, std::span<const T> elements, std::string T::*member,
              const RobotModel& model, const std::string& what) {
  const auto found = std::ranges::find(elements, name, member);
  if (found != elements.end()) return *found;
  std::string message =
      "the robot '" + model.name() + "' has no " + what + " '" + std::string(name) + "'";
  if (what == "body" && model.HasFrame(name)) {  // for example after MergeFixedJoints
    message += ", but a frame with this name; use FindFrame. It is fixed to the body '" +
               model.body(model.FindFrame(name).body).name + "'";
    internal::Throw<std::invalid_argument>(message);
  }
  constexpr std::size_t kMany = 50;
  if (elements.size() <= kMany) {
    message += "; there is";
    for (const T& element : elements) message += " '" + element.*member + "'";
  }
  internal::Throw<std::invalid_argument>(message);
}

/// Whether the coordinate of a joint is the one of another joint. If a function writes its result
/// into one of its arguments, it must not change this coordinate twice.
bool SharesCoordinate(const Body& body) { return !body.mimic.joint.empty(); }

}  // namespace

ModelError::~ModelError() = default;

// --- Bodies and frames --------------------------------------------------------------------------

const Body& RobotModel::FindBody(std::string_view name) const {
  return Find(name, bodies(), &Body::name, *this, "body");
}

const Body& RobotModel::FindJoint(std::string_view name) const {
  return Find(name, bodies().subspan(1), &Body::joint_name, *this, "joint");
}

const Body& RobotModel::FindJointWithOneCoordinate(std::string_view name) const {
  const Body& body = FindJoint(name);
  if (body.joint.nq() != 1) {
    internal::Throw<std::invalid_argument>("the joint '" + body.joint_name + "' has " +
                                           std::to_string(body.joint.nq()) +
                                           " coordinates instead of one");
  }
  return body;
}

double RobotModel::JointPosition(std::string_view joint,
                                 const Eigen::Ref<const VectorXd>& q) const {
  RequireSize(q, nq(), "JointPosition: the configuration");
  const Body& body = FindJointWithOneCoordinate(joint);
  return body.mimic.multiplier * q[body.q_index] + body.mimic.offset;
}

void RobotModel::SetJointPosition(std::string_view joint, double position,
                                  Eigen::Ref<VectorXd> q) const {
  RequireSize(q, nq(), "SetJointPosition: the configuration");
  const Body& body = FindJointWithOneCoordinate(joint);
  q[body.q_index] = (position - body.mimic.offset) / body.mimic.multiplier;
}

DofLimits RobotModel::JointLimits(std::string_view joint) const {
  const Body& body = FindJointWithOneCoordinate(joint);
  const Limits& all = limits();
  const double multiplier = body.mimic.multiplier;
  DofLimits result{.lower = multiplier * all.lower[body.v_index] + body.mimic.offset,
                   .upper = multiplier * all.upper[body.v_index] + body.mimic.offset,
                   .velocity = std::abs(multiplier) * all.velocity[body.v_index],
                   .effort = all.effort[body.v_index] / std::abs(multiplier)};
  if (multiplier < 0.0) std::swap(result.lower, result.upper);
  return result;
}

const Frame& RobotModel::FindFrame(std::string_view name) const {
  return Find(name, frames(), &Frame::name, *this, "frame");
}

bool RobotModel::HasFrame(std::string_view name) const {
  return std::ranges::find(frames(), name, &Frame::name) != frames().end();
}

void RobotModel::ThrowForeignBody() const {
  internal::Throw<std::invalid_argument>(
      "this body or frame does not belong to the robot '" + name() +
      "', but to another model; use FindBody or FindFrame of this one");
}

// --- Structure of the tree ----------------------------------------------------------------------

std::vector<BodyId> RobotModel::Leaves() const {
  std::vector<BodyId> leaves;
  for (const Body& body : bodies().subspan(1)) {
    if (body.subtree_size == 1) leaves.push_back(body.id);
  }
  return leaves;
}

BodyId RobotModel::BodyOfDof(int dof) const {
  Require(0 <= dof && dof < nv(), "RobotModel::BodyOfDof: there is no such degree of freedom");
  return data_->body_of_dof[static_cast<std::size_t>(dof)];
}

// --- Physical properties ------------------------------------------------------------------------

double RobotModel::TotalMass() const {
  double mass = 0.0;
  for (const Body& body : bodies()) mass += body.inertia.mass();
  return mass;
}

VectorXd RobotModel::InertialParameters() const {
  VectorXd parameters(10 * num_bodies());
  for (const Body& body : bodies().subspan(1)) {
    parameters.segment<10>(body.parameter_index) = body.inertia.Parameters();
  }
  return parameters;
}

// --- Configurations -----------------------------------------------------------------------------

VectorXd RobotModel::NeutralConfiguration() const {
  VectorXd q(nq());
  for (const Body& body : bodies()) {
    q.segment(body.q_index, body.joint.nq()) = body.joint.NeutralConfiguration();
  }
  return q;
}

VectorXd RobotModel::RandomConfiguration(std::mt19937& generator) const {
  constexpr double kTurn = 2.0 * std::numbers::pi;
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  std::normal_distribution<double> normal;

  VectorXd q(nq());
  for (const Body& body : bodies()) {
    const bool has_quaternion = body.joint.nq() > body.joint.nv();
    const int num_coordinates = has_quaternion ? body.joint.nq() - 4 : body.joint.nq();
    for (int i = 0; i < num_coordinates; ++i) {
      double lower = limits().lower[body.v_index + i];
      double upper = limits().upper[body.v_index + i];
      if (std::isinf(lower)) lower = std::isinf(upper) ? -0.5 * kTurn : upper - kTurn;
      if (std::isinf(upper)) upper = lower + kTurn;
      q[body.q_index + i] = lower + uniform(generator) * (upper - lower);
    }
    if (has_quaternion) {
      // The direction of a vector of normally distributed numbers is uniformly distributed
      Eigen::Vector4d x;
      for (double& entry : x) entry = normal(generator);
      q.segment<4>(body.q_index + num_coordinates) = x.normalized();
    }
  }
  return q;
}

void RobotModel::Integrate(const ConstRef& q, const ConstRef& v, double duration,
                           Ref result) const {
  RequireSize(q, nq(), "RobotModel::Integrate: the configuration");
  RequireSize(v, nv(), "RobotModel::Integrate: the velocity");
  RequireSize(result, nq(), "RobotModel::Integrate: the result");
  for (const Body& body : bodies()) {
    if (SharesCoordinate(body)) continue;
    const int n = body.joint.nq();
    const Joint::Vector step = duration * v.segment(body.v_index, body.joint.nv());
    result.segment(body.q_index, n) = body.joint.Integrate(q.segment(body.q_index, n), step);
  }
}

void RobotModel::Difference(const ConstRef& from, const ConstRef& to, Ref result) const {
  RequireSize(from, nq(), "RobotModel::Difference: the first configuration");
  RequireSize(to, nq(), "RobotModel::Difference: the second configuration");
  RequireSize(result, nv(), "RobotModel::Difference: the result");
  for (const Body& body : bodies()) {
    if (SharesCoordinate(body)) continue;
    const int n = body.joint.nq();
    result.segment(body.v_index, body.joint.nv()) =
        body.joint.Difference(from.segment(body.q_index, n), to.segment(body.q_index, n));
  }
}

void RobotModel::Normalize(Ref q) const {
  RequireSize(q, nq(), "RobotModel::Normalize: the configuration");
  for (const Body& body : bodies()) {
    auto coordinates = q.segment(body.q_index, body.joint.nq());
    coordinates = body.joint.Normalize(coordinates);
  }
}

}  // namespace axode

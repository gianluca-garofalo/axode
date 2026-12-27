/// @file
/// The model of a robot: a tree of rigid bodies that are connected by joints.
#ifndef AXODE_ROBOT_ROBOT_MODEL_H_
#define AXODE_ROBOT_ROBOT_MODEL_H_

#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/robot/inertia.h>
#include <axode/robot/joint.h>
#include <axode/spatial/internal/is_rigid.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace axode {

/// The description of a robot does not make sense.
class ModelError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
  ModelError(const ModelError&) = default;
  ModelError& operator=(const ModelError&) = default;
  // Only the library contains the type then. If it is a shared library, a program that hides its
  // symbols would otherwise have another one, and would not catch the error
  ~ModelError() override;
};

/// Identifies a body of a `RobotModel`.
///
/// It remembers its model, so a body or a frame of one robot cannot be mistaken for one of another:
/// functions throw `std::invalid_argument` if they get one from another model. A model that is made
/// from another one, for example by `MergeFixedJoints` or `Attach`, has its own bodies as well.
/// Find them there by their names.
class BodyId {
 public:
  /// The body that does not move. It belongs to every model.
  static const BodyId kWorld;

  /// The world.
  constexpr BodyId() = default;

  /// Position of the body in `RobotModel::bodies()`.
  ///
  /// The world has the number zero. The other bodies are numbered depth first, so a parent always
  /// comes before its children, and the bodies of a subtree have consecutive numbers.
  [[nodiscard]] constexpr int number() const { return number_; }

  [[nodiscard]] friend constexpr bool operator==(const BodyId& a, const BodyId& b) = default;

 private:
  friend class RobotBuilder;
  constexpr BodyId(int number, std::uint32_t model) : number_(number), model_(model) {}

  int number_ = 0;
  std::uint32_t model_ = 0;  // serial number of the model; zero for the world
};

inline constexpr BodyId BodyId::kWorld{};

/// Name of the body that does not move.
inline constexpr std::string_view kWorldName = "world";

/// Makes a joint follow another one, as gears, belts and the fingers of many grippers do. Its
/// position is always `multiplier * position of the other joint + offset`.
struct Mimic {
  /// Name of the joint that it follows. By default, there is none, and the joint moves on its own.
  std::string joint = {};
  double multiplier = 1.0;
  double offset = 0.0;  ///< in radians or meters
};

/// A rigid body, and the joint that connects it to its parent.
///
/// A joint that follows another one has no coordinate of its own: its `q_index` and `v_index` are
/// those of the other joint. The multiplier is already a part of `joint`, and the offset is a part
/// of `placement`, so the pose in the parent is `placement * joint.Transform(q)` as for every
/// joint. `RobotModel::JointPosition`, `SetJointPosition` and `JointLimits` take care of all this.
struct Body {
  BodyId id = BodyId::kWorld;
  std::string name = {};
  std::string joint_name = {};
  BodyId parent = BodyId::kWorld;
  Joint joint = {};
  Pose<double> placement =
      Pose<double>::Identity();  ///< pose in the parent if the joint is neutral
  Inertia inertia = {};          ///< with respect to the frame of the body

  int q_index = 0;  ///< first coordinate of the joint in the configuration
  /// First degree of freedom of the joint, in `v`, `τ` and the `Limits`. A joint without any, that
  /// is, with `joint.nv() == 0`, has the index of the next one.
  int v_index = 0;
  /// First of its ten entries in `RobotModel::InertialParameters`, and of its columns in a
  /// `Regressor`.
  int parameter_index = 0;
  int subtree_size = 1;  ///< number of bodies in the subtree that begins here, including this one
  /// The joint that this one follows, if there is one. If that joint follows another one in turn,
  /// it is the last one, which moves on its own.
  Mimic mimic = {};
};

/// A frame that is fixed to a body.
///
/// Functions that deal with a point of the robot take such a frame. It can be one with a name in
/// the model, `model.FindFrame("tool")`, or one that is made up on the spot, `Frame(hand,
/// tool_in_hand)`. The `BodyId` of a body stands for the frame of the body itself.
///
/// It only says where the frame is. Tasks and distances need to know how it moves, which
/// `FrameMotion` calculates.
struct Frame {
  // NOLINTNEXTLINE(google-explicit-constructor)
  Frame(BodyId body_id) : body(body_id) {}
  /// Throws `std::invalid_argument` if the pose is no rigid transformation.
  Frame(BodyId body_id, const Pose<double>& pose_in_body, std::string frame_name = {})
      : body(body_id), offset(pose_in_body), name(std::move(frame_name)) {
    internal::Require(internal::IsRigid(offset),
                      "Frame: the pose is no rigid transformation; its rotation matrix has to "
                      "consist of orthogonal unit vectors that form a right-handed frame");
  }

  BodyId body;
  Pose<double> offset = Pose<double>::Identity();  ///< pose of the frame in the body
  std::string name = {};                           ///< can be empty
};

/// Limits of one degree of freedom, in SI units. There are none by default.
struct DofLimits {
  static constexpr double kNone = std::numeric_limits<double>::infinity();

  double lower = -kNone;    ///< smallest position
  double upper = kNone;     ///< largest position
  double velocity = kNone;  ///< largest velocity in both directions
  double effort = kNone;    ///< largest force or torque in both directions
};

/// Limits of all degrees of freedom of a robot, one entry for each. The ones of a joint begin at
/// the `v_index` of its body.
struct Limits {
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;
  Eigen::VectorXd velocity;
  Eigen::VectorXd effort;
};

class RobotModel;

namespace internal {

/// One of the motions with a single coordinate that the joints of a robot consist of: a joint with
/// three degrees of freedom has three screws.
///
/// The algorithms deal with them one by one. They are numbered in the order of the bodies, so those
/// between a screw and the world always come before it. Usually, there is one screw per degree of
/// freedom, with the same number. If joints follow others, several screws share a degree of
/// freedom.
struct Screw {
  BodyId body;      ///< the first body that it moves
  int parent = -1;  ///< the screw before it on the way to the world, or -1 if there is none
  int dof = 0;      ///< its rate is the entry `v[dof]` of the velocity
};

class ScrewTree;

/// Everything that a `RobotModel` stores. By default, there is nothing but the world.
struct RobotData {
  std::string name;
  std::vector<Body> bodies = {Body{.name = std::string(kWorldName)}};
  std::vector<Frame> frames = {
      Frame(BodyId::kWorld, Pose<double>::Identity(), std::string(kWorldName))};
  std::vector<BodyId> body_of_dof;
  std::vector<Screw> screws;
  std::vector<int> last_screws = {-1};  ///< for each body: the last screw that moves it, or -1
  Limits limits;
  Eigen::Vector3d gravity = {0.0, 0.0, -9.81};
  int nq = 0;
  int nv = 0;
};

}  // namespace internal

/// The constant description of a robot: bodies, joints, frames and limits.
///
/// Models are made by `RobotBuilder` or `LoadUrdf`. They never change afterwards, and copies share
/// their data. Copying is therefore cheap: every algorithm keeps a copy of the model it was made
/// for, and several threads can use the same model. References to its bodies and frames are valid
/// as long as one of the copies exists, so give a new model a name before you ask for them.
///
/// The configuration `q` and the velocity `v` are vectors with `nq()` and `nv()` entries. `Joint`
/// explains what they mean for each type of joint, and every body knows where the ones of its joint
/// are. For joints with a single coordinate, the name is enough:
///
/// @code
/// Eigen::VectorXd q = model.NeutralConfiguration();
/// model.SetJointPosition("elbow", 0.5, q);
/// @endcode
///
/// The joints appear in the order of their bodies, which is depth first and may differ from the
/// order in which they were described. A joint that follows another one has no entry of its own.
///
/// Functions that return a vector allocate memory for it, so they belong to the preparation of a
/// real-time loop. All others can be used in it: they write into their last argument, which has to
/// have the right size.
class RobotModel {
 public:
  /// Nothing but the world.
  EIGEN_ALWAYS_INLINE RobotModel() : RobotModel(internal::RobotData()) {
    internal::CheckBinaryCompatibility();
  }
  // Moving a model copies it, so that a constructor can move its argument into a member and use it
  // for another one afterwards
  RobotModel(const RobotModel&) = default;
  RobotModel& operator=(const RobotModel&) = default;
  ~RobotModel() = default;

  /// Whether one is a copy of the other. Models that were made independently of each other differ,
  /// even if they describe the same robot.
  [[nodiscard]] friend bool operator==(const RobotModel& a, const RobotModel& b) {
    return a.data_ == b.data_;
  }

  [[nodiscard]] const std::string& name() const { return data_->name; }
  /// Number of coordinates of the configuration.
  [[nodiscard]] int nq() const { return data_->nq; }
  /// Number of degrees of freedom.
  [[nodiscard]] int nv() const { return data_->nv; }

  // --- Bodies and frames ----------------------------------------------------------------------

  /// Number of bodies without the world.
  [[nodiscard]] int num_bodies() const { return static_cast<int>(data_->bodies.size()) - 1; }
  /// All bodies in the order of their numbers, beginning with the world.
  [[nodiscard]] std::span<const Body> bodies() const& { return data_->bodies; }
  // A temporary model is gone before `for (const Body& body : LoadUrdf(file).bodies())` begins
  [[nodiscard]] std::vector<Body> bodies() && { return data_->bodies; }
  /// The body with the given identifier. Throws `std::invalid_argument` if it belongs to another
  /// model.
  [[nodiscard]] const Body& body(BodyId id) const {
    const auto i = static_cast<std::size_t>(id.number());
    if (i >= data_->bodies.size() || data_->bodies[i].id != id) ThrowForeignBody();
    return data_->bodies[i];
  }
  /// The body with the given name. Throws `std::invalid_argument` if there is none.
  [[nodiscard]] const Body& FindBody(std::string_view name) const;
  /// The body that is moved by the joint with the given name. Throws `std::invalid_argument` if
  /// there is none.
  [[nodiscard]] const Body& FindJoint(std::string_view name) const;

  /// All frames that have a name, beginning with those of the bodies.
  [[nodiscard]] std::span<const Frame> frames() const& { return data_->frames; }
  [[nodiscard]] std::vector<Frame> frames() && { return data_->frames; }
  /// The frame with the given name, which can be the one of a body. Throws `std::invalid_argument`
  /// if there is none.
  [[nodiscard]] const Frame& FindFrame(std::string_view name) const;
  [[nodiscard]] bool HasFrame(std::string_view name) const;

  // --- Structure of the tree ------------------------------------------------------------------

  /// Whether `ancestor` is the body itself or lies between it and the world.
  [[nodiscard]] bool IsAncestor(BodyId ancestor, BodyId descendant) const {
    const Body& first = body(ancestor);
    const int distance = body(descendant).id.number() - first.id.number();
    return 0 <= distance && distance < first.subtree_size;
  }
  /// The bodies without children.
  [[nodiscard]] std::vector<BodyId> Leaves() const;
  /// The body whose joint has the given degree of freedom. Bodies whose joints follow this one do
  /// not count.
  [[nodiscard]] BodyId BodyOfDof(int dof) const;

  // --- Joints with a single coordinate --------------------------------------------------------

  // These functions throw `std::invalid_argument` if there is no such joint, or if it has none or
  // several coordinates.

  /// The position of a joint, also if it follows another one.
  [[nodiscard]] double JointPosition(std::string_view joint,
                                     const Eigen::Ref<const Eigen::VectorXd>& q) const;
  /// Writes the position of a joint into a configuration, for example a measured one. If the joint
  /// follows another one, the other one gets the position that belongs to it.
  void SetJointPosition(std::string_view joint, double position,
                        Eigen::Ref<Eigen::VectorXd> q) const;
  /// The limits of a joint. For a joint that follows another one, they are what the limits of the
  /// other one mean for it.
  [[nodiscard]] DofLimits JointLimits(std::string_view joint) const;

  // --- Physical properties --------------------------------------------------------------------

  /// The control laws do not know the limits. Pass them to functions such as `LimitMotion`.
  [[nodiscard]] const Limits& limits() const { return data_->limits; }
  /// Gravitational acceleration along the axes of the world, by default `(0, 0, -9.81)`.
  [[nodiscard]] const Eigen::Vector3d& gravity() const { return data_->gravity; }
  /// Mass of all bodies.
  [[nodiscard]] double TotalMass() const;
  /// The `Inertia::Parameters` of all bodies except for the world, one after the other. The ten
  /// parameters of a body begin at its `parameter_index`.
  [[nodiscard]] Eigen::VectorXd InertialParameters() const;

  // --- Configurations -------------------------------------------------------------------------

  /// The configuration in which every body is at its placement: all coordinates are zero, and the
  /// quaternions are `(1, 0, 0, 0)`. It can be outside of the limits. Some arms, for example,
  /// cannot be stretched out.
  [[nodiscard]] Eigen::VectorXd NeutralConfiguration() const;
  /// A random configuration, uniformly distributed between the position limits and over all
  /// orientations. The range is one turn wide if a limit is missing, and it is [-π, π] without
  /// limits.
  [[nodiscard]] Eigen::VectorXd RandomConfiguration(std::mt19937& generator) const;
  /// The configuration that is reached from `q` by moving with the constant velocity `v` for some
  /// time. The result can take the place of `q`: `model.Integrate(q, v, time_step, q)`.
  ///
  /// This is exact for a constant velocity. An integrator of higher order for `q` as a vector, for
  /// example of Runge and Kutta, needs `ConfigurationRate` instead.
  void Integrate(const Eigen::Ref<const Eigen::VectorXd>& q,
                 const Eigen::Ref<const Eigen::VectorXd>& v, double duration,
                 Eigen::Ref<Eigen::VectorXd> result) const;
  /// The constant velocity that leads from one configuration to another in one unit of time.
  ///
  /// Spherical and free joints turn the shorter way, by at most half a turn. For all others, it is
  /// the difference of the coordinates.
  void Difference(const Eigen::Ref<const Eigen::VectorXd>& from,
                  const Eigen::Ref<const Eigen::VectorXd>& to,
                  Eigen::Ref<Eigen::VectorXd> result) const;
  /// Gives the quaternions of a configuration the length one. Throws `std::invalid_argument` if one
  /// of them is zero.
  void Normalize(Eigen::Ref<Eigen::VectorXd> q) const;

 private:
  friend class RobotBuilder;
  friend class internal::ScrewTree;

  [[noreturn]] void ThrowForeignBody() const;
  [[nodiscard]] const Body& FindJointWithOneCoordinate(std::string_view name) const;

  explicit RobotModel(internal::RobotData data)
      : data_(std::make_shared<const internal::RobotData>(std::move(data))) {}

  std::shared_ptr<const internal::RobotData> data_;
};

}  // namespace axode

#endif  // AXODE_ROBOT_ROBOT_MODEL_H_

/// @file
/// Connects Axode with the simulator MuJoCo. Both can load the same robot, but they may arrange
/// its joints in different orders, and they describe the motion of a free joint in different ways.
#ifndef SUPPORT_MUJOCO_ROBOT_H_
#define SUPPORT_MUJOCO_ROBOT_H_

#include <axode/robot/joint.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace support {

/// MuJoCo returns pointers to structures that the caller has to delete.
struct MujocoDeleter {
  void operator()(mjSpec* spec) const { mj_deleteSpec(spec); }
  void operator()(mjModel* model) const { mj_deleteModel(model); }
  void operator()(mjData* data) const { mj_deleteData(data); }
};
using MujocoSpec = std::unique_ptr<mjSpec, MujocoDeleter>;
using MujocoModel = std::unique_ptr<mjModel, MujocoDeleter>;
using MujocoData = std::unique_ptr<mjData, MujocoDeleter>;

/// Loads a URDF file into MuJoCo and adds what is missing there: the joint between the world and
/// the root link if the model of Axode has a free one, a floor, a lamp and a gray background.
inline MujocoModel LoadIntoMujoco(const std::string& urdf_file, const axode::RobotModel& robot) {
  std::array<char, 1000> message{};
  const MujocoSpec spec(mj_parseXML(urdf_file.c_str(), nullptr, message.data(), message.size()));
  if (spec == nullptr) throw std::runtime_error(message.data());

  const axode::Body& root = robot.bodies()[1];
  const bool is_missing =
      mjs_findElement(spec.get(), mjOBJ_JOINT, root.joint_name.c_str()) == nullptr;
  if (root.joint.type() == axode::Joint::Type::kFree && is_missing) {
    mjsJoint* joint = mjs_addFreeJoint(mjs_findBody(spec.get(), root.name.c_str()));
    mjs_setName(joint->element, root.joint_name.c_str());
  }

  mjsBody* world = mjs_findBody(spec.get(), "world");
  mjsGeom* floor = mjs_addGeom(world, nullptr);
  floor->type = mjGEOM_PLANE;
  floor->size[0] = floor->size[1] = 5.0;  // half of its length and width, in m
  floor->size[2] = 0.05;                  // of the squares it is drawn with, in m
  mjsLight* lamp = mjs_addLight(world, nullptr);
  lamp->pos[2] = 4.0;
  std::fill_n(lamp->diffuse, 3, 0.4F);
  std::fill_n(spec->visual.headlight.ambient, 3, 0.4F);  // makes the shadows less dark
  mjsTexture* sky = mjs_addTexture(spec.get(), nullptr);
  sky->type = mjTEXTURE_SKYBOX;
  sky->builtin = mjBUILTIN_FLAT;
  sky->width = sky->height = 2;
  std::fill_n(sky->rgb1, 3, 0.8);
  spec->visual.map.force = 0.015F;  // draws the arrows of forces longer than usual

  MujocoModel model(mj_compile(spec.get(), nullptr));
  if (model == nullptr) throw std::runtime_error(mjs_getError(spec.get()));
  return model;
}

/// Translates the state and the torques of a robot between Axode and MuJoCo.
///
/// The joints are matched by their names. MuJoCo may have more of them, for example the ones of
/// objects. The first three coordinates and velocities of a free joint need more than a copy:
/// MuJoCo gives its linear velocity along the axes of the world, but its angular velocity along the
/// ones of the body. In Axode, both are along the axes of the body.
///
/// A joint that follows another one has a coordinate of its own in MuJoCo, and a constraint that
/// makes it follow. In Axode, it has none, and the torque of the other joint moves both.
class JointMap {
 public:
  JointMap(const axode::RobotModel& robot, const mjModel& model) {
    for (const axode::Body& body : robot.bodies()) {
      if (body.joint.nv() == 0) continue;
      const int id = mj_name2id(&model, mjOBJ_JOINT, body.joint_name.c_str());
      if (id < 0) throw std::runtime_error("MuJoCo has no joint " + body.joint_name);
      const int type = model.jnt_type[id];
      if (body.joint.nv() != (type == mjJNT_FREE ? 6 : type == mjJNT_BALL ? 3 : 1)) {
        throw std::runtime_error("MuJoCo has another type of joint for " + body.joint_name);
      }
      std::vector<Entry>& entries = body.mimic.joint.empty() ? joints_ : followers_;
      entries.push_back({body, model.jnt_qposadr[id], model.jnt_dofadr[id]});
    }
  }

  /// Reads the configuration and the velocity into vectors that already have the right sizes.
  void ReadState(const mjData& data, Eigen::VectorXd& q, Eigen::VectorXd& v) const {
    for (const auto& [body, qpos_index, dof_index] : joints_) {
      const axode::Joint& joint = body.joint;
      const Eigen::Map<const Eigen::VectorXd> position(data.qpos + qpos_index, joint.nq());
      const Eigen::Map<const Eigen::VectorXd> velocity(data.qvel + dof_index, joint.nv());
      if (joint.type() == axode::Joint::Type::kFree) {
        const axode::Pose<double> pose = PoseFrom(position);
        q.segment<7>(body.q_index) = joint.ConfigurationFromPose(body.placement.inverse() * pose);
        v.segment<3>(body.v_index) = pose.linear().transpose() * velocity.head<3>();
        v.segment<3>(body.v_index + 3) = velocity.tail<3>();
      } else {
        q.segment(body.q_index, joint.nq()) = position;
        v.segment(body.v_index, joint.nv()) = velocity;
      }
    }
  }

  /// Sets the configuration and the velocity, for example at the start of the simulation.
  void WriteState(const Eigen::VectorXd& q, const Eigen::VectorXd& v, mjData& data) const {
    for (const auto& [body, qpos_index, dof_index] : joints_) {
      const axode::Joint& joint = body.joint;
      Eigen::Map<Eigen::VectorXd> position(data.qpos + qpos_index, joint.nq());
      Eigen::Map<Eigen::VectorXd> velocity(data.qvel + dof_index, joint.nv());
      position = q.segment(body.q_index, joint.nq());
      velocity = v.segment(body.v_index, joint.nv());
      if (joint.type() == axode::Joint::Type::kFree) {
        const axode::Pose<double> pose =
            body.placement * joint.Transform(q.segment<7>(body.q_index));
        const Eigen::Quaterniond orientation(pose.linear());
        position << pose.translation(), orientation.w(), orientation.vec();
        velocity.head<3>() = pose.linear() * v.segment<3>(body.v_index);
      }
    }
    for (const auto& [body, qpos_index, dof_index] : followers_) {
      data.qpos[qpos_index] = body.mimic.multiplier * q[body.q_index] + body.mimic.offset;
      data.qvel[dof_index] = body.mimic.multiplier * v[body.v_index];
    }
  }

  /// Sets the torques of the joints. MuJoCo applies them until they are set again.
  void WriteTorques(const Eigen::VectorXd& torques, mjData& data) const {
    for (const auto& [body, qpos_index, dof_index] : joints_) {
      Eigen::Map<Eigen::VectorXd> applied(data.qfrc_applied + dof_index, body.joint.nv());
      applied = torques.segment(body.v_index, body.joint.nv());
      if (body.joint.type() == axode::Joint::Type::kFree) {
        const Eigen::Map<const Eigen::VectorXd> position(data.qpos + qpos_index, 7);
        applied.head<3>() = PoseFrom(position).linear() * torques.segment<3>(body.v_index);
      }
    }
  }

 private:
  struct Entry {
    axode::Body body;
    int qpos_index;  // where the coordinates of the joint begin in mjData::qpos,
    int dof_index;   // and its velocities in mjData::qvel, qfrc_applied, ...
  };

  /// The pose of a body with a free joint. The scalar part of its quaternion comes first.
  static axode::Pose<double> PoseFrom(const Eigen::Map<const Eigen::VectorXd>& qpos) {
    const Eigen::Quaterniond orientation(qpos(3), qpos(4), qpos(5), qpos(6));
    return Eigen::Translation3d(qpos.head<3>()) * orientation.normalized();
  }

  std::vector<Entry> joints_;
  std::vector<Entry> followers_;  // joints that follow others
};

}  // namespace support

#endif  // SUPPORT_MUJOCO_ROBOT_H_

/// @file
/// Center of mass, momentum and potential energy of a robot.
#ifndef AXODE_ROBOT_CENTROIDAL_DYNAMICS_H_
#define AXODE_ROBOT_CENTROIDAL_DYNAMICS_H_

#include <axode/mechanics/types.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/internal/moving_inertia.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

namespace axode {

template <int kOrder>
class DynamicMatrices;

/// Quantities of a robot as a whole, with `kOrder` time derivatives. They are given along the axes
/// of the world.
///
/// @code
/// axode::Kinematics<1> kinematics(model);
/// axode::CentroidalDynamics<1> centroidal(model);
/// // In every cycle
/// kinematics.Update(q, v);
/// centroidal.Update(kinematics);
/// const Eigen::Vector3d velocity = Derivative<1>(centroidal.CenterOfMass());
/// @endcode
///
/// `DynamicMatrices` contains such an object, so it is not necessary to compute both of them.
///
/// For the quantities of a part, such as an arm, use a model in which all other bodies have no
/// mass; see `WithInertialParameters`.
///
/// All memory is allocated by the constructor, so the other functions can be used in a real-time
/// loop. Matrices are only computed when they are needed, and written into the argument `result`,
/// which has to have the right size.
template <int kOrder>
class CentroidalDynamics {
  static_assert(0 <= kOrder && kOrder <= 4,
                "CentroidalDynamics is available with up to four time derivatives");

 public:
  /// For the neutral configuration.
  explicit CentroidalDynamics(RobotModel model);

  /// The kinematics may know more than `kOrder` time derivatives.
  template <int kMore>
  void Update(const Kinematics<kMore>& kinematics) {
    Compute(internal::KinematicsView<kOrder>(kinematics, model_));
  }

  [[nodiscard]] const RobotModel& model() const { return model_; }

  /// Mass of all bodies.
  [[nodiscard]] double mass() const { return whole().mass(); }

  /// Position in the world. This and the following functions throw `std::invalid_argument` if the
  /// robot has no mass.
  [[nodiscard]] Eigen::Vector3<NumberWith<kOrder>> CenterOfMass() const;
  /// Writes the velocity of the center of mass per unit velocity of each degree of freedom, a
  /// matrix with three rows.
  void CenterOfMassJacobian(Eigen::Ref<MatrixWith<kOrder>> result) const;
  /// Writes the matrix with six rows that turns the velocity `v` into the momentum `[p; l]` of the
  /// robot. The angular momentum is the one about the center of mass.
  void CentroidalMomentumMatrix(Eigen::Ref<MatrixWith<kOrder>> result) const;

  /// The same with the angular momentum about the origin of the world. The robot does not need a
  /// mass.
  void SpatialMomentumMatrix(Eigen::Ref<MatrixWith<kOrder>> result) const;

  /// Energy due to gravity, which is zero if the center of mass is at the origin of the world.
  [[nodiscard]] NumberWith<kOrder> PotentialEnergy() const;

 private:
  template <int kLess>
  friend class DynamicMatrices;

  void Compute(const internal::KinematicsView<kOrder>& kinematics);
  [[nodiscard]] const internal::MovingInertia<kOrder>& whole() const {
    return subtrees_[BodyId::kWorld];
  }
  void RequireMass() const;
  /// Writes the momentum matrix with the angular momentum about a point in the working frame.
  void MomentumMatrixAbout(const internal::Taylor<Eigen::Vector3d, kOrder>& point,
                           Eigen::Ref<MatrixWith<kOrder>> result) const;

  RobotModel model_;
  Eigen::Vector3d origin_ = Eigen::Vector3d::Zero();  // of the working frame of the kinematics
  // The rest is given in this frame
  internal::BodyArray<internal::MovingInertia<kOrder>> subtrees_;  // by their first body
  internal::Taylor<Matrix6X<double>, kOrder> momentum_matrix_;     // with one column per screw
};

extern template class CentroidalDynamics<0>;
extern template class CentroidalDynamics<1>;
extern template class CentroidalDynamics<2>;
extern template class CentroidalDynamics<3>;
extern template class CentroidalDynamics<4>;

}  // namespace axode

#endif  // AXODE_ROBOT_CENTROIDAL_DYNAMICS_H_

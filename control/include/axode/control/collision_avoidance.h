/// @file
/// Distances between moving bodies, and constraints that keep them apart.
#ifndef AXODE_CONTROL_COLLISION_AVOIDANCE_H_
#define AXODE_CONTROL_COLLISION_AVOIDANCE_H_

#include <axode/control/capsule.h>
#include <axode/control/internal/arguments.h>
#include <axode/control/linear_constraints.h>
#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <overdot/number.h>
#include <overdot/transform.h>

#include <Eigen/Core>

namespace axode {

/// Distance `d` between two bodies, and how it changes with the velocity `v` of the system, with
/// `kOrder` time derivatives:
///
///     ḋ = jacobian * v + obstacle_rate
///
/// `ComputeDistance` provides it for capsules. For other shapes, fill it in with the results of
/// another library. If `p` and `q` are the closest points of the first and the second body, the
/// unit vector `n = (p - q) / d` has the right sign, also if the bodies overlap. The first body,
/// whose frame has the origin `x` and the Jacobian `J`, contributes `[n; (p - x) × n]ᵀ J`. The
/// second one contributes with the opposite sign, and with `q` instead of `p`.
template <int kOrder = 0>
struct BodyDistance {
  static_assert(0 <= kOrder && kOrder <= 4,
                "BodyDistance is available with up to four time derivatives");

  /// For a system with `nv` velocities.
  EIGEN_ALWAYS_INLINE explicit BodyDistance(Eigen::Index nv)
      : jacobian(Eigen::RowVectorX<NumberWith<kOrder>>::Zero(nv)) {
    internal::CheckBinaryCompatibility();
  }

  /// Between the surfaces. It is negative if the bodies overlap.
  NumberWith<kOrder> distance = 0.0;
  Eigen::RowVectorX<NumberWith<kOrder>> jacobian;
  /// The part of the rate that the system cannot influence.
  NumberWith<kOrder> obstacle_rate = 0.0;
  /// The closest points on the surfaces, along the axes of the frame of reference.
  Eigen::Vector3d point_a = Eigen::Vector3d::Zero();
  Eigen::Vector3d point_b = Eigen::Vector3d::Zero();
};

/// Writes the distance between two capsules that are fixed to frames of the same system. Both
/// frames need the same frame of reference.
///
/// @code
/// axode::BodyDistance distance(nv);
/// axode::LinearConstraints constraints(2, nv);
/// // In every cycle
/// constraints.Clear();
/// ComputeDistance(hand, hand_shape, head, head_shape, distance);
/// AvoidCollision(distance, 0.02, 10.0, constraints);
/// ComputeDistance(hand, hand_shape, overdot::Constant(table_pose), table_shape, distance);
/// AvoidCollision(distance, 0.02, 10.0, constraints);
/// @endcode
///
/// The closest points slide along the bodies, and the derivatives take this into account. They jump
/// when a closest point reaches the end of an axis, and they are large while two axes are almost
/// parallel, because the closest points then move fast.
///
/// If two long capsules can become parallel, avoid their collision with more than one constraint.
/// Otherwise, only the end that is closest at the moment is held, and the other one sinks. In the
/// next cycle, they change their roles, so that both ends pass the margin step by step. Add one
/// constraint for each end of both capsules, where an end is a ball:
///
/// @code
/// const axode::Capsule end{rod.b, rod.b, rod.radius};
/// @endcode
template <int kMoreA, int kMoreB, int kOrder>
void ComputeDistance(const MovingFrame<kMoreA>& frame_a, const Capsule& capsule_a,
                     const MovingFrame<kMoreB>& frame_b, const Capsule& capsule_b,
                     BodyDistance<kOrder>& result);

/// Writes the distance between a capsule that is fixed to a frame of the system and one that moves
/// on its own. Its pose has to know one time derivative more than the result, or to be marked as
/// `overdot::Constant` if the obstacle is at rest.
template <int kMore, int kObstacle, int kOrder>
void ComputeDistance(const MovingFrame<kMore>& frame, const Capsule& capsule,
                     const Pose<overdot::Number<kObstacle>>& obstacle_pose, const Capsule& obstacle,
                     BodyDistance<kOrder>& result);

/// Adds a constraint that keeps a distance above a margin. For the rate `a > 0`, it is
///
///     jacobian * v + obstacle_rate  >=  -a (distance - margin)
///
/// The distance approaches the margin at most exponentially with this rate. In a control loop, this
/// needs a time step of at most `1 / a`. A distance that is smaller than the margin grows back to
/// it.
///
/// If an obstacle comes so fast that the limits of the joints leave no such velocity, a solver
/// fails. To violate the margin as little as possible instead, add the row with one more variable
/// that is expensive:
///
/// @code
/// AvoidCollision(distance, 0.02, 10.0, alone);  // the variables are v
/// axode::ConstraintRows<0> row = constraints.Append(1);  // the variables are [v; s]
/// row.matrix << alone.matrix(), 1.0;
/// row.lower = alone.lower();
/// cost.AddDeviation(Eigen::VectorXd::Zero(1), 1e4, nv);
/// @endcode
template <int kMore, int kOrder>
void AvoidCollision(const BodyDistance<kMore>& distance, double margin, double rate,
                    LinearConstraints<kOrder>& constraints);

// ---------------------------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------------------------

namespace internal {

/// The distance between two capsules, and the wrenches `[f; n]` that tell how it changes.
///
/// They belong to a unit force along the shortest connection, from b to a, that acts at the closest
/// point of either capsule. The moments are about the origins of the poses. If these move with the
/// velocities `V_a` and `V_b`, the distance changes at the rate `wrench_aᵀ V_a - wrench_bᵀ V_b`.
template <int kOrder>
struct CapsuleDistance {
  NumberWith<kOrder> distance;
  Vector6<NumberWith<kOrder>> wrench_a;
  Vector6<NumberWith<kOrder>> wrench_b;
  Eigen::Vector3d point_a;
  Eigen::Vector3d point_b;
};

template <int kOrder>
[[nodiscard]] CapsuleDistance<kOrder> MeasureCapsules(const PoseWith<kOrder>& pose_a,
                                                      const Capsule& a,
                                                      const PoseWith<kOrder>& pose_b,
                                                      const Capsule& b);

/// `wrenchᵀ V`, where `V` is the velocity `[ṗ; ω]` of a pose.
template <int kOrder>
[[nodiscard]] NumberWith<kOrder> Power(const Vector6<NumberWith<kOrder>>& wrench,
                                       const Pose<overdot::Number<kOrder + 1>>& pose);

/// Adds `wrenchᵀ J` to a row, where `J` is the Jacobian of a frame. Eigen would allocate memory for
/// this product if there are derivatives.
template <int kOrder, int kMore>
void AddProduct(const Vector6<NumberWith<kOrder>>& wrench, const Matrix6XWith<kMore>& jacobian,
                Eigen::RowVectorX<NumberWith<kOrder>>& row) {
  for (Eigen::Index j = 0; j < jacobian.cols(); ++j) {
    const Vector6<NumberWith<kOrder>> velocity = WithOrder<kOrder>(jacobian.col(j));
    row[j] += wrench.dot(velocity);
  }
}

}  // namespace internal

template <int kMoreA, int kMoreB, int kOrder>
void ComputeDistance(const MovingFrame<kMoreA>& frame_a, const Capsule& capsule_a,
                     const MovingFrame<kMoreB>& frame_b, const Capsule& capsule_b,
                     BodyDistance<kOrder>& result) {
  const Eigen::Index nv = result.jacobian.size();
  internal::RequireSize(frame_a.jacobian, 6, nv,
                        "ComputeDistance: the Jacobian of the first frame");
  internal::RequireSize(frame_b.jacobian, 6, nv,
                        "ComputeDistance: the Jacobian of the second frame");
  const auto capsules =
      internal::MeasureCapsules<kOrder>(internal::WithOrder<kOrder>(frame_a.pose), capsule_a,
                                        internal::WithOrder<kOrder>(frame_b.pose), capsule_b);
  result.distance = capsules.distance;
  result.jacobian.setZero();
  internal::AddProduct<kOrder, kMoreA>(capsules.wrench_a, frame_a.jacobian, result.jacobian);
  internal::AddProduct<kOrder, kMoreB>(-capsules.wrench_b, frame_b.jacobian, result.jacobian);
  result.obstacle_rate = 0.0;
  result.point_a = capsules.point_a;
  result.point_b = capsules.point_b;
}

template <int kMore, int kObstacle, int kOrder>
void ComputeDistance(const MovingFrame<kMore>& frame, const Capsule& capsule,
                     const Pose<overdot::Number<kObstacle>>& obstacle_pose, const Capsule& obstacle,
                     BodyDistance<kOrder>& result) {
  static_assert(kObstacle > kOrder,
                "the pose of the obstacle has to know one time derivative more than the result: "
                "use PoseFromVelocity(pose, velocity), or overdot::Constant(pose) if it does not "
                "move");
  internal::RequireSize(frame.jacobian, 6, result.jacobian.size(),
                        "ComputeDistance: the Jacobian of the frame");
  const auto capsules =
      internal::MeasureCapsules<kOrder>(internal::WithOrder<kOrder>(frame.pose), capsule,
                                        internal::WithOrder<kOrder>(obstacle_pose), obstacle);
  result.distance = capsules.distance;
  result.jacobian.setZero();
  internal::AddProduct<kOrder, kMore>(capsules.wrench_a, frame.jacobian, result.jacobian);
  result.obstacle_rate =
      -internal::Power<kOrder>(capsules.wrench_b, internal::WithOrder<kOrder + 1>(obstacle_pose));
  result.point_a = capsules.point_a;
  result.point_b = capsules.point_b;
}

/// Explains why the pose of an obstacle must not be plain.
template <int kMore, int kOrder>
void ComputeDistance(const MovingFrame<kMore>& frame, const Capsule& capsule,
                     const Pose<double>& obstacle_pose, const Capsule& obstacle,
                     BodyDistance<kOrder>& result) {
  static_assert(kOrder < 0,
                "the plain pose does not tell how it moves: use overdot::Constant(pose) if it does "
                "not, or PoseFromVelocity(pose, velocity)");
  ComputeDistance(frame, capsule, overdot::Constant(obstacle_pose), obstacle, result);
}

template <int kMore, int kOrder>
void AvoidCollision(const BodyDistance<kMore>& distance, double margin, double rate,
                    LinearConstraints<kOrder>& constraints) {
  internal::Require(rate > 0.0, "AvoidCollision: the rate has to be positive");
  internal::RequireSize(distance.jacobian, 1, constraints.num_variables(),
                        "AvoidCollision: the Jacobian of the distance");
  ConstraintRows<kOrder> row = constraints.Append(1);
  row.matrix = internal::WithOrder<kOrder>(distance.jacobian);
  row.lower[0] = -rate * (internal::NumberWithOrder<kOrder>(distance.distance) - margin) -
                 internal::NumberWithOrder<kOrder>(distance.obstacle_rate);
}

}  // namespace axode

#endif  // AXODE_CONTROL_COLLISION_AVOIDANCE_H_

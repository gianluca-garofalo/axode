/// @file
/// Tasks that follow a reference.
#ifndef AXODE_CONTROL_TRACKING_TASK_H_
#define AXODE_CONTROL_TRACKING_TASK_H_

#include <axode/control/internal/arguments.h>
#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <overdot/number.h>
#include <overdot/order.h>
#include <overdot/transform.h>
#include <overdot/views.h>

#include <Eigen/Core>

#include <cstddef>
#include <span>
#include <vector>

namespace axode {

/// Some rows of a `TrackingTask` that can be filled in.
template <int kOrder>
struct TrackingRows {
  Eigen::Ref<VectorWith<kOrder>> error;               ///< `e`
  Eigen::Ref<MatrixWith<kOrder>> jacobian;            ///< `J`
  Eigen::Ref<VectorWith<kOrder>> reference_velocity;  ///< `r`
};

/// Something that has to follow a reference, such as a point, the pose of a hand, the center of
/// mass or all joints, with `kOrder` time derivatives. It can consist of several parts, one below
/// the other. This is what the control laws need to know:
///
/// The task moves with the velocity `J v` and its reference with `r`. The error `e` is zero if both
/// coincide. It is the gradient of an energy with respect to the relative motion,
/// `d/dt U(e) = eᵀ (J v - r)`. For coordinates `x` with the desired values `x_d`, this is simply
/// `e = x - x_d`, `J v = ẋ` and `r = ẋ_d`.
///
/// Functions such as `TrackPose` add their rows to a task. It has to be cleared in every cycle:
///
/// @code
/// axode::TrackingTask<1> task(5, nv);  // has room for five rows
/// // In every cycle
/// task.Clear();
/// TrackPoint(hand, path(overdot::Time<2>(t)), task);
/// TrackDirection(hand, Eigen::Vector3d::UnitZ(), overdot::Constant(down), task);
/// @endcode
///
/// The desired motion has to know one time derivative more than the task, because `r` is its rate
/// of change, or it is marked as `overdot::Constant`. The control laws compute the acceleration of
/// the reference, so `PdPlus<k>` needs a `TrackingTask<k + 1>`.
///
/// All memory is allocated by the constructor, so the other functions can be used in a real-time
/// loop.
template <int kOrder>
class TrackingTask {
  static_assert(0 <= kOrder && kOrder <= 4,
                "TrackingTask is available with up to four time derivatives");

 public:
  /// A task without rows. It has room for `max_rows` of them, and `nv` is the number of velocities
  /// of the system.
  EIGEN_ALWAYS_INLINE TrackingTask(Eigen::Index max_rows, Eigen::Index nv)
      : error_(max_rows),
        jacobian_(max_rows, nv),
        reference_velocity_(max_rows),
        group_sizes_(static_cast<std::size_t>(max_rows)) {
    internal::CheckBinaryCompatibility();
  }

  /// Removes all rows.
  void Clear() {
    rows_ = 0;
    num_groups_ = 0;
  }
  /// Adds rows that consist of zeros, and returns them. Throws `std::invalid_argument` if there is
  /// no room for them.
  ///
  /// @code
  /// axode::TrackingRows<1> height = task.Append(1);
  /// height.error[0] = z - z_desired;
  /// @endcode
  ///
  /// All of them should have the same unit, so that `TaskDynamics` can compare them. Six rows are
  /// an exception: they are those of a position and of an orientation.
  [[nodiscard]] TrackingRows<kOrder> Append(Eigen::Index rows) {
    internal::Require(0 <= rows && rows <= error_.size() - rows_,
                      "TrackingTask: there is no room for more rows; has Clear() been called?");
    TrackingRows<kOrder> added{error_.segment(rows_, rows), jacobian_.middleRows(rows_, rows),
                               reference_velocity_.segment(rows_, rows)};
    added.error.setZero();
    added.jacobian.setZero();
    added.reference_velocity.setZero();
    rows_ += rows;
    for (Eigen::Index rest = rows, size = rows == 6 ? 3 : rows; rest > 0; rest -= size) {
      group_sizes_[num_groups_++] = size;
    }
    return added;
  }

  /// Number of rows since the last `Clear`.
  [[nodiscard]] Eigen::Index rows() const { return rows_; }
  /// Number of velocities of the system.
  [[nodiscard]] Eigen::Index nv() const { return jacobian_.cols(); }

  /// `e`
  [[nodiscard]] Eigen::Map<const VectorWith<kOrder>> error() const {
    return {error_.data(), rows_};
  }
  /// `J`
  [[nodiscard]] Eigen::Map<const MatrixWith<kOrder>, Eigen::Unaligned, Eigen::OuterStride<>>
  jacobian() const {
    return {jacobian_.data(), rows_, nv(), Eigen::OuterStride<>(jacobian_.outerStride())};
  }
  /// `r`
  [[nodiscard]] Eigen::Map<const VectorWith<kOrder>> reference_velocity() const {
    return {reference_velocity_.data(), rows_};
  }
  /// How many rows belong together because they have the same unit, for example `{3, 2}` for a
  /// point and a direction.
  [[nodiscard]] std::span<const Eigen::Index> group_sizes() const {
    return {group_sizes_.data(), num_groups_};
  }

 private:
  Eigen::Index rows_ = 0;
  std::size_t num_groups_ = 0;
  VectorWith<kOrder> error_;
  MatrixWith<kOrder> jacobian_;
  VectorWith<kOrder> reference_velocity_;
  std::vector<Eigen::Index> group_sizes_;
};

/// Adds the tracking of any coordinates `x` with the velocity `ẋ = J v`.
///
/// This is also the way to track only a part of something, for example the horizontal position of a
/// foot:
///
/// @code
/// TrackCoordinates(foot.pose.translation().head<2>(), foot.jacobian.topRows<2>(), goal, task);
/// @endcode
///
/// The coordinates should have the same unit. Add others with another call.
///
/// Do not select a part of an orientation. It would no longer be the gradient of an energy, and the
/// frame can move away from its goal if the error is large. Use `TrackDirection` if the rotation
/// about one axis does not matter.
template <typename X, typename Jacobian, typename Desired, int kOrder>
void TrackCoordinates(const Eigen::MatrixBase<X>& x, const Eigen::MatrixBase<Jacobian>& jacobian,
                      const Eigen::MatrixBase<Desired>& desired, TrackingTask<kOrder>& task);

/// Adds the tracking of the origin of a frame, along the axes of its frame of reference.
template <int kMore, typename Desired, int kOrder>
void TrackPoint(const MovingFrame<kMore>& frame, const Eigen::MatrixBase<Desired>& desired_position,
                TrackingTask<kOrder>& task);

/// Adds the tracking of the pose of a frame. The desired one is given with respect to the same
/// frame of reference.
///
/// The error is the `PoseError` of the pose as seen from the desired one, and the velocity of the
/// task is the `BodyTwist` of the frame. Both are given along the axes *of the frame itself*, and
/// so are the rows of the stiffness and of the damping. With the velocity `r`, the frame would keep
/// its present deviation from the desired pose.
///
/// With a stiffness `K`, `K e` is the gradient of an energy if `K` is the same for all directions
/// of the position and for all axes of the rotation. Otherwise, this is only true for small errors,
/// and the frame can move away from its goal if they are large:
///
/// - If the stiffness of the position depends on the direction, prefer `TrackPoint` and
///   `TrackOrientation`, where this direction does not turn with the frame.
/// - If the rotation about one axis does not matter, use `TrackDirection` instead of a stiffness
///   that is zero for this axis.
template <int kMore, int kDesired, int kOrder>
void TrackPose(const MovingFrame<kMore>& frame, const Pose<overdot::Number<kDesired>>& desired_pose,
               TrackingTask<kOrder>& task);

/// Adds the tracking of the orientation of a frame, given by a rotation matrix. These are the last
/// three rows of `TrackPose`, along the axes of the frame itself.
template <int kMore, typename Desired, int kOrder>
void TrackOrientation(const MovingFrame<kMore>& frame,
                      const Eigen::MatrixBase<Desired>& desired_rotation,
                      TrackingTask<kOrder>& task);

/// Adds the tracking of a direction: the frame turns until its `axis` points in the desired
/// direction, and remains free to rotate about it. This is all that a screwdriver needs, for
/// example, or a hand that carries a glass of water.
///
/// @code
/// const Eigen::Vector3d down(0.0, 0.0, -1.0);
/// TrackDirection(hand, Eigen::Vector3d::UnitZ(), overdot::Constant(down), task);
/// @endcode
///
/// The axis is given along the axes of the frame itself, and the desired direction along those of
/// the frame of reference. Both can have any length except zero.
///
/// There are two rows: the rotations about two axes that are perpendicular to `axis` and to each
/// other, and that are fixed to the frame. The error has the length `2 sin(θ/2)` for the angle `θ`
/// between both directions, and it is the gradient of `4 (1 - cos(θ/2))`. The same is true for a
/// stiffness times the error if the stiffness is the same for both rows.
template <int kMore, typename Desired, int kOrder>
void TrackDirection(const MovingFrame<kMore>& frame, const Eigen::Vector3d& axis,
                    const Eigen::MatrixBase<Desired>& desired_direction,
                    TrackingTask<kOrder>& task);

/// Adds the tracking of the configuration of all joints, one row per joint velocity.
///
/// For ordinary joints with the coordinates `q`, the arguments are `q - q_d` and the rate of change
/// of `q_d`. Joints that turn in all directions have other errors, such as `RotationError`;
/// `ConfigurationError` computes them for all joints of a robot.
///
/// The Jacobian is the identity, for which `TaskDynamics::Update(equation)` can be used.
template <typename Error, typename Reference, int kOrder>
void TrackJoints(const Eigen::MatrixBase<Error>& error,
                 const Eigen::MatrixBase<Reference>& reference_velocity,
                 TrackingTask<kOrder>& task);

/// Adds the rows of a task in terms of another velocity `w` of the system, where `v = T w`. This
/// belongs to `VelocityChange` for equations of motion.
template <int kMore, typename Derived, int kOrder>
void ChangeVelocity(const TrackingTask<kMore>& task,
                    const Eigen::MatrixBase<Derived>& transformation, TrackingTask<kOrder>& result);

// ---------------------------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------------------------

namespace internal {

/// Explains what is wrong if a desired motion cannot be used for a task.
template <int kDesired, int kOrder>
constexpr void RequireKnownReference() {
  static_assert(kDesired > kOrder,
                "the desired motion has to know one time derivative more than the TrackingTask, or "
                "it has to be marked as overdot::Constant");
}

/// Fills in the rows of `TrackPose`, where `rows.jacobian` is the Jacobian of the frame at first.
template <int kOrder>
void ComputePoseError(const PoseWith<kOrder>& pose,
                      const Pose<overdot::Number<kOrder + 1>>& desired_pose,
                      TrackingRows<kOrder>& rows);
/// The same for `TrackOrientation`, where it is the last part of the Jacobian of the frame.
template <int kOrder>
void ComputeOrientationError(const Eigen::Matrix3<NumberWith<kOrder>>& rotation,
                             const Eigen::Matrix3<overdot::Number<kOrder + 1>>& desired_rotation,
                             TrackingRows<kOrder>& rows);
/// Fills in the rows of `TrackDirection` except for the Jacobian, and returns the axes of the
/// rotations that they belong to.
template <int kOrder>
[[nodiscard]] Eigen::Matrix<NumberWith<kOrder>, 2, 3> ComputeDirectionError(
    const Eigen::Matrix3<NumberWith<kOrder>>& rotation, const Eigen::Vector3d& axis,
    const Eigen::Vector3<overdot::Number<kOrder + 1>>& desired_direction,
    TrackingRows<kOrder>& rows);

}  // namespace internal

template <typename X, typename Jacobian, typename Desired, int kOrder>
void TrackCoordinates(const Eigen::MatrixBase<X>& x, const Eigen::MatrixBase<Jacobian>& jacobian,
                      const Eigen::MatrixBase<Desired>& desired, TrackingTask<kOrder>& task) {
  internal::RequireKnownReference<overdot::kOrderOf<Desired>, kOrder>();
  internal::RequireSize(jacobian, x.size(), task.nv(), "TrackCoordinates: the Jacobian");
  internal::RequireSize(desired, x.size(), "TrackCoordinates: the vector of desired values");
  TrackingRows<kOrder> rows = task.Append(x.size());
  rows.error.noalias() = internal::WithOrder<kOrder>(x);
  rows.error -= internal::WithOrder<kOrder>(desired);
  rows.jacobian.noalias() = internal::WithOrder<kOrder>(jacobian);
  rows.reference_velocity = internal::WithOrder<kOrder>(overdot::views::Dt(desired.derived()));
}

template <int kMore, typename Desired, int kOrder>
void TrackPoint(const MovingFrame<kMore>& frame, const Eigen::MatrixBase<Desired>& desired_position,
                TrackingTask<kOrder>& task) {
  TrackCoordinates(frame.pose.translation(), frame.jacobian.template topRows<3>(), desired_position,
                   task);
}

template <int kMore, int kDesired, int kOrder>
void TrackPose(const MovingFrame<kMore>& frame, const Pose<overdot::Number<kDesired>>& desired_pose,
               TrackingTask<kOrder>& task) {
  internal::RequireKnownReference<kDesired, kOrder>();
  internal::RequireSize(frame.jacobian, 6, task.nv(), "TrackPose: the Jacobian of the frame");
  TrackingRows<kOrder> rows = task.Append(6);
  rows.jacobian = internal::WithOrder<kOrder>(frame.jacobian);
  internal::ComputePoseError<kOrder>(internal::WithOrder<kOrder>(frame.pose),
                                     internal::WithOrder<kOrder + 1>(desired_pose), rows);
}

/// Explains why a frame cannot follow a plain pose.
template <int kMore, int kOrder>
void TrackPose(const MovingFrame<kMore>& frame, const Pose<double>& desired_pose,
               TrackingTask<kOrder>& task) {
  static_assert(kOrder < 0,
                "the plain pose does not tell how it moves: use overdot::Constant(pose) if it does "
                "not, or PoseFromVelocity(pose, WithDerivatives(velocity, acceleration))");
  TrackPose(frame, overdot::Constant(desired_pose), task);
}

template <int kMore, typename Desired, int kOrder>
void TrackOrientation(const MovingFrame<kMore>& frame,
                      const Eigen::MatrixBase<Desired>& desired_rotation,
                      TrackingTask<kOrder>& task) {
  EIGEN_STATIC_ASSERT_MATRIX_SPECIFIC_SIZE(Desired, 3, 3);
  internal::RequireKnownReference<overdot::kOrderOf<Desired>, kOrder>();
  internal::RequireSize(frame.jacobian, 6, task.nv(),
                        "TrackOrientation: the Jacobian of the frame");
  TrackingRows<kOrder> rows = task.Append(3);
  rows.jacobian = internal::WithOrder<kOrder>(frame.jacobian.template bottomRows<3>());
  internal::ComputeOrientationError<kOrder>(
      internal::WithOrder<kOrder>(frame.pose.linear()),
      overdot::views::Truncate<kOrder + 1>(desired_rotation.derived()), rows);
}

template <int kMore, typename Desired, int kOrder>
void TrackDirection(const MovingFrame<kMore>& frame, const Eigen::Vector3d& axis,
                    const Eigen::MatrixBase<Desired>& desired_direction,
                    TrackingTask<kOrder>& task) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Desired, 3);
  internal::RequireKnownReference<overdot::kOrderOf<Desired>, kOrder>();
  internal::RequireSize(frame.jacobian, 6, task.nv(), "TrackDirection: the Jacobian of the frame");
  TrackingRows<kOrder> rows = task.Append(2);
  const Eigen::Matrix<NumberWith<kOrder>, 2, 3> axes = internal::ComputeDirectionError<kOrder>(
      internal::WithOrder<kOrder>(frame.pose.linear()), axis,
      overdot::views::Truncate<kOrder + 1>(desired_direction.derived()), rows);
  for (Eigen::Index j = 0; j < task.nv(); ++j) {
    const Eigen::Vector3<NumberWith<kOrder>> angular_velocity =
        internal::WithOrder<kOrder>(frame.jacobian.col(j).template tail<3>());
    rows.jacobian.col(j).noalias() = axes * angular_velocity;
  }
}

template <typename Error, typename Reference, int kOrder>
void TrackJoints(const Eigen::MatrixBase<Error>& error,
                 const Eigen::MatrixBase<Reference>& reference_velocity,
                 TrackingTask<kOrder>& task) {
  internal::RequireSize(error, task.nv(), "TrackJoints: the error");
  internal::RequireSize(reference_velocity, task.nv(), "TrackJoints: the reference velocity");
  TrackingRows<kOrder> rows = task.Append(task.nv());
  rows.error.noalias() = internal::WithOrder<kOrder>(error);
  rows.jacobian.setIdentity();
  rows.reference_velocity.noalias() = internal::WithOrder<kOrder>(reference_velocity);
}

template <int kMore, typename Derived, int kOrder>
void ChangeVelocity(const TrackingTask<kMore>& task,
                    const Eigen::MatrixBase<Derived>& transformation,
                    TrackingTask<kOrder>& result) {
  internal::RequireSize(transformation, task.nv(), result.nv(),
                        "ChangeVelocity: the transformation");
  const auto& t = internal::Evaluate(transformation);
  Eigen::Index first = 0;
  for (const Eigen::Index size : task.group_sizes()) {
    TrackingRows<kOrder> rows = result.Append(size);
    rows.error = internal::WithOrder<kOrder>(task.error().segment(first, size));
    rows.reference_velocity =
        internal::WithOrder<kOrder>(task.reference_velocity().segment(first, size));
    // The product of two matrices of numbers would allocate memory
    const auto jacobian = task.jacobian().middleRows(first, size);
    for (Eigen::Index j = 0; j < result.nv(); ++j) {
      for (Eigen::Index i = 0; i < task.nv(); ++i) {
        rows.jacobian.col(j) +=
            internal::WithOrder<kOrder>(jacobian.col(i)) * internal::WithOrder<kOrder>(t.col(j))[i];
      }
    }
    first += size;
  }
}

}  // namespace axode

#endif  // AXODE_CONTROL_TRACKING_TASK_H_

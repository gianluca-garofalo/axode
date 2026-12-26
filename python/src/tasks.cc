#include "python/src/arguments.h"
#include "python/src/module.h"
#include "python/src/types.h"

#include <axode/control/tracking_task.h>
#include <axode/spatial/pose.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <nanobind/nanobind.h>

#include <cstdint>

namespace axode::python {
namespace {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;

void AddTrackingTask(nb::module_& m) {
  nb::class_<AnyTrackingTask>(m, "TrackingTask",
                              R"(Something that has to follow a reference.

This can be a point, the pose of a hand, the center of mass or all joints. It can consist of several
parts, one below the other. The task moves with the velocity ``jacobian @ v`` and its reference with
``reference_velocity``. The error is zero if both coincide.

Functions such as ``track_pose`` add their rows to a task. It has to be cleared in every cycle::

    task = axode.TrackingTask(5, nv, order=1)  # has room for five rows
    # In every cycle
    task.clear()
    axode.track_point(hand, path(overdot.time(t, order=2)), task)
    axode.track_direction(hand, [0, 0, 1], overdot.constant(down), task)

The desired motion has to know one time derivative more than the task, or it is marked as
``overdot.constant``. The control laws compute the acceleration of the reference, so a law of the
order ``k`` needs a task of the order ``k + 1``.)")
      .def(
          "__init__",
          [](AnyTrackingTask* self, std::uint32_t max_rows, std::uint32_t nv, int order) {
            new (self) AnyTrackingTask(order, max_rows, nv);
          },
          "max_rows"_a, "nv"_a, nb::kw_only(), "order"_a,
          "A task without rows. It has room for ``max_rows`` of them, and ``nv`` is the number of "
          "velocities of the system.")
      .def_prop_ro("order", &AnyTrackingTask::order, "Number of known time derivatives.")
      .def(
          "clear",
          [](AnyTrackingTask& self) { self.Visit([](auto& task, auto) { task.Clear(); }); },
          "Removes all rows.")
      .def(
          "append",
          [](AnyTrackingTask& self, const AnyArray& any_error, const AnyArray& any_jacobian,
             const AnyArray& any_reference_velocity) {
            self.Visit([&](auto& task, auto k) {
              const auto error = FromPython<VectorXd, k>(any_error, "error");
              const auto jacobian = FromPython<MatrixXd, k>(any_jacobian, "jacobian");
              const auto reference_velocity =
                  FromPython<VectorXd, k>(any_reference_velocity, "reference_velocity");
              if (jacobian.rows() != error.size() || jacobian.cols() != task.nv() ||
                  reference_velocity.size() != error.size()) {
                throw nb::value_error(
                    "error and reference_velocity need one entry per row, and the jacobian one "
                    "column per velocity");
              }
              auto rows = task.Append(error.size());
              rows.error = error;
              rows.jacobian = jacobian;
              rows.reference_velocity = reference_velocity;
            });
          },
          "error"_a, "jacobian"_a, "reference_velocity"_a,
          "Adds rows. Raises ``ValueError`` if there is no room for them.\n\n"
          "All of them should have the same unit, so that ``TaskDynamics`` can compare them. Six "
          "rows are an exception: they are those of a position and of an orientation.")
      .def_prop_ro(
          "rows",
          [](const AnyTrackingTask& self) {
            return self.Visit([](const auto& x, auto) { return x.rows(); });
          },
          "Number of rows since the last ``clear``.")
      .def_prop_ro(
          "nv",
          [](const AnyTrackingTask& self) {
            return self.Visit([](const auto& x, auto) { return x.nv(); });
          },
          "Number of velocities of the system.")
      .def_prop_ro("error",
                   [](const AnyTrackingTask& self) {
                     return self.Visit([](const auto& x, auto) { return ReadOnly(x.error()); });
                   })
      .def_prop_ro("jacobian",
                   [](const AnyTrackingTask& self) {
                     return self.Visit([](const auto& x, auto) { return ReadOnly(x.jacobian()); });
                   })
      .def_prop_ro("reference_velocity", [](const AnyTrackingTask& self) {
        return self.Visit([](const auto& x, auto) { return ReadOnly(x.reference_velocity()); });
      });
}

/// Calls `f(frame, task, order)` for a frame that knows enough time derivatives for the task.
template <typename F>
void VisitFrameAndTask(const AnyMovingFrame& any_frame, AnyTrackingTask& any_task, const F& f) {
  any_task.Visit([&](auto& task, auto k) {
    VisitKnowing<k>(any_frame, "frame", [&](const auto& frame) { f(frame, task, k); });
  });
}

void AddTrackingFunctions(nb::module_& m) {
  m.def(
      "track_coordinates",
      [](const AnyArray& x, const AnyArray& jacobian, const AnyArray& desired,
         AnyTrackingTask& any_task) {
        any_task.Visit([&](auto& task, auto k) {
          TrackCoordinates(FromPython<VectorXd, k>(x, "x"),
                           FromPython<MatrixXd, k>(jacobian, "jacobian"),
                           FromPython<VectorXd, k + 1>(desired, "desired"), task);
        });
      },
      "x"_a, "jacobian"_a, "desired"_a, "task"_a,
      "Adds the tracking of any coordinates ``x`` with the velocity ``jacobian @ v``.\n\n"
      "This is also the way to track only a part of something, for example the horizontal position "
      "of a foot::\n\n"
      "    axode.track_coordinates(foot.pose[:2, 3], foot.jacobian[:2], goal, task)\n\n"
      "The coordinates should have the same unit. Add others with another call.\n\n"
      "Do not select a part of an orientation. It would no longer be the gradient of an energy, "
      "and the frame can move away from its goal if the error is large. Use ``track_direction`` if "
      "the rotation about one axis does not matter.");
  m.def(
      "track_point",
      [](const AnyMovingFrame& any_frame, const AnyArray& desired_position,
         AnyTrackingTask& any_task) {
        VisitFrameAndTask(any_frame, any_task, [&](const auto& frame, auto& task, auto k) {
          TrackPoint(frame, FromPython<Vector3d, k + 1>(desired_position, "desired_position"),
                     task);
        });
      },
      "frame"_a, "desired_position"_a, "task"_a,
      "Adds the tracking of the origin of a frame, along the axes of its frame of reference.");
  m.def(
      "track_pose",
      [](const AnyMovingFrame& any_frame, const AnyArray& desired_pose, AnyTrackingTask& any_task) {
        if (!desired_pose.has_derivatives()) {
          throw nb::type_error(
              "a plain pose does not tell how it moves: use overdot.constant(pose) if it does not, "
              "or axode.pose_from_velocity(pose, overdot.with_derivatives(velocity, "
              "acceleration))");
        }
        VisitFrameAndTask(any_frame, any_task, [&](const auto& frame, auto& task, auto k) {
          TrackPose(frame, PoseFromPython<k + 1>(desired_pose, "desired_pose"), task);
        });
      },
      "frame"_a, "desired_pose"_a, "task"_a,
      R"(Adds the tracking of the pose of a frame. The desired one is given with respect to the same
frame of reference.

The error is the ``pose_error`` of the pose as seen from the desired one, and the velocity of the
task is the ``body_twist`` of the frame. Both are given along the axes of the frame itself, and so
are the rows of the stiffness and of the damping.

The stiffness should be the same for all directions of the position and for all axes of the
rotation. Otherwise, the frame can move away from its goal if the error is large:

- If the stiffness of the position depends on the direction, prefer ``track_point`` and
  ``track_orientation``.
- If the rotation about one axis does not matter, use ``track_direction``.)");
  m.def(
      "track_orientation",
      [](const AnyMovingFrame& any_frame, const AnyArray& desired_rotation,
         AnyTrackingTask& any_task) {
        VisitFrameAndTask(any_frame, any_task, [&](const auto& frame, auto& task, auto k) {
          TrackOrientation(frame, FromPython<Matrix3d, k + 1>(desired_rotation, "desired_rotation"),
                           task);
        });
      },
      "frame"_a, "desired_rotation"_a, "task"_a,
      "Adds the tracking of the orientation of a frame, given by a rotation matrix. These are the "
      "last three rows of ``track_pose``, along the axes of the frame itself.");
  m.def(
      "track_direction",
      [](const AnyMovingFrame& any_frame, const Vector3d& axis, const AnyArray& desired_direction,
         AnyTrackingTask& any_task) {
        VisitFrameAndTask(any_frame, any_task, [&](const auto& frame, auto& task, auto k) {
          TrackDirection(frame, axis,
                         FromPython<Vector3d, k + 1>(desired_direction, "desired_direction"), task);
        });
      },
      "frame"_a, "axis"_a, "desired_direction"_a, "task"_a,
      R"(Adds the tracking of a direction: the frame turns until its ``axis`` points in the desired
direction, and remains free to rotate about it.

This is all that a screwdriver needs, for example, or a hand that carries a glass of water. The axis
is given along the axes of the frame itself, and the desired direction along those of the frame of
reference. Both can have any length except zero. There are two rows.)");
  m.def(
      "track_joints",
      [](const AnyArray& error, const AnyArray& reference_velocity, AnyTrackingTask& any_task) {
        any_task.Visit([&](auto& task, auto k) {
          TrackJoints(FromPython<VectorXd, k>(error, "error"),
                      FromPython<VectorXd, k>(reference_velocity, "reference_velocity"), task);
        });
      },
      "error"_a, "reference_velocity"_a, "task"_a,
      "Adds the tracking of the configuration of all joints, one row per joint velocity.\n\n"
      "For ordinary joints with the coordinates ``q``, the arguments are ``q - q_desired`` and the "
      "rate of change of ``q_desired``. The Jacobian is the identity, for which "
      "``TaskDynamics.update(equation)`` can be used.");
  m.def(
      "change_velocity",
      [](const AnyTrackingTask& any_task, const AnyArray& any_transformation,
         AnyTrackingTask& any_result) {
        any_result.Visit([&](auto& result, auto k) {
          const auto transformation = FromPython<MatrixXd, k>(any_transformation, "transformation");
          VisitKnowing<k>(any_task, "task",
                          [&](const auto& task) { ChangeVelocity(task, transformation, result); });
        });
      },
      "task"_a, "transformation"_a, "result"_a,
      "Adds the rows of a task to another one in terms of another velocity ``w`` of the system, "
      "where ``v = T w``. This belongs to ``VelocityChange`` for equations of motion.");
}

}  // namespace

void AddTasks(nb::module_& m) {
  AddTrackingTask(m);
  AddTrackingFunctions(m);
}

}  // namespace axode::python

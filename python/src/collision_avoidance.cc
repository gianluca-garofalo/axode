#include "python/src/arguments.h"
#include "python/src/module.h"
#include "python/src/types.h"

#include <axode/control/capsule.h>
#include <axode/control/collision_avoidance.h>

#include <Eigen/Core>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace axode::python {
namespace {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using Eigen::Vector3d;
using Eigen::VectorXd;

using AnyBodyDistance = AnyOrder<BodyDistance, kMaxMotionOrder>;

/// Points as Python writes them, one after the other, so that each of them is a row.
using Points = Eigen::Matrix<double, Eigen::Dynamic, 3>;

void AddCapsule(nb::module_& m) {
  nb::class_<Capsule>(
      m, "Capsule",
      "All points whose distance to the line segment from ``a`` to ``b`` is at most "
      "``radius``.\n\n"
      "This is a sphere if both points are the same.")
      .def(
          "__init__",
          [](Capsule* self, const Vector3d& a, const Vector3d& b, double radius) {
            new (self) Capsule{a, b, radius};
          },
          "a"_a, "b"_a, "radius"_a)
      .def("__repr__",
           [](const Capsule& self) {
             const auto text = [](const auto& x) {
               return nb::cast<std::string>(nb::repr(ToPython(x).attr("tolist")()));
             };
             return "Capsule(" + text(self.a) + ", " + text(self.b) + ", " +
                    nb::cast<std::string>(nb::repr(nb::float_(self.radius))) + ")";
           })
      .def_prop_ro("a", [](const Capsule& self) { return ReadOnly(self.a); })
      .def_prop_ro("b", [](const Capsule& self) { return ReadOnly(self.b); })
      .def_ro("radius", &Capsule::radius);
  m.def(
      "enclose_in_capsule",
      [](const Points& points) {
        std::vector<Vector3d> list;
        list.reserve(static_cast<std::size_t>(points.rows()));
        for (const auto& point : points.rowwise()) list.emplace_back(point.transpose());
        return EncloseInCapsule(list);
      },
      "points"_a,
      "A capsule that contains all given points, one per row, such as the vertices of a mesh.\n\n"
      "Its axis has one of the three principal directions of the points, the one that leads to the "
      "smallest volume, and it is not longer than necessary.");
}

void AddBodyDistance(nb::module_& m) {
  nb::class_<AnyBodyDistance>(
      m, "BodyDistance",
      R"(Distance ``d`` between two bodies, and how it changes with the velocity
``v`` of the system: ``dd = jacobian @ v + obstacle_rate``.

``compute_distance`` provides it for capsules. For other shapes, create it with the results of
another package. If ``p`` and ``q`` are the closest points of the first and the second body, the unit
vector ``n = (p - q) / d`` has the right sign, also if the bodies overlap. The first body, whose
frame has the origin ``x`` and the Jacobian ``J``, contributes
``np.concatenate([n, np.cross(p - x, n)]) @ J`` to the Jacobian. The second one contributes with the
opposite sign, and with ``q`` instead of ``p``.)")
      .def(
          "__init__",
          [](AnyBodyDistance* self, const AnyArray& distance, const AnyArray& jacobian,
             const AnyArray& obstacle_rate, const Vector3d& point_a, const Vector3d& point_b) {
            const int order =
                std::min({OrderOf(distance), OrderOf(jacobian), OrderOf(obstacle_rate)});
            WithOrder<kMaxMotionOrder>(std::min(order, kMaxMotionOrder), [&](auto k) {
              const VectorWith<k> row = FromPython<VectorXd, k>(jacobian, "jacobian");
              BodyDistance<k> result(row.size());
              result.distance = FromPython<double, k>(distance, "distance");
              result.jacobian = row.transpose();
              result.obstacle_rate = FromPython<double, k>(obstacle_rate, "obstacle_rate");
              result.point_a = point_a;
              result.point_b = point_b;
              new (self) AnyBodyDistance(result);
            });
          },
          "distance"_a, "jacobian"_a, "obstacle_rate"_a = 0.0, nb::kw_only(),
          "point_a"_a = nb::make_tuple(0.0, 0.0, 0.0), "point_b"_a = nb::make_tuple(0.0, 0.0, 0.0),
          R"(It knows as many time derivatives as all of its arguments.

Args:
    distance: Between the surfaces. It is negative if the bodies overlap.
    jacobian: One entry per velocity of the system.
    obstacle_rate: The part of the rate that the system cannot influence.
    point_a: The closest point on the first surface, along the axes of the frame of reference.
    point_b: The one on the second surface.)")
      .def_prop_ro("order", &AnyBodyDistance::order, "Number of known time derivatives.")
      .def_prop_ro(
          "distance",
          [](const AnyBodyDistance& self) {
            return self.Visit([](const auto& x, auto) { return NumberResult(x.distance); });
          },
          "Between the surfaces. It is negative if the bodies overlap.")
      .def_prop_ro(
          "jacobian",
          [](const AnyBodyDistance& self) {
            return self.Visit([]<int k>(const BodyDistance<k>& x, auto /*order*/) {
              return ReadOnly(VectorWith<k>(x.jacobian.transpose()));
            });
          },
          "One entry per velocity of the system.")
      .def_prop_ro(
          "obstacle_rate",
          [](const AnyBodyDistance& self) {
            return self.Visit([](const auto& x, auto) { return NumberResult(x.obstacle_rate); });
          },
          "The part of the rate that the system cannot influence.")
      .def_prop_ro(
          "point_a",
          [](const AnyBodyDistance& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.point_a); });
          },
          "The closest point on the first surface, along the axes of the frame of reference.")
      .def_prop_ro(
          "point_b",
          [](const AnyBodyDistance& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.point_b); });
          },
          "The closest point on the second surface.");
}

void AddDistances(nb::module_& m) {
  m.def(
      "compute_distance",
      [](const AnyMovingFrame& frame_a, const Capsule& capsule_a, const AnyMovingFrame& frame_b,
         const Capsule& capsule_b) {
        return WithOrder<kMaxMotionOrder>(std::min(frame_a.order(), frame_b.order()), [&](auto k) {
          std::optional<AnyBodyDistance> distance;
          VisitTruncated<k>(frame_a, "frame_a", [&](const auto& a) {
            VisitTruncated<k>(frame_b, "frame_b", [&](const auto& b) {
              BodyDistance<k> result(a.jacobian.cols());
              ComputeDistance(a, capsule_a, b, capsule_b, result);
              distance.emplace(result);
            });
          });
          return *distance;
        });
      },
      "frame_a"_a, "capsule_a"_a, "frame_b"_a, "capsule_b"_a,
      R"(The distance between two capsules that are fixed to frames of the same system. Both frames
need the same frame of reference::

    constraints = axode.LinearConstraints(2, nv)
    # In every cycle
    constraints.clear()
    distance = axode.compute_distance(hand, hand_shape, head, head_shape)
    axode.avoid_collision(distance, 0.02, 10.0, constraints)
    table = overdot.constant(table_pose)
    distance = axode.compute_distance(hand, hand_shape, table, table_shape)
    axode.avoid_collision(distance, 0.02, 10.0, constraints)

The result knows as many time derivatives as both frames. The closest points slide along the bodies,
and the derivatives take this into account. They jump when a closest point reaches the end of an
axis, and they are large while two axes are almost parallel, because the closest points then move
fast.

If two long capsules can become parallel, avoid their collision with more than one constraint.
Otherwise, only the end that is closest at the moment is held, and the other one sinks. In the next
cycle, they change their roles, so that both ends pass the margin step by step. Add one constraint
for each end of both capsules, where an end is a ball: ``axode.Capsule(rod.b, rod.b, rod.radius)``.)");
  m.def(
      "compute_distance",
      [](const AnyMovingFrame& any_frame, const Capsule& capsule, const AnyArray& obstacle_pose,
         const Capsule& obstacle) {
        if (!obstacle_pose.has_derivatives()) overdot::python::ThrowPlainArray("obstacle_pose");
        const int obstacle_order = OrderOf(obstacle_pose);
        RequireOrder(obstacle_order, 1, "obstacle_pose");
        return WithOrder<kMaxMotionOrder>(
            std::min(any_frame.order(), obstacle_order - 1), [&](auto k) {
              const PoseWith<k + 1> pose = PoseFromPython<k + 1>(obstacle_pose, "obstacle_pose");
              std::optional<AnyBodyDistance> distance;
              VisitTruncated<k>(any_frame, "frame", [&](const auto& frame) {
                BodyDistance<k> result(frame.jacobian.cols());
                ComputeDistance(frame, capsule, pose, obstacle, result);
                distance.emplace(result);
              });
              return *distance;
            });
      },
      "frame"_a, "capsule"_a, "obstacle_pose"_a, "obstacle"_a,
      "The distance between a capsule that is fixed to a frame of the system and one that moves on "
      "its own.\n\n"
      "Its pose has to know one time derivative more than the result, or to be marked as "
      "``overdot.constant`` if the obstacle is at rest.");
  m.def(
      "avoid_collision",
      [](const AnyBodyDistance& any_distance, double margin, double rate,
         AnyLinearConstraints& any_constraints) {
        any_constraints.Visit([&](auto& constraints, auto k) {
          VisitKnowing<k>(any_distance, "distance", [&](const auto& distance) {
            AvoidCollision(distance, margin, rate, constraints);
          });
        });
      },
      "distance"_a, "margin"_a, "rate"_a, "constraints"_a,
      R"(Adds a constraint that keeps a distance above a margin:

    ``jacobian @ v + obstacle_rate >= -rate * (distance - margin)``

The distance approaches the margin at most exponentially with this rate. In a control loop, this needs
a time step of at most ``1 / rate``. A distance that is smaller than the margin grows back to it.

If an obstacle comes so fast that the limits of the joints leave no such velocity, a solver fails. To
violate the margin as little as possible instead, add the row with one more variable that is
expensive::

    axode.avoid_collision(distance, 0.02, 10.0, alone)  # the variables are v
    matrix = np.hstack([alone.matrix, [[1.0]]])  # the variables are [v, s]
    axode.add_lower_bound(matrix, alone.lower, constraints)
    cost.add_deviation([0.0], 1e4, nv))");
}

}  // namespace

void AddCollisionAvoidance(nb::module_& m) {
  AddCapsule(m);
  AddBodyDistance(m);
  AddDistances(m);
}

}  // namespace axode::python

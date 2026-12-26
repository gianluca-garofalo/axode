#include "python/src/module.h"

#include <axode/robot/joint.h>
#include <axode/urdf/urdf.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/string_view.h>

#include <filesystem>
#include <string_view>

namespace axode::python {
namespace {

namespace nb = nanobind;
using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

UrdfOptions MakeOptions(const Joint& root_joint, bool merge_fixed_joints,
                        bool require_physical_inertias, bool ignore_mimic) {
  return {.root_joint = root_joint,
          .merge_fixed_joints = merge_fixed_joints,
          .require_physical_inertias = require_physical_inertias,
          .ignore_mimic = ignore_mimic};
}

}  // namespace

void AddUrdf(nb::module_& m) {
  const UrdfOptions defaults;
  m.def(
      "load_urdf",
      [](const std::filesystem::path& file, const Joint& root_joint, bool merge_fixed_joints,
         bool require_physical_inertias, bool ignore_mimic) {
        return LoadUrdf(file, MakeOptions(root_joint, merge_fixed_joints, require_physical_inertias,
                                          ignore_mimic));
      },
      "file"_a, nb::kw_only(), "root_joint"_a = defaults.root_joint,
      "merge_fixed_joints"_a = defaults.merge_fixed_joints,
      "require_physical_inertias"_a = defaults.require_physical_inertias,
      "ignore_mimic"_a = defaults.ignore_mimic,
      R"(The robot that is described by a file in the Unified Robot Description Format.

The model contains all links with their inertias, all joints with their limits, and the names of
both. The joint between the world and the root link gets the name ``root_joint``. Shapes,
materials, transmissions, and the damping and friction of joints are ignored. Instructions for the
program xacro are an error: it has to process the file first.

Other programs may number the joints differently, so use their names to exchange configurations.
Limits that are zero count, although many files from CAD programs contain ``effort="0"`` only
because nobody has chosen this limit.

Args:
    file: The path of the file.
    root_joint: The joint between the world and the root link, for example ``Joint.free()`` for a
        robot that can move around.
    merge_fixed_joints: Whether links that are fixed to each other become a single body, see
        ``merge_fixed_joints``. The names of all links stay available as frames.
    require_physical_inertias: Whether to raise ``ModelError`` if no real body can have the inertia
        of a link. Files from CAD programs often contain such inertias.
    ignore_mimic: Whether to ignore the element ``<mimic>``, so that a joint moves independently of
        the one that it should follow. The robot then has more degrees of freedom.

Raises:
    ModelError: The file cannot be read, or it does not describe a robot. The message contains the
        number of the line with the mistake.)");
  m.def(
      "parse_urdf",
      [](std::string_view xml, const Joint& root_joint, bool merge_fixed_joints,
         bool require_physical_inertias, bool ignore_mimic) {
        return ParseUrdf(xml, MakeOptions(root_joint, merge_fixed_joints, require_physical_inertias,
                                          ignore_mimic));
      },
      "xml"_a, nb::kw_only(), "root_joint"_a = defaults.root_joint,
      "merge_fixed_joints"_a = defaults.merge_fixed_joints,
      "require_physical_inertias"_a = defaults.require_physical_inertias,
      "ignore_mimic"_a = defaults.ignore_mimic,
      "The same as ``load_urdf`` for a text instead of a file.");
}

}  // namespace axode::python

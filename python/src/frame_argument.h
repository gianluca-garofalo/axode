/// @file
/// Frames of a robot as arguments of functions for Python.
#ifndef AXODE_PYTHON_SRC_FRAME_ARGUMENT_H_
#define AXODE_PYTHON_SRC_FRAME_ARGUMENT_H_

#include <axode/robot/robot_model.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace axode::python {

/// A frame, a body whose own frame is meant, or the name of a frame.
class FrameArgument {
 public:
  using Variant = std::variant<Frame, BodyId, std::string>;

  FrameArgument() : frame_(BodyId::kWorld) {}
  explicit FrameArgument(Variant frame) : frame_(std::move(frame)) {}

  /// The frame in a model, which knows the names. Whether a frame belongs to the model is checked
  /// by the functions that use it.
  [[nodiscard]] Frame In(const RobotModel& model) const {
    return std::visit(
        [&](const auto& frame) -> Frame {
          if constexpr (std::is_same_v<std::decay_t<decltype(frame)>, std::string>) {
            return model.FindFrame(frame);
          } else {
            return frame;
          }
        },
        frame_);
  }

 private:
  Variant frame_;
};

}  // namespace axode::python

// The names below are those of nanobind
namespace nanobind::detail {

template <>
struct type_caster<axode::python::FrameArgument> {
  NB_TYPE_CASTER(axode::python::FrameArgument, const_name("Frame | BodyId | str"))

  bool from_python(handle src, std::uint32_t /*flags*/, cleanup_list* /*cleanup*/) {
    using axode::python::FrameArgument;
    if (isinstance<axode::Frame>(src)) {
      value = FrameArgument(*inst_ptr<axode::Frame>(src));
    } else if (isinstance<axode::BodyId>(src)) {
      value = FrameArgument(*inst_ptr<axode::BodyId>(src));
    } else if (PyUnicode_Check(src.ptr())) {
      value = FrameArgument(cast<std::string>(src));
    } else {
      return false;
    }
    return true;
  }
};

}  // namespace nanobind::detail

#endif  // AXODE_PYTHON_SRC_FRAME_ARGUMENT_H_

/// @file
/// A window that shows a simulation with MuJoCo. It needs the library GLFW.
#ifndef SUPPORT_VIEWER_H_
#define SUPPORT_VIEWER_H_

#include <Eigen/Core>
#ifdef HAS_GLFW
#define GLFW_INCLUDE_NONE  // the headers of OpenGL are not needed
#include <GLFW/glfw3.h>
#endif
#include <mujoco/mujoco.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace support {

/// Whether the program was started with the argument `--show`.
inline bool WantsWindow(int argc, char** argv) {
  const bool is_wanted = std::find(argv, argv + argc, std::string_view("--show")) != argv + argc;
#ifndef HAS_GLFW
  if (is_wanted) std::puts("There is no window, because GLFW was not found during the build.");
  return false;
#endif
  return is_wanted;
}

#ifdef HAS_GLFW

/// Shows the simulation as fast as in reality if the program was started with `--show`. Otherwise,
/// it does nothing, and the simulation is as fast as the computer.
///
/// Arrows stand for the forces at the contacts and for the ones that push the robot, and green
/// balls for the goals. The left mouse button turns the view, and the right one changes the
/// distance.
class Viewer {
 public:
  Viewer(int argc, char** argv, const mjModel& model) : model_(model) {
    if (!WantsWindow(argc, argv)) return;
    if (glfwInit() == GLFW_FALSE) throw std::runtime_error("GLFW does not work here");
    window_ = glfwCreateWindow(1280, 720, "Axode and MuJoCo", nullptr, nullptr);
    if (window_ == nullptr) throw std::runtime_error("GLFW cannot open a window");
    glfwMakeContextCurrent(window_);
    mjv_defaultOption(&option_);
    option_.flags[mjVIS_CONTACTFORCE] = option_.flags[mjVIS_PERTFORCE] = 1;
    mjv_defaultCamera(&camera_);
    camera_.azimuth = 140.0;  // in degrees, like the elevation
    camera_.elevation = -15.0;
    camera_.distance = 2.3;  // in m, like the point that the camera looks at
    camera_.lookat[2] = 0.6;
    mjv_defaultScene(&scene_);
    mjv_makeScene(&model_, &scene_, 1000);
    mjr_defaultContext(&context_);
    mjr_makeContext(&model_, &context_, mjFONTSCALE_100);
  }
  Viewer(const Viewer&) = delete;
  Viewer(Viewer&&) = delete;
  Viewer& operator=(const Viewer&) = delete;
  Viewer& operator=(Viewer&&) = delete;
  ~Viewer() { Close(); }

  /// To be called after every step of the simulation.
  void Show(mjData& data, const std::vector<Eigen::Vector3d>& goals) {
    constexpr double kFramesPerSecond = 60.0;
    if (window_ == nullptr || data.time * kFramesPerSecond < num_frames_) return;
    if (num_frames_++ == 0) start_ = std::chrono::steady_clock::now();

    TurnCamera();
    mjv_updateScene(&model_, &data, &option_, nullptr, &camera_, mjCAT_ALL, &scene_);
    for (const Eigen::Vector3d& goal : goals) {
      const Eigen::Vector3d size = Eigen::Vector3d::Constant(0.02);  // in m
      const Eigen::Vector4f color(0.1F, 0.7F, 0.3F, 1.0F);
      mjv_initGeom(&scene_.geoms[scene_.ngeom++], mjGEOM_SPHERE, size.data(), goal.data(), nullptr,
                   color.data());
    }
    mjrRect area = {0, 0, 0, 0};
    glfwGetFramebufferSize(window_, &area.width, &area.height);
    mjr_render(area, &scene_, &context_);
    glfwSwapBuffers(window_);
    glfwPollEvents();
    std::this_thread::sleep_until(start_ + std::chrono::duration<double>(data.time));
    if (glfwWindowShouldClose(window_) == GLFW_TRUE) Close();
  }

 private:
  void TurnCamera() {
    double x = 0.0;
    double y = 0.0;
    int width = 0;
    int height = 0;
    glfwGetCursorPos(window_, &x, &y);
    glfwGetWindowSize(window_, &width, &height);
    const double dx = (x - mouse_x_) / height;
    const double dy = (y - mouse_y_) / height;
    if (glfwGetMouseButton(window_, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
      mjv_moveCamera(&model_, mjMOUSE_ROTATE_V, dx, dy, &camera_);
    } else if (glfwGetMouseButton(window_, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
      mjv_moveCamera(&model_, mjMOUSE_ZOOM, dx, dy, &camera_);
    }
    mouse_x_ = x;
    mouse_y_ = y;
  }

  void Close() {
    if (window_ == nullptr) return;
    mjr_freeContext(&context_);
    mjv_freeScene(&scene_);
    glfwTerminate();
    window_ = nullptr;
  }

  const mjModel& model_;
  GLFWwindow* window_ = nullptr;  // null if there is none
  mjvOption option_ = {};
  mjvCamera camera_ = {};
  mjvScene scene_ = {};
  mjrContext context_ = {};
  std::chrono::steady_clock::time_point start_;
  int num_frames_ = 0;
  double mouse_x_ = 0.0;
  double mouse_y_ = 0.0;
};

#else

class Viewer {
 public:
  Viewer(int argc, char** argv, const mjModel& /*model*/) { WantsWindow(argc, argv); }
  void Show(mjData& /*data*/, const std::vector<Eigen::Vector3d>& /*goals*/) {}
};

#endif

}  // namespace support

#endif  // SUPPORT_VIEWER_H_

# Small programs that show how the library is used. Each of them checks its result, so they are tests
# as well. Some of them need other software and are left out if it is not found.
#
# This folder is a project of its own as well, which uses the library after the installation:
#
#   cmake -S examples -B build/examples -DCMAKE_PREFIX_PATH=<folder of the installation>
cmake_minimum_required(VERSION 3.24)
project(axode_examples LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
  find_package(axode REQUIRED COMPONENTS robot control OPTIONAL_COMPONENTS urdf)
  enable_testing()
endif()

# Knotwise provides the motions of some examples. It is downloaded if it is not installed. To use a
# folder on this computer instead, set FETCHCONTENT_SOURCE_DIR_KNOTWISE.
if(NOT TARGET knotwise::knotwise)
  include(FetchContent)
  FetchContent_Declare(
    knotwise
    GIT_REPOSITORY https://github.com/gianluca-garofalo/knotwise.git
    GIT_TAG v0.4.0
    FIND_PACKAGE_ARGS 0.4.0 CONFIG GLOBAL)
  FetchContent_MakeAvailable(knotwise)
endif()

find_package(daqp QUIET)
find_package(glfw3 QUIET)  # only for the option --show of the programs with MuJoCo
find_package(mujoco 3.17 QUIET)  # some functions had other arguments before
find_package(ruckig QUIET)

# add_example(<name> <target>...): builds a program with these libraries if all of them were found
function(add_example name)
  foreach(target IN LISTS ARGN)
    if(NOT TARGET ${target})
      message(STATUS "The example ${name} is left out, because ${target} was not found")
      return()
    endif()
  endforeach()
  add_executable(example_${name} ${name}.cc)
  set_target_properties(example_${name} PROPERTIES CXX_EXTENSIONS OFF)
  target_compile_definitions(
    example_${name} PRIVATE "ROBOTS=\"${CMAKE_CURRENT_SOURCE_DIR}/robots\"")
  target_link_libraries(example_${name} PRIVATE ${ARGN} $<TARGET_NAME_IF_EXISTS:axode_warnings>)
  if(TARGET glfw AND mujoco::mujoco IN_LIST ARGN)
    target_compile_definitions(example_${name} PRIVATE HAS_GLFW)
    target_link_libraries(example_${name} PRIVATE glfw)
  endif()
  add_test(NAME Examples.${name} COMMAND example_${name})
endfunction()

add_example(compliant_arm axode::control axode::urdf mujoco::mujoco)
add_example(elastic_joint knotwise::knotwise overdot::overdot)
add_example(online_trajectory axode::control axode::urdf ruckig::ruckig)
add_example(robot_arm axode::robot axode::control)
add_example(two_link_arm knotwise::knotwise axode::control)
add_example(whole_body_control axode::control axode::urdf mujoco::mujoco daqp)

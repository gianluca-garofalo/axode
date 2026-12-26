cmake_minimum_required(VERSION 3.24)
project(
  axode
  VERSION 0.4.0
  DESCRIPTION "Kinematics, dynamics and control of robots"
  LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  option(BUILD_TESTING "Build the tests and the examples" OFF)
endif()
option(AXODE_BUILD_URDF "Build axode::urdf, which needs the package tinyxml2" ON)
option(AXODE_INSTALL "Install the library" ${PROJECT_IS_TOP_LEVEL})
option(AXODE_PYTHON "Build the package for Python" OFF)

if(NOT TARGET Eigen3::Eigen)
  find_package(Eigen3 REQUIRED NO_MODULE)  # a request for a version would exclude Eigen 3.4 or 5
endif()
if(Eigen3_VERSION AND Eigen3_VERSION VERSION_LESS 3.4)
  message(FATAL_ERROR "Eigen 3.4 or newer is needed, but this is ${Eigen3_VERSION}: ${Eigen3_DIR}")
endif()

# Overdot is downloaded if it is not installed. To use a folder on this computer instead, set
# FETCHCONTENT_SOURCE_DIR_OVERDOT.
set(AXODE_OVERDOT_VERSION 0.4.0)  # or a newer one with the same first two numbers
if(NOT TARGET overdot::overdot)
  if(NOT AXODE_PYTHON)  # the package for Python needs the source code of Overdot
    set(find_installed FIND_PACKAGE_ARGS ${AXODE_OVERDOT_VERSION} CONFIG GLOBAL)
  endif()
  include(FetchContent)
  FetchContent_Declare(
    overdot
    GIT_REPOSITORY https://github.com/gianluca-garofalo/overdot.git
    GIT_TAG v${AXODE_OVERDOT_VERSION}
    ${find_installed})
  set(OVERDOT_PYTHON ${AXODE_PYTHON})
  set(OVERDOT_INSTALL ${AXODE_INSTALL})  # if it was downloaded, whoever uses Axode needs it as well
  FetchContent_MakeAvailable(overdot)
endif()
# A project that contains Axode can have found, added or declared another version before
get_target_property(dir overdot::overdot SOURCE_DIR)
get_directory_property(version DIRECTORY "${dir}" DEFINITION overdot_VERSION)
if(version AND version VERSION_LESS AXODE_OVERDOT_VERSION)
  message(FATAL_ERROR "Axode needs Overdot ${AXODE_OVERDOT_VERSION}, but the project already has "
                      "${version}, see ${dir}")
endif()

include(cmake/library.cmake)
include(cmake/tests.cmake)
add_subdirectory(spatial)
add_subdirectory(mechanics)
add_subdirectory(robot)
if(AXODE_BUILD_URDF)
  add_subdirectory(urdf)
endif()
add_subdirectory(control)

if(AXODE_INSTALL)
  axode_install_package()
  if(PROJECT_IS_TOP_LEVEL)
    include(cmake/debian_package.cmake)
  endif()
endif()
if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
  add_subdirectory(examples)
  add_subdirectory(tests)
endif()
if(AXODE_PYTHON)
  add_subdirectory(python)
endif()

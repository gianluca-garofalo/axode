# Import of robot models from URDF files
if(NOT TARGET tinyxml2::tinyxml2)
  find_package(tinyxml2 QUIET GLOBAL)
endif()
if(NOT TARGET tinyxml2::tinyxml2)
  message(FATAL_ERROR "axode::urdf needs the package tinyxml2, which was not found. Install it, or "
                      "leave this part out with -DAXODE_BUILD_URDF=OFF.")
endif()
axode_add_library(
  urdf
  HEADERS
  urdf.h
  SOURCES
  read_file.cc
  urdf.cc
  NEEDS
  axode::robot
  USES
  tinyxml2::tinyxml2)
axode_add_tests(urdf urdf_test.cc)

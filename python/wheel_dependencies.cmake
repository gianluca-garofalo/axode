# Eigen and TinyXML-2 for the wheels, so that making one takes nothing but a compiler. pyproject.toml
# tells CMake to include this file at the end of project().
include(FetchContent)
# The folder after SOURCE_SUBDIR does not exist, so that nothing of them becomes a part of the build
FetchContent_Declare(
  eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
  SOURCE_SUBDIR only-download)
FetchContent_Declare(
  tinyxml2
  URL https://github.com/leethomason/tinyxml2/archive/refs/tags/11.0.0.tar.gz
  URL_HASH SHA256=5556deb5081fb246ee92afae73efd943c889cef0cafea92b0b82422d6a18f289
  SOURCE_SUBDIR only-download)
FetchContent_MakeAvailable(eigen tinyxml2)

add_library(Eigen3::Eigen INTERFACE IMPORTED GLOBAL)
target_include_directories(Eigen3::Eigen INTERFACE "${eigen_SOURCE_DIR}")

# Only the module itself is visible from outside
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

add_library(axode_tinyxml2 STATIC "${tinyxml2_SOURCE_DIR}/tinyxml2.cpp")
add_library(tinyxml2::tinyxml2 ALIAS axode_tinyxml2)
target_include_directories(axode_tinyxml2 SYSTEM PUBLIC "${tinyxml2_SOURCE_DIR}")
set_target_properties(axode_tinyxml2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
# Another name for its namespace, because the program may contain another version of TinyXML-2
target_compile_definitions(axode_tinyxml2 PUBLIC tinyxml2=axode_tinyxml2)

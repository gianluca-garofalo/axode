# The package for Python. It needs a Python with the packages nanobind, nanobind-backend and numpy,
# and with pytest for the tests. After the build, the package is in the folder python/ of the build
# folder, next to the package overdot, which it uses.
cmake_minimum_required(VERSION 3.26)
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module
             OPTIONAL_COMPONENTS Development.SABIModule)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nanobind_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(nanobind 3.1 REQUIRED CONFIG)

set(package_dir "${CMAKE_BINARY_DIR}/python/axode")
set(files __init__.py py.typed)

# With a backend, which is a package of its own, the module works with every version of Python
nanobind_add_module(
  _axode
  BACKEND_MODULE nanobind_backend
  NOMINSIZE
  NB_SUPPRESS_WARNINGS
  src/collision_avoidance.cc
  src/configurations.cc
  src/constraints.cc
  src/control_laws.cc
  src/dynamics.cc
  src/elastic_joints.cc
  src/energies.cc
  src/kinematics.cc
  src/mechanics.cc
  src/models.cc
  src/module.cc
  src/spatial.cc
  src/steered_wheels.cc
  src/tasks.cc
  src/urdf.cc)
set_target_properties(_axode PROPERTIES CXX_EXTENSIONS OFF LIBRARY_OUTPUT_DIRECTORY
                                                          "$<1:${package_dir}>")
target_compile_definitions(_axode PRIVATE AXODE_VERSION="${PROJECT_VERSION}")
target_include_directories(_axode PRIVATE "${PROJECT_SOURCE_DIR}")  # for headers in "src"
target_link_libraries(_axode PRIVATE axode::control axode::robot axode::urdf overdot::python
                                     axode_warnings)

# The other files are links, so that a change does not need a new build
file(MAKE_DIRECTORY "${package_dir}")
foreach(file IN LISTS files)
  file(CREATE_LINK "${CMAKE_CURRENT_SOURCE_DIR}/package/${file}" "${package_dir}/${file}"
       COPY_ON_ERROR SYMBOLIC)
endforeach()

# The type hints of the module, written by a program that imports it
nanobind_add_stub(
  _axode_stub
  MODULE axode._axode
  OUTPUT "${package_dir}/_axode.pyi"
  PYTHON_PATH "${CMAKE_BINARY_DIR}/python"
  DEPENDS _axode _overdot)

# Only for wheels; an installation of the C++ library leaves this out
install(TARGETS _axode LIBRARY DESTINATION axode COMPONENT axode_python EXCLUDE_FROM_ALL)
list(TRANSFORM files PREPEND package/)
install(FILES ${files} "${package_dir}/_axode.pyi" DESTINATION axode COMPONENT axode_python
        EXCLUDE_FROM_ALL)

if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
  add_test(
    NAME Python
    COMMAND Python::Interpreter -m pytest
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  set_tests_properties(
    Python PROPERTIES ENVIRONMENT_MODIFICATION
                      "PYTHONPATH=path_list_prepend:${CMAKE_BINARY_DIR}/python")
endif()

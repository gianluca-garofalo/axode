# Tests of the whole library. Those of its parts are in the folders of the parts.

# The sources of the library and a program, all compiled without exceptions
if(AXODE_BUILD_URDF AND NOT MSVC)
  add_executable(axode_without_exceptions_test without_exceptions.cc)
  foreach(part IN ITEMS mechanics robot urdf control)
    # The linker takes these sources instead of the library, which can contain exceptions
    target_sources(axode_without_exceptions_test
                   PRIVATE $<TARGET_PROPERTY:axode::${part},SOURCES>)
    target_include_directories(axode_without_exceptions_test
                               PRIVATE $<TARGET_PROPERTY:axode::${part},INCLUDE_DIRECTORIES>)
    target_link_libraries(axode_without_exceptions_test PRIVATE axode::${part})
  endforeach()
  set_target_properties(axode_without_exceptions_test PROPERTIES CXX_EXTENSIONS OFF)
  target_compile_options(axode_without_exceptions_test PRIVATE -fno-exceptions -O0)  # nobody waits
  target_link_libraries(axode_without_exceptions_test PRIVATE GTest::gtest_main axode_warnings)
  axode_limit_memory(axode_without_exceptions_test)
  gtest_discover_tests(axode_without_exceptions_test DISCOVERY_TIMEOUT 60)
endif()

# All headers after the macros of <windows.h>
set(content "#include \"${CMAKE_CURRENT_SOURCE_DIR}/windows_macros.h\"\n")
add_library(axode_windows_macros OBJECT "${CMAKE_CURRENT_BINARY_DIR}/windows_macros.cc")
target_link_libraries(axode_windows_macros PRIVATE axode_warnings)
foreach(part IN ITEMS spatial mechanics robot urdf control)
  if(TARGET axode::${part})
    get_target_property(headers axode::${part} HEADER_SET)
    list(TRANSFORM headers REPLACE ".+" "#include \"\\0\"\n")
    string(APPEND content ${headers})
    target_link_libraries(axode_windows_macros PRIVATE axode::${part})
  endif()
endforeach()
file(CONFIGURE OUTPUT windows_macros.cc CONTENT "${content}" @ONLY)

# A project gets a message if it has found an older version of Overdot before it adds Axode
add_test(NAME OldOverdot
         COMMAND "${CMAKE_COMMAND}" --fresh -S "${CMAKE_CURRENT_SOURCE_DIR}/old_overdot" -B
                 "${CMAKE_CURRENT_BINARY_DIR}/old_overdot" -G "${CMAKE_GENERATOR}"
                 "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}" "-DEigen3_DIR=${Eigen3_DIR}")
set_tests_properties(OldOverdot PROPERTIES PASS_REGULAR_EXPRESSION "Axode needs Overdot")

# The code of README.md and docs/questions.md, with the robots of the examples
if(AXODE_BUILD_URDF)
  set(files contacts_test.cc control_test.cc dynamics_test.cc models_test.cc poses_test.cc
            readme_test.cc)
  list(TRANSFORM files PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/questions/")
  axode_require_listed("questions/*_test.cc" ${files})
  add_executable(axode_questions_test ${files})
  set_target_properties(axode_questions_test PROPERTIES CXX_EXTENSIONS OFF)
  target_include_directories(
    axode_questions_test PRIVATE "${PROJECT_SOURCE_DIR}" # for tests/questions/arm.h
                                 "${PROJECT_SOURCE_DIR}/tests") # and test_support/is_near.h
  target_link_libraries(axode_questions_test PRIVATE axode::urdf axode::control GTest::gtest_main
                                                     axode_warnings)
  axode_limit_memory(axode_questions_test)
  gtest_discover_tests(
    axode_questions_test
    TEST_PREFIX "questions."
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/examples/robots"
    DISCOVERY_TIMEOUT 60)
endif()

if(AXODE_INSTALL)
  # The examples have to compile and run with the installed library
  set(dir "${PROJECT_BINARY_DIR}/installation_test")
  set(options "-DCMAKE_PREFIX_PATH=${dir}/prefix" "-DEigen3_DIR=${Eigen3_DIR}")
  FetchContent_GetProperties(knotwise SOURCE_DIR knotwise_dir)
  if(knotwise_dir)
    list(APPEND options "-DFETCHCONTENT_SOURCE_DIR_KNOTWISE=${knotwise_dir}")
  endif()
  foreach(library IN ITEMS overdot knotwise)
    # If they were downloaded, this is a folder of CMake with files that only work in this build
    if(${library}_DIR AND NOT ${library}_DIR STREQUAL CMAKE_FIND_PACKAGE_REDIRECTS_DIR)
      list(APPEND options "-D${library}_DIR=${${library}_DIR}")
    endif()
  endforeach()
  add_test(NAME Installation.Install COMMAND "${CMAKE_COMMAND}" --install "${PROJECT_BINARY_DIR}"
                                             --prefix "${dir}/prefix" --config $<CONFIG>)
  add_test(
    NAME Installation.Use
    COMMAND
      "${CMAKE_CTEST_COMMAND}" --build-and-test "${PROJECT_SOURCE_DIR}/examples" "${dir}/build"
      --build-generator "${CMAKE_GENERATOR}" --build-config $<CONFIG> --build-options ${options}
      "-DCMAKE_BUILD_TYPE=$<CONFIG>" "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}" --test-command "${CMAKE_CTEST_COMMAND}"
      --output-on-failure -C $<CONFIG>)
  set_tests_properties(Installation.Install PROPERTIES FIXTURES_SETUP installation)
  # The second build does not know the emulator that runs the programs of another processor
  set_tests_properties(Installation.Use PROPERTIES FIXTURES_REQUIRED installation
                                                   DISABLED ${CMAKE_CROSSCOMPILING})

  # A part can be used where a package is missing that only other parts need. The part `urdf` needs
  # every package.
  if(AXODE_BUILD_URDF)
    foreach(case IN ITEMS "overdot;spatial" "tinyxml2;robot;control")
      list(POP_FRONT case package)
      add_test(NAME Installation.Without_${package}
               COMMAND "${CMAKE_COMMAND}" --fresh -S "${CMAKE_CURRENT_SOURCE_DIR}/find_parts" -B
                       "${dir}/without_${package}" -G "${CMAKE_GENERATOR}" "-DPARTS=${case}"
                       ${options} -DCMAKE_DISABLE_FIND_PACKAGE_${package}=ON)
      set_tests_properties(Installation.Without_${package} PROPERTIES FIXTURES_REQUIRED installation)
    endforeach()
  endif()
endif()

# Some tools cannot read the version from CMakeLists.txt
string(REPLACE "." "\\." version ${PROJECT_VERSION})
foreach(file IN ITEMS package.xml packaging/conda/recipe.yaml packaging/vcpkg/axode/vcpkg.json)
  add_test(NAME Version.${file} COMMAND "${CMAKE_COMMAND}" -E cat "${PROJECT_SOURCE_DIR}/${file}")
  set_tests_properties(Version.${file} PROPERTIES PASS_REGULAR_EXPRESSION
                                                  "version\"?[:>] *\"?${version}[\"<]")
endforeach()

# Workspaces of Zephyr have to get the same version of Overdot as all others
string(REPLACE "." "\\." version ${AXODE_OVERDOT_VERSION})
add_test(NAME Version.zephyr/west.yml COMMAND "${CMAKE_COMMAND}" -E cat
                                              "${PROJECT_SOURCE_DIR}/zephyr/west.yml")
set_tests_properties(Version.zephyr/west.yml PROPERTIES PASS_REGULAR_EXPRESSION
                                                        "/overdot\n *revision: v${version}\n")

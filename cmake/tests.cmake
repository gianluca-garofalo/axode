# How the parts of Axode are tested. The tests of the whole library are in the folder tests.

if(NOT PROJECT_IS_TOP_LEVEL OR NOT BUILD_TESTING)
  # In a project that uses Axode, these functions do nothing
  function(axode_add_tests)
  endfunction()
  function(axode_add_mismatch_test)
  endfunction()
  return()
endif()

enable_testing()
find_package(GTest REQUIRED)
include(GoogleTest)

# axode_add_tests(<part> [MISUSE <file>] <file>...)
#
# Adds one program with the given files from the folder "tests" next to the calling file. It links
# nothing but the part that it tests. The file after MISUSE contains mistakes that must not compile,
# in sections of the form
#
#   #ifdef NAME_OF_THE_MISTAKE  // regular expression for the message of the compiler
function(axode_add_tests part)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "" "MISUSE" "")
  set(target axode_${part}_test)
  list(TRANSFORM ARG_UNPARSED_ARGUMENTS PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/tests/")
  axode_require_listed("tests/*_test.cc" ${ARG_UNPARSED_ARGUMENTS})
  add_executable(${target} ${ARG_UNPARSED_ARGUMENTS})
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
  target_include_directories(
    ${target} PRIVATE "${PROJECT_SOURCE_DIR}" # for files such as mechanics/tests/sample_system.h
                      "${PROJECT_SOURCE_DIR}/tests") # and test_support/samples.h
  target_link_libraries(${target} PRIVATE axode::${part} GTest::gtest_main axode_warnings)
  axode_limit_memory(${target})
  gtest_discover_tests(${target} TEST_PREFIX "${part}." DISCOVERY_TIMEOUT 60)

  if(ARG_MISUSE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(file "${CMAKE_CURRENT_SOURCE_DIR}/tests/${ARG_MISUSE}")
    separate_arguments(flags NATIVE_COMMAND "${CMAKE_CXX_FLAGS}")
    if(CMAKE_OSX_SYSROOT)
      list(APPEND flags -isysroot "${CMAKE_OSX_SYSROOT}")  # the compiler of Xcode needs this folder
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
    file(STRINGS "${file}" sections REGEX "^#ifdef ")
    foreach(section IN ITEMS "" ${sections})  # the first one is the rest of the file, without mistakes
      set(name NONE)
      if(section MATCHES "^#ifdef ([A-Z_]+) +// (.+)$")
        set(name ${CMAKE_MATCH_1})
        set(message "error.*(${CMAKE_MATCH_2})")
      elseif(section)
        message(FATAL_ERROR "${file} does not say which message is expected for: ${section}")
      endif()
      set(test ${part}.Misuse.${name})
      add_test(
        NAME ${test}
        COMMAND
          "${CMAKE_CXX_COMPILER}" ${flags} -std=c++20 -fsyntax-only -D${name}
          "-I$<JOIN:$<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>,;-I>" "${file}"
        COMMAND_EXPAND_LISTS)
      if(section)
        set_tests_properties(${test} PROPERTIES PASS_REGULAR_EXPRESSION "${message}")
      endif()
    endforeach()
  endif()
endfunction()

# axode_add_mismatch_test(<part> <difference> <object> <header>)
#
# Checks that a program which creates this object does not link if its matrices differ from those of
# the library in their ALIGNMENT, STORAGE_ORDER or INDEX_TYPE, or in the way of their ALLOCATION.
function(axode_add_mismatch_test part difference object header)
  string(REGEX MATCH "^[A-Za-z]+" type "${object}")
  set(target axode_${part}_mismatch_${type}_${difference})
  add_executable(${target} EXCLUDE_FROM_ALL "${PROJECT_SOURCE_DIR}/mechanics/tests/mismatch.cc")
  target_compile_definitions(${target} PRIVATE ${difference} "OBJECT=${object}" "HEADER=<${header}>")
  target_link_libraries(${target} PRIVATE axode::${part})
  set(test ${part}.Mismatch.${type}.${difference})
  add_test(NAME ${test} COMMAND "${CMAKE_COMMAND}" --build "${CMAKE_BINARY_DIR}" --config $<CONFIG>
                                --target ${target})
  set_tests_properties(
    ${test} PROPERTIES PASS_REGULAR_EXPRESSION
                       "CompileYourProgramWithTheSameEigenAndCompilerFlagsAsAxode"
                       RESOURCE_LOCK "${CMAKE_BINARY_DIR}") # one build at a time
endfunction()

# Keeps Ninja from compiling more files of the target at the same time than fit into the memory.
# Tests need up to 4 GB for a file, because they use many types of numbers. A quarter of the memory
# is left for other programs.
function(axode_limit_memory target)
  get_property(pools GLOBAL PROPERTY JOB_POOLS)
  if(NOT pools MATCHES "axode_tests=")
    cmake_host_system_information(RESULT megabytes QUERY TOTAL_PHYSICAL_MEMORY)
    math(EXPR num_jobs "${megabytes} * 3 / 4 / 4000")
    if(num_jobs LESS 1)
      set(num_jobs 1)
    endif()
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS axode_tests=${num_jobs})
  endif()
  set_target_properties(${target} PROPERTIES JOB_POOL_COMPILE axode_tests)
endfunction()

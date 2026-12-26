# How the parts of Axode are built and installed.

# Warnings for the sources of this repository; nothing here leaks to its users
add_library(axode_warnings INTERFACE)
if(MSVC)
  target_compile_options(axode_warnings INTERFACE /W4 /permissive-)
else()
  target_compile_options(
    axode_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
                             -Wold-style-cast -Wnon-virtual-dtor -Woverloaded-virtual)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # GCC does not recognize that some code of Eigen is never reached, for example a loop for vector
  # instructions if the vector is shorter than a register
  target_compile_options(axode_warnings INTERFACE -Wno-array-bounds -Wno-maybe-uninitialized
                                                  -Wno-stringop-overread -Wno-use-after-free)
endif()

# axode_add_library(<part> HEADERS <file>... [SOURCES <file>...] NEEDS <target>...
#                   [USES <target>...])
#
# Adds axode::<part> from the folder of the calling file, with the headers in include/axode/<part>
# and the sources in src. NEEDS lists what the headers include, and USES what only the sources do.
#
# A part can only include the headers of the parts that it needs. This also holds after the
# installation, because every part installs its headers into a folder of its own.
function(axode_add_library part)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "HEADERS;SOURCES;NEEDS;USES")
  set(target axode_${part})
  if(ARG_SOURCES)
    set(scope PUBLIC)
    list(TRANSFORM ARG_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/src/")
    axode_require_listed("src/*.cc" ${ARG_SOURCES})
    add_library(${target} ${ARG_SOURCES})
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}")  # for headers in "src"
    target_link_libraries(${target} PRIVATE ${ARG_USES} $<BUILD_INTERFACE:axode_warnings>)
    # Without shared libraries, as on a microcontroller, position-independent code would only be
    # larger, and it would need a table of addresses that nobody creates there
    get_property(can_be_shared GLOBAL PROPERTY TARGET_SUPPORTS_SHARED_LIBS)
    set_target_properties(
      ${target} PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ${can_be_shared}
                           VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION})
    get_target_property(type ${target} TYPE)
    if(type STREQUAL SHARED_LIBRARY)
      # The code does not mark what programs may use, so they can use everything
      set_target_properties(${target} PROPERTIES CXX_VISIBILITY_PRESET default
                                                 WINDOWS_EXPORT_ALL_SYMBOLS ON)
      # The libraries find each other in the folder where they are installed, wherever that is
      if(NOT DEFINED CMAKE_INSTALL_RPATH)
        set_target_properties(
          ${target} PROPERTIES INSTALL_RPATH "$<IF:$<BOOL:${APPLE}>,@loader_path,$ORIGIN>")
      endif()
    endif()
  else()
    set(scope INTERFACE)
    add_library(${target} INTERFACE)
  endif()
  add_library(axode::${part} ALIAS ${target})
  set_target_properties(${target} PROPERTIES EXPORT_NAME ${part})

  list(TRANSFORM ARG_HEADERS PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/include/axode/${part}/")
  axode_require_listed("include/*.h" ${ARG_HEADERS})
  target_sources(${target} ${scope} FILE_SET HEADERS BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/include"
                                    FILES ${ARG_HEADERS})
  target_compile_features(${target} ${scope} cxx_std_20)
  set(mingw "$<AND:$<PLATFORM_ID:Windows>,$<COMPILE_LANG_AND_ID:CXX,GNU>>")
  target_compile_options(
    ${target}
    ${scope}
    # Otherwise, MSVC does not know the Greek letters in comments and can miss the end of a line
    "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/utf-8>"
    # Without optimization, even small programs have more functions than an object file for Windows
    # can contain by default
    "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/bigobj>"
    "$<${mingw}:-Wa,-mbig-obj>"
    # Before version 14.2, GCC for Windows can silently produce wrong code if several files use the
    # same inline functions: https://gcc.gnu.org/bugzilla/show_bug.cgi?id=115049
    "$<$<AND:${mingw},$<VERSION_LESS:$<CXX_COMPILER_VERSION>,14.2>>:-fno-ipa-ra>")
  target_link_libraries(${target} ${scope} ${ARG_NEEDS})
  # Without an operating system, Eigen does not notice that the compiler can reserve memory on the
  # stack. It would take the heap for the intermediate results of its calculations
  if(CMAKE_SYSTEM_NAME STREQUAL "Generic" AND NOT MSVC)
    target_compile_definitions(${target} ${scope} EIGEN_ALLOCA=__builtin_alloca)
  endif()

  if(AXODE_INSTALL)
    include(GNUInstallDirs)
    install(
      TARGETS ${target}
      EXPORT axode-${part}-targets
      ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT axode
      LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT axode NAMELINK_COMPONENT axode
      RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT axode
      FILE_SET HEADERS DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/axode-${part}" COMPONENT axode)
    get_target_property(type ${target} TYPE)
    if(type STREQUAL SHARED_LIBRARY)
      set(ARG_USES "")  # already linked into the library, so that programs do not need it
    endif()
    axode_write_package_file(${part} ${ARG_NEEDS} ${ARG_USES})
  endif()
endfunction()

# Stops with an error if there is a file that matches the pattern, but is not listed. Otherwise, a
# forgotten header would be missing after the installation, and a forgotten test would never run.
function(axode_require_listed pattern)
  file(GLOB_RECURSE files CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${pattern}")
  list(REMOVE_ITEM files ${ARGN})
  if(files)
    list(JOIN files "\n  " files)
    message(FATAL_ERROR "Not listed in ${CMAKE_CURRENT_LIST_FILE}:\n  ${files}")
  endif()
endfunction()

# Writes axode-<part>.cmake, which loads axode::<part> after the given targets. It is one file per
# part, so that nobody has to install a package that only another part needs.
function(axode_write_package_file part)
  set(content "")
  foreach(target IN LISTS ARGN)
    string(REGEX REPLACE "::.*" "" package "${target}")
    if(package STREQUAL "axode")
      string(REPLACE "::" "-" file "${target}.cmake")
      string(APPEND content "include(\"\${CMAKE_CURRENT_LIST_DIR}/${file}\")\n")
    elseif(package STREQUAL "overdot")
      string(APPEND content "find_dependency(overdot ${AXODE_OVERDOT_VERSION})\n")
    else()
      string(APPEND content "find_dependency(${package})\n")
    endif()
  endforeach()
  # Without something that it needs, the part must not be found either
  string(APPEND content "if(NOT DEFINED axode_FOUND OR axode_FOUND)\n"
         "  include(\"\${CMAKE_CURRENT_LIST_DIR}/axode-${part}-targets.cmake\")\n" "endif()\n")
  file(CONFIGURE OUTPUT "${PROJECT_BINARY_DIR}/axode-${part}.cmake" CONTENT "${content}" @ONLY)
  set_property(GLOBAL APPEND PROPERTY AXODE_PARTS ${part})
endfunction()

# axode_install_package(): makes find_package(axode) work after the installation. To be called after
# all parts were added.
function(axode_install_package)
  include(CMakePackageConfigHelpers)
  set(folder "${CMAKE_INSTALL_LIBDIR}/cmake/axode")
  get_property(parts GLOBAL PROPERTY AXODE_PARTS)
  foreach(part IN LISTS parts)
    install(
      FILES "${PROJECT_BINARY_DIR}/axode-${part}.cmake"
      DESTINATION "${folder}"
      COMPONENT axode)
    install(
      EXPORT axode-${part}-targets
      NAMESPACE axode::
      DESTINATION "${folder}"
      COMPONENT axode)
  endforeach()
  configure_file(cmake/axode-config.cmake.in "${PROJECT_BINARY_DIR}/axode-config.cmake" @ONLY)
  # Before version 1.0, every minor version can change the interface
  write_basic_package_version_file("${PROJECT_BINARY_DIR}/axode-config-version.cmake"
                                   COMPATIBILITY SameMinorVersion)
  install(
    FILES "${PROJECT_BINARY_DIR}/axode-config.cmake"
          "${PROJECT_BINARY_DIR}/axode-config-version.cmake"
    DESTINATION "${folder}"
    COMPONENT axode)
endfunction()

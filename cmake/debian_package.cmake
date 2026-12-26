# The Debian package libaxode-dev, which `cpack` makes in the build folder. It contains headers, CMake
# files and static libraries: what is needed to compile a program, but not to run it.

include(GNUInstallDirs)

# Debian expects the license in this place; `cmake --install` leaves it out
install(
  FILES LICENSE
  DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/libaxode-dev"
  RENAME copyright
  COMPONENT axode EXCLUDE_FROM_ALL)
set(CPACK_GENERATOR DEB)
set(CPACK_PACKAGE_CONTACT "Gianluca Garofalo <gianluca.garofalo@outlook.com>")
set(CPACK_COMPONENTS_ALL axode)
set(CPACK_DEB_COMPONENT_INSTALL ON)
set(CPACK_DEBIAN_AXODE_PACKAGE_NAME libaxode-dev)
set(CPACK_DEBIAN_PACKAGE_SECTION libdevel)
set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
set(CPACK_INSTALL_DEFAULT_DIRECTORY_PERMISSIONS
    OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)

# The compiled part only links with programs that use the same version of Eigen, see
# axode/mechanics/internal/binary_compatibility.h
math(EXPR next "${Eigen3_VERSION_PATCH} + 1")
set(next "${Eigen3_VERSION_MAJOR}.${Eigen3_VERSION_MINOR}.${next}")
set(depends "libeigen3-dev (>= ${Eigen3_VERSION})" "libeigen3-dev (<< ${next}~)")

# Of Overdot, the first two numbers have to be the same
string(REGEX MATCH "^([0-9]+)\\.([0-9]+)" _ ${AXODE_OVERDOT_VERSION})
math(EXPR next "${CMAKE_MATCH_2} + 1")
list(APPEND depends "liboverdot-dev (>= ${AXODE_OVERDOT_VERSION})"
     "liboverdot-dev (<< ${CMAKE_MATCH_1}.${next}~)")

# Of TinyXML-2, the first one
if(TARGET axode::urdf)
  get_directory_property(version DIRECTORY urdf DEFINITION tinyxml2_VERSION_MAJOR)
  math(EXPR next "${version} + 1")
  list(APPEND depends "libtinyxml2-dev (>= ${version})" "libtinyxml2-dev (<< ${next}~)")
endif()
list(JOIN depends ", " CPACK_DEBIAN_PACKAGE_DEPENDS)
include(CPack)

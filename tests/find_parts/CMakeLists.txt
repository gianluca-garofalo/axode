# Finds some parts of an installed Axode where a package is missing that only other parts need
cmake_minimum_required(VERSION 3.24)
project(find_parts LANGUAGES NONE)

# The part `urdf` needs every package, so it cannot be found. This is no error, as it is optional
find_package(axode REQUIRED COMPONENTS ${PARTS} OPTIONAL_COMPONENTS urdf)
if(TARGET axode::urdf OR axode_urdf_FOUND)
  message(FATAL_ERROR "axode::urdf was found, although a package is missing that it needs")
endif()

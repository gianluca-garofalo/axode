# Zephyr reads this file, because module.yml says so. The one of Overdot comes first, and provides
# the targets overdot::overdot and Eigen3::Eigen
if(NOT CONFIG_AXODE)
  return()
endif()

if(CONFIG_AXODE_URDF AND NOT TARGET tinyxml2::tinyxml2)
  # TinyXML-2 is no module of Zephyr, so nobody else says where the workspace contains it
  set(tinyxml2_dir "")
  if(WEST)
    execute_process(
      COMMAND ${WEST} list --format={abspath} tinyxml2
      WORKING_DIRECTORY "${ZEPHYR_BASE}"
      OUTPUT_VARIABLE tinyxml2_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
  if(NOT EXISTS "${tinyxml2_dir}/tinyxml2.cpp")
    message(
      FATAL_ERROR
        "axode::urdf needs TinyXML-2. Add the line `import: zephyr/west.yml` to the project axode "
        "in the west.yml of your workspace and call `west update`.")
  endif()
  add_library(tinyxml2 STATIC EXCLUDE_FROM_ALL "${tinyxml2_dir}/tinyxml2.cpp")
  add_library(tinyxml2::tinyxml2 ALIAS tinyxml2)
  target_include_directories(tinyxml2 SYSTEM PUBLIC "${tinyxml2_dir}")
  target_link_libraries(tinyxml2 PRIVATE zephyr_interface)
  target_compile_options(tinyxml2 PRIVATE -w)  # its warnings do not concern anybody here
endif()

# Zephyr does not mention the unit of processors that always have one, such as a Cortex-A53
if(NOT CONFIG_FPU OR NOT (CONFIG_CPU_HAS_FPU_DOUBLE_PRECISION OR CONFIG_ARM64 OR CONFIG_X86
                          OR CONFIG_ARCH_POSIX))
  message(
    WARNING
      "Without a floating-point unit for double precision, the calculations of Axode take about "
      "12 times as many instructions. The compiler only uses it with CONFIG_FPU=y, and if Zephyr "
      "knows that the processor has one (CONFIG_CPU_HAS_FPU_DOUBLE_PRECISION). If yours has one, "
      "but Zephyr does not know it, see examples/zephyr/Kconfig.")
endif()

# Axode is compiled for the same processor as the rest of the program, if this uses it
link_libraries(zephyr_interface)
set(AXODE_INSTALL OFF)
set(AXODE_BUILD_URDF OFF)
if(CONFIG_AXODE_URDF)
  set(AXODE_BUILD_URDF ON)
endif()
add_subdirectory(.. axode EXCLUDE_FROM_ALL)

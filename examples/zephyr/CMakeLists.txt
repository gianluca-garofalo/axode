cmake_minimum_required(VERSION 3.24)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(robot_arm LANGUAGES C CXX)

target_sources(app PRIVATE src/main.cc src/robot_arm.cc)
target_link_libraries(app PRIVATE axode::robot axode::control)

cmake_minimum_required(VERSION 3.24)
project(old_overdot LANGUAGES CXX)

# What find_package(overdot) leaves
add_library(overdot::overdot INTERFACE IMPORTED)
set(overdot_VERSION 0.3.9)

add_subdirectory(../.. axode)

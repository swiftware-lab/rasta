cmake_minimum_required(VERSION 3.18)
project(cps-compiler LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CPS_BUILD_BENCHMARK "Build the multi-solver benchmark" ON)

add_subdirectory(ras)

if(CPS_BUILD_BENCHMARK)
    include(${CMAKE_CURRENT_SOURCE_DIR}/benchmark/CMakeLists.txt)
endif()

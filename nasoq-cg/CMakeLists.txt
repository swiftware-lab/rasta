cmake_minimum_required(VERSION 3.10)
project(NASOQExample)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Output directories (must be set before add_executable)
# ---------------------------------------------------------------------------
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/lib)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
find_package(yaml-cpp REQUIRED)

# ---------------------------------------------------------------------------
# Sources (headers are not compiled — omit them from this list)
# ---------------------------------------------------------------------------
set(NASOQ_SOURCES
    src/main.cpp
    src/nasoq_cg.cpp
    src/utils.cpp
)

add_executable(nasoq_example ${NASOQ_SOURCES})

# ---------------------------------------------------------------------------
# Include paths
# ---------------------------------------------------------------------------
target_include_directories(nasoq_example PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/eigen
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# ---------------------------------------------------------------------------
# Linked libraries
# ---------------------------------------------------------------------------
target_link_libraries(nasoq_example PRIVATE
    yaml-cpp
)

# ---------------------------------------------------------------------------
# Compiler flags
# ---------------------------------------------------------------------------
target_compile_options(nasoq_example PRIVATE
    $<$<CONFIG:Debug>:   -O0 -g -Wall -Wextra -fsanitize=address>
    $<$<CONFIG:Release>: -O3 -march=native -DNDEBUG>
)

# AddressSanitizer also needs to be linked, not just compiled
target_link_options(nasoq_example PRIVATE
    $<$<CONFIG:Debug>: -fsanitize=address>
)
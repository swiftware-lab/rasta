
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

add_executable(ICP_test
        ../test/ICP_test.cpp
        ${CMAKE_SOURCE_DIR}/src/ICP.cpp
        ../src/ICP_helper.cpp
        ../src/ICP_helper.cpp
        ../include/ICP_helper.h

)

include(FetchContent)
FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

target_link_libraries(ICP_test
        GTest::gmock_main
        Eigen3::Eigen
)

target_include_directories(ICP_test
        PRIVATE ${CMAKE_SOURCE_DIR}/include
)

include(GoogleTest)
gtest_discover_tests(ICP_test)

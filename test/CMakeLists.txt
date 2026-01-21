
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)


add_executable(ICP_test
        ../test/ICP_test.cpp
        ${CMAKE_SOURCE_DIR}/src/ICP.cpp
        ../src/ICP_helper.cpp
        ../src/ICP_helper.cpp
        ../include/ICP_helper.h

)

target_link_libraries(ICP_test
        GTest::gmock_main
        Eigen3::Eigen
)

target_include_directories(ICP_test
        PRIVATE ${CMAKE_SOURCE_DIR}/include
)

include(GoogleTest)
gtest_discover_tests(ICP_test)

add_library(ras_riccati_active_set STATIC
    src/riccati_active_set.cpp
    src/riccati_lti.cpp
)

target_include_directories(ras_riccati_active_set PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor/eigen
)

target_compile_features(ras_riccati_active_set PUBLIC cxx_std_17)

# Teensy / embedded builds must not define RAS_BENCH_WARM_SNAPSHOT (saves ~1.2 KiB SRAM).

add_executable(ras_desktop_bench
    bench/ras_desktop_main.cpp
)
target_link_libraries(ras_desktop_bench PRIVATE ras_riccati_active_set)

add_executable(ras_mpc_ablation
    bench/ras_mpc_ablation_main.cpp
)
target_link_libraries(ras_mpc_ablation PRIVATE ras_riccati_active_set)
target_compile_options(ras_mpc_ablation PRIVATE -O3 -DNDEBUG)

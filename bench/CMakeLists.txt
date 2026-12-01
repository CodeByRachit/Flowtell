set(FLOWTELL_TEST_SUPPORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../tests/support")

add_executable(flowtell_bench bench_core.cpp bench_engine.cpp)
target_include_directories(flowtell_bench PRIVATE "${FLOWTELL_TEST_SUPPORT_DIR}")
target_link_libraries(flowtell_bench PRIVATE flowtell::flowtell flowtell::warnings benchmark::benchmark_main)

# Latency distributions, component breakdown, split-mode experiment (docs/benchmarks.md).
add_executable(flowtell_latency latency_report.cpp)
target_include_directories(flowtell_latency PRIVATE "${FLOWTELL_TEST_SUPPORT_DIR}")
find_package(Threads REQUIRED)
target_link_libraries(flowtell_latency PRIVATE flowtell::flowtell flowtell::warnings Threads::Threads)

# Benchmark-only build with FMA contraction allowed, to measure the cost of -ffp-contract=off
# (docs/architecture.md Section 4.3). The later flag wins over the core target's policy.
if(FLOWTELL_BENCH_FP_CONTRACT)
  target_compile_options(flowtell_bench PRIVATE -ffp-contract=fast)
  target_compile_options(flowtell_latency PRIVATE -ffp-contract=fast)
endif()

# Build options. Defaults suit a developer checkout; CI and pip builds override them.
option(FLOWTELL_BUILD_TESTS "Build the C++ unit tests (GoogleTest)" ON)
option(FLOWTELL_BUILD_BENCHMARKS "Build the micro-benchmarks (Google Benchmark)" OFF)
option(FLOWTELL_BUILD_TOOLS "Build the native command-line tools (flowtell-replay)" ON)
option(FLOWTELL_BUILD_PYTHON "Build the pybind11 extension module flowtell._core" OFF)
option(FLOWTELL_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(FLOWTELL_NATIVE_ARCH "Tune for the build machine (-march/-mcpu=native); benchmarks only" OFF)
set(FLOWTELL_SANITIZERS "" CACHE STRING
    "Semicolon-separated sanitizers: address;undefined or thread (not both groups)")
option(FLOWTELL_BENCH_FP_CONTRACT "Benchmarks only: allow FMA contraction to measure the cost of -ffp-contract=off" OFF)

cmake_minimum_required(VERSION 3.25)

# VERSION is the single source of truth for the project version (see README "Versioning").
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" FLOWTELL_VERSION_FULL LIMIT_COUNT 1)
string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" FLOWTELL_VERSION_CORE "${FLOWTELL_VERSION_FULL}")
if(NOT FLOWTELL_VERSION_CORE)
  message(FATAL_ERROR "VERSION file does not start with MAJOR.MINOR.PATCH: '${FLOWTELL_VERSION_FULL}'")
endif()

project(Flowtell VERSION ${FLOWTELL_VERSION_CORE} LANGUAGES CXX
        DESCRIPTION "Online cross-venue order-flow toxicity with marked Hawkes processes")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FlowtellOptions)
include(FlowtellWarnings)
include(FlowtellSanitizers)
include(FlowtellDependencies)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The numerical contract (docs/math_spec.md Sections 4 and 10) forbids value-unsafe FP optimizations.
foreach(_flags_var CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_RELEASE CMAKE_CXX_FLAGS_RELWITHDEBINFO)
  if("${${_flags_var}}" MATCHES "fast-math|Ofast")
    message(FATAL_ERROR "${_flags_var} contains -ffast-math/-Ofast, which breaks the numerical contract")
  endif()
endforeach()

configure_file(include/flowtell/version.hpp.in
               "${PROJECT_BINARY_DIR}/include/flowtell/version.hpp" @ONLY)

# ---- Core library: header-only, templated on the model shape -------------------------------
add_library(flowtell INTERFACE)
add_library(flowtell::flowtell ALIAS flowtell)
target_compile_features(flowtell INTERFACE cxx_std_20)
target_include_directories(flowtell INTERFACE
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>")
flowtell_apply_fp_policy(flowtell)

if(FLOWTELL_NATIVE_ARCH)
  flowtell_apply_native_arch(flowtell)
endif()

# ---- Header contract: every public header is self-contained and exception/RTTI-free ---------
file(GLOB_RECURSE FLOWTELL_PUBLIC_HEADERS CONFIGURE_DEPENDS
     "${PROJECT_SOURCE_DIR}/include/flowtell/*.hpp")
set(_hdr_check_dir "${PROJECT_BINARY_DIR}/header_check")
set(_hdr_check_sources "")
foreach(_hdr IN LISTS FLOWTELL_PUBLIC_HEADERS)
  file(RELATIVE_PATH _rel "${PROJECT_SOURCE_DIR}/include" "${_hdr}")
  string(MAKE_C_IDENTIFIER "${_rel}" _id)
  set(_src "${_hdr_check_dir}/${_id}.cpp")
  file(CONFIGURE OUTPUT "${_src}" CONTENT "#include \"${_rel}\"\n" @ONLY)
  list(APPEND _hdr_check_sources "${_src}")
endforeach()
add_library(flowtell_header_check OBJECT ${_hdr_check_sources})
target_link_libraries(flowtell_header_check PRIVATE flowtell::flowtell flowtell::warnings)
target_compile_options(flowtell_header_check PRIVATE -fno-exceptions -fno-rtti)

# ---- Sub-projects ----------------------------------------------------------------------------
if(FLOWTELL_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()

if(FLOWTELL_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()

if(FLOWTELL_BUILD_TOOLS OR FLOWTELL_BUILD_PYTHON)
  add_subdirectory(tools)
endif()

if(FLOWTELL_BUILD_PYTHON)
  add_subdirectory(bindings)
endif()

message(STATUS "Flowtell ${FLOWTELL_VERSION_FULL}: tests=${FLOWTELL_BUILD_TESTS} "
               "benchmarks=${FLOWTELL_BUILD_BENCHMARKS} python=${FLOWTELL_BUILD_PYTHON} "
               "sanitizers='${FLOWTELL_SANITIZERS}' native=${FLOWTELL_NATIVE_ARCH}")

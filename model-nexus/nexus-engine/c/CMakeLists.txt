# nx_core - NEXUS compute core (C99).
#
# Same split as the Makefile: portable translation units, plus two ISA units
# compiled with -mavx2 -mfma -mf16c that the dispatch only calls after CPUID.
#
#   cmake -S c -B c/build -DCMAKE_BUILD_TYPE=Release
#   cmake --build c/build
#   ctest --test-dir c/build --output-on-failure

cmake_minimum_required(VERSION 3.16)
project(nx_core C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(NX_ENABLE_AVX2 "Compile the AVX2 kernel translation units" ON)

find_library(MATH_LIBRARY m)
if(MATH_LIBRARY)
  link_libraries(${MATH_LIBRARY})
endif()

set(NX_PORTABLE_SOURCES
  src/nx_core.c
  src/nx_fp16.c
  src/nx_scalar.c
  src/nx_quant_generic.c
  src/nx_dispatch.c
)

set(NX_AVX2_SOURCES
  src/nx_avx2_vec.c
  src/nx_avx2_quant.c
)

add_library(nx_core STATIC ${NX_PORTABLE_SOURCES})
target_include_directories(nx_core PUBLIC include PRIVATE src)

if(NX_ENABLE_AVX2 AND (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i.86"))
  set_source_files_properties(${NX_AVX2_SOURCES}
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  target_sources(nx_core PRIVATE ${NX_AVX2_SOURCES})
endif()

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nx_core PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(test_nx_core tests/test_nx_core.c)
  # The harness also pins the internal ISA kernels directly (nx_internal.h), so
  # it needs `src/` as well as the public header directory.
  target_include_directories(test_nx_core PRIVATE src)
  target_link_libraries(test_nx_core PRIVATE nx_core)
  add_test(NAME nx_core_parity COMMAND test_nx_core)
endif()

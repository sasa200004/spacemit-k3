cmake_minimum_required(VERSION 3.16)
project(k3_ozaki_lab VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

add_executable(ozaki_ime_probe probe/ozaki_ime_probe.c)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(ozaki_ime_probe PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

include(CTest)
if(BUILD_TESTING)
  add_test(NAME ime_probe_scalar COMMAND ozaki_ime_probe --no-benchmark)
endif()


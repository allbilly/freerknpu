cmake_minimum_required(VERSION 3.24)
project(legacy_adapter_check LANGUAGES CXX)

set(freerknpu_DIR "${TEST_PREFIX}/lib/cmake/freerknpu")
find_package(freerknpu 0.3.0 CONFIG REQUIRED)
if(NOT freerknpu_CONFIG STREQUAL "${TEST_PREFIX}/lib/cmake/freerknpu/freerknpuConfig.cmake")
    message(FATAL_ERROR "Expected the staged FreeRKNPU package, found ${freerknpu_CONFIG}")
endif()

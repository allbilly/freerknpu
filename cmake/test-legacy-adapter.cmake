# Test the frozen adapter against 0.4 without changing installed package compatibility.
cmake_minimum_required(VERSION 3.24)
macro(freerknpu_test_dependency method package)
    if("${package}" STREQUAL "freerknpu" AND "${ARGV2}" STREQUAL "0.3.0")
        message(STATUS "Testing the 0.3.0 adapter with FreeRKNPU 0.4.0")
        find_package(freerknpu 0.4.0 CONFIG REQUIRED BYPASS_PROVIDER)
    endif()
endmacro()
cmake_language(SET_DEPENDENCY_PROVIDER freerknpu_test_dependency SUPPORTED_METHODS FIND_PACKAGE)

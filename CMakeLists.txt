cmake_minimum_required(VERSION 3.16)
project(freerknpu VERSION 0.4.0 LANGUAGES C CXX)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)
option(FREERKNPU_WERROR "Treat compiler warnings as errors" OFF)
if(FREERKNPU_WERROR)
    add_compile_options(-Wall -Wextra -Werror)
endif()
option(BUILD_SHARED_LIBS "Build shared library" ON)
option(FREERKNPU_BUILD_EXAMPLES "Build examples" OFF)
find_path(FREERKNPU_DRM_INCLUDE_DIR NAMES libdrm/drm.h)
if(NOT FREERKNPU_DRM_INCLUDE_DIR)
    message(FATAL_ERROR "Missing libdrm/drm.h: install libdrm-dev or pass -DFREERKNPU_DRM_INCLUDE_DIR=<dir>")
endif()
add_library(freerknpu src/freerknpu.cpp)
add_library(freerknpu::freerknpu ALIAS freerknpu)
set_target_properties(freerknpu PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    VISIBILITY_INLINES_HIDDEN ON
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
target_compile_features(freerknpu PRIVATE cxx_std_17)
target_include_directories(freerknpu
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${FREERKNPU_DRM_INCLUDE_DIR})
find_package(Threads REQUIRED)
target_link_libraries(freerknpu PRIVATE Threads::Threads)
option(FREERKNPU_OPENMP "Enable parallel RK3588 transfers with userspace cache maintenance" ON)
if(FREERKNPU_OPENMP AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(freerknpu PRIVATE OpenMP::OpenMP_CXX)
        set(FREERKNPU_NEEDS_OPENMP ON)
    endif()
endif()
set(pkg ${CMAKE_INSTALL_LIBDIR}/cmake/freerknpu)
configure_package_config_file(cmake/freerknpuConfig.cmake.in freerknpuConfig.cmake INSTALL_DESTINATION ${pkg})
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/freerknpuConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion)
install(TARGETS freerknpu EXPORT freerknpuTargets)
install(EXPORT freerknpuTargets NAMESPACE freerknpu:: DESTINATION ${pkg})
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/freerknpuConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/freerknpuConfigVersion.cmake
    DESTINATION ${pkg})
install(FILES include/freerknpu.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES include/freerknpu/neon.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/freerknpu)
install(FILES
    LICENSE
    LICENSES/rk3588-matmul-bench-ISC.txt
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/freerknpu)
if(BUILD_TESTING)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        add_executable(test-neon tests/neon.cpp)
        target_compile_features(test-neon PRIVATE cxx_std_17)
        target_link_libraries(test-neon PRIVATE freerknpu)
        add_test(NAME neon COMMAND test-neon)
    endif()

    add_executable(test-api tests/api.cpp)
    target_compile_features(test-api PRIVATE cxx_std_17)
    target_link_libraries(test-api PRIVATE freerknpu)
    add_test(NAME api COMMAND test-api)

    add_executable(test-c-api tests/c_api.c)
    target_link_libraries(test-c-api PRIVATE freerknpu)
    add_test(NAME c-api COMMAND test-c-api)

    add_executable(test-device-discovery tests/device_discovery.cpp)
    target_compile_features(test-device-discovery PRIVATE cxx_std_17)
    add_test(NAME device-discovery COMMAND test-device-discovery)

    # Compile the runtime privately to exercise its layouts and ioctl paths
    # with file-backed buffers, without exporting test hooks in the library.
    add_executable(test-runtime tests/runtime.cpp)
    target_compile_features(test-runtime PRIVATE cxx_std_17)
    target_include_directories(test-runtime PRIVATE include ${FREERKNPU_DRM_INCLUDE_DIR})
    target_link_libraries(test-runtime PRIVATE Threads::Threads)
    if(FREERKNPU_NEEDS_OPENMP)
        target_link_libraries(test-runtime PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_link_options(test-runtime PRIVATE -Wl,--wrap=ioctl,--wrap=open,--wrap=fopen,--wrap=readlink)
    target_link_options(test-runtime PRIVATE -Wl,--wrap=__open_2,--wrap=__readlink_chk)
    add_test(NAME runtime COMMAND test-runtime)
    set_tests_properties(
        runtime PROPERTIES ENVIRONMENT
                           "LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tests/lsan.supp")

    add_executable(test-matmul tests/matmul.cpp)
    target_compile_features(test-matmul PRIVATE cxx_std_17)
    target_link_libraries(test-matmul PRIVATE freerknpu Threads::Threads)
    foreach(driver rknpu rocket)
        add_test(NAME ${driver} COMMAND test-matmul ${driver})
        set_tests_properties(${driver} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endif()

if(FREERKNPU_BUILD_EXAMPLES)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" config)
    string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${config}}" bench_flags)
    string(REPLACE " " "%20" bench_flags "${bench_flags}")
    # Record the commit at build time so incremental rebuilds refresh
    # bench-build.txt rather than keeping the commit from configure time.
    add_custom_target(freerknpu-bench-build ALL
        COMMAND ${CMAKE_COMMAND}
            "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
            "-DOUTPUT_FILE=${CMAKE_CURRENT_BINARY_DIR}/bench-build.txt"
            "-DCOMPILER_VERSION=${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}"
            "-DBUILD_TYPE=${CMAKE_BUILD_TYPE}"
            "-DCXX_FLAGS=${bench_flags}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/write_bench_build.cmake"
        BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/bench-build.txt")
    add_executable(freerknpu-bench examples/bench.cpp)
    add_dependencies(freerknpu-bench freerknpu-bench-build)
    target_compile_features(freerknpu-bench PRIVATE cxx_std_17)
    target_link_libraries(freerknpu-bench PRIVATE freerknpu)
endif()

option(FREERKNPU_BUILD_RKNN "Build the optional RKNN matmul comparison" OFF)
if(FREERKNPU_BUILD_RKNN)
    find_path(FREERKNPU_RKNN_INCLUDE_DIR NAMES rknn_matmul_api.h)
    find_library(FREERKNPU_RKNN_LIBRARY NAMES rknnrt)
    if(NOT FREERKNPU_RKNN_INCLUDE_DIR OR NOT FREERKNPU_RKNN_LIBRARY)
        message(FATAL_ERROR "FREERKNPU_BUILD_RKNN=ON needs the RKNN SDK: pass -DFREERKNPU_RKNN_INCLUDE_DIR=<dir containing rknn_matmul_api.h> and -DFREERKNPU_RKNN_LIBRARY=<path to librknnrt.so>")
    endif()
    add_executable(freerknpu-bench-rknn examples/bench_rknn.cpp)
    target_compile_features(freerknpu-bench-rknn PRIVATE cxx_std_17)
    target_include_directories(freerknpu-bench-rknn PRIVATE ${FREERKNPU_RKNN_INCLUDE_DIR})
    target_link_libraries(freerknpu-bench-rknn PRIVATE ${FREERKNPU_RKNN_LIBRARY})
endif()

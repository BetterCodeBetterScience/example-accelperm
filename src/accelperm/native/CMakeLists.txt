cmake_minimum_required(VERSION 3.18)
project(gpu_connected_components LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler flags
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native")

# Find required packages
find_package(Threads REQUIRED)

# Optional CUDA support
find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND)
    enable_language(CUDA)
    set(HAVE_CUDA TRUE)
    message(STATUS "CUDA found: ${CUDAToolkit_VERSION}")
else()
    set(HAVE_CUDA FALSE)
    message(STATUS "CUDA not found - GPU acceleration will use Metal/CPU only")
endif()

# Metal Performance Shaders support (macOS only)
if(APPLE)
    find_library(METAL_LIBRARY Metal)
    find_library(METALPERFORMANCESHADERS_LIBRARY MetalPerformanceShaders)
    if(METAL_LIBRARY AND METALPERFORMANCESHADERS_LIBRARY)
        set(HAVE_METAL TRUE)
        message(STATUS "Metal Performance Shaders found")
    else()
        set(HAVE_METAL FALSE)
        message(STATUS "Metal Performance Shaders not found")
    endif()
else()
    set(HAVE_METAL FALSE)
endif()

# Configure header with detected features
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/config.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/config.h"
)

# Include directories
include_directories(${CMAKE_CURRENT_BINARY_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# Source files
set(SOURCES
    gpu_connected_components_main.cpp
    fsl_reference_impl.cpp
    memory_pool.cpp
    device_manager.cpp
)

# Platform-specific sources (only add if files exist)
if(HAVE_CUDA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cuda_connected_components.cu")
    list(APPEND SOURCES cuda_connected_components.cu)
    message(STATUS "Adding CUDA implementation")
elseif(HAVE_CUDA)
    message(STATUS "CUDA detected but implementation file not found - using CPU fallback")
    set(HAVE_CUDA FALSE)
endif()

if(HAVE_METAL AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/metal_connected_components.mm")
    list(APPEND SOURCES metal_connected_components.mm)
    message(STATUS "Adding Metal implementation")
elseif(HAVE_METAL)
    message(STATUS "Metal detected but implementation file not found - using CPU fallback")
    set(HAVE_METAL FALSE)
endif()

# Create the shared library
add_library(gpu_connected_components SHARED ${SOURCES})

# Set target properties
set_target_properties(gpu_connected_components PROPERTIES
    VERSION 1.0.0
    SOVERSION 1
    OUTPUT_NAME "gpu_connected_components"
)

# Link libraries
target_link_libraries(gpu_connected_components PRIVATE Threads::Threads)

if(HAVE_CUDA)
    target_link_libraries(gpu_connected_components PRIVATE CUDA::cudart CUDA::cublas)
    set_property(TARGET gpu_connected_components PROPERTY CUDA_ARCHITECTURES "60;70;75;80;86")
endif()

if(HAVE_METAL)
    target_link_libraries(gpu_connected_components PRIVATE
        ${METAL_LIBRARY}
        ${METALPERFORMANCESHADERS_LIBRARY}
        "-framework Foundation"
    )
endif()

# Compiler definitions
target_compile_definitions(gpu_connected_components PRIVATE
    GPU_CC_BUILDING_DLL=1
)

if(HAVE_CUDA)
    target_compile_definitions(gpu_connected_components PRIVATE HAVE_CUDA=1)
endif()

if(HAVE_METAL)
    target_compile_definitions(gpu_connected_components PRIVATE HAVE_METAL=1)
endif()

# Install targets
install(TARGETS gpu_connected_components
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(FILES
    gpu_connected_components.hpp
    DESTINATION include
)

# Test executable (optional)
option(BUILD_TESTS "Build test executable" ON)
if(BUILD_TESTS)
    add_executable(test_gpu_cc test_connected_components.cpp)
    target_link_libraries(test_gpu_cc PRIVATE gpu_connected_components)

    # Add test
    enable_testing()
    add_test(NAME gpu_cc_basic_test COMMAND test_gpu_cc)
endif()

# Benchmark executable (optional)
option(BUILD_BENCHMARKS "Build benchmark executable" OFF)
if(BUILD_BENCHMARKS)
    add_executable(bench_gpu_cc benchmark_connected_components.cpp)
    target_link_libraries(bench_gpu_cc PRIVATE gpu_connected_components)
endif()

# Print configuration summary
message(STATUS "")
message(STATUS "=== GPU Connected Components Configuration ===")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA support: ${HAVE_CUDA}")
if(HAVE_CUDA)
    message(STATUS "  CUDA version: ${CUDAToolkit_VERSION}")
endif()
message(STATUS "Metal support: ${HAVE_METAL}")
message(STATUS "Build tests: ${BUILD_TESTS}")
message(STATUS "Build benchmarks: ${BUILD_BENCHMARKS}")
message(STATUS "===============================================")
message(STATUS "")

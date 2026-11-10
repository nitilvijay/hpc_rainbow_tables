cmake_minimum_required(VERSION 3.18)
project(rainbow_parallel LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ENABLE_OPENMP "Build OpenMP parallel implementation when available" ON)
option(ENABLE_CUDA "Build CUDA implementation when a CUDA compiler is available" OFF)
option(ENABLE_TESTS "Build the test executable" ON)

# ---------------------------------------------------------------------------
# CPU core library (always builds without CUDA or OpenMP)
# ---------------------------------------------------------------------------
add_library(rainbow_core STATIC
    src/key_generation.cpp
    src/sequential.cpp
    src/lookup.cpp
    src/openmp.cpp
    src/benchmark.cpp
)
target_include_directories(rainbow_core PUBLIC include)

if(MSVC)
    target_compile_options(rainbow_core PRIVATE /W3)
else()
    target_compile_options(rainbow_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(rainbow_core PUBLIC OpenMP::OpenMP_CXX)
        message(STATUS "OpenMP enabled: ${OpenMP_CXX_FLAGS}")
    else()
        message(STATUS "OpenMP not found; building CPU library without OpenMP")
    endif()
endif()

# ---------------------------------------------------------------------------
# Optional CUDA library
# ---------------------------------------------------------------------------
if(ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        add_library(rainbow_cuda STATIC cuda/rainbow_cuda.cu)
        target_include_directories(rainbow_cuda PUBLIC cuda include)
        set_target_properties(rainbow_cuda PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
        )
        # Do not hardcode an architecture. Override on the command line if needed:
        #   cmake -DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native ..
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            message(STATUS "CMAKE_CUDA_ARCHITECTURES not set; using the CUDA compiler default")
        endif()
        target_compile_definitions(rainbow_core PUBLIC RAINBOW_HAS_CUDA=1)
        target_include_directories(rainbow_core PRIVATE cuda)
    else()
        message(WARNING "ENABLE_CUDA=ON but no CUDA compiler was found; building CPU-only")
        set(ENABLE_CUDA OFF)
    endif()
endif()

# ---------------------------------------------------------------------------
# CLI executable
# ---------------------------------------------------------------------------
add_executable(rainbow src/main.cpp)
target_link_libraries(rainbow PRIVATE rainbow_core)
if(ENABLE_CUDA)
    target_link_libraries(rainbow PRIVATE rainbow_cuda)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(ENABLE_TESTS)
    enable_testing()
    add_executable(rainbow_tests
        tests/test_main.cpp
        tests/test_cipher.cpp
        tests/test_reduction.cpp
        tests/test_generation.cpp
        tests/test_lookup.cpp
        tests/test_equivalence.cpp
    )
    target_link_libraries(rainbow_tests PRIVATE rainbow_core)
    target_include_directories(rainbow_tests PRIVATE include tests cuda)
    if(ENABLE_CUDA)
        target_link_libraries(rainbow_tests PRIVATE rainbow_cuda)
    endif()
    add_test(NAME rainbow_tests COMMAND rainbow_tests)
endif()

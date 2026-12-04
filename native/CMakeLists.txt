cmake_minimum_required(VERSION 3.18)

project(
    hypergrad_native
    VERSION 0.1.0
    LANGUAGES CXX
)

# Use modern CMake Python discovery.
set(PYBIND11_FINDPYTHON ON)

find_package(
    Python
    COMPONENTS Interpreter Development.Module
    REQUIRED
)

find_package(
    pybind11
    CONFIG
    REQUIRED
)

# Build Python extension module.
pybind11_add_module(
    _native
    matmul.cpp
)

# C++17 standard.
target_compile_features(
    _native
    PRIVATE
    cxx_std_17
)

# Compiler warnings.
if(MSVC)
    target_compile_options(
        _native PRIVATE /W4
    )
else()
    target_compile_options(
        _native PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

# Place compiled module inside Hypergrad package.
set_target_properties(
    _native
    PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY
    "${CMAKE_CURRENT_SOURCE_DIR}/../hypergrad/backends"
)

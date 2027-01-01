cmake_minimum_required(VERSION 3.16)
project(anf_cc VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ANF_STATIC "Link statically when supported (MinGW/GCC)" ON)
option(ANF_BUILD_TESTS "Build native core unit tests" ON)

set(ANF_CORE_SOURCES
    src/anf_isa.cpp
    src/math_quant.cpp
    src/calib_loader.cpp
    src/quant_cache.cpp
    src/quant_engine.cpp
    src/onnx_ir.cpp
    src/cost_model.cpp
    src/dma_planner.cpp
    src/lut_planner.cpp
    src/memory_planner.cpp
    src/quant_fusion.cpp
    src/schedule_verifier.cpp
    src/program_builder.cpp
    src/resnet_pass.cpp
    src/detection_pass.cpp
    src/analyzer.cpp
    src/vm_interpreter.cpp
    src/target_kv260.cpp
)

find_package(Threads REQUIRED)

add_library(anf_core STATIC ${ANF_CORE_SOURCES})
target_include_directories(anf_core PUBLIC include)
target_link_libraries(anf_core PUBLIC Threads::Threads)
if(MSVC)
    target_compile_options(anf_core PRIVATE /W4 /O2 /utf-8)
else()
    target_compile_options(anf_core PRIVATE -Wall -Wextra -Wpedantic -O3)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.0)
        target_link_libraries(anf_core PUBLIC stdc++fs)
    endif()
endif()

add_executable(anf-cc src/main.cpp)
target_link_libraries(anf-cc PRIVATE anf_core)
if(ANF_STATIC AND NOT MSVC AND NOT APPLE)
    if(WIN32)
        target_link_options(anf-cc PRIVATE -static)
    else()
        target_link_options(anf-cc PRIVATE -static-libgcc -static-libstdc++)
    endif()
endif()

if(ANF_BUILD_TESTS)
    enable_testing()
    add_executable(test_native_core tests/test_native_core.cpp)
    target_link_libraries(test_native_core PRIVATE anf_core)
    if(ANF_STATIC AND WIN32 AND NOT MSVC)
        target_link_options(test_native_core PRIVATE -static)
    endif()
    add_test(NAME test_native_core COMMAND test_native_core)
endif()

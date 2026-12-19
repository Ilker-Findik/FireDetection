cmake_minimum_required(VERSION 3.24)
project(fire_detection LANGUAGES CXX)

option(BUILD_TRT "Build the TensorRT / CUDA application (needs CUDA, TensorRT, OpenCV)" ON)
option(BUILD_TESTS "Build the unit tests" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The fusion port must match numpy float32 results bit for bit: no fast-math, no FMA contraction.
if(MSVC)
  set(EXACT_FP_FLAGS /fp:precise /W4)
else()
  set(EXACT_FP_FLAGS -ffp-contract=off -fno-fast-math -Wall -Wextra)
endif()

add_library(fusion src/fusion.cpp)
target_include_directories(fusion PUBLIC include)
target_compile_options(fusion PRIVATE ${EXACT_FP_FLAGS})

if(BUILD_TESTS)
  enable_testing()
  include(FetchContent)
  FetchContent_Declare(json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(json)

  add_executable(test_fusion tests/test_fusion.cpp)
  target_link_libraries(test_fusion PRIVATE fusion nlohmann_json::nlohmann_json)
  target_compile_options(test_fusion PRIVATE ${EXACT_FP_FLAGS})
  add_test(NAME fusion_golden
           COMMAND test_fusion ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/fusion_golden.json)
endif()

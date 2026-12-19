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

include(FetchContent)
FetchContent_Declare(json
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(json)

add_library(fusion src/fusion.cpp)
target_include_directories(fusion PUBLIC include)
target_compile_options(fusion PRIVATE ${EXACT_FP_FLAGS})

if(BUILD_TESTS)
  enable_testing()
  add_executable(test_fusion tests/test_fusion.cpp)
  target_link_libraries(test_fusion PRIVATE fusion nlohmann_json::nlohmann_json)
  target_compile_options(test_fusion PRIVATE ${EXACT_FP_FLAGS})
  add_test(NAME fusion_golden
           COMMAND test_fusion ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/fusion_golden.json)
endif()

if(BUILD_TRT)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  find_package(CUDAToolkit REQUIRED)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui)

  set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT directory (include/, lib/)")
  find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${TENSORRT_ROOT}/include REQUIRED)
  find_library(TENSORRT_LIBRARY NAMES nvinfer_10 nvinfer HINTS ${TENSORRT_ROOT}/lib REQUIRED)
  message(STATUS "TensorRT: ${TENSORRT_LIBRARY}")

  add_library(fire_core STATIC
    src/letterbox.cpp
    src/resize_taps.cpp
    src/preprocess.cu
    src/preprocess_cpu.cpp
    src/postprocess.cpp
    src/trt_engine.cpp
    src/model_meta.cpp)
  target_include_directories(fire_core PUBLIC include)
  target_include_directories(fire_core SYSTEM PUBLIC ${TENSORRT_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(fire_core PUBLIC fusion CUDA::cudart_static ${TENSORRT_LIBRARY} ${OpenCV_LIBS}
                        nlohmann_json::nlohmann_json)
  target_compile_options(fire_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${EXACT_FP_FLAGS}>)

  add_executable(fire_trt src/main.cpp)
  target_link_libraries(fire_trt PRIVATE fire_core)
  target_compile_options(fire_trt PRIVATE ${EXACT_FP_FLAGS})

  # vcpkg's OpenCV on Windows loads FFmpeg as a plugin DLL. The official plugin of the same
  # OpenCV version ships with opencv-python; using it also makes the decoded frames identical
  # to the Python pipeline's.
  set(OPENCV_FFMPEG_PLUGIN "" CACHE FILEPATH "opencv_videoio_ffmpeg<version>_64.dll to copy next to fire_trt")
  if(OPENCV_FFMPEG_PLUGIN)
    add_custom_command(TARGET fire_trt POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${OPENCV_FFMPEG_PLUGIN} $<TARGET_FILE_DIR:fire_trt>)
  endif()

  if(BUILD_TESTS)
    add_executable(test_preprocess tests/test_preprocess.cpp)
    target_link_libraries(test_preprocess PRIVATE fire_core)
    add_test(NAME preprocess_gpu_vs_cpu COMMAND test_preprocess)
  endif()
endif()

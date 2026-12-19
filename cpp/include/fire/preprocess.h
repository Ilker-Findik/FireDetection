#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fire/letterbox.h"

namespace fire {

// One output column (or row) of OpenCV's 8-bit INTER_LINEAR resize: the two source taps and
// their 11-bit fixed-point weights, computed as in imgproc/src/resize.cpp (OpenCV 4.12).
// Column taps hold byte offsets into a BGR row, row taps hold row indices.
struct alignas(16) ResizeTap {
    int s0, s1, w0, w1;
};

std::vector<ResizeTap> make_resize_taps(int src_len, int dst_len, bool columns);

// Ultralytics LetterBox on the GPU in one kernel: bilinear resize identical to cv2.resize,
// pad 114, BGR to RGB, HWC to CHW, scale to 0..1.
class GpuPreprocessor {
public:
    GpuPreprocessor(int dst_w, int dst_h);
    ~GpuPreprocessor();
    GpuPreprocessor(const GpuPreprocessor&) = delete;
    GpuPreprocessor& operator=(const GpuPreprocessor&) = delete;

    // d_bgr: packed BGR8 frame in device memory. d_out: 3 x dst_h x dst_w floats.
    Letterbox run(const std::uint8_t* d_bgr, int src_w, int src_h, std::size_t pitch, float* d_out,
                  cudaStream_t stream);

private:
    int dst_w_, dst_h_;
    int src_w_ = 0, src_h_ = 0;  // geometry the tap tables were built for
    Letterbox lb_{};
    ResizeTap* d_cols_ = nullptr;
    ResizeTap* d_rows_ = nullptr;
    std::size_t cols_cap_ = 0, rows_cap_ = 0;
};

}  // namespace fire

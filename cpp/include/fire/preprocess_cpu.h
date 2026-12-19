#pragma once

#include <opencv2/core.hpp>

#include "fire/letterbox.h"

namespace fire {

// The CPU reference path, done the way Ultralytics does it: cv::resize INTER_LINEAR,
// cv::copyMakeBorder with 114, then BGR to RGB, HWC to CHW and scaling to 0..1.
class CpuPreprocessor {
public:
    CpuPreprocessor(int dst_w, int dst_h) : dst_w_(dst_w), dst_h_(dst_h) {}

    // out: 3 x dst_h x dst_w floats in host memory
    Letterbox run(const cv::Mat& bgr, float* out);

    // The padded BGR8 image of the last run, before the float conversion
    const cv::Mat& padded() const { return padded_; }

private:
    int dst_w_, dst_h_;
    cv::Mat resized_, padded_;
};

}  // namespace fire

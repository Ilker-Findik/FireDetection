#include "fire/preprocess_cpu.h"

#include <opencv2/imgproc.hpp>

namespace fire {

Letterbox CpuPreprocessor::run(const cv::Mat& bgr, float* out) {
    const Letterbox lb = make_letterbox(bgr.cols, bgr.rows, dst_w_, dst_h_);
    const cv::Mat* img = &bgr;
    if (lb.new_w != bgr.cols || lb.new_h != bgr.rows) {
        cv::resize(bgr, resized_, cv::Size(lb.new_w, lb.new_h), 0, 0, cv::INTER_LINEAR);
        img = &resized_;
    }
    // LetterBox rounds top/left down and bottom/right up, so the sides always add up
    const int bottom = dst_h_ - lb.new_h - lb.top;
    const int right = dst_w_ - lb.new_w - lb.left;
    cv::copyMakeBorder(*img, padded_, lb.top, bottom, lb.left, right, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));

    // same multiply-by-reciprocal as the CUDA kernel and torch on CUDA
    const float k = 1.0f / 255.0f;
    const size_t plane = static_cast<size_t>(dst_w_) * dst_h_;
    float* r = out;
    float* g = out + plane;
    float* b = out + 2 * plane;
    for (int y = 0; y < dst_h_; ++y) {
        const unsigned char* row = padded_.ptr<unsigned char>(y);
        const size_t base = static_cast<size_t>(y) * dst_w_;
        for (int x = 0; x < dst_w_; ++x) {
            b[base + x] = static_cast<float>(row[3 * x]) * k;
            g[base + x] = static_cast<float>(row[3 * x + 1]) * k;
            r[base + x] = static_cast<float>(row[3 * x + 2]) * k;
        }
    }
    return lb;
}

}  // namespace fire

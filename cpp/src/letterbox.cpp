#include "fire/letterbox.h"

#include <algorithm>
#include <cmath>

namespace fire {
namespace {

// Python's round(): half to even, which std::nearbyint gives in the default rounding mode
int py_round(double v) { return static_cast<int>(std::nearbyint(v)); }

}  // namespace

Letterbox make_letterbox(int src_w, int src_h, int dst_w, int dst_h) {
    Letterbox lb;
    lb.src_w = src_w;
    lb.src_h = src_h;
    lb.dst_w = dst_w;
    lb.dst_h = dst_h;

    double r = std::min(static_cast<double>(dst_h) / src_h, static_cast<double>(dst_w) / src_w);
    lb.new_w = std::max(py_round(src_w * r), 1);
    lb.new_h = std::max(py_round(src_h * r), 1);
    double dw = (dst_w - lb.new_w) / 2.0, dh = (dst_h - lb.new_h) / 2.0;
    lb.left = py_round(dw - 0.1);
    lb.top = py_round(dh - 0.1);

    // scale_boxes divides by new/src per axis. On CUDA tensors torch does that as a multiply
    // by the float reciprocal of the float gain, so the same is done here.
    lb.inv_gain_x = 1.0f / static_cast<float>(static_cast<double>(lb.new_w) / src_w);
    lb.inv_gain_y = 1.0f / static_cast<float>(static_cast<double>(lb.new_h) / src_h);
    return lb;
}

float unletterbox_x(const Letterbox& lb, float x) {
    return std::clamp((x - static_cast<float>(lb.left)) * lb.inv_gain_x, 0.0f, static_cast<float>(lb.src_w));
}

float unletterbox_y(const Letterbox& lb, float y) {
    return std::clamp((y - static_cast<float>(lb.top)) * lb.inv_gain_y, 0.0f, static_cast<float>(lb.src_h));
}

}  // namespace fire

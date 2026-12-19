#include <algorithm>
#include <cmath>
#include <vector>

#include "fire/preprocess.h"

namespace fire {
namespace {

// cvFloor for float
int cv_floor(float v) {
    int i = static_cast<int>(v);
    return i - (static_cast<float>(i) > v);
}

// saturate_cast<short>(w * INTER_RESIZE_COEF_SCALE): round half to even like cvRound
int fixed_weight(float w) { return static_cast<int>(std::lrintf(w * 2048.0f)); }

}  // namespace

std::vector<ResizeTap> make_resize_taps(int src_len, int dst_len, bool columns) {
    std::vector<ResizeTap> taps(static_cast<size_t>(dst_len));
    // cv::resize gets the scale as dst/src and inverts it, both in double
    double inv_scale = static_cast<double>(dst_len) / src_len;
    double scale = 1.0 / inv_scale;
    for (int d = 0; d < dst_len; ++d) {
        float f = static_cast<float>((d + 0.5) * scale - 0.5);
        int s = cv_floor(f);
        f -= static_cast<float>(s);
        if (columns) {
            // Columns past either edge use the edge pixel with weight 1. Rows keep their
            // fractional weight and only clamp the row index (resizeGeneric_Invoker).
            if (s < 0) {
                f = 0.f;
                s = 0;
            }
            if (s >= src_len - 1) {
                f = 0.f;
                s = src_len - 1;
            }
        }
        ResizeTap& t = taps[static_cast<size_t>(d)];
        t.s0 = std::clamp(s, 0, src_len - 1);
        t.s1 = std::clamp(s + 1, 0, src_len - 1);
        t.w0 = fixed_weight(1.0f - f);
        t.w1 = fixed_weight(f);
        if (columns) {
            t.s0 *= 3;
            t.s1 *= 3;
        }
    }
    return taps;
}

}  // namespace fire

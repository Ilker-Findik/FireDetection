#include "fire/postprocess.h"

#include <algorithm>
#include <numeric>

namespace fire {

std::vector<Detection> postprocess(const float* out, int channels, int anchors, const Letterbox& lb, int model_id,
                                   const NmsParams& p) {
    const int nc = channels - 4;
    std::vector<Detection> cand;
    for (int i = 0; i < anchors; ++i) {
        // best class only; the first maximum wins, as torch.max does
        float best = out[4 * anchors + i];
        int cls = 0;
        for (int c = 1; c < nc; ++c) {
            const float v = out[(4 + c) * anchors + i];
            if (v > best) {
                best = v;
                cls = c;
            }
        }
        if (!(best > p.conf)) continue;
        const float cx = out[i], cy = out[anchors + i];
        const float hw = out[2 * anchors + i] * 0.5f, hh = out[3 * anchors + i] * 0.5f;
        cand.push_back({cx - hw, cy - hh, cx + hw, cy + hh, best, cls, model_id});
    }

    // candidates stay in anchor order; stable sort keeps that order among equal scores
    std::vector<int> order(cand.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cand[a].score > cand[b].score; });
    if (static_cast<int>(order.size()) > p.max_nms) order.resize(static_cast<size_t>(p.max_nms));

    // class offset so boxes of different classes never overlap
    const size_t n = order.size();
    std::vector<float> x1(n), y1(n), x2(n), y2(n), area(n);
    for (size_t k = 0; k < n; ++k) {
        const Detection& d = cand[static_cast<size_t>(order[k])];
        const float off = static_cast<float>(d.cls) * p.max_wh;
        x1[k] = d.x1 + off;
        y1[k] = d.y1 + off;
        x2[k] = d.x2 + off;
        y2[k] = d.y2 + off;
        area[k] = (x2[k] - x1[k]) * (y2[k] - y1[k]);
    }

    std::vector<char> keep(n, 1);
    std::vector<Detection> result;
    for (size_t i = 0; i < n && static_cast<int>(result.size()) < p.max_det; ++i) {
        if (!keep[i]) continue;
        Detection d = cand[static_cast<size_t>(order[i])];
        d.x1 = unletterbox_x(lb, d.x1);
        d.y1 = unletterbox_y(lb, d.y1);
        d.x2 = unletterbox_x(lb, d.x2);
        d.y2 = unletterbox_y(lb, d.y2);
        result.push_back(d);
        for (size_t j = i + 1; j < n; ++j) {
            if (!keep[j]) continue;
            const float w = std::max(std::min(x2[i], x2[j]) - std::max(x1[i], x1[j]), 0.0f);
            const float h = std::max(std::min(y2[i], y2[j]) - std::max(y1[i], y1[j]), 0.0f);
            const float inter = w * h;
            if (inter / (area[i] + area[j] - inter) > p.iou) keep[j] = 0;
        }
    }
    return result;
}

}  // namespace fire

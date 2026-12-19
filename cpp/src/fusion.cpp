#include "fire/fusion.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>

namespace fire {
namespace {

// np.argsort(-scores, kind="stable")
std::vector<int> order_by_score(const std::vector<Detection>& d) {
    std::vector<int> order(d.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return d[a].score > d[b].score; });
    return order;
}

std::vector<Detection> gather(const std::vector<Detection>& d, const std::vector<int>& idx) {
    std::vector<Detection> out;
    out.reserve(idx.size());
    for (int i : idx) out.push_back(d[i]);
    return out;
}

float box_area(const Detection& b) {
    return std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
}

float intersection(const Detection& a, const Detection& b) {
    float x1 = std::max(a.x1, b.x1), y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2), y2 = std::min(a.y2, b.y2);
    return std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
}

// calculate_iou in main.py: areas are not clamped there
float iou(const Detection& a, const Detection& b) {
    float inter = intersection(a, b);
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    float uni = area_a + area_b - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

std::vector<Detection> nms_single_class(const std::vector<Detection>& d, float iou_thr) {
    std::vector<float> area(d.size());
    for (size_t i = 0; i < d.size(); ++i) area[i] = box_area(d[i]);

    std::vector<int> order = order_by_score(d), keep, rest;
    while (!order.empty()) {
        int i = order[0];
        keep.push_back(i);
        rest.clear();
        for (size_t t = 1; t < order.size(); ++t) {
            int j = order[t];
            float inter = intersection(d[i], d[j]);
            float uni = area[i] + area[j] - inter;
            float o = uni > 0.0f ? inter / uni : 0.0f;
            if (o <= iou_thr) rest.push_back(j);
        }
        order.swap(rest);
    }
    return gather(d, keep);
}

std::vector<Detection> containment_suppression(const std::vector<Detection>& d, const FusionParams& p) {
    std::vector<int> keep;
    for (int idx : order_by_score(d)) {
        int remove_idx = -1;
        bool suppressed = false;
        for (int kept : keep) {
            if (d[idx].cls != d[kept].cls) continue;
            float inter = intersection(d[idx], d[kept]);
            if (inter <= 0.0f) continue;

            float area_idx = box_area(d[idx]) + 1e-6f;
            float area_kept = box_area(d[kept]) + 1e-6f;
            if (inter / std::min(area_idx, area_kept) < p.ioa_thr) continue;

            float s = d[idx].score, sk = d[kept].score;
            if (s + p.score_margin < sk) {
                suppressed = true;
                break;
            }
            if (std::fabs(s - sk) <= p.score_margin) {
                if (d[idx].model_id < d[kept].model_id || area_idx >= area_kept) {
                    remove_idx = kept;
                } else {
                    suppressed = true;
                }
                break;
            }
            if (s > sk + p.score_margin) {
                remove_idx = kept;
                break;
            }
        }
        if (suppressed) continue;
        if (remove_idx >= 0) keep.erase(std::find(keep.begin(), keep.end(), remove_idx));
        keep.push_back(idx);
    }
    return gather(d, keep);
}

std::vector<Detection> filter_oversized_smoke(const std::vector<Detection>& d, int frame_w, int frame_h,
                                              int smoke_class_id, const FusionParams& p) {
    float frame_area = static_cast<float>(static_cast<double>(frame_h) * frame_w + 1e-6);
    std::vector<Detection> out;
    for (const Detection& b : d) {
        if (b.cls == smoke_class_id && box_area(b) / frame_area > p.max_smoke_area_ratio &&
            b.score < p.min_smoke_score)
            continue;
        out.push_back(b);
    }
    return out;
}

std::vector<Detection> resolve_fire_smoke(const std::vector<Detection>& d, const FusionParams& p) {
    std::vector<int> keep;
    for (int idx : order_by_score(d)) {
        bool suppressed = false;
        for (auto it = keep.begin(); it != keep.end(); ++it) {
            int kept = *it;
            if (d[idx].cls == d[kept].cls) continue;
            if (iou(d[idx], d[kept]) < p.cross_class_iou) continue;

            float s = d[idx].score, sk = d[kept].score;
            if (s > sk + 1e-6f || (std::fabs(s - sk) <= 1e-6f && d[idx].model_id < d[kept].model_id)) {
                keep.erase(it);
            } else {
                suppressed = true;
            }
            break;
        }
        if (!suppressed) keep.push_back(idx);
    }
    return gather(d, keep);
}

}  // namespace

std::vector<Detection> fuse_detections(const std::vector<Detection>& dets, int frame_w, int frame_h,
                                       int smoke_class_id, const FusionParams& p) {
    std::set<int> classes;  // ascending, like np.unique
    for (const Detection& d : dets) classes.insert(d.cls);

    std::vector<Detection> sel;
    for (int c : classes) {
        std::vector<Detection> same;
        for (const Detection& d : dets)
            if (d.cls == c) same.push_back(d);
        for (const Detection& d : nms_single_class(same, p.nms_iou)) sel.push_back(d);
    }

    sel = containment_suppression(sel, p);
    sel = filter_oversized_smoke(sel, frame_w, frame_h, smoke_class_id, p);
    return resolve_fire_smoke(sel, p);
}

}  // namespace fire

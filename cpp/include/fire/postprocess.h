#pragma once

#include <vector>

#include "fire/detection.h"
#include "fire/letterbox.h"

namespace fire {

// Ultralytics predict defaults (utils/__init__.py PREDICT_IOU, PREDICT_MAX_DET; nms.py).
struct NmsParams {
    float conf = 0.25f;
    float iou = 0.5f;
    int max_det = 1000;
    int max_nms = 30000;
    float max_wh = 7680.0f;
};

// Decode the raw head output (C x N floats, C = 4 + classes, boxes as cx, cy, w, h in input
// pixels), run class-aware NMS like non_max_suppression, and map the kept boxes back to the
// source frame like scale_boxes. Output is in descending score order.
std::vector<Detection> postprocess(const float* out, int channels, int anchors, const Letterbox& lb, int model_id,
                                   const NmsParams& p = {});

}  // namespace fire

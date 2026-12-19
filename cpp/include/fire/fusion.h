#pragma once

#include <vector>

#include "fire/detection.h"

namespace fire {

// Same defaults as fuse_detections in main.py.
struct FusionParams {
    float nms_iou = 0.45f;
    float ioa_thr = 0.75f;
    float score_margin = 0.03f;
    float max_smoke_area_ratio = 0.80f;
    float min_smoke_score = 0.70f;
    float cross_class_iou = 0.6f;
};

// C++ port of fuse_detections: class-wise NMS, containment suppression, oversized smoke
// filter, fire/smoke conflict. All arithmetic is float32, as in the numpy original, so the
// output matches it exactly, including order. smoke_class_id comes from the model metadata;
// a value that matches no class (e.g. -1) switches the smoke filter off.
std::vector<Detection> fuse_detections(const std::vector<Detection>& dets, int frame_w, int frame_h,
                                       int smoke_class_id, const FusionParams& p = {});

}  // namespace fire

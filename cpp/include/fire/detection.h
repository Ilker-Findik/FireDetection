#pragma once

namespace fire {

// Box corners are in original image pixels.
struct Detection {
    float x1, y1, x2, y2;
    float score;
    int cls;
    int model_id;  // 0 = detector A, 1 = detector B
};

}  // namespace fire

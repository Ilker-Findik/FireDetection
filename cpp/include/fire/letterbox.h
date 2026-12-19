#pragma once

namespace fire {

// Geometry of Ultralytics LetterBox (center=True, auto=False, scaleup=True) and of the matching
// scale_boxes call that maps boxes back to the source image.
struct Letterbox {
    int src_w = 0, src_h = 0;  // source frame
    int dst_w = 0, dst_h = 0;  // network input
    int new_w = 0, new_h = 0;  // resized frame inside the input
    int left = 0, top = 0;     // padding before the resized frame
    float inv_gain_x = 1.f, inv_gain_y = 1.f;
};

Letterbox make_letterbox(int src_w, int src_h, int dst_w, int dst_h);

// Inverse of the letterbox for one coordinate, clipped to the source frame like clip_boxes.
float unletterbox_x(const Letterbox& lb, float x);
float unletterbox_y(const Letterbox& lb, float y);

}  // namespace fire

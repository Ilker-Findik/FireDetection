// Golden test: fuse_detections must reproduce the Python output exactly, order included.
// The data file comes from scripts/dump_fusion_golden.py.
#include <cstdio>
#include <fstream>
#include <vector>

#include <nlohmann/json.hpp>

#include "fire/fusion.h"

using fire::Detection;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_fusion <fusion_golden.json>\n");
        return 2;
    }
    std::ifstream f(argv[1]);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    const auto data = nlohmann::json::parse(f);

    int failed = 0, total = 0, boxes = 0;
    for (const auto& c : data["cases"]) {
        std::vector<Detection> in;
        for (const auto& r : c["inputs"])
            in.push_back({r[0].get<float>(), r[1].get<float>(), r[2].get<float>(), r[3].get<float>(),
                          r[4].get<float>(), r[5].get<int>(), r[6].get<int>()});

        const auto out = fire::fuse_detections(in, c["frame_w"].get<int>(), c["frame_h"].get<int>(),
                                               c["smoke_class_id"].get<int>());
        const auto& want = c["outputs"];
        bool ok = out.size() == want.size();
        for (size_t i = 0; ok && i < out.size(); ++i) {
            const auto& w = want[i];
            ok = out[i].x1 == w[0].get<float>() && out[i].y1 == w[1].get<float>() &&
                 out[i].x2 == w[2].get<float>() && out[i].y2 == w[3].get<float>() &&
                 out[i].score == w[4].get<float>() && out[i].cls == w[5].get<int>();
        }
        ++total;
        boxes += static_cast<int>(want.size());
        if (!ok) {
            ++failed;
            std::fprintf(stderr, "MISMATCH %s: got %zu boxes, want %zu\n",
                         c["name"].get<std::string>().c_str(), out.size(), want.size());
        }
    }
    std::printf("%d/%d cases match (%d expected output boxes)\n", total - failed, total, boxes);
    return failed == 0 && total > 0 ? 0 : 1;
}

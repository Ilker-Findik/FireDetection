// Two-detector fire and smoke pipeline on TensorRT: letterbox on the GPU, two engines, NMS,
// then the same fusion as main.py. Writes an annotated video, per-stage latency (median, p99)
// and, optionally, every frame's detections for comparison with the Python pipeline.

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "fire/cuda_check.h"
#include "fire/fusion.h"
#include "fire/model_meta.h"
#include "fire/postprocess.h"
#include "fire/preprocess.h"
#include "fire/preprocess_cpu.h"
#include "fire/trt_engine.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using fire::Detection;

namespace {

struct Args {
    std::string source, out, engine_a, engine_b, precision, preprocess = "gpu", json, dump, overlay_text;
    int warmup = 50, min_frames = 500, max_frames = 0, streams = 1;
    float conf = 0.25f;
    bool show = false, overlay_set = false, cuda_graph = false;
};

void usage() {
    std::cerr << "usage: fire_trt --source <video|image dir> --engine-a <a.engine> --engine-b <b.engine>\n"
                 "                --precision <fp32|fp16|int8> [--out annotated.mp4] [--json latency.json]\n"
                 "                [--dump detections.jsonl] [--preprocess gpu|cpu] [--warmup 50]\n"
                 "                [--min-frames 500] [--max-frames N] [--conf 0.25] [--show] [--overlay-text TEXT]\n"
                 "                [--streams 1|2] [--cuda-graph]\n"
                 "--streams 2 runs detector B on a second CUDA stream; --cuda-graph replays the GPU work of a frame\n"
                 "from one captured CUDA graph; both need --preprocess gpu\n"
                 "--show plays a video in a window at its own frame rate (q or Esc quits) and does not replay it\n"
                 "--overlay-text replaces the latency caption of --show and --out; an empty text draws none\n";
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--show") {
            a.show = true;
            continue;
        }
        if (k == "--cuda-graph") {
            a.cuda_graph = true;
            continue;
        }
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
        const std::string v = argv[++i];
        if (k == "--source") a.source = v;
        else if (k == "--out") a.out = v;
        else if (k == "--engine-a") a.engine_a = v;
        else if (k == "--engine-b") a.engine_b = v;
        else if (k == "--precision") a.precision = v;
        else if (k == "--preprocess") a.preprocess = v;
        else if (k == "--json") a.json = v;
        else if (k == "--dump") a.dump = v;
        else if (k == "--warmup") a.warmup = std::stoi(v);
        else if (k == "--min-frames") a.min_frames = std::stoi(v);
        else if (k == "--max-frames") a.max_frames = std::stoi(v);
        else if (k == "--conf") a.conf = std::stof(v);
        else if (k == "--streams") a.streams = std::stoi(v);
        else if (k == "--overlay-text") {
            a.overlay_text = v;
            a.overlay_set = true;
        }
        else throw std::runtime_error("unknown option " + k);
    }
    if (a.source.empty() || a.engine_a.empty() || a.engine_b.empty() || a.precision.empty())
        throw std::runtime_error("--source, --engine-a, --engine-b and --precision are required");
    if (a.preprocess != "gpu" && a.preprocess != "cpu") throw std::runtime_error("--preprocess must be gpu or cpu");
    if (a.streams != 1 && a.streams != 2) throw std::runtime_error("--streams must be 1 or 2");
    if ((a.streams == 2 || a.cuda_graph) && a.preprocess != "gpu")
        throw std::runtime_error("--streams 2 and --cuda-graph need --preprocess gpu");
    if (a.show) a.min_frames = 0;  // one pass only
    return a;
}

// numpy.percentile with the default linear interpolation
double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = q / 100.0 * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx)), hi = static_cast<size_t>(std::ceil(idx));
    return v[lo] + (v[hi] - v[lo]) * (idx - static_cast<double>(lo));
}

double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Frames from a video file or from the images of a directory (sorted by name).
class FrameSource {
public:
    explicit FrameSource(const std::string& path) {
        if (fs::is_directory(path)) {
            for (const auto& e : fs::directory_iterator(path)) {
                std::string ext = e.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") files_.push_back(e.path());
            }
            std::sort(files_.begin(), files_.end());
            if (files_.empty()) throw std::runtime_error("no images in " + path);
        } else {
            if (!cap_.open(path, cv::CAP_FFMPEG)) throw std::runtime_error("cannot open video " + path);
            video_ = true;
        }
    }
    bool is_video() const { return video_; }
    double fps() const { return video_ ? cap_.get(cv::CAP_PROP_FPS) : 0.0; }
    // Reads into `frame`, reusing its memory when the size matches. Returns false at the end.
    bool read(cv::Mat& frame, std::string& name) {
        if (video_) {
            name.clear();
            return cap_.read(frame);
        }
        if (next_ >= files_.size()) return false;
        name = files_[next_].filename().string();
        frame = cv::imread(files_[next_++].string(), cv::IMREAD_COLOR);
        if (frame.empty()) throw std::runtime_error("cannot read " + name);
        return true;
    }
    bool rewind() { return video_ && cap_.set(cv::CAP_PROP_POS_FRAMES, 0); }

private:
    bool video_ = false;
    cv::VideoCapture cap_;
    std::vector<fs::path> files_;
    size_t next_ = 0;
};

// Pinned host buffer that grows when needed
struct PinnedBuffer {
    void* ptr = nullptr;
    size_t size = 0;
    void ensure(size_t n) {
        if (n <= size) return;
        if (ptr) CUDA_CHECK(cudaFreeHost(ptr));
        CUDA_CHECK(cudaMallocHost(&ptr, n));
        size = n;
    }
    ~PinnedBuffer() {
        if (ptr) cudaFreeHost(ptr);
    }
};

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t size = 0;
    void ensure(size_t n) {
        if (n <= size) return;
        if (ptr) CUDA_CHECK(cudaFree(ptr));
        CUDA_CHECK(cudaMalloc(&ptr, n));
        size = n;
    }
    ~DeviceBuffer() {
        if (ptr) cudaFree(ptr);
    }
};

// Adler-32 of the decoded frame (zlib.adler32 in Python), to check both pipelines saw the same pixels
std::uint32_t adler32(const unsigned char* p, size_t n) {
    std::uint32_t a = 1, b = 0;
    while (n > 0) {
        const size_t chunk = std::min<size_t>(n, 5552);
        for (size_t i = 0; i < chunk; ++i) {
            a += p[i];
            b += a;
        }
        a %= 65521;
        b %= 65521;
        p += chunk;
        n -= chunk;
    }
    return (b << 16) | a;
}

nlohmann::json dets_json(const std::vector<Detection>& dets) {
    nlohmann::json a = nlohmann::json::array();
    for (const auto& d : dets) a.push_back({d.x1, d.y1, d.x2, d.y2, d.score, d.cls});
    return a;
}

// Same drawing as draw() in main.py: boxes with filled labels and an optional caption in the
// top-left corner. Line width and text size follow the frame width. A label that would leave the
// frame or cover the caption goes inside its box, at the top left.
void draw(cv::Mat& img, const std::vector<Detection>& dets, const fire::ModelMeta& meta, int smoke_id,
          const std::string& caption) {
    const double s = img.cols / 1280.0;
    const int thick = std::max(2, static_cast<int>(std::lround(4 * s)));
    const int font = cv::FONT_HERSHEY_SIMPLEX, font_thick = std::max(1, static_cast<int>(std::lround(2 * s)));
    const double font_scale = 1.25 * s;
    const int pad = std::max(2, static_cast<int>(std::lround(6 * s)));
    cv::Rect cap;  // empty without a caption
    cv::Size cs;
    if (!caption.empty()) {
        int cbase = 0;
        cs = cv::getTextSize(caption, font, font_scale, font_thick, &cbase);
        cap = cv::Rect(0, 0, cs.width + 2 * pad, cs.height + cbase + 2 * pad);
    }
    const cv::Scalar smoke_color(255, 200, 0), fire_color(0, 0, 255);  // BGR: light blue, red
    for (const auto& d : dets) {
        const bool smoke = d.cls == smoke_id;
        const cv::Scalar color = smoke ? smoke_color : fire_color;
        const cv::Scalar ink = smoke ? cv::Scalar(0, 0, 0) : cv::Scalar(255, 255, 255);
        const int x1 = static_cast<int>(d.x1), y1 = static_cast<int>(d.y1);
        cv::rectangle(img, {x1, y1}, {static_cast<int>(d.x2), static_cast<int>(d.y2)}, color, thick);
        char text[64];
        std::snprintf(text, sizeof(text), "%s: %.2f", meta.names.at(d.cls).c_str(), d.score);
        int base = 0;
        const cv::Size ts = cv::getTextSize(text, font, font_scale, font_thick, &base);
        const int lw = ts.width + 2 * pad, lh = ts.height + base + 2 * pad;
        cv::Rect lab(std::min(std::max(x1, 0), img.cols - lw), y1 - lh, lw, lh);  // above the box
        if (lab.y < 0 || (lab & cap).area() > 0) {
            lab.y = std::max(y1, 0);  // inside the box
            if ((lab & cap).area() > 0) lab.y = cap.y + cap.height;
        }
        cv::rectangle(img, lab, color, cv::FILLED);
        cv::putText(img, text, {lab.x + pad, lab.y + pad + ts.height}, font, font_scale, ink, font_thick, cv::LINE_AA);
    }
    if (!caption.empty()) {
        cv::rectangle(img, cap, cv::Scalar(0, 0, 0), cv::FILLED);
        cv::putText(img, caption, {pad, pad + cs.height}, font, font_scale, cv::Scalar(255, 255, 255), font_thick,
                    cv::LINE_AA);
    }
}

struct Stage {
    const char* name;
    std::vector<double> ms;
};

}  // namespace

int main(int argc, char** argv) {
    Args args;
    try {
        args = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        usage();
        return 2;
    }

    try {
        fire::TrtEngine eng_a(args.engine_a), eng_b(args.engine_b);
        const fire::ModelMeta meta_a = fire::load_model_meta(args.engine_a);
        const fire::ModelMeta meta_b = fire::load_model_meta(args.engine_b);
        if (meta_a.names != meta_b.names) throw std::runtime_error("detectors A and B have different class names");
        const int nc = static_cast<int>(meta_a.names.size());
        if (eng_a.output_channels() != 4 + nc || eng_b.output_channels() != 4 + nc)
            throw std::runtime_error("engine output channels do not match the class names");
        const int smoke_id = fire::class_id(meta_a, "smoke");
        if (smoke_id < 0) throw std::runtime_error("no class named 'smoke' in the model metadata");
        std::cout << "A: " << eng_a.describe() << "\nB: " << eng_b.describe() << "\n";

        FrameSource src(args.source);
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        constexpr int kEvents = 6;
        cudaEvent_t ev[kEvents];
        for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
        cudaStream_t stream_b = nullptr;  // detector B with --streams 2
        cudaEvent_t ev_fork, ev_join;
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
        if (args.streams == 2) CUDA_CHECK(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking));

        fire::GpuPreprocessor gpu_a(eng_a.input_w(), eng_a.input_h()), gpu_b(eng_b.input_w(), eng_b.input_h());
        fire::CpuPreprocessor cpu_a(eng_a.input_w(), eng_a.input_h()), cpu_b(eng_b.input_w(), eng_b.input_h());
        const bool gpu_pre = args.preprocess == "gpu";
        const size_t in_a_bytes = sizeof(float) * 3 * eng_a.input_w() * eng_a.input_h();
        const size_t in_b_bytes = sizeof(float) * 3 * eng_b.input_w() * eng_b.input_h();
        const size_t out_a_n = static_cast<size_t>(eng_a.output_channels()) * eng_a.output_anchors();
        const size_t out_b_n = static_cast<size_t>(eng_b.output_channels()) * eng_b.output_anchors();

        PinnedBuffer h_frame, h_in_a, h_in_b, h_out_a, h_out_b;
        DeviceBuffer d_frame;
        h_out_a.ensure(out_a_n * sizeof(float));
        h_out_b.ensure(out_b_n * sizeof(float));
        if (!gpu_pre) {
            h_in_a.ensure(in_a_bytes);
            h_in_b.ensure(in_b_bytes);
        }
        fire::NmsParams nms;
        nms.conf = args.conf;

        // With --streams 2 or --cuda-graph the GPU work of a frame is timed as one stage, because the two
        // detectors overlap or run inside one graph. One stream without a graph keeps the per-stage events.
        const bool one_gpu_stage = gpu_pre && (args.streams == 2 || args.cuda_graph);
        // GPU work of one frame with GPU preprocessing, in the order of the per-stage path. With two streams,
        // detector B's letterbox, engine and output copy run on stream_b between a fork after the upload and a
        // join before the end.
        auto enqueue_frame = [&](size_t bytes, int w, int h, size_t pitch, fire::Letterbox& la, fire::Letterbox& lb) {
            const auto* d = static_cast<const std::uint8_t*>(d_frame.ptr);
            CUDA_CHECK(cudaMemcpyAsync(d_frame.ptr, h_frame.ptr, bytes, cudaMemcpyHostToDevice, stream));
            cudaStream_t sb = stream;
            if (stream_b) {
                CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_b, ev_fork, 0));
                sb = stream_b;
            }
            la = gpu_a.run(d, w, h, pitch, eng_a.input(), stream);
            lb = gpu_b.run(d, w, h, pitch, eng_b.input(), sb);
            eng_a.enqueue(stream);
            eng_b.enqueue(sb);
            CUDA_CHECK(cudaMemcpyAsync(h_out_a.ptr, eng_a.output(), out_a_n * sizeof(float), cudaMemcpyDeviceToHost,
                                       stream));
            CUDA_CHECK(cudaMemcpyAsync(h_out_b.ptr, eng_b.output(), out_b_n * sizeof(float), cudaMemcpyDeviceToHost, sb));
            if (stream_b) {
                CUDA_CHECK(cudaEventRecord(ev_join, stream_b));
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
            }
        };
        // A captured graph holds the buffer addresses and the frame geometry; any change needs a new capture.
        struct GraphKey {
            const void* h_frame;
            const void* d_frame;
            int w, h;
            size_t pitch;
            bool operator==(const GraphKey& o) const {
                return h_frame == o.h_frame && d_frame == o.d_frame && w == o.w && h == o.h && pitch == o.pitch;
            }
        };
        cudaGraphExec_t graph_exec = nullptr;
        GraphKey graph_key{};
        fire::Letterbox graph_lb_a{}, graph_lb_b{};
        int graph_captures = 0;

        cv::VideoWriter writer;
        std::ofstream dump;
        if (!args.dump.empty()) {
            dump.open(args.dump);
            if (!dump) throw std::runtime_error("cannot write " + args.dump);
        }

        std::vector<Stage> stages = {{"decode", {}},    {"upload", {}},      {"preprocess", {}},
                                     {"infer_a", {}},   {"infer_b", {}},     {"download", {}},
                                     {"postprocess", {}}, {"fusion", {}},    {"end_to_end", {}}};
        if (one_gpu_stage)
            stages = {{"decode", {}}, {"gpu", {}}, {"postprocess", {}}, {"fusion", {}}, {"end_to_end", {}}};
        std::vector<double> recent;  // end-to-end of the last frames, for the overlay
        std::string upper = args.precision;
        std::transform(upper.begin(), upper.end(), upper.begin(), [](unsigned char c) { return std::toupper(c); });

        cv::Mat frame;
        std::string name;
        int frame_idx = 0, measured = 0, src_w = 0, src_h = 0;
        bool first_pass = true;
        auto next_show = Clock::now();
        const std::string window = "fire_trt - TensorRT " + upper + " (q to quit)";
        for (;;) {
            if (args.max_frames > 0 && frame_idx >= args.max_frames) break;
            const auto td0 = Clock::now();
            if (!src.read(frame, name)) {
                // a short video is replayed until enough frames are measured; outputs keep the first pass only
                if (measured < args.min_frames && src.rewind() && src.read(frame, name)) {
                    first_pass = false;
                } else {
                    break;
                }
            }
            // keep the frame in pinned memory; the decoder writes into it directly when the size is unchanged
            const size_t frame_bytes = frame.total() * frame.elemSize();
            if (frame.data != h_frame.ptr) {
                if (frame.type() != CV_8UC3 || !frame.isContinuous()) throw std::runtime_error("expected BGR8 frames");
                h_frame.ensure(frame_bytes);
                std::memcpy(h_frame.ptr, frame.data, frame_bytes);
                frame = cv::Mat(frame.rows, frame.cols, CV_8UC3, h_frame.ptr);
            }
            const auto td1 = Clock::now();
            src_w = frame.cols;
            src_h = frame.rows;

            // ---- timed pipeline: frame in host memory to fused detections in host memory ----
            const auto t0 = Clock::now();
            fire::Letterbox lb_a, lb_b;
            double pre_cpu_ms = 0.0;
            if (one_gpu_stage) {
                d_frame.ensure(frame_bytes);
                const GraphKey key{h_frame.ptr, d_frame.ptr, src_w, src_h, frame.step};
                CUDA_CHECK(cudaEventRecord(ev[0], stream));
                if (args.cuda_graph && graph_exec && key == graph_key) {
                    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
                    lb_a = graph_lb_a;
                    lb_b = graph_lb_b;
                } else {
                    enqueue_frame(frame_bytes, src_w, src_h, frame.step, lb_a, lb_b);
                }
                CUDA_CHECK(cudaEventRecord(ev[5], stream));
                CUDA_CHECK(cudaEventSynchronize(ev[5]));
                if (args.cuda_graph && !(graph_exec && key == graph_key)) {
                    // First frame or new geometry: the frame above ran without a graph, which also gives TensorRT
                    // its enqueueV3 before capture and the letterbox its tap tables. Capture the same work now.
                    if (graph_exec) CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
                    cudaGraph_t graph;
                    fire::Letterbox ca, cb;
                    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                    enqueue_frame(frame_bytes, src_w, src_h, frame.step, ca, cb);
                    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
                    CUDA_CHECK(cudaGraphDestroy(graph));
                    graph_key = key;
                    graph_lb_a = ca;
                    graph_lb_b = cb;
                    ++graph_captures;
                }
            } else {
                // one stream, no graph: per-stage events
                if (gpu_pre) {
                    d_frame.ensure(frame_bytes);
                    CUDA_CHECK(cudaEventRecord(ev[0], stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_frame.ptr, h_frame.ptr, frame_bytes, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaEventRecord(ev[1], stream));
                    const auto* d = static_cast<const std::uint8_t*>(d_frame.ptr);
                    lb_a = gpu_a.run(d, src_w, src_h, frame.step, eng_a.input(), stream);
                    lb_b = gpu_b.run(d, src_w, src_h, frame.step, eng_b.input(), stream);
                    CUDA_CHECK(cudaEventRecord(ev[2], stream));
                } else {
                    const auto tp0 = Clock::now();
                    lb_a = cpu_a.run(frame, static_cast<float*>(h_in_a.ptr));
                    lb_b = cpu_b.run(frame, static_cast<float*>(h_in_b.ptr));
                    pre_cpu_ms = ms_since(tp0, Clock::now());
                    CUDA_CHECK(cudaEventRecord(ev[0], stream));
                    CUDA_CHECK(cudaMemcpyAsync(eng_a.input(), h_in_a.ptr, in_a_bytes, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(eng_b.input(), h_in_b.ptr, in_b_bytes, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaEventRecord(ev[1], stream));
                    CUDA_CHECK(cudaEventRecord(ev[2], stream));
                }
                eng_a.enqueue(stream);
                CUDA_CHECK(cudaEventRecord(ev[3], stream));
                eng_b.enqueue(stream);
                CUDA_CHECK(cudaEventRecord(ev[4], stream));
                CUDA_CHECK(cudaMemcpyAsync(h_out_a.ptr, eng_a.output(), out_a_n * sizeof(float), cudaMemcpyDeviceToHost,
                                           stream));
                CUDA_CHECK(cudaMemcpyAsync(h_out_b.ptr, eng_b.output(), out_b_n * sizeof(float), cudaMemcpyDeviceToHost,
                                           stream));
                CUDA_CHECK(cudaEventRecord(ev[5], stream));
                CUDA_CHECK(cudaEventSynchronize(ev[5]));
            }

            const auto tq0 = Clock::now();
            std::vector<Detection> dets_a = fire::postprocess(static_cast<const float*>(h_out_a.ptr),
                                                              eng_a.output_channels(), eng_a.output_anchors(), lb_a, 0, nms);
            std::vector<Detection> dets_b = fire::postprocess(static_cast<const float*>(h_out_b.ptr),
                                                              eng_b.output_channels(), eng_b.output_anchors(), lb_b, 1, nms);
            const auto tq1 = Clock::now();
            std::vector<Detection> all = dets_a;
            all.insert(all.end(), dets_b.begin(), dets_b.end());
            const std::vector<Detection> fused = fire::fuse_detections(all, src_w, src_h, smoke_id);
            const auto t1 = Clock::now();
            // ---- end of timed pipeline ----

            const double e2e = ms_since(t0, t1);
            if (frame_idx >= args.warmup) {
                if (one_gpu_stage) {
                    float gpu_ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev[0], ev[5]));
                    const double vals[] = {ms_since(td0, td1), gpu_ms, ms_since(tq0, tq1), ms_since(tq1, t1), e2e};
                    for (size_t i = 0; i < stages.size(); ++i) stages[i].ms.push_back(vals[i]);
                } else {
                    float e[kEvents - 1];
                    for (int i = 0; i < kEvents - 1; ++i) CUDA_CHECK(cudaEventElapsedTime(&e[i], ev[i], ev[i + 1]));
                    const double vals[] = {ms_since(td0, td1), e[0], gpu_pre ? static_cast<double>(e[1]) : pre_cpu_ms,
                                           e[2], e[3], e[4], ms_since(tq0, tq1), ms_since(tq1, t1), e2e};
                    for (size_t i = 0; i < stages.size(); ++i) stages[i].ms.push_back(vals[i]);
                }
                ++measured;
            }

            if (first_pass) {
                if (dump.is_open()) {
                    nlohmann::json j = {{"frame", frame_idx}, {"w", src_w}, {"h", src_h},
                                        {"adler32", adler32(frame.data, frame_bytes)}, {"a", dets_json(dets_a)},
                                        {"b", dets_json(dets_b)}, {"fused", dets_json(fused)}};
                    if (!name.empty()) j["file"] = name;
                    dump << j.dump() << "\n";
                }
                if ((!args.out.empty() || args.show) && src.is_video()) {
                    recent.push_back(e2e);
                    if (recent.size() > 30) recent.erase(recent.begin());
                    const double med = percentile(recent, 50.0);
                    char label[128];
                    std::snprintf(label, sizeof(label), "TensorRT %s  %.1f ms/frame  %.0f FPS", upper.c_str(), med,
                                  1000.0 / med);
                    cv::Mat vis = frame.clone();
                    draw(vis, fused, meta_a, smoke_id, args.overlay_set ? args.overlay_text : std::string(label));
                    const double fps = src.fps() > 0 ? src.fps() : 30.0;
                    if (!args.out.empty()) {
                        if (!writer.isOpened() &&
                            !writer.open(args.out, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, vis.size()))
                            throw std::runtime_error("cannot write " + args.out);
                        writer.write(vis);
                    }
                    if (args.show) {
                        // hold each frame until its time at the source frame rate
                        next_show += std::chrono::microseconds(static_cast<long long>(1e6 / fps));
                        cv::imshow(window, vis);
                        const auto now = Clock::now();
                        const int wait = now < next_show
                            ? std::max(1, static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(next_show - now).count()))
                            : 1;
                        if (now > next_show) next_show = now;
                        const int key = cv::waitKey(wait);
                        if (key == 'q' || key == 27) break;
                    }
                }
            }
            ++frame_idx;
        }
        writer.release();

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        int drv = 0, rt = 0;
        cudaDriverGetVersion(&drv);
        cudaRuntimeGetVersion(&rt);

        std::printf("\n%d frames, %d warmup, %d measured, %dx%d, preprocess %s, %s, %d stream(s)%s\n", frame_idx,
                    args.warmup, measured, src_w, src_h, args.preprocess.c_str(), upper.c_str(), args.streams,
                    args.cuda_graph ? ", CUDA graph" : "");
        std::printf("%-12s %10s %10s %10s\n", "stage", "median ms", "p99 ms", "mean ms");
        nlohmann::json js_stages;
        for (const auto& s : stages) {
            double mean = 0.0;
            for (double v : s.ms) mean += v;
            mean = s.ms.empty() ? 0.0 : mean / static_cast<double>(s.ms.size());
            const double med = percentile(s.ms, 50.0), p99 = percentile(s.ms, 99.0);
            std::printf("%-12s %10.3f %10.3f %10.3f\n", s.name, med, p99, mean);
            js_stages[s.name] = {{"median_ms", med}, {"p99_ms", p99}, {"mean_ms", mean}};
        }

        if (!args.json.empty()) {
            nlohmann::json j = {
                {"pipeline", "cpp_tensorrt"},
                {"precision", args.precision},
                {"preprocess", args.preprocess},
                {"streams", args.streams},
                {"cuda_graph", args.cuda_graph},
                {"graph_captures", graph_captures},
                {"source", fs::path(args.source).filename().string()},
                {"frame_size", {src_w, src_h}},
                {"frames_total", frame_idx},
                {"warmup", args.warmup},
                {"frames_measured", measured},
                {"conf", args.conf},
                {"engines",
                 {{"a", {{"file", fs::path(args.engine_a).filename().string()}, {"io", eng_a.describe()}, {"onnx", meta_a.onnx}}},
                  {"b", {{"file", fs::path(args.engine_b).filename().string()}, {"io", eng_b.describe()}, {"onnx", meta_b.onnx}}}}},
                {"stages_ms", js_stages},
                {"timing",
                 std::string("end_to_end: frame in host memory to fused detections in host memory, excluding decode, "
                             "drawing and encoding; ") +
                     (one_gpu_stage ? "gpu: upload to outputs in host memory, cudaEvents around all GPU work"
                                    : "GPU stages from cudaEvents on one stream") +
                     ", CPU stages from steady_clock"},
                {"env",
                 {{"gpu", prop.name},
                  {"cuda_runtime", rt},
                  {"cuda_driver_api", drv},
                  {"tensorrt", getInferLibVersion()},
                  {"opencv", CV_VERSION}}}};
            fs::path out(args.json);
            if (out.has_parent_path()) fs::create_directories(out.parent_path());
            std::ofstream(out) << j.dump(2) << "\n";
            std::cout << "wrote " << args.json << "\n";
        }

        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        for (auto& e : ev) cudaEventDestroy(e);
        cudaEventDestroy(ev_fork);
        cudaEventDestroy(ev_join);
        if (stream_b) cudaStreamDestroy(stream_b);
        cudaStreamDestroy(stream);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}

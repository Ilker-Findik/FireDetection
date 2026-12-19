// Compares the CUDA letterbox kernel with the OpenCV CPU path, value for value.
// usage: test_preprocess [image_dir [max_images]]
//        test_preprocess --dump <out_dir> <image>...   writes <stem>_<size>.bin (float32 CHW, GPU path)
//        for scripts/check_preprocess.py, which compares them with the Ultralytics input tensor

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "fire/cuda_check.h"
#include "fire/preprocess.h"
#include "fire/preprocess_cpu.h"

namespace fs = std::filesystem;

namespace {

struct Totals {
    long long cases = 0, bad_cases = 0, values = 0, bad_values = 0;
    float max_diff = 0.f;
};

fire::Letterbox run_gpu(const cv::Mat& img, int size, std::vector<float>& out) {
    fire::GpuPreprocessor gpu(size, size);
    const size_t n = static_cast<size_t>(3) * size * size;
    out.resize(n);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    unsigned char* d_img = nullptr;
    float* d_out = nullptr;
    const size_t bytes = img.total() * img.elemSize();
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_img), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_img, img.data, bytes, cudaMemcpyHostToDevice));
    const fire::Letterbox lb_gpu = gpu.run(d_img, img.cols, img.rows, img.step, d_out, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_img);
    cudaFree(d_out);
    cudaStreamDestroy(stream);
    return lb_gpu;
}

void compare(const cv::Mat& img, int size, const std::string& label, Totals& t) {
    fire::CpuPreprocessor cpu(size, size);
    const size_t n = static_cast<size_t>(3) * size * size;
    std::vector<float> ref(n), got;
    const fire::Letterbox lb_cpu = cpu.run(img, ref.data());
    const fire::Letterbox lb_gpu = run_gpu(img, size, got);

    long long bad = 0;
    float worst = 0.f;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
            ++bad;
            worst = std::max(worst, std::fabs(ref[i] - got[i]));
        }
    }
    const bool geom_ok = lb_cpu.new_w == lb_gpu.new_w && lb_cpu.new_h == lb_gpu.new_h && lb_cpu.left == lb_gpu.left &&
                         lb_cpu.top == lb_gpu.top;
    ++t.cases;
    t.values += static_cast<long long>(n);
    t.bad_values += bad;
    t.max_diff = std::max(t.max_diff, worst);
    if (bad || !geom_ok) {
        ++t.bad_cases;
        std::printf("MISMATCH %s -> %d: %lld of %zu values differ, max %.6g (x255 = %.3f)%s\n", label.c_str(), size,
                    bad, n, worst, worst * 255.0, geom_ok ? "" : ", geometry differs");
    }
}

}  // namespace

int dump(int argc, char** argv) {
    const fs::path out_dir = argv[2];
    fs::create_directories(out_dir);
    std::vector<float> buf;
    for (int i = 3; i < argc; ++i) {
        const cv::Mat img = cv::imread(argv[i], cv::IMREAD_COLOR);
        if (img.empty()) throw std::runtime_error(std::string("cannot read ") + argv[i]);
        for (int s : {640, 416}) {
            run_gpu(img, s, buf);
            const fs::path f = out_dir / (fs::path(argv[i]).stem().string() + "_" + std::to_string(s) + ".bin");
            std::ofstream os(f, std::ios::binary);
            os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
            if (!os) throw std::runtime_error("cannot write " + f.string());
        }
    }
    std::printf("wrote %d images x 2 sizes to %s\n", argc - 3, out_dir.string().c_str());
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc > 2 && std::string(argv[1]) == "--dump") return dump(argc, argv);
        Totals t;
        std::mt19937 rng(0);
        std::vector<std::pair<int, int>> sizes = {{1920, 1080}, {1280, 720}, {640, 480}, {3840, 2160}, {854, 480},
                                                  {720, 1280},  {1000, 563}, {333, 777}, {100, 60},    {641, 359},
                                                  {2000, 1500}, {640, 640},  {416, 416}, {1, 1},       {7, 3000}};
        std::uniform_int_distribution<int> dim(16, 2500);
        for (int i = 0; i < 40; ++i) sizes.emplace_back(dim(rng), dim(rng));
        for (const auto& [w, h] : sizes) {
            cv::Mat img(h, w, CV_8UC3);
            cv::randu(img, cv::Scalar::all(0), cv::Scalar::all(256));
            for (int s : {640, 416}) compare(img, s, "random " + std::to_string(w) + "x" + std::to_string(h), t);
        }
        const long long random_cases = t.cases;

        if (argc > 1) {
            const size_t max_images = argc > 2 ? static_cast<size_t>(std::stoul(argv[2])) : 200;
            std::vector<fs::path> files;
            for (const auto& e : fs::directory_iterator(argv[1]))
                if (e.path().extension() == ".jpg" || e.path().extension() == ".png") files.push_back(e.path());
            std::sort(files.begin(), files.end());
            if (files.size() > max_images) files.resize(max_images);
            for (const auto& f : files) {
                const cv::Mat img = cv::imread(f.string(), cv::IMREAD_COLOR);
                if (img.empty()) throw std::runtime_error("cannot read " + f.string());
                for (int s : {640, 416}) compare(img, s, f.filename().string(), t);
            }
        }

        std::printf("%lld/%lld letterbox cases identical (%lld random, %lld images), %lld/%lld values differ, max diff %g\n",
                    t.cases - t.bad_cases, t.cases, random_cases, t.cases - random_cases, t.bad_values, t.values,
                    t.max_diff);
        return t.bad_cases ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}

#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <memory>
#include <string>

namespace fire {

// A deserialized TensorRT engine with one float input (1x3xHxW) and one float output
// (1xCxN, the raw Ultralytics detect head: 4 box values then one score per class).
class TrtEngine {
public:
    explicit TrtEngine(const std::string& engine_path);
    ~TrtEngine();
    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    void enqueue(cudaStream_t stream);  // enqueueV3

    float* input() const { return d_input_; }
    float* output() const { return d_output_; }
    int input_w() const { return in_w_; }
    int input_h() const { return in_h_; }
    int output_channels() const { return out_c_; }
    int output_anchors() const { return out_n_; }
    std::string describe() const;

private:
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    std::string in_name_, out_name_;
    int in_w_ = 0, in_h_ = 0, out_c_ = 0, out_n_ = 0;
    float* d_input_ = nullptr;
    float* d_output_ = nullptr;
};

}  // namespace fire

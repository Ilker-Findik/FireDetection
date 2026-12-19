#include "fire/trt_engine.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "fire/cuda_check.h"

namespace fire {

namespace {

// TensorRT keeps one logger per process, so all engines share this one
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << msg << "\n";
    }
};

Logger& logger() {
    static Logger instance;
    return instance;
}

std::string dims_str(const nvinfer1::Dims& d) {
    std::ostringstream s;
    s << "(";
    for (int i = 0; i < d.nbDims; ++i) s << (i ? "," : "") << d.d[i];
    s << ")";
    return s.str();
}

}  // namespace

TrtEngine::TrtEngine(const std::string& engine_path) {
    std::ifstream f(engine_path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open engine " + engine_path);
    const std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    runtime_.reset(nvinfer1::createInferRuntime(logger()));
    if (!runtime_) throw std::runtime_error("createInferRuntime failed");
    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine_) throw std::runtime_error("cannot deserialize " + engine_path);
    context_.reset(engine_->createExecutionContext());
    if (!context_) throw std::runtime_error("createExecutionContext failed");

    if (engine_->getNbIOTensors() != 2) throw std::runtime_error(engine_path + ": expected one input and one output");
    for (int i = 0; i < 2; ++i) {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT)
            throw std::runtime_error(std::string(name) + ": expected float I/O");
        const nvinfer1::Dims d = engine_->getTensorShape(name);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
            if (d.nbDims != 4 || d.d[0] != 1 || d.d[1] != 3 || d.d[2] <= 0 || d.d[3] <= 0)
                throw std::runtime_error("input " + dims_str(d) + ": expected a static 1x3xHxW shape");
            in_name_ = name;
            in_h_ = static_cast<int>(d.d[2]);
            in_w_ = static_cast<int>(d.d[3]);
        } else {
            if (d.nbDims != 3 || d.d[0] != 1 || d.d[1] < 5 || d.d[2] <= 0)
                throw std::runtime_error("output " + dims_str(d) + ": expected a static 1xCxN shape");
            out_name_ = name;
            out_c_ = static_cast<int>(d.d[1]);
            out_n_ = static_cast<int>(d.d[2]);
        }
    }
    if (in_name_.empty() || out_name_.empty()) throw std::runtime_error(engine_path + ": missing input or output");

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_input_), sizeof(float) * 3 * in_w_ * in_h_));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_output_), sizeof(float) * out_c_ * out_n_));
    if (!context_->setTensorAddress(in_name_.c_str(), d_input_) ||
        !context_->setTensorAddress(out_name_.c_str(), d_output_))
        throw std::runtime_error("setTensorAddress failed");
}

TrtEngine::~TrtEngine() {
    context_.reset();
    engine_.reset();
    runtime_.reset();
    cudaFree(d_input_);
    cudaFree(d_output_);
}

void TrtEngine::enqueue(cudaStream_t stream) {
    if (!context_->enqueueV3(stream)) throw std::runtime_error("enqueueV3 failed");
}

std::string TrtEngine::describe() const {
    std::ostringstream s;
    s << in_name_ << " 1x3x" << in_h_ << "x" << in_w_ << " -> " << out_name_ << " 1x" << out_c_ << "x" << out_n_;
    return s.str();
}

}  // namespace fire

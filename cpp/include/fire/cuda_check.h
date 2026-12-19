#pragma once

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

namespace fire {

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expr + " failed: " +
                                 cudaGetErrorString(err));
    }
}

}  // namespace fire

#define CUDA_CHECK(expr) ::fire::cuda_check((expr), #expr, __FILE__, __LINE__)

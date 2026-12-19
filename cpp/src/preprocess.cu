#include <vector>

#include "fire/cuda_check.h"
#include "fire/preprocess.h"

namespace fire {
namespace {

// One thread per network input pixel. The integer arithmetic is the one OpenCV uses for 8-bit
// INTER_LINEAR (HResizeLinear, then the VResizeLinear specialisation for uchar), so the
// resized pixels equal cv2.resize exactly.
__global__ void letterbox_kernel(const unsigned char* __restrict__ src, size_t pitch,
                                 const ResizeTap* __restrict__ cols, const ResizeTap* __restrict__ rows,
                                 int new_w, int new_h, int left, int top, int dst_w, int dst_h,
                                 float* __restrict__ out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    // torch divides a CUDA tensor by 255 as a multiply by the float reciprocal
    const float k = 1.0f / 255.0f;
    float r, g, b;
    const int rx = x - left, ry = y - top;
    if (rx < 0 || ry < 0 || rx >= new_w || ry >= new_h) {
        r = g = b = 114.0f * k;
    } else {
        const ResizeTap c = cols[rx];
        const ResizeTap w = rows[ry];
        const unsigned char* p0 = src + static_cast<size_t>(w.s0) * pitch;
        const unsigned char* p1 = src + static_cast<size_t>(w.s1) * pitch;
        int v[3];
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            const int h0 = p0[c.s0 + ch] * c.w0 + p0[c.s1 + ch] * c.w1;
            const int h1 = p1[c.s0 + ch] * c.w0 + p1[c.s1 + ch] * c.w1;
            v[ch] = (((w.w0 * (h0 >> 4)) >> 16) + ((w.w1 * (h1 >> 4)) >> 16) + 2) >> 2;
        }
        b = static_cast<float>(v[0]) * k;
        g = static_cast<float>(v[1]) * k;
        r = static_cast<float>(v[2]) * k;
    }
    const size_t plane = static_cast<size_t>(dst_w) * dst_h;
    const size_t i = static_cast<size_t>(y) * dst_w + x;
    out[i] = r;
    out[plane + i] = g;
    out[2 * plane + i] = b;
}

void upload_taps(const std::vector<ResizeTap>& taps, ResizeTap*& d_ptr, size_t& cap, cudaStream_t stream) {
    if (taps.size() > cap) {
        if (d_ptr) CUDA_CHECK(cudaFree(d_ptr));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ptr), taps.size() * sizeof(ResizeTap)));
        cap = taps.size();
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ptr, taps.data(), taps.size() * sizeof(ResizeTap), cudaMemcpyHostToDevice, stream));
}

}  // namespace

GpuPreprocessor::GpuPreprocessor(int dst_w, int dst_h) : dst_w_(dst_w), dst_h_(dst_h) {}

GpuPreprocessor::~GpuPreprocessor() {
    cudaFree(d_cols_);
    cudaFree(d_rows_);
}

Letterbox GpuPreprocessor::run(const std::uint8_t* d_bgr, int src_w, int src_h, size_t pitch, float* d_out,
                               cudaStream_t stream) {
    if (src_w != src_w_ || src_h != src_h_) {
        // New frame size: rebuild the tap tables. Earlier work on the stream may still read them.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        lb_ = make_letterbox(src_w, src_h, dst_w_, dst_h_);
        const auto cols = make_resize_taps(src_w, lb_.new_w, true);
        const auto rows = make_resize_taps(src_h, lb_.new_h, false);
        upload_taps(cols, d_cols_, cols_cap_, stream);
        upload_taps(rows, d_rows_, rows_cap_, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));  // host vectors go out of scope
        src_w_ = src_w;
        src_h_ = src_h;
    }
    const dim3 block(32, 8);
    const dim3 grid((dst_w_ + block.x - 1) / block.x, (dst_h_ + block.y - 1) / block.y);
    letterbox_kernel<<<grid, block, 0, stream>>>(d_bgr, pitch, d_cols_, d_rows_, lb_.new_w, lb_.new_h, lb_.left,
                                                 lb_.top, dst_w_, dst_h_, d_out);
    CUDA_CHECK(cudaGetLastError());
    return lb_;
}

}  // namespace fire

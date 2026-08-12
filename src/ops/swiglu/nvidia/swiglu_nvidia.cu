#include "swiglu_nvidia.hpp"
#include "../../nvidia_common.hpp"

namespace llaisys::ops::nvidia {
namespace {

// 核函数：每个线程算一个元素。公式与 CPU 版一致：up * gate / (1 + exp(-gate))
template <typename T>
__global__ void swiglu_kernel(const T *gate, const T *up, T *out, size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        float g = (float)gate[i];
        out[i] = (T)((float)up[i] * (g / (1.0f + expf(-g))));
    }
}

template <typename T>
void swiglu_launch(const std::byte *gate, const std::byte *up, std::byte *out, size_t numel, cudaStream_t stream) {
    int blocks, threads;
    config(numel, blocks, threads);
    swiglu_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const T *>(gate),
                                                  reinterpret_cast<const T *>(up),
                                                  reinterpret_cast<T *>(out), numel);
}

} // namespace

void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t type, size_t numel, llaisysStream_t stream) {
    NVIDIA_DISPATCH(type, swiglu_launch, gate, up, out, numel, (cudaStream_t)stream);
}

} // namespace llaisys::ops::nvidia

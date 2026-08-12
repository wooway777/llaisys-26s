#include "add_nvidia.hpp"
#include "../../nvidia_common.hpp"

namespace llaisys::ops::nvidia {
namespace {

// 核函数：每个线程算一个元素 c[i] = a[i] + b[i]
// 低精度统一转 float 计算再转回，与 CPU 版（add_cpu.cpp）逐位一致
template <typename T>
__global__ void add_kernel(const T *a, const T *b, T *c, size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;   // 全局线程 id
    if (i < numel) c[i] = (T)((float)a[i] + (float)b[i]);
}

// 宿主包装：算网格大小并启动 kernel
template <typename T>
void add_launch(const std::byte *a, const std::byte *b, std::byte *c, size_t numel, cudaStream_t stream) {
    int blocks, threads;
    config(numel, blocks, threads);
    add_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const T *>(a),
                                               reinterpret_cast<const T *>(b),
                                               reinterpret_cast<T *>(c), numel);
}

} // namespace

void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel, llaisysStream_t stream) {
    NVIDIA_DISPATCH(type, add_launch, a, b, c, numel, (cudaStream_t)stream);
}

} // namespace llaisys::ops::nvidia

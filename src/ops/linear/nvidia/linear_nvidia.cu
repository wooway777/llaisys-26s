#include "linear_nvidia.hpp"
#include "../../nvidia_common.hpp"

namespace llaisys::ops::nvidia {
namespace {

// 核函数：每个线程算一个输出元素 out[m][n]。
// 单线程按 k 顺序累加，求和顺序与 CPU 版一致，保证结果逐位接近。
template <typename T>
__global__ void linear_kernel(const T *x, const T *w, const T *bias, T *out, size_t M, size_t K, size_t N) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    size_t m = i / N, n = i % N;
    float acc = 0.0f;
    for (size_t k = 0; k < K; k++) {
        acc += (float)x[m * K + k] * (float)w[n * K + k];
    }
    if (bias) acc += (float)bias[n];
    out[i] = (T)acc;
}

template <typename T>
void linear_launch(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias, size_t M, size_t K, size_t N, cudaStream_t stream) {
    int blocks, threads;
    config(M * N, blocks, threads);
    linear_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const T *>(in),
                                                  reinterpret_cast<const T *>(weight),
                                                  reinterpret_cast<const T *>(bias),
                                                  reinterpret_cast<T *>(out), M, K, N);
}

} // namespace

void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias, llaisysDataType_t type, size_t M, size_t K, size_t N, llaisysStream_t stream) {
    NVIDIA_DISPATCH(type, linear_launch, out, in, weight, bias, M, K, N, (cudaStream_t)stream);
}

} // namespace llaisys::ops::nvidia

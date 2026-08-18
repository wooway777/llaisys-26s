#include "swiglu_iluvatar.cuh"

#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

template <typename T>
__device__ float toFloat(T value) {
    return static_cast<float>(value);
}

template <>
__device__ float toFloat(__half value) {
    return __half2float(value);
}

template <>
__device__ float toFloat(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ T fromFloat(float value) {
    return static_cast<T>(value);
}

template <>
__device__ __half fromFloat(float value) {
    return __float2half(value);
}

template <>
__device__ __nv_bfloat16 fromFloat(float value) {
    return __float2bfloat16(value);
}

template <typename T>
__global__ void swigluKernel(
    T *out,
    const T *gate,
    const T *up,
    size_t numel) {

    const size_t index =
        static_cast<size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (index >= numel) {
        return;
    }

    const float gate_value =
        toFloat(gate[index]);

    const float up_value =
        toFloat(up[index]);

    // SiLU(gate) = gate / (1 + exp(-gate))
    const float silu =
        gate_value
        / (1.0f + expf(-gate_value));

    out[index] = fromFloat<T>(
        up_value * silu);
}

template <typename T>
void launchSwiGLU(
    std::byte *out,
    const std::byte *gate,
    const std::byte *up,
    size_t numel,
    llaisysStream_t stream) {

    if (numel == 0) {
        return;
    }

    constexpr unsigned int block_size = 256;

    const unsigned int grid_size =
        static_cast<unsigned int>(
            (numel + block_size - 1)
            / block_size);

    swigluKernel<T>
        <<<grid_size,
           block_size,
           0,
           reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<T *>(out),
            reinterpret_cast<const T *>(gate),
            reinterpret_cast<const T *>(up),
            numel);

    const cudaError_t status = cudaGetLastError();
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

} // namespace

namespace llaisys::ops::iluvatar {

void swiglu(
    std::byte *out,
    const std::byte *gate,
    const std::byte *up,
    llaisysDataType_t type,
    size_t numel,
    llaisysStream_t stream) {

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launchSwiGLU<float>(
            out,
            gate,
            up,
            numel,
            stream);

    case LLAISYS_DTYPE_F16:
        return launchSwiGLU<__half>(
            out,
            gate,
            up,
            numel,
            stream);

    case LLAISYS_DTYPE_BF16:
        return launchSwiGLU<__nv_bfloat16>(
            out,
            gate,
            up,
            numel,
            stream);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::iluvatar

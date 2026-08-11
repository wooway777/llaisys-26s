#include "add_iluvatar.cuh"

#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

template <typename T>
__device__ T addValue(T a, T b) {
    return a + b;
}

template <>
__device__ __half addValue(__half a, __half b) {
    return __float2half(
        __half2float(a) + __half2float(b));
}

template <>
__device__ __nv_bfloat16 addValue(
    __nv_bfloat16 a,
    __nv_bfloat16 b) {

    return __float2bfloat16(
        __bfloat162float(a) + __bfloat162float(b));
}

template <typename T>
__global__ void addKernel(
    T *c,
    const T *a,
    const T *b,
    size_t numel) {

    const size_t index =
        static_cast<size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (index < numel) {
        c[index] = addValue(a[index], b[index]);
    }
}

template <typename T>
void launchAdd(
    std::byte *c,
    const std::byte *a,
    const std::byte *b,
    size_t numel) {

    constexpr unsigned int block_size = 256;

    const unsigned int grid_size =
        static_cast<unsigned int>(
            (numel + block_size - 1) / block_size);

    addKernel<T><<<grid_size, block_size>>>(
        reinterpret_cast<T *>(c),
        reinterpret_cast<const T *>(a),
        reinterpret_cast<const T *>(b),
        numel);

    const cudaError_t status = cudaGetLastError();
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

} // namespace

namespace llaisys::ops::iluvatar {

void add(
    std::byte *c,
    const std::byte *a,
    const std::byte *b,
    llaisysDataType_t type,
    size_t numel) {

    if (numel == 0) {
        return;
    }

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launchAdd<float>(c, a, b, numel);

    case LLAISYS_DTYPE_F16:
        return launchAdd<__half>(c, a, b, numel);

    case LLAISYS_DTYPE_BF16:
        return launchAdd<__nv_bfloat16>(
            c, a, b, numel);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::iluvatar

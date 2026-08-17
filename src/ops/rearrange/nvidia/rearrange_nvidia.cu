#include "rearrange_nvidia.cuh"

#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <stdexcept>
#include <string>

namespace llaisys::ops::nvidia {
namespace detail {
inline cudaStream_t cuda_stream(llaisysStream_t stream) {
    return static_cast<cudaStream_t>(stream);
}

inline void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

inline void check_launch(const char *operation) {
    check_cuda(cudaGetLastError(), operation);
}

template <typename T>
__device__ inline float to_float(T value) {
    return static_cast<float>(value);
}

template <>
__device__ inline float to_float<__half>(__half value) {
    return __half2float(value);
}

template <>
__device__ inline float to_float<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ inline T from_float(float value) {
    return static_cast<T>(value);
}

template <>
__device__ inline __half from_float<__half>(float value) {
    return __float2half_rn(value);
}

template <>
__device__ inline __nv_bfloat16 from_float<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

inline unsigned int grid_size(size_t numel, unsigned int block_size) {
    return static_cast<unsigned int>((numel + block_size - 1) / block_size);
}
} // namespace detail

namespace {

__global__ void rearrange_kernel(unsigned char *out, const unsigned char *in,
                                 const size_t *shape, const ptrdiff_t *out_strides,
                                 const ptrdiff_t *in_strides, size_t ndim,
                                 size_t element_size, size_t numel) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numel) {
        return;
    }

    size_t logical_index = index;
    ptrdiff_t out_offset = 0;
    ptrdiff_t in_offset = 0;
    for (size_t dim = ndim; dim > 0; --dim) {
        const size_t axis = dim - 1;
        const size_t coordinate = logical_index % shape[axis];
        logical_index /= shape[axis];
        out_offset += static_cast<ptrdiff_t>(coordinate) * out_strides[axis];
        in_offset += static_cast<ptrdiff_t>(coordinate) * in_strides[axis];
    }

    unsigned char *out_element = out + out_offset * static_cast<ptrdiff_t>(element_size);
    const unsigned char *in_element = in + in_offset * static_cast<ptrdiff_t>(element_size);
    for (size_t byte = 0; byte < element_size; ++byte) {
        out_element[byte] = in_element[byte];
    }
}

} // namespace

void rearrange(std::byte *out, const std::byte *in,
               const size_t *shape, const ptrdiff_t *out_strides,
               const ptrdiff_t *in_strides, size_t ndim,
               size_t element_size, size_t numel, llaisysStream_t stream) {
    if (numel == 0) {
        return;
    }

    const cudaStream_t cuda_stream = detail::cuda_stream(stream);
    if (ndim == 0) {
        detail::check_cuda(
            cudaMemcpyAsync(out, in, element_size, cudaMemcpyDeviceToDevice, cuda_stream),
            "rearrange scalar copy failed");
        return;
    }

    const size_t shape_bytes = ndim * sizeof(size_t);
    const size_t strides_bytes = ndim * sizeof(ptrdiff_t);
    unsigned char *layout = nullptr;
    detail::check_cuda(cudaMalloc(&layout, shape_bytes + 2 * strides_bytes),
                       "rearrange layout allocation failed");
    auto *device_shape = reinterpret_cast<size_t *>(layout);
    auto *device_out_strides = reinterpret_cast<ptrdiff_t *>(layout + shape_bytes);
    auto *device_in_strides = reinterpret_cast<ptrdiff_t *>(layout + shape_bytes + strides_bytes);
    try {
        detail::check_cuda(cudaMemcpyAsync(device_shape, shape, shape_bytes,
                                           cudaMemcpyHostToDevice, cuda_stream),
                           "rearrange shape copy failed");
        detail::check_cuda(cudaMemcpyAsync(device_out_strides, out_strides, strides_bytes,
                                           cudaMemcpyHostToDevice, cuda_stream),
                           "rearrange output strides copy failed");
        detail::check_cuda(cudaMemcpyAsync(device_in_strides, in_strides, strides_bytes,
                                           cudaMemcpyHostToDevice, cuda_stream),
                           "rearrange input strides copy failed");

        constexpr unsigned int block_size = 256;
        rearrange_kernel<<<detail::grid_size(numel, block_size), block_size, 0, cuda_stream>>>(
            reinterpret_cast<unsigned char *>(out),
            reinterpret_cast<const unsigned char *>(in),
            device_shape, device_out_strides, device_in_strides,
            ndim, element_size, numel);
        detail::check_launch("rearrange kernel launch failed");
    } catch (...) {
        cudaFree(layout);
        throw;
    }
    detail::check_cuda(cudaFree(layout), "rearrange layout free failed");
}

} // namespace llaisys::ops::nvidia

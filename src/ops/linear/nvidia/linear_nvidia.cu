#include "linear_nvidia.cuh"

#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <stdexcept>
#include <string>

#include <cublas_v2.h>

#include <limits>
#include <stdexcept>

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

void check_cublas(cublasStatus_t status, const char *message) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(message) + " (cuBLAS status " +
                                 std::to_string(static_cast<int>(status)) + ")");
    }
}

template <typename T>
__global__ void add_bias_kernel(T *out, const T *bias, size_t numel, size_t N) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        out[i] = detail::from_float<T>(detail::to_float(out[i]) +
                                      detail::to_float(bias[i % N]));
    }
}

template <typename T>
void add_bias(std::byte *out, const std::byte *bias, size_t M, size_t N,
              cudaStream_t stream) {
    if (bias == nullptr || M == 0 || N == 0) {
        return;
    }
    constexpr unsigned int block_size = 256;
    const size_t numel = M * N;
    add_bias_kernel<<<detail::grid_size(numel, block_size), block_size, 0, stream>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(bias), numel, N);
    detail::check_launch("linear bias kernel launch failed");
}

cudaDataType_t cuda_type(llaisysDataType_t type) {
    switch (type) {
    case LLAISYS_DTYPE_F32: return CUDA_R_32F;
    case LLAISYS_DTYPE_F16: return CUDA_R_16F;
    case LLAISYS_DTYPE_BF16: return CUDA_R_16BF;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace

void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t type,
            size_t M, size_t K, size_t N, llaisysStream_t stream) {
    constexpr size_t int_max = static_cast<size_t>(std::numeric_limits<int>::max());
    if (M > int_max || K > int_max || N > int_max) {
        throw std::invalid_argument("Linear: matrix dimension exceeds cuBLAS int range.");
    }
    if (M == 0 || N == 0) {
        return;
    }

    const cudaStream_t cuda_stream = detail::cuda_stream(stream);
    cublasHandle_t handle = nullptr;
    check_cublas(cublasCreate(&handle), "cublasCreate failed");
    try {
        check_cublas(cublasSetStream(handle, cuda_stream), "cublasSetStream failed");

        const float alpha = 1.0f;
        const float beta = 0.0f;
        const cudaDataType_t data_type = cuda_type(type);

        // The tensors are row-major. Interpreting their storage as column-major computes
        // out^T(N,M) = weight(N,K) * in^T(K,M) without materializing transposes.
        check_cublas(
            cublasGemmEx(handle,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
                         &alpha,
                         weight, data_type, static_cast<int>(K),
                         in, data_type, static_cast<int>(K),
                         &beta,
                         out, data_type, static_cast<int>(N),
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            "cublasGemmEx failed");

        switch (type) {
        case LLAISYS_DTYPE_F32: add_bias<float>(out, bias, M, N, cuda_stream); break;
        case LLAISYS_DTYPE_F16: add_bias<__half>(out, bias, M, N, cuda_stream); break;
        case LLAISYS_DTYPE_BF16: add_bias<__nv_bfloat16>(out, bias, M, N, cuda_stream); break;
        default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
        }
    } catch (...) {
        cublasDestroy(handle);
        throw;
    }
    check_cublas(cublasDestroy(handle), "cublasDestroy failed");
}

} // namespace llaisys::ops::nvidia

#include "linear_nvidia.hpp"

#include "../../nvidia/nvidia_common.cuh"

#include <cublas_v2.h>

#include <stdexcept>
#include <string>

namespace {
void check_cublas(cublasStatus_t status, const char *operation) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(operation) + " failed");
}

template <typename T>
__global__ void add_bias_kernel(T *out, const T *bias, size_t numel, size_t out_features) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) out[i] = llaisys::ops::nvidia::detail::from_float<T>(
        llaisys::ops::nvidia::detail::to_float(out[i]) + llaisys::ops::nvidia::detail::to_float(bias[i % out_features]));
}

cudaDataType_t cuda_dtype(llaisysDataType_t dtype) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32: return CUDA_R_32F;
    case LLAISYS_DTYPE_F16: return CUDA_R_16F;
    case LLAISYS_DTYPE_BF16: return CUDA_R_16BF;
    default: throw std::invalid_argument("unsupported linear datatype");
    }
}

template <typename T>
void add_bias(T *out, const T *bias, size_t rows, size_t out_features) {
    if (bias == nullptr) return;
    constexpr int threads = 256;
    add_bias_kernel<<<llaisys::ops::nvidia::detail::blocks_for(rows * out_features, threads), threads>>>(
        out, bias, rows * out_features, out_features);
}
} // namespace

namespace llaisys::ops::nvidia {
void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias,
            llaisysDataType_t dtype, size_t rows, size_t in_features, size_t out_features) {
    cublasHandle_t handle = nullptr;
    check_cublas(cublasCreate(&handle), "cublasCreate");
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cudaDataType_t data_type = cuda_dtype(dtype);
    check_cublas(cublasGemmEx(handle,
                               CUBLAS_OP_T, CUBLAS_OP_N,
                               static_cast<int>(out_features), static_cast<int>(rows), static_cast<int>(in_features),
                               &alpha,
                               weight, data_type, static_cast<int>(in_features),
                               in, data_type, static_cast<int>(in_features),
                               &beta,
                               out, data_type, static_cast<int>(out_features),
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                 "cublasGemmEx");
    check_cublas(cublasDestroy(handle), "cublasDestroy");
    switch (dtype) {
    case LLAISYS_DTYPE_F32: add_bias(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(bias), rows, out_features); break;
    case LLAISYS_DTYPE_F16: add_bias(reinterpret_cast<__half *>(out), reinterpret_cast<const __half *>(bias), rows, out_features); break;
    case LLAISYS_DTYPE_BF16: add_bias(reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const __nv_bfloat16 *>(bias), rows, out_features); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    detail::check_launch("linear bias kernel launch");
}
} // namespace llaisys::ops::nvidia

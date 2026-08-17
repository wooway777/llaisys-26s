#include "linear_nvidia.hpp"

#include "../../../device/nvidia/nvidia_common.cuh"

#include <cublas_v2.h>

#include <iostream>
#include <stdexcept>

#define LINEAR_BLOCK_SIZE 256

static void checkCublasStatus(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "[ERROR] cuBLAS error: " << (int)status << EXCEPTION_LOCATION_MSG << std::endl;
        throw std::runtime_error("cuBLAS error");
    }
}

// Lazily created cuBLAS handle. The current device is set by the context
// before any operator dispatch, so the handle binds to the right device.
static cublasHandle_t getCublasHandle() {
    static cublasHandle_t handle = nullptr;
    if (handle == nullptr) {
        checkCublasStatus(cublasCreate(&handle));
    }
    return handle;
}

// out[i, j] += bias[j], broadcast over rows.
template <typename T>
__global__ void biasAddKernel(T *out, const T *bias, size_t total, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    out[i] = fromFloat<T>(toFloat(out[i]) + toFloat(bias[i % n]));
}

namespace llaisys::ops::nvidia {
void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias,
            llaisysDataType_t type, size_t m, size_t n, size_t k) {
    cudaDataType_t data_type;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        data_type = CUDA_R_32F;
        break;
    case LLAISYS_DTYPE_BF16:
        data_type = CUDA_R_16BF;
        break;
    case LLAISYS_DTYPE_F16:
        data_type = CUDA_R_16F;
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }

    // Row-major C[M, N] = in[M, K] * weight[N, K]^T.
    // Column-major view: C^T[N, M] = op(weight)^T * in^T, which maps to
    // GemmEx(OP_T, OP_N, N, M, K, weight, K, in, K, out, N).
    float alpha = 1.0f;
    float beta = 0.0f;
    checkCublasStatus(cublasGemmEx(getCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N, (int)n, (int)m, (int)k, &alpha,
                                   weight, data_type, (int)k, in, data_type, (int)k, &beta, out, data_type, (int)n,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

    if (bias) {
        size_t total = m * n;
        dim3 blockDim(LINEAR_BLOCK_SIZE);
        dim3 gridDim((total + blockDim.x - 1) / blockDim.x);
        switch (type) {
        case LLAISYS_DTYPE_F32:
            biasAddKernel<float><<<gridDim, blockDim>>>(reinterpret_cast<float *>(out),
                                                        reinterpret_cast<const float *>(bias), total, n);
            break;
        case LLAISYS_DTYPE_BF16:
            biasAddKernel<__nv_bfloat16><<<gridDim, blockDim>>>(reinterpret_cast<__nv_bfloat16 *>(out),
                                                                reinterpret_cast<const __nv_bfloat16 *>(bias), total,
                                                                n);
            break;
        case LLAISYS_DTYPE_F16:
            biasAddKernel<__half><<<gridDim, blockDim>>>(reinterpret_cast<__half *>(out),
                                                         reinterpret_cast<const __half *>(bias), total, n);
            break;
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
        }
    }
    checkCudaError(cudaGetLastError());
    checkCudaError(cudaDeviceSynchronize());
}
} // namespace llaisys::ops::nvidia

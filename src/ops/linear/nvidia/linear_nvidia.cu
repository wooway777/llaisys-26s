#include "linear_nvidia.hpp"

#include "../../../utils.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace llaisys::ops::nvidia {

static cublasHandle_t get_cublas_handle() {
    static cublasHandle_t handle = nullptr;
    if (!handle) {
        cublasCreate(&handle);
    }
    return handle;
}

template <typename T>
__global__ void add_bias_kernel(T *out, const T *bias, size_t batch, size_t out_feature) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * out_feature) {
        size_t b = idx / out_feature;
        size_t j = idx % out_feature;
        out[idx] += bias[j];
    }
}

void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias,
            llaisysDataType_t type, size_t batch, size_t in_feature, size_t out_feature) {
    if (batch == 0 || in_feature == 0 || out_feature == 0) return;

    cublasHandle_t handle = get_cublas_handle();

    switch (type) {
        case LLAISYS_DTYPE_F32: {
            // row-major: out[batch, out_f] = in[batch, in_f] * weight[out_f, in_f]^T
            // cuBLAS column-major trick:
            //   C = A^T * B  with A=weight, B=in  => dimensions (out_f, batch, in_f)
            const float alpha = 1.0f;
            const float beta = 0.0f;
            const int m = static_cast<int>(out_feature);
            const int n = static_cast<int>(batch);
            const int k = static_cast<int>(in_feature);
            cublasSgemm(handle,
                        CUBLAS_OP_T, CUBLAS_OP_N,
                        m, n, k,
                        &alpha,
                        reinterpret_cast<const float *>(weight), k,
                        reinterpret_cast<const float *>(in), k,
                        &beta,
                        reinterpret_cast<float *>(out), m);

            if (bias) {
                const float *bias_f = reinterpret_cast<const float *>(bias);
                float *out_f = reinterpret_cast<float *>(out);
                size_t total = batch * out_feature;
                int threads = 256;
                int blocks = static_cast<int>((total + threads - 1) / threads);
                add_bias_kernel<<<blocks, threads>>>(out_f, bias_f, batch, out_feature);
            }
            break;
        }
        case LLAISYS_DTYPE_F16: {
            const __half alpha = __float2half(1.0f);
            const __half beta = __float2half(0.0f);
            const int m = static_cast<int>(out_feature);
            const int n = static_cast<int>(batch);
            const int k = static_cast<int>(in_feature);
            cublasHgemm(handle,
                        CUBLAS_OP_T, CUBLAS_OP_N,
                        m, n, k,
                        &alpha,
                        reinterpret_cast<const __half *>(weight), k,
                        reinterpret_cast<const __half *>(in), k,
                        &beta,
                        reinterpret_cast<__half *>(out), m);
            if (bias) {
                const __half *bias_h = reinterpret_cast<const __half *>(bias);
                __half *out_h = reinterpret_cast<__half *>(out);
                size_t total = batch * out_feature;
                int threads = 256;
                int blocks = static_cast<int>((total + threads - 1) / threads);
                add_bias_kernel<<<blocks, threads>>>(out_h, bias_h, batch, out_feature);
            }
            break;
        }
        case LLAISYS_DTYPE_BF16: {
            // Use GemmEx: cublasBf16gemm is not available on all CUDA versions.
            const float alpha = 1.0f;
            const float beta = 0.0f;
            const int m = static_cast<int>(out_feature);
            const int n = static_cast<int>(batch);
            const int k = static_cast<int>(in_feature);
            cublasGemmEx(handle,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         m, n, k,
                         &alpha,
                         weight, CUDA_R_16BF, k,
                         in, CUDA_R_16BF, k,
                         &beta,
                         out, CUDA_R_16BF, m,
                         CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT);
            if (bias) {
                const __nv_bfloat16 *bias_bf = reinterpret_cast<const __nv_bfloat16 *>(bias);
                __nv_bfloat16 *out_bf = reinterpret_cast<__nv_bfloat16 *>(out);
                size_t total = batch * out_feature;
                int threads = 256;
                int blocks = static_cast<int>((total + threads - 1) / threads);
                add_bias_kernel<<<blocks, threads>>>(out_bf, bias_bf, batch, out_feature);
            }
            break;
        }
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
#include "linear_nvidia.cuh"

#include "../../nvidia_common.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>

// GEMM via cuBLAS on fp32 buffers: inputs are converted to fp32 first so the
// same path serves f32/f16/bf16 without depending on cublas version-specific
// half-precision gemm APIs.
//
// Row-major Y(m×n) = X(m×k) · W(n×k)ᵀ is evaluated with the column-major
// identity  Y'(n×m) = (W')ᵀ · X'  where X'(k×m), W'(k×n), Y'(n×m) are the
// same buffers reinterpreted as column-major.

template <typename T>
__global__ void to_f32_kernel(float *dst, const T *src, size_t numel) {
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < numel) {
        dst[i] = llaisys::ops::nvidia::to_f32(src[i]);
    }
}

template <typename T>
__global__ void linear_epilogue_kernel(T *out, const float *y, const T *bias, size_t total, size_t n) {
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < total) {
        float v = y[i];
        if (bias != nullptr) {
            v += llaisys::ops::nvidia::to_f32(bias[i % n]);
        }
        out[i] = llaisys::ops::nvidia::from_f32<T>(v);
    }
}

namespace llaisys::ops::nvidia {

static cublasHandle_t cublas_handle() {
    static cublasHandle_t handle = nullptr;
    static std::once_flag flag;
    std::call_once(flag, []() {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cublasCreate failed");
        }
    });
    return handle;
}

template <typename T>
static void linear_impl(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias,
                        size_t m, size_t n, size_t k, bool has_bias) {
    const int block = 256;
    auto grid_for = [block](size_t numel) {
        return static_cast<unsigned int>((numel + block - 1) / block);
    };

    // 1. promote inputs to fp32 device buffers
    float *xf = nullptr;
    float *wf = nullptr;
    float *yf = nullptr;
    cudaMalloc(&xf, m * k * sizeof(float));
    cudaMalloc(&wf, n * k * sizeof(float));
    cudaMalloc(&yf, m * n * sizeof(float));
    to_f32_kernel<T><<<grid_for(m * k), block>>>(xf, reinterpret_cast<const T *>(in), m * k);
    to_f32_kernel<T><<<grid_for(n * k), block>>>(wf, reinterpret_cast<const T *>(weight), n * k);

    // 2. Y'(n×m, col-major) = (W')ᵀ · X'
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasSgemm(cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(n), static_cast<int>(m), static_cast<int>(k),
                &alpha, wf, static_cast<int>(k), xf, static_cast<int>(k),
                &beta, yf, static_cast<int>(n));

    // 3. bias + convert back to the output dtype
    linear_epilogue_kernel<T><<<grid_for(m * n), block>>>(
        reinterpret_cast<T *>(out), yf,
        has_bias ? reinterpret_cast<const T *>(bias) : nullptr, m * n, n);

    cudaFree(xf);
    cudaFree(wf);
    cudaFree(yf);
}

void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias,
            llaisysDataType_t dtype, size_t m, size_t n, size_t k, bool has_bias) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return linear_impl<float>(out, in, weight, bias, m, n, k, has_bias);
    case LLAISYS_DTYPE_F16:
        return linear_impl<fp16_t>(out, in, weight, bias, m, n, k, has_bias);
    case LLAISYS_DTYPE_BF16:
        return linear_impl<bf16_t>(out, in, weight, bias, m, n, k, has_bias);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia

#include "linear_musa.hpp"

#include "../../../utils.hpp"

#include <musa_runtime.h>
#include <mublas.h>
#include <musa_fp16.h>
#include <musa_bf16.h>

namespace llaisys::ops::musa {

static mublasHandle_t get_mublas_handle() {
    static mublasHandle_t handle = nullptr;
    if (!handle) {
        mublasCreate(&handle);
    }
    return handle;
}

template <typename T>
__global__ void add_bias_kernel(T *out, const T *bias, size_t batch, size_t out_feature) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch * out_feature) {
        size_t j = idx % out_feature;
        out[idx] += bias[j];
    }
}

__device__ inline float fp32_from(float v) { return v; }
__device__ inline float fp32_from(__half v) { return __half2float(v); }
__device__ inline float fp32_from(__mt_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ T convert_from_f32(float v);

template <>
__device__ float convert_from_f32(float v) { return v; }

template <>
__device__ __half convert_from_f32(float v) { return __float2half(v); }

template <>
__device__ __mt_bfloat16 convert_from_f32(float v) { return __float2bfloat16(v); }

template <typename T>
__global__ void convert_to_f32_kernel(float *out, const T *in, size_t numel) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) out[idx] = fp32_from(in[idx]);
}

template <typename T>
__global__ void convert_from_f32_kernel(T *out, const float *in, size_t numel) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) out[idx] = convert_from_f32<T>(in[idx]);
}

// fp16/bf16 linear falls back to fp32 arithmetic: muBLAS 3.1.0 GemmEx is
// unreliable for fp16/bf16 on this driver stack, while mublasSgemm works.
template <typename T>
static void linear_fp32_fallback(mublasHandle_t handle, T *out, const T *in, const T *weight, const T *bias,
                                 size_t batch, size_t in_feature, size_t out_feature) {
    const size_t in_numel = batch * in_feature;
    const size_t w_numel = out_feature * in_feature;
    const size_t out_numel = batch * out_feature;
    const int threads = 256;

    float *in_f32 = nullptr;
    float *w_f32 = nullptr;
    float *out_f32 = nullptr;
    float *bias_f32 = nullptr;
    if (musaMalloc(reinterpret_cast<void **>(&in_f32), in_numel * sizeof(float)) != musaSuccess ||
        musaMalloc(reinterpret_cast<void **>(&w_f32), w_numel * sizeof(float)) != musaSuccess ||
        musaMalloc(reinterpret_cast<void **>(&out_f32), out_numel * sizeof(float)) != musaSuccess ||
        (bias && musaMalloc(reinterpret_cast<void **>(&bias_f32), out_feature * sizeof(float)) != musaSuccess)) {
        if (in_f32) musaFree(in_f32);
        if (w_f32) musaFree(w_f32);
        if (out_f32) musaFree(out_f32);
        if (bias_f32) musaFree(bias_f32);
        return;
    }

    convert_to_f32_kernel<T><<<static_cast<int>((in_numel + threads - 1) / threads), threads>>>(in_f32, in, in_numel);
    convert_to_f32_kernel<T><<<static_cast<int>((w_numel + threads - 1) / threads), threads>>>(w_f32, weight, w_numel);
    if (bias) {
        convert_to_f32_kernel<T><<<static_cast<int>((out_feature + threads - 1) / threads), threads>>>(bias_f32, bias, out_feature);
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const int m = static_cast<int>(out_feature);
    const int n = static_cast<int>(batch);
    const int k = static_cast<int>(in_feature);
    mublasSgemm(handle,
                MUBLAS_OP_T, MUBLAS_OP_N,
                m, n, k,
                &alpha,
                w_f32, k,
                in_f32, k,
                &beta,
                out_f32, m);

    if (bias) {
        add_bias_kernel<<<static_cast<int>((out_numel + threads - 1) / threads), threads>>>(out_f32, bias_f32, batch, out_feature);
    }
    convert_from_f32_kernel<T><<<static_cast<int>((out_numel + threads - 1) / threads), threads>>>(out, out_f32, out_numel);

    musaFree(in_f32);
    musaFree(w_f32);
    musaFree(out_f32);
    if (bias_f32) musaFree(bias_f32);
}

void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias,
            llaisysDataType_t type, size_t batch, size_t in_feature, size_t out_feature) {
    if (batch == 0 || in_feature == 0 || out_feature == 0) return;

    mublasHandle_t handle = get_mublas_handle();

    switch (type) {
        case LLAISYS_DTYPE_F32: {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            const int m = static_cast<int>(out_feature);
            const int n = static_cast<int>(batch);
            const int k = static_cast<int>(in_feature);
            mublasSgemm(handle,
                        MUBLAS_OP_T, MUBLAS_OP_N,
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
        case LLAISYS_DTYPE_F16:
            linear_fp32_fallback(handle,
                                 reinterpret_cast<__half *>(out),
                                 reinterpret_cast<const __half *>(in),
                                 reinterpret_cast<const __half *>(weight),
                                 reinterpret_cast<const __half *>(bias),
                                 batch, in_feature, out_feature);
            break;
        case LLAISYS_DTYPE_BF16:
            linear_fp32_fallback(handle,
                                 reinterpret_cast<__mt_bfloat16 *>(out),
                                 reinterpret_cast<const __mt_bfloat16 *>(in),
                                 reinterpret_cast<const __mt_bfloat16 *>(weight),
                                 reinterpret_cast<const __mt_bfloat16 *>(bias),
                                 batch, in_feature, out_feature);
            break;
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::musa
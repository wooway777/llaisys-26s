#include "rope_nvidia.hpp"

#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace llaisys::ops::nvidia {

// 每个线程负责一对特征 [s, h, j] 与 [s, h, j + head_dim/2] 的旋转
template <typename T>
__global__ void rope_kernel(T *out, const T *in, const int64_t *pos_ids,
                            float theta, size_t seqlen, size_t n_kv_head, size_t head_dim) {
    const size_t half = head_dim / 2;
    const size_t total = seqlen * n_kv_head * half;

    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (; idx < total; idx += stride) {
        const size_t j = idx % half;
        const size_t t = idx / half;
        const size_t h = t % n_kv_head;
        const size_t s = t / n_kv_head;

        const float pos = static_cast<float>(pos_ids[s]);
        const float exponent = 2.0f * static_cast<float>(j) / static_cast<float>(head_dim);
        // CUDA Device Math functions（设备数学函数），nvcc 隐式内置
        const float freq = powf(theta, exponent);
        const float phi = pos / freq; // 使用除法严格保持精度与 PyTorch 参考一致
        const float cos_phi = cosf(phi);
        const float sin_phi = sinf(phi);

        const size_t base = s * n_kv_head * head_dim + h * head_dim;
        const float a = to_float(in[base + j]);
        const float b = to_float(in[base + j + half]);
        out[base + j] = from_float<T>(a * cos_phi - b * sin_phi);
        out[base + j + half] = from_float<T>(b * cos_phi + a * sin_phi);
    }
}

void rope(std::byte *out,
          const std::byte *in,
          const std::byte *pos_ids,
          llaisysDataType_t dtype,
          float theta,
          size_t seqlen,
          size_t n_kv_head,
          size_t head_dim) {
    const size_t threads = 256;
    const size_t blocks = 256;
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        rope_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const int64_t *>(pos_ids),
            theta, seqlen, n_kv_head, head_dim);
        break;
    case LLAISYS_DTYPE_F16:
        rope_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const int64_t *>(pos_ids),
            theta, seqlen, n_kv_head, head_dim);
        break;
    case LLAISYS_DTYPE_BF16:
        rope_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const int64_t *>(pos_ids),
            theta, seqlen, n_kv_head, head_dim);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia
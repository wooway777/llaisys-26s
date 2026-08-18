#include "rope_ivcore.hpp"

#include "../../ivcore/ivcore_common.hpp"

// 独立 ivcore 实现：旋转位置编码。
// 每线程处理一个 (i, j)（j < head_dim/2），供所有 head 复用同一个旋转角；
// 沿 j 维连续（完美合并），dtype 分支提出循环。
// 与 nvidia 内核保持同一数值路径：角度先归约到 [0, 2π) 再算 cos/sin，保证各平台精度一致。

namespace llaisys::ops::ivcore {

__global__ void rope_kernel(std::byte *__restrict__ out, const std::byte *__restrict__ in,
                            const int64_t *__restrict__ pos_ids, llaisysDataType_t type,
                            float theta, size_t seq_len, size_t n_heads, size_t head_dim) {
    const size_t half = head_dim / 2;
    const size_t total = seq_len * half;
    const size_t base0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    if (type == LLAISYS_DTYPE_F32) {
        const float *ip = reinterpret_cast<const float *>(in);
        float *op = reinterpret_cast<float *>(out);
        for (size_t idx = base0; idx < total; idx += stride) {
            const size_t i = idx / half, j = idx - i * half;
            const float p = static_cast<float>(pos_ids[i]);
            const float angle = p / powf(theta, 2.0f * static_cast<float>(j) / static_cast<float>(head_dim));
            const float ang_r = fmodf(angle, 6.2831855f); // 归约到 [0, 2π)，平台精度一致
            const float cos_a = cosf(ang_r);
            const float sin_a = sinf(ang_r);
            for (size_t h = 0; h < n_heads; h++) {
                const size_t base = (i * n_heads + h) * head_dim;
                const float a = ip[base + j];
                const float b = ip[base + j + half];
                op[base + j] = a * cos_a - b * sin_a;
                op[base + j + half] = b * cos_a + a * sin_a;
            }
        }
    } else if (type == LLAISYS_DTYPE_BF16) {
        const uint16_t *ip = reinterpret_cast<const uint16_t *>(in);
        uint16_t *op = reinterpret_cast<uint16_t *>(out);
        for (size_t idx = base0; idx < total; idx += stride) {
            const size_t i = idx / half, j = idx - i * half;
            const float p = static_cast<float>(pos_ids[i]);
            const float angle = p / powf(theta, 2.0f * static_cast<float>(j) / static_cast<float>(head_dim));
            const float ang_r = fmodf(angle, 6.2831855f);
            const float cos_a = cosf(ang_r);
            const float sin_a = sinf(ang_r);
            for (size_t h = 0; h < n_heads; h++) {
                const size_t base = (i * n_heads + h) * head_dim;
                const float a = __bfloat162float(__ushort_as_bfloat16(ip[base + j]));
                const float b = __bfloat162float(__ushort_as_bfloat16(ip[base + j + half]));
                op[base + j] = __bfloat16_as_ushort(__float2bfloat16(a * cos_a - b * sin_a));
                op[base + j + half] = __bfloat16_as_ushort(__float2bfloat16(b * cos_a + a * sin_a));
            }
        }
    } else { // LLAISYS_DTYPE_F16
        const uint16_t *ip = reinterpret_cast<const uint16_t *>(in);
        uint16_t *op = reinterpret_cast<uint16_t *>(out);
        for (size_t idx = base0; idx < total; idx += stride) {
            const size_t i = idx / half, j = idx - i * half;
            const float p = static_cast<float>(pos_ids[i]);
            const float angle = p / powf(theta, 2.0f * static_cast<float>(j) / static_cast<float>(head_dim));
            const float ang_r = fmodf(angle, 6.2831855f);
            const float cos_a = cosf(ang_r);
            const float sin_a = sinf(ang_r);
            for (size_t h = 0; h < n_heads; h++) {
                const size_t base = (i * n_heads + h) * head_dim;
                const float a = __half2float(__ushort_as_half(ip[base + j]));
                const float b = __half2float(__ushort_as_half(ip[base + j + half]));
                op[base + j] = __half_as_ushort(__float2half(a * cos_a - b * sin_a));
                op[base + j + half] = __half_as_ushort(__float2half(b * cos_a + a * sin_a));
            }
        }
    }
}

void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids, llaisysDataType_t type,
          float theta, size_t seq_len, size_t n_heads, size_t head_dim) {
    const size_t total = seq_len * (head_dim / 2);
    const size_t need = (total + kBlock - 1) / kBlock;
    const size_t grid = need < kMaxGrid ? need : kMaxGrid;
    rope_kernel<<<grid ? static_cast<unsigned>(grid) : 1, kBlock>>>(
        out, in, reinterpret_cast<const int64_t *>(pos_ids), type, theta, seq_len, n_heads, head_dim);
    sync();
}

} // namespace llaisys::ops::ivcore

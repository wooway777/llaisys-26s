#include "self_attention_nvidia.cuh"

#include "../../nvidia_common.cuh"

#include <cstdint>

// Causal self-attention with GQA. One block per (head, query position).
// Scores are cached in dynamic shared memory; softmax is computed in float
// with the max-subtraction trick.
template <typename T>
__global__ void self_attention_kernel(T *attn_val, const T *q, const T *k, const T *v,
                                      size_t qlen, size_t kvlen, size_t nhead, size_t nkvhead,
                                      size_t dim, float scale) {
    extern __shared__ float scores[]; // [kvlen]

    const size_t h = blockIdx.x / qlen;
    const size_t i = blockIdx.x % qlen;
    const size_t kvh = h / (nhead / nkvhead);
    const size_t allowed = kvlen - qlen + i; // last visible key index
    const T *qi = q + (i * nhead + h) * dim;

    // phase 1: scaled dot-product scores for all visible keys
    for (size_t t = threadIdx.x; t <= allowed; t += blockDim.x) {
        const T *kt = k + (t * nkvhead + kvh) * dim;
        float s = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            s += llaisys::ops::nvidia::to_f32(qi[j]) * llaisys::ops::nvidia::to_f32(kt[j]);
        }
        scores[t] = s * scale;
    }
    __syncthreads();

    // phase 2: block max reduction
    __shared__ float s_red[256];
    float local_max = -INFINITY;
    for (size_t t = threadIdx.x; t <= allowed; t += blockDim.x) {
        local_max = fmaxf(local_max, scores[t]);
    }
    s_red[threadIdx.x] = local_max;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_red[threadIdx.x] = fmaxf(s_red[threadIdx.x], s_red[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float max_score = s_red[0];

    // phase 3: exp and sum reduction
    float local_sum = 0.0f;
    for (size_t t = threadIdx.x; t <= allowed; t += blockDim.x) {
        const float e = expf(scores[t] - max_score);
        scores[t] = e;
        local_sum += e;
    }
    __syncthreads();
    s_red[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_red[0];

    // phase 4: weighted sum of values
    T *y = attn_val + (i * nhead + h) * dim;
    for (size_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float acc = 0.0f;
        for (size_t t = 0; t <= allowed; t++) {
            acc += scores[t] * llaisys::ops::nvidia::to_f32(v[(t * nkvhead + kvh) * dim + j]);
        }
        y[j] = llaisys::ops::nvidia::from_f32<T>(acc * inv_sum);
    }
}

namespace llaisys::ops::nvidia {
void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v,
                    llaisysDataType_t dtype, size_t qlen, size_t kvlen, size_t nhead, size_t nkvhead,
                    size_t dim, float scale) {
    const int block = 256;
    const int grid = static_cast<int>(nhead * qlen);
    const size_t shared_bytes = kvlen * sizeof(float);
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        self_attention_kernel<float><<<grid, block, shared_bytes>>>(
            reinterpret_cast<float *>(attn_val), reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v),
            qlen, kvlen, nhead, nkvhead, dim, scale);
        return;
    case LLAISYS_DTYPE_F16:
        self_attention_kernel<fp16_t><<<grid, block, shared_bytes>>>(
            reinterpret_cast<fp16_t *>(attn_val), reinterpret_cast<const fp16_t *>(q),
            reinterpret_cast<const fp16_t *>(k), reinterpret_cast<const fp16_t *>(v),
            qlen, kvlen, nhead, nkvhead, dim, scale);
        return;
    case LLAISYS_DTYPE_BF16:
        self_attention_kernel<bf16_t><<<grid, block, shared_bytes>>>(
            reinterpret_cast<bf16_t *>(attn_val), reinterpret_cast<const bf16_t *>(q),
            reinterpret_cast<const bf16_t *>(k), reinterpret_cast<const bf16_t *>(v),
            qlen, kvlen, nhead, nkvhead, dim, scale);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia

#include "self_attention_nvidia.hpp"

#include "../../../device/nvidia/nvidia_common.cuh"

#include <cmath>

#define ATTN_BLOCK_SIZE 256

// Stage 1: scores[lh, j] = (q[l, h] . k[j, kvh]) * scale, with causal mask.
// One thread per (lh, j), lh = l * nh + h.
template <typename T>
__global__ void attnScoreKernel(float *scores, const T *q, const T *k, size_t qlen, size_t kvlen, size_t nh,
                                size_t nkvh, size_t head_dim, float scale) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = qlen * nh * kvlen;
    if (t >= total) {
        return;
    }

    size_t j = t % kvlen;
    size_t lh = t / kvlen;
    size_t l = lh / nh;
    size_t h = lh % nh;
    size_t kvh = h / (nh / nkvh);

    float s;
    if (j > l + kvlen - qlen) {
        s = -INFINITY; // causal mask
    } else {
        float acc = 0.0f;
        const T *qv = q + lh * head_dim;
        const T *kv = k + (j * nkvh + kvh) * head_dim;
        for (size_t d = 0; d < head_dim; d++) {
            acc += toFloat(qv[d]) * toFloat(kv[d]);
        }
        s = acc * scale;
    }
    scores[t] = s;
}

// Stage 2: numerically stable softmax over each row, in place. One block per row.
__global__ void attnSoftmaxKernel(float *scores, size_t kvlen) {
    __shared__ float s_red[ATTN_BLOCK_SIZE];
    float *row = scores + (size_t)blockIdx.x * kvlen;
    size_t tid = threadIdx.x;

    // Row max via tree reduction.
    float m = -INFINITY;
    for (size_t j = tid; j < kvlen; j += ATTN_BLOCK_SIZE) {
        m = fmaxf(m, row[j]);
    }
    s_red[tid] = m;
    __syncthreads();
    for (size_t stride = ATTN_BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_red[tid] = fmaxf(s_red[tid], s_red[tid + stride]);
        }
        __syncthreads();
    }
    m = s_red[0];
    __syncthreads();

    // Sum of exp(x - max) via tree reduction.
    float sum = 0.0f;
    for (size_t j = tid; j < kvlen; j += ATTN_BLOCK_SIZE) {
        sum += expf(row[j] - m); // exp(-inf) == 0 for masked positions
    }
    s_red[tid] = sum;
    __syncthreads();
    for (size_t stride = ATTN_BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_red[tid] += s_red[tid + stride];
        }
        __syncthreads();
    }
    float inv = 1.0f / s_red[0];

    for (size_t j = tid; j < kvlen; j += ATTN_BLOCK_SIZE) {
        row[j] = expf(row[j] - m) * inv;
    }
}

// Stage 3: attn_val[lh, d] = sum_j scores[lh, j] * v[j, kvh, d].
// One thread per (lh, d).
template <typename T>
__global__ void attnOutKernel(T *attn_val, const float *scores, const T *v, size_t out_numel, size_t kvlen,
                              size_t nh, size_t nkvh, size_t head_dim) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= out_numel) {
        return;
    }
    size_t d = t % head_dim;
    size_t lh = t / head_dim;
    size_t h = lh % nh;
    size_t kvh = h / (nh / nkvh);

    const float *row = scores + lh * kvlen;
    float acc = 0.0f;
    for (size_t j = 0; j < kvlen; j++) {
        acc += row[j] * toFloat(v[(j * nkvh + kvh) * head_dim + d]);
    }
    attn_val[t] = fromFloat<T>(acc);
}

namespace llaisys::ops::nvidia {
void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v,
                    llaisysDataType_t type, size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t head_dim,
                    float scale) {
    // Scratch buffer for float32 attention scores.
    float *scores = nullptr;
    checkCudaError(cudaMalloc(&scores, qlen * nh * kvlen * sizeof(float)));

    dim3 blockDim(ATTN_BLOCK_SIZE);
    size_t score_numel = qlen * nh * kvlen;
    size_t out_numel = qlen * nh * head_dim;
    dim3 scoreGrid((score_numel + blockDim.x - 1) / blockDim.x);
    dim3 softmaxGrid(qlen * nh);
    dim3 outGrid((out_numel + blockDim.x - 1) / blockDim.x);

    switch (type) {
    case LLAISYS_DTYPE_F32:
        attnScoreKernel<float><<<scoreGrid, blockDim>>>(scores, reinterpret_cast<const float *>(q),
                                                        reinterpret_cast<const float *>(k), qlen, kvlen, nh, nkvh,
                                                        head_dim, scale);
        checkCudaError(cudaGetLastError());
        attnSoftmaxKernel<<<softmaxGrid, blockDim>>>(scores, kvlen);
        checkCudaError(cudaGetLastError());
        attnOutKernel<float><<<outGrid, blockDim>>>(reinterpret_cast<float *>(attn_val), scores,
                                                    reinterpret_cast<const float *>(v), out_numel, kvlen, nh, nkvh,
                                                    head_dim);
        break;
    case LLAISYS_DTYPE_BF16:
        attnScoreKernel<__nv_bfloat16><<<scoreGrid, blockDim>>>(scores, reinterpret_cast<const __nv_bfloat16 *>(q),
                                                                reinterpret_cast<const __nv_bfloat16 *>(k), qlen,
                                                                kvlen, nh, nkvh, head_dim, scale);
        checkCudaError(cudaGetLastError());
        attnSoftmaxKernel<<<softmaxGrid, blockDim>>>(scores, kvlen);
        checkCudaError(cudaGetLastError());
        attnOutKernel<__nv_bfloat16><<<outGrid, blockDim>>>(reinterpret_cast<__nv_bfloat16 *>(attn_val), scores,
                                                            reinterpret_cast<const __nv_bfloat16 *>(v), out_numel,
                                                            kvlen, nh, nkvh, head_dim);
        break;
    case LLAISYS_DTYPE_F16:
        attnScoreKernel<__half><<<scoreGrid, blockDim>>>(scores, reinterpret_cast<const __half *>(q),
                                                         reinterpret_cast<const __half *>(k), qlen, kvlen, nh, nkvh,
                                                         head_dim, scale);
        checkCudaError(cudaGetLastError());
        attnSoftmaxKernel<<<softmaxGrid, blockDim>>>(scores, kvlen);
        checkCudaError(cudaGetLastError());
        attnOutKernel<__half><<<outGrid, blockDim>>>(reinterpret_cast<__half *>(attn_val), scores,
                                                     reinterpret_cast<const __half *>(v), out_numel, kvlen, nh, nkvh,
                                                     head_dim);
        break;
    default:
        cudaFree(scores);
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    checkCudaError(cudaGetLastError());
    checkCudaError(cudaDeviceSynchronize());
    checkCudaError(cudaFree(scores));
}
} // namespace llaisys::ops::nvidia

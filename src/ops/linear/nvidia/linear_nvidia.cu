#include "linear_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>

namespace {
constexpr int kTileM = 256; // 每个 block 处理的输出维度 m 个数
constexpr int kTileN = 32;  // 内层归约 tile 大小
constexpr int kPad = 1;     // s_w 行 padding,避免 shared memory bank conflict
} // namespace

// 共享内存 tiling 版 linear:out[b][m] = Σ_n in[b][n] * W[m][n] (+ bias[m])
//
// naive 版本中每个线程独立读 weight[m][*],warp 内 m 连续 → 地址步长为
// in_features*sizeof(T)(16KB),每个 cache line 只用到 4/8 字节,带宽利用率极低。
// 本版本把 weight 与 in 按 tile 以 coalesced 方式读入共享内存再累加:
//   - 每个 block 处理一行 b 的 TILE_M 个输出 m;
//   - 内层循环按 TILE_N 分块,先加载 in[b][n0:n0+TILE_N] 与
//     weight[m0:m0+TILE_M][n0:n0+TILE_N] 到 shared memory(全局读全部连续),
//     再做 TILE_N 次 FMA;
//   - s_w 每行 padding 1 个 float,使 warp 内线程读 s_w[tid][n] 时无 bank conflict。
template <typename T>
__global__ void linear_kernel(T *out, const T *in, const T *weight, const T *bias,
                              size_t batch_size, size_t in_features, size_t out_features) {
    constexpr int TILE_M = kTileM;
    constexpr int TILE_N = kTileN;
    constexpr int STRIDE = TILE_N + kPad; // 33
    __shared__ float s_in[TILE_N];
    __shared__ float s_w[TILE_M * STRIDE];

    const int tid = threadIdx.x;
    const size_t m_tiles = (out_features + TILE_M - 1) / TILE_M;
    const size_t b = blockIdx.x / m_tiles;
    const size_t mt = blockIdx.x % m_tiles;
    const size_t m0 = mt * TILE_M;
    const size_t m = m0 + static_cast<size_t>(tid);

    const T *in_row = in + b * in_features;

    float acc = 0.0f;
    const size_t n_tiles = (in_features + TILE_N - 1) / TILE_N;
    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * TILE_N;
        // in tile:TILE_N 个连续元素(仅前 TILE_N 个线程写)
        if (tid < TILE_N) {
            const size_t n = n0 + static_cast<size_t>(tid);
            s_in[tid] = (n < in_features)
                            ? llaisys::ops::nvidia::to_float(in_row[n])
                            : 0.0f;
        }
        // weight tile:TILE_M × TILE_N,coalesced 读入,越界补 0
        for (int i = tid; i < TILE_M * TILE_N; i += static_cast<int>(blockDim.x)) {
            const int row = i / TILE_N;
            const int col = i % TILE_N;
            const size_t gm = m0 + static_cast<size_t>(row);
            const size_t gn = n0 + static_cast<size_t>(col);
            s_w[row * STRIDE + col] =
                (gm < out_features && gn < in_features)
                    ? llaisys::ops::nvidia::to_float(weight[gm * in_features + gn])
                    : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < TILE_N; ++n) {
            acc += s_in[n] * s_w[tid * STRIDE + n];
        }
        __syncthreads();
    }

    if (m < out_features) {
        if (bias)
            acc += llaisys::ops::nvidia::to_float(bias[m]);
        out[b * out_features + m] = llaisys::ops::nvidia::from_float<T>(acc);
    }
}

namespace llaisys::ops::nvidia {

void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t type, size_t batch_size,
            size_t in_features, size_t out_features) {
    const size_t block = kTileM;
    const size_t m_tiles = (out_features + kTileM - 1) / kTileM;
    const size_t grid = batch_size * m_tiles;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        linear_kernel<<<grid, block>>>(reinterpret_cast<float *>(out),
                                       reinterpret_cast<const float *>(in),
                                       reinterpret_cast<const float *>(weight),
                                       reinterpret_cast<const float *>(bias),
                                       batch_size, in_features, out_features);
        return;
    case LLAISYS_DTYPE_BF16:
        linear_kernel<<<grid, block>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                       reinterpret_cast<const llaisys::bf16_t *>(in),
                                       reinterpret_cast<const llaisys::bf16_t *>(weight),
                                       reinterpret_cast<const llaisys::bf16_t *>(bias),
                                       batch_size, in_features, out_features);
        return;
    case LLAISYS_DTYPE_F16:
        linear_kernel<<<grid, block>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                       reinterpret_cast<const llaisys::fp16_t *>(in),
                                       reinterpret_cast<const llaisys::fp16_t *>(weight),
                                       reinterpret_cast<const llaisys::fp16_t *>(bias),
                                       batch_size, in_features, out_features);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia

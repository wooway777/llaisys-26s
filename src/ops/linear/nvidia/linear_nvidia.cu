#include "linear_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>

namespace {
constexpr int kTileM = 256; // 每个 block 处理的输出维度 m 个数
constexpr int kTileB = 8;   // 每个 block 同时处理的 batch 行数(共享 weight 切片)
constexpr int kTileN = 32;  // 内层归约 tile 大小
constexpr int kPad = 1;     // s_w 行 padding,避免 shared memory bank conflict
} // namespace

// 共享内存 tiling 版 linear:out[b][m] = Σ_n in[b][n] * W[m][n] (+ bias[m])
//
// 第一版 tiling 每个 block 只处理一行 b,导致 weight 切片(256×4096)被
// 每个 batch 行重复加载,全局读取量膨胀 ~512 倍。本版本每个 block 同时
// 处理 TILE_B 行 b × TILE_M 个 m,weight 切片在 block 内被 TILE_B 行复用,
// 全局 weight 流量降为 1/TILE_B。
//
// 访存模式:
//   - s_w / s_in 均以 coalesced 方式从 global 读入 shared memory;
//   - 计算时 warp 内线程读 s_w[tid][n] 无 bank conflict(行 padding 1),
//     读 s_in[bl][n] 为广播。
template <typename T>
__global__ void linear_kernel(T *out, const T *in, const T *weight, const T *bias,
                              size_t batch_size, size_t in_features, size_t out_features) {
    constexpr int TILE_M = kTileM;
    constexpr int TILE_B = kTileB;
    constexpr int TILE_N = kTileN;
    constexpr int STRIDE = TILE_N + kPad; // 33
    __shared__ float s_w[TILE_M * STRIDE];
    __shared__ float s_in[TILE_B * TILE_N];

    const int tid = threadIdx.x;
    const size_t m_tiles = (out_features + TILE_M - 1) / TILE_M;
    const size_t b_tiles = (batch_size + TILE_B - 1) / TILE_B;
    const size_t mt = blockIdx.x % m_tiles;
    const size_t bt = blockIdx.x / m_tiles;
    const size_t m0 = mt * TILE_M;
    const size_t b0 = bt * TILE_B;
    const size_t m = m0 + static_cast<size_t>(tid);

    float acc[TILE_B];
#pragma unroll
    for (int bl = 0; bl < TILE_B; ++bl)
        acc[bl] = 0.0f;

    const size_t n_tiles = (in_features + TILE_N - 1) / TILE_N;
    for (size_t nt = 0; nt < n_tiles; ++nt) {
        const size_t n0 = nt * TILE_N;
        // in tile:TILE_B × TILE_N,coalesced,越界补 0
        for (int i = tid; i < TILE_B * TILE_N; i += static_cast<int>(blockDim.x)) {
            const int bl = i / TILE_N;
            const int col = i % TILE_N;
            const size_t bb = b0 + static_cast<size_t>(bl);
            const size_t gn = n0 + static_cast<size_t>(col);
            s_in[i] = (bb < batch_size && gn < in_features)
                          ? llaisys::ops::nvidia::to_float(in[bb * in_features + gn])
                          : 0.0f;
        }
        // weight tile:TILE_M × TILE_N,coalesced,越界补 0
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
        for (int bl = 0; bl < TILE_B; ++bl) {
#pragma unroll
            for (int n = 0; n < TILE_N; ++n) {
                acc[bl] += s_in[bl * TILE_N + n] * s_w[tid * STRIDE + n];
            }
        }
        __syncthreads();
    }

    if (m < out_features) {
        for (int bl = 0; bl < TILE_B; ++bl) {
            const size_t b = b0 + static_cast<size_t>(bl);
            if (b < batch_size) {
                float v = acc[bl];
                if (bias)
                    v += llaisys::ops::nvidia::to_float(bias[m]);
                out[b * out_features + m] = llaisys::ops::nvidia::from_float<T>(v);
            }
        }
    }
}

namespace llaisys::ops::nvidia {

void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t type, size_t batch_size,
            size_t in_features, size_t out_features) {
    const size_t block = kTileM;
    const size_t m_tiles = (out_features + kTileM - 1) / kTileM;
    const size_t b_tiles = (batch_size + kTileB - 1) / kTileB;
    const size_t grid = b_tiles * m_tiles;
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

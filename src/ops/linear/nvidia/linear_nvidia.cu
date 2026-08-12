#include "linear_nvidia.hpp"

#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace llaisys::ops::nvidia {

/**
 * @brief Warp 级的树状累加规约函数（Warp Reduction via Register Shuffle）
 * 
 * @param val 当前线程在寄存器中持有的局部累加和
 * @return float 线程 0 返回 Warp 内 32 个线程的总和，其他线程返回值无意义
 * 
 * 原理：
 * 利用 CUDA 硬件级别的 __shfl_down_sync 指令，在 32 个线程（1 个 Warp）之间直接交换寄存器数据，
 * 无需经过 Shared Memory 或 Global Memory，仅需 5 个硬件周期即可完成 32 个数的求和。
 */
__device__ __forceinline__ float warp_reduce_sum(float val) {
    // mask 0xffffffff 表示 Warp 内所有 32 个线程全参与规约
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        // 每个线程从 (当前线程 ID + offset) 的线程获取 val 值并相加
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

/**
 * @brief 内存合并访问优化的线性层/矩阵乘法 Kernel
 * 
 * 【映射架构】：
 * - 1 个 Warp (32 个线程) 协作计算输出矩阵 Y 中的 1 个点 Y[row, oc]。
 * - 线程 blockDim.x 设为 256，即 1 个 Block 包含 8 个 Warp，可并行计算 8 个输出点。
 * 
 * 【显存合并访问 (Memory Coalescing)】：
 * - 线程 lane_id (0~31) 负责点积在 K 维度的并行读取。
 * - 线程 0 读取 W[oc, 0], 线程 1 读取 W[oc, 1] ... 线程 31 读取 W[oc, 31]。
 * - 这 32 个内存地址在物理显存中完全连续，触发 GPU 128-Byte 合并读取，显存带宽利用率达到 100%。
 */
template <typename T>
__global__ void linear_coalesced_kernel(T *out, const T *in, const T *weight, const T *bias,
                                       size_t rows, size_t in_features, size_t out_features) {
    // 1. 获取线程在当前 Warp 内的编号 (0 ~ 31) 和 Warp 在当前 Block 内的编号 (0 ~ 7)
    const int lane_id = threadIdx.x % 32;
    const int warp_id = threadIdx.x / 32;
    const int warps_per_block = blockDim.x / 32;

    // 2. 总计算任务数：输出点总数 M * N
    const size_t total_outputs = rows * out_features;

    // 3. 计算当前 Warp 在全局中的逻辑编号 (Global Warp ID)
    const size_t global_warp_id = blockIdx.x * warps_per_block + warp_id;
    const size_t total_warps = gridDim.x * warps_per_block;

    // 4. 网格跨步循环 (Grid-Stride Loop)，每个 Warp 处理 1 个输出点 out_idx
    for (size_t out_idx = global_warp_id; out_idx < total_outputs; out_idx += total_warps) {
        // 计算当前输出点对应的输入行号 (row) 和输出通道号 (oc)
        const size_t row = out_idx / out_features;
        const size_t oc = out_idx % out_features;

        // 定位输入向量和权重矩阵行的起始指针
        const T *in_row = in + row * in_features;
        const T *weight_row = weight + oc * in_features;

        // 5. 跨步 32 进行点积累加（合并访存核心）
        float local_sum = 0.0f;
        for (size_t k = lane_id; k < in_features; k += 32) {
            // lane_id = 0~31 访问连续物理内存，产生极高的 L2 Cache 命中率和合并带宽
            local_sum += to_float(in_row[k]) * to_float(weight_row[k]);
        }

        // 6. Warp 内树状规约，将 32 个线程的 local_sum 汇总
        float aggregate_sum = warp_reduce_sum(local_sum);

        // 7. 规约结果写回：仅由 Warp 的主线程 (lane_id == 0) 负责写回全局显存
        if (lane_id == 0) {
            if (bias != nullptr) {
                aggregate_sum += to_float(bias[oc]);
            }
            out[out_idx] = from_float<T>(aggregate_sum);
        }
    }
}

void linear(std::byte *out,
            const std::byte *in,
            const std::byte *weight,
            const std::byte *bias,
            llaisysDataType_t dtype,
            size_t rows,
            size_t in_features,
            size_t out_features) {
    
    // 线程配置：
    // - 每个 Block 配置 256 个线程 = 8 个 Warp
    // - 任务分配：每个 Warp 处理 1 个输出点
    const size_t threads_per_block = 256;
    const size_t warps_per_block = threads_per_block / 32;
    const size_t total_outputs = rows * out_features;

    // 计算所需的 Block 数量
    size_t blocks = (total_outputs + warps_per_block - 1) / warps_per_block;
    if (blocks > 65535) blocks = 65535; // 防止超过 CUDA 1D Grid 维度限制

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        linear_coalesced_kernel<<<dim3(blocks), dim3(threads_per_block)>>>(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            reinterpret_cast<const float *>(bias),
            rows, in_features, out_features);
        break;
    case LLAISYS_DTYPE_F16:
        linear_coalesced_kernel<<<dim3(blocks), dim3(threads_per_block)>>>(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            reinterpret_cast<const llaisys::fp16_t *>(bias),
            rows, in_features, out_features);
        break;
    case LLAISYS_DTYPE_BF16:
        linear_coalesced_kernel<<<dim3(blocks), dim3(threads_per_block)>>>(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            reinterpret_cast<const llaisys::bf16_t *>(bias),
            rows, in_features, out_features);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia
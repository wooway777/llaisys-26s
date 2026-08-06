// ============ RMSNorm CPU 实现 ============
// RMS = Root Mean Square（均方根）。RMSNorm 全称 Root Mean Square Normalization。
//
// 数学逻辑（对每一行独立处理，行内共享一个缩放因子）：
//   1. 计算该行的均方根倒数作为缩放因子：
//        mean_square = (Σ x[j]^2) / D          —— 注意先除以 D，再开方，再加 eps
//        scale       = 1 / sqrt(mean_square + eps)
//   2. 每个输出特征 = 原特征 × scale × weight[col]
//
// weight 的含义（真实类比：混音器 / 相机曝光）：
//   scale 是"整行共用的一个标量"，只调整整体幅度，不改变特征间相对比例。
//   类似混音器统一拉音量、或相机统一调曝光——所有通道一起变亮/变暗。
//   weight[col] 是"每个特征独立的增益"，用于改变特征间的相对比例，
//   类似混音器单独推某个音轨、或相机单独调某个颜色通道。
//   它不参与计算，而是从模型权重文件加载（训练得到），例如 Qwen2 的 layernorm.weight。
//   归一化把整体幅度压平后，模型需要 weight 重新学回每个特征应有的重要程度。

#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <type_traits>

namespace {
template <typename T>
void rms_norm_(T *out,
               const T *in,
               const T *weight,
               size_t rows,
               size_t columns,
               float eps) {
    for (size_t row = 0; row < rows; row++) {
        // 第一遍：累加当前行所有特征的平方
        float sum_square = 0.0f;
        for (size_t col = 0; col < columns; col++) {
            const float x = llaisys::utils::cast<float>(in[row * columns + col]);
            sum_square += x * x;
        }

        // 均方根倒数：先除以 D 求均方，再加 eps，再开方取倒数
        const float mean_square = sum_square / static_cast<float>(columns);
        const float scale = 1.0f / std::sqrt(mean_square + eps);

        // 第二遍：归一化并应用逐特征 weight
        for (size_t col = 0; col < columns; col++) {
            const float x = llaisys::utils::cast<float>(in[row * columns + col]);
            const float w = llaisys::utils::cast<float>(weight[col]);
            out[row * columns + col] = llaisys::utils::cast<T>(x * scale * w);
        }
    }
}
} // namespace

namespace llaisys::ops::cpu {
void rms_norm(std::byte *out,
              const std::byte *in,
              const std::byte *weight,
              llaisysDataType_t dtype,
              size_t rows,
              size_t columns,
              float eps) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out),
                         reinterpret_cast<const float *>(in),
                         reinterpret_cast<const float *>(weight),
                         rows, columns, eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<llaisys::fp16_t *>(out),
                         reinterpret_cast<const llaisys::fp16_t *>(in),
                         reinterpret_cast<const llaisys::fp16_t *>(weight),
                         rows, columns, eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<llaisys::bf16_t *>(out),
                         reinterpret_cast<const llaisys::bf16_t *>(in),
                         reinterpret_cast<const llaisys::bf16_t *>(weight),
                         rows, columns, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu

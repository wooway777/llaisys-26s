#pragma once

#include "llaisys/models/qwen2.h"
#include "../../tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

namespace llaisys::models {

class Qwen2Model final {
public:
    Qwen2Model(
        const LlaisysQwen2Meta &meta,
        llaisysDeviceType_t device,
        int device_id);

    ~Qwen2Model();

    Qwen2Model(const Qwen2Model &) = delete;
    Qwen2Model &operator=(const Qwen2Model &) = delete;

    // 返回 C 接口需要访问的全部模型权重。
    LlaisysQwen2Weights *weights() noexcept;

    // 执行推理，并在连续调用之间复用 KV Cache
    std::int64_t infer(
        const std::int64_t *token_ids,
        std::size_t ntoken);

private:
    // 创建一个权重张量，并由当前模型负责管理其生命周期。
    llaisysTensor_t createWeight(
        std::initializer_list<std::size_t> shape);
    // 创建推理期间使用的临时张量。
    tensor_t createTensor(
        const std::vector<std::size_t> &shape,
        llaisysDataType_t dtype) const;

    // 根据当前序列长度动态扩大 KV Cache。
    void ensureCacheCapacity(std::size_t required);

    // 在同一设备的两个连续张量之间同步复制。
    void copyTensorData(
        tensor_t destination,
        tensor_t source) const;

    // 开始一段新对话时重置缓存状态。
    void resetCache() noexcept;

    // 计算一批新 Token，并返回下一个 Token。
    std::int64_t forward(
        const std::int64_t *token_ids,
        std::size_t start_position,
        std::size_t token_count);

private:
    LlaisysQwen2Meta _meta;
    llaisysDeviceType_t _device;
    int _device_id;

    LlaisysQwen2Weights _weights{};

    // 使用 unique_ptr 统一管理所有张量句柄。
    std::vector<std::unique_ptr<LlaisysTensor>> _owned_weights;

    // 下面这些数组分别保存每一层的权重句柄。
    std::vector<llaisysTensor_t> _attn_norm_w;
    std::vector<llaisysTensor_t> _attn_q_w;
    std::vector<llaisysTensor_t> _attn_q_b;
    std::vector<llaisysTensor_t> _attn_k_w;
    std::vector<llaisysTensor_t> _attn_k_b;
    std::vector<llaisysTensor_t> _attn_v_w;
    std::vector<llaisysTensor_t> _attn_v_b;
    std::vector<llaisysTensor_t> _attn_o_w;

    std::vector<llaisysTensor_t> _mlp_norm_w;
    std::vector<llaisysTensor_t> _mlp_gate_w;
    std::vector<llaisysTensor_t> _mlp_up_w;
    std::vector<llaisysTensor_t> _mlp_down_w;

    // 每一层分别保存 Key Cache 和 Value Cache。
    std::vector<tensor_t> _key_cache;
    std::vector<tensor_t> _value_cache;

    // 已经写入缓存的 Token 数量及当前缓存容量。
    std::size_t _cache_length = 0;
    std::size_t _cache_capacity = 0;

    // 用于判断下一次调用是不是当前序列的延续。
    std::vector<std::int64_t> _token_history;

    // 相同输入重复调用时直接返回上次预测结果。
    std::int64_t _last_prediction = -1;
};

} // namespace llaisys::models

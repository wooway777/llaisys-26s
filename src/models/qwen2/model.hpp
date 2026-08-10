#pragma once

#include "llaisys/models/qwen2.h"

#include "../../tensor/tensor.hpp"

#include <vector>

namespace llaisys::models {

struct Qwen2Weights {
    tensor_t in_embed;
    tensor_t out_embed;
    tensor_t out_norm_w;

    std::vector<tensor_t> attn_norm_w;
    std::vector<tensor_t> attn_q_w;
    std::vector<tensor_t> attn_q_b;
    std::vector<tensor_t> attn_k_w;
    std::vector<tensor_t> attn_k_b;
    std::vector<tensor_t> attn_v_w;
    std::vector<tensor_t> attn_v_b;
    std::vector<tensor_t> attn_o_w;

    std::vector<tensor_t> mlp_norm_w;
    std::vector<tensor_t> mlp_gate_w;
    std::vector<tensor_t> mlp_up_w;
    std::vector<tensor_t> mlp_down_w;
};

class Qwen2Model {
private:
    LlaisysQwen2Meta _meta;
    llaisysDeviceType_t _device;
    std::vector<int> _device_ids;
    Qwen2Weights _weights;
    std::vector<tensor_t> _k_cache;
    std::vector<tensor_t> _v_cache;
    size_t _cache_length = 0;
    size_t _cache_capacity = 0;

    void ensureCacheCapacity(size_t required_capacity);

public:
    Qwen2Model(
        const LlaisysQwen2Meta &meta,
        llaisysDeviceType_t device,
        const int *device_ids,
        int ndevice);

    ~Qwen2Model() = default;

    const LlaisysQwen2Meta &meta() const;
    llaisysDeviceType_t device() const;
    const std::vector<int> &deviceIds() const;
    Qwen2Weights &weights();
    const Qwen2Weights &weights() const;
    int64_t infer(const int64_t *token_ids, size_t ntoken);
};

} // namespace llaisys::models

#pragma once

#include "../../tensor/tensor.hpp"
#include "llaisys/models/qwen2.h"

#include <cstdint>
#include <vector>

namespace llaisys::models {

struct Qwen2LayerWeights {
    tensor_t attn_norm_w;
    tensor_t q_w;
    tensor_t q_b;
    tensor_t k_w;
    tensor_t k_b;
    tensor_t v_w;
    tensor_t v_b;
    tensor_t o_w;
    tensor_t mlp_norm_w;
    tensor_t gate_w;
    tensor_t up_w;
    tensor_t down_w;
};

struct Qwen2Weights {
    tensor_t in_embed;
    tensor_t out_embed;
    tensor_t out_norm_w;
    std::vector<Qwen2LayerWeights> layers;
};

class Qwen2Model {
public:
    Qwen2Model(
        const LlaisysQwen2Meta &meta,
        llaisysDeviceType_t device,
        int device_id);
    
    const LlaisysQwen2Meta &meta() const {
        return _meta;
    }

    void setWeights(Qwen2Weights weights);

    // 清空逻辑 KV Cache，不需要逐字节清零。
    void reset();

    // token_ids 是新增 token，不是完整历史。
    int64_t infer(const int64_t *token_ids, size_t ntoken);

private:
    tensor_t createTensor(const std::vector<size_t> &shape) const;

    void appendToCache(
        tensor_t cache,
        tensor_t values,
        size_t start_pos) const;

    void validateWeights() const;

    LlaisysQwen2Meta _meta;
    llaisysDeviceType_t _device;
    int _device_id;
    size_t _position = 0;

    Qwen2Weights _weights;

    // 每层分别维护 K / V Cache。
    std::vector<tensor_t> _key_cache;
    std::vector<tensor_t> _value_cache;
};

} // namespace llaisys::models
#pragma once

#include "../../tensor/tensor.hpp"
#include "llaisys/models/qwen2.h"

#include <vector>

namespace llaisys::models {

class Qwen2Model {
public:
    Qwen2Model(const LlaisysQwen2Meta &meta, llaisysDeviceType_t device, const int *device_ids, int ndevice);
    ~Qwen2Model();

    LlaisysQwen2Weights *weights();
    int64_t infer(const int64_t *token_ids, size_t ntoken);

    // Weight tensors
    tensor_t in_embed;   // [voc, hs]
    tensor_t out_embed;  // [voc, hs] (tied with in_embed typically)
    tensor_t out_norm_w; // [hs]

    struct Layer {
        tensor_t attn_norm_w;   // [hs]
        tensor_t attn_q_w;      // [nh * hd, hs]
        tensor_t attn_q_b;      // [nh * hd]
        tensor_t attn_k_w;      // [nkvh * hd, hs]
        tensor_t attn_k_b;      // [nkvh * hd]
        tensor_t attn_v_w;      // [nkvh * hd, hs]
        tensor_t attn_v_b;      // [nkvh * hd]
        tensor_t attn_o_w;      // [hs, nh * hd]
        tensor_t mlp_norm_w;    // [hs]
        tensor_t mlp_gate_w;    // [di, hs]
        tensor_t mlp_up_w;      // [di, hs]
        tensor_t mlp_down_w;    // [hs, di]

        // KV cache
        tensor_t k_cache;
        tensor_t v_cache;
        size_t cache_len = 0;
    };

    std::vector<Layer> layers;

    LlaisysQwen2Meta meta;
    llaisysDeviceType_t device_type;
    int device_id;
};

} // namespace llaisys::models

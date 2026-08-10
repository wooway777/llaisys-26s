#pragma once

#include "llaisys/models/qwen2.h"

#include "../../llaisys/llaisys_tensor.hpp"

#include <memory>
#include <vector>

namespace llaisys::models {


class Qwen2Model {
private:
    LlaisysQwen2Meta _meta;
    llaisysDeviceType_t _device_type;
    int _device_id;

    
    tensor_t _in_embed;
    tensor_t _out_embed;
    tensor_t _out_norm_w;
    std::vector<tensor_t> _attn_norm_w;
    std::vector<tensor_t> _attn_q_w;
    std::vector<tensor_t> _attn_q_b;
    std::vector<tensor_t> _attn_k_w;
    std::vector<tensor_t> _attn_k_b;
    std::vector<tensor_t> _attn_v_w;
    std::vector<tensor_t> _attn_v_b;
    std::vector<tensor_t> _attn_o_w;
    std::vector<tensor_t> _mlp_norm_w;
    std::vector<tensor_t> _mlp_gate_w;
    std::vector<tensor_t> _mlp_up_w;
    std::vector<tensor_t> _mlp_down_w;


    std::vector<tensor_t> _kcache;
    std::vector<tensor_t> _vcache;
    size_t _pos; 

   
    std::vector<std::unique_ptr<LlaisysTensor>> _handles;
    std::vector<std::unique_ptr<llaisysTensor_t[]>> _handle_arrays;
    LlaisysQwen2Weights _weights;

    llaisysTensor_t _register(const tensor_t &t);
    llaisysTensor_t *_register_array(const std::vector<tensor_t> &ts);

public:
    Qwen2Model(const LlaisysQwen2Meta *meta, llaisysDeviceType_t device, int device_id);
    ~Qwen2Model() = default;

    LlaisysQwen2Weights *weights();
    int64_t infer(const int64_t *token_ids, size_t ntoken);
};

} // namespace llaisys::models

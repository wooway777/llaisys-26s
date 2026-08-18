#pragma once

// ============ Qwen2 模型核心（C++） ============
// 用作业 #1 的 Tensor + 作业 #2 的算子组装 Qwen2 前向推理。
// 支持的模型：DeepSeek-R1-Distill-Qwen-1.5B（即 Qwen2-1.5B，28 层）。
//
// 对外接口（由 src/llaisys/models/qwen2.cc 桥接成 C API）：
//   loadWeight(name, data)  按 safetensors 键名加载权重
//   reset()                 清空 KV cache（新一段对话前调用）
//   infer(tokens, n)        prefill：一次性吃完整段 prompt，返回下一个 token
//   step(token)             decode：输入上一个 token，返回下一个 token

#include "llaisys/models/qwen2.h"

#include "../../tensor/tensor.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llaisys::model {

class Qwen2 {
public:
    Qwen2(const LlaisysQwen2Meta &meta, llaisysDeviceType_t device, int device_id);
    ~Qwen2() = default;

    // 按 safetensors 的键名加载一份权重（H2H/H2D 拷贝进对应张量）
    void loadWeight(const std::string &name, const void *data);
    void reset();                                  // 清 KV cache
    int64_t infer(const int64_t *token_ids, size_t ntoken);  // prefill，返回下一 token
    int64_t step(int64_t token_id);                // decode 一步，返回下一 token

private:
    // 一次完整前向（prefill 与 decode 共用；token 数不同而已）
    void forward(const int64_t *token_ids, size_t ntoken);
    int64_t argmaxLogits(const tensor_t &logits) const;
    tensor_t createTensor(const std::vector<size_t> &shape, llaisysDataType_t dtype) const;

    LlaisysQwen2Meta _meta;
    llaisysDeviceType_t _device;
    int _device_id;

    // ---- 权重张量 ----
    tensor_t _in_embed;    // [voc, hs]  embed_tokens.weight
    tensor_t _out_embed;   // [voc, hs]  lm_head.weight（tied 时为 nullptr，共享 _in_embed）
    tensor_t _out_norm_w;  // [hs]       model.norm.weight
    std::vector<tensor_t> _attn_norm_w;  // input_layernorm.weight
    std::vector<tensor_t> _attn_q_w, _attn_k_w, _attn_v_w, _attn_o_w;
    std::vector<tensor_t> _attn_q_b, _attn_k_b, _attn_v_b;  // DeepSeek-R1-Distill-Qwen 带 q/k/v bias
    std::vector<tensor_t> _mlp_norm_w;   // post_attention_layernorm.weight
    std::vector<tensor_t> _mlp_gate_w, _mlp_up_w, _mlp_down_w;

    // ---- KV cache：每层两块，[cache_len, nkvh, dh] ----
    std::vector<tensor_t> _k_cache, _v_cache;
    size_t _cur_len = 0;   // 已写入缓存的 token 数

    tensor_t _last_logits; // forward 末尾的 logits，infer/step 对它 argmax

    // ---- 预分配激活缓冲区（全模型推理复用，避免 forward 中频繁 cudaMalloc/cudaFree） ----
    tensor_t _buf_tokens;
    tensor_t _buf_pos_t;
    tensor_t _buf_hidden;
    tensor_t _buf_residual;
    tensor_t _buf_h;
    tensor_t _buf_q;
    tensor_t _buf_k;
    tensor_t _buf_v;
    tensor_t _buf_attn3;
    tensor_t _buf_o;
    tensor_t _buf_gate;
    tensor_t _buf_up;
    tensor_t _buf_fused;
    tensor_t _buf_down;
    tensor_t _buf_last_logits;

    tensor_t _buf_max_idx;
    tensor_t _buf_max_val;
    tensor_t _buf_idx_host;
};

} // namespace llaisys::model

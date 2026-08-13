#pragma once

#include "../../tensor/tensor.hpp"

#include <string>
#include <vector>

namespace llaisys::models {

// Per-layer weight bundle for a Qwen2 decoder layer.
struct Qwen2LayerWeights {
    tensor_t attn_norm_w;   // input_layernorm.weight
    tensor_t q_w, q_b;      // self_attn.q_proj
    tensor_t k_w, k_b;      // self_attn.k_proj
    tensor_t v_w, v_b;      // self_attn.v_proj
    tensor_t o_w;           // self_attn.o_proj (no bias)
    tensor_t mlp_norm_w;    // post_attention_layernorm.weight
    tensor_t gate_w;        // mlp.gate_proj
    tensor_t up_w;          // mlp.up_proj
    tensor_t down_w;        // mlp.down_proj
};

class Qwen2Model {
public:
    Qwen2Model(llaisysDataType_t dtype, size_t nlayer, size_t hs, size_t nh,
               size_t nkvh, size_t dh, size_t di, size_t maxseq, size_t voc,
               float eps, float theta, int64_t end_token,
               llaisysDeviceType_t device, int device_id);
    ~Qwen2Model() = default;

    // Bind a weight by safetensors name. Returns true if the name was recognized.
    bool loadWeight(const std::string &name, tensor_t weight);

    // Clear the KV cache.
    void reset();

    // Forward over `tokens` (appending to KV cache). Returns last-position
    // logits tensor [voc] on the model device.
    tensor_t forward(const int64_t *tokens, size_t ntoken);

    llaisysDeviceType_t deviceType() const { return _device; }
    int deviceId() const { return _device_id; }

private:
    // ---- meta ----
    llaisysDataType_t _dtype;
    size_t _nlayer, _hs, _nh, _nkvh, _dh, _di, _maxseq, _voc;
    float _eps;
    float _theta;
    int64_t _end_token;
    llaisysDeviceType_t _device;
    int _device_id;
    float _scale; // 1 / sqrt(dh)

    // ---- weights ----
    tensor_t _in_embed;   // model.embed_tokens.weight
    tensor_t _out_embed;  // lm_head.weight
    tensor_t _out_norm_w; // model.norm.weight
    std::vector<Qwen2LayerWeights> _layers;

    // ---- KV cache ----
    // k_cache[l] / v_cache[l]: [maxseq, nkvh, dh], contiguous.
    std::vector<tensor_t> _k_cache;
    std::vector<tensor_t> _v_cache;
    size_t _cur_len = 0;

    // ---- helpers ----
    tensor_t createTensor(const std::vector<size_t> &shape) const;
    tensor_t makeInt64Tensor(const int64_t *data, size_t n) const;
    void copyIntoCache(tensor_t cache, const tensor_t &src, size_t offset_rows,
                       size_t nrows) const;
};

} // namespace llaisys::models

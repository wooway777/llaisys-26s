#pragma once

#include "../../tensor/tensor.hpp"
#include "llaisys/models/qwen2.h"

#include <vector>

namespace llaisys::models {

// Qwen2 / Qwen2.5 causal language model (e.g. DeepSeek-R1-Distill-Qwen-1.5B).
//
// The model owns every tensor (weights + KV cache) as `llaisysTensor_t`
// handles so that the Python side can fill weights through the C tensor API.
// All the forward-pass computation is implemented in this module on top of
// the primitive ops (embedding / linear / rms_norm / rope / self_attention /
// swiglu / add / argmax) from `src/ops/`.
class Qwen2Model {
public:
    Qwen2Model(const LlaisysQwen2Meta &meta, llaisysDeviceType_t device, int device_id);
    ~Qwen2Model();

    Qwen2Model(const Qwen2Model &) = delete;
    Qwen2Model &operator=(const Qwen2Model &) = delete;

    // Handles of all the weight tensors, owned by the model.
    LlaisysQwen2Weights *weights() { return _w; }

    // Drop the KV cache so a new generation can start on the same model.
    void reset();

    // Run the transformer over `token_ids` (prefill if ntoken > 1, decode if
    // ntoken == 1), appending to the internal KV cache. Returns the argmax
    // next-token id for the last position.
    int64_t infer(const int64_t *token_ids, size_t ntoken);

private:
    // Create a weight / cache tensor and wrap it in a C handle.
    llaisysTensor_t _make_tensor(const std::vector<size_t> &shape);
    // Grow the KV cache so that `needed` (in tokens) fits.
    void _ensure_kv_cap(size_t needed);
    // Device copy used for writing new keys/values into the cache.
    void _copy(llaisysTensor_t dst, llaisysTensor_t src);

    LlaisysQwen2Meta _meta;
    llaisysDeviceType_t _device;
    int _device_id;
    size_t _esize; // element size in bytes
    float _scale;  // attention scale = 1/sqrt(dh)

    LlaisysQwen2Weights *_w;      // owned weight handles
    std::vector<llaisysTensor_t> _k_cache; // [nlayer][kvcap, nkvh, dh]
    std::vector<llaisysTensor_t> _v_cache; // [nlayer][kvcap, nkvh, dh]
    size_t _kvlen = 0; // number of cached tokens
    size_t _kvcap = 0; // allocated capacity
};

} // namespace llaisys::models

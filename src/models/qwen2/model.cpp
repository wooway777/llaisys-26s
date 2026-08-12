#include "model.hpp"

#include <cmath>

#include "../../core/llaisys_core.hpp"
#include "../../llaisys/llaisys_tensor.hpp"
#include "../../utils.hpp"

#include "../../ops/add/op.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"

namespace llaisys::models {

Qwen2Model::Qwen2Model(const LlaisysQwen2Meta &m, llaisysDeviceType_t device,
                       const int *device_ids, int ndevice)
    : meta(m), device_type(device), device_id(device_ids ? device_ids[0] : 0) {

    core::context().setDevice(device_type, device_id);

    // Create weight tensors (placeholder, actual data loaded from Python)
    in_embed = Tensor::create({meta.voc, meta.hs}, meta.dtype, device_type, device_id);
    out_embed = Tensor::create({meta.voc, meta.hs}, meta.dtype, device_type, device_id);
    out_norm_w = Tensor::create({meta.hs}, meta.dtype, device_type, device_id);

    layers.resize(meta.nlayer);
    for (size_t i = 0; i < meta.nlayer; i++) {
        auto &l = layers[i];
        l.attn_norm_w = Tensor::create({meta.hs}, meta.dtype, device_type, device_id);
        l.attn_q_w = Tensor::create({meta.nh * meta.dh, meta.hs}, meta.dtype, device_type, device_id);
        l.attn_q_b = Tensor::create({meta.nh * meta.dh}, meta.dtype, device_type, device_id);
        l.attn_k_w = Tensor::create({meta.nkvh * meta.dh, meta.hs}, meta.dtype, device_type, device_id);
        l.attn_k_b = Tensor::create({meta.nkvh * meta.dh}, meta.dtype, device_type, device_id);
        l.attn_v_w = Tensor::create({meta.nkvh * meta.dh, meta.hs}, meta.dtype, device_type, device_id);
        l.attn_v_b = Tensor::create({meta.nkvh * meta.dh}, meta.dtype, device_type, device_id);
        l.attn_o_w = Tensor::create({meta.hs, meta.nh * meta.dh}, meta.dtype, device_type, device_id);
        l.mlp_norm_w = Tensor::create({meta.hs}, meta.dtype, device_type, device_id);
        l.mlp_gate_w = Tensor::create({meta.di, meta.hs}, meta.dtype, device_type, device_id);
        l.mlp_up_w = Tensor::create({meta.di, meta.hs}, meta.dtype, device_type, device_id);
        l.mlp_down_w = Tensor::create({meta.hs, meta.di}, meta.dtype, device_type, device_id);
    }
}

Qwen2Model::~Qwen2Model() = default;

LlaisysQwen2Weights *Qwen2Model::weights() {
    auto *w = new LlaisysQwen2Weights();

    w->in_embed = new LlaisysTensor{in_embed};
    w->out_embed = new LlaisysTensor{out_embed};
    w->out_norm_w = new LlaisysTensor{out_norm_w};

    w->attn_norm_w = new llaisysTensor_t[meta.nlayer];
    w->attn_q_w = new llaisysTensor_t[meta.nlayer];
    w->attn_q_b = new llaisysTensor_t[meta.nlayer];
    w->attn_k_w = new llaisysTensor_t[meta.nlayer];
    w->attn_k_b = new llaisysTensor_t[meta.nlayer];
    w->attn_v_w = new llaisysTensor_t[meta.nlayer];
    w->attn_v_b = new llaisysTensor_t[meta.nlayer];
    w->attn_o_w = new llaisysTensor_t[meta.nlayer];
    w->mlp_norm_w = new llaisysTensor_t[meta.nlayer];
    w->mlp_gate_w = new llaisysTensor_t[meta.nlayer];
    w->mlp_up_w = new llaisysTensor_t[meta.nlayer];
    w->mlp_down_w = new llaisysTensor_t[meta.nlayer];

    for (size_t i = 0; i < meta.nlayer; i++) {
        w->attn_norm_w[i] = new LlaisysTensor{layers[i].attn_norm_w};
        w->attn_q_w[i] = new LlaisysTensor{layers[i].attn_q_w};
        w->attn_q_b[i] = new LlaisysTensor{layers[i].attn_q_b};
        w->attn_k_w[i] = new LlaisysTensor{layers[i].attn_k_w};
        w->attn_k_b[i] = new LlaisysTensor{layers[i].attn_k_b};
        w->attn_v_w[i] = new LlaisysTensor{layers[i].attn_v_w};
        w->attn_v_b[i] = new LlaisysTensor{layers[i].attn_v_b};
        w->attn_o_w[i] = new LlaisysTensor{layers[i].attn_o_w};
        w->mlp_norm_w[i] = new LlaisysTensor{layers[i].mlp_norm_w};
        w->mlp_gate_w[i] = new LlaisysTensor{layers[i].mlp_gate_w};
        w->mlp_up_w[i] = new LlaisysTensor{layers[i].mlp_up_w};
        w->mlp_down_w[i] = new LlaisysTensor{layers[i].mlp_down_w};
    }

    return w;
}

int64_t Qwen2Model::infer(const int64_t *token_ids, size_t ntoken) {
    core::context().setDevice(device_type, device_id);

    size_t hs = meta.hs;
    size_t nh = meta.nh;
    size_t nkvh = meta.nkvh;
    size_t dh = meta.dh;
    size_t di = meta.di;

    // Step 1: Embed tokens → [ntoken, hs]
    auto hidden = Tensor::create({ntoken, hs}, meta.dtype, device_type, device_id);
    {
        auto idx_tensor = Tensor::create({ntoken}, LLAISYS_DTYPE_I64, device_type, device_id);
        idx_tensor->load(token_ids);
        ops::embedding(hidden, idx_tensor, in_embed);
    }

    // Position IDs for RoPE (starting from cache_len for incremental inference)
    auto pos_ids = Tensor::create({ntoken}, LLAISYS_DTYPE_I64, device_type, device_id);

    for (size_t l = 0; l < meta.nlayer; l++) {
        auto &layer = layers[l];

        // === Attention block ===
        // RMS Norm
        auto attn_normed = Tensor::create({ntoken, hs}, meta.dtype, device_type, device_id);
        ops::rms_norm(attn_normed, hidden, layer.attn_norm_w, meta.epsilon);

        // Q projection: [ntoken, nh * dh]
        auto q_flat = Tensor::create({ntoken, nh * dh}, meta.dtype, device_type, device_id);
        ops::linear(q_flat, attn_normed, layer.attn_q_w, layer.attn_q_b);

        // K projection: [ntoken, nkvh * dh]
        auto k_flat = Tensor::create({ntoken, nkvh * dh}, meta.dtype, device_type, device_id);
        ops::linear(k_flat, attn_normed, layer.attn_k_w, layer.attn_k_b);

        // V projection: [ntoken, nkvh * dh]
        auto v_flat = Tensor::create({ntoken, nkvh * dh}, meta.dtype, device_type, device_id);
        ops::linear(v_flat, attn_normed, layer.attn_v_w, layer.attn_v_b);

        // Reshape to [ntoken, nhead, dh] for RoPE / attention (contiguous needed)
        auto q_for_rope = q_flat->view({ntoken, nh, dh})->contiguous();
        auto k_for_rope = k_flat->view({ntoken, nkvh, dh})->contiguous();
        auto v_for_attn = v_flat->view({ntoken, nkvh, dh})->contiguous();

        // Position IDs
        {
            auto tmp = Tensor::create({ntoken}, LLAISYS_DTYPE_I64, LLAISYS_DEVICE_CPU);
            auto *pdata = reinterpret_cast<int64_t *>(tmp->data());
            for (size_t i = 0; i < ntoken; i++) {
                pdata[i] = static_cast<int64_t>(layer.cache_len + i);
            }
            // Copy pos_ids to device
            core::context().setDevice(device_type, device_id);
            auto pos_on_device = Tensor::create({ntoken}, LLAISYS_DTYPE_I64, device_type, device_id);
            pos_on_device->load(pdata);
            pos_ids = pos_on_device;
        }

        // Apply RoPE
        auto q_rope = Tensor::create({ntoken, nh, dh}, meta.dtype, device_type, device_id);
        auto k_rope = Tensor::create({ntoken, nkvh, dh}, meta.dtype, device_type, device_id);
        ops::rope(q_rope, q_for_rope, pos_ids, meta.theta);
        ops::rope(k_rope, k_for_rope, pos_ids, meta.theta);

        // KV Cache: concatenate with cached K and V
        tensor_t k_with_cache, v_with_cache;
        size_t total_len = layer.cache_len + ntoken;

        if (layer.cache_len > 0) {
            // Create concatenated tensors
            k_with_cache = Tensor::create({total_len, nkvh, dh}, meta.dtype, device_type, device_id);
            v_with_cache = Tensor::create({total_len, nkvh, dh}, meta.dtype, device_type, device_id);

            // Copy old cache + new K/V
            // For simplicity, allocate and fill on CPU, then load
            // Actually use memcpy via runtime API
            auto api = core::context().runtime().api();

            // Copy cached K
            size_t cache_k_bytes = layer.cache_len * nkvh * dh * utils::dsize(meta.dtype);
            api->memcpy_sync(k_with_cache->data(), layer.k_cache->data(), cache_k_bytes, LLAISYS_MEMCPY_D2D);
            size_t new_k_bytes = ntoken * nkvh * dh * utils::dsize(meta.dtype);
            api->memcpy_sync(k_with_cache->data() + cache_k_bytes, k_rope->data(), new_k_bytes, LLAISYS_MEMCPY_D2D);

            // Copy cached V
            size_t cache_v_bytes = layer.cache_len * nkvh * dh * utils::dsize(meta.dtype);
            api->memcpy_sync(v_with_cache->data(), layer.v_cache->data(), cache_v_bytes, LLAISYS_MEMCPY_D2D);
            size_t new_v_bytes = ntoken * nkvh * dh * utils::dsize(meta.dtype);
            api->memcpy_sync(v_with_cache->data() + cache_v_bytes, v_for_attn->data(), new_v_bytes, LLAISYS_MEMCPY_D2D);
        } else {
            k_with_cache = k_rope;
            v_with_cache = v_for_attn;
            total_len = ntoken;
        }

        // Self-attention
        float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        auto attn_out = Tensor::create({ntoken, nh, dh}, meta.dtype, device_type, device_id);
        ops::self_attention(attn_out, q_rope, k_with_cache, v_with_cache, scale);

        // O projection: reshape attn_out to [ntoken, nh * dh] then project
        auto attn_flat = attn_out->view({ntoken, nh * dh})->contiguous();
        auto attn_proj = Tensor::create({ntoken, hs}, meta.dtype, device_type, device_id);
        ops::linear(attn_proj, attn_flat, layer.attn_o_w, nullptr);

        // Residual add
        auto res1 = Tensor::create({ntoken, hs}, meta.dtype, device_type, device_id);
        ops::add(res1, hidden, attn_proj);

        // Update KV cache
        layer.k_cache = k_with_cache;
        layer.v_cache = v_with_cache;
        layer.cache_len = total_len;

        // === MLP block ===
        // RMS Norm
        auto mlp_normed = Tensor::create({ntoken, hs}, meta.dtype, device_type, device_id);
        ops::rms_norm(mlp_normed, res1, layer.mlp_norm_w, meta.epsilon);

        // Gate and Up projections
        auto gate = Tensor::create({ntoken, di}, meta.dtype, device_type, device_id);
        auto up = Tensor::create({ntoken, di}, meta.dtype, device_type, device_id);
        ops::linear(gate, mlp_normed, layer.mlp_gate_w, nullptr);
        ops::linear(up, mlp_normed, layer.mlp_up_w, nullptr);

        // SwiGLU
        auto glu_out = Tensor::create({ntoken, di}, meta.dtype, device_type, device_id);
        ops::swiglu(glu_out, gate, up);

        // Down projection
        auto mlp_out = Tensor::create({ntoken, hs}, meta.dtype, device_type, device_id);
        ops::linear(mlp_out, glu_out, layer.mlp_down_w, nullptr);

        // Residual add
        hidden = Tensor::create({ntoken, hs}, meta.dtype, device_type, device_id);
        ops::add(hidden, res1, mlp_out);
    }

    // Final RMS norm
    auto final_normed = Tensor::create({ntoken, hs}, meta.dtype, device_type, device_id);
    ops::rms_norm(final_normed, hidden, out_norm_w, meta.epsilon);

    // LM head: get logits for last token only
    auto logits = Tensor::create({meta.voc}, meta.dtype, device_type, device_id);
    {
        auto last_hidden = final_normed->slice(0, ntoken - 1, ntoken)->contiguous();
        ops::linear(logits, last_hidden, out_embed, nullptr);
    }

    // Argmax to get next token
    auto next_token_idx = Tensor::create({1}, LLAISYS_DTYPE_I64, device_type, device_id);
    auto next_token_val = Tensor::create({1}, meta.dtype, device_type, device_id);
    ops::argmax(next_token_idx, next_token_val, logits);

    // Read result back to host
    int64_t result = 0;
    if (device_type == LLAISYS_DEVICE_CPU) {
        result = *reinterpret_cast<int64_t *>(next_token_idx->data());
    } else {
        // Copy to host
        core::context().runtime().api()->memcpy_sync(
            &result, next_token_idx->data(), sizeof(int64_t), LLAISYS_MEMCPY_D2H);
    }

    return result;
}

} // namespace llaisys::models

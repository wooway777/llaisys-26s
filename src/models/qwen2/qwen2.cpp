#include "qwen2.hpp"

#include "../../llaisys/llaisys_tensor.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"
#include "../../ops/add/op.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../utils.hpp"

#include <cmath>
#include <cstring>

namespace llaisys::models {

Qwen2Model::Qwen2Model(const LlaisysQwen2Meta &meta, llaisysDeviceType_t device, int device_id)
    : _meta(meta), _device(device), _device_id(device_id),
      _esize(llaisys::utils::dsize(meta.dtype)),
      _scale(1.0f / std::sqrt(static_cast<float>(meta.dh))),
      _w(new LlaisysQwen2Weights{}) {
    core::context().setDevice(_device, _device_id);

    // ---- weight tensors ----
    _w->in_embed = _make_tensor({meta.voc, meta.hs});
    _w->out_embed = _make_tensor({meta.voc, meta.hs});
    _w->out_norm_w = _make_tensor({meta.hs});

    _w->attn_norm_w = new llaisysTensor_t[meta.nlayer];
    _w->attn_q_w = new llaisysTensor_t[meta.nlayer];
    _w->attn_q_b = new llaisysTensor_t[meta.nlayer];
    _w->attn_k_w = new llaisysTensor_t[meta.nlayer];
    _w->attn_k_b = new llaisysTensor_t[meta.nlayer];
    _w->attn_v_w = new llaisysTensor_t[meta.nlayer];
    _w->attn_v_b = new llaisysTensor_t[meta.nlayer];
    _w->attn_o_w = new llaisysTensor_t[meta.nlayer];
    _w->mlp_norm_w = new llaisysTensor_t[meta.nlayer];
    _w->mlp_gate_w = new llaisysTensor_t[meta.nlayer];
    _w->mlp_up_w = new llaisysTensor_t[meta.nlayer];
    _w->mlp_down_w = new llaisysTensor_t[meta.nlayer];

    size_t kv_out = meta.nkvh * meta.dh;
    for (size_t l = 0; l < meta.nlayer; l++) {
        _w->attn_norm_w[l] = _make_tensor({meta.hs});
        _w->attn_q_w[l] = _make_tensor({meta.hs, meta.hs});
        _w->attn_q_b[l] = _make_tensor({meta.hs});
        _w->attn_k_w[l] = _make_tensor({kv_out, meta.hs});
        _w->attn_k_b[l] = _make_tensor({kv_out});
        _w->attn_v_w[l] = _make_tensor({kv_out, meta.hs});
        _w->attn_v_b[l] = _make_tensor({kv_out});
        _w->attn_o_w[l] = _make_tensor({meta.hs, meta.hs});
        _w->mlp_norm_w[l] = _make_tensor({meta.hs});
        _w->mlp_gate_w[l] = _make_tensor({meta.di, meta.hs});
        _w->mlp_up_w[l] = _make_tensor({meta.di, meta.hs});
        _w->mlp_down_w[l] = _make_tensor({meta.hs, meta.di});
    }

    // ---- KV cache (grows on demand) ----
    _k_cache.resize(meta.nlayer);
    _v_cache.resize(meta.nlayer);
    _ensure_kv_cap(256);
}

Qwen2Model::~Qwen2Model() {
    core::context().setDevice(_device, _device_id);
    delete _w->in_embed;
    delete _w->out_embed;
    delete _w->out_norm_w;
    delete[] _w->attn_norm_w;
    delete[] _w->attn_q_w;
    delete[] _w->attn_q_b;
    delete[] _w->attn_k_w;
    delete[] _w->attn_k_b;
    delete[] _w->attn_v_w;
    delete[] _w->attn_v_b;
    delete[] _w->attn_o_w;
    delete[] _w->mlp_norm_w;
    delete[] _w->mlp_gate_w;
    delete[] _w->mlp_up_w;
    delete[] _w->mlp_down_w;
    for (auto &h : _k_cache) {
        delete h;
    }
    for (auto &h : _v_cache) {
        delete h;
    }
    delete _w;
}

llaisysTensor_t Qwen2Model::_make_tensor(const std::vector<size_t> &shape) {
    return new LlaisysTensor{llaisys::Tensor::create(shape, _meta.dtype, _device, _device_id)};
}

void Qwen2Model::reset() {
    _kvlen = 0;
}

void Qwen2Model::_copy(llaisysTensor_t dst, llaisysTensor_t src) {
    core::context().setDevice(_device, _device_id);
    llaisysMemcpyKind_t kind = (_device == LLAISYS_DEVICE_CPU) ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_D2D;
    size_t bytes = src->tensor->numel() * _esize;
    core::context().runtime().api()->memcpy_sync(dst->tensor->data(), src->tensor->data(), bytes, kind);
}

void Qwen2Model::_ensure_kv_cap(size_t needed) {
    if (needed <= _kvcap) {
        return;
    }
    size_t new_cap = (_kvcap == 0) ? 256 : _kvcap;
    while (new_cap < needed) {
        new_cap <<= 1;
    }
    if (new_cap > _meta.maxseq) {
        new_cap = _meta.maxseq;
    }
    ASSERT(needed <= new_cap, "Qwen2Model: sequence length exceeds maxseq.");

    for (size_t l = 0; l < _meta.nlayer; l++) {
        llaisysTensor_t new_k = _make_tensor({new_cap, _meta.nkvh, _meta.dh});
        llaisysTensor_t new_v = _make_tensor({new_cap, _meta.nkvh, _meta.dh});
        if (_kvcap > 0) {
            // Preserve the used region [0, _kvlen).
            llaisysTensor_t old_k_slice = new LlaisysTensor{_k_cache[l]->tensor->slice(0, 0, _kvlen)};
            llaisysTensor_t new_k_slice = new LlaisysTensor{new_k->tensor->slice(0, 0, _kvlen)};
            _copy(new_k_slice, old_k_slice);
            delete old_k_slice;
            delete new_k_slice;
            llaisysTensor_t old_v_slice = new LlaisysTensor{_v_cache[l]->tensor->slice(0, 0, _kvlen)};
            llaisysTensor_t new_v_slice = new LlaisysTensor{new_v->tensor->slice(0, 0, _kvlen)};
            _copy(new_v_slice, old_v_slice);
            delete old_v_slice;
            delete new_v_slice;
        }
        delete _k_cache[l];
        delete _v_cache[l];
        _k_cache[l] = new_k;
        _v_cache[l] = new_v;
    }
    _kvcap = new_cap;
}

int64_t Qwen2Model::infer(const int64_t *token_ids, size_t ntoken) {
    core::context().setDevice(_device, _device_id);
    size_t qlen = ntoken;
    ASSERT(qlen > 0, "Qwen2Model: empty token input.");
    _ensure_kv_cap(_kvlen + qlen);

    // ---- token embedding ----
    auto idx = llaisys::Tensor::create({qlen}, LLAISYS_DTYPE_I64, _device, _device_id);
    idx->load(token_ids);
    auto h = llaisys::Tensor::create({qlen, _meta.hs}, _meta.dtype, _device, _device_id);
    ops::embedding(h, idx, _w->in_embed->tensor);

    // ---- transformer layers ----
    for (size_t l = 0; l < _meta.nlayer; l++) {
        // RMSNorm -> QKV projection
        auto h_norm = llaisys::Tensor::create({qlen, _meta.hs}, _meta.dtype, _device, _device_id);
        ops::rms_norm(h_norm, h, _w->attn_norm_w[l]->tensor, _meta.epsilon);

        auto q2 = llaisys::Tensor::create({qlen, _meta.hs}, _meta.dtype, _device, _device_id);
        auto k2 = llaisys::Tensor::create({qlen, _meta.nkvh * _meta.dh}, _meta.dtype, _device, _device_id);
        auto v2 = llaisys::Tensor::create({qlen, _meta.nkvh * _meta.dh}, _meta.dtype, _device, _device_id);
        ops::linear(q2, h_norm, _w->attn_q_w[l]->tensor, _w->attn_q_b[l]->tensor);
        ops::linear(k2, h_norm, _w->attn_k_w[l]->tensor, _w->attn_k_b[l]->tensor);
        ops::linear(v2, h_norm, _w->attn_v_w[l]->tensor, _w->attn_v_b[l]->tensor);

        auto q = q2->view({qlen, _meta.nh, _meta.dh});
        auto k = k2->view({qlen, _meta.nkvh, _meta.dh});
        auto v = v2->view({qlen, _meta.nkvh, _meta.dh});

        // RoPE with absolute positions [kvlen, kvlen+qlen)
        auto pos = llaisys::Tensor::create({qlen}, LLAISYS_DTYPE_I64, _device, _device_id);
        int64_t *pos_data = reinterpret_cast<int64_t *>(pos->data());
        for (size_t i = 0; i < qlen; i++) {
            pos_data[i] = static_cast<int64_t>(_kvlen + i);
        }
        auto q_rot = llaisys::Tensor::create({qlen, _meta.nh, _meta.dh}, _meta.dtype, _device, _device_id);
        auto k_rot = llaisys::Tensor::create({qlen, _meta.nkvh, _meta.dh}, _meta.dtype, _device, _device_id);
        ops::rope(q_rot, q, pos, _meta.theta);
        ops::rope(k_rot, k, pos, _meta.theta);

        // Store new keys/values into the KV cache.
        auto k_slot = new LlaisysTensor{_k_cache[l]->tensor->slice(0, _kvlen, _kvlen + qlen)};
        auto v_slot = new LlaisysTensor{_v_cache[l]->tensor->slice(0, _kvlen, _kvlen + qlen)};
        auto k_wrap = new LlaisysTensor{k_rot};
        auto v_wrap = new LlaisysTensor{v};
        _copy(k_slot, k_wrap);
        _copy(v_slot, v_wrap);
        delete k_wrap;
        delete v_wrap;
        delete k_slot;
        delete v_slot;

        // Self-attention over the full cached prefix.
        size_t kvlen = _kvlen + qlen;
        auto k_full = new LlaisysTensor{_k_cache[l]->tensor->slice(0, 0, kvlen)};
        auto v_full = new LlaisysTensor{_v_cache[l]->tensor->slice(0, 0, kvlen)};
        auto attn_val = llaisys::Tensor::create({qlen, _meta.nh, _meta.dh}, _meta.dtype, _device, _device_id);
        ops::self_attention(attn_val, q_rot, k_full->tensor, v_full->tensor, _scale);
        delete k_full;
        delete v_full;

        // Output projection + residual.
        auto attn_out = llaisys::Tensor::create({qlen, _meta.hs}, _meta.dtype, _device, _device_id);
        ops::linear(attn_out, attn_val->view({qlen, _meta.hs}), _w->attn_o_w[l]->tensor, nullptr);
        ops::add(h, h, attn_out);

        // MLP: RMSNorm -> gate/up -> SwiGLU -> down -> residual.
        auto h_norm2 = llaisys::Tensor::create({qlen, _meta.hs}, _meta.dtype, _device, _device_id);
        ops::rms_norm(h_norm2, h, _w->mlp_norm_w[l]->tensor, _meta.epsilon);

        auto gate = llaisys::Tensor::create({qlen, _meta.di}, _meta.dtype, _device, _device_id);
        auto up = llaisys::Tensor::create({qlen, _meta.di}, _meta.dtype, _device, _device_id);
        ops::linear(gate, h_norm2, _w->mlp_gate_w[l]->tensor, nullptr);
        ops::linear(up, h_norm2, _w->mlp_up_w[l]->tensor, nullptr);

        auto glu = llaisys::Tensor::create({qlen, _meta.di}, _meta.dtype, _device, _device_id);
        ops::swiglu(glu, gate, up);

        auto mlp_out = llaisys::Tensor::create({qlen, _meta.hs}, _meta.dtype, _device, _device_id);
        ops::linear(mlp_out, glu, _w->mlp_down_w[l]->tensor, nullptr);
        ops::add(h, h, mlp_out);
    }

    // ---- final RMSNorm + lm_head on the last position ----
    auto h_last = h->slice(0, qlen - 1, qlen); // [1, hs]
    auto h_last_norm = llaisys::Tensor::create({1, _meta.hs}, _meta.dtype, _device, _device_id);
    ops::rms_norm(h_last_norm, h_last, _w->out_norm_w->tensor, _meta.epsilon);

    auto logits = llaisys::Tensor::create({1, _meta.voc}, _meta.dtype, _device, _device_id);
    ops::linear(logits, h_last_norm, _w->out_embed->tensor, nullptr);

    auto max_idx = llaisys::Tensor::create({1}, LLAISYS_DTYPE_I64, _device, _device_id);
    auto max_val = llaisys::Tensor::create({1}, _meta.dtype, _device, _device_id);
    ops::argmax(max_idx, max_val, logits);
    int64_t next_token = reinterpret_cast<const int64_t *>(max_idx->data())[0];

    _kvlen += qlen;
    return next_token;
}

} // namespace llaisys::models

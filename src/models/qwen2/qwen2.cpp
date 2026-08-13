#include "qwen2.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "../../ops/add/op.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"

#include <cmath>
#include <cstring>
#include <sstream>

namespace llaisys::models {

static bool starts_with(const std::string &s, const std::string &p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

Qwen2Model::Qwen2Model(llaisysDataType_t dtype, size_t nlayer, size_t hs, size_t nh,
                       size_t nkvh, size_t dh, size_t di, size_t maxseq, size_t voc,
                       float eps, float theta, int64_t end_token,
                       llaisysDeviceType_t device, int device_id)
    : _dtype(dtype), _nlayer(nlayer), _hs(hs), _nh(nh), _nkvh(nkvh), _dh(dh),
      _di(di), _maxseq(maxseq), _voc(voc), _eps(eps), _theta(theta),
      _end_token(end_token), _device(device), _device_id(device_id),
      _scale(1.f / std::sqrt(static_cast<float>(dh))) {
    _layers.resize(nlayer);
    // Allocate KV cache: [maxseq, nkvh, dh] per layer, per k/v.
    for (size_t l = 0; l < nlayer; l++) {
        _k_cache.push_back(
            Tensor::create({maxseq, nkvh, dh}, dtype, device, device_id));
        _v_cache.push_back(
            Tensor::create({maxseq, nkvh, dh}, dtype, device, device_id));
    }
}

tensor_t Qwen2Model::createTensor(const std::vector<size_t> &shape) const {
    return Tensor::create(shape, _dtype, _device, _device_id);
}

tensor_t Qwen2Model::makeInt64Tensor(const int64_t *data, size_t n) const {
    auto t = Tensor::create({n}, LLAISYS_DTYPE_I64, _device, _device_id);
    core::context().setDevice(_device, _device_id);
    llaisysMemcpyKind_t kind =
        (_device == LLAISYS_DEVICE_CPU) ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_H2D;
    core::context().runtime().api()->memcpy_sync(t->data(), data, n * sizeof(int64_t), kind);
    return t;
}

void Qwen2Model::copyIntoCache(tensor_t cache, const tensor_t &src,
                               size_t offset_rows, size_t nrows) const {
    // src: [nrows, nkvh, dh] contiguous, cache: [maxseq, nkvh, dh] contiguous.
    size_t row_elems = _nkvh * _dh;
    size_t esize = utils::dsize(_dtype);
    size_t bytes = nrows * row_elems * esize;
    std::byte *dst = cache->data() + offset_rows * row_elems * esize;
    const std::byte *s = src->data();
    core::context().setDevice(_device, _device_id);
    llaisysMemcpyKind_t kind =
        (_device == LLAISYS_DEVICE_CPU) ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_D2D;
    core::context().runtime().api()->memcpy_sync(dst, s, bytes, kind);
}

bool Qwen2Model::loadWeight(const std::string &name, tensor_t weight) {
    const std::string layers_pfx = "model.layers.";
    if (name == "model.embed_tokens.weight") { _in_embed = weight; return true; }
    if (name == "lm_head.weight")            { _out_embed = weight; return true; }
    if (name == "model.norm.weight")         { _out_norm_w = weight; return true; }

    if (!starts_with(name, layers_pfx)) return false;
    // parse layer index
    size_t a = layers_pfx.size();
    size_t b = name.find('.', a);
    if (b == std::string::npos) return false;
    size_t layer = std::stoul(name.substr(a, b - a));
    if (layer >= _nlayer) return false;
    auto &L = _layers[layer];
    std::string rest = name.substr(b + 1); // after "model.layers.{i}."

    if (rest == "input_layernorm.weight")          { L.attn_norm_w = weight; return true; }
    if (rest == "post_attention_layernorm.weight") { L.mlp_norm_w = weight; return true; }

    const std::string attn_pfx = "self_attn.";
    const std::string mlp_pfx = "mlp.";
    if (starts_with(rest, attn_pfx)) {
        std::string r = rest.substr(attn_pfx.size()); // e.g. q_proj.weight
        if (r == "q_proj.weight") { L.q_w = weight; return true; }
        if (r == "q_proj.bias")   { L.q_b = weight; return true; }
        if (r == "k_proj.weight") { L.k_w = weight; return true; }
        if (r == "k_proj.bias")   { L.k_b = weight; return true; }
        if (r == "v_proj.weight") { L.v_w = weight; return true; }
        if (r == "v_proj.bias")   { L.v_b = weight; return true; }
        if (r == "o_proj.weight") { L.o_w = weight; return true; }
        // o_proj has no bias; ignore any unexpected bias.
        return false;
    }
    if (starts_with(rest, mlp_pfx)) {
        std::string r = rest.substr(mlp_pfx.size());
        if (r == "gate_proj.weight") { L.gate_w = weight; return true; }
        if (r == "up_proj.weight")   { L.up_w = weight; return true; }
        if (r == "down_proj.weight") { L.down_w = weight; return true; }
        return false;
    }
    return false;
}

void Qwen2Model::reset() { _cur_len = 0; }

tensor_t Qwen2Model::forward(const int64_t *tokens, size_t ntoken) {
    ASSERT(_in_embed && _out_embed && _out_norm_w,
           "Qwen2: weights not fully loaded.");
    ASSERT(ntoken > 0, "Qwen2: forward requires at least 1 token.");
    ASSERT(_cur_len + ntoken <= _maxseq,
           "Qwen2: sequence exceeds KV cache capacity.");

    core::context().setDevice(_device, _device_id);

    // position ids for this chunk
    std::vector<int64_t> pos(ntoken);
    for (size_t i = 0; i < ntoken; i++) pos[i] = static_cast<int64_t>(_cur_len + i);
    tensor_t pos_ids = makeInt64Tensor(pos.data(), ntoken);
    tensor_t tok_ids = makeInt64Tensor(tokens, ntoken);

    // embedding -> [ntoken, hs]
    tensor_t hidden = createTensor({ntoken, _hs});
    ops::embedding(hidden, tok_ids, _in_embed);

    size_t q_heads = _nh * _dh;      // == hs
    size_t kv_heads = _nkvh * _dh;

    for (size_t l = 0; l < _nlayer; l++) {
        const auto &L = _layers[l];

        // --- attention block ---
        tensor_t normed = createTensor({ntoken, _hs});
        ops::rms_norm(normed, hidden, L.attn_norm_w, _eps);

        tensor_t q = createTensor({ntoken, q_heads});
        ops::linear(q, normed, L.q_w, L.q_b);
        tensor_t k = createTensor({ntoken, kv_heads});
        ops::linear(k, normed, L.k_w, L.k_b);
        tensor_t v = createTensor({ntoken, kv_heads});
        ops::linear(v, normed, L.v_w, L.v_b);

        // reshape to [ntoken, nhead, dh]
        tensor_t q3 = q->view({ntoken, _nh, _dh});
        tensor_t k3 = k->view({ntoken, _nkvh, _dh});
        tensor_t v3 = v->view({ntoken, _nkvh, _dh});

        // rotary embedding
        tensor_t q_rot = createTensor({ntoken, _nh, _dh});
        tensor_t k_rot = createTensor({ntoken, _nkvh, _dh});
        ops::rope(q_rot, q3, pos_ids, _theta);
        ops::rope(k_rot, k3, pos_ids, _theta);

        // append k/v into cache (k is rotated, v is not)
        copyIntoCache(_k_cache[l], k_rot, _cur_len, ntoken);
        copyIntoCache(_v_cache[l], v3, _cur_len, ntoken);

        // attention over the full visible cache
        size_t kvlen = _cur_len + ntoken;
        tensor_t k_view = _k_cache[l]->slice(0, 0, kvlen);
        tensor_t v_view = _v_cache[l]->slice(0, 0, kvlen);
        tensor_t attn = createTensor({ntoken, _nh, _dh});
        ops::self_attention(attn, q_rot, k_view, v_view, _scale);

        tensor_t attn2 = attn->view({ntoken, _hs});
        tensor_t attn_out = createTensor({ntoken, _hs});
        ops::linear(attn_out, attn2, L.o_w, nullptr);

        // residual add
        tensor_t hidden2 = createTensor({ntoken, _hs});
        ops::add(hidden2, hidden, attn_out);
        hidden = hidden2;

        // --- MLP block ---
        tensor_t normed2 = createTensor({ntoken, _hs});
        ops::rms_norm(normed2, hidden, L.mlp_norm_w, _eps);

        tensor_t gate = createTensor({ntoken, _di});
        ops::linear(gate, normed2, L.gate_w, nullptr);
        tensor_t up = createTensor({ntoken, _di});
        ops::linear(up, normed2, L.up_w, nullptr);
        tensor_t act = createTensor({ntoken, _di});
        ops::swiglu(act, gate, up);

        tensor_t mlp_out = createTensor({ntoken, _hs});
        ops::linear(mlp_out, act, L.down_w, nullptr);

        tensor_t hidden3 = createTensor({ntoken, _hs});
        ops::add(hidden3, hidden, mlp_out);
        hidden = hidden3;
    }

    // final norm + lm_head on the last token only
    tensor_t last = hidden->slice(0, ntoken - 1, ntoken); // [1, hs]
    tensor_t normed_f = createTensor({1, _hs});
    ops::rms_norm(normed_f, last, _out_norm_w, _eps);
    tensor_t logits = createTensor({1, _voc});
    ops::linear(logits, normed_f, _out_embed, nullptr);

    _cur_len += ntoken;
    return logits;
}

} // namespace llaisys::models

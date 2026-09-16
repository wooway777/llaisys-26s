#include "qwen2.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../ops/add/op.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/rearrange/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"
#include "../../utils.hpp"

#include <cmath>
#include <cstring>
#include <numeric>

namespace llaisys::models {

Qwen2Model::Qwen2Model(const LlaisysQwen2Meta *meta, llaisysDeviceType_t device, int device_id)
    : _meta(*meta), _device_type(device), _device_id(device_id), _pos(0) {
    core::context().setDevice(_device_type, _device_id);

    const size_t nl = _meta.nlayer;
    const size_t hs = _meta.hs;
    const size_t nh = _meta.nh;
    const size_t nkvh = _meta.nkvh;
    const size_t dh = _meta.dh;
    const size_t di = _meta.di;
    const size_t voc = _meta.voc;
    const auto dt = _meta.dtype;

    auto create = [&](const std::vector<size_t> &shape) {
        return Tensor::create(shape, dt, _device_type, _device_id);
    };

  
    _in_embed = create({voc, hs});
    _out_embed = create({voc, hs});
    _out_norm_w = create({hs});
    for (size_t l = 0; l < nl; l++) {
        _attn_norm_w.push_back(create({hs}));
        _attn_q_w.push_back(create({nh * dh, hs}));
        _attn_q_b.push_back(create({nh * dh}));
        _attn_k_w.push_back(create({nkvh * dh, hs}));
        _attn_k_b.push_back(create({nkvh * dh}));
        _attn_v_w.push_back(create({nkvh * dh, hs}));
        _attn_v_b.push_back(create({nkvh * dh}));
        _attn_o_w.push_back(create({hs, nh * dh}));
        _mlp_norm_w.push_back(create({hs}));
        _mlp_gate_w.push_back(create({di, hs}));
        _mlp_up_w.push_back(create({di, hs}));
        _mlp_down_w.push_back(create({hs, di}));

        _kcache.push_back(create({_meta.maxseq, nkvh, dh}));
        _vcache.push_back(create({_meta.maxseq, nkvh, dh}));
    }

    // ---- build the C weights view ----
    _weights.in_embed = _register(_in_embed);
    _weights.out_embed = _register(_out_embed);
    _weights.out_norm_w = _register(_out_norm_w);
    _weights.attn_norm_w = _register_array(_attn_norm_w);
    _weights.attn_q_w = _register_array(_attn_q_w);
    _weights.attn_q_b = _register_array(_attn_q_b);
    _weights.attn_k_w = _register_array(_attn_k_w);
    _weights.attn_k_b = _register_array(_attn_k_b);
    _weights.attn_v_w = _register_array(_attn_v_w);
    _weights.attn_v_b = _register_array(_attn_v_b);
    _weights.attn_o_w = _register_array(_attn_o_w);
    _weights.mlp_norm_w = _register_array(_mlp_norm_w);
    _weights.mlp_gate_w = _register_array(_mlp_gate_w);
    _weights.mlp_up_w = _register_array(_mlp_up_w);
    _weights.mlp_down_w = _register_array(_mlp_down_w);
}

llaisysTensor_t Qwen2Model::_register(const tensor_t &t) {
    _handles.push_back(std::make_unique<LlaisysTensor>(LlaisysTensor{t}));
    return _handles.back().get();
}

llaisysTensor_t *Qwen2Model::_register_array(const std::vector<tensor_t> &ts) {
    auto arr = std::make_unique<llaisysTensor_t[]>(ts.size());
    for (size_t i = 0; i < ts.size(); i++) {
        arr[i] = _register(ts[i]);
    }
    llaisysTensor_t *raw = arr.get();
    _handle_arrays.push_back(std::move(arr));
    return raw;
}

LlaisysQwen2Weights *Qwen2Model::weights() {
    return &_weights;
}

int64_t Qwen2Model::infer(const int64_t *token_ids, size_t ntoken) {
    core::context().setDevice(_device_type, _device_id);
    CHECK_ARGUMENT(ntoken > 0, "infer: ntoken must be > 0");
    CHECK_ARGUMENT(_pos + ntoken <= _meta.maxseq, "infer: sequence exceeds maxseq");

    const size_t n = ntoken;
    const size_t hs = _meta.hs;
    const size_t nh = _meta.nh;
    const size_t nkvh = _meta.nkvh;
    const size_t dh = _meta.dh;
    const size_t di = _meta.di;
    const size_t voc = _meta.voc;
    const auto dt = _meta.dtype;

    auto create = [&](const std::vector<size_t> &shape) {
        return Tensor::create(shape, dt, _device_type, _device_id);
    };

    // token & position ids
    auto idx = Tensor::create({n}, LLAISYS_DTYPE_I64, _device_type, _device_id);
    idx->load(token_ids);
    std::vector<int64_t> pos(n);
    std::iota(pos.begin(), pos.end(), static_cast<int64_t>(_pos));
    auto pos_ids = Tensor::create({n}, LLAISYS_DTYPE_I64, _device_type, _device_id);
    pos_ids->load(pos.data());

    // embedding
    auto x = create({n, hs});
    ops::embedding(x, idx, _in_embed);

    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    for (size_t l = 0; l < _meta.nlayer; l++) {
        // ---- attention block ----
        auto h = create({n, hs});
        ops::rms_norm(h, x, _attn_norm_w[l], _meta.epsilon);

        auto q = create({n, nh * dh});
        auto k = create({n, nkvh * dh});
        auto v = create({n, nkvh * dh});
        ops::linear(q, h, _attn_q_w[l], _attn_q_b[l]);
        ops::linear(k, h, _attn_k_w[l], _attn_k_b[l]);
        ops::linear(v, h, _attn_v_w[l], _attn_v_b[l]);

        auto qr = create({n, nh, dh});
        auto kr = create({n, nkvh, dh});
        ops::rope(qr, q->view({n, nh, dh}), pos_ids, _meta.theta);
        ops::rope(kr, k->view({n, nkvh, dh}), pos_ids, _meta.theta);

        // write k/v into cache, then attend over the whole prefix
        ops::rearrange(_kcache[l]->slice(0, _pos, _pos + n), kr);
        ops::rearrange(_vcache[l]->slice(0, _pos, _pos + n), v->view({n, nkvh, dh}));
        auto kall = _kcache[l]->slice(0, 0, _pos + n);
        auto vall = _vcache[l]->slice(0, 0, _pos + n);

        auto attn = create({n, nh, dh});
        ops::self_attention(attn, qr, kall, vall, scale);

        auto o = create({n, hs});
        ops::linear(o, attn->view({n, nh * dh}), _attn_o_w[l], nullptr);

        auto x2 = create({n, hs});
        ops::add(x2, x, o);
        x = x2;

        // ---- mlp block ----
        ops::rms_norm(h, x, _mlp_norm_w[l], _meta.epsilon);
        auto gate = create({n, di});
        auto up = create({n, di});
        ops::linear(gate, h, _mlp_gate_w[l], nullptr);
        ops::linear(up, h, _mlp_up_w[l], nullptr);
        auto act = create({n, di});
        ops::swiglu(act, gate, up);
        auto down = create({n, hs});
        ops::linear(down, act, _mlp_down_w[l], nullptr);

        auto x3 = create({n, hs});
        ops::add(x3, x, down);
        x = x3;
    }
    _pos += n;

    // ---- head: final norm + lm_head on the last position only ----
    auto xlast = x->slice(0, n - 1, n); // [1, hs]
    auto hn = create({1, hs});
    ops::rms_norm(hn, xlast, _out_norm_w, _meta.epsilon);
    auto logits = create({1, voc});
    ops::linear(logits, hn, _out_embed, nullptr);

    auto max_idx = Tensor::create({1}, LLAISYS_DTYPE_I64, _device_type, _device_id);
    auto max_val = create({1});
    ops::argmax(max_idx, max_val, logits->view({voc}));

    int64_t next_token;
    auto api = core::context().runtime().api();
    const llaisysMemcpyKind_t kind =
        _device_type == LLAISYS_DEVICE_CPU ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_D2H;
    api->memcpy_sync(&next_token, max_idx->data(), sizeof(int64_t), kind);
    return next_token;
}

} // namespace llaisys::models

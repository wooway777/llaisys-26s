#include "model.hpp"

#include "../../core/context/context.hpp"
#include "../../ops/add/op.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"
#include "../../utils/check.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace llaisys::models {

Qwen2Model::Qwen2Model(
    const LlaisysQwen2Meta &meta,
    llaisysDeviceType_t device,
    const int *device_ids,
    int ndevice)
    : _meta(meta), _device(device) {

    CHECK_ARGUMENT(device_ids != nullptr, "Qwen2 device_ids must not be null.");
    CHECK_ARGUMENT(ndevice > 0, "Qwen2 requires at least one device.");
    CHECK_ARGUMENT(
        device == LLAISYS_DEVICE_CPU
            || device == LLAISYS_DEVICE_NVIDIA
            || device == LLAISYS_DEVICE_METAX,
        "Unsupported Qwen2 device type.");
    CHECK_ARGUMENT(
        meta.dtype == LLAISYS_DTYPE_F32
            || meta.dtype == LLAISYS_DTYPE_F16
            || meta.dtype == LLAISYS_DTYPE_BF16,
        "Unsupported Qwen2 model dtype.");
    CHECK_ARGUMENT(meta.nlayer > 0, "Qwen2 must contain at least one layer.");
    CHECK_ARGUMENT(
        meta.hs > 0 && meta.nh > 0 && meta.nkvh > 0 && meta.dh > 0,
        "Invalid Qwen2 hidden size or head count.");
    CHECK_ARGUMENT(
        meta.hs == meta.nh * meta.dh,
        "hidden_size must equal num_heads * head_dim.");
    CHECK_ARGUMENT(
        meta.nh % meta.nkvh == 0,
        "num_heads must be divisible by num_kv_heads.");

    _device_ids.assign(device_ids, device_ids + ndevice);
    core::context().setDevice(_device, _device_ids.front());

    const size_t q_size = _meta.nh * _meta.dh;
    const size_t kv_size = _meta.nkvh * _meta.dh;
    const int global_device = _device_ids.front();

    _weights.in_embed = Tensor::create(
        {_meta.voc, _meta.hs}, _meta.dtype, _device, global_device);
    _weights.out_embed = Tensor::create(
        {_meta.voc, _meta.hs}, _meta.dtype, _device, global_device);
    _weights.out_norm_w = Tensor::create(
        {_meta.hs}, _meta.dtype, _device, global_device);

    _weights.attn_norm_w.reserve(_meta.nlayer);
    _weights.attn_q_w.reserve(_meta.nlayer);
    _weights.attn_q_b.reserve(_meta.nlayer);
    _weights.attn_k_w.reserve(_meta.nlayer);
    _weights.attn_k_b.reserve(_meta.nlayer);
    _weights.attn_v_w.reserve(_meta.nlayer);
    _weights.attn_v_b.reserve(_meta.nlayer);
    _weights.attn_o_w.reserve(_meta.nlayer);
    _weights.mlp_norm_w.reserve(_meta.nlayer);
    _weights.mlp_gate_w.reserve(_meta.nlayer);
    _weights.mlp_up_w.reserve(_meta.nlayer);
    _weights.mlp_down_w.reserve(_meta.nlayer);

    for (size_t layer = 0; layer < _meta.nlayer; ++layer) {
        const int layer_device = _device_ids[layer % _device_ids.size()];

        _weights.attn_norm_w.emplace_back(Tensor::create(
            {_meta.hs}, _meta.dtype, _device, layer_device));
        _weights.attn_q_w.emplace_back(Tensor::create(
            {q_size, _meta.hs}, _meta.dtype, _device, layer_device));
        _weights.attn_q_b.emplace_back(Tensor::create(
            {q_size}, _meta.dtype, _device, layer_device));
        _weights.attn_k_w.emplace_back(Tensor::create(
            {kv_size, _meta.hs}, _meta.dtype, _device, layer_device));
        _weights.attn_k_b.emplace_back(Tensor::create(
            {kv_size}, _meta.dtype, _device, layer_device));
        _weights.attn_v_w.emplace_back(Tensor::create(
            {kv_size, _meta.hs}, _meta.dtype, _device, layer_device));
        _weights.attn_v_b.emplace_back(Tensor::create(
            {kv_size}, _meta.dtype, _device, layer_device));
        _weights.attn_o_w.emplace_back(Tensor::create(
            {_meta.hs, q_size}, _meta.dtype, _device, layer_device));
        _weights.mlp_norm_w.emplace_back(Tensor::create(
            {_meta.hs}, _meta.dtype, _device, layer_device));
        _weights.mlp_gate_w.emplace_back(Tensor::create(
            {_meta.di, _meta.hs}, _meta.dtype, _device, layer_device));
        _weights.mlp_up_w.emplace_back(Tensor::create(
            {_meta.di, _meta.hs}, _meta.dtype, _device, layer_device));
        _weights.mlp_down_w.emplace_back(Tensor::create(
            {_meta.hs, _meta.di}, _meta.dtype, _device, layer_device));
    }
}

const LlaisysQwen2Meta &Qwen2Model::meta() const {
    return _meta;
}

llaisysDeviceType_t Qwen2Model::device() const {
    return _device;
}

const std::vector<int> &Qwen2Model::deviceIds() const {
    return _device_ids;
}

Qwen2Weights &Qwen2Model::weights() {
    return _weights;
}

const Qwen2Weights &Qwen2Model::weights() const {
    return _weights;
}

void Qwen2Model::ensureCacheCapacity(size_t required_capacity) {
    CHECK_ARGUMENT(
        required_capacity <= _meta.maxseq,
        "Qwen2 sequence exceeds max_sequence_length.");

    if (required_capacity <= _cache_capacity) {
        return;
    }

    size_t new_capacity = std::max<size_t>(256, _cache_capacity);
    while (new_capacity < required_capacity) {
        new_capacity = std::min(_meta.maxseq, new_capacity * 2);
    }

    const size_t kv_size = _meta.nkvh * _meta.dh;
    const size_t bytes_to_copy =
        _cache_length * kv_size * _weights.in_embed->elementSize();

    std::vector<tensor_t> new_k_cache;
    std::vector<tensor_t> new_v_cache;
    new_k_cache.reserve(_meta.nlayer);
    new_v_cache.reserve(_meta.nlayer);

    for (size_t layer = 0; layer < _meta.nlayer; ++layer) {
        const int layer_device = _device_ids[layer % _device_ids.size()];
        auto new_k = Tensor::create(
            {new_capacity, _meta.nkvh, _meta.dh},
            _meta.dtype,
            _device,
            layer_device);
        auto new_v = Tensor::create(
            {new_capacity, _meta.nkvh, _meta.dh},
            _meta.dtype,
            _device,
            layer_device);

        if (_cache_length > 0) {
            core::context().setDevice(_device, layer_device);
            const auto copy_kind = _device == LLAISYS_DEVICE_CPU
                ? LLAISYS_MEMCPY_H2H
                : LLAISYS_MEMCPY_D2D;
            core::context().runtime().api()->memcpy_sync(
                new_k->data(),
                _k_cache[layer]->data(),
                bytes_to_copy,
                copy_kind);
            core::context().runtime().api()->memcpy_sync(
                new_v->data(),
                _v_cache[layer]->data(),
                bytes_to_copy,
                copy_kind);
        }

        new_k_cache.emplace_back(std::move(new_k));
        new_v_cache.emplace_back(std::move(new_v));
    }

    _k_cache = std::move(new_k_cache);
    _v_cache = std::move(new_v_cache);
    _cache_capacity = new_capacity;
}

int64_t Qwen2Model::infer(const int64_t *token_ids, size_t ntoken) {
    CHECK_ARGUMENT(token_ids != nullptr, "Qwen2 token_ids must not be null.");
    CHECK_ARGUMENT(ntoken > 0, "Qwen2 infer requires at least one token.");
    CHECK_ARGUMENT(
        _device == LLAISYS_DEVICE_CPU
            || _device == LLAISYS_DEVICE_NVIDIA
            || _device == LLAISYS_DEVICE_METAX,
        "Unsupported Qwen2 forward device.");
    CHECK_ARGUMENT(
        _device_ids.size() == 1,
        "Qwen2 forward currently supports one device only.");

    const size_t total_length = _cache_length + ntoken;
    ensureCacheCapacity(total_length);

    const int device_id = _device_ids.front();
    const size_t q_size = _meta.nh * _meta.dh;
    const size_t kv_size = _meta.nkvh * _meta.dh;
    const size_t element_size = _weights.in_embed->elementSize();

    auto tokens = Tensor::create(
        {ntoken}, LLAISYS_DTYPE_I64, _device, device_id);
    tokens->load(token_ids);

    std::vector<int64_t> position_values(ntoken);
    for (size_t token = 0; token < ntoken; ++token) {
        position_values[token] = static_cast<int64_t>(_cache_length + token);
    }
    auto positions = Tensor::create(
        {ntoken}, LLAISYS_DTYPE_I64, _device, device_id);
    positions->load(position_values.data());

    auto hidden = Tensor::create(
        {ntoken, _meta.hs}, _meta.dtype, _device, device_id);
    ops::embedding(hidden, tokens, _weights.in_embed);

    for (size_t layer = 0; layer < _meta.nlayer; ++layer) {
        auto normalized = Tensor::create(
            {ntoken, _meta.hs}, _meta.dtype, _device, device_id);
        ops::rms_norm(
            normalized,
            hidden,
            _weights.attn_norm_w[layer],
            _meta.epsilon);

        auto q_flat = Tensor::create(
            {ntoken, q_size}, _meta.dtype, _device, device_id);
        auto k_flat = Tensor::create(
            {ntoken, kv_size}, _meta.dtype, _device, device_id);
        auto v_flat = Tensor::create(
            {ntoken, kv_size}, _meta.dtype, _device, device_id);

        ops::linear(
            q_flat,
            normalized,
            _weights.attn_q_w[layer],
            _weights.attn_q_b[layer]);
        ops::linear(
            k_flat,
            normalized,
            _weights.attn_k_w[layer],
            _weights.attn_k_b[layer]);
        ops::linear(
            v_flat,
            normalized,
            _weights.attn_v_w[layer],
            _weights.attn_v_b[layer]);

        auto q = q_flat->view({ntoken, _meta.nh, _meta.dh});
        auto k = k_flat->view({ntoken, _meta.nkvh, _meta.dh});
        auto v = v_flat->view({ntoken, _meta.nkvh, _meta.dh});
        auto rotated_q = Tensor::create(
            {ntoken, _meta.nh, _meta.dh},
            _meta.dtype,
            _device,
            device_id);
        auto rotated_k = Tensor::create(
            {ntoken, _meta.nkvh, _meta.dh},
            _meta.dtype,
            _device,
            device_id);

        ops::rope(rotated_q, q, positions, _meta.theta);
        ops::rope(rotated_k, k, positions, _meta.theta);

        const size_t cache_byte_offset =
            _cache_length * kv_size * element_size;
        const size_t current_cache_bytes =
            ntoken * kv_size * element_size;
        core::context().setDevice(_device, device_id);
        const auto cache_copy_kind = _device == LLAISYS_DEVICE_CPU
            ? LLAISYS_MEMCPY_H2H
            : LLAISYS_MEMCPY_D2D;
        core::context().runtime().api()->memcpy_sync(
            _k_cache[layer]->data() + cache_byte_offset,
            rotated_k->data(),
            current_cache_bytes,
            cache_copy_kind);
        core::context().runtime().api()->memcpy_sync(
            _v_cache[layer]->data() + cache_byte_offset,
            v->data(),
            current_cache_bytes,
            cache_copy_kind);

        auto cached_k = _k_cache[layer]->slice(0, 0, total_length);
        auto cached_v = _v_cache[layer]->slice(0, 0, total_length);
        auto attention = Tensor::create(
            {ntoken, _meta.nh, _meta.dh},
            _meta.dtype,
            _device,
            device_id);
        ops::self_attention(
            attention,
            rotated_q,
            cached_k,
            cached_v,
            1.0f / std::sqrt(static_cast<float>(_meta.dh)));

        auto attention_flat = attention->view({ntoken, q_size});
        auto attention_output = Tensor::create(
            {ntoken, _meta.hs}, _meta.dtype, _device, device_id);
        ops::linear(
            attention_output,
            attention_flat,
            _weights.attn_o_w[layer],
            nullptr);
        ops::add(hidden, hidden, attention_output);

        auto mlp_normalized = Tensor::create(
            {ntoken, _meta.hs}, _meta.dtype, _device, device_id);
        ops::rms_norm(
            mlp_normalized,
            hidden,
            _weights.mlp_norm_w[layer],
            _meta.epsilon);

        auto gate = Tensor::create(
            {ntoken, _meta.di}, _meta.dtype, _device, device_id);
        auto up = Tensor::create(
            {ntoken, _meta.di}, _meta.dtype, _device, device_id);
        auto activated = Tensor::create(
            {ntoken, _meta.di}, _meta.dtype, _device, device_id);
        auto mlp_output = Tensor::create(
            {ntoken, _meta.hs}, _meta.dtype, _device, device_id);

        ops::linear(
            gate,
            mlp_normalized,
            _weights.mlp_gate_w[layer],
            nullptr);
        ops::linear(
            up,
            mlp_normalized,
            _weights.mlp_up_w[layer],
            nullptr);
        ops::swiglu(activated, gate, up);
        ops::linear(
            mlp_output,
            activated,
            _weights.mlp_down_w[layer],
            nullptr);
        ops::add(hidden, hidden, mlp_output);
    }

    _cache_length = total_length;

    auto last_hidden = hidden->slice(0, ntoken - 1, ntoken);
    auto final_hidden = Tensor::create(
        {1, _meta.hs}, _meta.dtype, _device, device_id);
    ops::rms_norm(
        final_hidden,
        last_hidden,
        _weights.out_norm_w,
        _meta.epsilon);

    auto logits = Tensor::create(
        {1, _meta.voc}, _meta.dtype, _device, device_id);
    ops::linear(logits, final_hidden, _weights.out_embed, nullptr);

    auto next_token = Tensor::create(
        {1}, LLAISYS_DTYPE_I64, _device, device_id);
    auto max_value = Tensor::create(
        {1}, _meta.dtype, _device, device_id);
    ops::argmax(next_token, max_value, logits->view({_meta.voc}));

    if (_device == LLAISYS_DEVICE_CPU) {
        return *reinterpret_cast<const int64_t *>(next_token->data());
    }

    int64_t host_next_token = 0;
    core::context().setDevice(_device, device_id);
    core::context().runtime().api()->memcpy_sync(
        &host_next_token,
        next_token->data(),
        sizeof(host_next_token),
        LLAISYS_MEMCPY_D2H);
    return host_next_token;
}

} // namespace llaisys::models

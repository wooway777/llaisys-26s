#include "qwen2.hpp"

#include "../../ops/add/op.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"
#include "../../utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>

namespace llaisys::models {
namespace {

std::string layerPrefix(size_t layer) {
    return "model.layers." + std::to_string(layer) + ".";
}

} // namespace

Qwen2::Qwen2(const LlaisysQwen2Meta &meta,
             llaisysDeviceType_t device,
             int device_id)
    : _meta(meta),
      _device(device),
      _device_id(device_id),
      _past_len(0),
      _cache_capacity(0),
      _kv_cache(meta.nlayer) {
    CHECK_ARGUMENT(device == LLAISYS_DEVICE_CPU
                       || device == LLAISYS_DEVICE_ILUVATAR
                       || device == LLAISYS_DEVICE_METAX,
                   "Qwen2 currently supports CPU, Iluvatar, and MetaX backends");
    CHECK_ARGUMENT(meta.dtype == LLAISYS_DTYPE_F32
                       || meta.dtype == LLAISYS_DTYPE_F16
                       || meta.dtype == LLAISYS_DTYPE_BF16,
                   "Qwen2 requires float32, float16, or bfloat16 weights");
    CHECK_ARGUMENT(meta.nlayer > 0 && meta.hs > 0 && meta.nh > 0
                       && meta.nkvh > 0 && meta.dh > 0 && meta.di > 0
                       && meta.maxseq > 0 && meta.voc > 0,
                   "Qwen2 metadata dimensions must be positive");
    CHECK_ARGUMENT(meta.hs == meta.nh * meta.dh,
                   "Qwen2 hidden size must equal attention heads times head dimension");
    CHECK_ARGUMENT(meta.nh % meta.nkvh == 0,
                   "Qwen2 attention heads must be divisible by KV heads");

    registerWeight("model.embed_tokens.weight", {meta.voc, meta.hs});
    registerWeight("model.norm.weight", {meta.hs});
    registerWeight("lm_head.weight", {meta.voc, meta.hs});

    for (size_t i = 0; i < meta.nlayer; ++i) {
        const auto prefix = layerPrefix(i);
        registerWeight(prefix + "input_layernorm.weight", {meta.hs});
        registerWeight(prefix + "self_attn.q_proj.weight",
                       {meta.nh * meta.dh, meta.hs});
        registerWeight(prefix + "self_attn.q_proj.bias", {meta.nh * meta.dh});
        registerWeight(prefix + "self_attn.k_proj.weight",
                       {meta.nkvh * meta.dh, meta.hs});
        registerWeight(prefix + "self_attn.k_proj.bias", {meta.nkvh * meta.dh});
        registerWeight(prefix + "self_attn.v_proj.weight",
                       {meta.nkvh * meta.dh, meta.hs});
        registerWeight(prefix + "self_attn.v_proj.bias", {meta.nkvh * meta.dh});
        registerWeight(prefix + "self_attn.o_proj.weight",
                       {meta.hs, meta.nh * meta.dh});
        registerWeight(prefix + "post_attention_layernorm.weight", {meta.hs});
        registerWeight(prefix + "mlp.gate_proj.weight", {meta.di, meta.hs});
        registerWeight(prefix + "mlp.up_proj.weight", {meta.di, meta.hs});
        registerWeight(prefix + "mlp.down_proj.weight", {meta.hs, meta.di});
    }
}

void Qwen2::registerWeight(const std::string &name, shape_t shape) {
    const auto inserted = _expected_shapes.emplace(name, std::move(shape));
    CHECK_ARGUMENT(inserted.second, "Duplicate Qwen2 weight name");
}

tensor_t Qwen2::create(const shape_t &shape, llaisysDataType_t dtype) const {
    return Tensor::create(shape, dtype, _device, _device_id);
}

void Qwen2::copyWithinDevice(void *destination,
                             const void *source,
                             size_t nbytes) const {
    core::context().setDevice(_device, _device_id);
    const auto kind = _device == LLAISYS_DEVICE_CPU
        ? LLAISYS_MEMCPY_H2H
        : LLAISYS_MEMCPY_D2D;
    core::context().runtime().api()->memcpy_sync(
        destination, source, nbytes, kind);
}

void Qwen2::copyToHost(void *destination,
                       const void *source,
                       size_t nbytes) const {
    core::context().setDevice(_device, _device_id);
    const auto kind = _device == LLAISYS_DEVICE_CPU
        ? LLAISYS_MEMCPY_H2H
        : LLAISYS_MEMCPY_D2H;
    core::context().runtime().api()->memcpy_sync(
        destination, source, nbytes, kind);
}

tensor_t Qwen2::weight(const std::string &name) const {
    const auto found = _weights.find(name);
    CHECK_ARGUMENT(found != _weights.end(), "Qwen2 weight has not been loaded: " + name);
    return found->second;
}

void Qwen2::loadWeight(const std::string &name,
                       const void *data,
                       size_t nbytes) {
    const auto expected = _expected_shapes.find(name);
    CHECK_ARGUMENT(expected != _expected_shapes.end(),
                   "Unexpected Qwen2 weight: " + name);

    size_t numel = 1;
    for (const auto dim : expected->second) {
        CHECK_ARGUMENT(dim == 0
                           || numel <= std::numeric_limits<size_t>::max() / dim,
                       "Qwen2 weight shape is too large");
        numel *= dim;
    }
    const size_t expected_bytes = numel * utils::dsize(_meta.dtype);
    CHECK_ARGUMENT(nbytes == expected_bytes,
                   "Qwen2 weight byte count does not match model metadata: " + name);

    auto tensor = create(expected->second, _meta.dtype);
    tensor->load(data);
    _weights[name] = std::move(tensor);
    _loaded_weights.insert(name);
}

size_t Qwen2::loadedWeightCount() const {
    return _loaded_weights.size();
}

size_t Qwen2::expectedWeightCount() const {
    return _expected_shapes.size();
}

void Qwen2::reset() {
    _past_len = 0;
}

void Qwen2::ensureCacheCapacity(size_t required) {
    if (required <= _cache_capacity) {
        return;
    }
    CHECK_ARGUMENT(required <= _meta.maxseq,
                   "Qwen2 sequence exceeds max_position_embeddings");

    size_t new_capacity = std::max<size_t>(16, _cache_capacity);
    while (new_capacity < required) {
        new_capacity = std::min(_meta.maxseq, new_capacity * 2);
        if (new_capacity < required && new_capacity == _meta.maxseq) {
            break;
        }
    }
    CHECK_ARGUMENT(new_capacity >= required, "Unable to grow Qwen2 KV cache");

    const size_t prefix_bytes =
        _past_len * _meta.nkvh * _meta.dh * utils::dsize(_meta.dtype);
    for (auto &cache : _kv_cache) {
        auto new_k = create({new_capacity, _meta.nkvh, _meta.dh}, _meta.dtype);
        auto new_v = create({new_capacity, _meta.nkvh, _meta.dh}, _meta.dtype);
        if (prefix_bytes > 0 && cache.first && cache.second) {
            copyWithinDevice(new_k->data(), cache.first->data(), prefix_bytes);
            copyWithinDevice(new_v->data(), cache.second->data(), prefix_bytes);
        }
        cache = {std::move(new_k), std::move(new_v)};
    }
    _cache_capacity = new_capacity;
}

tensor_t Qwen2::forwardLayer(size_t layer,
                             tensor_t hidden,
                             tensor_t positions) {
    const auto prefix = layerPrefix(layer);
    const size_t seqlen = hidden->shape()[0];
    const size_t total_len = _past_len + seqlen;

    auto normed = create({seqlen, _meta.hs}, _meta.dtype);
    ops::rms_norm(normed, hidden,
                  weight(prefix + "input_layernorm.weight"), _meta.epsilon);

    auto q_flat = create({seqlen, _meta.nh * _meta.dh}, _meta.dtype);
    auto k_flat = create({seqlen, _meta.nkvh * _meta.dh}, _meta.dtype);
    auto v_flat = create({seqlen, _meta.nkvh * _meta.dh}, _meta.dtype);
    ops::linear(q_flat, normed,
                weight(prefix + "self_attn.q_proj.weight"),
                weight(prefix + "self_attn.q_proj.bias"));
    ops::linear(k_flat, normed,
                weight(prefix + "self_attn.k_proj.weight"),
                weight(prefix + "self_attn.k_proj.bias"));
    ops::linear(v_flat, normed,
                weight(prefix + "self_attn.v_proj.weight"),
                weight(prefix + "self_attn.v_proj.bias"));

    auto q = q_flat->view({seqlen, _meta.nh, _meta.dh});
    auto k = k_flat->view({seqlen, _meta.nkvh, _meta.dh});
    auto v = v_flat->view({seqlen, _meta.nkvh, _meta.dh});
    auto q_rot = create(q->shape(), _meta.dtype);
    auto k_rot = create(k->shape(), _meta.dtype);
    ops::rope(q_rot, q, positions, _meta.theta);
    ops::rope(k_rot, k, positions, _meta.theta);

    const size_t cache_offset =
        _past_len * _meta.nkvh * _meta.dh * utils::dsize(_meta.dtype);
    const size_t new_bytes =
        seqlen * _meta.nkvh * _meta.dh * utils::dsize(_meta.dtype);
    copyWithinDevice(_kv_cache[layer].first->data() + cache_offset,
                     k_rot->data(), new_bytes);
    copyWithinDevice(_kv_cache[layer].second->data() + cache_offset,
                     v->data(), new_bytes);

    auto all_k = _kv_cache[layer].first->slice(0, 0, total_len);
    auto all_v = _kv_cache[layer].second->slice(0, 0, total_len);
    auto attn = create({seqlen, _meta.nh, _meta.dh}, _meta.dtype);
    ops::self_attention(attn, q_rot, all_k, all_v,
                        1.0f / std::sqrt(static_cast<float>(_meta.dh)));

    auto attn_flat = attn->view({seqlen, _meta.nh * _meta.dh});
    auto projected = create({seqlen, _meta.hs}, _meta.dtype);
    ops::linear(projected, attn_flat,
                weight(prefix + "self_attn.o_proj.weight"), nullptr);
    auto residual = create({seqlen, _meta.hs}, _meta.dtype);
    ops::add(residual, hidden, projected);

    auto post_norm = create({seqlen, _meta.hs}, _meta.dtype);
    ops::rms_norm(post_norm, residual,
                  weight(prefix + "post_attention_layernorm.weight"),
                  _meta.epsilon);
    auto gate = create({seqlen, _meta.di}, _meta.dtype);
    auto up = create({seqlen, _meta.di}, _meta.dtype);
    ops::linear(gate, post_norm,
                weight(prefix + "mlp.gate_proj.weight"), nullptr);
    ops::linear(up, post_norm,
                weight(prefix + "mlp.up_proj.weight"), nullptr);
    auto activated = create({seqlen, _meta.di}, _meta.dtype);
    ops::swiglu(activated, gate, up);
    auto down = create({seqlen, _meta.hs}, _meta.dtype);
    ops::linear(down, activated,
                weight(prefix + "mlp.down_proj.weight"), nullptr);
    auto output = create({seqlen, _meta.hs}, _meta.dtype);
    ops::add(output, residual, down);
    return output;
}

int64_t Qwen2::infer(const int64_t *token_ids, size_t ntoken) {
    CHECK_ARGUMENT(token_ids != nullptr && ntoken > 0,
                   "Qwen2 inference needs at least one token");
    CHECK_ARGUMENT(_loaded_weights.size() == _expected_shapes.size(),
                   "All Qwen2 weights must be loaded before inference");
    CHECK_ARGUMENT(_past_len + ntoken <= _meta.maxseq,
                   "Qwen2 sequence exceeds max_position_embeddings");

    ensureCacheCapacity(_past_len + ntoken);

    auto indices = create({ntoken}, LLAISYS_DTYPE_I64);
    indices->load(token_ids);
    std::vector<int64_t> position_values(ntoken);
    for (size_t i = 0; i < ntoken; ++i) {
        position_values[i] = static_cast<int64_t>(_past_len + i);
    }
    auto positions = create({ntoken}, LLAISYS_DTYPE_I64);
    positions->load(position_values.data());

    auto hidden = create({ntoken, _meta.hs}, _meta.dtype);
    ops::embedding(hidden, indices, weight("model.embed_tokens.weight"));
    for (size_t layer = 0; layer < _meta.nlayer; ++layer) {
        hidden = forwardLayer(layer, hidden, positions);
    }

    auto last_hidden = hidden->slice(0, ntoken - 1, ntoken);
    auto final_hidden = create({1, _meta.hs}, _meta.dtype);
    ops::rms_norm(final_hidden, last_hidden,
                  weight("model.norm.weight"), _meta.epsilon);
    auto logits = create({1, _meta.voc}, _meta.dtype);
    ops::linear(logits, final_hidden, weight("lm_head.weight"), nullptr);
    auto logits_1d = logits->view({_meta.voc});
    auto max_index = create({1}, LLAISYS_DTYPE_I64);
    auto max_value = create({1}, _meta.dtype);
    ops::argmax(max_index, max_value, logits_1d);

    _past_len += ntoken;
    int64_t host_index = 0;
    copyToHost(&host_index, max_index->data(), sizeof(host_index));
    return host_index;
}

} // namespace llaisys::models

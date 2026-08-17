#include "llaisys/models/qwen2.h"

#include "../llaisys_tensor.hpp"

#include "../../utils.hpp"
#include "../../ops/add/op.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using llaisys::Tensor;
using llaisys::tensor_t;

struct Qwen2Model {
    LlaisysQwen2Meta meta{};
    llaisysDeviceType_t device = LLAISYS_DEVICE_CPU;
    int device_id = 0;

    tensor_t in_embed;
    tensor_t out_embed;
    tensor_t out_norm_w;
    std::vector<tensor_t> attn_norm_w;
    std::vector<tensor_t> attn_q_w;
    std::vector<tensor_t> attn_q_b;
    std::vector<tensor_t> attn_k_w;
    std::vector<tensor_t> attn_k_b;
    std::vector<tensor_t> attn_v_w;
    std::vector<tensor_t> attn_v_b;
    std::vector<tensor_t> attn_o_w;
    std::vector<tensor_t> mlp_norm_w;
    std::vector<tensor_t> mlp_gate_w;
    std::vector<tensor_t> mlp_up_w;
    std::vector<tensor_t> mlp_down_w;

    std::vector<tensor_t> k_cache;
    std::vector<tensor_t> v_cache;
    size_t cache_length = 0;
    size_t cache_capacity = 0;
    std::vector<int64_t> seen_tokens;
    int64_t last_token = -1;

    LlaisysQwen2Weights weight_handles{};
    std::vector<llaisysTensor_t> attn_norm_handles;
    std::vector<llaisysTensor_t> attn_q_w_handles;
    std::vector<llaisysTensor_t> attn_q_b_handles;
    std::vector<llaisysTensor_t> attn_k_w_handles;
    std::vector<llaisysTensor_t> attn_k_b_handles;
    std::vector<llaisysTensor_t> attn_v_w_handles;
    std::vector<llaisysTensor_t> attn_v_b_handles;
    std::vector<llaisysTensor_t> attn_o_w_handles;
    std::vector<llaisysTensor_t> mlp_norm_handles;
    std::vector<llaisysTensor_t> mlp_gate_handles;
    std::vector<llaisysTensor_t> mlp_up_handles;
    std::vector<llaisysTensor_t> mlp_down_handles;
};

tensor_t copy_handle(llaisysTensor_t handle) {
    return handle ? handle->tensor : tensor_t();
}

// Device-aware copies that resolve to plain memcpy on CPU.
void copy_to_device(Qwen2Model &model, void *dst, const void *src, size_t bytes) {
    llaisys::core::context().setDevice(model.device, model.device_id);
    llaisys::core::context().runtime().api()->memcpy_sync(dst, src, bytes, LLAISYS_MEMCPY_H2D);
}

void copy_device_to_device(Qwen2Model &model, void *dst, const void *src, size_t bytes) {
    llaisys::core::context().setDevice(model.device, model.device_id);
    llaisys::core::context().runtime().api()->memcpy_sync(dst, src, bytes, LLAISYS_MEMCPY_D2D);
}

std::vector<tensor_t> copy_handles(const llaisysTensor_t *handles, size_t count) {
    std::vector<tensor_t> result;
    result.reserve(count);
    for (size_t i = 0; i < count; i++) {
        result.push_back(handles ? copy_handle(handles[i]) : tensor_t());
    }
    return result;
}

tensor_t make_tensor(Qwen2Model &model, const std::vector<size_t> &shape,
                     llaisysDataType_t dtype) {
    return Tensor::create(shape, dtype, model.device, model.device_id);
}

void ensure_cache_capacity(Qwen2Model &model, size_t needed) {
    if (needed <= model.cache_capacity) {
        return;
    }

    size_t new_capacity = model.cache_capacity == 0 ? 256 : model.cache_capacity;
    while (new_capacity < needed) {
        new_capacity *= 2;
    }

    const size_t kv_elements_per_token = model.meta.nkvh * model.meta.dh;
    const size_t bytes_to_copy =
        model.cache_length * kv_elements_per_token * llaisys::utils::dsize(model.meta.dtype);

    for (size_t layer = 0; layer < model.meta.nlayer; layer++) {
        tensor_t new_k =
            make_tensor(model, {new_capacity, model.meta.nkvh, model.meta.dh}, model.meta.dtype);
        tensor_t new_v =
            make_tensor(model, {new_capacity, model.meta.nkvh, model.meta.dh}, model.meta.dtype);
        if (model.k_cache[layer]) {
            copy_device_to_device(model, new_k->data(), model.k_cache[layer]->data(), bytes_to_copy);
            copy_device_to_device(model, new_v->data(), model.v_cache[layer]->data(), bytes_to_copy);
        }
        model.k_cache[layer] = new_k;
        model.v_cache[layer] = new_v;
    }

    model.cache_capacity = new_capacity;
}

void reset_model(Qwen2Model &model) {
    model.cache_length = 0;
    model.seen_tokens.clear();
    model.last_token = -1;
}

int64_t forward(Qwen2Model &model, const int64_t *token_ids, size_t token_count,
                size_t base_position) {
    if (token_count == 0) {
        return model.last_token;
    }

    const size_t hidden_size = model.meta.hs;
    const size_t query_heads = model.meta.nh;
    const size_t kv_heads = model.meta.nkvh;
    const size_t head_dim = model.meta.dh;
    const size_t intermediate_size = model.meta.di;
    const size_t vocab_size = model.meta.voc;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    tensor_t token_tensor =
        make_tensor(model, {token_count}, LLAISYS_DTYPE_I64);
    copy_to_device(model, token_tensor->data(), token_ids, token_count * sizeof(int64_t));

    tensor_t positions =
        make_tensor(model, {token_count}, LLAISYS_DTYPE_I64);
    std::vector<int64_t> host_positions(token_count);
    for (size_t i = 0; i < token_count; i++) {
        host_positions[i] = static_cast<int64_t>(base_position + i);
    }
    copy_to_device(model, positions->data(), host_positions.data(), token_count * sizeof(int64_t));

    tensor_t hidden =
        make_tensor(model, {token_count, hidden_size}, model.meta.dtype);
    llaisys::ops::embedding(hidden, token_tensor, model.in_embed);

    for (size_t layer = 0; layer < model.meta.nlayer; layer++) {
        tensor_t attn_norm =
            make_tensor(model, {token_count, hidden_size}, model.meta.dtype);
        llaisys::ops::rms_norm(attn_norm, hidden, model.attn_norm_w[layer], model.meta.epsilon);

        tensor_t q =
            make_tensor(model, {token_count, hidden_size}, model.meta.dtype);
        llaisys::ops::linear(q, attn_norm, model.attn_q_w[layer], model.attn_q_b[layer]);
        tensor_t k =
            make_tensor(model, {token_count, kv_heads * head_dim}, model.meta.dtype);
        llaisys::ops::linear(k, attn_norm, model.attn_k_w[layer], model.attn_k_b[layer]);
        tensor_t v =
            make_tensor(model, {token_count, kv_heads * head_dim}, model.meta.dtype);
        llaisys::ops::linear(v, attn_norm, model.attn_v_w[layer], model.attn_v_b[layer]);

        tensor_t q_view = q->view({token_count, query_heads, head_dim});
        tensor_t k_view = k->view({token_count, kv_heads, head_dim});
        tensor_t v_view = v->view({token_count, kv_heads, head_dim});

        tensor_t q_rope =
            make_tensor(model, {token_count, query_heads, head_dim}, model.meta.dtype);
        tensor_t k_rope =
            make_tensor(model, {token_count, kv_heads, head_dim}, model.meta.dtype);
        llaisys::ops::rope(q_rope, q_view, positions, model.meta.theta);
        llaisys::ops::rope(k_rope, k_view, positions, model.meta.theta);

        const size_t elements_per_token = kv_heads * head_dim;
        const size_t cache_bytes =
            token_count * elements_per_token * model.k_cache[layer]->elementSize();
        std::byte *k_cache_dst = model.k_cache[layer]->data() +
                                 model.cache_length * elements_per_token *
                                     model.k_cache[layer]->elementSize();
        std::byte *v_cache_dst = model.v_cache[layer]->data() +
                                 model.cache_length * elements_per_token *
                                     model.v_cache[layer]->elementSize();
        copy_device_to_device(model, k_cache_dst, k_rope->data(), cache_bytes);
        copy_device_to_device(model, v_cache_dst, v_view->data(), cache_bytes);

        tensor_t k_active =
            model.k_cache[layer]->slice(0, 0, model.cache_length + token_count);
        tensor_t v_active =
            model.v_cache[layer]->slice(0, 0, model.cache_length + token_count);

        tensor_t attention =
            make_tensor(model, {token_count, query_heads, head_dim}, model.meta.dtype);
        llaisys::ops::self_attention(attention, q_rope, k_active, v_active, scale);

        tensor_t attention_2d = attention->view({token_count, hidden_size});
        tensor_t attention_out =
            make_tensor(model, {token_count, hidden_size}, model.meta.dtype);
        llaisys::ops::linear(attention_out, attention_2d, model.attn_o_w[layer], nullptr);

        tensor_t hidden_after_attn =
            make_tensor(model, {token_count, hidden_size}, model.meta.dtype);
        llaisys::ops::add(hidden_after_attn, hidden, attention_out);
        hidden = hidden_after_attn;

        tensor_t mlp_norm =
            make_tensor(model, {token_count, hidden_size}, model.meta.dtype);
        llaisys::ops::rms_norm(mlp_norm, hidden, model.mlp_norm_w[layer], model.meta.epsilon);

        tensor_t gate =
            make_tensor(model, {token_count, intermediate_size}, model.meta.dtype);
        tensor_t up =
            make_tensor(model, {token_count, intermediate_size}, model.meta.dtype);
        llaisys::ops::linear(gate, mlp_norm, model.mlp_gate_w[layer], nullptr);
        llaisys::ops::linear(up, mlp_norm, model.mlp_up_w[layer], nullptr);

        tensor_t swiglu_out =
            make_tensor(model, {token_count, intermediate_size}, model.meta.dtype);
        llaisys::ops::swiglu(swiglu_out, gate, up);

        tensor_t mlp_out =
            make_tensor(model, {token_count, hidden_size}, model.meta.dtype);
        llaisys::ops::linear(mlp_out, swiglu_out, model.mlp_down_w[layer], nullptr);

        tensor_t hidden_after_mlp =
            make_tensor(model, {token_count, hidden_size}, model.meta.dtype);
        llaisys::ops::add(hidden_after_mlp, hidden, mlp_out);
        hidden = hidden_after_mlp;
    }

    tensor_t final_norm =
        make_tensor(model, {token_count, hidden_size}, model.meta.dtype);
    llaisys::ops::rms_norm(final_norm, hidden, model.out_norm_w, model.meta.epsilon);

    tensor_t logits =
        make_tensor(model, {token_count, vocab_size}, model.meta.dtype);
    llaisys::ops::linear(logits, final_norm, model.out_embed, nullptr);

    tensor_t last_logits =
        logits->slice(0, token_count - 1, token_count)->view({vocab_size});
    tensor_t max_index =
        make_tensor(model, {1}, LLAISYS_DTYPE_I64);
    tensor_t max_value =
        make_tensor(model, {1}, model.meta.dtype);
    llaisys::ops::argmax(max_index, max_value, last_logits);

    // argmax writes into device memory on CUDA; bring the result back to the host.
    int64_t result = 0;
    llaisys::core::context().setDevice(model.device, model.device_id);
    llaisys::core::context().runtime().api()->memcpy_sync(
        &result, max_index->data(), sizeof(int64_t), LLAISYS_MEMCPY_D2H);
    return result;
}

} // namespace

struct LlaisysQwen2Model {
    Qwen2Model impl;
};

__C {

struct LlaisysQwen2Model *llaisysQwen2ModelCreate(const LlaisysQwen2Meta *meta,
                                                  llaisysDeviceType_t device,
                                                  int *device_ids,
                                                  int ndevice) {
    if (!meta) {
        throw std::runtime_error("llaisysQwen2ModelCreate: meta is null");
    }

    auto *model = new LlaisysQwen2Model;
    model->impl.meta = *meta;
    model->impl.device = device;
    model->impl.device_id = (device_ids && ndevice > 0) ? device_ids[0] : 0;
    return model;
}

void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *model) {
    delete model;
}

struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(struct LlaisysQwen2Model *model) {
    return model ? &model->impl.weight_handles : nullptr;
}

void llaisysQwen2ModelSetWeights(struct LlaisysQwen2Model *model,
                                 const struct LlaisysQwen2Weights *weights) {
    if (!model || !weights) {
        throw std::runtime_error("llaisysQwen2ModelSetWeights: model or weights is null");
    }

    Qwen2Model &impl = model->impl;
    impl.in_embed = copy_handle(weights->in_embed);
    impl.out_embed = copy_handle(weights->out_embed);
    impl.out_norm_w = copy_handle(weights->out_norm_w);

    const size_t layers = impl.meta.nlayer;
    impl.attn_norm_w = copy_handles(weights->attn_norm_w, layers);
    impl.attn_q_w = copy_handles(weights->attn_q_w, layers);
    impl.attn_q_b = copy_handles(weights->attn_q_b, layers);
    impl.attn_k_w = copy_handles(weights->attn_k_w, layers);
    impl.attn_k_b = copy_handles(weights->attn_k_b, layers);
    impl.attn_v_w = copy_handles(weights->attn_v_w, layers);
    impl.attn_v_b = copy_handles(weights->attn_v_b, layers);
    impl.attn_o_w = copy_handles(weights->attn_o_w, layers);
    impl.mlp_norm_w = copy_handles(weights->mlp_norm_w, layers);
    impl.mlp_gate_w = copy_handles(weights->mlp_gate_w, layers);
    impl.mlp_up_w = copy_handles(weights->mlp_up_w, layers);
    impl.mlp_down_w = copy_handles(weights->mlp_down_w, layers);

    impl.k_cache.assign(layers, tensor_t());
    impl.v_cache.assign(layers, tensor_t());
    reset_model(impl);

    auto assign_raw_handles = [layers](std::vector<llaisysTensor_t> &target,
                                       const llaisysTensor_t *source) {
        if (source) {
            target.assign(source, source + layers);
        } else {
            target.assign(layers, nullptr);
        }
    };
    assign_raw_handles(impl.attn_norm_handles, weights->attn_norm_w);
    assign_raw_handles(impl.attn_q_w_handles, weights->attn_q_w);
    assign_raw_handles(impl.attn_q_b_handles, weights->attn_q_b);
    assign_raw_handles(impl.attn_k_w_handles, weights->attn_k_w);
    assign_raw_handles(impl.attn_k_b_handles, weights->attn_k_b);
    assign_raw_handles(impl.attn_v_w_handles, weights->attn_v_w);
    assign_raw_handles(impl.attn_v_b_handles, weights->attn_v_b);
    assign_raw_handles(impl.attn_o_w_handles, weights->attn_o_w);
    assign_raw_handles(impl.mlp_norm_handles, weights->mlp_norm_w);
    assign_raw_handles(impl.mlp_gate_handles, weights->mlp_gate_w);
    assign_raw_handles(impl.mlp_up_handles, weights->mlp_up_w);
    assign_raw_handles(impl.mlp_down_handles, weights->mlp_down_w);

    impl.weight_handles = *weights;
    impl.weight_handles.attn_norm_w = impl.attn_norm_handles.data();
    impl.weight_handles.attn_q_w = impl.attn_q_w_handles.data();
    impl.weight_handles.attn_q_b = impl.attn_q_b_handles.data();
    impl.weight_handles.attn_k_w = impl.attn_k_w_handles.data();
    impl.weight_handles.attn_k_b = impl.attn_k_b_handles.data();
    impl.weight_handles.attn_v_w = impl.attn_v_w_handles.data();
    impl.weight_handles.attn_v_b = impl.attn_v_b_handles.data();
    impl.weight_handles.attn_o_w = impl.attn_o_w_handles.data();
    impl.weight_handles.mlp_norm_w = impl.mlp_norm_handles.data();
    impl.weight_handles.mlp_gate_w = impl.mlp_gate_handles.data();
    impl.weight_handles.mlp_up_w = impl.mlp_up_handles.data();
    impl.weight_handles.mlp_down_w = impl.mlp_down_handles.data();
}

int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *model, int64_t *token_ids,
                               size_t ntoken) {
    if (!model || !token_ids) {
        throw std::runtime_error("llaisysQwen2ModelInfer: model or token_ids is null");
    }

    Qwen2Model &impl = model->impl;
    if (ntoken == 0) {
        return impl.last_token;
    }

    const bool prefix_matches =
        impl.seen_tokens.size() <= ntoken &&
        std::equal(impl.seen_tokens.begin(), impl.seen_tokens.end(), token_ids);

    if (!prefix_matches) {
        reset_model(impl);
    } else if (impl.seen_tokens.size() == ntoken) {
        return impl.last_token;
    }

    const size_t start = impl.seen_tokens.size();
    const size_t token_count = ntoken - start;
    ensure_cache_capacity(impl, impl.cache_length + token_count);

    const int64_t next_token =
        forward(impl, token_ids + start, token_count, impl.cache_length);
    impl.cache_length += token_count;
    impl.seen_tokens.insert(impl.seen_tokens.end(), token_ids + start, token_ids + ntoken);
    impl.last_token = next_token;
    return next_token;
}

} // __C

#include "model.hpp"

#include "../../utils.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../llaisys/llaisys_tensor.hpp"

#include "../../ops/add/op.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"

#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace {
using llaisys::tensor_t;
tensor_t wrap_weight(llaisysTensor_t tensor) {
    return tensor->tensor;
}
tensor_t layer_weight_or_null(
    llaisysTensor_t *array,
    size_t layer) {
    if (array == nullptr || array[layer] == nullptr) {
        return tensor_t{};
    }
    return wrap_weight(array[layer]);
}

void ensure_cache_capacity(LlaisysQwen2Model *model, size_t needed) {
    if (needed <= model->cache_capacity) {
        return;
    }
    const LlaisysQwen2Meta &meta = model->meta;
    llaisysDeviceType_t device = model->device;
    int device_id = model->device_ids[0];
    llaisysDataType_t dtype = meta.dtype;
    size_t nlayer = meta.nlayer;
    size_t nkvh = meta.nkvh;
    size_t dh = meta.dh;

    size_t new_capacity = model->cache_capacity == 0 ? 1 : model->cache_capacity;
    while (new_capacity < needed) {
        new_capacity *= 2;
    }
    size_t used_bytes = model->past_len * nkvh * dh * llaisys::utils::dsize(dtype);
    std::vector<tensor_t> new_k(nlayer);
    std::vector<tensor_t> new_v(nlayer);
    for (size_t i = 0; i < nlayer; ++i) {
        new_k[i] = llaisys::Tensor::create({new_capacity, nkvh, dh}, dtype, device, device_id);
        new_v[i] = llaisys::Tensor::create({new_capacity, nkvh, dh}, dtype, device, device_id);
        if (model->cache_capacity > 0 && used_bytes > 0) {
            llaisys::core::context().setDevice(device, device_id);
            llaisys::core::context().runtime().api()->memcpy_sync(
                new_k[i]->data(), model->k_cache[i]->data(), used_bytes, LLAISYS_MEMCPY_D2D);
            llaisys::core::context().runtime().api()->memcpy_sync(
                new_v[i]->data(), model->v_cache[i]->data(), used_bytes, LLAISYS_MEMCPY_D2D);
        }
    }

    model->k_cache = std::move(new_k);
    model->v_cache = std::move(new_v);
    model->cache_capacity = new_capacity;
}

}

namespace llaisys::models {
LlaisysQwen2Model *create(
    const LlaisysQwen2Meta *meta,
    llaisysDeviceType_t device,
    const int *device_ids,
    int ndevice) {
    CHECK_ARGUMENT(meta != nullptr, "Model: meta must not be null.");
    CHECK_ARGUMENT(device_ids != nullptr, "Model: device_ids must not be null.");
    CHECK_ARGUMENT(ndevice > 0, "Model: ndevice must be greater than 0.");
    CHECK_ARGUMENT(meta->nh > 0 && meta->nkvh > 0 && meta->dh > 0 && meta->di > 0, "Model: meta parameters must be greater than 0.");
    CHECK_ARGUMENT(meta->nlayer > 0 && meta->hs > 0 && meta->maxseq > 0 && meta->voc > 0, "Model: meta parameters must be greater than 0.");
    CHECK_ARGUMENT(meta->hs == meta->nh * meta->dh, "Model: hidden size must equal nh * dh.");
    CHECK_ARGUMENT(meta->nh % meta->nkvh == 0, "Model: meta.nh must be divisible by meta.nkvh.");

    LlaisysQwen2Model *model = new LlaisysQwen2Model();
    model->meta = *meta;
    model->device = device;
    model->device_ids.assign(device_ids, device_ids + ndevice);
    model->past_len = 0;
    model->cache_capacity = 0;
    return model;
}

void destroy(LlaisysQwen2Model *model) {
    CHECK_ARGUMENT(model != nullptr, "Model: model must not be null.");
    delete model;
}

LlaisysQwen2Weights *get_weights(LlaisysQwen2Model *model) {
    CHECK_ARGUMENT(model != nullptr, "Model: model must not be null.");
    return &model->weights;
}

void reset(LlaisysQwen2Model *model) {
    CHECK_ARGUMENT(model != nullptr, "Model: model must not be null.");
    model->past_len = 0;
}

int64_t infer(
    LlaisysQwen2Model *model,
    const int64_t *token_ids,
    size_t ntoken) {
    CHECK_ARGUMENT(model != nullptr, "Model: model must not be null.");
    CHECK_ARGUMENT(token_ids != nullptr, "Model: token_ids must not be null.");
    CHECK_ARGUMENT(ntoken > 0, "Model: ntoken must be greater than 0.");
    CHECK_ARGUMENT(model->weights.in_embed != nullptr, "Model: in_embed weight must be loaded.");
    CHECK_ARGUMENT(model->weights.out_embed != nullptr, "Model: out_embed weight must be loaded.");
    CHECK_ARGUMENT(model->weights.out_norm_w != nullptr, "Model: out_norm_w weight must be loaded.");
    CHECK_ARGUMENT(model->weights.attn_norm_w != nullptr, "Model: layer weights must be loaded.");
    const LlaisysQwen2Meta &meta = model->meta;
    llaisysDeviceType_t device = model->device;
    int device_id = model->device_ids[0];
    llaisysDataType_t dtype = meta.dtype;
    const size_t nlayer = meta.nlayer;
    const size_t hs = meta.hs;
    const size_t nh = meta.nh;
    const size_t nkvh = meta.nkvh;
    const size_t dh = meta.dh;
    const size_t di = meta.di;
    const size_t voc = meta.voc;
    ensure_cache_capacity(model, model->past_len + ntoken);
    tensor_t tokens = llaisys::Tensor::create({ntoken}, LLAISYS_DTYPE_I64, device, device_id);
    tokens->load(token_ids);
    std::vector<int64_t> pos(ntoken);
    for (size_t i = 0; i < ntoken; ++i) {
        pos[i] = static_cast<int64_t>(model->past_len + i);
    }
    tensor_t pos_ids = llaisys::Tensor::create({ntoken}, LLAISYS_DTYPE_I64, device, device_id);
    pos_ids->load(pos.data());
    tensor_t h = llaisys::Tensor::create({ntoken, hs}, dtype, device, device_id);
    ops::embedding(h, tokens, wrap_weight(model->weights.in_embed));
    tensor_t h_norm;
    tensor_t q;
    tensor_t k;
    tensor_t v;
    tensor_t q3;
    tensor_t k3;
    tensor_t v3;
    tensor_t attn;
    tensor_t o;
    tensor_t h2;
    tensor_t gate;
    tensor_t up;
    tensor_t mlp_in;
    tensor_t down;
    tensor_t h3;

    for (size_t layer = 0; layer < nlayer; ++layer) {
        h_norm = llaisys::Tensor::create({ntoken, hs}, dtype, device, device_id);
        ops::rms_norm(h_norm, h, wrap_weight(model->weights.attn_norm_w[layer]), meta.epsilon);
        q = llaisys::Tensor::create({ntoken, hs}, dtype, device, device_id);
        ops::linear(q, h_norm, wrap_weight(model->weights.attn_q_w[layer]),
                    layer_weight_or_null(model->weights.attn_q_b, layer));
        k = llaisys::Tensor::create({ntoken, nkvh * dh}, dtype, device, device_id);
        ops::linear(k, h_norm, wrap_weight(model->weights.attn_k_w[layer]),
                    layer_weight_or_null(model->weights.attn_k_b, layer));
        v = llaisys::Tensor::create({ntoken, nkvh * dh}, dtype, device, device_id);
        ops::linear(v, h_norm, wrap_weight(model->weights.attn_v_w[layer]),
                    layer_weight_or_null(model->weights.attn_v_b, layer));
        q3 = q->view({ntoken, nh, dh});
        k3 = k->view({ntoken, nkvh, dh});
        v3 = v->view({ntoken, nkvh, dh});
        ops::rope(q3, q3, pos_ids, meta.theta);
        ops::rope(k3, k3, pos_ids, meta.theta);
        size_t row_bytes = nkvh * dh * llaisys::utils::dsize(dtype);
        size_t offset = model->past_len * row_bytes;
        llaisys::core::context().setDevice(device, device_id);
        llaisys::core::context().runtime().api()->memcpy_sync(
            model->k_cache[layer]->data() + offset, k3->data(), ntoken * row_bytes, LLAISYS_MEMCPY_D2D);
        llaisys::core::context().runtime().api()->memcpy_sync(
            model->v_cache[layer]->data() + offset, v3->data(), ntoken * row_bytes, LLAISYS_MEMCPY_D2D);
        size_t kv_len = model->past_len + ntoken;
        tensor_t k_slice = model->k_cache[layer]->slice(0, 0, kv_len);
        tensor_t v_slice = model->v_cache[layer]->slice(0, 0, kv_len);
        attn = llaisys::Tensor::create({ntoken, nh, dh}, dtype, device, device_id);
        float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        ops::self_attention(attn, q3, k_slice, v_slice, scale);

        o = llaisys::Tensor::create({ntoken, hs}, dtype, device, device_id);
        ops::linear(o, attn->view({ntoken, hs}), wrap_weight(model->weights.attn_o_w[layer]), nullptr);
        h2 = llaisys::Tensor::create({ntoken, hs}, dtype, device, device_id);
        ops::add(h2, h, o);
        h_norm = llaisys::Tensor::create({ntoken, hs}, dtype, device, device_id);
        ops::rms_norm(h_norm, h2, wrap_weight(model->weights.mlp_norm_w[layer]), meta.epsilon);
        gate = llaisys::Tensor::create({ntoken, di}, dtype, device, device_id);
        ops::linear(gate, h_norm, wrap_weight(model->weights.mlp_gate_w[layer]), nullptr);
        up = llaisys::Tensor::create({ntoken, di}, dtype, device, device_id);
        ops::linear(up, h_norm, wrap_weight(model->weights.mlp_up_w[layer]), nullptr);
        mlp_in = llaisys::Tensor::create({ntoken, di}, dtype, device, device_id);
        ops::swiglu(mlp_in, gate, up);
        down = llaisys::Tensor::create({ntoken, hs}, dtype, device, device_id);
        ops::linear(down, mlp_in, wrap_weight(model->weights.mlp_down_w[layer]), nullptr);
        h3 = llaisys::Tensor::create({ntoken, hs}, dtype, device, device_id);
        ops::add(h3, h2, down);

        h = h3;
    }
    h_norm = llaisys::Tensor::create({ntoken, hs}, dtype, device, device_id);
    ops::rms_norm(h_norm, h, wrap_weight(model->weights.out_norm_w), meta.epsilon);
    tensor_t logits = llaisys::Tensor::create({ntoken, voc}, dtype, device, device_id);
    ops::linear(logits, h_norm, wrap_weight(model->weights.out_embed), nullptr);
    tensor_t last = logits->slice(0, ntoken - 1, ntoken);
    tensor_t last_flat = last->view({voc});
    tensor_t max_idx = llaisys::Tensor::create({1}, LLAISYS_DTYPE_I64, device, device_id);
    tensor_t max_val = llaisys::Tensor::create({1}, dtype, device, device_id);
    ops::argmax(max_idx, max_val, last_flat);

    int64_t next_token = 0;
    llaisys::core::context().setDevice(device, device_id);
    llaisys::core::context().runtime().api()->memcpy_sync(
        &next_token, max_idx->data(), sizeof(int64_t), LLAISYS_MEMCPY_D2H);
    model->past_len += ntoken;
    return next_token;
}

} 
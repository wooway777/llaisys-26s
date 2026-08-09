#include "llaisys/models/qwen2.h"

#include "llaisys_tensor.hpp"

#include "../utils.hpp"

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

#include "../core/llaisys_core.hpp"
#include "../ops/argmax/op.hpp"
#include "../ops/embedding/op.hpp"
#include "../ops/linear/op.hpp"
#include "../ops/add/op.hpp"
#include "../ops/rms_norm/op.hpp"
#include "../ops/rope/op.hpp"
#include "../ops/self_attention/op.hpp"
#include "../ops/swiglu/op.hpp"

struct LlaisysQwen2Model {
    LlaisysQwen2Meta meta;
    llaisysDeviceType_t device;
    int device_id;
    LlaisysQwen2Weights weights;

    size_t past_len;
    size_t cache_capacity;
    std::vector<llaisys::tensor_t> k_cache;
    std::vector<llaisys::tensor_t> v_cache;
};

namespace {
void copyTensorData(llaisys::tensor_t dst, llaisys::tensor_t src) {
    if (dst->numel() != src->numel() || dst->dtype() != src->dtype()) {
        std::cerr << "[ERROR] Qwen2: cache copy tensor mismatch." << std::endl;
        return;
    }

    llaisys::core::context().setDevice(dst->deviceType(), dst->deviceId());
    llaisys::core::context().runtime().api()->memcpy_sync(
        dst->data(),
        src->data(),
        src->numel() * src->elementSize(),
        LLAISYS_MEMCPY_D2D);
}

llaisys::tensor_t runOneTransformerLayer(
    LlaisysQwen2Model *model,
    size_t layer,
    llaisys::tensor_t x,
    llaisys::tensor_t pos_ids,
    size_t past_len,
    size_t total_len) {
    const auto &meta = model->meta;
    const auto device = model->device;
    const auto device_id = model->device_id;
    const auto dtype = meta.dtype;

    const size_t ntoken = x->shape()[0];
    const size_t kv_dim = meta.nkvh * meta.dh;

    auto attn_norm = llaisys::Tensor::create({ntoken, meta.hs}, dtype, device, device_id);
    llaisys::ops::rms_norm(
        attn_norm,
        x,
        model->weights.attn_norm_w[layer]->tensor,
        meta.epsilon);

    auto q = llaisys::Tensor::create({ntoken, meta.hs}, dtype, device, device_id);
    auto k = llaisys::Tensor::create({ntoken, kv_dim}, dtype, device, device_id);
    auto v = llaisys::Tensor::create({ntoken, kv_dim}, dtype, device, device_id);

    llaisys::ops::linear(
        q,
        attn_norm,
        model->weights.attn_q_w[layer]->tensor,
        model->weights.attn_q_b[layer]->tensor);

    llaisys::ops::linear(
        k,
        attn_norm,
        model->weights.attn_k_w[layer]->tensor,
        model->weights.attn_k_b[layer]->tensor);

    llaisys::ops::linear(
        v,
        attn_norm,
        model->weights.attn_v_w[layer]->tensor,
        model->weights.attn_v_b[layer]->tensor);

    auto q_3d = q->view({ntoken, meta.nh, meta.dh});
    auto k_3d = k->view({ntoken, meta.nkvh, meta.dh});
    auto v_3d = v->view({ntoken, meta.nkvh, meta.dh});

    auto q_rope = llaisys::Tensor::create({ntoken, meta.nh, meta.dh}, dtype, device, device_id);
    auto k_rope = llaisys::Tensor::create({ntoken, meta.nkvh, meta.dh}, dtype, device, device_id);

    llaisys::ops::rope(q_rope, q_3d, pos_ids, meta.theta);
    llaisys::ops::rope(k_rope, k_3d, pos_ids, meta.theta);

    auto attn_val = llaisys::Tensor::create({ntoken, meta.nh, meta.dh}, dtype, device, device_id);

    const float scale = 1.0f / std::sqrt(static_cast<float>(meta.dh));

    auto k_slot = model->k_cache[layer]->slice(0, past_len, total_len);
    auto v_slot = model->v_cache[layer]->slice(0, past_len, total_len);

    copyTensorData(k_slot, k_rope);
    copyTensorData(v_slot, v_3d);

    auto k_total = model->k_cache[layer]->slice(0, 0, total_len);
    auto v_total = model->v_cache[layer]->slice(0, 0, total_len);

    llaisys::ops::self_attention(
        attn_val,
        q_rope,
        k_total,
        v_total,
        scale);

    auto attn_2d = attn_val->view({ntoken, meta.hs});

    auto attn_out = llaisys::Tensor::create({ntoken, meta.hs}, dtype, device, device_id);

    llaisys::ops::linear(
        attn_out,
        attn_2d,
        model->weights.attn_o_w[layer]->tensor,
        nullptr);

    auto after_attn = llaisys::Tensor::create({ntoken, meta.hs}, dtype, device, device_id);

    llaisys::ops::add(after_attn, x, attn_out);

    auto mlp_norm = llaisys::Tensor::create({ntoken, meta.hs}, dtype, device, device_id);

    llaisys::ops::rms_norm(
        mlp_norm,
        after_attn,
        model->weights.mlp_norm_w[layer]->tensor,
        meta.epsilon);

    auto gate = llaisys::Tensor::create({ntoken, meta.di}, dtype, device, device_id);
    auto up = llaisys::Tensor::create({ntoken, meta.di}, dtype, device, device_id);

    llaisys::ops::linear(
        gate,
        mlp_norm,
        model->weights.mlp_gate_w[layer]->tensor,
        nullptr);

    llaisys::ops::linear(
        up,
        mlp_norm,
        model->weights.mlp_up_w[layer]->tensor,
        nullptr);

    auto mlp_hidden = llaisys::Tensor::create({ntoken, meta.di}, dtype, device, device_id);

    llaisys::ops::swiglu(
        mlp_hidden,
        gate,
        up);

    auto mlp_out = llaisys::Tensor::create({ntoken, meta.hs}, dtype, device, device_id);

    llaisys::ops::linear(
        mlp_out,
        mlp_hidden,
        model->weights.mlp_down_w[layer]->tensor,
        nullptr);

    auto layer_out = llaisys::Tensor::create({ntoken, meta.hs}, dtype, device, device_id);

    llaisys::ops::add(layer_out, after_attn, mlp_out);

    return layer_out;
}

llaisysTensor_t createTensor(const std::vector<size_t> &shape,
                             llaisysDataType_t dtype,
                             llaisysDeviceType_t device,
                             int device_id) {
    return new LlaisysTensor{llaisys::Tensor::create(shape, dtype, device, device_id)};
}

void destroyTensor(llaisysTensor_t tensor) {
    delete tensor;
}

llaisysTensor_t *createTensorArray(size_t n) {
    auto tensors = new llaisysTensor_t[n];
    for (size_t i = 0; i < n; ++i) {
        tensors[i] = nullptr;
    }
    return tensors;
}

void destroyTensorArray(llaisysTensor_t *tensors, size_t n) {
    if (tensors == nullptr) {
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        destroyTensor(tensors[i]);
    }
    delete[] tensors;
}

void createLayerTensorArray(llaisysTensor_t *&tensors,
                            size_t nlayer,
                            const std::vector<size_t> &shape,
                            llaisysDataType_t dtype,
                            llaisysDeviceType_t device,
                            int device_id) {
    tensors = createTensorArray(nlayer);
    for (size_t i = 0; i < nlayer; ++i) {
        tensors[i] = createTensor(shape, dtype, device, device_id);
    }
}

void destroyWeights(LlaisysQwen2Weights &weights, size_t nlayer) {
    destroyTensor(weights.in_embed);
    destroyTensor(weights.out_embed);
    destroyTensor(weights.out_norm_w);

    destroyTensorArray(weights.attn_norm_w, nlayer);
    destroyTensorArray(weights.attn_q_w, nlayer);
    destroyTensorArray(weights.attn_q_b, nlayer);
    destroyTensorArray(weights.attn_k_w, nlayer);
    destroyTensorArray(weights.attn_k_b, nlayer);
    destroyTensorArray(weights.attn_v_w, nlayer);
    destroyTensorArray(weights.attn_v_b, nlayer);
    destroyTensorArray(weights.attn_o_w, nlayer);
    destroyTensorArray(weights.mlp_norm_w, nlayer);
    destroyTensorArray(weights.mlp_gate_w, nlayer);
    destroyTensorArray(weights.mlp_up_w, nlayer);
    destroyTensorArray(weights.mlp_down_w, nlayer);
}
} // namespace

__C {
struct LlaisysQwen2Model *llaisysQwen2ModelCreate(const LlaisysQwen2Meta *meta,
                                                  llaisysDeviceType_t device,
                                                  int *device_ids,
                                                  int ndevice) {
    if (meta == nullptr) {
        std::cerr << "[ERROR] Qwen2: meta must not be null." << std::endl;
        return nullptr;
    }
    if (meta->nlayer == 0 || meta->hs == 0 || meta->nh == 0 || meta->nkvh == 0 || meta->dh == 0
        || meta->di == 0 || meta->voc == 0) {
        std::cerr << "[ERROR] Qwen2: invalid model metadata." << std::endl;
        return nullptr;
    }
    if (meta->hs != meta->nh * meta->dh) {
        std::cerr << "[ERROR] Qwen2: hs must equal nh * dh." << std::endl;
        return nullptr;
    }

    int device_id = 0;
    if (device_ids != nullptr && ndevice > 0) {
        device_id = device_ids[0];
    }

    auto model = new LlaisysQwen2Model{};
    model->meta = *meta;
    model->device = device;
    model->device_id = device_id;

    const auto dtype = meta->dtype;
    const auto nlayer = meta->nlayer;
    const auto kv_dim = meta->nkvh * meta->dh;

    model->weights.in_embed = createTensor({meta->voc, meta->hs}, dtype, device, device_id);
    model->weights.out_embed = createTensor({meta->voc, meta->hs}, dtype, device, device_id);
    model->weights.out_norm_w = createTensor({meta->hs}, dtype, device, device_id);

    createLayerTensorArray(model->weights.attn_norm_w, nlayer, {meta->hs}, dtype, device, device_id);
    createLayerTensorArray(model->weights.attn_q_w, nlayer, {meta->hs, meta->hs}, dtype, device, device_id);
    createLayerTensorArray(model->weights.attn_q_b, nlayer, {meta->hs}, dtype, device, device_id);
    createLayerTensorArray(model->weights.attn_k_w, nlayer, {kv_dim, meta->hs}, dtype, device, device_id);
    createLayerTensorArray(model->weights.attn_k_b, nlayer, {kv_dim}, dtype, device, device_id);
    createLayerTensorArray(model->weights.attn_v_w, nlayer, {kv_dim, meta->hs}, dtype, device, device_id);
    createLayerTensorArray(model->weights.attn_v_b, nlayer, {kv_dim}, dtype, device, device_id);
    createLayerTensorArray(model->weights.attn_o_w, nlayer, {meta->hs, meta->hs}, dtype, device, device_id);
    createLayerTensorArray(model->weights.mlp_norm_w, nlayer, {meta->hs}, dtype, device, device_id);
    createLayerTensorArray(model->weights.mlp_gate_w, nlayer, {meta->di, meta->hs}, dtype, device, device_id);
    createLayerTensorArray(model->weights.mlp_up_w, nlayer, {meta->di, meta->hs}, dtype, device, device_id);
    createLayerTensorArray(model->weights.mlp_down_w, nlayer, {meta->hs, meta->di}, dtype, device, device_id);

    model->past_len = 0;

// 不建议直接用 131072，会占非常多内存。
// 4096 对当前作业测试通常够用。
    model->cache_capacity = std::min(meta->maxseq, size_t(4096));

    model->k_cache.resize(nlayer);
    model->v_cache.resize(nlayer);

    for (size_t i = 0; i < nlayer; ++i) {
        model->k_cache[i] = llaisys::Tensor::create(
            {model->cache_capacity, meta->nkvh, meta->dh},
            dtype,
            device,
            device_id);

        model->v_cache[i] = llaisys::Tensor::create(
            {model->cache_capacity, meta->nkvh, meta->dh},
            dtype,
            device,
            device_id);
    }

    return model;
}
}

void llaisysQwen2ModelReset(struct LlaisysQwen2Model *model) {
    if (model == nullptr) {
        return;
    }

    model->past_len = 0;
}

void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *model) {
    if (model == nullptr) {
        return;
    }

    destroyWeights(model->weights, model->meta.nlayer);
    delete model;
}

struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(struct LlaisysQwen2Model *model) {
    if (model == nullptr) {
        std::cerr << "[ERROR] Qwen2: model must not be null." << std::endl;
        return nullptr;
    }
    return &model->weights;
}

int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *model, int64_t *token_ids, size_t ntoken) {
    if (model == nullptr || token_ids == nullptr || ntoken == 0) {
        std::cerr << "[ERROR] Qwen2: invalid infer arguments." << std::endl;
        return 0;
    }

    const auto &meta = model->meta;

    const size_t past_len = model->past_len;
    const size_t total_len = past_len + ntoken;

    if (total_len > model->cache_capacity) {
        std::cerr << "[ERROR] Qwen2: KV cache capacity exceeded." << std::endl;
        return 0;
    }

    const auto device = model->device;
    const auto device_id = model->device_id;
    const auto dtype = meta.dtype;

    auto token_tensor = llaisys::Tensor::create(
        {ntoken},
        LLAISYS_DTYPE_I64,
        device,
        device_id);

    token_tensor->load(token_ids);

    auto pos_ids = llaisys::Tensor::create(
        {ntoken},
        LLAISYS_DTYPE_I64,
        device,
        device_id);

    std::vector<int64_t> pos_host(ntoken);
    for (size_t i = 0; i < ntoken; ++i) {
        pos_host[i] = static_cast<int64_t>(past_len + i);
    }
    pos_ids->load(pos_host.data());

    auto hidden = llaisys::Tensor::create(
        {ntoken, meta.hs},
        dtype,
        device,
        device_id);

    llaisys::ops::embedding(
        hidden,
        token_tensor,
        model->weights.in_embed->tensor);

    for (size_t layer = 0; layer < meta.nlayer; ++layer) {
        hidden = runOneTransformerLayer(model, layer, hidden, pos_ids, past_len, total_len);
    }

    auto final_norm = llaisys::Tensor::create(
        {ntoken, meta.hs},
        dtype,
        device,
        device_id);

    llaisys::ops::rms_norm(
        final_norm,
        hidden,
        model->weights.out_norm_w->tensor,
        meta.epsilon);

    auto logits = llaisys::Tensor::create(
        {ntoken, meta.voc},
        dtype,
        device,
        device_id);

    llaisys::ops::linear(
        logits,
        final_norm,
        model->weights.out_embed->tensor,
        nullptr);

    auto last_logits_2d = logits->slice(0, ntoken - 1, ntoken);
    auto last_logits = last_logits_2d->view({meta.voc});

    auto max_idx = llaisys::Tensor::create(
        {1},
        LLAISYS_DTYPE_I64,
        device,
        device_id);

    auto max_val = llaisys::Tensor::create(
        {1},
        dtype,
        device,
        device_id);

    llaisys::ops::argmax(
        max_idx,
        max_val,
        last_logits);

    int64_t next_token = 0;

    llaisys::core::context().setDevice(device, device_id);
    llaisys::core::context().runtime().api()->memcpy_sync(
        &next_token,
        max_idx->data(),
        sizeof(int64_t),
        LLAISYS_MEMCPY_D2H);

    
    model->past_len = total_len;
    return next_token;
}

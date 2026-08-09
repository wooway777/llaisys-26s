#include "llaisys/models/qwen2.h"
#include "llaisys.h"
#include "llaisys/tensor.h"
#include "../llaisys_tensor.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "../../ops/add/op.hpp"
#include "../../ops/linear/op.hpp"
#ifdef ENABLE_METAX_API
#include "../../ops/linear/metax/linear_metax.hpp"
#endif
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/argmax/op.hpp"

typedef struct LlaisysQwen2Model {
    LlaisysQwen2Meta meta;
    LlaisysQwen2Weights weights;
    std::vector<llaisys::tensor_t> k_cache, v_cache;
    size_t cached_len = 0;
    llaisysDeviceType_t device_type;
    int device_id;
} LlaisysQwen2Model;

static void layer_forward(llaisys::tensor_t &x, 
                            int layer,
                            const LlaisysQwen2Weights &w,
                            const LlaisysQwen2Meta &meta,
                            llaisys::tensor_t &pos_ids,
                            float scale,
                            llaisys::tensor_t &k_cache, 
                            llaisys::tensor_t &v_cache,
                            size_t cached_len
                        ) {
    auto S = x->shape()[0];
    auto make = [&](const std::vector<size_t> &shape) {
        return llaisys::Tensor::create(shape, x->dtype(), x->deviceType(), x->deviceId());
    };
    llaisys::tensor_t h, q, k, v, attn, o, gate, up, gated, down;

    h = make({S, meta.hs});                    
    q = make({S, meta.nh * meta.dh});          
    k = make({S, meta.nkvh * meta.dh});        
    v = make({S, meta.nkvh * meta.dh});        
    auto q3d = q->view({S, meta.nh, meta.dh});        
    auto k3d = k->view({S, meta.nkvh, meta.dh});
    auto v3d = v->view({S, meta.nkvh, meta.dh});
    auto q_rope = make({S, meta.nh, meta.dh});          
    auto k_rope = make({S, meta.nkvh, meta.dh});
    attn = make({S, meta.nh, meta.dh});          
    auto attn2d = attn->view({S, meta.hs});             
    o = make({S, meta.hs});                          

    gate = make({S, meta.di});    
    up = make({S, meta.di});    
    gated = make({S, meta.di});    
    down = make({S, meta.hs});    

    // Attention
    llaisys::ops::rms_norm(h, x, w.attn_norm_w[layer]->tensor, meta.epsilon);
#ifdef ENABLE_METAX_API
    if (S == 1) {
        // decode: 融合 q/k/v 投影, 单次 launch 并行执行
        std::byte *qkv_outs[3] = {q->data(), k->data(), v->data()};
        const std::byte *qkv_ws[3] = {w.attn_q_w[layer]->tensor->data(),
                                      w.attn_k_w[layer]->tensor->data(),
                                      w.attn_v_w[layer]->tensor->data()};
        const std::byte *qkv_bs[3] = {w.attn_q_b[layer]->tensor->data(),
                                      w.attn_k_b[layer]->tensor->data(),
                                      w.attn_v_b[layer]->tensor->data()};
        size_t qkv_of[3] = {meta.nh * meta.dh, meta.nkvh * meta.dh, meta.nkvh * meta.dh};
        llaisys::ops::metax::linear_fused(qkv_outs, h->data(), qkv_ws, qkv_bs, qkv_of, 3,
                                          meta.dtype, meta.hs);
    } else {
        llaisys::ops::linear(q, h, w.attn_q_w[layer]->tensor, w.attn_q_b[layer]->tensor);
        llaisys::ops::linear(k, h, w.attn_k_w[layer]->tensor, w.attn_k_b[layer]->tensor);
        llaisys::ops::linear(v, h, w.attn_v_w[layer]->tensor, w.attn_v_b[layer]->tensor);
    }
#else
    llaisys::ops::linear(q, h, w.attn_q_w[layer]->tensor, w.attn_q_b[layer]->tensor);
    llaisys::ops::linear(k, h, w.attn_k_w[layer]->tensor, w.attn_k_b[layer]->tensor);
    llaisys::ops::linear(v, h, w.attn_v_w[layer]->tensor, w.attn_v_b[layer]->tensor);
#endif

    llaisys::ops::rope(q_rope, q3d, pos_ids, meta.theta);
    llaisys::ops::rope(k_rope, k3d, pos_ids, meta.theta);
    auto k_slice = k_cache->slice(0, cached_len, cached_len + S);
    k_slice->load(k_rope->data());
    auto v_slice = v_cache->slice(0, cached_len, cached_len + S);
    v_slice->load(v3d->data());

    auto k_all = k_cache->slice(0, 0, cached_len + S);
    auto v_all = v_cache->slice(0, 0, cached_len + S);
    llaisys::ops::self_attention(attn, q_rope, k_all, v_all, scale);
    llaisys::ops::linear(o, attn2d, w.attn_o_w[layer]->tensor, nullptr);
    llaisys::ops::add(x, x, o);

    // FFN
    llaisys::ops::rms_norm(h, x, w.mlp_norm_w[layer]->tensor, meta.epsilon);
#ifdef ENABLE_METAX_API
    if (S == 1) {
        // decode: 融合 gate/up 投影
        std::byte *gu_outs[2] = {gate->data(), up->data()};
        const std::byte *gu_ws[2] = {w.mlp_gate_w[layer]->tensor->data(),
                                     w.mlp_up_w[layer]->tensor->data()};
        const std::byte *gu_bs[2] = {nullptr, nullptr};
        size_t gu_of[2] = {meta.di, meta.di};
        llaisys::ops::metax::linear_fused(gu_outs, h->data(), gu_ws, gu_bs, gu_of, 2,
                                          meta.dtype, meta.hs);
    } else {
        llaisys::ops::linear(gate, h, w.mlp_gate_w[layer]->tensor, nullptr);
        llaisys::ops::linear(up, h, w.mlp_up_w[layer]->tensor, nullptr);
    }
#else
    llaisys::ops::linear(gate, h, w.mlp_gate_w[layer]->tensor, nullptr);
    llaisys::ops::linear(up, h, w.mlp_up_w[layer]->tensor, nullptr);
#endif
    llaisys::ops::swiglu(gated, gate, up);
    llaisys::ops::linear(down, gated, w.mlp_down_w[layer]->tensor, nullptr);
    llaisys::ops::add(x, x, down);
}

__C {
    __export LlaisysQwen2Model *llaisysQwen2ModelCreate(const LlaisysQwen2Meta *meta, 
                                               llaisysDeviceType_t device, 
                                               int *device_ids, 
                                               int ndevice) {
        LlaisysQwen2Model *model = new LlaisysQwen2Model;
        model->meta = *meta;
        model->device_type = device;
        model->device_id = device_ids[0];
        auto make_tensor = [&](const std::vector<size_t> &shape) -> llaisysTensor_t {
            return new LlaisysTensor{llaisys::Tensor::create(
                shape, meta->dtype, model->device_type, model->device_id
            )};
        };

        auto make_layer_tensors = [&](const std::vector<size_t> &shape) -> llaisysTensor_t * {
            auto *arr = new llaisysTensor_t[meta->nlayer];
            for (size_t i = 0; i < meta->nlayer; ++i) {
                arr[i] = make_tensor(shape);
            }
            return arr;
        };
        model->weights.in_embed   = make_tensor({meta->voc, meta->hs});
        model->weights.out_embed  = make_tensor({meta->voc, meta->hs});
        model->weights.out_norm_w = make_tensor({meta->hs});

        model->weights.attn_norm_w = make_layer_tensors({meta->hs});
        model->weights.mlp_norm_w  = make_layer_tensors({meta->hs});
        model->weights.attn_q_w    = make_layer_tensors({meta->nh * meta->dh, meta->hs});
        model->weights.attn_q_b    = make_layer_tensors({meta->nh * meta->dh});
        model->weights.attn_k_w    = make_layer_tensors({meta->nkvh * meta->dh, meta->hs});
        model->weights.attn_k_b    = make_layer_tensors({meta->nkvh * meta->dh});
        model->weights.attn_v_w    = make_layer_tensors({meta->nkvh * meta->dh, meta->hs});
        model->weights.attn_v_b    = make_layer_tensors({meta->nkvh * meta->dh});
        model->weights.attn_o_w    = make_layer_tensors({meta->hs, meta->nh * meta->dh});
        model->weights.mlp_gate_w  = make_layer_tensors({meta->di, meta->hs});
        model->weights.mlp_up_w    = make_layer_tensors({meta->di, meta->hs});
        model->weights.mlp_down_w  = make_layer_tensors({meta->hs, meta->di});
        size_t cache_len = std::min<size_t>(meta->maxseq, 2048);
        for (size_t i = 0; i < meta->nlayer; ++i) {
            model->k_cache.push_back(llaisys::Tensor::create(
                {cache_len, meta->nkvh, meta->dh}, meta->dtype,
                model->device_type, model->device_id));
            model->v_cache.push_back(llaisys::Tensor::create(
                {cache_len, meta->nkvh, meta->dh}, meta->dtype,
                model->device_type, model->device_id));
        }
        return model;
    }

    __export void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model * model) {
        delete model->weights.in_embed;
        delete model->weights.out_embed;
        delete model->weights.out_norm_w;

        auto release_layer_tensors = [&](llaisysTensor_t *arr) -> void {
            for (size_t i = 0; i < model->meta.nlayer; ++i) {
                delete arr[i];
            }
            delete[] arr;
        };
        release_layer_tensors(model->weights.attn_norm_w);
        release_layer_tensors(model->weights.mlp_norm_w);
        release_layer_tensors(model->weights.attn_q_w);
        release_layer_tensors(model->weights.attn_q_b);
        release_layer_tensors(model->weights.attn_k_w);
        release_layer_tensors(model->weights.attn_k_b);
        release_layer_tensors(model->weights.attn_v_w);
        release_layer_tensors(model->weights.attn_v_b);
        release_layer_tensors(model->weights.attn_o_w);
        release_layer_tensors(model->weights.mlp_gate_w);
        release_layer_tensors(model->weights.mlp_up_w);
        release_layer_tensors(model->weights.mlp_down_w);
        delete model;
    }

    __export struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(struct LlaisysQwen2Model * model) {
        return &model->weights;
    }

    __export int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model * model, int64_t * token_ids, size_t ntoken) {
        bool prefill = (model->cached_len == 0);
        size_t seq_len = prefill ? ntoken : 1;

        auto idx = llaisys::Tensor::create(
            {seq_len}, LLAISYS_DTYPE_I64, model->device_type, model->device_id);
        if (prefill)
            idx->load(token_ids);
        else {
            int64_t last = token_ids[ntoken - 1];
            idx->load(&last);
        }
        
        auto pos_ids = llaisys::Tensor::create(
            {seq_len}, LLAISYS_DTYPE_I64, model->device_type, model->device_id);
        std::vector<int64_t> pos(seq_len);
        for (size_t i = 0; i < seq_len; ++i)
            pos[i] = int64_t(model->cached_len + i);
        pos_ids->load(pos.data());

        auto x = llaisys::Tensor::create(
            {seq_len, model->meta.hs}, model->meta.dtype,
            model->device_type, model->device_id);
        llaisys::ops::embedding(x, idx, model->weights.in_embed->tensor);
        float scale = 1.0f / sqrt(float(model->meta.dh));

        for (size_t i = 0; i < model->meta.nlayer; ++i)
            layer_forward(x, i, model->weights, model->meta, pos_ids, scale,
                        model->k_cache[i], model->v_cache[i], model->cached_len);
        
        auto h_final = llaisys::Tensor::create(
            {seq_len, model->meta.hs}, model->meta.dtype,
            model->device_type, model->device_id);
        llaisys::ops::rms_norm(h_final, x, model->weights.out_norm_w->tensor, model->meta.epsilon);
        auto logits = llaisys::Tensor::create(
            {seq_len, model->meta.voc}, model->meta.dtype,
            model->device_type, model->device_id);
        llaisys::ops::linear(logits, h_final, model->weights.out_embed->tensor, nullptr);

        auto last = logits->slice(0, seq_len - 1, seq_len);
        auto last_1d = last->view({model->meta.voc});
        auto max_idx = llaisys::Tensor::create(
            {1}, LLAISYS_DTYPE_I64, model->device_type, model->device_id);
        auto max_val = llaisys::Tensor::create(
            {1}, model->meta.dtype, model->device_type, model->device_id);
        llaisys::ops::argmax(max_idx, max_val, last_1d);
        int64_t next = 0;
        if (model->device_type == LLAISYS_DEVICE_CPU) {
            next = *reinterpret_cast<const int64_t *>(max_idx->data());
        } else {
            llaisys::core::context().setDevice(model->device_type, model->device_id);
            llaisys::core::context().runtime().api()->memcpy_sync(
                &next, max_idx->data(), sizeof(int64_t), LLAISYS_MEMCPY_D2H);
        }
        model->cached_len += seq_len;
        return next;
    }

    // __export void llaisysQwen2ModelDebugForward(struct LlaisysQwen2Model *model,
    //                                           int64_t *token_ids, size_t ntoken,
    //                                           llaisysTensor_t out) {
    //     auto idx = llaisys::Tensor::create({ntoken}, LLAISYS_DTYPE_I64);
    //     idx->load(token_ids);
    //     auto pos_ids = llaisys::Tensor::create({ntoken}, LLAISYS_DTYPE_I64);
    //     std::vector<int64_t> pos(ntoken);
    //     for (size_t i = 0; i < ntoken; ++i) pos[i] = int64_t(i);
    //     pos_ids->load(pos.data());
    //     auto x = llaisys::Tensor::create({ntoken, model->meta.hs}, model->meta.dtype);
    //     llaisys::ops::embedding(x, idx, model->weights.in_embed->tensor);
    //     float scale = 1.0f / sqrt(float(model->meta.dh));
    //     layer_forward(x, 0, model->weights, model->meta, pos_ids, scale);
    //     out->tensor->load(x->data());
    // }
}

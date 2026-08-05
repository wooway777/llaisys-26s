#include "llaisys/models/qwen2.h"

#include "llaisys_tensor.hpp"

#include "../tensor/tensor.hpp"
#include "../ops/add/op.hpp"
#include "../ops/argmax/op.hpp"
#include "../ops/embedding/op.hpp"
#include "../ops/linear/op.hpp"
#include "../ops/rms_norm/op.hpp"
#include "../ops/rope/op.hpp"
#include "../ops/self_attention/op.hpp"
#include "../ops/swiglu/op.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct LlaisysQwen2Model {
    LlaisysQwen2Meta meta;
    llaisysDeviceType_t device;
    int device_id;
    LlaisysQwen2Weights weights;
    std::vector<llaisys::tensor_t> k_cache;
    std::vector<llaisys::tensor_t> v_cache;
    std::vector<int64_t> cached_token_ids;
};

static llaisysTensor_t create_tensor(
    const std::vector<size_t> &shape,
    llaisysDataType_t dtype,
    llaisysDeviceType_t device,
    int device_id) {
    return new LlaisysTensor{llaisys::Tensor::create(shape, dtype, device, device_id)};
}

static void destroy_tensor(llaisysTensor_t tensor) {
    if (tensor != nullptr) {
        delete tensor;
    }
}

static void destroy_tensor_array(llaisysTensor_t *tensors, size_t n) {
    if (tensors == nullptr) {
        return;
    }

    for (size_t i = 0; i < n; ++i) {
        destroy_tensor(tensors[i]);
    }

    delete[] tensors;
}

static llaisys::tensor_t create_temp_tensor(
    const std::vector<size_t> &shape,
    llaisysDataType_t dtype,
    llaisysDeviceType_t device,
    int device_id) {
    return llaisys::Tensor::create(shape, dtype, device, device_id);
}

static llaisys::tensor_t unwrap_tensor(llaisysTensor_t tensor) {
    return tensor->tensor;
}

static void reset_cache(LlaisysQwen2Model *model) {
    model->k_cache.assign(model->meta.nlayer, nullptr);
    model->v_cache.assign(model->meta.nlayer, nullptr);
    model->cached_token_ids.clear();
}

static bool can_reuse_cache(const LlaisysQwen2Model *model, const int64_t *token_ids, size_t ntoken) {
    if (model->cached_token_ids.size() > ntoken) {
        return false;
    }

    for (size_t i = 0; i < model->cached_token_ids.size(); ++i) {
        if (model->cached_token_ids[i] != token_ids[i]) {
            return false;
        }
    }

    return true;
}

static llaisys::tensor_t append_cache(llaisys::tensor_t cache, llaisys::tensor_t current) {
    if (cache == nullptr) {
        return current;
    }

    const size_t old_len = cache->shape()[0];
    const size_t new_len = current->shape()[0];
    const size_t n_kv_heads = current->shape()[1];
    const size_t head_dim = current->shape()[2];

    auto out = create_temp_tensor(
        {old_len + new_len, n_kv_heads, head_dim},
        current->dtype(),
        current->deviceType(),
        current->deviceId());

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    const size_t old_bytes = cache->numel() * cache->elementSize();
    const size_t new_bytes = current->numel() * current->elementSize();
    llaisys::core::context().runtime().api()->memcpy_sync(out->data(), cache->data(), old_bytes, LLAISYS_MEMCPY_D2D);
    llaisys::core::context().runtime().api()->memcpy_sync(out->data() + old_bytes, current->data(), new_bytes, LLAISYS_MEMCPY_D2D);
    return out;
}

__C {
    struct LlaisysQwen2Model *llaisysQwen2ModelCreate(
        const LlaisysQwen2Meta *meta,
        llaisysDeviceType_t device,
        int *device_ids,
        int ndevice) {
        int device_id = 0;
        if (device_ids != nullptr && ndevice > 0) {
            device_id = device_ids[0];
        }

        auto model = new LlaisysQwen2Model{};
        model->meta = *meta;
        model->device = device;
        model->device_id = device_id;
        reset_cache(model);

        const size_t nlayer = meta->nlayer;
        const size_t hs = meta->hs;
        const size_t nh = meta->nh;
        const size_t nkvh = meta->nkvh;
        const size_t dh = meta->dh;
        const size_t di = meta->di;
        const size_t voc = meta->voc;
        const size_t kv_dim = nkvh * dh;
        const llaisysDataType_t dtype = meta->dtype;

        auto &w = model->weights;

        w.in_embed = create_tensor({voc, hs}, dtype, device, device_id);
        w.out_embed = create_tensor({voc, hs}, dtype, device, device_id);
        w.out_norm_w = create_tensor({hs}, dtype, device, device_id);

        w.attn_norm_w = new llaisysTensor_t[nlayer]();
        w.attn_q_w = new llaisysTensor_t[nlayer]();
        w.attn_q_b = new llaisysTensor_t[nlayer]();
        w.attn_k_w = new llaisysTensor_t[nlayer]();
        w.attn_k_b = new llaisysTensor_t[nlayer]();
        w.attn_v_w = new llaisysTensor_t[nlayer]();
        w.attn_v_b = new llaisysTensor_t[nlayer]();
        w.attn_o_w = new llaisysTensor_t[nlayer]();
        w.mlp_norm_w = new llaisysTensor_t[nlayer]();
        w.mlp_gate_w = new llaisysTensor_t[nlayer]();
        w.mlp_up_w = new llaisysTensor_t[nlayer]();
        w.mlp_down_w = new llaisysTensor_t[nlayer]();

        for (size_t layer = 0; layer < nlayer; ++layer) {
            w.attn_norm_w[layer] = create_tensor({hs}, dtype, device, device_id);
            w.attn_q_w[layer] = create_tensor({hs, hs}, dtype, device, device_id);
            w.attn_q_b[layer] = create_tensor({hs}, dtype, device, device_id);
            w.attn_k_w[layer] = create_tensor({kv_dim, hs}, dtype, device, device_id);
            w.attn_k_b[layer] = create_tensor({kv_dim}, dtype, device, device_id);
            w.attn_v_w[layer] = create_tensor({kv_dim, hs}, dtype, device, device_id);
            w.attn_v_b[layer] = create_tensor({kv_dim}, dtype, device, device_id);
            w.attn_o_w[layer] = create_tensor({hs, hs}, dtype, device, device_id);
            w.mlp_norm_w[layer] = create_tensor({hs}, dtype, device, device_id);
            w.mlp_gate_w[layer] = create_tensor({di, hs}, dtype, device, device_id);
            w.mlp_up_w[layer] = create_tensor({di, hs}, dtype, device, device_id);
            w.mlp_down_w[layer] = create_tensor({hs, di}, dtype, device, device_id);
        }

        return model;
    }

    void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *model) {
        if (model == nullptr) {
            return;
        }

        const size_t nlayer = model->meta.nlayer;
        auto &w = model->weights;

        destroy_tensor(w.in_embed);
        destroy_tensor(w.out_embed);
        destroy_tensor(w.out_norm_w);

        destroy_tensor_array(w.attn_norm_w, nlayer);
        destroy_tensor_array(w.attn_q_w, nlayer);
        destroy_tensor_array(w.attn_q_b, nlayer);
        destroy_tensor_array(w.attn_k_w, nlayer);
        destroy_tensor_array(w.attn_k_b, nlayer);
        destroy_tensor_array(w.attn_v_w, nlayer);
        destroy_tensor_array(w.attn_v_b, nlayer);
        destroy_tensor_array(w.attn_o_w, nlayer);
        destroy_tensor_array(w.mlp_norm_w, nlayer);
        destroy_tensor_array(w.mlp_gate_w, nlayer);
        destroy_tensor_array(w.mlp_up_w, nlayer);
        destroy_tensor_array(w.mlp_down_w, nlayer);

        delete model;
    }

    struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(struct LlaisysQwen2Model *model) {
        return &model->weights;
    }

    int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *model, int64_t *token_ids, size_t ntoken) {
        if (model == nullptr || token_ids == nullptr || ntoken == 0) {
            return 0;
        }

        const auto &meta = model->meta;
        auto &w = model->weights;
        const llaisysDataType_t dtype = meta.dtype;
        const llaisysDeviceType_t device = model->device;
        const int device_id = model->device_id;
        const size_t hs = meta.hs;
        const size_t nh = meta.nh;
        const size_t nkvh = meta.nkvh;
        const size_t dh = meta.dh;
        const size_t di = meta.di;
        const size_t kv_dim = nkvh * dh;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dh));

        if (!can_reuse_cache(model, token_ids, ntoken)) {
            reset_cache(model);
        }

        size_t start_pos = model->cached_token_ids.size();
        size_t input_len = ntoken - start_pos;
        if (input_len == 0) {
            reset_cache(model);
            start_pos = 0;
            input_len = ntoken;
        }

        auto token_tensor = create_temp_tensor({input_len}, LLAISYS_DTYPE_I64, device, device_id);
        token_tensor->load(token_ids + start_pos);

        std::vector<int64_t> positions(input_len);
        for (size_t i = 0; i < input_len; ++i) {
            positions[i] = static_cast<int64_t>(start_pos + i);
        }
        auto pos_tensor = create_temp_tensor({input_len}, LLAISYS_DTYPE_I64, device, device_id);
        pos_tensor->load(positions.data());

        auto hidden = create_temp_tensor({input_len, hs}, dtype, device, device_id);
        llaisys::ops::embedding(hidden, token_tensor, unwrap_tensor(w.in_embed));

        for (size_t layer = 0; layer < meta.nlayer; ++layer) {
            auto residual = hidden;

            auto attn_norm = create_temp_tensor({input_len, hs}, dtype, device, device_id);
            llaisys::ops::rms_norm(attn_norm, hidden, unwrap_tensor(w.attn_norm_w[layer]), meta.epsilon);

            auto q_flat = create_temp_tensor({input_len, hs}, dtype, device, device_id);
            auto k_flat = create_temp_tensor({input_len, kv_dim}, dtype, device, device_id);
            auto v_flat = create_temp_tensor({input_len, kv_dim}, dtype, device, device_id);
            llaisys::ops::linear(q_flat, attn_norm, unwrap_tensor(w.attn_q_w[layer]), unwrap_tensor(w.attn_q_b[layer]));
            llaisys::ops::linear(k_flat, attn_norm, unwrap_tensor(w.attn_k_w[layer]), unwrap_tensor(w.attn_k_b[layer]));
            llaisys::ops::linear(v_flat, attn_norm, unwrap_tensor(w.attn_v_w[layer]), unwrap_tensor(w.attn_v_b[layer]));

            auto q_view = q_flat->view({input_len, nh, dh});
            auto k_view = k_flat->view({input_len, nkvh, dh});
            auto v_view = v_flat->view({input_len, nkvh, dh});

            auto q_rope = create_temp_tensor({input_len, nh, dh}, dtype, device, device_id);
            auto k_rope = create_temp_tensor({input_len, nkvh, dh}, dtype, device, device_id);
            llaisys::ops::rope(q_rope, q_view, pos_tensor, meta.theta);
            llaisys::ops::rope(k_rope, k_view, pos_tensor, meta.theta);

            model->k_cache[layer] = append_cache(model->k_cache[layer], k_rope);
            model->v_cache[layer] = append_cache(model->v_cache[layer], v_view);

            auto attn_val = create_temp_tensor({input_len, nh, dh}, dtype, device, device_id);
            llaisys::ops::self_attention(attn_val, q_rope, model->k_cache[layer], model->v_cache[layer], attn_scale);

            auto attn_flat = attn_val->view({input_len, hs});
            auto attn_proj = create_temp_tensor({input_len, hs}, dtype, device, device_id);
            llaisys::ops::linear(attn_proj, attn_flat, unwrap_tensor(w.attn_o_w[layer]), nullptr);

            auto after_attn = create_temp_tensor({input_len, hs}, dtype, device, device_id);
            llaisys::ops::add(after_attn, residual, attn_proj);

            auto mlp_residual = after_attn;
            auto mlp_norm = create_temp_tensor({input_len, hs}, dtype, device, device_id);
            llaisys::ops::rms_norm(mlp_norm, after_attn, unwrap_tensor(w.mlp_norm_w[layer]), meta.epsilon);

            auto gate = create_temp_tensor({input_len, di}, dtype, device, device_id);
            auto up = create_temp_tensor({input_len, di}, dtype, device, device_id);
            llaisys::ops::linear(gate, mlp_norm, unwrap_tensor(w.mlp_gate_w[layer]), nullptr);
            llaisys::ops::linear(up, mlp_norm, unwrap_tensor(w.mlp_up_w[layer]), nullptr);

            auto act = create_temp_tensor({input_len, di}, dtype, device, device_id);
            llaisys::ops::swiglu(act, gate, up);

            auto down = create_temp_tensor({input_len, hs}, dtype, device, device_id);
            llaisys::ops::linear(down, act, unwrap_tensor(w.mlp_down_w[layer]), nullptr);

            hidden = create_temp_tensor({input_len, hs}, dtype, device, device_id);
            llaisys::ops::add(hidden, mlp_residual, down);
        }

        model->cached_token_ids.assign(token_ids, token_ids + ntoken);

        auto final_norm = create_temp_tensor({input_len, hs}, dtype, device, device_id);
        llaisys::ops::rms_norm(final_norm, hidden, unwrap_tensor(w.out_norm_w), meta.epsilon);

        auto last_hidden = final_norm->slice(0, input_len - 1, input_len);
        auto logits = create_temp_tensor({1, meta.voc}, dtype, device, device_id);
        llaisys::ops::linear(logits, last_hidden, unwrap_tensor(w.out_embed), nullptr);

        auto logits_1d = logits->view({meta.voc});
        auto max_idx = create_temp_tensor({1}, LLAISYS_DTYPE_I64, device, device_id);
        auto max_val = create_temp_tensor({1}, dtype, device, device_id);
        llaisys::ops::argmax(max_idx, max_val, logits_1d);

        int64_t next_token = 0;
        if (max_idx->deviceType() == LLAISYS_DEVICE_CPU) {
            next_token = reinterpret_cast<int64_t *>(max_idx->data())[0];
        } else {
            llaisys::core::context().setDevice(max_idx->deviceType(), max_idx->deviceId());
            llaisys::core::context().runtime().api()->memcpy_sync(&next_token, max_idx->data(), sizeof(next_token), LLAISYS_MEMCPY_D2H);
        }

        return next_token;
    }
}

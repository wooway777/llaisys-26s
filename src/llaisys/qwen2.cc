#include "llaisys/models/qwen2.h"

#include "llaisys_tensor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../core/llaisys_core.hpp"
#include "../ops/add/op.hpp"
#include "../ops/argmax/op.hpp"
#include "../ops/embedding/op.hpp"
#include "../ops/linear/op.hpp"
#include "../ops/rms_norm/op.hpp"
#include "../ops/rope/op.hpp"
#include "../ops/self_attention/op.hpp"
#include "../ops/swiglu/op.hpp"
#include "../tensor/tensor.hpp"
#include "../utils.hpp"

struct LlaisysQwen2Model {
    LlaisysQwen2Meta meta;
    llaisysDeviceType_t device_type;
    int device_id;
    LlaisysQwen2Weights weights{};
    std::vector<std::unique_ptr<LlaisysTensor>> tensors;
    std::vector<llaisys::tensor_t> k_cache;
    std::vector<llaisys::tensor_t> v_cache;
    size_t cache_capacity = 0;
    size_t cached_tokens = 0;
};

static llaisysTensor_t create_tensor_handle(LlaisysQwen2Model *model, const std::vector<size_t> &shape) {
    auto tensor = std::make_unique<LlaisysTensor>();
    tensor->tensor = llaisys::Tensor::create(shape, model->meta.dtype, model->device_type, model->device_id);
    llaisysTensor_t handle = tensor.get();
    model->tensors.push_back(std::move(tensor));
    return handle;
}

static llaisys::tensor_t create_tensor(LlaisysQwen2Model *model, const std::vector<size_t> &shape) {
    return llaisys::Tensor::create(shape, model->meta.dtype, model->device_type, model->device_id);
}

static llaisys::tensor_t create_i64_tensor(LlaisysQwen2Model *model, const std::vector<size_t> &shape) {
    return llaisys::Tensor::create(shape, LLAISYS_DTYPE_I64, model->device_type, model->device_id);
}

static void allocate_weight_arrays(LlaisysQwen2Model *model) {
    const size_t nlayer = model->meta.nlayer;
    model->weights.attn_norm_w = new llaisysTensor_t[nlayer];
    model->weights.attn_q_w = new llaisysTensor_t[nlayer];
    model->weights.attn_q_b = new llaisysTensor_t[nlayer];
    model->weights.attn_k_w = new llaisysTensor_t[nlayer];
    model->weights.attn_k_b = new llaisysTensor_t[nlayer];
    model->weights.attn_v_w = new llaisysTensor_t[nlayer];
    model->weights.attn_v_b = new llaisysTensor_t[nlayer];
    model->weights.attn_o_w = new llaisysTensor_t[nlayer];
    model->weights.mlp_norm_w = new llaisysTensor_t[nlayer];
    model->weights.mlp_gate_w = new llaisysTensor_t[nlayer];
    model->weights.mlp_up_w = new llaisysTensor_t[nlayer];
    model->weights.mlp_down_w = new llaisysTensor_t[nlayer];
}

static void free_weight_arrays(LlaisysQwen2Model *model) {
    delete[] model->weights.attn_norm_w;
    delete[] model->weights.attn_q_w;
    delete[] model->weights.attn_q_b;
    delete[] model->weights.attn_k_w;
    delete[] model->weights.attn_k_b;
    delete[] model->weights.attn_v_w;
    delete[] model->weights.attn_v_b;
    delete[] model->weights.attn_o_w;
    delete[] model->weights.mlp_norm_w;
    delete[] model->weights.mlp_gate_w;
    delete[] model->weights.mlp_up_w;
    delete[] model->weights.mlp_down_w;
}

static void create_weights(LlaisysQwen2Model *model) {
    const auto &meta = model->meta;
    const size_t kv_hidden = meta.nkvh * meta.dh;

    model->weights.in_embed = create_tensor_handle(model, {meta.voc, meta.hs});
    model->weights.out_embed = create_tensor_handle(model, {meta.voc, meta.hs});
    model->weights.out_norm_w = create_tensor_handle(model, {meta.hs});

    for (size_t layer = 0; layer < meta.nlayer; ++layer) {
        model->weights.attn_norm_w[layer] = create_tensor_handle(model, {meta.hs});
        model->weights.attn_q_w[layer] = create_tensor_handle(model, {meta.hs, meta.hs});
        model->weights.attn_q_b[layer] = create_tensor_handle(model, {meta.hs});
        model->weights.attn_k_w[layer] = create_tensor_handle(model, {kv_hidden, meta.hs});
        model->weights.attn_k_b[layer] = create_tensor_handle(model, {kv_hidden});
        model->weights.attn_v_w[layer] = create_tensor_handle(model, {kv_hidden, meta.hs});
        model->weights.attn_v_b[layer] = create_tensor_handle(model, {kv_hidden});
        model->weights.attn_o_w[layer] = create_tensor_handle(model, {meta.hs, meta.hs});
        model->weights.mlp_norm_w[layer] = create_tensor_handle(model, {meta.hs});
        model->weights.mlp_gate_w[layer] = create_tensor_handle(model, {meta.di, meta.hs});
        model->weights.mlp_up_w[layer] = create_tensor_handle(model, {meta.di, meta.hs});
        model->weights.mlp_down_w[layer] = create_tensor_handle(model, {meta.hs, meta.di});
    }
}

static void ensure_supported_model(const LlaisysQwen2Model *model) {
    if (model->device_type != LLAISYS_DEVICE_CPU && model->device_type != LLAISYS_DEVICE_NVIDIA && model->device_type != LLAISYS_DEVICE_MACA) {
        throw std::runtime_error("Qwen2 backend currently supports CPU and NVIDIA devices.");
    }
}

static void device_memcpy(LlaisysQwen2Model *model,
                          void *dst,
                          const void *src,
                          size_t bytes,
                          llaisysMemcpyKind_t kind) {
    llaisys::core::context().setDevice(model->device_type, model->device_id);
    llaisys::core::context().runtime().api()->memcpy_sync(dst, src, bytes, kind);
}

static void copy_prefix(LlaisysQwen2Model *model, llaisys::tensor_t dst, llaisys::tensor_t src, size_t rows) {
    if (rows == 0) {
        return;
    }
    const size_t row_elems = src->shape()[1] * src->shape()[2];
    const size_t bytes = rows * row_elems * src->elementSize();
    device_memcpy(model, dst->data(), src->data(), bytes, LLAISYS_MEMCPY_D2D);
}

static void copy_to_cache(LlaisysQwen2Model *model, llaisys::tensor_t cache, size_t row_start, llaisys::tensor_t src) {
    const size_t rows = src->shape()[0];
    const size_t row_elems = src->shape()[1] * src->shape()[2];
    const size_t row_bytes = row_elems * src->elementSize();
    device_memcpy(model, cache->data() + row_start * row_bytes, src->data(), rows * row_bytes, LLAISYS_MEMCPY_D2D);
}

static void ensure_cache_capacity(LlaisysQwen2Model *model, size_t needed_tokens) {
    if (needed_tokens <= model->cache_capacity) {
        return;
    }

    size_t new_capacity = model->cache_capacity == 0 ? size_t(16) : model->cache_capacity;
    while (new_capacity < needed_tokens) {
        new_capacity *= 2;
    }
    if (new_capacity > model->meta.maxseq) {
        new_capacity = model->meta.maxseq;
    }
    if (new_capacity < needed_tokens) {
        throw std::runtime_error("Qwen2 sequence length exceeds max_position_embeddings.");
    }

    const size_t nlayer = model->meta.nlayer;
    const std::vector<size_t> cache_shape{new_capacity, model->meta.nkvh, model->meta.dh};
    for (size_t layer = 0; layer < nlayer; ++layer) {
        auto new_k = create_tensor(model, cache_shape);
        auto new_v = create_tensor(model, cache_shape);
        if (model->k_cache[layer]) {
            copy_prefix(model, new_k, model->k_cache[layer], model->cached_tokens);
            copy_prefix(model, new_v, model->v_cache[layer], model->cached_tokens);
        }
        model->k_cache[layer] = new_k;
        model->v_cache[layer] = new_v;
    }
    model->cache_capacity = new_capacity;
}

static llaisys::tensor_t make_token_tensor(LlaisysQwen2Model *model, const int64_t *token_ids, size_t ntoken) {
    auto tokens = create_i64_tensor(model, {ntoken});
    tokens->load(token_ids);
    return tokens;
}

static llaisys::tensor_t make_position_tensor(LlaisysQwen2Model *model, size_t start_pos, size_t ntoken) {
    std::vector<int64_t> positions(ntoken);
    for (size_t i = 0; i < ntoken; ++i) {
        positions[i] = static_cast<int64_t>(start_pos + i);
    }
    auto pos_ids = create_i64_tensor(model, {ntoken});
    pos_ids->load(positions.data());
    return pos_ids;
}

static int64_t read_i64_scalar(LlaisysQwen2Model *model, llaisys::tensor_t tensor) {
    int64_t host = 0;
    llaisysMemcpyKind_t kind = tensor->deviceType() == LLAISYS_DEVICE_CPU ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_D2H;
    device_memcpy(model, &host, tensor->data(), sizeof(int64_t), kind);
    return host;
}

static int64_t argmax_logits(LlaisysQwen2Model *model, llaisys::tensor_t logits) {
    auto max_idx = create_i64_tensor(model, {1});
    auto max_val = create_tensor(model, {1});
    llaisys::ops::argmax(max_idx, max_val, logits);
    return read_i64_scalar(model, max_idx);
}

static llaisys::tensor_t transformer_block(LlaisysQwen2Model *model,
                                           llaisys::tensor_t x,
                                           llaisys::tensor_t pos_ids,
                                           size_t layer,
                                           size_t qlen,
                                           size_t cache_start) {
    const auto &meta = model->meta;
    const auto &weights = model->weights;
    const size_t kv_hidden = meta.nkvh * meta.dh;
    const float scale = 1.0f / std::sqrt(static_cast<float>(meta.dh));

    auto attn_norm = create_tensor(model, {qlen, meta.hs});
    llaisys::ops::rms_norm(attn_norm, x, weights.attn_norm_w[layer]->tensor, meta.epsilon);

    auto q_proj = create_tensor(model, {qlen, meta.hs});
    auto k_proj = create_tensor(model, {qlen, kv_hidden});
    auto v_proj = create_tensor(model, {qlen, kv_hidden});
    llaisys::ops::linear(q_proj, attn_norm, weights.attn_q_w[layer]->tensor, weights.attn_q_b[layer]->tensor);
    llaisys::ops::linear(k_proj, attn_norm, weights.attn_k_w[layer]->tensor, weights.attn_k_b[layer]->tensor);
    llaisys::ops::linear(v_proj, attn_norm, weights.attn_v_w[layer]->tensor, weights.attn_v_b[layer]->tensor);

    auto q_view = q_proj->view({qlen, meta.nh, meta.dh});
    auto k_view = k_proj->view({qlen, meta.nkvh, meta.dh});
    auto v_view = v_proj->view({qlen, meta.nkvh, meta.dh});

    auto q_rope = create_tensor(model, {qlen, meta.nh, meta.dh});
    auto k_rope = create_tensor(model, {qlen, meta.nkvh, meta.dh});
    llaisys::ops::rope(q_rope, q_view, pos_ids, meta.theta);
    llaisys::ops::rope(k_rope, k_view, pos_ids, meta.theta);

    copy_to_cache(model, model->k_cache[layer], cache_start, k_rope);
    copy_to_cache(model, model->v_cache[layer], cache_start, v_view);

    const size_t kvlen = cache_start + qlen;
    auto k_all = model->k_cache[layer]->slice(0, 0, kvlen);
    auto v_all = model->v_cache[layer]->slice(0, 0, kvlen);
    auto attn = create_tensor(model, {qlen, meta.nh, meta.dh});
    llaisys::ops::self_attention(attn, q_rope, k_all, v_all, scale);

    auto attn_2d = attn->view({qlen, meta.hs});
    auto attn_out = create_tensor(model, {qlen, meta.hs});
    llaisys::ops::linear(attn_out, attn_2d, weights.attn_o_w[layer]->tensor, nullptr);

    auto after_attn = create_tensor(model, {qlen, meta.hs});
    llaisys::ops::add(after_attn, x, attn_out);

    auto mlp_norm = create_tensor(model, {qlen, meta.hs});
    llaisys::ops::rms_norm(mlp_norm, after_attn, weights.mlp_norm_w[layer]->tensor, meta.epsilon);

    auto gate = create_tensor(model, {qlen, meta.di});
    auto up = create_tensor(model, {qlen, meta.di});
    auto hidden = create_tensor(model, {qlen, meta.di});
    auto mlp_out = create_tensor(model, {qlen, meta.hs});
    llaisys::ops::linear(gate, mlp_norm, weights.mlp_gate_w[layer]->tensor, nullptr);
    llaisys::ops::linear(up, mlp_norm, weights.mlp_up_w[layer]->tensor, nullptr);
    llaisys::ops::swiglu(hidden, gate, up);
    llaisys::ops::linear(mlp_out, hidden, weights.mlp_down_w[layer]->tensor, nullptr);

    auto out = create_tensor(model, {qlen, meta.hs});
    llaisys::ops::add(out, after_attn, mlp_out);
    return out;
}

static int64_t infer_next_token(LlaisysQwen2Model *model, int64_t *token_ids, size_t ntoken) {
    ensure_supported_model(model);
    if (ntoken == 0) {
        throw std::runtime_error("Qwen2 infer needs at least one token.");
    }
    if (ntoken > 1) {
        model->cached_tokens = 0;
    }

    const size_t cache_start = model->cached_tokens;
    ensure_cache_capacity(model, cache_start + ntoken);

    auto tokens = make_token_tensor(model, token_ids, ntoken);
    auto pos_ids = make_position_tensor(model, cache_start, ntoken);
    auto x = create_tensor(model, {ntoken, model->meta.hs});
    llaisys::ops::embedding(x, tokens, model->weights.in_embed->tensor);

    for (size_t layer = 0; layer < model->meta.nlayer; ++layer) {
        x = transformer_block(model, x, pos_ids, layer, ntoken, cache_start);
    }

    model->cached_tokens += ntoken;

    auto final_norm = create_tensor(model, {ntoken, model->meta.hs});
    llaisys::ops::rms_norm(final_norm, x, model->weights.out_norm_w->tensor, model->meta.epsilon);

    auto last_hidden = final_norm->slice(0, ntoken - 1, ntoken);
    auto logits = create_tensor(model, {1, model->meta.voc});
    llaisys::ops::linear(logits, last_hidden, model->weights.out_embed->tensor, nullptr);
    return argmax_logits(model, logits);
}

__C {
    struct LlaisysQwen2Model *llaisysQwen2ModelCreate(const LlaisysQwen2Meta *meta,
                                                      llaisysDeviceType_t device,
                                                      int *device_ids,
                                                      int ndevice) {
        auto *model = new LlaisysQwen2Model();
        model->meta = *meta;
        model->device_type = device;
        model->device_id = ndevice > 0 && device_ids ? device_ids[0] : 0;

        allocate_weight_arrays(model);
        create_weights(model);
        model->k_cache.resize(model->meta.nlayer);
        model->v_cache.resize(model->meta.nlayer);
        return model;
    }

    void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *model) {
        if (!model) {
            return;
        }
        free_weight_arrays(model);
        delete model;
    }

    struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(struct LlaisysQwen2Model *model) {
        return &model->weights;
    }

    void llaisysQwen2ModelReset(struct LlaisysQwen2Model *model) {
        model->cached_tokens = 0;
    }

    int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *model, int64_t *token_ids, size_t ntoken) {
        return infer_next_token(model, token_ids, ntoken);
    }
}

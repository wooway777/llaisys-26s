#include "llaisys/models/qwen2.h"
#include "llaisys/ops.h"
#include "llaisys/tensor.h"

#include "../utils.hpp"
#include "../core/llaisys_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// 内部模型结构体
struct LlaisysQwen2Model {
    LlaisysQwen2Meta meta;
    llaisysDeviceType_t device;
    int device_id;

    llaisysTensor_t in_embed{nullptr};
    llaisysTensor_t out_embed{nullptr};
    llaisysTensor_t out_norm_w{nullptr};

    std::vector<llaisysTensor_t> attn_norm_w;
    std::vector<llaisysTensor_t> attn_q_w;
    std::vector<llaisysTensor_t> attn_q_b;
    std::vector<llaisysTensor_t> attn_k_w;
    std::vector<llaisysTensor_t> attn_k_b;
    std::vector<llaisysTensor_t> attn_v_w;
    std::vector<llaisysTensor_t> attn_v_b;
    std::vector<llaisysTensor_t> attn_o_w;

    std::vector<llaisysTensor_t> mlp_norm_w;
    std::vector<llaisysTensor_t> mlp_gate_w;
    std::vector<llaisysTensor_t> mlp_up_w;
    std::vector<llaisysTensor_t> mlp_down_w;

    std::vector<llaisysTensor_t> k_cache;
    std::vector<llaisysTensor_t> v_cache;

    size_t total_len{0};
};

static size_t numel_of(llaisysTensor_t t) {
    size_t ndim = tensorGetNdim(t);
    std::vector<size_t> shape(ndim);
    tensorGetShape(t, shape.data());
    size_t n = 1;
    for (size_t s : shape) {
        n *= s;
    }
    return n;
}

static void copy_bytes(void *dst, const void *src, size_t nbytes, llaisysDeviceType_t device, int device_id) {
    if (device == LLAISYS_DEVICE_CPU) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    llaisys::core::context().setDevice(device, device_id);
    llaisys::core::context().runtime().api()->memcpy_sync(dst, src, nbytes, LLAISYS_MEMCPY_D2D);
}
static llaisysTensor_t clone_contiguous(llaisysTensor_t src) {
    size_t ndim = tensorGetNdim(src);
    std::vector<size_t> shape(ndim);
    tensorGetShape(src, shape.data());
    llaisysTensor_t dst = tensorCreate(
        shape.data(),
        ndim,
        tensorGetDataType(src),
        tensorGetDeviceType(src),
        tensorGetDeviceId(src));
    copy_bytes(
        tensorGetData(dst),
        tensorGetData(src),
        numel_of(src) * llaisys::utils::dsize(tensorGetDataType(src)),
        tensorGetDeviceType(src),
        tensorGetDeviceId(src));
    return dst;
}

// 沿第 0 维拼接，结果为独立拥有的连续张量
static llaisysTensor_t concat_seq_dim(llaisysTensor_t a, llaisysTensor_t b) {
    if (!a) {
        return clone_contiguous(b);
    }
    if (!b) {
        return a;
    }

    size_t shape_a[3], shape_b[3];
    tensorGetShape(a, shape_a);
    tensorGetShape(b, shape_b);

    size_t new_shape[3] = {shape_a[0] + shape_b[0], shape_a[1], shape_a[2]};
    llaisysTensor_t c = tensorCreate(
        new_shape,
        3,
        tensorGetDataType(a),
        tensorGetDeviceType(a),
        tensorGetDeviceId(a));

    size_t elem_size = llaisys::utils::dsize(tensorGetDataType(a));
    size_t row_bytes = shape_a[1] * shape_a[2] * elem_size;

    auto *dst = static_cast<uint8_t *>(tensorGetData(c));
    auto *src_a = static_cast<uint8_t *>(tensorGetData(a));
    auto *src_b = static_cast<uint8_t *>(tensorGetData(b));

    copy_bytes(dst, src_a, shape_a[0] * row_bytes, tensorGetDeviceType(a), tensorGetDeviceId(a));
    copy_bytes(dst + shape_a[0] * row_bytes, src_b, shape_b[0] * row_bytes, tensorGetDeviceType(a), tensorGetDeviceId(a));

    tensorDestroy(a);
    return c;
}

static llaisysTensor_t create_2d(
    size_t rows,
    size_t cols,
    llaisysDataType_t dtype,
    llaisysDeviceType_t device,
    int device_id) {
    size_t shape[2] = {rows, cols};
    return tensorCreate(shape, 2, dtype, device, device_id);
}

static llaisysTensor_t create_1d(
    size_t n,
    llaisysDataType_t dtype,
    llaisysDeviceType_t device,
    int device_id) {
    size_t shape[1] = {n};
    return tensorCreate(shape, 1, dtype, device, device_id);
}

extern "C" {

LlaisysQwen2Model *llaisysQwen2ModelCreate(
    const LlaisysQwen2Meta *meta,
    llaisysDeviceType_t device,
    int *device_ids,
    int ndevice) {
    auto *model = new LlaisysQwen2Model();
    model->meta = *meta;
    model->device = device;
    model->device_id = (ndevice > 0) ? device_ids[0] : 0;

    size_t nlayer = meta->nlayer;
    size_t kv_dim = meta->nkvh * meta->dh;

    model->attn_norm_w.resize(nlayer, nullptr);
    model->attn_q_w.resize(nlayer, nullptr);
    model->attn_q_b.resize(nlayer, nullptr);
    model->attn_k_w.resize(nlayer, nullptr);
    model->attn_k_b.resize(nlayer, nullptr);
    model->attn_v_w.resize(nlayer, nullptr);
    model->attn_v_b.resize(nlayer, nullptr);
    model->attn_o_w.resize(nlayer, nullptr);
    model->mlp_norm_w.resize(nlayer, nullptr);
    model->mlp_gate_w.resize(nlayer, nullptr);
    model->mlp_up_w.resize(nlayer, nullptr);
    model->mlp_down_w.resize(nlayer, nullptr);
    model->k_cache.resize(nlayer, nullptr);
    model->v_cache.resize(nlayer, nullptr);

    model->in_embed = create_2d(meta->voc, meta->hs, meta->dtype, device, model->device_id);
    model->out_embed = create_2d(meta->voc, meta->hs, meta->dtype, device, model->device_id);
    model->out_norm_w = create_1d(meta->hs, meta->dtype, device, model->device_id);

    for (size_t l = 0; l < nlayer; ++l) {
        model->attn_norm_w[l] = create_1d(meta->hs, meta->dtype, device, model->device_id);
        model->attn_q_w[l] = create_2d(meta->hs, meta->hs, meta->dtype, device, model->device_id);
        model->attn_q_b[l] = create_1d(meta->hs, meta->dtype, device, model->device_id);
        model->attn_k_w[l] = create_2d(kv_dim, meta->hs, meta->dtype, device, model->device_id);
        model->attn_k_b[l] = create_1d(kv_dim, meta->dtype, device, model->device_id);
        model->attn_v_w[l] = create_2d(kv_dim, meta->hs, meta->dtype, device, model->device_id);
        model->attn_v_b[l] = create_1d(kv_dim, meta->dtype, device, model->device_id);
        model->attn_o_w[l] = create_2d(meta->hs, meta->hs, meta->dtype, device, model->device_id);

        model->mlp_norm_w[l] = create_1d(meta->hs, meta->dtype, device, model->device_id);
        model->mlp_gate_w[l] = create_2d(meta->di, meta->hs, meta->dtype, device, model->device_id);
        model->mlp_up_w[l] = create_2d(meta->di, meta->hs, meta->dtype, device, model->device_id);
        model->mlp_down_w[l] = create_2d(meta->hs, meta->di, meta->dtype, device, model->device_id);
    }

    return model;
}

void llaisysQwen2ModelDestroy(LlaisysQwen2Model *model) {
    if (!model) {
        return;
    }
    auto destroy = [](llaisysTensor_t &t) {
        if (t) {
            tensorDestroy(t);
            t = nullptr;
        }
    };
    destroy(model->in_embed);
    destroy(model->out_embed);
    destroy(model->out_norm_w);
    for (auto &t : model->attn_norm_w) destroy(t);
    for (auto &t : model->attn_q_w) destroy(t);
    for (auto &t : model->attn_q_b) destroy(t);
    for (auto &t : model->attn_k_w) destroy(t);
    for (auto &t : model->attn_k_b) destroy(t);
    for (auto &t : model->attn_v_w) destroy(t);
    for (auto &t : model->attn_v_b) destroy(t);
    for (auto &t : model->attn_o_w) destroy(t);
    for (auto &t : model->mlp_norm_w) destroy(t);
    for (auto &t : model->mlp_gate_w) destroy(t);
    for (auto &t : model->mlp_up_w) destroy(t);
    for (auto &t : model->mlp_down_w) destroy(t);
    for (auto &t : model->k_cache) destroy(t);
    for (auto &t : model->v_cache) destroy(t);
    delete model;
}

LlaisysQwen2Weights *llaisysQwen2ModelWeights(LlaisysQwen2Model *model) {
    static LlaisysQwen2Weights w;
    w.in_embed = model->in_embed;
    w.out_embed = model->out_embed;
    w.out_norm_w = model->out_norm_w;
    w.attn_norm_w = model->attn_norm_w.data();
    w.attn_q_w = model->attn_q_w.data();
    w.attn_q_b = model->attn_q_b.data();
    w.attn_k_w = model->attn_k_w.data();
    w.attn_k_b = model->attn_k_b.data();
    w.attn_v_w = model->attn_v_w.data();
    w.attn_v_b = model->attn_v_b.data();
    w.attn_o_w = model->attn_o_w.data();
    w.mlp_norm_w = model->mlp_norm_w.data();
    w.mlp_gate_w = model->mlp_gate_w.data();
    w.mlp_up_w = model->mlp_up_w.data();
    w.mlp_down_w = model->mlp_down_w.data();
    return &w;
}

int64_t llaisysQwen2ModelInfer(
    LlaisysQwen2Model *model,
    int64_t *token_ids,
    size_t ntoken) {
    const auto &meta = model->meta;
    const size_t hs = meta.hs;
    const size_t nh = meta.nh;
    const size_t nkvh = meta.nkvh;
    const size_t dh = meta.dh;
    const size_t di = meta.di;
    const size_t vocab = meta.voc;
    const size_t kv_dim = nkvh * dh;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

    size_t hidden_shape[2] = {ntoken, hs};
    llaisysTensor_t hidden = tensorCreate(hidden_shape, 2, meta.dtype, model->device, model->device_id);

    // Embedding: index 必须是 I64 一维张量
    size_t index_shape[1] = {ntoken};
    llaisysTensor_t index = tensorCreate(index_shape, 1, LLAISYS_DTYPE_I64, model->device, model->device_id);
    tensorLoad(index, token_ids);
    llaisysEmbedding(hidden, index, model->in_embed);
    tensorDestroy(index);

    // 位置 id
    std::vector<int64_t> pos_ids_host(ntoken);
    for (size_t i = 0; i < ntoken; ++i) {
        pos_ids_host[i] = static_cast<int64_t>(model->total_len + i);
    }
    llaisysTensor_t pos_ids = tensorCreate(index_shape, 1, LLAISYS_DTYPE_I64, model->device, model->device_id);
    tensorLoad(pos_ids, pos_ids_host.data());

    for (size_t l = 0; l < meta.nlayer; ++l) {
        llaisysTensor_t residual = hidden;

        llaisysTensor_t hidden_norm = tensorCreate(hidden_shape, 2, meta.dtype, model->device, model->device_id);
        llaisysRmsNorm(hidden_norm, hidden, model->attn_norm_w[l], meta.epsilon);

        size_t q_shape[2] = {ntoken, hs};
        size_t kv_shape[2] = {ntoken, kv_dim};
        llaisysTensor_t q = tensorCreate(q_shape, 2, meta.dtype, model->device, model->device_id);
        llaisysTensor_t k = tensorCreate(kv_shape, 2, meta.dtype, model->device, model->device_id);
        llaisysTensor_t v = tensorCreate(kv_shape, 2, meta.dtype, model->device, model->device_id);

        llaisysLinear(q, hidden_norm, model->attn_q_w[l], model->attn_q_b[l]);
        llaisysLinear(k, hidden_norm, model->attn_k_w[l], model->attn_k_b[l]);
        llaisysLinear(v, hidden_norm, model->attn_v_w[l], model->attn_v_b[l]);
        tensorDestroy(hidden_norm);

        size_t q_3d_shape[3] = {ntoken, nh, dh};
        size_t kv_3d_shape[3] = {ntoken, nkvh, dh};
        llaisysTensor_t q_3d = tensorView(q, q_3d_shape, 3);
        llaisysTensor_t k_3d = tensorView(k, kv_3d_shape, 3);
        llaisysTensor_t v_3d = tensorView(v, kv_3d_shape, 3);

        llaisysROPE(q_3d, q_3d, pos_ids, meta.theta);
        llaisysROPE(k_3d, k_3d, pos_ids, meta.theta);

        model->k_cache[l] = concat_seq_dim(model->k_cache[l], k_3d);
        model->v_cache[l] = concat_seq_dim(model->v_cache[l], v_3d);

        size_t attn_shape[3] = {ntoken, nh, dh};
        llaisysTensor_t attn_out = tensorCreate(attn_shape, 3, meta.dtype, model->device, model->device_id);
        llaisysSelfAttention(attn_out, q_3d, model->k_cache[l], model->v_cache[l], scale);

        tensorDestroy(q_3d);
        tensorDestroy(k_3d);
        tensorDestroy(v_3d);
        tensorDestroy(q);
        tensorDestroy(k);
        tensorDestroy(v);

        size_t attn_2d_shape[2] = {ntoken, hs};
        llaisysTensor_t attn_2d = tensorView(attn_out, attn_2d_shape, 2);
        llaisysTensor_t attn_proj = tensorCreate(attn_2d_shape, 2, meta.dtype, model->device, model->device_id);
        llaisysLinear(attn_proj, attn_2d, model->attn_o_w[l], nullptr);
        tensorDestroy(attn_2d);
        tensorDestroy(attn_out);

        llaisysTensor_t new_hidden = tensorCreate(hidden_shape, 2, meta.dtype, model->device, model->device_id);
        llaisysAdd(new_hidden, attn_proj, residual);
        tensorDestroy(attn_proj);
        tensorDestroy(hidden);
        hidden = new_hidden;

        residual = hidden;
        hidden_norm = tensorCreate(hidden_shape, 2, meta.dtype, model->device, model->device_id);
        llaisysRmsNorm(hidden_norm, hidden, model->mlp_norm_w[l], meta.epsilon);

        size_t mlp_shape[2] = {ntoken, di};
        llaisysTensor_t gate = tensorCreate(mlp_shape, 2, meta.dtype, model->device, model->device_id);
        llaisysTensor_t up = tensorCreate(mlp_shape, 2, meta.dtype, model->device, model->device_id);
        llaisysLinear(gate, hidden_norm, model->mlp_gate_w[l], nullptr);
        llaisysLinear(up, hidden_norm, model->mlp_up_w[l], nullptr);
        tensorDestroy(hidden_norm);

        llaisysTensor_t swiglu_out = tensorCreate(mlp_shape, 2, meta.dtype, model->device, model->device_id);
        llaisysSwiGLU(swiglu_out, gate, up);
        tensorDestroy(gate);
        tensorDestroy(up);

        llaisysTensor_t down_out = tensorCreate(hidden_shape, 2, meta.dtype, model->device, model->device_id);
        llaisysLinear(down_out, swiglu_out, model->mlp_down_w[l], nullptr);
        tensorDestroy(swiglu_out);

        new_hidden = tensorCreate(hidden_shape, 2, meta.dtype, model->device, model->device_id);
        llaisysAdd(new_hidden, down_out, residual);
        tensorDestroy(down_out);
        tensorDestroy(hidden);
        hidden = new_hidden;
    }

    tensorDestroy(pos_ids);

    // 只取最后一个 token 做 LM head + argmax
    llaisysTensor_t last_hidden = tensorSlice(hidden, 0, ntoken - 1, ntoken);
    size_t last_shape[2] = {1, hs};
    llaisysTensor_t last_contig = tensorCreate(last_shape, 2, meta.dtype, model->device, model->device_id);
    copy_bytes(
        tensorGetData(last_contig),
        tensorGetData(last_hidden),
        hs * llaisys::utils::dsize(meta.dtype),
        model->device,
        model->device_id);
    tensorDestroy(last_hidden);
    tensorDestroy(hidden);

    llaisysTensor_t final_norm = tensorCreate(last_shape, 2, meta.dtype, model->device, model->device_id);
    llaisysRmsNorm(final_norm, last_contig, model->out_norm_w, meta.epsilon);
    tensorDestroy(last_contig);

    size_t logits_shape[2] = {1, vocab};
    llaisysTensor_t logits = tensorCreate(logits_shape, 2, meta.dtype, model->device, model->device_id);
    llaisysLinear(logits, final_norm, model->out_embed, nullptr);
    tensorDestroy(final_norm);

    model->total_len += ntoken;

    size_t flat_shape[1] = {vocab};
    llaisysTensor_t flat_logits = tensorView(logits, flat_shape, 1);

    size_t one_shape[1] = {1};
    llaisysTensor_t max_val_tensor = tensorCreate(one_shape, 1, meta.dtype, model->device, model->device_id);
    llaisysTensor_t max_idx_tensor = tensorCreate(one_shape, 1, LLAISYS_DTYPE_I64, model->device, model->device_id);
    llaisysArgmax(max_idx_tensor, max_val_tensor, flat_logits);

    int64_t next_token = 0;
    if (model->device == LLAISYS_DEVICE_CPU) {
        next_token = *static_cast<int64_t *>(tensorGetData(max_idx_tensor));
    } else {
        llaisys::core::context().setDevice(model->device, model->device_id);
        llaisys::core::context().runtime().api()->memcpy_sync(
            &next_token, tensorGetData(max_idx_tensor), sizeof(int64_t), LLAISYS_MEMCPY_D2H);
        // MUSA synchronous memcpy does not wait for kernels on the default stream;
        // drain the device so exiting with in-flight work cannot crash driver teardown.
        llaisys::core::context().runtime().api()->device_synchronize();
    }
    tensorDestroy(flat_logits);
    tensorDestroy(max_val_tensor);
    tensorDestroy(max_idx_tensor);
    tensorDestroy(logits);

    return next_token;
}

} // extern "C"

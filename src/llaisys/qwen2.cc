#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "llaisys/models/qwen2.h"
#include "llaisys/ops.h"
#include "llaisys/runtime.h"
#include "llaisys/tensor.h"

// Number of per-layer pointer-array fields in LlaisysQwen2Weights (fixed by
// the struct layout in qwen2.h, NOT the model layer count; the layer count
// comes from meta->nlayer at runtime).
#define QWEN2_NUM_WEIGHT_FIELDS 12

// Collect the addresses of the 12 per-layer pointer-array fields of
// LlaisysQwen2Weights, so they can be allocated/freed uniformly.
static void qwen2_layer_array_fields(struct LlaisysQwen2Weights *w, llaisysTensor_t ***out) {
    out[0] = &w->attn_norm_w;
    out[1] = &w->attn_q_w;
    out[2] = &w->attn_q_b;
    out[3] = &w->attn_k_w;
    out[4] = &w->attn_k_b;
    out[5] = &w->attn_v_w;
    out[6] = &w->attn_v_b;
    out[7] = &w->attn_o_w;
    out[8] = &w->mlp_norm_w;
    out[9] = &w->mlp_gate_w;
    out[10] = &w->mlp_up_w;
    out[11] = &w->mlp_down_w;
}

// Allocate a weight tensor with the given shape on the target device.
template <typename... Dims>
static llaisysTensor_t qwen2_create_weight(llaisysDataType_t dtype,
                                           llaisysDeviceType_t device, int device_id,
                                           Dims... dims) {
    size_t shape[] = {size_t(dims)...};
    return tensorCreate(shape, sizeof...(dims), dtype, device, device_id);
}

__C {
    struct LlaisysQwen2Model *llaisysQwen2ModelCreate(const LlaisysQwen2Meta *meta, llaisysDeviceType_t device, int *device_ids, int ndevice) {
        int device_id = (ndevice > 0 && device_ids != nullptr) ? device_ids[0] : 0;

        struct LlaisysQwen2Model *model = (struct LlaisysQwen2Model *)malloc(sizeof(struct LlaisysQwen2Model));
        model->meta_ptr = (struct LlaisysQwen2Meta *)malloc(sizeof(struct LlaisysQwen2Meta));
        *model->meta_ptr = *meta;

        // calloc zeroes the struct so unset handles are NULL.
        struct LlaisysQwen2Weights *w = (struct LlaisysQwen2Weights *)calloc(1, sizeof(struct LlaisysQwen2Weights));

        // Global weights.
        w->in_embed = qwen2_create_weight(meta->dtype, device, device_id, meta->voc, meta->hs);
        w->out_embed = qwen2_create_weight(meta->dtype, device, device_id, meta->voc, meta->hs);
        w->out_norm_w = qwen2_create_weight(meta->dtype, device, device_id, meta->hs);

        // Allocate the per-layer handle arrays.
        llaisysTensor_t **fields[QWEN2_NUM_WEIGHT_FIELDS];
        qwen2_layer_array_fields(w, fields);
        for (int i = 0; i < QWEN2_NUM_WEIGHT_FIELDS; ++i) {
            *fields[i] = (llaisysTensor_t *)calloc(meta->nlayer, sizeof(llaisysTensor_t));
        }

        // Per-layer weights; data is copied in later via tensorLoad.
        const size_t qdim = meta->nh * meta->dh;
        const size_t kvdim = meta->nkvh * meta->dh;
        for (size_t l = 0; l < meta->nlayer; ++l) {
            w->attn_norm_w[l] = qwen2_create_weight(meta->dtype, device, device_id, meta->hs);
            w->attn_q_w[l] = qwen2_create_weight(meta->dtype, device, device_id, qdim, meta->hs);
            w->attn_q_b[l] = qwen2_create_weight(meta->dtype, device, device_id, qdim);
            w->attn_k_w[l] = qwen2_create_weight(meta->dtype, device, device_id, kvdim, meta->hs);
            w->attn_k_b[l] = qwen2_create_weight(meta->dtype, device, device_id, kvdim);
            w->attn_v_w[l] = qwen2_create_weight(meta->dtype, device, device_id, kvdim, meta->hs);
            w->attn_v_b[l] = qwen2_create_weight(meta->dtype, device, device_id, kvdim);
            w->attn_o_w[l] = qwen2_create_weight(meta->dtype, device, device_id, meta->hs, qdim);
            w->mlp_norm_w[l] = qwen2_create_weight(meta->dtype, device, device_id, meta->hs);
            w->mlp_gate_w[l] = qwen2_create_weight(meta->dtype, device, device_id, meta->di, meta->hs);
            w->mlp_up_w[l] = qwen2_create_weight(meta->dtype, device, device_id, meta->di, meta->hs);
            w->mlp_down_w[l] = qwen2_create_weight(meta->dtype, device, device_id, meta->hs, meta->di);
        }

        model->weights_ptr = w;
        model->device_type = device;
        model->ndevice = ndevice;
        model->device_ids = nullptr;
        if (ndevice > 0 && device_ids != nullptr) {
            model->device_ids = (int *)malloc(size_t(ndevice) * sizeof(int));
            std::memcpy(model->device_ids, device_ids, size_t(ndevice) * sizeof(int));
        }
        model->kv_cache_size = 0;
        // KV cache: [nlayer, maxseq, nkvh, dh].
        model->k_cache = qwen2_create_weight(meta->dtype, device, device_id, meta->nlayer, meta->maxseq, meta->nkvh, meta->dh);
        model->v_cache = qwen2_create_weight(meta->dtype, device, device_id, meta->nlayer, meta->maxseq, meta->nkvh, meta->dh);
        return model;
    }

    struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(struct LlaisysQwen2Model * model) {
        return model->weights_ptr;
    }

    void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model * model) {
        struct LlaisysQwen2Weights *w = model->weights_ptr;

        // Single tensor handles (delete nullptr is safe).
        tensorDestroy(w->in_embed);
        tensorDestroy(w->out_embed);
        tensorDestroy(w->out_norm_w);

        // Per-layer arrays: destroy each handle, then free the array.
        llaisysTensor_t **fields[QWEN2_NUM_WEIGHT_FIELDS];
        qwen2_layer_array_fields(w, fields);
        for (int i = 0; i < QWEN2_NUM_WEIGHT_FIELDS; ++i) {
            llaisysTensor_t *array = *fields[i];
            for (size_t l = 0; l < model->meta_ptr->nlayer; ++l) {
                tensorDestroy(array[l]);
            }
            free(array);
        }
        // KV cache buffers and the device id list.
        tensorDestroy(model->k_cache);
        tensorDestroy(model->v_cache);
        model->kv_cache_size = 0;
        free(model->device_ids);

        free(w);
        free(model->meta_ptr);
        free(model);
    }

    int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *model, int64_t *token_ids, size_t ntoken) {
        struct LlaisysQwen2Meta *meta = model->meta_ptr;
        struct LlaisysQwen2Weights *w = model->weights_ptr;
        llaisysDeviceType_t device = model->device_type;
        int device_id = (model->ndevice > 0 && model->device_ids != nullptr) ? model->device_ids[0] : 0;
        const llaisysDataType_t dtype = meta->dtype;
        const size_t hs = meta->hs, nh = meta->nh, nkvh = meta->nkvh, dh = meta->dh, di = meta->di;
        const size_t qdim = nh * dh, kvdim = nkvh * dh;

        // tensorLoad copies according to the current context device.
        llaisysSetContextRuntime(device, device_id);

        // A shorter sequence means a brand-new conversation: drop the cache.
        if (ntoken <= size_t(model->kv_cache_size)) {
            model->kv_cache_size = 0;
        }
        const size_t kv_prev = size_t(model->kv_cache_size); // already cached tokens
        const size_t qlen = ntoken - kv_prev;                // new tokens this call (prefill: ntoken, decode: 1)
        const size_t kvlen = ntoken;                         // total KV length seen by attention

        std::vector<llaisysTensor_t> tmps; // view/slice handles, destroyed on exit

        // Cache accessors: slicing the leading dims keeps tensors contiguous,
        // so slots can be used directly as op outputs.
        auto cache_slot = [&](llaisysTensor_t cache, size_t l, size_t start, size_t end) {
            llaisysTensor_t layer = tensorSlice(cache, 0, l, l + 1);
            tmps.push_back(layer);
            size_t flat_shape[] = {meta->maxseq, kvdim};
            llaisysTensor_t flat = tensorView(layer, flat_shape, 2);
            tmps.push_back(flat);
            llaisysTensor_t slot = tensorSlice(flat, 0, start, end); // [end-start, kvdim]
            tmps.push_back(slot);
            return slot;
        };
        auto cache_prefix = [&](llaisysTensor_t cache, size_t l, size_t len) {
            llaisysTensor_t layer = tensorSlice(cache, 0, l, l + 1);
            tmps.push_back(layer);
            size_t full_shape[] = {meta->maxseq, nkvh, dh};
            llaisysTensor_t full = tensorView(layer, full_shape, 3);
            tmps.push_back(full);
            llaisysTensor_t prefix = tensorSlice(full, 0, 0, len); // [len, nkvh, dh]
            tmps.push_back(prefix);
            return prefix;
        };

        // Load the new token ids and their absolute positions.
        llaisysTensor_t embed_in = qwen2_create_weight(LLAISYS_DTYPE_I64, device, device_id, qlen);
        tensorLoad(embed_in, token_ids + kv_prev);
        std::vector<int64_t> pos(qlen);
        for (size_t s = 0; s < qlen; ++s) {
            pos[s] = int64_t(kv_prev + s);
        }
        llaisysTensor_t pos_ids = qwen2_create_weight(LLAISYS_DTYPE_I64, device, device_id, qlen);
        tensorLoad(pos_ids, pos.data());

        // Activation buffers, allocated once and reused across layers.
        llaisysTensor_t x = qwen2_create_weight(dtype, device, device_id, qlen, hs);
        llaisysTensor_t x_next = qwen2_create_weight(dtype, device, device_id, qlen, hs);
        llaisysTensor_t norm_buf = qwen2_create_weight(dtype, device, device_id, qlen, hs);
        llaisysTensor_t q_lin = qwen2_create_weight(dtype, device, device_id, qlen, qdim);
        llaisysTensor_t attn = qwen2_create_weight(dtype, device, device_id, qlen, nh, dh);
        llaisysTensor_t o = qwen2_create_weight(dtype, device, device_id, qlen, hs);
        llaisysTensor_t gate = qwen2_create_weight(dtype, device, device_id, qlen, di);
        llaisysTensor_t up = qwen2_create_weight(dtype, device, device_id, qlen, di);
        llaisysTensor_t ffn = qwen2_create_weight(dtype, device, device_id, qlen, di);

        llaisysEmbedding(x, embed_in, w->in_embed);
        const float scale = 1.0f / std::sqrt(float(dh));

        for (size_t l = 0; l < meta->nlayer; ++l) {
            // ---- Attention block ----
            llaisysRmsNorm(norm_buf, x, w->attn_norm_w[l], meta->epsilon);

            // Q for the new tokens only; new K/V are written straight into the
            // cache slot of this layer.
            llaisysLinear(q_lin, norm_buf, w->attn_q_w[l], w->attn_q_b[l]);
            llaisysTensor_t k_slot = cache_slot(model->k_cache, l, kv_prev, ntoken);
            llaisysTensor_t v_slot = cache_slot(model->v_cache, l, kv_prev, ntoken);
            llaisysLinear(k_slot, norm_buf, w->attn_k_w[l], w->attn_k_b[l]);
            llaisysLinear(v_slot, norm_buf, w->attn_v_w[l], w->attn_v_b[l]);

            // RoPE is safe in place (pairs are read before being written).
            size_t q3_shape[] = {qlen, nh, dh};
            llaisysTensor_t q3 = tensorView(q_lin, q3_shape, 3);
            tmps.push_back(q3);
            size_t k3_shape[] = {qlen, nkvh, dh};
            llaisysTensor_t k3 = tensorView(k_slot, k3_shape, 3);
            tmps.push_back(k3);
            llaisysROPE(q3, q3, pos_ids, meta->theta);
            llaisysROPE(k3, k3, pos_ids, meta->theta);

            // Attention over the full cached KV (works for prefill and decode).
            llaisysTensor_t k_full = cache_prefix(model->k_cache, l, kvlen);
            llaisysTensor_t v_full = cache_prefix(model->v_cache, l, kvlen);
            llaisysSelfAttention(attn, q3, k_full, v_full, scale);

            size_t flat_shape[] = {qlen, qdim};
            llaisysTensor_t attn_flat = tensorView(attn, flat_shape, 2);
            tmps.push_back(attn_flat);
            llaisysLinear(o, attn_flat, w->attn_o_w[l], nullptr);
            llaisysAdd(x_next, x, o);
            std::swap(x, x_next);

            // ---- MLP block ----
            llaisysRmsNorm(norm_buf, x, w->mlp_norm_w[l], meta->epsilon);
            llaisysLinear(gate, norm_buf, w->mlp_gate_w[l], nullptr);
            llaisysLinear(up, norm_buf, w->mlp_up_w[l], nullptr);
            llaisysSwiGLU(ffn, gate, up);
            llaisysLinear(o, ffn, w->mlp_down_w[l], nullptr);
            llaisysAdd(x_next, x, o);
            std::swap(x, x_next);
        }

        // ---- LM head on the last position ----
        llaisysRmsNorm(norm_buf, x, w->out_norm_w, meta->epsilon);
        llaisysTensor_t logits = qwen2_create_weight(dtype, device, device_id, qlen, meta->voc);
        llaisysLinear(logits, norm_buf, w->out_embed, nullptr);
        llaisysTensor_t last_logits = tensorSlice(logits, 0, qlen - 1, qlen);
        tmps.push_back(last_logits);

        llaisysTensor_t max_idx = qwen2_create_weight(LLAISYS_DTYPE_I64, device, device_id, 1);
        llaisysTensor_t max_val = qwen2_create_weight(dtype, device, device_id, 1);
        llaisysArgmax(max_idx, max_val, last_logits);
        // tensorGetData returns a device pointer on NVIDIA, so copy the
        // result back to host memory instead of dereferencing it directly.
        int64_t next_token;
        tensorDump(max_idx, &next_token);

        model->kv_cache_size = int(ntoken);

        // ---- Cleanup ----
        for (llaisysTensor_t t : tmps) {
            tensorDestroy(t);
        }
        tensorDestroy(embed_in);
        tensorDestroy(pos_ids);
        tensorDestroy(x);
        tensorDestroy(x_next);
        tensorDestroy(norm_buf);
        tensorDestroy(q_lin);
        tensorDestroy(attn);
        tensorDestroy(o);
        tensorDestroy(gate);
        tensorDestroy(up);
        tensorDestroy(ffn);
        tensorDestroy(logits);
        tensorDestroy(max_idx);
        tensorDestroy(max_val);

        return next_token;
    }
}

#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>

#include "../../utils.hpp"
#include "llaisys/models/qwen2.h"
#include "llaisys/ops.h"
#include "llaisys/runtime.h"

llaisysTensor_t embedding(int64_t *token_ids, size_t ntoken, llaisysTensor_t in_embed) {
    size_t in_embed_shape[2];
    tensorGetShape(in_embed, in_embed_shape);
    size_t output_shape[2] = {ntoken, in_embed_shape[1]};
    llaisysTensor_t output = tensorCreate(output_shape, 2, tensorGetDataType(in_embed), tensorGetDeviceType(in_embed), tensorGetDeviceId(in_embed));
    size_t index_shape[1] = {ntoken};
    llaisysTensor_t index = tensorCreate(index_shape, 1, LLAISYS_DTYPE_I64, tensorGetDeviceType(in_embed), tensorGetDeviceId(in_embed));
    tensorLoad(index, token_ids);
    llaisysEmbedding(output, index, in_embed);
    tensorDestroy(index);
    return output;
}
llaisysTensor_t attention(
    llaisysTensor_t input,
    LlaisysQwen2Weights weight,
    LlaisysQwen2Meta meta,
    llaisysTensor_t *k_cache,
    llaisysTensor_t *v_cache,
    size_t layer, size_t start_pos) {
    CHECK_ARGUMENT(input != nullptr && k_cache != nullptr && v_cache != nullptr && layer < meta.nlayer && tensorGetNdim(input) == 2, "Invalid attention arguments");
    llaisysDataType_t dtype = tensorGetDataType(input);
    llaisysDeviceType_t device_type = tensorGetDeviceType(input);
    int device_id = tensorGetDeviceId(input);
    size_t input_shape[2];
    tensorGetShape(input, input_shape);
    size_t seq_len = input_shape[0];
    CHECK_ARGUMENT(seq_len != 0 && input_shape[1] == meta.hs && meta.nh != 0 && meta.nkvh != 0 && meta.dh != 0 && meta.hs == meta.nh * meta.dh && meta.nh % meta.nkvh == 0 && start_pos <= meta.maxseq && seq_len <= meta.maxseq - start_pos, "Invalid attention arguments");
    CHECK_ARGUMENT(k_cache[layer] != nullptr && v_cache[layer] != nullptr && tensorGetNdim(k_cache[layer]) == 3 && tensorGetNdim(v_cache[layer]) == 3, "Invalid attention arguments");
    size_t k_cache_shape[3], v_cache_shape[3];
    tensorGetShape(k_cache[layer], k_cache_shape);
    tensorGetShape(v_cache[layer], v_cache_shape);
    CHECK_ARGUMENT(k_cache_shape[0] == meta.maxseq && k_cache_shape[1] == meta.nkvh && k_cache_shape[2] == meta.dh && v_cache_shape[0] == meta.maxseq && v_cache_shape[1] == meta.nkvh && v_cache_shape[2] == meta.dh, "Invalid attention arguments");
    size_t total_len = start_pos + seq_len;
    std::function<llaisysTensor_t(size_t *)> createTypedTensor = [dtype, device_type, device_id](size_t *shape) {
        return tensorCreate(shape, 2, dtype, device_type, device_id);
    };
    llaisysTensor_t input_normed = createTypedTensor(input_shape);
    llaisysRmsNorm(input_normed, input, weight.attn_norm_w[layer], meta.epsilon);

    size_t q_new_shape[2] = {seq_len, meta.nh * meta.dh};
    size_t kv_new_shape[2] = {seq_len, meta.nkvh * meta.dh};
    llaisysTensor_t q_new = createTypedTensor(q_new_shape);
    llaisysTensor_t k_new = createTypedTensor(kv_new_shape);
    llaisysLinear(q_new, input_normed, weight.attn_q_w[layer], weight.attn_q_b[layer]);
    llaisysLinear(k_new, input_normed, weight.attn_k_w[layer], weight.attn_k_b[layer]);

    size_t q_shape[3] = {seq_len, meta.nh, meta.dh};
    size_t kv_shape[3] = {seq_len, meta.nkvh, meta.dh};
    llaisysTensor_t q = tensorView(q_new, q_shape, 3);
    llaisysTensor_t k = tensorView(k_new, kv_shape, 3);
    llaisysTensor_t q_rope = tensorCreate(q_shape, 3, dtype, device_type, device_id);
    llaisysTensor_t k_new_cache = tensorSlice(k_cache[layer], 0, start_pos, total_len);
    llaisysTensor_t v_new_cache = tensorSlice(v_cache[layer], 0, start_pos, total_len);
    llaisysTensor_t v = tensorView(v_new_cache, kv_new_shape, 2);

    size_t pos_ids_shape[1] = {seq_len};
    llaisysTensor_t pos_ids = tensorCreate(pos_ids_shape, 1, LLAISYS_DTYPE_I64, device_type, device_id);
    std::vector<int64_t> pos_ids_raw(seq_len);
    for (size_t i = 0; i < seq_len; i++) {
        pos_ids_raw[i] = static_cast<int64_t>(start_pos + i);
    }
    tensorLoad(pos_ids, pos_ids_raw.data());

    llaisysROPE(q_rope, q, pos_ids, meta.theta);
    llaisysROPE(k_new_cache, k, pos_ids, meta.theta);
    llaisysLinear(v, input_normed, weight.attn_v_w[layer], weight.attn_v_b[layer]);

    llaisysTensor_t k_all = tensorSlice(k_cache[layer], 0, 0, total_len);
    llaisysTensor_t v_all = tensorSlice(v_cache[layer], 0, 0, total_len);
    llaisysTensor_t attn_value = tensorCreate(q_shape, 3, dtype, device_type, device_id);
    llaisysSelfAttention(attn_value, q_rope, k_all, v_all, 1.0f / std::sqrt(static_cast<float>(meta.dh)));

    llaisysTensor_t attn_value_2d = tensorView(attn_value, q_new_shape, 2);
    llaisysTensor_t attn_output = createTypedTensor(input_shape);
    size_t zero_bias_shape[1] = {meta.hs};
    llaisysTensor_t zero_bias = tensorCreate(zero_bias_shape, 1, dtype, device_type, device_id);
    std::vector<std::byte> zero_bias_raw(meta.hs * llaisys::utils::dsize(dtype), std::byte{0});
    tensorLoad(zero_bias, zero_bias_raw.data());
    llaisysLinear(attn_output, attn_value_2d, weight.attn_o_w[layer], zero_bias);
    llaisysTensor_t output = createTypedTensor(input_shape);
    llaisysAdd(output, input, attn_output);

    tensorDestroy(input_normed);
    tensorDestroy(q_new);
    tensorDestroy(k_new);
    tensorDestroy(q);
    tensorDestroy(k);
    tensorDestroy(q_rope);
    tensorDestroy(k_new_cache);
    tensorDestroy(v_new_cache);
    tensorDestroy(v);
    tensorDestroy(pos_ids);
    tensorDestroy(k_all);
    tensorDestroy(v_all);
    tensorDestroy(attn_value);
    tensorDestroy(attn_value_2d);
    tensorDestroy(attn_output);
    tensorDestroy(zero_bias);
    return output;
}

llaisysTensor_t mlp(
    llaisysTensor_t input,
    LlaisysQwen2Weights weight,
    LlaisysQwen2Meta meta,
    size_t layer) {
    llaisysDataType_t dtype = tensorGetDataType(input);
    llaisysDeviceType_t device_type = tensorGetDeviceType(input);
    int device_id = tensorGetDeviceId(input);
    size_t input_shape[2];
    tensorGetShape(input, input_shape);
    size_t seq_len = input_shape[0];
    std::function<llaisysTensor_t(size_t *)> createTypedTensor = [dtype, device_type, device_id](size_t *shape) {
        return tensorCreate(shape, 2, dtype, device_type, device_id);
    };

    llaisysTensor_t input_normed = createTypedTensor(input_shape);
    llaisysRmsNorm(input_normed, input, weight.mlp_norm_w[layer], meta.epsilon);

    size_t hidden_shape[2] = {seq_len, meta.di};
    llaisysTensor_t gate = createTypedTensor(hidden_shape);
    llaisysTensor_t up = createTypedTensor(hidden_shape);
    size_t hidden_bias_shape[1] = {meta.di};
    llaisysTensor_t hidden_bias = tensorCreate(hidden_bias_shape, 1, dtype, device_type, device_id);
    std::vector<std::byte> hidden_bias_raw(meta.di * llaisys::utils::dsize(dtype), std::byte{0});
    tensorLoad(hidden_bias, hidden_bias_raw.data());
    llaisysLinear(gate, input_normed, weight.mlp_gate_w[layer], hidden_bias);
    llaisysLinear(up, input_normed, weight.mlp_up_w[layer], hidden_bias);

    llaisysTensor_t swiglu = createTypedTensor(hidden_shape);
    llaisysSwiGLU(swiglu, gate, up);

    llaisysTensor_t down = createTypedTensor(input_shape);
    size_t output_bias_shape[1] = {meta.hs};
    llaisysTensor_t output_bias = tensorCreate(output_bias_shape, 1, dtype, device_type, device_id);
    std::vector<std::byte> output_bias_raw(meta.hs * llaisys::utils::dsize(dtype), std::byte{0});
    tensorLoad(output_bias, output_bias_raw.data());
    llaisysLinear(down, swiglu, weight.mlp_down_w[layer], output_bias);

    llaisysTensor_t output = createTypedTensor(input_shape);
    llaisysAdd(output, input, down);

    tensorDestroy(input_normed);
    tensorDestroy(gate);
    tensorDestroy(up);
    tensorDestroy(hidden_bias);
    tensorDestroy(swiglu);
    tensorDestroy(down);
    tensorDestroy(output_bias);
    return output;
}

llaisysTensor_t output_head(
    llaisysTensor_t input,
    LlaisysQwen2Weights weight,
    LlaisysQwen2Meta meta) {
    llaisysDataType_t dtype = tensorGetDataType(input);
    llaisysDeviceType_t device_type = tensorGetDeviceType(input);
    int device_id = tensorGetDeviceId(input);
    size_t input_shape[2];
    tensorGetShape(input, input_shape);
    size_t seq_len = input_shape[0];

    llaisysTensor_t last_input = tensorSlice(input, 0, seq_len - 1, seq_len);
    size_t last_input_shape[2] = {1, meta.hs};
    llaisysTensor_t input_normed = tensorCreate(last_input_shape, 2, dtype, device_type, device_id);
    llaisysRmsNorm(input_normed, last_input, weight.out_norm_w, meta.epsilon);

    size_t logits_shape[2] = {1, meta.voc};
    llaisysTensor_t logits = tensorCreate(logits_shape, 2, dtype, device_type, device_id);
    size_t output_bias_shape[1] = {meta.voc};
    llaisysTensor_t output_bias = tensorCreate(output_bias_shape, 1, dtype, device_type, device_id);
    std::vector<std::byte> output_bias_raw(meta.voc * llaisys::utils::dsize(dtype), std::byte{0});
    tensorLoad(output_bias, output_bias_raw.data());
    llaisysLinear(logits, input_normed, weight.out_embed, output_bias);

    size_t output_shape[1] = {meta.voc};
    llaisysTensor_t output = tensorView(logits, output_shape, 1);

    tensorDestroy(last_input);
    tensorDestroy(input_normed);
    tensorDestroy(logits);
    tensorDestroy(output_bias);
    return output;
}

__C {
    struct LlaisysQwen2Model *llaisysQwen2ModelCreate(const LlaisysQwen2Meta *meta, llaisysDeviceType_t device, int *device_ids, int ndevice) {
        auto *model = new LlaisysQwen2Model{};
        model->meta = LlaisysQwen2Meta(*meta);
        model->weights = new LlaisysQwen2Weights{};
        model->ntoken = 0;
        model->device_id = device_ids[0];
        model->device_type = device;
        model->k_cache = new llaisysTensor_t[meta->nlayer];
        model->v_cache = new llaisysTensor_t[meta->nlayer];
        size_t shape[3] = {meta->maxseq, meta->nkvh, meta->dh};
        for (size_t i = 0; i < meta->nlayer; i++) {
            model->k_cache[i] = tensorCreate(shape, 3, meta->dtype, device, device_ids[0]);
            model->v_cache[i] = tensorCreate(shape, 3, meta->dtype, device, device_ids[0]);
        }
        return model;
    }

    void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model * model) {
        if (model == nullptr) {
            return;
        }
        if (model->k_cache) {
            for (size_t i = 0; i < model->meta.nlayer; i++) {
                tensorDestroy(model->k_cache[i]);
            }
            delete[] model->k_cache;
        }
        if (model->v_cache) {
            for (size_t i = 0; i < model->meta.nlayer; i++) {
                tensorDestroy(model->v_cache[i]);
            }
            delete[] model->v_cache;
        }
        delete model->weights;
        delete model;
    }

    struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(struct LlaisysQwen2Model * model) {
        return model->weights;
    }

    int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model * model, int64_t *token_ids, size_t ntoken) {
        if (!(model != nullptr && token_ids != nullptr && model->weights != nullptr && ntoken != 0 && model->meta.voc != 0 && model->ntoken <= model->meta.maxseq && ntoken <= model->meta.maxseq - model->ntoken)) {
            std::cout << "llaisysQwen2ModelInfer: Invalid inference arguments" << std::endl;
            return -1;
        }
        llaisysTensor_t data = embedding(token_ids, ntoken, model->weights->in_embed);
        size_t start_pos = model->ntoken;
        for (size_t layer = 0; layer < model->meta.nlayer; layer++) {
            llaisysTensor_t output = attention(data, *model->weights, model->meta, model->k_cache, model->v_cache, layer, start_pos);
            tensorDestroy(data);
            data = output;
            output = mlp(data, *model->weights, model->meta, layer);
            tensorDestroy(data);
            data = output;
        }

        llaisysTensor_t logits = output_head(data, *model->weights, model->meta);
        tensorDestroy(data);
        size_t scalar_shape[1] = {1};
        llaisysTensor_t max_idx = tensorCreate(scalar_shape, 1, LLAISYS_DTYPE_I64, model->device_type, model->device_id);
        llaisysTensor_t max_val = tensorCreate(scalar_shape, 1, model->meta.dtype, model->device_type, model->device_id);
        llaisysArgmax(max_idx, max_val, logits);
        int64_t token_id;
        const llaisysMemcpyKind_t copy_kind =
            model->device_type == LLAISYS_DEVICE_CPU
                ? LLAISYS_MEMCPY_H2H
                : LLAISYS_MEMCPY_D2H;
        llaisysGetRuntimeAPI(model->device_type)
            ->memcpy_sync(&token_id, tensorGetData(max_idx), sizeof(token_id),
                          copy_kind);

        model->ntoken += ntoken;
        tensorDestroy(logits);
        tensorDestroy(max_idx);
        tensorDestroy(max_val);
        return token_id;
    }
}

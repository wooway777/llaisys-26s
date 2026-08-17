#include "llaisys/models/qwen2.h"

#include "llaisys_tensor.hpp"

#include "../models/qwen2/model.hpp"

#include <cstring>

__C {
    struct LlaisysQwen2Model {
        llaisys::models::Qwen2Model *model;
        LlaisysQwen2Weights *cached_weights;
    };

    struct LlaisysQwen2Model *llaisysQwen2ModelCreate(
        const LlaisysQwen2Meta *meta,
        llaisysDeviceType_t device,
        int *device_ids,
        int ndevice) {

        auto *handle = new LlaisysQwen2Model();
        handle->model = new llaisys::models::Qwen2Model(*meta, device, device_ids, ndevice);
        handle->cached_weights = nullptr;
        return handle;
    }

    void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *model) {
        if (model) {
            if (model->cached_weights) {
                // Clean up weight arrays (but not the tensors themselves - model owns them)
                delete[] model->cached_weights->attn_norm_w;
                delete[] model->cached_weights->attn_q_w;
                delete[] model->cached_weights->attn_q_b;
                delete[] model->cached_weights->attn_k_w;
                delete[] model->cached_weights->attn_k_b;
                delete[] model->cached_weights->attn_v_w;
                delete[] model->cached_weights->attn_v_b;
                delete[] model->cached_weights->attn_o_w;
                delete[] model->cached_weights->mlp_norm_w;
                delete[] model->cached_weights->mlp_gate_w;
                delete[] model->cached_weights->mlp_up_w;
                delete[] model->cached_weights->mlp_down_w;
                delete model->cached_weights;
            }
            delete model->model;
            delete model;
        }
    }

    struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(struct LlaisysQwen2Model *model) {
        if (model->cached_weights) {
            // Clean up old cached weights
            delete[] model->cached_weights->attn_norm_w;
            delete[] model->cached_weights->attn_q_w;
            delete[] model->cached_weights->attn_q_b;
            delete[] model->cached_weights->attn_k_w;
            delete[] model->cached_weights->attn_k_b;
            delete[] model->cached_weights->attn_v_w;
            delete[] model->cached_weights->attn_v_b;
            delete[] model->cached_weights->attn_o_w;
            delete[] model->cached_weights->mlp_norm_w;
            delete[] model->cached_weights->mlp_gate_w;
            delete[] model->cached_weights->mlp_up_w;
            delete[] model->cached_weights->mlp_down_w;
            delete model->cached_weights;
        }
        model->cached_weights = model->model->weights();
        return model->cached_weights;
    }

    int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *model,
                                     int64_t *token_ids,
                                     size_t ntoken) {
        return model->model->infer(token_ids, ntoken);
    }
}

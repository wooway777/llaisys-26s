#include "llaisys/models/qwen2.h"

#include "llaisys_tensor.hpp"
#include "../models/qwen2/model.hpp"
#include "../utils.hpp"

#include <memory>
#include <vector>

struct LlaisysQwen2Model {
    std::unique_ptr<llaisys::models::Qwen2Model> model;

    // Python 向这里写入 Tensor 句柄。
    // Tensor 本身仍由 Python Qwen2 对象持有和管理生命周期。
    LlaisysQwen2Weights weights{};
};

namespace {

llaisys::tensor_t unwrapTensor(llaisysTensor_t handle) {
    CHECK_ARGUMENT(handle != nullptr, "Qwen2 weight tensor is null");
    return handle->tensor;
}

std::vector<llaisys::tensor_t> unwrapLayerArray(
    llaisysTensor_t *handles,
    size_t nlayer,
    const char *name) {
    CHECK_ARGUMENT(handles != nullptr, name);

    std::vector<llaisys::tensor_t> result;
    result.reserve(nlayer);

    for (size_t i = 0; i < nlayer; ++i) {
        result.push_back(unwrapTensor(handles[i]));
    }

    return result;
}

llaisys::models::Qwen2Weights unwrapWeights(
    const LlaisysQwen2Weights &weights,
    size_t nlayer) {
    llaisys::models::Qwen2Weights result;

    result.in_embed = unwrapTensor(weights.in_embed);
    result.out_embed = unwrapTensor(weights.out_embed);
    result.out_norm_w = unwrapTensor(weights.out_norm_w);

    const auto attn_norm_w =
        unwrapLayerArray(weights.attn_norm_w, nlayer, "missing attn_norm_w");
    const auto q_w =
        unwrapLayerArray(weights.attn_q_w, nlayer, "missing attn_q_w");
    const auto q_b =
        unwrapLayerArray(weights.attn_q_b, nlayer, "missing attn_q_b");
    const auto k_w =
        unwrapLayerArray(weights.attn_k_w, nlayer, "missing attn_k_w");
    const auto k_b =
        unwrapLayerArray(weights.attn_k_b, nlayer, "missing attn_k_b");
    const auto v_w =
        unwrapLayerArray(weights.attn_v_w, nlayer, "missing attn_v_w");
    const auto v_b =
        unwrapLayerArray(weights.attn_v_b, nlayer, "missing attn_v_b");
    const auto o_w =
        unwrapLayerArray(weights.attn_o_w, nlayer, "missing attn_o_w");
    const auto mlp_norm_w =
        unwrapLayerArray(weights.mlp_norm_w, nlayer, "missing mlp_norm_w");
    const auto gate_w =
        unwrapLayerArray(weights.mlp_gate_w, nlayer, "missing mlp_gate_w");
    const auto up_w =
        unwrapLayerArray(weights.mlp_up_w, nlayer, "missing mlp_up_w");
    const auto down_w =
        unwrapLayerArray(weights.mlp_down_w, nlayer, "missing mlp_down_w");

    result.layers.resize(nlayer);

    for (size_t i = 0; i < nlayer; ++i) {
        result.layers[i] = {
            attn_norm_w[i],
            q_w[i],
            q_b[i],
            k_w[i],
            k_b[i],
            v_w[i],
            v_b[i],
            o_w[i],
            mlp_norm_w[i],
            gate_w[i],
            up_w[i],
            down_w[i],
        };
    }

    return result;
}

} // namespace

__C {

LlaisysQwen2Model *llaisysQwen2ModelCreate(
    const LlaisysQwen2Meta *meta,
    llaisysDeviceType_t device,
    int *device_ids,
    int ndevice) {
    CHECK_ARGUMENT(meta != nullptr, "Qwen2 meta must not be null");
    CHECK_ARGUMENT(ndevice == 1,
                    "Assignment 3 supports one device only");
    CHECK_ARGUMENT(device_ids != nullptr,
                    "Qwen2 device ids must not be null");

    auto *result = new LlaisysQwen2Model;
    result->model = std::make_unique<llaisys::models::Qwen2Model>(
        *meta,
        device,
        device_ids[0]);

    return result;
}

void llaisysQwen2ModelDestroy(LlaisysQwen2Model *model) {
    delete model;
}

void llaisysQwen2ModelReset(LlaisysQwen2Model *model) {
    CHECK_ARGUMENT(model != nullptr, "Qwen2 model must not be null");
    model->model->reset();
}

LlaisysQwen2Weights *llaisysQwen2ModelWeights(
    LlaisysQwen2Model *model) {
    CHECK_ARGUMENT(model != nullptr, "Qwen2 model must not be null");
    return &model->weights;
}

int64_t llaisysQwen2ModelInfer(
    LlaisysQwen2Model *model,
    int64_t *token_ids,
    size_t ntoken) {
    CHECK_ARGUMENT(model != nullptr, "Qwen2 model must not be null");

    model->model->setWeights(
        unwrapWeights(model->weights, model->model->meta().nlayer));

    return model->model->infer(token_ids, ntoken);
}

} // extern "C"
#include "llaisys/models/qwen2.h"

#include "llaisys_tensor.hpp"

#include "../models/qwen2/model.hpp"
#include "../utils/check.hpp"

#include <array>
#include <cstdio>
#include <exception>
#include <memory>
#include <vector>

namespace {

void reportCAPIError(const char *function, const std::exception &error) noexcept {
    std::fprintf(stderr, "[ERROR] %s failed: %s\n", function, error.what());
}

void reportUnknownCAPIError(const char *function) noexcept {
    std::fprintf(stderr, "[ERROR] %s failed with an unknown exception.\n", function);
}

} // namespace

struct LlaisysQwen2Model {
    std::unique_ptr<llaisys::models::Qwen2Model> backend;
    LlaisysQwen2Weights exposed_weights{};
    std::array<std::vector<llaisysTensor_t>, 12> layer_handles;
    std::vector<llaisysTensor_t> owned_handles;

    explicit LlaisysQwen2Model(
        std::unique_ptr<llaisys::models::Qwen2Model> backend_)
        : backend(std::move(backend_)) {

        auto wrap = [this](const llaisys::tensor_t &tensor) {
            auto handle = new LlaisysTensor{tensor};
            owned_handles.push_back(handle);
            return handle;
        };

        auto wrap_layers = [&wrap, this](
                               size_t index,
                               const std::vector<llaisys::tensor_t> &tensors) {
            auto &handles = layer_handles[index];
            handles.reserve(tensors.size());
            for (const auto &tensor : tensors) {
                handles.push_back(wrap(tensor));
            }
            return handles.data();
        };

        auto &weights = backend->weights();
        exposed_weights.in_embed = wrap(weights.in_embed);
        exposed_weights.out_embed = wrap(weights.out_embed);
        exposed_weights.out_norm_w = wrap(weights.out_norm_w);

        exposed_weights.attn_norm_w = wrap_layers(0, weights.attn_norm_w);
        exposed_weights.attn_q_w = wrap_layers(1, weights.attn_q_w);
        exposed_weights.attn_q_b = wrap_layers(2, weights.attn_q_b);
        exposed_weights.attn_k_w = wrap_layers(3, weights.attn_k_w);
        exposed_weights.attn_k_b = wrap_layers(4, weights.attn_k_b);
        exposed_weights.attn_v_w = wrap_layers(5, weights.attn_v_w);
        exposed_weights.attn_v_b = wrap_layers(6, weights.attn_v_b);
        exposed_weights.attn_o_w = wrap_layers(7, weights.attn_o_w);
        exposed_weights.mlp_norm_w = wrap_layers(8, weights.mlp_norm_w);
        exposed_weights.mlp_gate_w = wrap_layers(9, weights.mlp_gate_w);
        exposed_weights.mlp_up_w = wrap_layers(10, weights.mlp_up_w);
        exposed_weights.mlp_down_w = wrap_layers(11, weights.mlp_down_w);
    }

    ~LlaisysQwen2Model() {
        for (auto handle : owned_handles) {
            delete handle;
        }
    }
};

__C {

LlaisysQwen2Model *llaisysQwen2ModelCreate(
    const LlaisysQwen2Meta *meta,
    llaisysDeviceType_t device,
    int *device_ids,
    int ndevice) {
    try {
        CHECK_ARGUMENT(
            meta != nullptr,
            "Qwen2 metadata must not be null.");

        auto backend = std::make_unique<llaisys::models::Qwen2Model>(
            *meta,
            device,
            device_ids,
            ndevice);

        return new LlaisysQwen2Model(std::move(backend));
    } catch (const std::exception &error) {
        reportCAPIError(__func__, error);
        return nullptr;
    } catch (...) {
        reportUnknownCAPIError(__func__);
        return nullptr;
    }
}

void llaisysQwen2ModelDestroy(
    LlaisysQwen2Model *model) {

    delete model;
}

LlaisysQwen2Weights *llaisysQwen2ModelWeights(
    LlaisysQwen2Model *model) {
    try {
        CHECK_ARGUMENT(model != nullptr, "Qwen2 model must not be null.");
        return &model->exposed_weights;
    } catch (const std::exception &error) {
        reportCAPIError(__func__, error);
        return nullptr;
    } catch (...) {
        reportUnknownCAPIError(__func__);
        return nullptr;
    }
}

int64_t llaisysQwen2ModelInfer(
    LlaisysQwen2Model *model,
    int64_t *token_ids,
    size_t ntoken) {
    try {
        CHECK_ARGUMENT(model != nullptr, "Qwen2 model must not be null.");
        return model->backend->infer(token_ids, ntoken);
    } catch (const std::exception &error) {
        reportCAPIError(__func__, error);
        return -1;
    } catch (...) {
        reportUnknownCAPIError(__func__);
        return -1;
    }
}

} // extern "C"

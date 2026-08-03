#include "llaisys/models/qwen2.h"

#include "../models/qwen2/model.hpp"

#include <exception>
#include <iostream>
#include <memory>

// 对外暴露的模型是不透明指针，真正实现保存在 impl 中。
struct LlaisysQwen2Model {
    std::unique_ptr<llaisys::models::Qwen2Model> impl;
};

__C {

LlaisysQwen2Model *llaisysQwen2ModelCreate(
    const LlaisysQwen2Meta *meta,
    llaisysDeviceType_t device,
    int *device_ids,
    int ndevice) {

    // C 接口不向外抛出异常，参数错误通过 nullptr 表示。
    if (meta == nullptr) {
        std::cerr << "[ERROR] Model metadata must not be null."
                  << std::endl;
        return nullptr;
    }

    if (ndevice != 1) {
        std::cerr << "[ERROR] Qwen2 currently supports exactly one device."
                  << std::endl;
        return nullptr;
    }

    if (device_ids == nullptr) {
        std::cerr << "[ERROR] Device IDs must not be null."
                  << std::endl;
        return nullptr;
    }

    try {
        auto model = std::make_unique<LlaisysQwen2Model>();

        model->impl = std::make_unique<llaisys::models::Qwen2Model>(
            *meta,
            device,
            device_ids[0]);

        return model.release();
    } catch (const std::exception &error) {
        std::cerr << "[ERROR] Failed to create Qwen2 model: "
                  << error.what() << std::endl;
        return nullptr;
    } catch (...) {
        std::cerr << "[ERROR] Failed to create Qwen2 model: unknown error."
                  << std::endl;
        return nullptr;
    }
}

void llaisysQwen2ModelDestroy(LlaisysQwen2Model *model) {
    // delete nullptr 是安全的。
    delete model;
}

LlaisysQwen2Weights *llaisysQwen2ModelWeights(
    LlaisysQwen2Model *model) {

    if (model == nullptr || model->impl == nullptr) {
        std::cerr << "[ERROR] Qwen2 model must not be null."
                  << std::endl;
        return nullptr;
    }

    return model->impl->weights();
}

int64_t llaisysQwen2ModelInfer(
    LlaisysQwen2Model *model,
    int64_t *token_ids,
    size_t ntoken) {

    if (model == nullptr || model->impl == nullptr) {
        std::cerr << "[ERROR] Qwen2 model must not be null."
                  << std::endl;
        return -1;
    }

    if (token_ids == nullptr || ntoken == 0) {
        std::cerr << "[ERROR] Token IDs must not be empty."
                  << std::endl;
        return -1;
    }

    try {
        return model->impl->infer(token_ids, ntoken);
    } catch (const std::exception &error) {
        std::cerr << "[ERROR] Qwen2 inference failed: "
                  << error.what() << std::endl;
        return -1;
    } catch (...) {
        std::cerr << "[ERROR] Qwen2 inference failed: unknown error."
                  << std::endl;
        return -1;
    }
}

} // __C

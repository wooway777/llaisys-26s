#include "llaisys/models/qwen2.h"

#include "../models/qwen2/qwen2.hpp"

#include <memory>

struct LlaisysQwen2Model {
    std::unique_ptr<llaisys::models::Qwen2> model;
};

__C {
    struct LlaisysQwen2Model *llaisysQwen2ModelCreate(
        const LlaisysQwen2Meta *meta,
        llaisysDeviceType_t device,
        int *device_ids,
        int ndevice) {
        if (meta == nullptr || ndevice != 1) {
            return nullptr;
        }
        const int device_id = device_ids == nullptr ? 0 : device_ids[0];
        try {
            return new LlaisysQwen2Model{
                std::make_unique<llaisys::models::Qwen2>(
                    *meta, device, device_id)};
        } catch (...) {
            return nullptr;
        }
    }

    void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *model) {
        delete model;
    }

    struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(
        struct LlaisysQwen2Model *) {
        return nullptr;
    }

    int llaisysQwen2ModelLoadWeight(struct LlaisysQwen2Model *model,
                                   const char *name,
                                   const void *data,
                                   size_t nbytes) {
        if (model == nullptr || name == nullptr || data == nullptr) {
            return 0;
        }
        try {
            model->model->loadWeight(name, data, nbytes);
            return 1;
        } catch (...) {
            return 0;
        }
    }

    size_t llaisysQwen2ModelLoadedWeightCount(
        struct LlaisysQwen2Model *model) {
        return model == nullptr ? 0 : model->model->loadedWeightCount();
    }

    size_t llaisysQwen2ModelExpectedWeightCount(
        struct LlaisysQwen2Model *model) {
        return model == nullptr ? 0 : model->model->expectedWeightCount();
    }

    void llaisysQwen2ModelReset(struct LlaisysQwen2Model *model) {
        if (model != nullptr) {
            model->model->reset();
        }
    }

    int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *model,
                                  int64_t *token_ids,
                                  size_t ntoken) {
        if (model == nullptr) {
            return -1;
        }
        try {
            return model->model->infer(token_ids, ntoken);
        } catch (...) {
            return -1;
        }
    }
}

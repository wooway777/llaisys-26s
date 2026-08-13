#include "llaisys/models/qwen2.h"

#include "../../models/qwen2/qwen2.hpp"

__C {

struct LlaisysQwen2Model {
    llaisys::models::Qwen2Model *impl;
};

struct LlaisysQwen2Model *llaisysQwen2ModelCreate(const LlaisysQwen2Meta *meta,
                                                  llaisysDeviceType_t device,
                                                  int *device_ids,
                                                  int ndevice) {
    int device_id = (device_ids != nullptr && ndevice > 0) ? device_ids[0] : 0;
    return new LlaisysQwen2Model{new llaisys::models::Qwen2Model(*meta, device, device_id)};
}

void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *model) {
    if (model == nullptr) {
        return;
    }
    delete model->impl;
    delete model;
}

struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(struct LlaisysQwen2Model *model) {
    return model->impl->weights();
}

int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *model, int64_t *token_ids, size_t ntoken) {
    return model->impl->infer(token_ids, ntoken);
}

void llaisysQwen2ModelReset(struct LlaisysQwen2Model *model) {
    model->impl->reset();
}

} // __C

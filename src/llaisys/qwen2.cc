#include "llaisys/models/qwen2.h"

#include "../models/qwen2/model.hpp"

__C {

LlaisysQwen2Model *llaisysQwen2ModelCreate(
    const LlaisysQwen2Meta *meta,
    llaisysDeviceType_t device,
    int *device_ids,
    int ndevice) {

    return llaisys::models::create(
        meta,
        device,
        device_ids,
        ndevice);
}

void llaisysQwen2ModelDestroy(
    LlaisysQwen2Model *model) {

    llaisys::models::destroy(model);
}

void llaisysQwen2ModelReset(
    LlaisysQwen2Model *model) {

    llaisys::models::reset(model);
}

LlaisysQwen2Weights *llaisysQwen2ModelWeights(
    LlaisysQwen2Model *model) {

    return llaisys::models::get_weights(model);
}

int64_t llaisysQwen2ModelInfer(
    LlaisysQwen2Model *model,
    int64_t *token_ids,
    size_t ntoken) {

    return llaisys::models::infer(
        model,
        token_ids,
        ntoken);
}

} 

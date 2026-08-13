#include "llaisys/models/qwen2.h"

#include "../core/llaisys_core.hpp"
#include "../models/qwen2/qwen2.hpp"
#include "../ops/argmax/op.hpp"
#include "llaisys_tensor.hpp"

__C {
    struct LlaisysQwen2Model {
        llaisys::models::Qwen2Model model;
    };

    struct LlaisysQwen2Model *llaisysQwen2ModelCreate(
        const struct LlaisysQwen2Meta *meta,
        llaisysDeviceType_t device,
        int device_id) {
        size_t dh = meta->dh ? meta->dh : meta->hs / meta->nh;
        auto *m = new LlaisysQwen2Model{llaisys::models::Qwen2Model(
            meta->dtype, meta->nlayer, meta->hs, meta->nh, meta->nkvh, dh,
            meta->di, meta->maxseq, meta->voc, meta->epsilon, meta->theta,
            meta->end_token, device, device_id)};
        return m;
    }

    void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *model) {
        delete model;
    }

    void llaisysQwen2ModelLoadWeight(struct LlaisysQwen2Model *model,
                                     const char *name,
                                     llaisysTensor_t weight) {
        model->model.loadWeight(std::string(name), weight->tensor);
    }

    void llaisysQwen2ModelReset(struct LlaisysQwen2Model *model) {
        model->model.reset();
    }

    int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *model,
                                   const int64_t *token_ids,
                                   size_t ntoken) {
        llaisys::tensor_t logits = model->model.forward(token_ids, ntoken);

        // argmax over the last position's logits -> next token
        auto max_idx = llaisys::Tensor::create({1}, LLAISYS_DTYPE_I64,
                                               logits->deviceType(), logits->deviceId());
        auto max_val = llaisys::Tensor::create({1}, logits->dtype(),
                                               logits->deviceType(), logits->deviceId());
        llaisys::ops::argmax(max_idx, max_val, logits);
        int64_t next = 0;
        if (logits->deviceType() == LLAISYS_DEVICE_CPU) {
            next = *reinterpret_cast<const int64_t *>(max_idx->data());
        } else {
            // max_idx lives in device memory; copy the single index back to the
            // host before reading it (mirrors the runtime memcpy used elsewhere).
            llaisys::core::context().setDevice(logits->deviceType(), logits->deviceId());
            llaisys::core::context().runtime().api()->memcpy_sync(
                &next, max_idx->data(), sizeof(int64_t), LLAISYS_MEMCPY_D2H);
        }
        return next;
    }

    llaisysTensor_t llaisysQwen2ModelForward(struct LlaisysQwen2Model *model,
                                             const int64_t *token_ids,
                                             size_t ntoken) {
        llaisys::tensor_t logits = model->model.forward(token_ids, ntoken);
        return new LlaisysTensor{logits};
    }
}

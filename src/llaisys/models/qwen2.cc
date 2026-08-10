// ============ C API 桥接层：Qwen2 模型 ============
// 把 include/llaisys/models/qwen2.h 中的 __export 声明解包成 C++ 调用。
// 不透明指针 LlaisysQwen2Model* 指向 llaisys::model::Qwen2。
#include "llaisys/models/qwen2.h"

#include "../../models/qwen2/qwen2.hpp"

__C {
    struct LlaisysQwen2Model {
        llaisys::model::Qwen2 model;
        explicit LlaisysQwen2Model(const LlaisysQwen2Meta &meta, llaisysDeviceType_t device, int device_id)
            : model(meta, device, device_id) {}
    };

    struct LlaisysQwen2Model *llaisysQwen2ModelCreate(const LlaisysQwen2Meta *meta, llaisysDeviceType_t device, int *device_ids, int ndevice) {
        const int device_id = (device_ids != nullptr && ndevice > 0) ? device_ids[0] : 0;
        return new LlaisysQwen2Model(*meta, device, device_id);
    }

    void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *model) {
        delete model;
    }

    void llaisysQwen2ModelLoadWeight(struct LlaisysQwen2Model *model, const char *name, const void *data) {
        model->model.loadWeight(name, data);
    }

    void llaisysQwen2ModelReset(struct LlaisysQwen2Model *model) {
        model->model.reset();
    }

    int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *model, int64_t *token_ids, size_t ntoken) {
        return model->model.infer(token_ids, ntoken);
    }

    int64_t llaisysQwen2ModelStep(struct LlaisysQwen2Model *model, int64_t token_id) {
        return model->model.step(token_id);
    }
}

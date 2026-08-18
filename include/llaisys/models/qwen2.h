#ifndef LLAISYS_MODELS_QWEN2_H
#define LLAISYS_MODELS_QWEN2_H

#include "../tensor.h"

// === Qwen2 模型 C API ===
// 用法：
//   1. llaisysQwen2ModelCreate：按超参建模型（含全部权重张量与 KV cache 占位）
//   2. llaisysQwen2ModelLoadWeight：逐个加载 safetensors 中的权重（按键名）
//   3. llaisysQwen2ModelReset：清空 KV cache，开始新一段对话
//   4. llaisysQwen2ModelInfer：prefill，输入整段 prompt，返回下一个 token
//   5. llaisysQwen2ModelStep：decode，输入上一个 token，返回下一个 token
//   6. llaisysQwen2ModelDestroy：释放模型
__C {
    // === Qwen2 模型超参 ===
    // 对应 HuggingFace config.json 中的关键字段
    // nlayer: 层数 | hs: hidden_size | nh: num_attention_heads
    // nkvh: num_key_value_heads | dh: head_dim | di: intermediate_size
    // voc: vocab_size | maxseq: KV cache 长度（调用方按需传入，不必等于 max_position_embeddings）
    // epsilon: rms_norm_eps | theta: rope_theta | end_token: eos_token_id
    struct LlaisysQwen2Meta {
        llaisysDataType_t dtype;
        size_t nlayer, hs, nh, nkvh, dh, di, maxseq, voc;
        float epsilon, theta;
        int64_t end_token;
    };



    struct LlaisysQwen2Model;

    __export struct LlaisysQwen2Model *llaisysQwen2ModelCreate(const LlaisysQwen2Meta *meta, llaisysDeviceType_t device, int *device_ids, int ndevice);

    __export void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *model);

    // 按 safetensors 键名加载权重（如 "model.layers.0.self_attn.q_proj.weight"）
    __export void llaisysQwen2ModelLoadWeight(struct LlaisysQwen2Model *model, const char *name, const void *data);

    // 清空 KV cache，准备新对话
    __export void llaisysQwen2ModelReset(struct LlaisysQwen2Model *model);

    // prefill：一次性处理 ntoken 个 token，返回采样出的下一个 token
    __export int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *model, int64_t *token_ids, size_t ntoken);

    // decode：输入上一个 token，返回下一个 token
    __export int64_t llaisysQwen2ModelStep(struct LlaisysQwen2Model *model, int64_t token_id);
}
#endif // LLAISYS_MODELS_QWEN2_H

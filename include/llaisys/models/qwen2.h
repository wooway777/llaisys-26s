#ifndef LLAISYS_MODELS_QWEN2_H
#define LLAISYS_MODELS_QWEN2_H

#include "../tensor.h"

__C {
    // Hyper-parameters of a Qwen2-style decoder model (DeepSeek-R1-Distill-Qwen).
    //   dh (head_dim) is taken as hs / nh when zero.
    struct LlaisysQwen2Meta {
        llaisysDataType_t dtype;   // weight / activation dtype (BF16 for this model)
        size_t nlayer;             // num_hidden_layers
        size_t hs;                 // hidden_size
        size_t nh;                 // num_attention_heads
        size_t nkvh;               // num_key_value_heads (GQA)
        size_t dh;                 // head_dim
        size_t di;                 // intermediate_size
        size_t maxseq;             // max sequence length (KV cache capacity)
        size_t voc;                // vocab_size
        float epsilon;             // rms_norm_eps
        float theta;               // rope_theta
        int64_t end_token;         // eos token id
    };

    struct LlaisysQwen2Model;

    // Create a model with empty weight slots and allocated KV cache.
    __export struct LlaisysQwen2Model *llaisysQwen2ModelCreate(
        const struct LlaisysQwen2Meta *meta,
        llaisysDeviceType_t device,
        int device_id);

    __export void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *model);

    // Bind a weight tensor (created on the model's device by the frontend) to
    // the model slot identified by its safetensors name, e.g.
    //   "model.embed_tokens.weight", "lm_head.weight", "model.norm.weight",
    //   "model.layers.{i}.input_layernorm.weight",
    //   "model.layers.{i}.self_attn.{q,k,v,o}_proj.{weight,bias}",
    //   "model.layers.{i}.post_attention_layernorm.weight",
    //   "model.layers.{i}.mlp.{gate,up,down}_proj.weight".
    // The model keeps a shared reference to the tensor.
    __export void llaisysQwen2ModelLoadWeight(struct LlaisysQwen2Model *model,
                                              const char *name,
                                              llaisysTensor_t weight);

    // Reset the KV cache (start a new generation).
    __export void llaisysQwen2ModelReset(struct LlaisysQwen2Model *model);

    // Run a forward pass over `ntoken` tokens (prefill or single-step decode),
    // appending to the KV cache. Returns the argmax next token of the last
    // position's logits (greedy decoding).
    __export int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *model,
                                            const int64_t *token_ids,
                                            size_t ntoken);

    // Like Infer, but returns the full logits [voc] tensor of the last position
    // (owned by the caller) so the frontend can run custom sampling.
    __export llaisysTensor_t llaisysQwen2ModelForward(struct LlaisysQwen2Model *model,
                                                     const int64_t *token_ids,
                                                     size_t ntoken);
}

#endif // LLAISYS_MODELS_QWEN2_H

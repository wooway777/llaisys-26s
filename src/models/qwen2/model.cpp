  #include "model.hpp"
 
  #include "../../ops/add/op.hpp"
  #include "../../ops/argmax/op.hpp"
  #include "../../ops/embedding/op.hpp"
  #include "../../ops/linear/op.hpp"
  #include "../../ops/rms_norm/op.hpp"
  #include "../../ops/rope/op.hpp"
  #include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

  #include <cmath>
  #include <cstring>
  #include <vector>
 
  namespace llaisys::models {
 
  Qwen2Model::Qwen2Model(
      const LlaisysQwen2Meta &meta,
      llaisysDeviceType_t device,
      int device_id)
      : _meta(meta), _device(device), _device_id(device_id) {
      CHECK_ARGUMENT(device == LLAISYS_DEVICE_CPU ||
                         device == LLAISYS_DEVICE_NVIDIA ||
                         device == LLAISYS_DEVICE_ILUVATAR,
                     "unsupported Qwen2 device");
      CHECK_ARGUMENT(meta.nh % meta.nkvh == 0,
                     "number of attention heads must divide KV heads");
      CHECK_ARGUMENT(meta.dh * meta.nh == meta.hs,
                     "hidden size must equal nhead * head_dim");
      CHECK_ARGUMENT(meta.maxseq > 0, "max sequence length must be positive");
 
      _key_cache.reserve(meta.nlayer);
      _value_cache.reserve(meta.nlayer);
 
      for (size_t layer = 0; layer < meta.nlayer; ++layer) {
          _key_cache.push_back(createTensor({_meta.maxseq, _meta.nkvh, _meta.dh}));
          _value_cache.push_back(createTensor({_meta.maxseq, _meta.nkvh, _meta.dh}));
      }
  }
 
  tensor_t Qwen2Model::createTensor(const std::vector<size_t> &shape) const {
      return Tensor::create(shape, _meta.dtype, _device, _device_id);
  }

  void Qwen2Model::setWeights(Qwen2Weights weights) {
      _weights = std::move(weights);
      validateWeights();
  }

  void Qwen2Model::validateWeights() const {
    CHECK_ARGUMENT(_weights.in_embed != nullptr,
                    "missing model.embed_tokens.weight");
    CHECK_ARGUMENT(_weights.out_embed != nullptr,
                    "missing lm_head.weight");
    CHECK_ARGUMENT(_weights.out_norm_w != nullptr,
                    "missing model.norm.weight");
    CHECK_ARGUMENT(_weights.layers.size() == _meta.nlayer,
                    "layer weight count mismatch");
 
    for (const auto &layer : _weights.layers) {
        CHECK_ARGUMENT(layer.attn_norm_w != nullptr &&
                            layer.q_w != nullptr &&
                            layer.q_b != nullptr &&
                            layer.k_w != nullptr &&
                            layer.k_b != nullptr &&
                            layer.v_w != nullptr &&
                            layer.v_b != nullptr &&
                            layer.o_w != nullptr &&
                            layer.mlp_norm_w != nullptr &&
                            layer.gate_w != nullptr &&
                            layer.up_w != nullptr &&
                            layer.down_w != nullptr,
                         "one or more layer weights are missing");
      }
  }
 
  void Qwen2Model::reset() {
      // 后续写入会覆盖旧数据，因此无需清零整个 Cache。
      _position = 0;
  }

  void Qwen2Model::appendToCache(
    tensor_t cache,
    tensor_t values,
    size_t start_pos
  ) const {
    CHECK_ARGUMENT(values->isContiguous() && cache->isContiguous(), "KV Cache tensors must be contiguous");

    const size_t bytes = values->numel() * values->elementSize();
    const size_t cache_offset = start_pos * _meta.nkvh * _meta.dh * cache->elementSize();

    core::context().setDevice(cache->deviceType(), cache->deviceId());
    core::context().runtime().api()->memcpy_sync(
        cache->data() + cache_offset,
        values->data(),
        bytes,
        cache->deviceType() == LLAISYS_DEVICE_CPU ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_D2D);
  }

  int64_t Qwen2Model::infer(
    const int64_t *token_ids,
    size_t ntoken
  ) {
    CHECK_ARGUMENT(token_ids != nullptr, "token ids must not be null");
    CHECK_ARGUMENT(ntoken > 0, "at least one token is required");
    CHECK_ARGUMENT(_position + ntoken <= _meta.maxseq, "KV Cache capacity exceeded");

    validateWeights();

    // token_ids: [seq]
    auto tokens = Tensor::create({ntoken}, LLAISYS_DTYPE_I64, _device, _device_id);
    tokens->load(token_ids);

    // RoPE 的 position id：prefill 时是一整段，decode 时通常仅一个位置
    std::vector<int64_t> positions(ntoken);
    for (size_t i = 0; i < ntoken; i++)
      positions[i] = static_cast<int64_t>(_position + i);
    
    auto pos_ids = Tensor::create({ntoken}, LLAISYS_DTYPE_I64, _device, _device_id);
    pos_ids->load(positions.data());

    // [seq] * [vocab, hidden] -> [seq, hidden]
    auto hidden = createTensor({ntoken, _meta.hs});
    ops::embedding(hidden, tokens, _weights.in_embed);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(_meta.dh));

    for (size_t layer_id = 0; layer_id < _meta.nlayer; layer_id++) {
      const auto &w = _weights.layers[layer_id];

      // Self Attention
      auto normed = createTensor({ntoken, _meta.hs});
      ops::rms_norm(normed, hidden, w.attn_norm_w, _meta.epsilon);

      auto q_flat = createTensor({ntoken, _meta.hs});
      auto k_flat = createTensor({ntoken, _meta.nkvh * _meta.dh});
      auto v_flat = createTensor({ntoken, _meta.nkvh * _meta.dh});

      ops::linear(q_flat, normed, w.q_w, w.q_b);
      ops::linear(k_flat, normed, w.k_w, w.k_b);
      ops::linear(v_flat, normed, w.v_w, w.v_b);

      auto q = q_flat->view({ntoken, _meta.nh, _meta.dh});
      auto k = k_flat->view({ntoken, _meta.nkvh, _meta.dh});
      auto v = v_flat->view({ntoken, _meta.nkvh, _meta.dh});

      ops::rope(q, q, pos_ids, _meta.theta);
      ops::rope(k, k, pos_ids, _meta.theta);

      appendToCache(_key_cache[layer_id], k, _position);
      appendToCache(_value_cache[layer_id], v, _position);

      const size_t total_kv_len = _position + ntoken;
      auto keys = _key_cache[layer_id]->slice(0, 0, total_kv_len);
      auto values = _value_cache[layer_id]->slice(0, 0, total_kv_len);

      auto attention = createTensor({ntoken, _meta.nh, _meta.dh});
      ops::self_attention(attention, q, keys, values, attn_scale);

      auto attention_flat = attention->view({ntoken, _meta.hs});
      auto attention_out = createTensor({ntoken, _meta.hs});
      ops::linear(attention_out, attention_flat, w.o_w, nullptr);

      auto after_attention = createTensor({ntoken, _meta.hs});
      ops::add(after_attention, hidden, attention_out);  // residual
      hidden = after_attention;

      auto mlp_normed = createTensor({ntoken, _meta.hs});
      ops::rms_norm(mlp_normed, hidden, w.mlp_norm_w, _meta.epsilon);

      auto gate = createTensor({ntoken, _meta.di});
      auto up = createTensor({ntoken, _meta.di});
      ops::linear(gate, mlp_normed, w.gate_w, nullptr);
      ops::linear(up, mlp_normed, w.up_w, nullptr);

      ops::swiglu(gate, gate, up);

      auto mlp_out = createTensor({ntoken, _meta.hs});
      ops::linear(mlp_out, gate, w.down_w, nullptr);

      auto after_mlp = createTensor({ntoken, _meta.hs});
      ops::add(after_mlp, hidden, mlp_out);
      hidden = after_mlp;
    }

    // 只需要最后一个位置的logits
    auto final_normed = createTensor({ntoken, _meta.hs});
    ops::rms_norm(final_normed, hidden, _weights.out_norm_w, _meta.epsilon);

    auto last_hidden = final_normed->slice(0, ntoken - 1, ntoken);
    auto logits = createTensor({1, _meta.voc});
    ops::linear(logits, last_hidden, _weights.out_embed, nullptr);

    auto logits_1d = logits->view({_meta.voc});
    auto max_idx = Tensor::create({1}, LLAISYS_DTYPE_I64, _device, _device_id);
    auto max_val = createTensor({1});
    ops::argmax(max_idx, max_val, logits_1d);
    int64_t next_token = 0;
    core::context().setDevice(max_idx->deviceType(), max_idx->deviceId());
    core::context().runtime().api()->memcpy_sync(
        &next_token,
        max_idx->data(),
        sizeof(next_token),
        max_idx->deviceType() == LLAISYS_DEVICE_CPU ? LLAISYS_MEMCPY_H2H : LLAISYS_MEMCPY_D2H);
    
    _position += ntoken;
    return next_token;
  }
} // namespace llaisys::models

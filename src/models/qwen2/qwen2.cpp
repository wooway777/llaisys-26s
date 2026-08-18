// ============ Qwen2 模型实现 ============
// 前向流程（与 transformers 的 Qwen2ForCausalLM 对齐）：
//   tokens → embedding → [nlayer 层 Transformer] → rms_norm → lm_head → logits
//   每层：attn(rms → q/k/v 投影 → rope → 写 KV cache → self_attention → o 投影 → 残差)
//         + mlp(rms → gate/up 投影 → swiglu → down 投影 → 残差)
//
// 依赖作业 #2 的算子（add/argmax/embedding/linear/rms_norm/rope/self_attention/swiglu），
// 代码本身不含任何数值逻辑，只负责"排布张量 + 调用算子"。
#include "qwen2.hpp"

#include "../../utils.hpp"

#include "../../ops/add/op.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace llaisys::model {

Qwen2::Qwen2(const LlaisysQwen2Meta &meta, llaisysDeviceType_t device, int device_id)
    : _meta(meta), _device(device), _device_id(device_id) {
    const auto &m = _meta;
    const auto dt = m.dtype;

    _in_embed = createTensor({m.voc, m.hs}, dt);
    _out_embed = nullptr;  // tied 模型共享 _in_embed；加载到 lm_head.weight 时才独立
    _out_norm_w = createTensor({m.hs}, dt); //LayerNorm 的 weight（γ 缩放参数）。逐元素相乘：y_i = x_i * gamma_i。

    _attn_norm_w.resize(m.nlayer);
    _attn_q_w.resize(m.nlayer);
    _attn_k_w.resize(m.nlayer);
    _attn_v_w.resize(m.nlayer);
    _attn_o_w.resize(m.nlayer);
    _attn_q_b.resize(m.nlayer);
    _attn_k_b.resize(m.nlayer);
    _attn_v_b.resize(m.nlayer);
    _mlp_norm_w.resize(m.nlayer);
    _mlp_gate_w.resize(m.nlayer);
    _mlp_up_w.resize(m.nlayer);
    _mlp_down_w.resize(m.nlayer);

    for (size_t l = 0; l < m.nlayer; l++) {
        _attn_norm_w[l] = createTensor({m.hs}, dt);
        _attn_q_w[l] = createTensor({m.nh * m.dh, m.hs}, dt);
        _attn_k_w[l] = createTensor({m.nkvh * m.dh, m.hs}, dt);
        _attn_v_w[l] = createTensor({m.nkvh * m.dh, m.hs}, dt);
        _attn_o_w[l] = createTensor({m.hs, m.nh * m.dh}, dt);
        _attn_q_b[l] = createTensor({m.nh * m.dh}, dt);
        _attn_k_b[l] = createTensor({m.nkvh * m.dh}, dt);
        _attn_v_b[l] = createTensor({m.nkvh * m.dh}, dt);
        _mlp_norm_w[l] = createTensor({m.hs}, dt);
        _mlp_gate_w[l] = createTensor({m.di, m.hs}, dt);
        _mlp_up_w[l] = createTensor({m.di, m.hs}, dt);
        _mlp_down_w[l] = createTensor({m.hs, m.di}, dt);

        // KV cache：形状 [cache_len, nkvh, dh]。m.maxseq 由调用方（Python 侧）按
        // "prompt 长度 + max_new_tokens + 余量" 传入，而不是写死 max_position_embeddings。
        _k_cache.push_back(createTensor({m.maxseq, m.nkvh, m.dh}, dt));
        _v_cache.push_back(createTensor({m.maxseq, m.nkvh, m.dh}, dt));
    }

    // 预分配激活缓冲区（一次性申请显存，全模型推理复用）
    _buf_tokens = createTensor({m.maxseq}, LLAISYS_DTYPE_I64);
    _buf_pos_t = createTensor({m.maxseq}, LLAISYS_DTYPE_I64);
    _buf_hidden = createTensor({m.maxseq, m.hs}, dt);
    _buf_residual = createTensor({m.maxseq, m.hs}, dt);
    _buf_h = createTensor({m.maxseq, m.hs}, dt);
    _buf_q = createTensor({m.maxseq, m.nh * m.dh}, dt);
    _buf_k = createTensor({m.maxseq, m.nkvh * m.dh}, dt);
    _buf_v = createTensor({m.maxseq, m.nkvh * m.dh}, dt);
    _buf_attn3 = createTensor({m.maxseq, m.nh, m.dh}, dt);
    _buf_o = createTensor({m.maxseq, m.hs}, dt);
    _buf_gate = createTensor({m.maxseq, m.di}, dt);
    _buf_up = createTensor({m.maxseq, m.di}, dt);
    _buf_fused = createTensor({m.maxseq, m.di}, dt);
    _buf_down = createTensor({m.maxseq, m.hs}, dt);
    _buf_last_logits = createTensor({m.maxseq, m.voc}, dt);

    _buf_max_idx = createTensor({1}, LLAISYS_DTYPE_I64);
    _buf_max_val = createTensor({1}, dt);
    _buf_idx_host = Tensor::create({1}, LLAISYS_DTYPE_I64, LLAISYS_DEVICE_CPU, 0);
}

void Qwen2::loadWeight(const std::string &name, const void *data) {
    if (name == "model.embed_tokens.weight") {
        _in_embed->load(data);
        return;
    }
    if (name == "lm_head.weight") {
        if (!_out_embed) {
            _out_embed = createTensor({_meta.voc, _meta.hs}, _meta.dtype);
        }
        _out_embed->load(data);
        return;
    }
    if (name == "model.norm.weight") {
        _out_norm_w->load(data);
        return;
    }

    // 形如 "model.layers.{l}.{rest}" 的键：解析层号 + 子键
    size_t l = 0;
    char rest[256] = {0};
    if (std::sscanf(name.c_str(), "model.layers.%zu.%255s", &l, rest) == 2 && l < _meta.nlayer) {//%zu 对应 size_t 类型
        const std::string key(rest);
        if (key == "input_layernorm.weight") {
            _attn_norm_w[l]->load(data);
            return;
        }
        if (key == "self_attn.q_proj.weight") {
            _attn_q_w[l]->load(data);
            return;
        }
        if (key == "self_attn.k_proj.weight") {
            _attn_k_w[l]->load(data);
            return;
        }
        if (key == "self_attn.v_proj.weight") {
            _attn_v_w[l]->load(data);
            return;
        }
        if (key == "self_attn.q_proj.bias") {
            _attn_q_b[l]->load(data);
            return;
        }
        if (key == "self_attn.k_proj.bias") {
            _attn_k_b[l]->load(data);
            return;
        }
        if (key == "self_attn.v_proj.bias") {
            _attn_v_b[l]->load(data);
            return;
        }
        if (key == "self_attn.o_proj.weight") {
            _attn_o_w[l]->load(data);
            return;
        }
        if (key == "post_attention_layernorm.weight") {
            _mlp_norm_w[l]->load(data);
            return;
        }
        if (key == "mlp.gate_proj.weight") {
            _mlp_gate_w[l]->load(data);
            return;
        }
        if (key == "mlp.up_proj.weight") {
            _mlp_up_w[l]->load(data);
            return;
        }
        if (key == "mlp.down_proj.weight") {
            _mlp_down_w[l]->load(data);
            return;
        }
    }

    throw std::runtime_error("Qwen2: unknown weight name: " + name);
}

void Qwen2::reset() {
    _cur_len = 0;
}

int64_t Qwen2::infer(const int64_t *token_ids, size_t ntoken) {
    forward(token_ids, ntoken);
    return argmaxLogits(_last_logits);
}

int64_t Qwen2::step(int64_t token_id) {
    forward(&token_id, 1);
    return argmaxLogits(_last_logits);
}

// ============ 一次完整前向 ============
void Qwen2::forward(const int64_t *token_ids, size_t ntoken) {
    const auto &m = _meta;
    const size_t hs = m.hs, nh = m.nh, nkvh = m.nkvh, dh = m.dh;
    const float theta = static_cast<float>(m.theta);
    const float eps = static_cast<float>(m.epsilon);
    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

    // tokens 与全局位置（decode 时位置是 _cur_len，不是 0）
    auto tokens = _buf_tokens->slice(0, 0, ntoken);
    tokens->load(token_ids);

    std::vector<int64_t> pos(ntoken);
    for (size_t i = 0; i < ntoken; i++) {
        pos[i] = static_cast<int64_t>(_cur_len + i);
    }
    auto pos_t = _buf_pos_t->slice(0, 0, ntoken);
    pos_t->load(pos.data());

    // embedding
    auto hidden = _buf_hidden->slice(0, 0, ntoken);
    ops::embedding(hidden, tokens, _in_embed);

    auto residual = _buf_residual->slice(0, 0, ntoken);
    auto h = _buf_h->slice(0, 0, ntoken);

    auto q = _buf_q->slice(0, 0, ntoken);
    auto k = _buf_k->slice(0, 0, ntoken);
    auto v = _buf_v->slice(0, 0, ntoken);
    auto attn3 = _buf_attn3->slice(0, 0, ntoken);
    auto o = _buf_o->slice(0, 0, ntoken);

    auto gate = _buf_gate->slice(0, 0, ntoken);
    auto up = _buf_up->slice(0, 0, ntoken);
    auto fused = _buf_fused->slice(0, 0, ntoken);
    auto down = _buf_down->slice(0, 0, ntoken);

    for (size_t l = 0; l < m.nlayer; l++) {
        // ---- 注意力子块 ----
        // residual <- hidden：GPU 模式下两者都在显存，必须按 D2D 拷贝。
        //   load 的语义是 Host→Self，会把 hidden->data() 当 Host 指针读 → SIGSEGV，
        //   所以这里用 copyFrom，由双方设备类型自动选方向。
        residual->copyFrom(*hidden);
        ops::rms_norm(h, hidden, _attn_norm_w[l], eps);

        ops::linear(q, h, _attn_q_w[l], _attn_q_b[l]);
        ops::linear(k, h, _attn_k_w[l], _attn_k_b[l]);
        ops::linear(v, h, _attn_v_w[l], _attn_v_b[l]);

        auto q3 = q->view({ntoken, nh, dh});
        auto k3 = k->view({ntoken, nkvh, dh});
        auto v3 = v->view({ntoken, nkvh, dh});
        ops::rope(q3, q3, pos_t, theta);
        ops::rope(k3, k3, pos_t, theta);

        // 写 KV cache（slice 出的视图 offset 正确，copyFrom 即写入对应位置）
        //   k3/v3 与 cache 同在 GPU → copyFrom 走 D2D。
        _k_cache[l]->slice(0, _cur_len, _cur_len + ntoken)->copyFrom(*k3);
        _v_cache[l]->slice(0, _cur_len, _cur_len + ntoken)->copyFrom(*v3);

        auto k_cached = _k_cache[l]->slice(0, 0, _cur_len + ntoken);
        auto v_cached = _v_cache[l]->slice(0, 0, _cur_len + ntoken);

        ops::self_attention(attn3, q3, k_cached, v_cached, scale);

        ops::linear(o, attn3->view({ntoken, hs}), _attn_o_w[l], nullptr);
        ops::add(hidden, residual, o);

        // ---- MLP 子块 ----
        residual->copyFrom(*hidden);
        ops::rms_norm(h, hidden, _mlp_norm_w[l], eps);

        ops::linear(gate, h, _mlp_gate_w[l], nullptr);
        ops::linear(up, h, _mlp_up_w[l], nullptr);
        ops::swiglu(fused, gate, up);
        ops::linear(down, fused, _mlp_down_w[l], nullptr);
        ops::add(hidden, residual, down);
    }

    _cur_len += ntoken;

    // 输出归一化 + lm_head（tied 模型复用嵌入表）
    ops::rms_norm(h, hidden, _out_norm_w, eps);
    const tensor_t &lm_w = _out_embed ? _out_embed : _in_embed;
    _last_logits = _buf_last_logits->slice(0, 0, ntoken);
    ops::linear(_last_logits, h, lm_w, nullptr);
}

// ============ 对 logits 最后一行做 argmax ============
int64_t Qwen2::argmaxLogits(const tensor_t &logits) const {
    // 第N个位置logits：依靠完整全部N个上文token，预测第 N+1 个token
    const size_t voc = _meta.voc;
    // 切出最后一行 [1, voc]（最外层切片保持连续）→ view 成 1D [voc] 供 argmax 使用
    auto last = logits->slice(0, logits->shape()[0] - 1, logits->shape()[0]);
    auto vals = last->view({voc});

    // argmax 输出 max_idx 与 vals 同设备：vals 在 GPU 时 max_idx 也在 GPU。
    // 不能直接 *reinterpret_cast(max_idx->data()) —— 那是 GPU 显存地址，
    // CPU 解引用立即 SIGSEGV。用 to(LLAISYS_DEVICE_CPU) 触发 D2H 拷贝拉回 Host 再读。
    ops::argmax(_buf_max_idx, _buf_max_val, vals);

    _buf_idx_host->copyFrom(*_buf_max_idx);
    return *reinterpret_cast<const int64_t *>(_buf_idx_host->data());
}

tensor_t Qwen2::createTensor(const std::vector<size_t> &shape, llaisysDataType_t dtype) const {
    return Tensor::create(shape, dtype, _device, _device_id);
}

} // namespace llaisys::model

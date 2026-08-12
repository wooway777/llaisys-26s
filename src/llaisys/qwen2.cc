// 作业3+4：Qwen2 模型推理（C++ 核心 + C API 导出）
// 复用作业2的全部 7 个算子，实现：Embedding → 28 层 Decoder(注意力+MLP) → 输出层 → argmax。
// 使用增量 KV Cache：只计算新增 token，历史 K/V 存起来复用，避免重复计算。
// 作业4：新增设备参数——张量创建在指定设备(CPU/NVIDIA)上，跨设备拷贝走 Runtime API。
#include "llaisys/models/qwen2.h"

#include "llaisys_tensor.hpp"
#include "../core/llaisys_core.hpp"
#include "../ops/add/op.hpp"
#include "../ops/argmax/op.hpp"
#include "../ops/embedding/op.hpp"
#include "../ops/linear/op.hpp"
#include "../ops/rms_norm/op.hpp"
#include "../ops/rope/op.hpp"
#include "../ops/self_attention/op.hpp"
#include "../ops/swiglu/op.hpp"

#include <cmath>
#include <cstring>
#include <vector>

using llaisys::tensor_t;

// 模型实例：超参数 + 设备 + 权重 + 每层 KV Cache + 已缓存 token 数
struct LlaisysQwen2Model {
    LlaisysQwen2Meta meta;
    llaisysDeviceType_t device = LLAISYS_DEVICE_CPU;   // 模型跑在哪类设备上（CPU/NVIDIA）
    LlaisysQwen2Weights w;                 // 各层权重
    std::vector<llaisysTensor_t> kv_k;     // 每层 K cache: (maxseq, nkvh, dh)
    std::vector<llaisysTensor_t> kv_v;     // 每层 V cache
    size_t cur_len = 0;                    // cache 已存 token 数（增量解码）
};

// 新建一个张量（走 C API，所有权由模型结构体持有），创建在指定设备上
static llaisysTensor_t tNew(const std::vector<size_t> &shape, llaisysDataType_t dt, llaisysDeviceType_t dev) {
    return tensorCreate(const_cast<size_t *>(shape.data()), shape.size(), dt, dev, 0);
}

// 设备间拷贝：CPU 直接用 memcpy；GPU 走 Runtime API（cudaMemcpy）。
// kind 区分方向（H2D 灌入/D2H 读回/D2D 缓存内追加）。
static void tCopy(llaisysDeviceType_t dev, void *dst, const void *src, size_t nbytes, llaisysMemcpyKind_t kind) {
    if (dev == LLAISYS_DEVICE_CPU) {
        std::memcpy(dst, src, nbytes);
    } else {
        llaisys::core::context().runtime().api()->memcpy_sync(dst, src, nbytes, kind);
    }
}

__C {

struct LlaisysQwen2Model *llaisysQwen2ModelCreate(const LlaisysQwen2Meta *meta, llaisysDeviceType_t device, int *device_ids, int ndevice) {
    (void)device_ids; (void)ndevice;   // 作业范围使用单卡 device 0
    LlaisysQwen2Model *m = new LlaisysQwen2Model;
    m->meta = *meta;
    m->device = device;
    const size_t nl = meta->nlayer, hs = meta->hs, nh = meta->nh, nkvh = meta->nkvh,
                 dh = meta->dh, di = meta->di, voc = meta->voc;
    const llaisysDataType_t dt = meta->dtype;

    // 全局权重（创建在指定设备上）
    m->w.in_embed   = tNew({voc, hs}, dt, device);
    m->w.out_embed  = tNew({voc, hs}, dt, device);   // tie_word_embeddings=false → lm_head 独立
    m->w.out_norm_w = tNew({hs}, dt, device);

    // 各层权重（指针数组，长度为 nlayer）
    m->w.attn_norm_w = new llaisysTensor_t[nl];
    m->w.attn_q_w = new llaisysTensor_t[nl];  m->w.attn_q_b = new llaisysTensor_t[nl];
    m->w.attn_k_w = new llaisysTensor_t[nl];  m->w.attn_k_b = new llaisysTensor_t[nl];
    m->w.attn_v_w = new llaisysTensor_t[nl];  m->w.attn_v_b = new llaisysTensor_t[nl];
    m->w.attn_o_w = new llaisysTensor_t[nl];
    m->w.mlp_norm_w = new llaisysTensor_t[nl];
    m->w.mlp_gate_w = new llaisysTensor_t[nl];
    m->w.mlp_up_w   = new llaisysTensor_t[nl];
    m->w.mlp_down_w = new llaisysTensor_t[nl];

    m->kv_k.resize(nl);
    m->kv_v.resize(nl);
    for (size_t l = 0; l < nl; l++) {
        // 注意力：q 有 nh 个头，k/v 只有 nkvh 个头（GQA 省内存）
        m->w.attn_norm_w[l] = tNew({hs}, dt, device);
        m->w.attn_q_w[l] = tNew({nh * dh, hs}, dt, device);    m->w.attn_q_b[l] = tNew({nh * dh}, dt, device);
        m->w.attn_k_w[l] = tNew({nkvh * dh, hs}, dt, device);  m->w.attn_k_b[l] = tNew({nkvh * dh}, dt, device);
        m->w.attn_v_w[l] = tNew({nkvh * dh, hs}, dt, device);  m->w.attn_v_b[l] = tNew({nkvh * dh}, dt, device);
        m->w.attn_o_w[l] = tNew({hs, nh * dh}, dt, device);
        // MLP（SwiGLU）
        m->w.mlp_norm_w[l] = tNew({hs}, dt, device);
        m->w.mlp_gate_w[l] = tNew({di, hs}, dt, device);
        m->w.mlp_up_w[l]   = tNew({di, hs}, dt, device);
        m->w.mlp_down_w[l] = tNew({hs, di}, dt, device);
        // 每层 KV Cache：预分配 maxseq 行，实际只写 cur_len 行
        m->kv_k[l] = tNew({meta->maxseq, nkvh, dh}, dt, device);
        m->kv_v[l] = tNew({meta->maxseq, nkvh, dh}, dt, device);
    }
    return m;
}

void llaisysQwen2ModelDestroy(struct LlaisysQwen2Model *m) {
    const size_t nl = m->meta.nlayer;
    tensorDestroy(m->w.in_embed);
    tensorDestroy(m->w.out_embed);
    tensorDestroy(m->w.out_norm_w);
    for (size_t l = 0; l < nl; l++) {
        tensorDestroy(m->w.attn_norm_w[l]);
        tensorDestroy(m->w.attn_q_w[l]);  tensorDestroy(m->w.attn_q_b[l]);
        tensorDestroy(m->w.attn_k_w[l]);  tensorDestroy(m->w.attn_k_b[l]);
        tensorDestroy(m->w.attn_v_w[l]);  tensorDestroy(m->w.attn_v_b[l]);
        tensorDestroy(m->w.attn_o_w[l]);
        tensorDestroy(m->w.mlp_norm_w[l]);
        tensorDestroy(m->w.mlp_gate_w[l]); tensorDestroy(m->w.mlp_up_w[l]); tensorDestroy(m->w.mlp_down_w[l]);
        tensorDestroy(m->kv_k[l]); tensorDestroy(m->kv_v[l]);
    }
    delete[] m->w.attn_norm_w;
    delete[] m->w.attn_q_w;  delete[] m->w.attn_q_b;
    delete[] m->w.attn_k_w;  delete[] m->w.attn_k_b;
    delete[] m->w.attn_v_w;  delete[] m->w.attn_v_b;
    delete[] m->w.attn_o_w;
    delete[] m->w.mlp_norm_w;
    delete[] m->w.mlp_gate_w; delete[] m->w.mlp_up_w; delete[] m->w.mlp_down_w;
    delete m;
}

struct LlaisysQwen2Weights *llaisysQwen2ModelWeights(struct LlaisysQwen2Model *m) {
    return &m->w;
}

// 前向传播：输入全部 token id，返回"下一个 token id"。
// KV Cache 增量：只对 cur_len 之后的新 token 计算，历史 K/V 从 cache 零拷贝切片复用。
int64_t llaisysQwen2ModelInfer(struct LlaisysQwen2Model *m, int64_t *token_ids, size_t ntoken) {
    const LlaisysQwen2Meta &M = m->meta;
    const size_t hs = M.hs, nh = M.nh, nkvh = M.nkvh, dh = M.dh, voc = M.voc;
    const llaisysDeviceType_t dev = m->device;
    const float scale = 1.0f / std::sqrt((float)dh);

    llaisys::core::context().setDevice(dev, 0);   // 保证 Runtime API 操作在正确设备上下文

    if (ntoken <= m->cur_len) m->cur_len = 0;   // 序列变短/新对话 → 重置 cache
    const size_t n_new = ntoken - m->cur_len;   // 本次新增 token 数

    // ① 输入 Embedding：查表得到新增 token 的向量
    tensor_t idx_t = llaisys::Tensor::create({n_new}, LLAISYS_DTYPE_I64, dev, 0);
    tCopy(dev, idx_t->data(), token_ids + m->cur_len, n_new * sizeof(int64_t), LLAISYS_MEMCPY_H2D);
    tensor_t x_t = llaisys::Tensor::create({n_new, hs}, M.dtype, dev, 0);
    llaisys::ops::embedding(x_t, idx_t, m->w.in_embed->tensor);

    // ② 位置编码：新增 token 的全局位置（RoPE 依赖位置信息）。先在主机算好再拷进设备张量
    tensor_t pos_t = llaisys::Tensor::create({n_new}, LLAISYS_DTYPE_I64, dev, 0);
    {
        std::vector<int64_t> host_pos(n_new);
        for (size_t i = 0; i < n_new; i++) host_pos[i] = (int64_t)(m->cur_len + i);
        tCopy(dev, pos_t->data(), host_pos.data(), n_new * sizeof(int64_t), LLAISYS_MEMCPY_H2D);
    }

    // ③ 逐层 Decoder
    for (size_t l = 0; l < M.nlayer; l++) {
        LlaisysQwen2Weights &W = m->w;
        // ===== 注意力子层 =====
        tensor_t xn_t = llaisys::Tensor::create({n_new, hs}, M.dtype, dev, 0);
        llaisys::ops::rms_norm(xn_t, x_t, W.attn_norm_w[l]->tensor, M.epsilon);          // 归一化
        tensor_t q_t = llaisys::Tensor::create({n_new, nh * dh}, M.dtype, dev, 0);
        llaisys::ops::linear(q_t, xn_t, W.attn_q_w[l]->tensor, W.attn_q_b[l]->tensor);   // Q 投影
        tensor_t k_t = llaisys::Tensor::create({n_new, nkvh * dh}, M.dtype, dev, 0);
        llaisys::ops::linear(k_t, xn_t, W.attn_k_w[l]->tensor, W.attn_k_b[l]->tensor);   // K 投影
        tensor_t v_t = llaisys::Tensor::create({n_new, nkvh * dh}, M.dtype, dev, 0);
        llaisys::ops::linear(v_t, xn_t, W.attn_v_w[l]->tensor, W.attn_v_b[l]->tensor);   // V 投影
        // 拆多头 + 旋转位置编码
        tensor_t q3_t = q_t->view({n_new, nh, dh});
        tensor_t k3_t = k_t->view({n_new, nkvh, dh});
        tensor_t v3_t = v_t->view({n_new, nkvh, dh});
        llaisys::ops::rope(q3_t, q3_t, pos_t, M.theta);
        llaisys::ops::rope(k3_t, k3_t, pos_t, M.theta);
        // 写 K/V 进 cache（追加到 cur_len 行）。GPU 上不能用 std::memcpy，必须走 Runtime API
        const size_t nbytes = (nkvh * dh) * m->kv_k[l]->tensor->elementSize();
        tCopy(dev, m->kv_k[l]->tensor->data() + m->cur_len * nbytes, k3_t->data(), n_new * nbytes, LLAISYS_MEMCPY_D2D);
        tCopy(dev, m->kv_v[l]->tensor->data() + m->cur_len * nbytes, v3_t->data(), n_new * nbytes, LLAISYS_MEMCPY_D2D);
        // 因果注意力：q 用新增，k/v 用整段 cache 的零拷贝切片
        const size_t kvlen = m->cur_len + n_new;
        tensor_t k_all = m->kv_k[l]->tensor->slice(0, 0, kvlen);
        tensor_t v_all = m->kv_v[l]->tensor->slice(0, 0, kvlen);
        tensor_t attn3_t = llaisys::Tensor::create({n_new, nh, dh}, M.dtype, dev, 0);
        llaisys::ops::self_attention(attn3_t, q3_t, k_all, v_all, scale);
        // 输出投影 + 残差
        tensor_t o_t = llaisys::Tensor::create({n_new, hs}, M.dtype, dev, 0);
        llaisys::ops::linear(o_t, attn3_t->view({n_new, nh * dh}), W.attn_o_w[l]->tensor, nullptr);
        llaisys::ops::add(x_t, x_t, o_t);

        // ===== MLP 子层（SwiGLU 门控）=====
        llaisys::ops::rms_norm(xn_t, x_t, W.mlp_norm_w[l]->tensor, M.epsilon);
        tensor_t gate_t = llaisys::Tensor::create({n_new, M.di}, M.dtype, dev, 0);
        llaisys::ops::linear(gate_t, xn_t, W.mlp_gate_w[l]->tensor, nullptr);
        tensor_t up_t = llaisys::Tensor::create({n_new, M.di}, M.dtype, dev, 0);
        llaisys::ops::linear(up_t, xn_t, W.mlp_up_w[l]->tensor, nullptr);
        tensor_t h_t = llaisys::Tensor::create({n_new, M.di}, M.dtype, dev, 0);
        llaisys::ops::swiglu(h_t, gate_t, up_t);
        tensor_t down_t = llaisys::Tensor::create({n_new, hs}, M.dtype, dev, 0);
        llaisys::ops::linear(down_t, h_t, W.mlp_down_w[l]->tensor, nullptr);
        llaisys::ops::add(x_t, x_t, down_t);
    }

    // ④ 输出层：最终归一化 → lm_head → 取最后一行做 argmax
    tensor_t xn_t = llaisys::Tensor::create({n_new, hs}, M.dtype, dev, 0);
    llaisys::ops::rms_norm(xn_t, x_t, m->w.out_norm_w->tensor, M.epsilon);
    tensor_t logits_t = llaisys::Tensor::create({n_new, voc}, M.dtype, dev, 0);
    llaisys::ops::linear(logits_t, xn_t, m->w.out_embed->tensor, nullptr);

    tensor_t idx1_t = llaisys::Tensor::create({1}, LLAISYS_DTYPE_I64, dev, 0);
    tensor_t val1_t = llaisys::Tensor::create({1}, M.dtype, dev, 0);
    llaisys::ops::argmax(idx1_t, val1_t, logits_t->slice(0, n_new - 1, n_new)->view({voc}));
    // GPU 上 idx 在显存里，必须 D2H 拷回主机才能读
    int64_t next;
    tCopy(dev, &next, idx1_t->data(), sizeof(int64_t), LLAISYS_MEMCPY_D2H);

    m->cur_len += n_new;   // 更新缓存游标
    return next;
}

} // __C

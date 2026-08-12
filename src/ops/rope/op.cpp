#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rope_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/rope_nvidia.hpp"
#endif

// ============ RoPE 算子入口（设备无关） ============
// RoPE（Rotary Position Embedding，旋转位置编码）对 Q/K 张量按 token 位置做"逐对 2D 旋转"：
//   把每个头的 head_dim 维向量切成两半 [a, b]（各 head_dim/2 长），
//   对第 j 对用角度 phi = pos_ids[s] / theta^(2j/head_dim) 顺时针旋转：
//     a' = a*cos(phi) - b*sin(phi)
//     b' = b*cos(phi) + a*sin(phi)
//
// 形状契约（3D only）：
//   out / in   : [seqlen, n_kv_head, head_dim]  
//   pos_ids    : [seqlen]                     
//   head_dim   必须为偶数（要切成两半配对）
//
// 维度命名澄清：3D 张量按 0-indexed 轴编号
//   axis 0 = seqlen     （最外层，"序列长度"维）
//   axis 1 = n_kv_head   （中间层，"注意力头数"维）
//   axis 2 = head_dim    （最内层，"每头特征维" d）
namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    ASSERT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(),
           "rope: all tensors must be contiguous.");

    CHECK_ARGUMENT(out->ndim() == 3, "rope: out must be 3-D [seqlen, n_kv_head, head_dim].");
    CHECK_ARGUMENT(in->ndim() == 3, "rope: in must be 3-D [seqlen, n_kv_head, head_dim].");
    CHECK_ARGUMENT(pos_ids->ndim() == 1, "rope: pos_ids must be 1-D [seqlen].");
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    CHECK_ARGUMENT(pos_ids->shape()[0] == in->shape()[0],
                   "rope: pos_ids length must equal seqlen (in->shape()[0]).");

    // head_dim 必须偶数；
    const size_t head_dim = in->shape()[2];
    CHECK_ARGUMENT(head_dim % 2 == 0, "rope: head_dim (in->shape()[2]) must be even.");

    //    theta 是标量 float（base value，如 10000.0），不是张量，按值传递，无需 dtype 校验。
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_ARGUMENT(pos_ids->dtype() == LLAISYS_DTYPE_I64,
                   "rope: pos_ids must be int64.");

    const size_t seqlen    = in->shape()[0];
    const size_t n_kv_head = in->shape()[1];

    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rope(out->data(), in->data(), pos_ids->data(),
                         out->dtype(), theta, seqlen, n_kv_head, head_dim);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::rope(out->data(), in->data(), pos_ids->data(),
                            out->dtype(), theta, seqlen, n_kv_head, head_dim);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/add_cpu.hpp"

// ============ Add 算子：算子实现模板 ============
// 这是其他所有算子（linear/rms_norm/rope/self_attention/...）的参考实现
// 步骤:
//   1. CHECK_SAME_* 系列宏校验输入合法性（设备/形状/数据类型一致性）
//   2. 调用 ASSERT 检查连续性约束
//   3. 根据 deviceType 分发到对应的设备实现（CPU 走 cpu::add）
//   4. 每新增一个设备类型（如 NVIDIA），在此处追加 case 分支
namespace llaisys::ops {
void add(tensor_t c, tensor_t a, tensor_t b) {
    CHECK_SAME_DEVICE(c, a, b);
    // Only support contiguous inputs with same shape for now.
    CHECK_SAME_SHAPE(c->shape(), a->shape(), b->shape());
    CHECK_SAME_DTYPE(c->dtype(), a->dtype(), b->dtype());
    ASSERT(c->isContiguous() && a->isContiguous() && b->isContiguous(), "Add: all tensors must be contiguous.");

    // always support cpu calculation
    // 设备分发：deviceType 决定走哪个平台的实现
    // CPU 实现位于 src/ops/add/cpu/add_cpu.cpp
    if (c->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::add(c->data(), a->data(), b->data(), c->dtype(), c->numel());
    }

    llaisys::core::context().setDevice(c->deviceType(), c->deviceId());

    switch (c->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::add(c->data(), a->data(), b->data(), c->dtype(), c->numel());
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        TO_BE_IMPLEMENTED();
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops

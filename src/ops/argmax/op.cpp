#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/argmax_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/argmax_nvidia.hpp"
#endif

// ============ argmax 算子入口（设备无关） ============
// 两层分发架构（第一层在此文件）：
//   op.cpp   = 设备分发（运行时按 deviceType 选 CPU/NVIDIA 后端）
//   cpu/*.cpp = dtype 分发（运行时 switch dtype → 编译期模板实例）
//   模板内部 = 精度处理（编译期 if constexpr 区分 f32 vs fp16/bf16）
//
// argmax 语义：
//   输入 vals（1D，长度 N）→ 输出 max_val（1D 长度1，同 vals dtype）+ max_idx（1D 长度1，i64）
//   注意：两个输出 dtype 不同——max_idx 恒为 i64，max_val 跟 vals 同 dtype
//   所以这里不能整体 CHECK_SAME_DTYPE，要分开校验
namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    // 1. 设备一致性：三个张量必须在同一设备上
    CHECK_SAME_DEVICE(max_idx, max_val, vals);

    // 2. 连续性：当前 CPU 实现只支持连续张量
    ASSERT(vals->isContiguous() && max_idx->isContiguous() && max_val->isContiguous(),
           "argmax: all tensors must be contiguous.");

    // 3. 形状校验：vals 是 1D；两个输出都是长度为 1 的 1D 张量（保留 vals 维度，对齐 PyTorch keepdim=True）
    CHECK_ARGUMENT(vals->ndim() == 1, "argmax: vals must be 1-D.");
    CHECK_ARGUMENT(max_idx->ndim() == 1 && max_idx->shape()[0] == 1,
                   "argmax: max_idx must be 1-D with length 1.");
    CHECK_ARGUMENT(max_val->ndim() == 1 && max_val->shape()[0] == 1,
                   "argmax: max_val must be 1-D with length 1.");

    // 4. dtype 校验：max_idx 必须 i64，max_val 必须 == vals dtype
    //    （不写 CHECK_SAME_DTYPE(max_idx, max_val, vals)——因为 max_idx 必然不同）
    CHECK_ARGUMENT(max_idx->dtype() == LLAISYS_DTYPE_I64,
                   "argmax: max_idx must be int64.");
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype());

    // 5. 设备分发：第一层分发，按 deviceType 选后端
    //    CPU 实现位于 src/ops/argmax/cpu/argmax_cpu.cpp
    //    NVIDIA 实现待作业 4 填充
    if (vals->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::argmax(max_idx->data(), max_val->data(), vals->data(),
                           vals->dtype(), vals->numel());
    }

    llaisys::core::context().setDevice(vals->deviceType(), vals->deviceId());

    switch (vals->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::argmax(max_idx->data(), max_val->data(), vals->data(),
                           vals->dtype(), vals->numel());
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::argmax(max_idx->data(), max_val->data(), vals->data(),
                              vals->dtype(), vals->numel());
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
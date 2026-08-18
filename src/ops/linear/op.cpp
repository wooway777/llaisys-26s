#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/linear_nvidia.hpp"
#endif

// ============ linear 算子入口（设备无关） ============
// 计算：out = in × weight^T + bias
//
// 逻辑维度：
//   in:     [M, K]，M 个输入样本，每个样本 K 个特征
//   weight: [N, K]，N 个输出特征；虽然公式写作 weight^T，但内存中不提前转置
//   out:    [M, N]
//   bias:   [N]（可选）
namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);
    if (bias != nullptr) {
        CHECK_SAME_DEVICE(out, bias);
    }

    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous()
               && (bias == nullptr || bias->isContiguous()),
           "linear: all tensors must be contiguous.");

    // 基本维度校验
    CHECK_ARGUMENT(out->ndim() == 2, "linear: out must be 2-D.");
    CHECK_ARGUMENT(in->ndim() == 2, "linear: in must be 2-D.");
    CHECK_ARGUMENT(weight->ndim() == 2, "linear: weight must be 2-D.");
    if (bias != nullptr) {
        CHECK_ARGUMENT(bias->ndim() == 1, "linear: bias must be 1-D.");
    }

    // 矩阵乘法维度校验
    //    [M, K] × [K, N] = [M, N]，而 weight 的实际形状是 [N, K]
    CHECK_ARGUMENT(out->shape()[0] == in->shape()[0],
                   "linear: out and in row counts must match.");
    CHECK_ARGUMENT(in->shape()[1] == weight->shape()[1],
                   "linear: in columns must equal weight columns.");
    CHECK_ARGUMENT(out->shape()[1] == weight->shape()[0],
                   "linear: out columns must equal weight rows.");
    if (bias != nullptr) {
        CHECK_ARGUMENT(bias->shape()[0] == out->shape()[1],
                       "linear: bias length must equal out columns.");//bias.shape[0] == out.shape[1]
    }

    // dtype 校验
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    if (bias != nullptr) {
        CHECK_SAME_DTYPE(out->dtype(), bias->dtype());
    }

    // 设备分发
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        // 选择传裸数据指针，分层设计:op.cpp 负责理解 Tensor；backend 负责理解内存和计算。
        // Permute changes how memory is interpreted; Linear can obtain weightᵀ by changing its indexing formula. 
        // Since no physical transposed matrix is required, calling permute inside op.cpp is unnecessary.
        return cpu::linear(out->data(), in->data(), weight->data(),
                           bias == nullptr ? nullptr : bias->data(),
                           out->dtype(), out->shape()[0], in->shape()[1],
                           out->shape()[1]);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(out->data(), in->data(), weight->data(),
                           bias == nullptr ? nullptr : bias->data(),
                           out->dtype(), out->shape()[0], in->shape()[1],
                           out->shape()[1]);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::linear(out->data(), in->data(), weight->data(),
                              bias == nullptr ? nullptr : bias->data(),
                              out->dtype(), out->shape()[0], in->shape()[1],
                              out->shape()[1]);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops

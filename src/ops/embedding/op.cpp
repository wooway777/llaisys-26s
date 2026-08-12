#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/embedding_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/embedding_nvidia.hpp"
#endif

// ============ embedding 算子入口（设备无关） ============
// 运行时按 deviceType 选 CPU/NVIDIA 后端
//
// embedding 语义：
//   从 weight（2D [vocab, dim]）中按 index（1D [N]，i64）取行，拼成输出 out（2D [N, dim]）
//   即 out[i, :] = weight[index[i], :]   —— 本质是按行 memcpy 的堆叠
namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    // 1. 设备一致性
    CHECK_SAME_DEVICE(out, index, weight);

    // 2. 连续性
    ASSERT(out->isContiguous() && index->isContiguous() && weight->isContiguous(),
           "embedding: all tensors must be contiguous.");

    // 3. 形状校验
    CHECK_ARGUMENT(index->ndim() == 1, "embedding: index must be 1-D.");
    CHECK_ARGUMENT(weight->ndim() == 2, "embedding: weight must be 2-D.");
    CHECK_ARGUMENT(out->ndim() == 2, "embedding: out must be 2-D.");

    //    形状一致性!
    CHECK_ARGUMENT(out->shape()[0] == index->shape()[0],
                   "embedding: out.shape[0] must equal index.shape[0].");
    CHECK_ARGUMENT(out->shape()[1] == weight->shape()[1],
                   "embedding: out.shape[1] must equal weight.shape[1].");

    // 4. dtype 校验
    CHECK_ARGUMENT(index->dtype() == LLAISYS_DTYPE_I64,
                   "embedding: index must be int64.");
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());

    // 5. 设备分发
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::embedding(out->data(), index->data(), weight->data(),
                              out->dtype(), index->shape()[0], weight->shape()[0],
                              weight->shape()[1]);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::embedding(out->data(), index->data(), weight->data(),
                              out->dtype(), index->shape()[0], weight->shape()[0],
                              weight->shape()[1]);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::embedding(out->data(), index->data(), weight->data(),
                                 out->dtype(), index->shape()[0], weight->shape()[0],
                                 weight->shape()[1]);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops

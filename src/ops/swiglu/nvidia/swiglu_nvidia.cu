#include "../../nvidia/nvidia_kernel.cuh"
#include "../../nvidia/nvidia_ops.cuh"

#include <cmath>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void swigluKernel(T *out, const T *gate, const T *up, size_t numel) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < numel) {
        const float gate_value = gpuLoad(gate[index]);
        const float silu = gate_value / (1.0f + expf(-gate_value));
        gpuStoreValue(out, index, gpuLoad(up[index]) * silu);
    }
}

template <typename T>
void launchSwiGLU(std::byte *out, const std::byte *gate, const std::byte *up,
                  size_t numel, llaisysStream_t stream) {
    swigluKernel<<<gpuCeilDiv(numel, GPU_BLOCK_SIZE), GPU_BLOCK_SIZE, 0,
                   llaisys::device::nvidia::gpu::stream(stream)>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(gate),
        reinterpret_cast<const T *>(up), numel);
}

void swiglu(std::byte *out, const std::byte *gate, const std::byte *up,
            llaisysDataType_t dtype, size_t numel, llaisysStream_t stream) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        launchSwiGLU<float>(out, gate, up, numel, stream);
        break;
    case LLAISYS_DTYPE_F16:
        launchSwiGLU<llaisys::fp16_t>(out, gate, up, numel, stream);
        break;
    case LLAISYS_DTYPE_BF16:
        launchSwiGLU<llaisys::bf16_t>(out, gate, up, numel, stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    LLAISYS_GPU_KERNEL_CHECK();
}

} // namespace llaisys::ops::nvidia

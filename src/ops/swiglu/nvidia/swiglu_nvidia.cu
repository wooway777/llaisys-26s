#include "swiglu_nvidia.cuh"

#include "../../nvidia_common.cuh"

// out_i = up_i * gate_i / (1 + exp(-gate_i))  (element-wise SiLU(gate) * up)
template <typename T>
__global__ void swiglu_kernel(T *out, const T *gate, const T *up, size_t numel) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < numel;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float g = llaisys::ops::nvidia::to_f32(gate[i]);
        const float u = llaisys::ops::nvidia::to_f32(up[i]);
        out[i] = llaisys::ops::nvidia::from_f32<T>(u * g / (1.0f + expf(-g)));
    }
}

namespace llaisys::ops::nvidia {
void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t dtype, size_t numel) {
    const int block = 256;
    const int grid = static_cast<int>((numel + block - 1) / block);
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        swiglu_kernel<float><<<grid, block>>>(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(gate),
                                              reinterpret_cast<const float *>(up), numel);
        return;
    case LLAISYS_DTYPE_F16:
        swiglu_kernel<fp16_t><<<grid, block>>>(reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(gate),
                                               reinterpret_cast<const fp16_t *>(up), numel);
        return;
    case LLAISYS_DTYPE_BF16:
        swiglu_kernel<bf16_t><<<grid, block>>>(reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(gate),
                                               reinterpret_cast<const bf16_t *>(up), numel);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia

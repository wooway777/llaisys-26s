#include "add_nvidia.cuh"

#include "../../nvidia_common.cuh"

template <typename T>
__global__ void add_kernel(T *c, const T *a, const T *b, size_t numel) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < numel;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        c[i] = llaisys::ops::nvidia::from_f32<T>(llaisys::ops::nvidia::to_f32(a[i]) + llaisys::ops::nvidia::to_f32(b[i]));
    }
}

namespace llaisys::ops::nvidia {
void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t dtype, size_t numel) {
    const int block = 256;
    const int grid = static_cast<int>((numel + block - 1) / block);
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        add_kernel<float><<<grid, block>>>(reinterpret_cast<float *>(c), reinterpret_cast<const float *>(a),
                                           reinterpret_cast<const float *>(b), numel);
        return;
    case LLAISYS_DTYPE_F16:
        add_kernel<fp16_t><<<grid, block>>>(reinterpret_cast<fp16_t *>(c), reinterpret_cast<const fp16_t *>(a),
                                            reinterpret_cast<const fp16_t *>(b), numel);
        return;
    case LLAISYS_DTYPE_BF16:
        add_kernel<bf16_t><<<grid, block>>>(reinterpret_cast<bf16_t *>(c), reinterpret_cast<const bf16_t *>(a),
                                            reinterpret_cast<const bf16_t *>(b), numel);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia

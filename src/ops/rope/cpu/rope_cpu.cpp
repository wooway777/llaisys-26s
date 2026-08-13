#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <vector>

namespace llaisys::ops::cpu {

template <typename T>
void rope_(T *out, const T *in, const int64_t *pos_ids,
           size_t seqlen, size_t nhead, size_t d, float theta) {
    size_t half = d / 2;
    // den[j] = theta^(2j / d). Computed in float32 to match the PyTorch
    // reference, which evaluates `theta ** (2*i/d)` in float32. Using higher
    // (double) precision here would diverge from the reference by more than
    // the tolerance at large rotation angles (pos large, j small), where the
    // angle in radians can be hundreds and tiny frequency errors get
    // amplified through sin/cos.
    std::vector<float> den(half);
    for (size_t j = 0; j < half; j++) {
        float exponent = (2.0f * static_cast<float>(j)) / static_cast<float>(d);
        den[j] = powf(theta, exponent);
    }

    for (size_t s = 0; s < seqlen; s++) {
        float p = static_cast<float>(pos_ids[s]);
        const T *x = in + s * nhead * d;
        T *y = out + s * nhead * d;
        for (size_t h = 0; h < nhead; h++) {
            const T *xh = x + h * d;
            T *yh = y + h * d;
            for (size_t j = 0; j < half; j++) {
                float a = llaisys::utils::cast<float>(xh[j]);            // a_j
                float b = llaisys::utils::cast<float>(xh[j + half]);     // b_j
                // Match torch: freq = pos / theta^(2j/d)  (float32 division).
                float phi = p / den[j];
                float c = cosf(phi);
                float sn = sinf(phi);
                float ap = a * c - b * sn;
                float bp = b * c + a * sn;
                yh[j] = llaisys::utils::cast<T>(ap);
                yh[j + half] = llaisys::utils::cast<T>(bp);
            }
        }
    }
}

void rope(std::byte *out, const std::byte *in, const int64_t *pos_ids,
          llaisysDataType_t type, size_t seqlen, size_t nhead, size_t d, float theta) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out),
                     reinterpret_cast<const float *>(in), pos_ids,
                     seqlen, nhead, d, theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<llaisys::bf16_t *>(out),
                     reinterpret_cast<const llaisys::bf16_t *>(in), pos_ids,
                     seqlen, nhead, d, theta);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<llaisys::fp16_t *>(out),
                     reinterpret_cast<const llaisys::fp16_t *>(in), pos_ids,
                     seqlen, nhead, d, theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu

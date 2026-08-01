#include "types.hpp"

#include <cstring>

namespace llaisys::utils {
float _f16_to_f32(fp16_t val) {
    uint16_t h = val._v;
    uint32_t sign = (h & 0x8000) << 16;
    int32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FF;

    uint32_t f32;
    if (exponent == 31) {
        if (mantissa != 0) {
            f32 = sign | 0x7F800000 | (mantissa << 13);
        } else {
            f32 = sign | 0x7F800000;
        }
    } else if (exponent == 0) {
        if (mantissa == 0) {
            f32 = sign;
        } else {
            exponent = -14;
            while ((mantissa & 0x400) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FF;
            f32 = sign | ((exponent + 127) << 23) | (mantissa << 13);
        }
    } else {
        f32 = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }

    float result;
    memcpy(&result, &f32, sizeof(result));
    return result;
}

fp16_t _f32_to_f16(float val) {
    uint32_t f32;
    memcpy(&f32, &val, sizeof(f32));
    const uint16_t sign = static_cast<uint16_t>((f32 >> 16) & 0x8000);
    const uint32_t exponent = (f32 >> 23) & 0xFF;
    const uint32_t mantissa = f32 & 0x7FFFFF;

    if (exponent == 0xFF) {
        if (mantissa == 0) {
            return fp16_t{static_cast<uint16_t>(sign | 0x7C00)};
        }
        const uint16_t payload = static_cast<uint16_t>(mantissa >> 13);
        return fp16_t{static_cast<uint16_t>(sign | 0x7C00 | (payload ? payload : 1))};
    }

    const int32_t half_exponent = static_cast<int32_t>(exponent) - 127 + 15;
    if (half_exponent >= 31) {
        return fp16_t{static_cast<uint16_t>(sign | 0x7C00)};
    }

    // Round discarded bits to nearest, with ties going to the even result.
    auto round_shift = [](uint32_t value, int shift) {
        const uint32_t truncated = value >> shift;
        const uint32_t remainder = value & ((uint32_t(1) << shift) - 1);
        const uint32_t halfway = uint32_t(1) << (shift - 1);
        return truncated + (remainder > halfway || (remainder == halfway && (truncated & 1)));
    };

    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return fp16_t{sign};
        }
        const uint32_t rounded = round_shift(mantissa | 0x800000, 14 - half_exponent);
        if (rounded >= 0x400) {
            return fp16_t{static_cast<uint16_t>(sign | 0x0400)};
        }
        return fp16_t{static_cast<uint16_t>(sign | rounded)};
    }

    uint32_t rounded_mantissa = round_shift(mantissa, 13);
    int32_t rounded_exponent = half_exponent;
    if (rounded_mantissa == 0x400) {
        rounded_mantissa = 0;
        rounded_exponent++;
    }
    if (rounded_exponent >= 31) {
        return fp16_t{static_cast<uint16_t>(sign | 0x7C00)};
    }
    return fp16_t{static_cast<uint16_t>(sign | (rounded_exponent << 10) | rounded_mantissa)};
}

float _bf16_to_f32(bf16_t val) {
    uint32_t bits32 = static_cast<uint32_t>(val._v) << 16;

    float out;
    std::memcpy(&out, &bits32, sizeof(out));
    return out;
}

bf16_t _f32_to_bf16(float val) {
    uint32_t bits32;
    std::memcpy(&bits32, &val, sizeof(bits32));

    const uint32_t rounding_bias = 0x00007FFF + // 0111 1111 1111 1111
                                   ((bits32 >> 16) & 1);

    uint16_t bf16_bits = static_cast<uint16_t>((bits32 + rounding_bias) >> 16);

    return bf16_t{bf16_bits};
}
} // namespace llaisys::utils

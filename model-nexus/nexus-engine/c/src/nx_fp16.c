#include "nx_core.h"

#include <string.h>

uint16_t nx_fp32_to_fp16(float value) {
    uint32_t x;
    memcpy(&x, &value, sizeof x);

    const uint32_t sign = x & 0x80000000u;
    const uint32_t exp  = x & 0x7F800000u;
    const uint32_t man  = x & 0x007FFFFFu;

    if (exp == 0x7F800000u) {
        const uint32_t nan_bit = (man == 0) ? 0u : 0x0200u;
        return (uint16_t)((sign >> 16) | 0x7C00u | nan_bit | (man >> 13));
    }

    const uint32_t half_sign = sign >> 16;
    const int32_t unbiased_exp = ((int32_t)(exp >> 23)) - 127;
    const int32_t half_exp = unbiased_exp + 15;

    if (half_exp >= 0x1F) {
        return (uint16_t)(half_sign | 0x7C00u);
    }

    if (half_exp <= 0) {
        if (14 - half_exp > 24) {
            return (uint16_t)half_sign;
        }
        const uint32_t man_hidden = man | 0x00800000u;
        uint32_t half_man = man_hidden >> (14 - half_exp);
        const uint32_t round_bit = 1u << (13 - half_exp);
        if ((man_hidden & round_bit) != 0 && (man_hidden & (3u * round_bit - 1u)) != 0) {
            half_man += 1;
        }
        return (uint16_t)(half_sign | half_man);
    }

    const uint32_t rexp = (uint32_t)half_exp << 10;
    const uint32_t rman = man >> 13;
    const uint32_t round_bit = 0x00001000u;
    if ((man & round_bit) != 0 && (man & (3u * round_bit - 1u)) != 0) {
        return (uint16_t)((half_sign | rexp | rman) + 1u);
    }
    return (uint16_t)(half_sign | rexp | rman);
}

float nx_fp16_to_fp32(uint16_t i) {
    if ((i & 0x7FFFu) == 0) {
        const uint32_t bits = (uint32_t)i << 16;
        float f;
        memcpy(&f, &bits, sizeof f);
        return f;
    }

    const uint32_t half_sign = (uint32_t)(i & 0x8000u);
    const uint32_t half_exp  = (uint32_t)(i & 0x7C00u);
    const uint32_t half_man  = (uint32_t)(i & 0x03FFu);

    if (half_exp == 0x7C00u) {
        const uint32_t bits = (half_man == 0)
                                  ? ((half_sign << 16) | 0x7F800000u)
                                  : ((half_sign << 16) | 0x7FC00000u | (half_man << 13));
        float f;
        memcpy(&f, &bits, sizeof f);
        return f;
    }

    const uint32_t sign = half_sign << 16;
    if (half_exp == 0) {
        uint32_t lz = 0;
        uint32_t v = half_man;
        while ((v & 0x0400u) == 0) {
            v <<= 1;
            lz += 1;
        }
        const uint32_t e = lz - 1;
        const uint32_t exp = (uint32_t)(127 - 15 - (int32_t)e) << 23;
        const uint32_t man = (half_man << (14 + e)) & 0x007FFFFFu;
        const uint32_t bits = sign | exp | man;
        float f;
        memcpy(&f, &bits, sizeof f);
        return f;
    }

    const uint32_t unbiased_exp = ((int32_t)(half_exp >> 10)) - 15;
    const uint32_t exp = (uint32_t)(unbiased_exp + 127) << 23;
    const uint32_t man = half_man << 13;
    const uint32_t bits = sign | exp | man;
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

float nx_bf16_to_fp32(uint16_t h) {
    const uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

uint16_t nx_fp32_to_bf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        const uint32_t tail = (bits & 0xFFFFu) != 0 ? 1u : 0u;
        return (uint16_t)((bits >> 16) | tail);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits = bits + 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

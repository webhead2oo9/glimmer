#include "ggml_types.h"

#include "common.h"

// Bit-exactness with ggml's reference dequantization needs each multiply and add rounded
// on its own, as ggml-base computes them: no fused multiply-add.
#ifdef _MSC_VER
#pragma fp_contract(off)
#endif

namespace glimmer {

const GgmlTypeInfo* ggml_type_info(uint32_t type) {
    static const GgmlTypeInfo f32  {"F32",  1,    4};
    static const GgmlTypeInfo f16  {"F16",  1,    2};
    static const GgmlTypeInfo bf16 {"BF16", 1,    2};
    static const GgmlTypeInfo q4_0 {"Q4_0", 32,   sizeof(BlockQ4_0)};
    static const GgmlTypeInfo q4_1 {"Q4_1", 32,   sizeof(BlockQ4_1)};
    static const GgmlTypeInfo q5_0 {"Q5_0", 32,   sizeof(BlockQ5_0)};
    static const GgmlTypeInfo q8_0 {"Q8_0", 32,   sizeof(BlockQ8_0)};
    static const GgmlTypeInfo q4_k {"Q4_K", QK_K, sizeof(BlockQ4_K)};
    static const GgmlTypeInfo q6_k {"Q6_K", QK_K, sizeof(BlockQ6_K)};
    switch (type) {
        case GGML_TYPE_F32:  return &f32;
        case GGML_TYPE_F16:  return &f16;
        case GGML_TYPE_BF16: return &bf16;
        case GGML_TYPE_Q4_0: return &q4_0;
        case GGML_TYPE_Q4_1: return &q4_1;
        case GGML_TYPE_Q5_0: return &q5_0;
        case GGML_TYPE_Q8_0: return &q8_0;
        case GGML_TYPE_Q4_K: return &q4_k;
        case GGML_TYPE_Q6_K: return &q6_k;
        default:             return nullptr;
    }
}

std::string ggml_type_name(uint32_t type) {
    const GgmlTypeInfo* info = ggml_type_info(type);
    return info ? std::string(info->name) : strfmt("type%u", type);
}

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t       exp  = (h >> 10) & 0x1fu;
    uint32_t       mant = h & 0x3ffu;
    uint32_t       bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal: renormalize into a float exponent
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

namespace {

// ggml-quants.c get_scale_min_k4
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

void dequant_q4_0(const BlockQ4_0* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < 16; ++j) {
            const int32_t x0   = (x[i].qs[j] & 0x0F) - 8;
            const int32_t x1   = (x[i].qs[j] >> 4) - 8;
            y[i * 32 + j + 0]  = x0 * d;
            y[i * 32 + j + 16] = x1 * d;
        }
    }
}

void dequant_q4_1(const BlockQ4_1* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const float m = fp16_to_fp32(x[i].m);
        for (int j = 0; j < 16; ++j) {
            const int32_t x0   = (x[i].qs[j] & 0x0F);
            const int32_t x1   = (x[i].qs[j] >> 4);
            y[i * 32 + j + 0]  = x0 * d + m;
            y[i * 32 + j + 16] = x1 * d + m;
        }
    }
}

void dequant_q5_0(const BlockQ5_0* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        uint32_t    qh;
        std::memcpy(&qh, x[i].qh, sizeof(qh));
        for (int j = 0; j < 16; ++j) {
            const uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))) & 0x10;
            const int32_t x0   = ((x[i].qs[j] & 0x0F) | xh_0) - 16;
            const int32_t x1   = ((x[i].qs[j] >> 4) | xh_1) - 16;
            y[i * 32 + j + 0]  = x0 * d;
            y[i * 32 + j + 16] = x1 * d;
        }
    }
}

void dequant_q8_0(const BlockQ8_0* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < 32; ++j) {
            y[i * 32 + j] = x[i].qs[j] * d;
        }
    }
}

void dequant_q4_k(const BlockQ4_K* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* q   = x[i].qs;
        const float    d   = fp16_to_fp32(x[i].d);
        const float    min = fp16_to_fp32(x[i].dmin);
        int            is  = 0;
        uint8_t        sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

void dequant_q6_k(const BlockQ6_K* x, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const float    d  = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t*  sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int    is = l / 16;
                const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0]  = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

} // namespace

void dequantize_row(uint32_t type, const void* src, float* dst, int64_t n) {
    const GgmlTypeInfo* info = ggml_type_info(type);
    if (!info || n % info->block_elems != 0) {
        throw std::runtime_error(strfmt("dequantize_row: cannot dequantize %lld elements of %s",
                                        static_cast<long long>(n), ggml_type_name(type).c_str()));
    }
    const int64_t nb = n / info->block_elems;
    switch (type) {
        case GGML_TYPE_F32:
            std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
            return;
        case GGML_TYPE_F16: {
            const auto* x = static_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(x[i]);
            return;
        }
        case GGML_TYPE_BF16: {
            const auto* x = static_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(x[i]);
            return;
        }
        case GGML_TYPE_Q4_0: dequant_q4_0(static_cast<const BlockQ4_0*>(src), dst, nb); return;
        case GGML_TYPE_Q4_1: dequant_q4_1(static_cast<const BlockQ4_1*>(src), dst, nb); return;
        case GGML_TYPE_Q5_0: dequant_q5_0(static_cast<const BlockQ5_0*>(src), dst, nb); return;
        case GGML_TYPE_Q8_0: dequant_q8_0(static_cast<const BlockQ8_0*>(src), dst, nb); return;
        case GGML_TYPE_Q4_K: dequant_q4_k(static_cast<const BlockQ4_K*>(src), dst, nb); return;
        case GGML_TYPE_Q6_K: dequant_q6_k(static_cast<const BlockQ6_K*>(src), dst, nb); return;
        default: break;
    }
}

} // namespace glimmer

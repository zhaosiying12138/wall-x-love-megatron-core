#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace hif8 {

// -----------------------------------------------------------------------------
// Rounding mode enum matching reference.py ("rtn", "ta", "sr", "hybrid")
// -----------------------------------------------------------------------------
enum class RoundMode : int {
    RTN = 0,
    TA = 1,
    SR = 2,
    HYBRID = 3
};

// -----------------------------------------------------------------------------
// Exact HiF8 (uint8_t) -> BF16 bits (uint16_t) lossless injection
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint16_t hif8_to_bf16_bits(uint8_t code) {
    uint32_t s = (static_cast<uint32_t>(code) >> 7) & 1U;
    uint32_t c = static_cast<uint32_t>(code) & 0x7FU;
    if (c == 0U) {
        return s ? 0x7FC0U : 0x0000U;  // 0x00 = +0.0, 0x80 = NaN
    }
    if (c < 8U) {
        // Extended denormals: E = c - 23 in [-22, -16], 0 mantissa bits
        int32_t e = static_cast<int32_t>(c) - 23;
        return static_cast<uint16_t>((s << 15) | (static_cast<uint32_t>(e + 127) << 7));
    }
    if (c < 16U) {
        // D=0: E = 0, 3 mantissa bits
        return static_cast<uint16_t>((s << 15) | (127U << 7) | ((c & 7U) << 4));
    }
    if (c < 32U) {
        // D=1: 001_e_mmm
        int32_t e = (c & 8U) ? -1 : 1;
        return static_cast<uint16_t>((s << 15) | (static_cast<uint32_t>(e + 127) << 7) | ((c & 7U) << 4));
    }
    if (c < 64U) {
        // D=2: 01_se_e_mmm
        int32_t e_abs = 2 + static_cast<int32_t>((c >> 3) & 1U);
        int32_t e = (c & 16U) ? -e_abs : e_abs;
        return static_cast<uint16_t>((s << 15) | (static_cast<uint32_t>(e + 127) << 7) | ((c & 7U) << 4));
    }
    if (c < 96U) {
        // D=3: 10_se_ee_mm
        int32_t e_abs = 4 + static_cast<int32_t>((c >> 2) & 3U);
        int32_t e = (c & 16U) ? -e_abs : e_abs;
        return static_cast<uint16_t>((s << 15) | (static_cast<uint32_t>(e + 127) << 7) | ((c & 3U) << 5));
    }
    // D=4: 11_se_eee_m
    if (c == 0x6FU) {
        return static_cast<uint16_t>((s << 15) | 0x7F80U);  // +Inf / -Inf
    }
    int32_t e_abs = 8 + static_cast<int32_t>((c >> 1) & 7U);
    int32_t e = (c & 16U) ? -e_abs : e_abs;
    return static_cast<uint16_t>((s << 15) | (static_cast<uint32_t>(e + 127) << 7) | ((c & 1U) << 6));
}

__device__ __forceinline__ void init_hif8_bf16_lut(uint16_t* s_lut, int tid_cta, int num_threads) {
    for (int i = tid_cta; i < 256; i += num_threads) {
        s_lut[i] = hif8_to_bf16_bits(static_cast<uint8_t>(i));
    }
}

__device__ __forceinline__ float hif8_to_float(uint8_t code) {
    uint16_t bf_bits = hif8_to_bf16_bits(code);
    __nv_bfloat16 bf = *reinterpret_cast<const __nv_bfloat16*>(&bf_bits);
    return __bfloat162float(bf);
}

// -----------------------------------------------------------------------------
// Stateless Philox-4x32-10 PRNG for SR / Hybrid rounding
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint4 philox_4x32_10(uint64_t counter, uint64_t key) {
    uint32_t c0 = static_cast<uint32_t>(counter & 0xFFFFFFFFULL);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32);
    uint32_t c2 = 0U;
    uint32_t c3 = 0U;

    uint32_t k0 = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(key >> 32);

    constexpr uint32_t kM0 = 0xD2511F53U;
    constexpr uint32_t kM1 = 0xCD9E8D57U;
    constexpr uint32_t kW0 = 0x9E3779B9U;
    constexpr uint32_t kW1 = 0xBB67AE85U;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(c0) * kM0;
        uint64_t p1 = static_cast<uint64_t>(c2) * kM1;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);

        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;

        k0 += kW0;
        k1 += kW1;
    }
    return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ float uint32_to_uniform01(uint32_t x) {
    return static_cast<float>((x >> 8) & 0xFFFFFFU) * (1.0f / 16777216.0f);
}

// -----------------------------------------------------------------------------
// Bit-exact FP32 -> HiF8 encoder (matches reference.py to 0 ULP)
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint8_t encode_exp_mant_to_mag(int32_t e, int32_t m) {
    if (e <= -16) {
        return static_cast<uint8_t>(e + 23);
    }
    if (e == 0) {
        return static_cast<uint8_t>(8 + m);
    }
    if (e == 1) {
        return static_cast<uint8_t>(16 + m);
    }
    if (e == -1) {
        return static_cast<uint8_t>(24 + m);
    }
    uint32_t se = (e < 0) ? 16U : 0U;
    int32_t ae = (e < 0) ? -e : e;
    if (ae <= 3) {
        return static_cast<uint8_t>(32U + se + (static_cast<uint32_t>(ae - 2) << 3) + static_cast<uint32_t>(m));
    }
    if (ae <= 7) {
        return static_cast<uint8_t>(64U + se + (static_cast<uint32_t>(ae - 4) << 2) + static_cast<uint32_t>(m));
    }
    return static_cast<uint8_t>(96U + se + (static_cast<uint32_t>(ae - 8) << 1) + static_cast<uint32_t>(m));
}

__device__ __forceinline__ uint8_t float_to_hif8(
    float val,
    RoundMode rmode,
    float rand_u,
    bool saturate = true
) {
    uint32_t bits = __float_as_uint(val);
    uint32_t sign_bit = (bits >> 24) & 0x80U;
    uint32_t abs_bits = bits & 0x7FFFFFFFU;

    if (abs_bits > 0x7F800000U) {
        return 0x80U;  // NaN
    }
    if (abs_bits == 0x7F800000U) {
        return static_cast<uint8_t>(sign_bit | 0x6FU);  // +/-Inf
    }
    if (abs_bits == 0U) {
        return 0x00U;  // Unique zero (no -0)
    }

    int32_t e = static_cast<int32_t>(abs_bits >> 23) - 127;
    if (e < -22) {
        // Tiny region (0, 2^-22)
        float ax = __uint_as_float(abs_bits);
        float u = ax * 4194304.0f;  // 2^22
        bool up = false;
        if (rmode == RoundMode::RTN) {
            up = (u > 0.5f);
        } else if (rmode == RoundMode::TA) {
            up = (u >= 0.5f);
        } else {
            // Both SR and HYBRID (M=0 <= 2) use stochastic rounding here
            up = (rand_u < u);
        }
        return up ? static_cast<uint8_t>(sign_bit | 1U) : 0x00U;
    }

    int32_t ae = (e < 0) ? -e : e;
    int32_t m_bits = (e <= -16) ? 0 : ((ae <= 3) ? 3 : ((ae <= 7) ? 2 : 1));
    uint32_t mant23 = abs_bits & 0x007FFFFFU;
    int32_t shift = 23 - m_bits;
    int32_t lo = static_cast<int32_t>(mant23 >> shift);
    uint32_t rem_bits = mant23 & ((1U << shift) - 1U);
    uint32_t half_bits = 1U << (shift - 1);

    bool up = false;
    if (rmode == RoundMode::RTN) {
        up = (rem_bits > half_bits) || ((rem_bits == half_bits) && ((lo & 1) == 1));
    } else if (rmode == RoundMode::TA) {
        up = (rem_bits >= half_bits);
    } else if (rmode == RoundMode::SR || (rmode == RoundMode::HYBRID && m_bits <= 2)) {
        float rem = static_cast<float>(rem_bits) * ldexpf(1.0f, -shift);
        up = (rand_u < rem);
    } else {
        up = (rem_bits > half_bits) || ((rem_bits == half_bits) && ((lo & 1) == 1));
    }

    int32_t m_round = lo + (up ? 1 : 0);
    int32_t max_m = 1 << m_bits;
    int32_t e_out = e;
    int32_t m_out = m_round;
    if (m_round >= max_m) {
        e_out = e + 1;
        m_out = 0;
    }

    if (e_out > 15 || (e_out == 15 && m_out >= 1)) {
        return static_cast<uint8_t>(sign_bit | (saturate ? 0x6EU : 0x6FU));
    }
    return static_cast<uint8_t>(sign_bit | encode_exp_mant_to_mag(e_out, m_out));
}

// -----------------------------------------------------------------------------
// Generic float conversion helpers
// -----------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<float>(float v) { return v; }

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <>
__device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ float from_float<float>(float v) { return v; }

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <>
__device__ __forceinline__ __half from_float<__half>(float v) { return __float2half_rn(v); }

}  // namespace hif8

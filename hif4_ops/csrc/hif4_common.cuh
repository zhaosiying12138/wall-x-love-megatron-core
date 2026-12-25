#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace hif4 {

// -----------------------------------------------------------------------------
// E6M2 unsigned 8-bit float (bias = 48, no subnormals, 0x00 -> 2^-48, 0xFF -> NaN)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float e6m2_to_float(uint32_t code) {
    code &= 0xFFU;
    if (code == 0xFFU) {
        return __uint_as_float(0x7FC00000U);  // Canonical quiet NaN
    }
    // (exp + 79) << 23 | (mant << 21) == (code << 21) + 0x27800000U
    return __uint_as_float((code << 21) + 0x27800000U);
}

__device__ __forceinline__ uint16_t e6m2_to_bf16_bits(uint32_t code) {
    code &= 0xFFU;
    if (code == 0xFFU) {
        return 0x7FC0U;
    }
    return static_cast<uint16_t>((code << 5) + 0x2780U);
}

__device__ __forceinline__ __nv_bfloat16 e6m2_to_bf16(uint32_t code) {
    uint16_t bits = e6m2_to_bf16_bits(code);
    return *reinterpret_cast<const __nv_bfloat16*>(&bits);
}

// Exact 0-ULP match with reference.py float_to_e6m2_ceil:
// Select smallest code in [0x00, 0xFE] with amax <= 1.75f * S_L1(code).
__device__ __forceinline__ uint32_t float_to_e6m2_ceil(
    float amax,
    bool has_nan,
    bool has_inf,
    bool nan_on_inf = false
) {
    if (has_nan || (nan_on_inf && has_inf)) {
        return 0xFFU;
    }
    constexpr float kMinThresh = 1.75f * 3.552713678800501e-15f;  // 1.75 * 2^-48
    constexpr float kMaxThresh = 1.75f * 49152.0f;                  // 1.75 * E6M2(0xFE)
    if (amax <= kMinThresh) {
        return 0U;
    }
    if (amax > kMaxThresh || has_inf) {
        return 0xFEU;
    }
    float req = __fdiv_rn(amax, 1.75f);
    uint32_t bits = __float_as_uint(req);
    int32_t c = static_cast<int32_t>(bits >> 21) - (79 << 2);
    if ((bits & 0x1FFFFFU) != 0U) {
        c += 1;
    }
    if (c < 0) c = 0;
    if (c > 254) c = 254;
    // Exact IEEE-FP32 boundary correction (handles 0.5 ULP division rounding)
    if (c < 254 && amax > 1.75f * e6m2_to_float(static_cast<uint32_t>(c))) {
        c += 1;
    }
    if (c > 0 && amax <= 1.75f * e6m2_to_float(static_cast<uint32_t>(c - 1))) {
        c -= 1;
    }
    return static_cast<uint32_t>(c);
}

// -----------------------------------------------------------------------------
// Warp / Sub-warp max reductions (unsigned/FP32 non-negative values)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float warp_max_f32(float val) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, offset));
    }
    return val;
}

__device__ __forceinline__ float subwarp8_max_f32(float val) {
    // 4 lanes per 8-element subgroup (each lane holds 2 elements)
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, 1));
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, 2));
    return val;
}

__device__ __forceinline__ float subwarp4_max_f32(float val) {
    // 2 lanes per 4-element subgroup
    return fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, 1));
}

// -----------------------------------------------------------------------------
// Stateless Philox-4x32-10 PRNG for GPU Stochastic Rounding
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
// S1P2 element quantize / dequantize helpers
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t quantize_s1p2_elem(
    float val,
    float inv_delta_unused,
    float delta,
    bool valid,
    bool is_nan_blk,
    bool stochastic,
    float rand_u
) {
    (void)inv_delta_unused;
    if (!valid || is_nan_blk) {
        return 0U;
    }
    // Use IEEE round-to-nearest-even division to match reference.py 0-ULP
    float abs_y = __fdiv_rn(fabsf(val), delta);
    float a_val = fminf(4.0f * abs_y, 7.0f);
    uint32_t mag;
    if (!stochastic) {
        mag = static_cast<uint32_t>(rintf(a_val));
    } else {
        float lo = floorf(a_val);
        float frac = a_val - lo;
        uint32_t m = static_cast<uint32_t>(lo) + (rand_u < frac ? 1U : 0U);
        mag = m > 7U ? 7U : m;
    }
    uint32_t sign = (val < 0.0f && mag > 0U) ? 1U : 0U;
    return (sign << 3) | (mag & 0x7U);
}

// -----------------------------------------------------------------------------
// Warp-level 64-element HiF4 block quantization (32 lanes, 2 elements per lane)
// Returns packed byte (even=low nibble, odd=high nibble) for each lane,
// and packs full block metadata into `meta_out` (valid on lane 0 / all lanes).
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint8_t warp_quantize_64_block(
    float x0,
    float x1,
    bool valid0,
    bool valid1,
    bool stochastic,
    uint64_t philox_quad_idx,
    uint64_t seed,
    bool nan_on_inf,
    uint32_t& meta_out
) {
    const uint32_t lane = threadIdx.x & 31U;

    bool nan0 = valid0 && isnan(x0);
    bool nan1 = valid1 && isnan(x1);
    bool inf0 = valid0 && isinf(x0);
    bool inf1 = valid1 && isinf(x1);

    uint32_t nan_mask = __ballot_sync(0xFFFFFFFFU, nan0 || nan1);
    uint32_t inf_mask = __ballot_sync(0xFFFFFFFFU, inf0 || inf1);
    bool has_nan = (nan_mask != 0U);
    bool has_inf = (inf_mask != 0U);

    float ax0 = (valid0 && !nan0) ? fabsf(x0) : 0.0f;
    float ax1 = (valid1 && !nan1) ? fabsf(x1) : 0.0f;
    float ax_pair = fmaxf(ax0, ax1);

    float amax_4 = subwarp4_max_f32(ax_pair);
    float amax_8 = fmaxf(amax_4, __shfl_xor_sync(0xFFFFFFFFU, amax_4, 2));
    float amax_64 = amax_8;
    amax_64 = fmaxf(amax_64, __shfl_xor_sync(0xFFFFFFFFU, amax_64, 4));
    amax_64 = fmaxf(amax_64, __shfl_xor_sync(0xFFFFFFFFU, amax_64, 8));
    amax_64 = fmaxf(amax_64, __shfl_xor_sync(0xFFFFFFFFU, amax_64, 16));

    uint32_t l1_code = float_to_e6m2_ceil(amax_64, has_nan, has_inf, nan_on_inf);
    float s_l1 = e6m2_to_float(l1_code);

    bool e2 = (amax_8 <= (0.875f * s_l1));
    float s2 = e2 ? (0.5f * s_l1) : s_l1;
    bool e3 = (amax_4 <= (0.875f * s2));

    uint32_t s_micro = (e2 ? 1U : 0U) + (e3 ? 1U : 0U);
    float micro_mult = (s_micro == 0U) ? 1.0f : ((s_micro == 1U) ? 0.5f : 0.25f);
    float delta = s_l1 * micro_mult;
    bool is_nan_blk = (l1_code == 0xFFU);
    float safe_delta = is_nan_blk ? 1.0f : delta;

    float u0 = 0.0f, u1 = 0.0f;
    if (stochastic) {
        uint4 r = philox_4x32_10(philox_quad_idx, seed);
        if ((lane & 1U) == 0U) {
            u0 = uint32_to_uniform01(r.x);
            u1 = uint32_to_uniform01(r.y);
        } else {
            u0 = uint32_to_uniform01(r.z);
            u1 = uint32_to_uniform01(r.w);
        }
    }

    uint32_t q0 = quantize_s1p2_elem(x0, 0.0f, safe_delta, valid0, is_nan_blk, stochastic, u0);
    uint32_t q1 = quantize_s1p2_elem(x1, 0.0f, safe_delta, valid1, is_nan_blk, stochastic, u1);

    uint32_t m2 = ((lane & 3U) == 0U && e2) ? (1U << (lane >> 2)) : 0U;
    uint32_t m3 = ((lane & 1U) == 0U && e3) ? (1U << (lane >> 1)) : 0U;
    uint32_t meta_bits = (m2 << 8) | (m3 << 16);
    meta_bits |= __shfl_xor_sync(0xFFFFFFFFU, meta_bits, 2);
    meta_bits |= __shfl_xor_sync(0xFFFFFFFFU, meta_bits, 4);
    meta_bits |= __shfl_xor_sync(0xFFFFFFFFU, meta_bits, 8);
    meta_bits |= __shfl_xor_sync(0xFFFFFFFFU, meta_bits, 16);

    meta_out = (l1_code & 0xFFU) | meta_bits;
    return static_cast<uint8_t>((q0 & 0xFU) | ((q1 & 0xFU) << 4));
}

// -----------------------------------------------------------------------------
// Generic float conversion helpers
// -----------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ float from_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half_rn(v);
}

}  // namespace hif4

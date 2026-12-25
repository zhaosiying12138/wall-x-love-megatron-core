#include "hif8_common.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace hif8 {

// -----------------------------------------------------------------------------
// High-bandwidth 1D HiF8 Quantize Kernel (4 elements/thread -> 1 Philox quad/thread)
// Supports arbitrary numel (1D grid.x up to 2^31 - 1, handles rows > 65535 cleanly!)
// -----------------------------------------------------------------------------
template <typename T>
__global__ void hif8_quantize_1d_kernel(
    const T* __restrict__ x,
    uint8_t* __restrict__ out,
    int64_t numel,
    float inv_scale,
    RoundMode rmode,
    uint64_t seed,
    bool saturate
) {
    int64_t quad_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = quad_idx * 4;
    if (base >= numel) return;

    uint4 r = make_uint4(0U, 0U, 0U, 0U);
    if (rmode == RoundMode::SR || rmode == RoundMode::HYBRID) {
        r = philox_4x32_10(static_cast<uint64_t>(quad_idx), seed);
    }
    float ru[4] = {
        uint32_to_uniform01(r.x),
        uint32_to_uniform01(r.y),
        uint32_to_uniform01(r.z),
        uint32_to_uniform01(r.w),
    };

    if (base + 3 < numel) {
        uint32_t packed = 0U;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = to_float(x[base + i]) * inv_scale;
            uint8_t c = float_to_hif8(v, rmode, ru[i], saturate);
            packed |= (static_cast<uint32_t>(c) << (i * 8));
        }
        if ((reinterpret_cast<uintptr_t>(out + base) & 3ULL) == 0ULL) {
            *reinterpret_cast<uint32_t*>(out + base) = packed;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out[base + i] = static_cast<uint8_t>((packed >> (i * 8)) & 0xFFU);
            }
        }
    } else {
        for (int i = 0; i < 4 && (base + i) < numel; ++i) {
            float v = to_float(x[base + i]) * inv_scale;
            out[base + i] = float_to_hif8(v, rmode, ru[i], saturate);
        }
    }
}

// -----------------------------------------------------------------------------
// Tiled Fused Transpose + HiF8 Quantize Kernel: [R, C] -> [C, R]
// 32x32 shared memory tile (padded to 33 to eliminate bank conflicts)
// R_tiles in grid.x, C_tiles in grid.y (<= 65535 with grid-stride loop)
// -----------------------------------------------------------------------------
template <typename T>
__global__ void hif8_quantize_transpose_kernel(
    const T* __restrict__ x,
    uint8_t* __restrict__ out_t,
    int64_t R,
    int64_t C,
    float inv_scale,
    RoundMode rmode,
    uint64_t seed,
    bool saturate
) {
    __shared__ uint8_t smem[32][33];

    const int64_t r_tile = static_cast<int64_t>(blockIdx.x);
    const int64_t r_base = r_tile * 32;
    const int64_t num_c_tiles = (C + 31) / 32;

    const int lx = threadIdx.x;  // 0..31
    const int ly = threadIdx.y;  // 0..7

    for (int64_t c_tile = static_cast<int64_t>(blockIdx.y);
         c_tile < num_c_tiles;
         c_tile += static_cast<int64_t>(gridDim.y)) {
        const int64_t c_base = c_tile * 32;
        const int64_t gc = c_base + lx;

        // Read coalesced along C, quantize, store transposed into smem[lx][r_local]
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int r_local = ly + iter * 8;
            int64_t gr = r_base + r_local;
            uint8_t code = 0U;
            if (gr < R && gc < C) {
                float v = to_float(x[gr * C + gc]) * inv_scale;
                float ru = 0.0f;
                if (rmode == RoundMode::SR || rmode == RoundMode::HYBRID) {
                    int64_t out_idx = gc * R + gr;
                    uint4 rnd = philox_4x32_10(static_cast<uint64_t>(out_idx >> 2), seed);
                    int lane_q = static_cast<int>(out_idx & 3LL);
                    uint32_t rv = (lane_q == 0) ? rnd.x : ((lane_q == 1) ? rnd.y : ((lane_q == 2) ? rnd.z : rnd.w));
                    ru = uint32_to_uniform01(rv);
                }
                code = float_to_hif8(v, rmode, ru, saturate);
            }
            smem[lx][r_local] = code;
        }
        __syncthreads();

        // Write coalesced along R (now inner dim of out_t[C, R])
        int64_t wr = r_base + lx;
        if (wr < R) {
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                int c_local = ly + iter * 8;
                int64_t wc = c_base + c_local;
                if (wc < C) {
                    out_t[wc * R + wr] = smem[c_local][lx];
                }
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// High-bandwidth 1D HiF8 Dequantize Kernel using 512B SMEM BF16 LUT
// -----------------------------------------------------------------------------
template <typename T>
__global__ void hif8_dequantize_1d_kernel(
    const uint8_t* __restrict__ codes,
    T* __restrict__ out,
    int64_t numel,
    float scale
) {
    __shared__ uint16_t s_lut[256];
    init_hif8_bf16_lut(s_lut, threadIdx.x, blockDim.x);
    __syncthreads();

    int64_t quad_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = quad_idx * 4;
    if (base >= numel) return;

    if (base + 3 < numel) {
        uint32_t c4 = 0U;
        if ((reinterpret_cast<uintptr_t>(codes + base) & 3ULL) == 0ULL) {
            c4 = *reinterpret_cast<const uint32_t*>(codes + base);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                c4 |= (static_cast<uint32_t>(codes[base + i]) << (i * 8));
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint16_t bf_bits = s_lut[(c4 >> (i * 8)) & 0xFFU];
            __nv_bfloat16 bf = *reinterpret_cast<const __nv_bfloat16*>(&bf_bits);
            if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                if (scale == 1.0f) {
                    out[base + i] = bf;
                } else {
                    out[base + i] = __float2bfloat16_rn(__bfloat162float(bf) * scale);
                }
            } else {
                out[base + i] = from_float<T>(__bfloat162float(bf) * scale);
            }
        }
    } else {
        for (int i = 0; i < 4 && (base + i) < numel; ++i) {
            uint16_t bf_bits = s_lut[codes[base + i]];
            __nv_bfloat16 bf = *reinterpret_cast<const __nv_bfloat16*>(&bf_bits);
            if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                if (scale == 1.0f) {
                    out[base + i] = bf;
                } else {
                    out[base + i] = __float2bfloat16_rn(__bfloat162float(bf) * scale);
                }
            } else {
                out[base + i] = from_float<T>(__bfloat162float(bf) * scale);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Host Launchers
// -----------------------------------------------------------------------------
template <typename T>
void launch_hif8_quantize(
    const T* x, uint8_t* out, int64_t numel, float scale,
    int round_mode, uint64_t seed, bool saturate, cudaStream_t stream
) {
    if (numel == 0) return;
    float inv_scale = 1.0f / scale;
    int64_t n_quads = (numel + 3) / 4;
    int threads = 256;
    int64_t blocks = (n_quads + threads - 1) / threads;
    hif8_quantize_1d_kernel<T><<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        x, out, numel, inv_scale, static_cast<RoundMode>(round_mode), seed, saturate
    );
}

template <typename T>
void launch_hif8_quantize_transpose(
    const T* x, uint8_t* out_t, int64_t R, int64_t C, float scale,
    int round_mode, uint64_t seed, bool saturate, cudaStream_t stream
) {
    if (R == 0 || C == 0) return;
    float inv_scale = 1.0f / scale;
    int64_t r_tiles = (R + 31) / 32;
    int64_t c_tiles = (C + 31) / 32;
    if (c_tiles > 65535) c_tiles = 65535;
    dim3 block(32, 8);
    dim3 grid(static_cast<unsigned int>(r_tiles), static_cast<unsigned int>(c_tiles));
    hif8_quantize_transpose_kernel<T><<<grid, block, 0, stream>>>(
        x, out_t, R, C, inv_scale, static_cast<RoundMode>(round_mode), seed, saturate
    );
}

template <typename T>
void launch_hif8_dequantize(
    const uint8_t* codes, T* out, int64_t numel, float scale, cudaStream_t stream
) {
    if (numel == 0) return;
    int64_t n_quads = (numel + 3) / 4;
    int threads = 256;
    int64_t blocks = (n_quads + threads - 1) / threads;
    hif8_dequantize_1d_kernel<T><<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        codes, out, numel, scale
    );
}

#define INST_HIF8_QUANT(T) \
    template void launch_hif8_quantize<T>(const T*, uint8_t*, int64_t, float, int, uint64_t, bool, cudaStream_t); \
    template void launch_hif8_quantize_transpose<T>(const T*, uint8_t*, int64_t, int64_t, float, int, uint64_t, bool, cudaStream_t); \
    template void launch_hif8_dequantize<T>(const uint8_t*, T*, int64_t, float, cudaStream_t);

INST_HIF8_QUANT(float)
INST_HIF8_QUANT(__nv_bfloat16)
INST_HIF8_QUANT(__half)

}  // namespace hif8

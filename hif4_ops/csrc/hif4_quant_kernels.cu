#include "hif4_common.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace hif4 {

// -----------------------------------------------------------------------------
// 1D HiF4 Quantize Kernel: 1 warp (32 lanes) per 64-element block
// Input:  x [rows, cols]
// Output: payload [rows, num_blocks, 32] (uint8), meta [rows, num_blocks] (uint32)
// -----------------------------------------------------------------------------
template <typename T, int WARPS_PER_CTA>
__global__ void hif4_quantize_1d_kernel(
    const T* __restrict__ x,
    uint8_t* __restrict__ payload,
    uint32_t* __restrict__ meta,
    int64_t rows,
    int64_t cols,
    int64_t num_blocks,
    bool stochastic,
    uint64_t seed,
    bool nan_on_inf
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const T* row_ptr = x + row * cols;
    const int64_t blk_stride = static_cast<int64_t>(gridDim.y) * WARPS_PER_CTA;
    for (int64_t blk = static_cast<int64_t>(blockIdx.y) * WARPS_PER_CTA + warp_id;
         blk < num_blocks;
         blk += blk_stride) {
        const int64_t col0 = blk * 64 + lane * 2;
        const int64_t col1 = col0 + 1;

        bool valid0 = (col0 < cols);
        bool valid1 = (col1 < cols);
        float x0 = valid0 ? to_float(row_ptr[col0]) : 0.0f;
        float x1 = valid1 ? to_float(row_ptr[col1]) : 0.0f;

        uint64_t quad_idx = (static_cast<uint64_t>(row) * static_cast<uint64_t>(num_blocks)
                             + static_cast<uint64_t>(blk)) * 16ULL
                            + static_cast<uint64_t>(lane >> 1);

        uint32_t blk_meta = 0U;
        uint8_t packed_byte = warp_quantize_64_block(
            x0, x1, valid0, valid1, stochastic, quad_idx, seed, nan_on_inf, blk_meta
        );

        const int64_t blk_linear = row * num_blocks + blk;
        payload[blk_linear * 32 + lane] = packed_byte;
        if (lane == 0) {
            meta[blk_linear] = blk_meta;
        }
    }
}

// -----------------------------------------------------------------------------
// Fused Transpose + 1D HiF4 Quantize Kernel:
// Input:  x [R, C]
// Output: payload_t [C, num_r_blocks, 32] (uint8), meta_t [C, num_r_blocks] (uint32)
// Equivalent to quantizing x^T [C, R] along R (64-element blocks).
// Tile: 64 rows along R x 32 cols along C. CTA has 256 threads (8 warps).
// -----------------------------------------------------------------------------
template <typename T>
__global__ void hif4_quantize_transpose_kernel(
    const T* __restrict__ x,
    uint8_t* __restrict__ payload_t,
    uint32_t* __restrict__ meta_t,
    int64_t R,
    int64_t C,
    int64_t num_r_blocks,
    bool stochastic,
    uint64_t seed,
    bool nan_on_inf
) {
    // Padded inner dimension (65) avoids bank conflicts during transposed reads
    __shared__ float smem[32][65];

    const int64_t r_blk = static_cast<int64_t>(blockIdx.x);
    const int64_t r_base = r_blk * 64;
    const int64_t num_c_tiles = (C + 31) / 32;

    const int tid = threadIdx.x;  // 0..255
    const int load_c = tid & 31;  // 0..31 (coalesced along C)
    const int load_r_grp = tid >> 5;  // 0..7
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;    // 0..31

    const int64_t r0 = r_base + lane * 2;
    const int64_t r1 = r0 + 1;
    const bool valid0 = (r0 < R);
    const bool valid1 = (r1 < R);

    for (int64_t c_tile = static_cast<int64_t>(blockIdx.y);
         c_tile < num_c_tiles;
         c_tile += static_cast<int64_t>(gridDim.y)) {
        const int64_t c_base = c_tile * 32;
        const int64_t g_c = c_base + load_c;
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int r_local = load_r_grp + iter * 8;
            int64_t g_r = r_base + r_local;
            float val = 0.0f;
            if (g_r < R && g_c < C) {
                val = to_float(x[g_r * C + g_c]);
            }
            smem[load_c][r_local] = val;
        }
        __syncthreads();

        #pragma unroll
        for (int c_step = 0; c_step < 4; ++c_step) {
            int c_local = warp_id + c_step * 8;
            int64_t c_global = c_base + c_local;
            if (c_global < C) {
                float x0 = smem[c_local][lane * 2];
                float x1 = smem[c_local][lane * 2 + 1];

                uint64_t quad_idx = (static_cast<uint64_t>(c_global) * static_cast<uint64_t>(num_r_blocks)
                                     + static_cast<uint64_t>(r_blk)) * 16ULL
                                    + static_cast<uint64_t>(lane >> 1);

                uint32_t blk_meta = 0U;
                uint8_t packed_byte = warp_quantize_64_block(
                    x0, x1, valid0, valid1, stochastic, quad_idx, seed, nan_on_inf, blk_meta
                );

                const int64_t blk_linear = c_global * num_r_blocks + r_blk;
                payload_t[blk_linear * 32 + lane] = packed_byte;
                if (lane == 0) {
                    meta_t[blk_linear] = blk_meta;
                }
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 1D HiF4 Dequantize Kernel: 1 warp (32 lanes) per 64-element block
// -----------------------------------------------------------------------------
template <typename T, int WARPS_PER_CTA>
__global__ void hif4_dequantize_kernel(
    const uint8_t* __restrict__ payload,
    const uint32_t* __restrict__ meta,
    T* __restrict__ out,
    int64_t rows,
    int64_t cols,
    int64_t num_blocks
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    T* out_row = out + row * cols;
    const int64_t blk_stride = static_cast<int64_t>(gridDim.y) * WARPS_PER_CTA;
    for (int64_t blk = static_cast<int64_t>(blockIdx.y) * WARPS_PER_CTA + warp_id;
         blk < num_blocks;
         blk += blk_stride) {
        const int64_t blk_linear = row * num_blocks + blk;
        uint32_t blk_meta = 0U;
        if (lane == 0) {
            blk_meta = meta[blk_linear];
        }
        blk_meta = __shfl_sync(0xFFFFFFFFU, blk_meta, 0);

        uint8_t packed = payload[blk_linear * 32 + lane];
        uint32_t nib0 = packed & 0x0FU;
        uint32_t nib1 = (packed >> 4) & 0x0FU;

        uint32_t l1_code = blk_meta & 0xFFU;
        float s_l1 = e6m2_to_float(l1_code);

        uint32_t e2 = (blk_meta >> (8 + (lane >> 2))) & 1U;
        uint32_t e3 = (blk_meta >> (16 + (lane >> 1))) & 1U;
        uint32_t s_micro = e2 + e3;
        float micro_mult = (s_micro == 0U) ? 1.0f : ((s_micro == 1U) ? 0.5f : 0.25f);
        float delta_q = s_l1 * micro_mult * 0.25f;

        auto decode_nibble = [&](uint32_t nib) -> float {
            float mag = static_cast<float>(nib & 0x7U);
            float sgn = (nib & 0x8U) ? -1.0f : 1.0f;
            return (sgn * mag) * delta_q;
        };

        const int64_t col0 = blk * 64 + lane * 2;
        const int64_t col1 = col0 + 1;

        if (col0 < cols) {
            out_row[col0] = from_float<T>(decode_nibble(nib0));
        }
        if (col1 < cols) {
            out_row[col1] = from_float<T>(decode_nibble(nib1));
        }
    }
}

// -----------------------------------------------------------------------------
// Block-64 Sylvester Walsh-Hadamard Transform (H_64 / 8) Kernel
// In-register 6-stage FWT per warp (lane holds elements [lane, lane + 32]).
// Supports arbitrary cols (zero-pads [cols, cols_pad) on read).
// -----------------------------------------------------------------------------
template <typename T, int WARPS_PER_CTA>
__global__ void hif4_rht64_kernel(
    const T* __restrict__ x,
    const float* __restrict__ signs,  // [64] (+1.0f / -1.0f)
    T* __restrict__ out,
    int64_t rows,
    int64_t in_cols,
    int64_t out_cols,
    int64_t num_blocks,
    bool inverse
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const T* in_row = x + row * in_cols;
    T* out_row = out + row * out_cols;
    float s0 = signs[lane];
    float s1 = signs[lane + 32];

    const int64_t blk_stride = static_cast<int64_t>(gridDim.y) * WARPS_PER_CTA;
    for (int64_t blk = static_cast<int64_t>(blockIdx.y) * WARPS_PER_CTA + warp_id;
         blk < num_blocks;
         blk += blk_stride) {
        const int64_t c0 = blk * 64 + lane;
        const int64_t c1 = c0 + 32;

        float e0 = (c0 < in_cols) ? to_float(in_row[c0]) : 0.0f;
        float e1 = (c1 < in_cols) ? to_float(in_row[c1]) : 0.0f;

        if (!inverse) {
            e0 *= s0;
            e1 *= s1;
        }

        // Stage d = 32 (in-register butterfly)
        {
            float t0 = e0 + e1;
            float t1 = e0 - e1;
            e0 = t0;
            e1 = t1;
        }
        // Stages d = 16, 8, 4, 2, 1 (warp shuffle butterflies)
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            float p0 = __shfl_xor_sync(0xFFFFFFFFU, e0, d);
            float p1 = __shfl_xor_sync(0xFFFFFFFFU, e1, d);
            bool neg = (lane & d) != 0;
            e0 = neg ? (p0 - e0) : (e0 + p0);
            e1 = neg ? (p1 - e1) : (e1 + p1);
        }

        e0 *= 0.125f;
        e1 *= 0.125f;
        if (inverse) {
            e0 *= s0;
            e1 *= s1;
        }

        if (c0 < out_cols) {
            out_row[c0] = from_float<T>(e0);
        }
        if (c1 < out_cols) {
            out_row[c1] = from_float<T>(e1);
        }
    }
}

// -----------------------------------------------------------------------------
// Host Launchers
// -----------------------------------------------------------------------------
template <typename T>
void launch_hif4_quantize_1d(
    const T* x,
    uint8_t* payload,
    uint32_t* meta,
    int64_t rows,
    int64_t cols,
    bool stochastic,
    uint64_t seed,
    bool nan_on_inf,
    cudaStream_t stream
) {
    if (rows == 0 || cols == 0) return;
    constexpr int WARPS = 4;
    int64_t num_blocks = (cols + 63) / 64;
    int64_t grid_y = (num_blocks + WARPS - 1) / WARPS;
    if (grid_y > 65535) grid_y = 65535;
    dim3 block(WARPS * 32);
    dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(grid_y));
    hif4_quantize_1d_kernel<T, WARPS><<<grid, block, 0, stream>>>(
        x, payload, meta, rows, cols, num_blocks, stochastic, seed, nan_on_inf
    );
}

template <typename T>
void launch_hif4_quantize_transpose(
    const T* x,
    uint8_t* payload_t,
    uint32_t* meta_t,
    int64_t R,
    int64_t C,
    bool stochastic,
    uint64_t seed,
    bool nan_on_inf,
    cudaStream_t stream
) {
    if (R == 0 || C == 0) return;
    int64_t num_r_blocks = (R + 63) / 64;
    int64_t num_c_tiles = (C + 31) / 32;
    if (num_c_tiles > 65535) num_c_tiles = 65535;
    dim3 block(256);
    dim3 grid(static_cast<unsigned int>(num_r_blocks),
              static_cast<unsigned int>(num_c_tiles));
    hif4_quantize_transpose_kernel<T><<<grid, block, 0, stream>>>(
        x, payload_t, meta_t, R, C, num_r_blocks, stochastic, seed, nan_on_inf
    );
}

template <typename T>
void launch_hif4_dequantize(
    const uint8_t* payload,
    const uint32_t* meta,
    T* out,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream
) {
    if (rows == 0 || cols == 0) return;
    constexpr int WARPS = 4;
    int64_t num_blocks = (cols + 63) / 64;
    int64_t grid_y = (num_blocks + WARPS - 1) / WARPS;
    if (grid_y > 65535) grid_y = 65535;
    dim3 block(WARPS * 32);
    dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(grid_y));
    hif4_dequantize_kernel<T, WARPS><<<grid, block, 0, stream>>>(
        payload, meta, out, rows, cols, num_blocks
    );
}

template <typename T>
void launch_hif4_rht64(
    const T* x,
    const float* signs,
    T* out,
    int64_t rows,
    int64_t in_cols,
    int64_t out_cols,
    bool inverse,
    cudaStream_t stream
) {
    if (rows == 0 || in_cols == 0 || out_cols == 0) return;
    constexpr int WARPS = 4;
    int64_t num_blocks = (out_cols + 63) / 64;
    int64_t grid_y = (num_blocks + WARPS - 1) / WARPS;
    if (grid_y > 65535) grid_y = 65535;
    dim3 block(WARPS * 32);
    dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(grid_y));
    hif4_rht64_kernel<T, WARPS><<<grid, block, 0, stream>>>(
        x, signs, out, rows, in_cols, out_cols, num_blocks, inverse
    );
}

// Explicit template instantiations
template void launch_hif4_quantize_1d<float>(const float*, uint8_t*, uint32_t*, int64_t, int64_t, bool, uint64_t, bool, cudaStream_t);
template void launch_hif4_quantize_1d<__nv_bfloat16>(const __nv_bfloat16*, uint8_t*, uint32_t*, int64_t, int64_t, bool, uint64_t, bool, cudaStream_t);
template void launch_hif4_quantize_1d<__half>(const __half*, uint8_t*, uint32_t*, int64_t, int64_t, bool, uint64_t, bool, cudaStream_t);

template void launch_hif4_quantize_transpose<float>(const float*, uint8_t*, uint32_t*, int64_t, int64_t, bool, uint64_t, bool, cudaStream_t);
template void launch_hif4_quantize_transpose<__nv_bfloat16>(const __nv_bfloat16*, uint8_t*, uint32_t*, int64_t, int64_t, bool, uint64_t, bool, cudaStream_t);
template void launch_hif4_quantize_transpose<__half>(const __half*, uint8_t*, uint32_t*, int64_t, int64_t, bool, uint64_t, bool, cudaStream_t);

template void launch_hif4_dequantize<float>(const uint8_t*, const uint32_t*, float*, int64_t, int64_t, cudaStream_t);
template void launch_hif4_dequantize<__nv_bfloat16>(const uint8_t*, const uint32_t*, __nv_bfloat16*, int64_t, int64_t, cudaStream_t);
template void launch_hif4_dequantize<__half>(const uint8_t*, const uint32_t*, __half*, int64_t, int64_t, cudaStream_t);

template void launch_hif4_rht64<float>(const float*, const float*, float*, int64_t, int64_t, int64_t, bool, cudaStream_t);
template void launch_hif4_rht64<__nv_bfloat16>(const __nv_bfloat16*, const float*, __nv_bfloat16*, int64_t, int64_t, int64_t, bool, cudaStream_t);
template void launch_hif4_rht64<__half>(const __half*, const float*, __half*, int64_t, int64_t, int64_t, bool, cudaStream_t);

}  // namespace hif4

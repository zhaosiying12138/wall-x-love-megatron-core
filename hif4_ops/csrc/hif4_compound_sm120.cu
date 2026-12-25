#include "hif4_common.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace hif4 {

// -----------------------------------------------------------------------------
// Inline PTX helpers (local to compound compilation unit)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void cmp_cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst_addr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cmp_cp_async_ca_4_pred(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_size = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst_addr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cmp_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cmp_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void cmp_ldmatrix_m8n8_x4(uint32_t* r, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void cmp_mma_m16n8k64_s4(int32_t* d, const uint32_t* a, const uint32_t* b, const int32_t* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}

__device__ __forceinline__ void cmp_mma_m16n8k16_bf16(float* d, const uint32_t* a, const uint32_t* b, const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ float cmp_warp_sum_f32(float val) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFU, val, offset);
    }
    return val;
}

__device__ __forceinline__ float cmp_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float cmp_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float cmp_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

__device__ __forceinline__ uint32_t cmp_mul_bf16x2(uint32_t q_x2, uint32_t scale_x2) {
    __nv_bfloat162 out = __hmul2(
        *reinterpret_cast<const __nv_bfloat162*>(&q_x2),
        *reinterpret_cast<const __nv_bfloat162*>(&scale_x2)
    );
    return *reinterpret_cast<const uint32_t*>(&out);
}

__device__ __forceinline__ void cmp_init_qlut(uint32_t* s_qlut, int tid_cta, int num_threads) {
    constexpr uint64_t kLo = 0x3F403F003E800000ULL;
    constexpr uint64_t kHi = 0x3FE03FC03FA03F80ULL;
    for (int b = tid_cta; b < 256; b += num_threads) {
        uint32_t n0 = static_cast<uint32_t>(b) & 0x0FU;
        uint32_t n1 = (static_cast<uint32_t>(b) >> 4) & 0x0FU;
        uint32_t m0 = n0 & 0x7U, m1 = n1 & 0x7U;
        uint32_t bf0 = static_cast<uint32_t>((((m0 < 4U) ? kLo : kHi) >> ((m0 & 3U) * 16U)) & 0xFFFFU) | ((n0 & 0x8U) << 12);
        uint32_t bf1 = static_cast<uint32_t>((((m1 < 4U) ? kLo : kHi) >> ((m1 & 3U) * 16U)) & 0xFFFFU) | ((n1 & 0x8U) << 12);
        s_qlut[b] = bf0 | (bf1 << 16);
    }
}

__device__ __forceinline__ uint32_t cmp_get_byte_scale_bf16x2(uint32_t meta, uint16_t s_l1_bf16, int k_step, int tid, int half16) {
    uint32_t j2 = static_cast<uint32_t>(k_step * 2 + half16);
    uint32_t k3 = static_cast<uint32_t>(k_step * 4 + half16 * 2 + (tid >> 1));
    uint32_t s_micro = ((meta >> (8U + j2)) & 1U) + ((meta >> (16U + k3)) & 1U);
    uint16_t sc = s_l1_bf16 - static_cast<uint16_t>(s_micro << 7);
    return static_cast<uint32_t>(sc) | (static_cast<uint32_t>(sc) << 16);
}

__device__ __forceinline__ uint64_t cmp_select_kA0(uint32_t sh) {
    return (sh == 0U) ? 0x0123def00fed3210ULL
         : ((sh == 1U) ? 0x02df13e00e31fd20ULL : 0x0d1e2f3003f2e1d0ULL);
}
__device__ __forceinline__ uint64_t cmp_select_kA1(uint32_t sh) {
    return (sh == 0U) ? 0xffff000011110000ULL
         : ((sh == 1U) ? 0xeeffff0022111100ULL : 0xcddeeff043322110ULL);
}
__device__ __forceinline__ uint64_t cmp_select_kAS(uint32_t sh) {
    return (sh == 0U) ? 0xf012def010fe3210ULL
         : ((sh == 1U) ? 0xe0ce02e020420e20ULL : 0xcaec0e20462402e0ULL);
}

__device__ __forceinline__ void cmp_unpack_karatsuba_reg_s4(
    uint32_t word, uint32_t sh_lo, uint32_t sh_hi, uint32_t& w0, uint32_t& w1, uint32_t& ws
) {
    const uint64_t l0_lo = cmp_select_kA0(sh_lo), l1_lo = cmp_select_kA1(sh_lo), ls_lo = cmp_select_kAS(sh_lo);
    const uint64_t l0_hi = cmp_select_kA0(sh_hi), l1_hi = cmp_select_kA1(sh_hi), ls_hi = cmp_select_kAS(sh_hi);
    uint32_t out0 = 0U, out1 = 0U, outs = 0U;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t sh4 = ((word >> (i * 4)) & 0xFU) << 2;
        out0 |= (static_cast<uint32_t>(l0_lo >> sh4) & 0xFU) << (i * 4);
        out1 |= (static_cast<uint32_t>(l1_lo >> sh4) & 0xFU) << (i * 4);
        outs |= (static_cast<uint32_t>(ls_lo >> sh4) & 0xFU) << (i * 4);
    }
    #pragma unroll
    for (int i = 4; i < 8; ++i) {
        uint32_t sh4 = ((word >> (i * 4)) & 0xFU) << 2;
        out0 |= (static_cast<uint32_t>(l0_hi >> sh4) & 0xFU) << (i * 4);
        out1 |= (static_cast<uint32_t>(l1_hi >> sh4) & 0xFU) << (i * 4);
        outs |= (static_cast<uint32_t>(ls_hi >> sh4) & 0xFU) << (i * 4);
    }
    w0 = out0; w1 = out1; ws = outs;
}

__device__ __forceinline__ void cmp_extract_k32_shifts(
    uint32_t meta, int half_idx, int tid, uint32_t& sh_lo, uint32_t& sh_hi
) {
    uint32_t j = static_cast<uint32_t>(half_idx * 4 + tid);
    uint32_t e2 = (meta >> (8U + j)) & 1U;
    uint32_t e3_lo = (meta >> (16U + 2U * j)) & 1U;
    uint32_t e3_hi = (meta >> (17U + 2U * j)) & 1U;
    sh_lo = 2U - (e2 + e3_lo);
    sh_hi = 2U - (e2 + e3_hi);
}

// =============================================================================
// 1. Holistic Single-Kernel Fused Prologue + HiF4 Quantize + SM120 TC GEMM
// =============================================================================
enum class PrologueKind : int {
    RMSNORM = 0,
    SWIGLU = 1,
    GELU_TANH = 2,
    GELU_EXACT = 3,
    SILU = 4
};

template <typename InT, typename OutT, PrologueKind PROLOGUE, int BM_TILE, int BN_TILE, int NUM_WARPS, bool USE_KARATSUBA>
__global__ void hif4_fused_prologue_gemm_kernel(
    const InT* __restrict__ X,
    const InT* __restrict__ gamma,
    const uint8_t* __restrict__ B_pay,
    const uint32_t* __restrict__ B_meta,
    const OutT* __restrict__ bias,
    OutT* __restrict__ C,
    float* __restrict__ inv_rms_out,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t K_blocks,
    float eps,
    bool stochastic,
    uint64_t seed,
    bool nan_on_inf
) {
    constexpr int PAY_STRIDE = 12;
    constexpr int WARPS_Y = (BM_TILE == 16) ? 1 : 2;
    constexpr int WARPS_X = NUM_WARPS / WARPS_Y;
    constexpr int WARP_M_TILES = BM_TILE / (WARPS_Y * 16);
    constexpr int WARP_N_TILES = BN_TILE / (WARPS_X * 8);

    __shared__ __align__(16) uint32_t sA_pay[BM_TILE][PAY_STRIDE];
    __shared__ __align__(16) uint32_t sA_meta[BM_TILE];
    __shared__ __align__(16) uint32_t sB_pay[2][BN_TILE][PAY_STRIDE];
    __shared__ __align__(16) uint32_t sB_meta[2][BN_TILE];
    __shared__ float s_inv_rms[BM_TILE];
    __shared__ uint32_t s_qlut[USE_KARATSUBA ? 1 : 256];

    const int tid_cta = threadIdx.x;
    const int warp_id = tid_cta >> 5;
    const int lane = tid_cta & 31;
    const int wy = (WARPS_Y == 1) ? 0 : (warp_id / WARPS_X);
    const int wx = (WARPS_Y == 1) ? warp_id : (warp_id % WARPS_X);
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int tid_sh = tid * 8;

    if constexpr (!USE_KARATSUBA) {
        cmp_init_qlut(s_qlut, tid_cta, NUM_WARPS * 32);
    }

    const int64_t m_cta = static_cast<int64_t>(blockIdx.x) * BM_TILE;
    const int64_t n_cta = static_cast<int64_t>(blockIdx.y) * BN_TILE;

    if constexpr (PROLOGUE == PrologueKind::RMSNORM) {
        for (int r_local = warp_id; r_local < BM_TILE; r_local += NUM_WARPS) {
            int64_t gm = m_cta + r_local;
            if (gm < M) {
                const InT* x_row = X + gm * K;
                float sq = 0.0f;
                for (int64_t c = lane; c < K; c += 32) {
                    float v = to_float(x_row[c]);
                    sq += v * v;
                }
                sq = cmp_warp_sum_f32(sq);
                if (lane == 0) {
                    float r = rsqrtf(sq / static_cast<float>(K) + eps);
                    s_inv_rms[r_local] = r;
                    if (inv_rms_out != nullptr && blockIdx.y == 0) {
                        inv_rms_out[gm] = r;
                    }
                }
            } else if (lane == 0) {
                s_inv_rms[r_local] = 1.0f;
            }
        }
        __syncthreads();
    }

    const int load_row = tid_cta >> 1;
    const int load_chunk = tid_cta & 1;

    auto issue_b_stage = [&](int stage, int64_t k_blk) {
        if (load_row < BN_TILE) {
            int64_t gn = n_cta + load_row;
            bool vn = (gn < N);
            int64_t safe_n = vn ? gn : 0;
            cmp_cp_async_cg_16_pred(
                &sB_pay[stage][load_row][load_chunk * 4],
                B_pay + (safe_n * K_blocks + k_blk) * 32 + load_chunk * 16,
                vn
            );
            if (load_chunk == 0) {
                cmp_cp_async_ca_4_pred(&sB_meta[stage][load_row], B_meta + (safe_n * K_blocks + k_blk), vn);
            }
        }
        cmp_cp_async_commit();
    };

    float acc[WARP_M_TILES][WARP_N_TILES][4];
    #pragma unroll
    for (int m = 0; m < WARP_M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < WARP_N_TILES; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;

    if (K_blocks > 0) issue_b_stage(0, 0);

    constexpr int PROLOGUE_ROWS_PER_WARP = (BM_TILE + NUM_WARPS - 1) / NUM_WARPS;
    constexpr float kInv256 = 1.0f / 256.0f;

    for (int64_t k_blk = 0; k_blk < K_blocks; ++k_blk) {
        int cur = static_cast<int>(k_blk & 1LL);
        int nxt = cur ^ 1;
        if (k_blk + 1 < K_blocks) {
            issue_b_stage(nxt, k_blk + 1);
        }

        const int64_t col0 = k_blk * 64 + lane * 2;
        const int64_t col1 = col0 + 1;
        const bool col0_ok = (col0 < K);
        const bool col1_ok = (col1 < K);

        float g0 = 1.0f, g1 = 1.0f;
        if constexpr (PROLOGUE == PrologueKind::RMSNORM) {
            g0 = col0_ok ? to_float(gamma[col0]) : 0.0f;
            g1 = col1_ok ? to_float(gamma[col1]) : 0.0f;
        }

        #pragma unroll
        for (int r_step = 0; r_step < PROLOGUE_ROWS_PER_WARP; ++r_step) {
            int r_local = warp_id + r_step * NUM_WARPS;
            if (r_local < BM_TILE) {
                int64_t gm = m_cta + r_local;
                bool row_ok = (gm < M);
                bool v0 = row_ok && col0_ok;
                bool v1 = row_ok && col1_ok;

                float y0 = 0.0f, y1 = 0.0f;
                if constexpr (PROLOGUE == PrologueKind::RMSNORM) {
                    float r_inv = s_inv_rms[r_local];
                    const InT* xr = X + gm * K;
                    if (v0) y0 = to_float(xr[col0]) * r_inv * g0;
                    if (v1) y1 = to_float(xr[col1]) * r_inv * g1;
                } else if constexpr (PROLOGUE == PrologueKind::SWIGLU) {
                    const InT* xr = X + gm * (2 * K);
                    if (v0) y0 = cmp_silu(to_float(xr[col0])) * to_float(xr[K + col0]);
                    if (v1) y1 = cmp_silu(to_float(xr[col1])) * to_float(xr[K + col1]);
                } else if constexpr (PROLOGUE == PrologueKind::GELU_TANH) {
                    const InT* xr = X + gm * K;
                    if (v0) y0 = cmp_gelu_tanh(to_float(xr[col0]));
                    if (v1) y1 = cmp_gelu_tanh(to_float(xr[col1]));
                } else if constexpr (PROLOGUE == PrologueKind::GELU_EXACT) {
                    const InT* xr = X + gm * K;
                    if (v0) y0 = cmp_gelu_exact(to_float(xr[col0]));
                    if (v1) y1 = cmp_gelu_exact(to_float(xr[col1]));
                } else {
                    const InT* xr = X + gm * K;
                    if (v0) y0 = cmp_silu(to_float(xr[col0]));
                    if (v1) y1 = cmp_silu(to_float(xr[col1]));
                }

                uint64_t quad_idx = (static_cast<uint64_t>(row_ok ? gm : 0) * static_cast<uint64_t>(K_blocks)
                                     + static_cast<uint64_t>(k_blk)) * 16ULL
                                    + static_cast<uint64_t>(lane >> 1);

                uint32_t blk_meta = 0U;
                uint8_t packed = warp_quantize_64_block(
                    y0, y1, v0, v1, stochastic, quad_idx, seed, nan_on_inf, blk_meta
                );
                reinterpret_cast<uint8_t*>(sA_pay[r_local])[lane] = packed;
                if (lane == 0) sA_meta[r_local] = blk_meta;
            }
        }

        if (k_blk + 1 < K_blocks) cmp_cp_async_wait<1>();
        else cmp_cp_async_wait<0>();
        __syncthreads();

        if constexpr (USE_KARATSUBA) {
            uint32_t b_w0[WARP_N_TILES][2], b_w1[WARP_N_TILES][2], b_ws[WARP_N_TILES][2];
            float sB_l1[WARP_N_TILES][2];
            #pragma unroll
            for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                int c_idx = wx * (WARP_N_TILES * 8) + n_sub * 8 + groupID;
                uint32_t meta_b = sB_meta[cur][c_idx];
                uint32_t sh0_lo, sh0_hi, sh1_lo, sh1_hi;
                cmp_extract_k32_shifts(meta_b, 0, tid, sh0_lo, sh0_hi);
                cmp_extract_k32_shifts(meta_b, 1, tid, sh1_lo, sh1_hi);
                cmp_unpack_karatsuba_reg_s4(sB_pay[cur][c_idx][tid], sh0_lo, sh0_hi, b_w0[n_sub][0], b_w1[n_sub][0], b_ws[n_sub][0]);
                cmp_unpack_karatsuba_reg_s4(sB_pay[cur][c_idx][4 + tid], sh1_lo, sh1_hi, b_w0[n_sub][1], b_w1[n_sub][1], b_ws[n_sub][1]);

                int c0 = wx * (WARP_N_TILES * 8) + n_sub * 8 + tid * 2;
                sB_l1[n_sub][0] = e6m2_to_float(sB_meta[cur][c0]);
                sB_l1[n_sub][1] = e6m2_to_float(sB_meta[cur][c0 + 1]);
            }

            #pragma unroll
            for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
                int r0 = wy * (WARP_M_TILES * 16) + m_sub * 16 + groupID;
                int r1 = r0 + 8;
                uint32_t meta_a0 = sA_meta[r0];
                uint32_t meta_a1 = sA_meta[r1];
                uint32_t a_w0[4], a_w1[4], a_ws[4];
                uint32_t sh0_lo, sh0_hi, sh1_lo, sh1_hi;

                cmp_extract_k32_shifts(meta_a0, 0, tid, sh0_lo, sh0_hi);
                cmp_extract_k32_shifts(meta_a0, 1, tid, sh1_lo, sh1_hi);
                cmp_unpack_karatsuba_reg_s4(sA_pay[r0][tid], sh0_lo, sh0_hi, a_w0[0], a_w1[0], a_ws[0]);
                cmp_unpack_karatsuba_reg_s4(sA_pay[r0][4 + tid], sh1_lo, sh1_hi, a_w0[2], a_w1[2], a_ws[2]);

                cmp_extract_k32_shifts(meta_a1, 0, tid, sh0_lo, sh0_hi);
                cmp_extract_k32_shifts(meta_a1, 1, tid, sh1_lo, sh1_hi);
                cmp_unpack_karatsuba_reg_s4(sA_pay[r1][tid], sh0_lo, sh0_hi, a_w0[1], a_w1[1], a_ws[1]);
                cmp_unpack_karatsuba_reg_s4(sA_pay[r1][4 + tid], sh1_lo, sh1_hi, a_w0[3], a_w1[3], a_ws[3]);

                float sA0_scaled = e6m2_to_float(meta_a0) * kInv256;
                float sA1_scaled = e6m2_to_float(meta_a1) * kInv256;

                #pragma unroll
                for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                    int32_t p00[4] = {0, 0, 0, 0}, p11[4] = {0, 0, 0, 0}, pss[4] = {0, 0, 0, 0};
                    cmp_mma_m16n8k64_s4(p00, a_w0, b_w0[n_sub], p00);
                    cmp_mma_m16n8k64_s4(p11, a_w1, b_w1[n_sub], p11);
                    cmp_mma_m16n8k64_s4(pss, a_ws, b_ws[n_sub], pss);

                    int32_t d0 = -6 * p00[0] + 7 * pss[0] + 42 * p11[0];
                    int32_t d1 = -6 * p00[1] + 7 * pss[1] + 42 * p11[1];
                    int32_t d2 = -6 * p00[2] + 7 * pss[2] + 42 * p11[2];
                    int32_t d3 = -6 * p00[3] + 7 * pss[3] + 42 * p11[3];

                    acc[m_sub][n_sub][0] += (sA0_scaled * sB_l1[n_sub][0]) * __int2float_rn(d0);
                    acc[m_sub][n_sub][1] += (sA0_scaled * sB_l1[n_sub][1]) * __int2float_rn(d1);
                    acc[m_sub][n_sub][2] += (sA1_scaled * sB_l1[n_sub][0]) * __int2float_rn(d2);
                    acc[m_sub][n_sub][3] += (sA1_scaled * sB_l1[n_sub][1]) * __int2float_rn(d3);
                }
            }
        } else {
            uint32_t a_meta_reg[WARP_M_TILES][2];
            uint16_t a_sl1_bf16[WARP_M_TILES][2];
            #pragma unroll
            for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
                int r0 = wy * (WARP_M_TILES * 16) + m_sub * 16 + groupID;
                int r1 = r0 + 8;
                a_meta_reg[m_sub][0] = sA_meta[r0];
                a_meta_reg[m_sub][1] = sA_meta[r1];
                a_sl1_bf16[m_sub][0] = e6m2_to_bf16_bits(a_meta_reg[m_sub][0]);
                a_sl1_bf16[m_sub][1] = e6m2_to_bf16_bits(a_meta_reg[m_sub][1]);
            }

            uint32_t b_meta_reg[WARP_N_TILES];
            uint16_t b_sl1_bf16[WARP_N_TILES];
            #pragma unroll
            for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                int c0 = wx * (WARP_N_TILES * 8) + n_sub * 8 + groupID;
                b_meta_reg[n_sub] = sB_meta[cur][c0];
                b_sl1_bf16[n_sub] = e6m2_to_bf16_bits(b_meta_reg[n_sub]);
            }

            #pragma unroll
            for (int k_step = 0; k_step < 4; ++k_step) {
                uint32_t b_bf16[WARP_N_TILES][2];
                #pragma unroll
                for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                    int c0 = wx * (WARP_N_TILES * 8) + n_sub * 8 + groupID;
                    uint2 bw = *reinterpret_cast<const uint2*>(&sB_pay[cur][c0][k_step * 2]);
                    b_bf16[n_sub][0] = cmp_mul_bf16x2(
                        s_qlut[(bw.x >> tid_sh) & 0xFFU],
                        cmp_get_byte_scale_bf16x2(b_meta_reg[n_sub], b_sl1_bf16[n_sub], k_step, tid, 0)
                    );
                    b_bf16[n_sub][1] = cmp_mul_bf16x2(
                        s_qlut[(bw.y >> tid_sh) & 0xFFU],
                        cmp_get_byte_scale_bf16x2(b_meta_reg[n_sub], b_sl1_bf16[n_sub], k_step, tid, 1)
                    );
                }

                #pragma unroll
                for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
                    int r0 = wy * (WARP_M_TILES * 16) + m_sub * 16 + groupID;
                    int r1 = r0 + 8;
                    uint2 aw0 = *reinterpret_cast<const uint2*>(&sA_pay[r0][k_step * 2]);
                    uint2 aw1 = *reinterpret_cast<const uint2*>(&sA_pay[r1][k_step * 2]);
                    uint32_t a_bf16[4];
                    a_bf16[0] = cmp_mul_bf16x2(
                        s_qlut[(aw0.x >> tid_sh) & 0xFFU],
                        cmp_get_byte_scale_bf16x2(a_meta_reg[m_sub][0], a_sl1_bf16[m_sub][0], k_step, tid, 0)
                    );
                    a_bf16[1] = cmp_mul_bf16x2(
                        s_qlut[(aw1.x >> tid_sh) & 0xFFU],
                        cmp_get_byte_scale_bf16x2(a_meta_reg[m_sub][1], a_sl1_bf16[m_sub][1], k_step, tid, 0)
                    );
                    a_bf16[2] = cmp_mul_bf16x2(
                        s_qlut[(aw0.y >> tid_sh) & 0xFFU],
                        cmp_get_byte_scale_bf16x2(a_meta_reg[m_sub][0], a_sl1_bf16[m_sub][0], k_step, tid, 1)
                    );
                    a_bf16[3] = cmp_mul_bf16x2(
                        s_qlut[(aw1.y >> tid_sh) & 0xFFU],
                        cmp_get_byte_scale_bf16x2(a_meta_reg[m_sub][1], a_sl1_bf16[m_sub][1], k_step, tid, 1)
                    );

                    #pragma unroll
                    for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                        cmp_mma_m16n8k16_bf16(acc[m_sub][n_sub], a_bf16, b_bf16[n_sub], acc[m_sub][n_sub]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
        int64_t gm0 = m_cta + wy * (WARP_M_TILES * 16) + m_sub * 16 + groupID;
        int64_t gm1 = gm0 + 8;
        #pragma unroll
        for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
            int64_t gn0 = n_cta + wx * (WARP_N_TILES * 8) + n_sub * 8 + tid * 2;
            int64_t gn1 = gn0 + 1;

            float b0 = (bias != nullptr && gn0 < N) ? to_float(bias[gn0]) : 0.0f;
            float b1 = (bias != nullptr && gn1 < N) ? to_float(bias[gn1]) : 0.0f;

            if (gm0 < M && gn0 < N) C[gm0 * N + gn0] = from_float<OutT>(acc[m_sub][n_sub][0] + b0);
            if (gm0 < M && gn1 < N) C[gm0 * N + gn1] = from_float<OutT>(acc[m_sub][n_sub][1] + b1);
            if (gm1 < M && gn0 < N) C[gm1 * N + gn0] = from_float<OutT>(acc[m_sub][n_sub][2] + b0);
            if (gm1 < M && gn1 < N) C[gm1 * N + gn1] = from_float<OutT>(acc[m_sub][n_sub][3] + b1);
        }
    }
}

// =============================================================================
// 2. Holistic GEMM + Epilogue Activation Kernel (Collaborative Dequant + ldmatrix.x4)
// Supports BM=64, BN=128 (8 warps) for M>48 and BM=16, BN=64 (4 warps) for M<=48,
// and union-aliased SMEM epilogue HiF4 quantization (OUT_HIF4 = true, zero BF16 HBM write!)
// EpilogueAct: 0 = none, 1 = silu, 2 = gelu_tanh, 3 = gelu_exact
// =============================================================================
template <typename OutT, int BM_TILE, int BN_TILE, int NUM_WARPS, int EPILOGUE_ACT, bool OUT_HIF4>
__global__ void hif4_fused_gemm_act_kernel(
    const uint8_t* __restrict__ A_pay,
    const uint32_t* __restrict__ A_meta,
    const uint8_t* __restrict__ B_pay,
    const uint32_t* __restrict__ B_meta,
    const OutT* __restrict__ bias,
    OutT* __restrict__ C_out,
    uint8_t* __restrict__ C_pay,
    uint32_t* __restrict__ C_meta,
    int64_t M,
    int64_t N,
    int64_t K_blocks,
    int64_t N_blocks,
    bool stochastic_out,
    uint64_t seed_out,
    bool nan_on_inf
) {
    constexpr int STAGES = 2;
    constexpr int PAY_STRIDE = 12;
    constexpr int WARPS_Y = (BM_TILE == 16) ? 1 : 2;
    constexpr int WARPS_X = NUM_WARPS / WARPS_Y;
    constexpr int WARP_M_TILES = BM_TILE / (WARPS_Y * 16);
    constexpr int WARP_N_TILES = BN_TILE / (WARPS_X * 8);

    struct MainStageSmem {
        uint32_t sA_pay[STAGES][BM_TILE][PAY_STRIDE];
        uint32_t sB_pay[STAGES][BN_TILE][PAY_STRIDE];
        uint32_t sA_meta[STAGES][BM_TILE];
        uint32_t sB_meta[STAGES][BN_TILE];
        uint4 sA_bf16[BM_TILE][8];
        uint4 sB_bf16[BN_TILE][8];
    };
    union SharedMem {
        MainStageSmem main;
        float s_out[OUT_HIF4 ? BM_TILE : 1][OUT_HIF4 ? BN_TILE : 1];
    };
    __shared__ __align__(16) SharedMem smem;
    __shared__ uint32_t s_qlut[256];

    const int tid_cta = threadIdx.x;
    cmp_init_qlut(s_qlut, tid_cta, NUM_WARPS * 32);

    const int64_t m_cta = static_cast<int64_t>(blockIdx.x) * BM_TILE;
    const int64_t n_cta = static_cast<int64_t>(blockIdx.y) * BN_TILE;

    const int warp_id = tid_cta >> 5;
    const int lane = tid_cta & 31;
    const int wy = (WARPS_Y == 1) ? 0 : (warp_id / WARPS_X);
    const int wx = (WARPS_Y == 1) ? warp_id : (warp_id % WARPS_X);
    const int groupID = lane >> 2;
    const int tid = lane & 3;

    const int load_row = tid_cta >> 1;
    const int load_chunk = tid_cta & 1;

    auto issue_stage = [&](int stage, int64_t k_blk) {
        if (load_row < BM_TILE) {
            int64_t gm = m_cta + load_row;
            bool vm = (gm < M);
            int64_t safe_m = vm ? gm : 0;
            cmp_cp_async_cg_16_pred(
                &smem.main.sA_pay[stage][load_row][load_chunk * 4],
                A_pay + (safe_m * K_blocks + k_blk) * 32 + load_chunk * 16,
                vm
            );
            if (load_chunk == 0) {
                cmp_cp_async_ca_4_pred(&smem.main.sA_meta[stage][load_row], A_meta + (safe_m * K_blocks + k_blk), vm);
            }
        }
        if (load_row < BN_TILE) {
            int64_t gn = n_cta + load_row;
            bool vn = (gn < N);
            int64_t safe_n = vn ? gn : 0;
            cmp_cp_async_cg_16_pred(
                &smem.main.sB_pay[stage][load_row][load_chunk * 4],
                B_pay + (safe_n * K_blocks + k_blk) * 32 + load_chunk * 16,
                vn
            );
            if (load_chunk == 0) {
                cmp_cp_async_ca_4_pred(&smem.main.sB_meta[stage][load_row], B_meta + (safe_n * K_blocks + k_blk), vn);
            }
        }
        cmp_cp_async_commit();
    };

    float acc[WARP_M_TILES][WARP_N_TILES][4];
    #pragma unroll
    for (int m = 0; m < WARP_M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < WARP_N_TILES; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;

    if (K_blocks > 0) issue_stage(0, 0);

    const int deq_r_base = tid_cta >> 3;
    const int deq_chunk = tid_cta & 7;
    constexpr int DEQ_ROW_STEP = (NUM_WARPS * 32) / 8;  // 16 for 4 warps, 32 for 8 warps

    for (int64_t k_blk = 0; k_blk < K_blocks; ++k_blk) {
        int cur = static_cast<int>(k_blk & 1LL);
        int nxt = cur ^ 1;
        if (k_blk + 1 < K_blocks) {
            issue_stage(nxt, k_blk + 1);
            cmp_cp_async_wait<1>();
        } else {
            cmp_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int r = deq_r_base; r < BM_TILE; r += DEQ_ROW_STEP) {
            uint32_t pay_w = smem.main.sA_pay[cur][r][deq_chunk];
            uint32_t meta_r = smem.main.sA_meta[cur][r];
            uint16_t sl1 = e6m2_to_bf16_bits(meta_r);
            uint32_t e2 = (meta_r >> (8U + deq_chunk)) & 1U;
            uint32_t e3_lo = (meta_r >> (16U + 2U * deq_chunk)) & 1U;
            uint32_t e3_hi = (meta_r >> (17U + 2U * deq_chunk)) & 1U;
            uint16_t sc_lo = sl1 - static_cast<uint16_t>((e2 + e3_lo) << 7);
            uint16_t sc_hi = sl1 - static_cast<uint16_t>((e2 + e3_hi) << 7);
            uint32_t sc_lo_x2 = sc_lo | (static_cast<uint32_t>(sc_lo) << 16);
            uint32_t sc_hi_x2 = sc_hi | (static_cast<uint32_t>(sc_hi) << 16);
            uint4 v;
            v.x = cmp_mul_bf16x2(s_qlut[pay_w & 0xFFU], sc_lo_x2);
            v.y = cmp_mul_bf16x2(s_qlut[(pay_w >> 8) & 0xFFU], sc_lo_x2);
            v.z = cmp_mul_bf16x2(s_qlut[(pay_w >> 16) & 0xFFU], sc_hi_x2);
            v.w = cmp_mul_bf16x2(s_qlut[(pay_w >> 24) & 0xFFU], sc_hi_x2);
            smem.main.sA_bf16[r][deq_chunk ^ (r & 7)] = v;
        }
        #pragma unroll
        for (int c = deq_r_base; c < BN_TILE; c += DEQ_ROW_STEP) {
            uint32_t pay_w = smem.main.sB_pay[cur][c][deq_chunk];
            uint32_t meta_c = smem.main.sB_meta[cur][c];
            uint16_t sl1 = e6m2_to_bf16_bits(meta_c);
            uint32_t e2 = (meta_c >> (8U + deq_chunk)) & 1U;
            uint32_t e3_lo = (meta_c >> (16U + 2U * deq_chunk)) & 1U;
            uint32_t e3_hi = (meta_c >> (17U + 2U * deq_chunk)) & 1U;
            uint16_t sc_lo = sl1 - static_cast<uint16_t>((e2 + e3_lo) << 7);
            uint16_t sc_hi = sl1 - static_cast<uint16_t>((e2 + e3_hi) << 7);
            uint32_t sc_lo_x2 = sc_lo | (static_cast<uint32_t>(sc_lo) << 16);
            uint32_t sc_hi_x2 = sc_hi | (static_cast<uint32_t>(sc_hi) << 16);
            uint4 v;
            v.x = cmp_mul_bf16x2(s_qlut[pay_w & 0xFFU], sc_lo_x2);
            v.y = cmp_mul_bf16x2(s_qlut[(pay_w >> 8) & 0xFFU], sc_lo_x2);
            v.z = cmp_mul_bf16x2(s_qlut[(pay_w >> 16) & 0xFFU], sc_hi_x2);
            v.w = cmp_mul_bf16x2(s_qlut[(pay_w >> 24) & 0xFFU], sc_hi_x2);
            smem.main.sB_bf16[c][deq_chunk ^ (c & 7)] = v;
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            int chunk_base = k_step * 2;
            uint32_t b_frag[WARP_N_TILES][2];
            #pragma unroll
            for (int n_pair = 0; n_pair < (WARP_N_TILES / 2); ++n_pair) {
                int c_row = wx * (WARP_N_TILES * 8) + n_pair * 16 + ((lane & 16) ? 8 : 0) + (lane & 7);
                int c_chk = chunk_base + ((lane >> 3) & 1);
                uint32_t b4[4];
                cmp_ldmatrix_m8n8_x4(b4, &smem.main.sB_bf16[c_row][c_chk ^ (c_row & 7)]);
                b_frag[n_pair * 2][0] = b4[0];
                b_frag[n_pair * 2][1] = b4[1];
                b_frag[n_pair * 2 + 1][0] = b4[2];
                b_frag[n_pair * 2 + 1][1] = b4[3];
            }

            #pragma unroll
            for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
                int a_row = wy * (WARP_M_TILES * 16) + m_sub * 16 + ((lane & 8) ? 8 : 0) + (lane & 7);
                int a_chk = chunk_base + ((lane >> 4) & 1);
                uint32_t a_frag[4];
                cmp_ldmatrix_m8n8_x4(a_frag, &smem.main.sA_bf16[a_row][a_chk ^ (a_row & 7)]);
                #pragma unroll
                for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                    cmp_mma_m16n8k16_bf16(acc[m_sub][n_sub], a_frag, b_frag[n_sub], acc[m_sub][n_sub]);
                }
            }
        }
        __syncthreads();
    }

    auto apply_epilogue = [](float v) -> float {
        if constexpr (EPILOGUE_ACT == 1) return cmp_silu(v);
        else if constexpr (EPILOGUE_ACT == 2) return cmp_gelu_tanh(v);
        else if constexpr (EPILOGUE_ACT == 3) return cmp_gelu_exact(v);
        else return v;
    };

    #pragma unroll
    for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
        int lm0 = wy * (WARP_M_TILES * 16) + m_sub * 16 + groupID;
        int lm1 = lm0 + 8;
        int64_t gm0 = m_cta + lm0;
        int64_t gm1 = m_cta + lm1;
        #pragma unroll
        for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
            int ln0 = wx * (WARP_N_TILES * 8) + n_sub * 8 + tid * 2;
            int ln1 = ln0 + 1;
            int64_t gn0 = n_cta + ln0;
            int64_t gn1 = n_cta + ln1;

            float b0 = (bias != nullptr && gn0 < N) ? to_float(bias[gn0]) : 0.0f;
            float b1 = (bias != nullptr && gn1 < N) ? to_float(bias[gn1]) : 0.0f;

            float v00 = apply_epilogue(acc[m_sub][n_sub][0] + b0);
            float v01 = apply_epilogue(acc[m_sub][n_sub][1] + b1);
            float v10 = apply_epilogue(acc[m_sub][n_sub][2] + b0);
            float v11 = apply_epilogue(acc[m_sub][n_sub][3] + b1);

            if constexpr (OUT_HIF4) {
                smem.s_out[lm0][ln0] = v00;
                smem.s_out[lm0][ln1] = v01;
                smem.s_out[lm1][ln0] = v10;
                smem.s_out[lm1][ln1] = v11;
            } else {
                if (gm0 < M && gn0 < N) C_out[gm0 * N + gn0] = from_float<OutT>(v00);
                if (gm0 < M && gn1 < N) C_out[gm0 * N + gn1] = from_float<OutT>(v01);
                if (gm1 < M && gn0 < N) C_out[gm1 * N + gn0] = from_float<OutT>(v10);
                if (gm1 < M && gn1 < N) C_out[gm1 * N + gn1] = from_float<OutT>(v11);
            }
        }
    }

    if constexpr (OUT_HIF4) {
        __syncthreads();
        constexpr int SUB_N_BLKS = BN_TILE / 64;  // 1 or 2
        const int64_t n_blk_base = static_cast<int64_t>(blockIdx.y) * SUB_N_BLKS;
        for (int r_local = warp_id; r_local < BM_TILE; r_local += NUM_WARPS) {
            int64_t gm = m_cta + r_local;
            if (gm < M) {
                #pragma unroll
                for (int nb = 0; nb < SUB_N_BLKS; ++nb) {
                    int64_t n_blk = n_blk_base + nb;
                    if (n_blk < N_blocks) {
                        int ln_base = nb * 64 + lane * 2;
                        int64_t gn0 = n_blk * 64 + lane * 2;
                        int64_t gn1 = gn0 + 1;
                        bool vn0 = (gn0 < N);
                        bool vn1 = (gn1 < N);
                        float y0 = vn0 ? smem.s_out[r_local][ln_base] : 0.0f;
                        float y1 = vn1 ? smem.s_out[r_local][ln_base + 1] : 0.0f;
                        uint64_t quad_idx = (static_cast<uint64_t>(gm) * static_cast<uint64_t>(N_blocks)
                                             + static_cast<uint64_t>(n_blk)) * 16ULL
                                            + static_cast<uint64_t>(lane >> 1);
                        uint32_t blk_meta = 0U;
                        uint8_t packed = warp_quantize_64_block(
                            y0, y1, vn0, vn1, stochastic_out, quad_idx, seed_out, nan_on_inf, blk_meta
                        );
                        int64_t blk_linear = gm * N_blocks + n_blk;
                        C_pay[blk_linear * 32 + lane] = packed;
                        if (lane == 0) C_meta[blk_linear] = blk_meta;
                    }
                }
            }
        }
    }
}

// =============================================================================
// 3. Holistic Paired-N GEMM(fc1) + SwiGLU + Direct HiF4 Quantize Kernel
// Computes Y_hif4 = Quant_HiF4(SiLU(X @ W_gate^T + b_gate) * (X @ W_up^T + b_up))
// where W_fc1 = [W_gate (H, K); W_up (H, K)] in a SINGLE kernel (zero [M, 2H] HBM!).
// =============================================================================
template <typename BiasT, int BM_TILE, int NUM_WARPS>
__global__ void hif4_fused_gemm_swiglu_quant_kernel(
    const uint8_t* __restrict__ A_pay,
    const uint32_t* __restrict__ A_meta,
    const uint8_t* __restrict__ W_pay,   // [2*H, K_blocks, 32]
    const uint32_t* __restrict__ W_meta, // [2*H, K_blocks]
    const BiasT* __restrict__ bias,      // [2*H] optional
    uint8_t* __restrict__ C_pay,         // [M, H_blocks, 32]
    uint32_t* __restrict__ C_meta,       // [M, H_blocks]
    int64_t M,
    int64_t H,
    int64_t K_blocks,
    int64_t H_blocks,
    bool stochastic_out,
    uint64_t seed_out,
    bool nan_on_inf
) {
    constexpr int BN_TILE = 64;
    constexpr int STAGES = 2;
    constexpr int PAY_STRIDE = 12;
    constexpr int WARPS_Y = (BM_TILE == 16) ? 1 : 4;
    constexpr int WARPS_X = NUM_WARPS / WARPS_Y;  // 2 for BM=64 (32/warp), 4 for BM=16
    constexpr int WARP_M_TILES = BM_TILE / (WARPS_Y * 16);  // 1
    constexpr int WARP_N_TILES = BN_TILE / (WARPS_X * 8);   // 4 for BM=64, 2 for BM=16

    struct MainSmem {
        uint32_t sA_pay[STAGES][BM_TILE][PAY_STRIDE];
        uint32_t sBg_pay[STAGES][BN_TILE][PAY_STRIDE];
        uint32_t sBu_pay[STAGES][BN_TILE][PAY_STRIDE];
        uint32_t sA_meta[STAGES][BM_TILE];
        uint32_t sBg_meta[STAGES][BN_TILE];
        uint32_t sBu_meta[STAGES][BN_TILE];
        uint4 sA_bf16[BM_TILE][8];
        uint4 sBg_bf16[BN_TILE][8];
        uint4 sBu_bf16[BN_TILE][8];
    };
    union SharedMem {
        MainSmem main;
        float s_out[BM_TILE][64];
    };
    __shared__ __align__(16) SharedMem smem;
    __shared__ uint32_t s_qlut[256];

    const int tid_cta = threadIdx.x;
    cmp_init_qlut(s_qlut, tid_cta, NUM_WARPS * 32);

    const int64_t m_cta = static_cast<int64_t>(blockIdx.x) * BM_TILE;
    const int64_t n_blk = static_cast<int64_t>(blockIdx.y);
    const int64_t n_cta = n_blk * BN_TILE;

    const int warp_id = tid_cta >> 5;
    const int lane = tid_cta & 31;
    const int wy = (WARPS_Y == 1) ? 0 : (warp_id / WARPS_X);
    const int wx = (WARPS_Y == 1) ? warp_id : (warp_id % WARPS_X);
    const int groupID = lane >> 2;
    const int tid = lane & 3;

    const int load_row = tid_cta >> 1;
    const int load_chunk = tid_cta & 1;

    auto issue_stage = [&](int stage, int64_t k_blk) {
        if (load_row < BM_TILE) {
            int64_t gm = m_cta + load_row;
            bool vm = (gm < M);
            int64_t safe_m = vm ? gm : 0;
            cmp_cp_async_cg_16_pred(
                &smem.main.sA_pay[stage][load_row][load_chunk * 4],
                A_pay + (safe_m * K_blocks + k_blk) * 32 + load_chunk * 16,
                vm
            );
            if (load_chunk == 0) {
                cmp_cp_async_ca_4_pred(&smem.main.sA_meta[stage][load_row], A_meta + (safe_m * K_blocks + k_blk), vm);
            }
        }
        if (load_row < BN_TILE) {
            int64_t gn = n_cta + load_row;
            bool vn = (gn < H);
            int64_t safe_g = vn ? gn : 0;
            int64_t safe_u = vn ? (H + gn) : H;
            cmp_cp_async_cg_16_pred(
                &smem.main.sBg_pay[stage][load_row][load_chunk * 4],
                W_pay + (safe_g * K_blocks + k_blk) * 32 + load_chunk * 16,
                vn
            );
            cmp_cp_async_cg_16_pred(
                &smem.main.sBu_pay[stage][load_row][load_chunk * 4],
                W_pay + (safe_u * K_blocks + k_blk) * 32 + load_chunk * 16,
                vn
            );
            if (load_chunk == 0) {
                cmp_cp_async_ca_4_pred(&smem.main.sBg_meta[stage][load_row], W_meta + (safe_g * K_blocks + k_blk), vn);
                cmp_cp_async_ca_4_pred(&smem.main.sBu_meta[stage][load_row], W_meta + (safe_u * K_blocks + k_blk), vn);
            }
        }
        cmp_cp_async_commit();
    };

    float acc_g[WARP_M_TILES][WARP_N_TILES][4];
    float acc_u[WARP_M_TILES][WARP_N_TILES][4];
    #pragma unroll
    for (int m = 0; m < WARP_M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < WARP_N_TILES; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc_g[m][n][i] = 0.0f;
                acc_u[m][n][i] = 0.0f;
            }

    if (K_blocks > 0) issue_stage(0, 0);

    const int deq_r_base = tid_cta >> 3;
    const int deq_chunk = tid_cta & 7;
    constexpr int DEQ_ROW_STEP = (NUM_WARPS * 32) / 8;

    for (int64_t k_blk = 0; k_blk < K_blocks; ++k_blk) {
        int cur = static_cast<int>(k_blk & 1LL);
        int nxt = cur ^ 1;
        if (k_blk + 1 < K_blocks) {
            issue_stage(nxt, k_blk + 1);
            cmp_cp_async_wait<1>();
        } else {
            cmp_cp_async_wait<0>();
        }
        __syncthreads();

        auto deq_tile = [&](const uint32_t pay_buf[][PAY_STRIDE], const uint32_t meta_buf[], uint4 bf_buf[][8], int rows_cnt) {
            #pragma unroll
            for (int r = deq_r_base; r < rows_cnt; r += DEQ_ROW_STEP) {
                uint32_t pay_w = pay_buf[r][deq_chunk];
                uint32_t meta_r = meta_buf[r];
                uint16_t sl1 = e6m2_to_bf16_bits(meta_r);
                uint32_t e2 = (meta_r >> (8U + deq_chunk)) & 1U;
                uint32_t e3_lo = (meta_r >> (16U + 2U * deq_chunk)) & 1U;
                uint32_t e3_hi = (meta_r >> (17U + 2U * deq_chunk)) & 1U;
                uint16_t sc_lo = sl1 - static_cast<uint16_t>((e2 + e3_lo) << 7);
                uint16_t sc_hi = sl1 - static_cast<uint16_t>((e2 + e3_hi) << 7);
                uint32_t sc_lo_x2 = sc_lo | (static_cast<uint32_t>(sc_lo) << 16);
                uint32_t sc_hi_x2 = sc_hi | (static_cast<uint32_t>(sc_hi) << 16);
                uint4 v;
                v.x = cmp_mul_bf16x2(s_qlut[pay_w & 0xFFU], sc_lo_x2);
                v.y = cmp_mul_bf16x2(s_qlut[(pay_w >> 8) & 0xFFU], sc_lo_x2);
                v.z = cmp_mul_bf16x2(s_qlut[(pay_w >> 16) & 0xFFU], sc_hi_x2);
                v.w = cmp_mul_bf16x2(s_qlut[(pay_w >> 24) & 0xFFU], sc_hi_x2);
                bf_buf[r][deq_chunk ^ (r & 7)] = v;
            }
        };

        deq_tile(smem.main.sA_pay[cur], smem.main.sA_meta[cur], smem.main.sA_bf16, BM_TILE);
        deq_tile(smem.main.sBg_pay[cur], smem.main.sBg_meta[cur], smem.main.sBg_bf16, BN_TILE);
        deq_tile(smem.main.sBu_pay[cur], smem.main.sBu_meta[cur], smem.main.sBu_bf16, BN_TILE);
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            int chunk_base = k_step * 2;
            uint32_t bg_frag[WARP_N_TILES][2];
            uint32_t bu_frag[WARP_N_TILES][2];
            #pragma unroll
            for (int n_pair = 0; n_pair < (WARP_N_TILES / 2); ++n_pair) {
                int c_row = wx * (WARP_N_TILES * 8) + n_pair * 16 + ((lane & 16) ? 8 : 0) + (lane & 7);
                int c_chk = chunk_base + ((lane >> 3) & 1);
                uint32_t b4g[4], b4u[4];
                cmp_ldmatrix_m8n8_x4(b4g, &smem.main.sBg_bf16[c_row][c_chk ^ (c_row & 7)]);
                cmp_ldmatrix_m8n8_x4(b4u, &smem.main.sBu_bf16[c_row][c_chk ^ (c_row & 7)]);
                bg_frag[n_pair * 2][0] = b4g[0]; bg_frag[n_pair * 2][1] = b4g[1];
                bg_frag[n_pair * 2 + 1][0] = b4g[2]; bg_frag[n_pair * 2 + 1][1] = b4g[3];
                bu_frag[n_pair * 2][0] = b4u[0]; bu_frag[n_pair * 2][1] = b4u[1];
                bu_frag[n_pair * 2 + 1][0] = b4u[2]; bu_frag[n_pair * 2 + 1][1] = b4u[3];
            }

            #pragma unroll
            for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
                int a_row = wy * (WARP_M_TILES * 16) + m_sub * 16 + ((lane & 8) ? 8 : 0) + (lane & 7);
                int a_chk = chunk_base + ((lane >> 4) & 1);
                uint32_t a_frag[4];
                cmp_ldmatrix_m8n8_x4(a_frag, &smem.main.sA_bf16[a_row][a_chk ^ (a_row & 7)]);
                #pragma unroll
                for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                    cmp_mma_m16n8k16_bf16(acc_g[m_sub][n_sub], a_frag, bg_frag[n_sub], acc_g[m_sub][n_sub]);
                    cmp_mma_m16n8k16_bf16(acc_u[m_sub][n_sub], a_frag, bu_frag[n_sub], acc_u[m_sub][n_sub]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
        int lm0 = wy * (WARP_M_TILES * 16) + m_sub * 16 + groupID;
        int lm1 = lm0 + 8;
        #pragma unroll
        for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
            int ln0 = wx * (WARP_N_TILES * 8) + n_sub * 8 + tid * 2;
            int ln1 = ln0 + 1;
            int64_t gn0 = n_cta + ln0;
            int64_t gn1 = n_cta + ln1;

            float bg0 = (bias != nullptr && gn0 < H) ? to_float(bias[gn0]) : 0.0f;
            float bg1 = (bias != nullptr && gn1 < H) ? to_float(bias[gn1]) : 0.0f;
            float bu0 = (bias != nullptr && gn0 < H) ? to_float(bias[H + gn0]) : 0.0f;
            float bu1 = (bias != nullptr && gn1 < H) ? to_float(bias[H + gn1]) : 0.0f;

            smem.s_out[lm0][ln0] = cmp_silu(acc_g[m_sub][n_sub][0] + bg0) * (acc_u[m_sub][n_sub][0] + bu0);
            smem.s_out[lm0][ln1] = cmp_silu(acc_g[m_sub][n_sub][1] + bg1) * (acc_u[m_sub][n_sub][1] + bu1);
            smem.s_out[lm1][ln0] = cmp_silu(acc_g[m_sub][n_sub][2] + bg0) * (acc_u[m_sub][n_sub][2] + bu0);
            smem.s_out[lm1][ln1] = cmp_silu(acc_g[m_sub][n_sub][3] + bg1) * (acc_u[m_sub][n_sub][3] + bu1);
        }
    }
    __syncthreads();

    const int64_t gn0 = n_cta + lane * 2;
    const int64_t gn1 = gn0 + 1;
    const bool vn0 = (gn0 < H);
    const bool vn1 = (gn1 < H);

    for (int r_local = warp_id; r_local < BM_TILE; r_local += NUM_WARPS) {
        int64_t gm = m_cta + r_local;
        if (gm < M) {
            float y0 = vn0 ? smem.s_out[r_local][lane * 2] : 0.0f;
            float y1 = vn1 ? smem.s_out[r_local][lane * 2 + 1] : 0.0f;
            uint64_t quad_idx = (static_cast<uint64_t>(gm) * static_cast<uint64_t>(H_blocks)
                                 + static_cast<uint64_t>(n_blk)) * 16ULL
                                + static_cast<uint64_t>(lane >> 1);
            uint32_t blk_meta = 0U;
            uint8_t packed = warp_quantize_64_block(
                y0, y1, vn0, vn1, stochastic_out, quad_idx, seed_out, nan_on_inf, blk_meta
            );
            int64_t blk_linear = gm * H_blocks + n_blk;
            C_pay[blk_linear * 32 + lane] = packed;
            if (lane == 0) C_meta[blk_linear] = blk_meta;
        }
    }
}

// =============================================================================
// 4. Fused RHT64 + HiF4 Quantize (and Fused RHT64 + Transpose + HiF4 Quantize)
// =============================================================================
template <typename T, int WARPS_PER_CTA>
__global__ void hif4_fused_rht_quant_kernel(
    const T* __restrict__ x,
    const float* __restrict__ signs,
    uint8_t* __restrict__ payload,
    uint32_t* __restrict__ meta,
    int64_t rows,
    int64_t cols,
    int64_t num_blocks,
    bool stochastic,
    uint64_t seed,
    bool nan_on_inf
) {
    __shared__ float s_rht[WARPS_PER_CTA][64];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const T* row_ptr = x + row * cols;
    const float s0 = signs[lane];
    const float s1 = signs[lane + 32];
    const int64_t blk_stride = static_cast<int64_t>(gridDim.y) * WARPS_PER_CTA;

    for (int64_t blk = static_cast<int64_t>(blockIdx.y) * WARPS_PER_CTA + warp_id;
         blk < num_blocks;
         blk += blk_stride) {
        const int64_t c0 = blk * 64 + lane;
        const int64_t c1 = c0 + 32;

        float e0 = (c0 < cols) ? to_float(row_ptr[c0]) * s0 : 0.0f;
        float e1 = (c1 < cols) ? to_float(row_ptr[c1]) * s1 : 0.0f;

        float t0 = e0 + e1;
        float t1 = e0 - e1;
        e0 = t0;
        e1 = t1;
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            float p0 = __shfl_xor_sync(0xFFFFFFFFU, e0, d);
            float p1 = __shfl_xor_sync(0xFFFFFFFFU, e1, d);
            bool neg = (lane & d) != 0;
            e0 = neg ? (p0 - e0) : (e0 + p0);
            e1 = neg ? (p1 - e1) : (e1 + p1);
        }

        s_rht[warp_id][lane] = e0 * 0.125f;
        s_rht[warp_id][lane + 32] = e1 * 0.125f;
        __syncwarp();

        float x0 = s_rht[warp_id][lane * 2];
        float x1 = s_rht[warp_id][lane * 2 + 1];

        uint64_t quad_idx = (static_cast<uint64_t>(row) * static_cast<uint64_t>(num_blocks)
                             + static_cast<uint64_t>(blk)) * 16ULL
                            + static_cast<uint64_t>(lane >> 1);
        uint32_t blk_meta = 0U;
        uint8_t packed = warp_quantize_64_block(
            x0, x1, true, true, stochastic, quad_idx, seed, nan_on_inf, blk_meta
        );

        int64_t blk_linear = row * num_blocks + blk;
        payload[blk_linear * 32 + lane] = packed;
        if (lane == 0) meta[blk_linear] = blk_meta;
    }
}

template <typename T>
__global__ void hif4_fused_rht_quant_transpose_kernel(
    const T* __restrict__ x,
    const float* __restrict__ signs,
    uint8_t* __restrict__ payload_t,
    uint32_t* __restrict__ meta_t,
    int64_t R,
    int64_t C,
    int64_t num_r_blocks,
    bool stochastic,
    uint64_t seed,
    bool nan_on_inf
) {
    __shared__ float smem[32][65];
    const int64_t r_blk = static_cast<int64_t>(blockIdx.x);
    const int64_t r_base = r_blk * 64;
    const int64_t num_c_tiles = (C + 31) / 32;

    const int tid = threadIdx.x;
    const int load_c = tid & 31;
    const int load_r_grp = tid >> 5;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float s0 = signs[lane];
    const float s1 = signs[lane + 32];

    for (int64_t c_tile = static_cast<int64_t>(blockIdx.y);
         c_tile < num_c_tiles;
         c_tile += static_cast<int64_t>(gridDim.y)) {
        const int64_t c_base = c_tile * 32;
        const int64_t g_c = c_base + load_c;

        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int r_local = load_r_grp + iter * 8;
            int64_t g_r = r_base + r_local;
            float val = (g_r < R && g_c < C) ? to_float(x[g_r * C + g_c]) : 0.0f;
            smem[load_c][r_local] = val;
        }
        __syncthreads();

        #pragma unroll
        for (int c_step = 0; c_step < 4; ++c_step) {
            int c_local = warp_id + c_step * 8;
            int64_t c_global = c_base + c_local;
            if (c_global < C) {
                float e0 = smem[c_local][lane] * s0;
                float e1 = smem[c_local][lane + 32] * s1;
                float t0 = e0 + e1;
                float t1 = e0 - e1;
                e0 = t0; e1 = t1;
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) {
                    float p0 = __shfl_xor_sync(0xFFFFFFFFU, e0, d);
                    float p1 = __shfl_xor_sync(0xFFFFFFFFU, e1, d);
                    bool neg = (lane & d) != 0;
                    e0 = neg ? (p0 - e0) : (e0 + p0);
                    e1 = neg ? (p1 - e1) : (e1 + p1);
                }
                smem[c_local][lane] = e0 * 0.125f;
                smem[c_local][lane + 32] = e1 * 0.125f;
                __syncwarp();

                float x0 = smem[c_local][lane * 2];
                float x1 = smem[c_local][lane * 2 + 1];
                uint64_t quad_idx = (static_cast<uint64_t>(c_global) * static_cast<uint64_t>(num_r_blocks)
                                     + static_cast<uint64_t>(r_blk)) * 16ULL
                                    + static_cast<uint64_t>(lane >> 1);
                uint32_t blk_meta = 0U;
                uint8_t packed = warp_quantize_64_block(
                    x0, x1, true, true, stochastic, quad_idx, seed, nan_on_inf, blk_meta
                );
                int64_t blk_linear = c_global * num_r_blocks + r_blk;
                payload_t[blk_linear * 32 + lane] = packed;
                if (lane == 0) meta_t[blk_linear] = blk_meta;
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// Host Launchers
// =============================================================================
template <typename InT, typename OutT, PrologueKind PROLOGUE>
void dispatch_prologue_gemm(
    const InT* X, const InT* gamma, const uint8_t* B_pay, const uint32_t* B_meta,
    const OutT* bias, OutT* C, float* inv_rms_out,
    int64_t M, int64_t N, int64_t K, float eps,
    bool stochastic, uint64_t seed, bool nan_on_inf, int mode, cudaStream_t stream
) {
    if (M == 0 || N == 0) return;
    int64_t K_blocks = (K + 63) / 64;
    bool use_karatsuba = (mode == 1);
    if (M <= 48) {
        if (use_karatsuba) {
            dim3 block(128);
            dim3 grid(static_cast<unsigned int>((M + 15) / 16), static_cast<unsigned int>((N + 63) / 64));
            hif4_fused_prologue_gemm_kernel<InT, OutT, PROLOGUE, 16, 64, 4, true><<<grid, block, 0, stream>>>(
                X, gamma, B_pay, B_meta, bias, C, inv_rms_out, M, N, K, K_blocks, eps, stochastic, seed, nan_on_inf
            );
        } else {
            dim3 block(256);
            dim3 grid(static_cast<unsigned int>((M + 15) / 16), static_cast<unsigned int>((N + 127) / 128));
            hif4_fused_prologue_gemm_kernel<InT, OutT, PROLOGUE, 16, 128, 8, false><<<grid, block, 0, stream>>>(
                X, gamma, B_pay, B_meta, bias, C, inv_rms_out, M, N, K, K_blocks, eps, stochastic, seed, nan_on_inf
            );
        }
    } else {
        if (use_karatsuba) {
            dim3 block(256);
            dim3 grid(static_cast<unsigned int>((M + 63) / 64), static_cast<unsigned int>((N + 127) / 128));
            hif4_fused_prologue_gemm_kernel<InT, OutT, PROLOGUE, 64, 128, 8, true><<<grid, block, 0, stream>>>(
                X, gamma, B_pay, B_meta, bias, C, inv_rms_out, M, N, K, K_blocks, eps, stochastic, seed, nan_on_inf
            );
        } else {
            dim3 block(256);
            dim3 grid(static_cast<unsigned int>((M + 63) / 64), static_cast<unsigned int>((N + 127) / 128));
            hif4_fused_prologue_gemm_kernel<InT, OutT, PROLOGUE, 64, 128, 8, false><<<grid, block, 0, stream>>>(
                X, gamma, B_pay, B_meta, bias, C, inv_rms_out, M, N, K, K_blocks, eps, stochastic, seed, nan_on_inf
            );
        }
    }
}

template <typename InT, typename OutT>
void launch_hif4_fused_rmsnorm_gemm(
    const InT* X, const InT* gamma, const uint8_t* B_pay, const uint32_t* B_meta,
    const OutT* bias, OutT* C, float* inv_rms_out,
    int64_t M, int64_t N, int64_t K, float eps,
    bool stochastic, uint64_t seed, bool nan_on_inf, int mode, cudaStream_t stream
) {
    dispatch_prologue_gemm<InT, OutT, PrologueKind::RMSNORM>(
        X, gamma, B_pay, B_meta, bias, C, inv_rms_out, M, N, K, eps, stochastic, seed, nan_on_inf, mode, stream
    );
}

template <typename InT, typename OutT>
void launch_hif4_fused_swiglu_gemm(
    const InT* gate_up, const uint8_t* B_pay, const uint32_t* B_meta,
    const OutT* bias, OutT* C,
    int64_t M, int64_t N, int64_t H,
    bool stochastic, uint64_t seed, bool nan_on_inf, int mode, cudaStream_t stream
) {
    dispatch_prologue_gemm<InT, OutT, PrologueKind::SWIGLU>(
        gate_up, nullptr, B_pay, B_meta, bias, C, nullptr, M, N, H, 0.0f, stochastic, seed, nan_on_inf, mode, stream
    );
}

template <typename InT, typename OutT>
void launch_hif4_fused_gelu_gemm(
    const InT* X, const uint8_t* B_pay, const uint32_t* B_meta,
    const OutT* bias, OutT* C,
    int64_t M, int64_t N, int64_t K, bool approx_tanh,
    bool stochastic, uint64_t seed, bool nan_on_inf, int mode, cudaStream_t stream
) {
    if (approx_tanh) {
        dispatch_prologue_gemm<InT, OutT, PrologueKind::GELU_TANH>(
            X, nullptr, B_pay, B_meta, bias, C, nullptr, M, N, K, 0.0f, stochastic, seed, nan_on_inf, mode, stream
        );
    } else {
        dispatch_prologue_gemm<InT, OutT, PrologueKind::GELU_EXACT>(
            X, nullptr, B_pay, B_meta, bias, C, nullptr, M, N, K, 0.0f, stochastic, seed, nan_on_inf, mode, stream
        );
    }
}

template <typename InT, typename OutT>
void launch_hif4_fused_silu_gemm(
    const InT* X, const uint8_t* B_pay, const uint32_t* B_meta,
    const OutT* bias, OutT* C,
    int64_t M, int64_t N, int64_t K,
    bool stochastic, uint64_t seed, bool nan_on_inf, int mode, cudaStream_t stream
) {
    dispatch_prologue_gemm<InT, OutT, PrologueKind::SILU>(
        X, nullptr, B_pay, B_meta, bias, C, nullptr, M, N, K, 0.0f, stochastic, seed, nan_on_inf, mode, stream
    );
}

template <typename OutT>
void launch_hif4_fused_gemm_act(
    const uint8_t* A_pay, const uint32_t* A_meta,
    const uint8_t* B_pay, const uint32_t* B_meta,
    const OutT* bias, OutT* C_out, uint8_t* C_pay, uint32_t* C_meta,
    int64_t M, int64_t N, int64_t K_blocks,
    int act_kind, bool out_hif4, bool stochastic_out, uint64_t seed_out, bool nan_on_inf, cudaStream_t stream
) {
    if (M == 0 || N == 0) return;
    int64_t N_blocks = (N + 63) / 64;
    if (M <= 48) {
        dim3 block(128);
        dim3 grid(static_cast<unsigned int>((M + 15) / 16), static_cast<unsigned int>(N_blocks));
        #define LAUNCH_GA_16(ACT, OH) \
            hif4_fused_gemm_act_kernel<OutT, 16, 64, 4, ACT, OH><<<grid, block, 0, stream>>>( \
                A_pay, A_meta, B_pay, B_meta, bias, C_out, C_pay, C_meta, M, N, K_blocks, N_blocks, stochastic_out, seed_out, nan_on_inf)
        if (out_hif4) {
            if (act_kind == 1) LAUNCH_GA_16(1, true);
            else if (act_kind == 2) LAUNCH_GA_16(2, true);
            else if (act_kind == 3) LAUNCH_GA_16(3, true);
            else LAUNCH_GA_16(0, true);
        } else {
            if (act_kind == 1) LAUNCH_GA_16(1, false);
            else if (act_kind == 2) LAUNCH_GA_16(2, false);
            else if (act_kind == 3) LAUNCH_GA_16(3, false);
            else LAUNCH_GA_16(0, false);
        }
        #undef LAUNCH_GA_16
    } else {
        dim3 block(256);
        dim3 grid(static_cast<unsigned int>((M + 63) / 64), static_cast<unsigned int>((N + 127) / 128));
        #define LAUNCH_GA_64(ACT, OH) \
            hif4_fused_gemm_act_kernel<OutT, 64, 128, 8, ACT, OH><<<grid, block, 0, stream>>>( \
                A_pay, A_meta, B_pay, B_meta, bias, C_out, C_pay, C_meta, M, N, K_blocks, N_blocks, stochastic_out, seed_out, nan_on_inf)
        if (out_hif4) {
            if (act_kind == 1) LAUNCH_GA_64(1, true);
            else if (act_kind == 2) LAUNCH_GA_64(2, true);
            else if (act_kind == 3) LAUNCH_GA_64(3, true);
            else LAUNCH_GA_64(0, true);
        } else {
            if (act_kind == 1) LAUNCH_GA_64(1, false);
            else if (act_kind == 2) LAUNCH_GA_64(2, false);
            else if (act_kind == 3) LAUNCH_GA_64(3, false);
            else LAUNCH_GA_64(0, false);
        }
        #undef LAUNCH_GA_64
    }
}

template <typename BiasT>
void launch_hif4_fused_gemm_swiglu_quant(
    const uint8_t* A_pay, const uint32_t* A_meta,
    const uint8_t* W_pay, const uint32_t* W_meta,
    const BiasT* bias,
    uint8_t* C_pay, uint32_t* C_meta,
    int64_t M, int64_t H, int64_t K_blocks,
    bool stochastic_out, uint64_t seed_out, bool nan_on_inf, cudaStream_t stream
) {
    if (M == 0 || H == 0) return;
    int64_t H_blocks = (H + 63) / 64;
    if (M <= 48) {
        dim3 block(128);
        dim3 grid(static_cast<unsigned int>((M + 15) / 16), static_cast<unsigned int>(H_blocks));
        hif4_fused_gemm_swiglu_quant_kernel<BiasT, 16, 4><<<grid, block, 0, stream>>>(
            A_pay, A_meta, W_pay, W_meta, bias, C_pay, C_meta, M, H, K_blocks, H_blocks, stochastic_out, seed_out, nan_on_inf
        );
    } else {
        dim3 block(256);
        dim3 grid(static_cast<unsigned int>((M + 63) / 64), static_cast<unsigned int>(H_blocks));
        hif4_fused_gemm_swiglu_quant_kernel<BiasT, 64, 8><<<grid, block, 0, stream>>>(
            A_pay, A_meta, W_pay, W_meta, bias, C_pay, C_meta, M, H, K_blocks, H_blocks, stochastic_out, seed_out, nan_on_inf
        );
    }
}

template <typename T>
void launch_hif4_fused_rht_quant(
    const T* x, const float* signs, uint8_t* payload, uint32_t* meta,
    int64_t rows, int64_t cols, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
) {
    if (rows == 0 || cols == 0) return;
    constexpr int WARPS = 4;
    int64_t num_blocks = (cols + 63) / 64;
    int64_t grid_y = (num_blocks + WARPS - 1) / WARPS;
    if (grid_y > 65535) grid_y = 65535;
    dim3 block(WARPS * 32);
    dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(grid_y));
    hif4_fused_rht_quant_kernel<T, WARPS><<<grid, block, 0, stream>>>(
        x, signs, payload, meta, rows, cols, num_blocks, stochastic, seed, nan_on_inf
    );
}

template <typename T>
void launch_hif4_fused_rht_quant_transpose(
    const T* x, const float* signs, uint8_t* payload_t, uint32_t* meta_t,
    int64_t R, int64_t C, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
) {
    if (R == 0 || C == 0) return;
    int64_t num_r_blocks = (R + 63) / 64;
    int64_t num_c_tiles = (C + 31) / 32;
    if (num_c_tiles > 65535) num_c_tiles = 65535;
    dim3 block(256);
    dim3 grid(static_cast<unsigned int>(num_r_blocks), static_cast<unsigned int>(num_c_tiles));
    hif4_fused_rht_quant_transpose_kernel<T><<<grid, block, 0, stream>>>(
        x, signs, payload_t, meta_t, R, C, num_r_blocks, stochastic, seed, nan_on_inf
    );
}

#define INST_COMPOUND_SAME(T) \
    template void launch_hif4_fused_rmsnorm_gemm<T, T>(const T*, const T*, const uint8_t*, const uint32_t*, const T*, T*, float*, int64_t, int64_t, int64_t, float, bool, uint64_t, bool, int, cudaStream_t); \
    template void launch_hif4_fused_swiglu_gemm<T, T>(const T*, const uint8_t*, const uint32_t*, const T*, T*, int64_t, int64_t, int64_t, bool, uint64_t, bool, int, cudaStream_t); \
    template void launch_hif4_fused_gelu_gemm<T, T>(const T*, const uint8_t*, const uint32_t*, const T*, T*, int64_t, int64_t, int64_t, bool, bool, uint64_t, bool, int, cudaStream_t); \
    template void launch_hif4_fused_silu_gemm<T, T>(const T*, const uint8_t*, const uint32_t*, const T*, T*, int64_t, int64_t, int64_t, bool, uint64_t, bool, int, cudaStream_t); \
    template void launch_hif4_fused_gemm_act<T>(const uint8_t*, const uint32_t*, const uint8_t*, const uint32_t*, const T*, T*, uint8_t*, uint32_t*, int64_t, int64_t, int64_t, int, bool, bool, uint64_t, bool, cudaStream_t); \
    template void launch_hif4_fused_gemm_swiglu_quant<T>(const uint8_t*, const uint32_t*, const uint8_t*, const uint32_t*, const T*, uint8_t*, uint32_t*, int64_t, int64_t, int64_t, bool, uint64_t, bool, cudaStream_t); \
    template void launch_hif4_fused_rht_quant<T>(const T*, const float*, uint8_t*, uint32_t*, int64_t, int64_t, bool, uint64_t, bool, cudaStream_t); \
    template void launch_hif4_fused_rht_quant_transpose<T>(const T*, const float*, uint8_t*, uint32_t*, int64_t, int64_t, bool, uint64_t, bool, cudaStream_t);

INST_COMPOUND_SAME(float)
INST_COMPOUND_SAME(__nv_bfloat16)
INST_COMPOUND_SAME(__half)

}  // namespace hif4

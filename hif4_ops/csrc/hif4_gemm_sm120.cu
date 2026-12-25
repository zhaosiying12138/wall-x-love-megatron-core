#include "hif4_common.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace hif4 {

// -----------------------------------------------------------------------------
// Inline PTX helpers for SM120 (Blackwell) Tensor Cores & Async Shared Copies
// -----------------------------------------------------------------------------
__device__ __forceinline__ void cp_async_cg_16_pred(
    void* smem_dst,
    const void* gmem_src,
    bool pred
) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_size = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(dst_addr), "l"(gmem_src), "r"(src_size)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_ca_4_pred(
    void* smem_dst,
    const void* gmem_src,
    bool pred
) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_size = pred ? 4 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
        :
        : "r"(dst_addr), "l"(gmem_src), "r"(src_size)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void mma_m16n8k64_s4(
    int32_t* d,
    const uint32_t* a,
    const uint32_t* b,
    const int32_t* c
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}

__device__ __forceinline__ void ldmatrix_m8n8_x4(uint32_t* r, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float* d,
    const uint32_t* a,
    const uint32_t* b,
    const float* c
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

// -----------------------------------------------------------------------------
// Register-Only Base-7 Karatsuba LUTs (zero local/stack array indexing!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint64_t select_kA0(uint32_t sh) {
    return (sh == 0U) ? 0x0123def00fed3210ULL
         : ((sh == 1U) ? 0x02df13e00e31fd20ULL : 0x0d1e2f3003f2e1d0ULL);
}
__device__ __forceinline__ uint64_t select_kA1(uint32_t sh) {
    return (sh == 0U) ? 0xffff000011110000ULL
         : ((sh == 1U) ? 0xeeffff0022111100ULL : 0xcddeeff043322110ULL);
}
__device__ __forceinline__ uint64_t select_kAS(uint32_t sh) {
    return (sh == 0U) ? 0xf012def010fe3210ULL
         : ((sh == 1U) ? 0xe0ce02e020420e20ULL : 0xcaec0e20462402e0ULL);
}

__device__ __forceinline__ void unpack_karatsuba_reg_s4(
    uint32_t word,
    uint32_t sh_lo,
    uint32_t sh_hi,
    uint32_t& w0,
    uint32_t& w1,
    uint32_t& ws
) {
    const uint64_t l0_lo = select_kA0(sh_lo), l1_lo = select_kA1(sh_lo), ls_lo = select_kAS(sh_lo);
    const uint64_t l0_hi = select_kA0(sh_hi), l1_hi = select_kA1(sh_hi), ls_hi = select_kAS(sh_hi);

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
    w0 = out0;
    w1 = out1;
    ws = outs;
}

__device__ __forceinline__ void extract_k32_shifts(
    uint32_t meta,
    int half_idx,
    int tid,
    uint32_t& sh_lo,
    uint32_t& sh_hi
) {
    uint32_t j = static_cast<uint32_t>(half_idx * 4 + tid);
    uint32_t e2 = (meta >> (8U + j)) & 1U;
    uint32_t e3_lo = (meta >> (16U + 2U * j)) & 1U;
    uint32_t e3_hi = (meta >> (17U + 2U * j)) & 1U;
    sh_lo = 2U - (e2 + e3_lo);
    sh_hi = 2U - (e2 + e3_hi);
}

// =============================================================================
// PATH A: Exact Karatsuba 3-MMA SM120 s4 Tensor Core GEMM (m16n8k64)
// Zero stack spills, register-only Karatsuba LUT, 3-stage cp.async
// =============================================================================
template <typename OutT, int BM_TILE, int BN_TILE, int NUM_WARPS, int STAGES>
__global__ void hif4_gemm_s4_karatsuba_kernel(
    const uint8_t* __restrict__ A_pay,
    const uint32_t* __restrict__ A_meta,
    const uint8_t* __restrict__ B_pay,
    const uint32_t* __restrict__ B_meta,
    const OutT* __restrict__ bias,
    OutT* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K_blocks,
    int64_t batch_stride_A_pay,
    int64_t batch_stride_A_meta,
    int64_t batch_stride_B_pay,
    int64_t batch_stride_B_meta,
    int64_t batch_stride_C
) {
    constexpr int PAY_STRIDE = 12;
    constexpr int WARPS_Y = (BM_TILE == 16) ? 1 : 2;
    constexpr int WARPS_X = NUM_WARPS / WARPS_Y;
    constexpr int WARP_M_TILES = BM_TILE / (WARPS_Y * 16);
    constexpr int WARP_N_TILES = BN_TILE / (WARPS_X * 8);

    __shared__ __align__(16) uint32_t sA_pay[STAGES][BM_TILE][PAY_STRIDE];
    __shared__ __align__(16) uint32_t sB_pay[STAGES][BN_TILE][PAY_STRIDE];
    __shared__ __align__(16) uint32_t sA_meta[STAGES][BM_TILE];
    __shared__ __align__(16) uint32_t sB_meta[STAGES][BN_TILE];

    const int64_t batch_id = static_cast<int64_t>(blockIdx.z);
    const int64_t m_cta = static_cast<int64_t>(blockIdx.x) * BM_TILE;
    const int64_t n_cta = static_cast<int64_t>(blockIdx.y) * BN_TILE;

    const uint8_t* A_pay_b = A_pay + batch_id * batch_stride_A_pay;
    const uint32_t* A_meta_b = A_meta + batch_id * batch_stride_A_meta;
    const uint8_t* B_pay_b = B_pay + batch_id * batch_stride_B_pay;
    const uint32_t* B_meta_b = B_meta + batch_id * batch_stride_B_meta;
    OutT* C_b = C + batch_id * batch_stride_C;

    const int tid_cta = threadIdx.x;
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
            cp_async_cg_16_pred(
                &sA_pay[stage][load_row][load_chunk * 4],
                A_pay_b + (safe_m * K_blocks + k_blk) * 32 + load_chunk * 16,
                vm
            );
            if (load_chunk == 0) {
                cp_async_ca_4_pred(&sA_meta[stage][load_row], A_meta_b + (safe_m * K_blocks + k_blk), vm);
            }
        }
        if (load_row < BN_TILE) {
            int64_t gn = n_cta + load_row;
            bool vn = (gn < N);
            int64_t safe_n = vn ? gn : 0;
            cp_async_cg_16_pred(
                &sB_pay[stage][load_row][load_chunk * 4],
                B_pay_b + (safe_n * K_blocks + k_blk) * 32 + load_chunk * 16,
                vn
            );
            if (load_chunk == 0) {
                cp_async_ca_4_pred(&sB_meta[stage][load_row], B_meta_b + (safe_n * K_blocks + k_blk), vn);
            }
        }
        cp_async_commit();
    };

    float acc[WARP_M_TILES][WARP_N_TILES][4];
    #pragma unroll
    for (int m = 0; m < WARP_M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < WARP_N_TILES; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < K_blocks) issue_stage(s, s);
    }

    constexpr float kInv256 = 1.0f / 256.0f;

    for (int64_t k_blk = 0; k_blk < K_blocks; ++k_blk) {
        int cur = static_cast<int>(k_blk % STAGES);
        int64_t next_k = k_blk + (STAGES - 1);
        if (next_k < K_blocks) {
            issue_stage(static_cast<int>(next_k % STAGES), next_k);
            cp_async_wait<STAGES - 1>();
        } else {
            int rem = static_cast<int>(K_blocks - 1 - k_blk);
            if (rem >= 1) cp_async_wait<1>();
            else cp_async_wait<0>();
        }
        __syncthreads();

        uint32_t b_w0[WARP_N_TILES][2], b_w1[WARP_N_TILES][2], b_ws[WARP_N_TILES][2];
        float sB_l1[WARP_N_TILES][2];
        #pragma unroll
        for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
            int c_idx = wx * (WARP_N_TILES * 8) + n_sub * 8 + groupID;
            uint32_t meta_b = sB_meta[cur][c_idx];
            uint32_t sh0_lo, sh0_hi, sh1_lo, sh1_hi;
            extract_k32_shifts(meta_b, 0, tid, sh0_lo, sh0_hi);
            extract_k32_shifts(meta_b, 1, tid, sh1_lo, sh1_hi);
            unpack_karatsuba_reg_s4(sB_pay[cur][c_idx][tid], sh0_lo, sh0_hi, b_w0[n_sub][0], b_w1[n_sub][0], b_ws[n_sub][0]);
            unpack_karatsuba_reg_s4(sB_pay[cur][c_idx][4 + tid], sh1_lo, sh1_hi, b_w0[n_sub][1], b_w1[n_sub][1], b_ws[n_sub][1]);

            int c0 = wx * (WARP_N_TILES * 8) + n_sub * 8 + tid * 2;
            sB_l1[n_sub][0] = e6m2_to_float(sB_meta[cur][c0]);
            sB_l1[n_sub][1] = e6m2_to_float(sB_meta[cur][c0 + 1]);
        }

        #pragma unroll
        for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
            int r0 = wy * (WARP_M_TILES * 16) + m_sub * 16 + groupID;
            int r1 = r0 + 8;
            uint32_t meta_a0 = sA_meta[cur][r0];
            uint32_t meta_a1 = sA_meta[cur][r1];

            uint32_t a_w0[4], a_w1[4], a_ws[4];
            uint32_t sh0_lo, sh0_hi, sh1_lo, sh1_hi;

            extract_k32_shifts(meta_a0, 0, tid, sh0_lo, sh0_hi);
            extract_k32_shifts(meta_a0, 1, tid, sh1_lo, sh1_hi);
            unpack_karatsuba_reg_s4(sA_pay[cur][r0][tid], sh0_lo, sh0_hi, a_w0[0], a_w1[0], a_ws[0]);
            unpack_karatsuba_reg_s4(sA_pay[cur][r0][4 + tid], sh1_lo, sh1_hi, a_w0[2], a_w1[2], a_ws[2]);

            extract_k32_shifts(meta_a1, 0, tid, sh0_lo, sh0_hi);
            extract_k32_shifts(meta_a1, 1, tid, sh1_lo, sh1_hi);
            unpack_karatsuba_reg_s4(sA_pay[cur][r1][tid], sh0_lo, sh0_hi, a_w0[1], a_w1[1], a_ws[1]);
            unpack_karatsuba_reg_s4(sA_pay[cur][r1][4 + tid], sh1_lo, sh1_hi, a_w0[3], a_w1[3], a_ws[3]);

            float sA0_scaled = e6m2_to_float(meta_a0) * kInv256;
            float sA1_scaled = e6m2_to_float(meta_a1) * kInv256;

            #pragma unroll
            for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                int32_t p00[4] = {0, 0, 0, 0};
                int32_t p11[4] = {0, 0, 0, 0};
                int32_t pss[4] = {0, 0, 0, 0};

                mma_m16n8k64_s4(p00, a_w0, b_w0[n_sub], p00);
                mma_m16n8k64_s4(p11, a_w1, b_w1[n_sub], p11);
                mma_m16n8k64_s4(pss, a_ws, b_ws[n_sub], pss);

                int32_t d0 = -6 * p00[0] + 7 * pss[0] + 42 * p11[0];
                int32_t d1 = -6 * p00[1] + 7 * pss[1] + 42 * p11[1];
                int32_t d2 = -6 * p00[2] + 7 * pss[2] + 42 * p11[2];
                int32_t d3 = -6 * p00[3] + 7 * pss[3] + 42 * p11[3];

                float sB0 = sB_l1[n_sub][0];
                float sB1 = sB_l1[n_sub][1];

                acc[m_sub][n_sub][0] += (sA0_scaled * sB0) * __int2float_rn(d0);
                acc[m_sub][n_sub][1] += (sA0_scaled * sB1) * __int2float_rn(d1);
                acc[m_sub][n_sub][2] += (sA1_scaled * sB0) * __int2float_rn(d2);
                acc[m_sub][n_sub][3] += (sA1_scaled * sB1) * __int2float_rn(d3);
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

            if (gm0 < M && gn0 < N) C_b[gm0 * N + gn0] = from_float<OutT>(acc[m_sub][n_sub][0] + b0);
            if (gm0 < M && gn1 < N) C_b[gm0 * N + gn1] = from_float<OutT>(acc[m_sub][n_sub][1] + b1);
            if (gm1 < M && gn0 < N) C_b[gm1 * N + gn0] = from_float<OutT>(acc[m_sub][n_sub][2] + b0);
            if (gm1 < M && gn1 < N) C_b[gm1 * N + gn1] = from_float<OutT>(acc[m_sub][n_sub][3] + b1);
        }
    }
}

// =============================================================================
// PATH B: Low-Register SMEM Byte-LUT + __hmul2 + SM120 BF16 Tensor Core GEMM
// =============================================================================
__device__ __forceinline__ uint32_t mul_bf16x2_bits(uint32_t q_x2, uint32_t scale_x2) {
    __nv_bfloat162 out = __hmul2(
        *reinterpret_cast<const __nv_bfloat162*>(&q_x2),
        *reinterpret_cast<const __nv_bfloat162*>(&scale_x2)
    );
    return *reinterpret_cast<const uint32_t*>(&out);
}

__device__ __forceinline__ uint32_t get_byte_scale_bf16x2(uint32_t meta, uint16_t s_l1_bf16, int k_step, int tid, int half16) {
    uint32_t j2 = static_cast<uint32_t>(k_step * 2 + half16);
    uint32_t k3 = static_cast<uint32_t>(k_step * 4 + half16 * 2 + (tid >> 1));
    uint32_t s_micro = ((meta >> (8U + j2)) & 1U) + ((meta >> (16U + k3)) & 1U);
    uint16_t sc = s_l1_bf16 - static_cast<uint16_t>(s_micro << 7);
    return static_cast<uint32_t>(sc) | (static_cast<uint32_t>(sc) << 16);
}

template <typename OutT, int BM_TILE, int BN_TILE, int NUM_WARPS, int STAGES>
__global__ void hif4_gemm_bf16_tc_ldmatrix_kernel(
    const uint8_t* __restrict__ A_pay,
    const uint32_t* __restrict__ A_meta,
    const uint8_t* __restrict__ B_pay,
    const uint32_t* __restrict__ B_meta,
    const OutT* __restrict__ bias,
    OutT* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K_blocks,
    int64_t batch_stride_A_pay,
    int64_t batch_stride_A_meta,
    int64_t batch_stride_B_pay,
    int64_t batch_stride_B_meta,
    int64_t batch_stride_C
) {
    constexpr int PAY_STRIDE = 12;
    constexpr int WARPS_Y = 2;
    constexpr int WARPS_X = NUM_WARPS / WARPS_Y;  // 4
    constexpr int WARP_M_TILES = BM_TILE / (WARPS_Y * 16);  // 2
    constexpr int WARP_N_TILES = BN_TILE / (WARPS_X * 8);   // 4

    __shared__ __align__(16) uint32_t sA_pay[STAGES][BM_TILE][PAY_STRIDE];
    __shared__ __align__(16) uint32_t sB_pay[STAGES][BN_TILE][PAY_STRIDE];
    __shared__ __align__(16) uint32_t sA_meta[STAGES][BM_TILE];
    __shared__ __align__(16) uint32_t sB_meta[STAGES][BN_TILE];
    __shared__ __align__(16) uint4 sA_bf16[BM_TILE][8];   // 64x64 bf16 = 8192 bytes (XOR swizzled)
    __shared__ __align__(16) uint4 sB_bf16[BN_TILE][8];   // 128x64 bf16 = 16384 bytes (XOR swizzled)
    __shared__ uint32_t s_qlut[256];

    const int tid_cta = threadIdx.x;  // 0..255
    {
        constexpr uint64_t kLo = 0x3F403F003E800000ULL;
        constexpr uint64_t kHi = 0x3FE03FC03FA03F80ULL;
        uint32_t b = static_cast<uint32_t>(tid_cta);
        uint32_t n0 = b & 0x0FU, n1 = (b >> 4) & 0x0FU;
        uint32_t m0 = n0 & 0x7U, m1 = n1 & 0x7U;
        uint32_t bf0 = static_cast<uint32_t>((((m0 < 4U) ? kLo : kHi) >> ((m0 & 3U) * 16U)) & 0xFFFFU) | ((n0 & 0x8U) << 12);
        uint32_t bf1 = static_cast<uint32_t>((((m1 < 4U) ? kLo : kHi) >> ((m1 & 3U) * 16U)) & 0xFFFFU) | ((n1 & 0x8U) << 12);
        s_qlut[b] = bf0 | (bf1 << 16);
    }

    const int64_t batch_id = static_cast<int64_t>(blockIdx.z);
    const int64_t m_cta = static_cast<int64_t>(blockIdx.x) * BM_TILE;
    const int64_t n_cta = static_cast<int64_t>(blockIdx.y) * BN_TILE;

    const uint8_t* A_pay_b = A_pay + batch_id * batch_stride_A_pay;
    const uint32_t* A_meta_b = A_meta + batch_id * batch_stride_A_meta;
    const uint8_t* B_pay_b = B_pay + batch_id * batch_stride_B_pay;
    const uint32_t* B_meta_b = B_meta + batch_id * batch_stride_B_meta;
    OutT* C_b = C + batch_id * batch_stride_C;

    const int warp_id = tid_cta >> 5;
    const int lane = tid_cta & 31;
    const int wy = warp_id / WARPS_X;
    const int wx = warp_id % WARPS_X;
    const int groupID = lane >> 2;
    const int tid = lane & 3;

    const int load_row = tid_cta >> 1;
    const int load_chunk = tid_cta & 1;

    auto issue_stage = [&](int stage, int64_t k_blk) {
        if (load_row < BM_TILE) {
            int64_t gm = m_cta + load_row;
            bool vm = (gm < M);
            int64_t safe_m = vm ? gm : 0;
            cp_async_cg_16_pred(
                &sA_pay[stage][load_row][load_chunk * 4],
                A_pay_b + (safe_m * K_blocks + k_blk) * 32 + load_chunk * 16,
                vm
            );
            if (load_chunk == 0) {
                cp_async_ca_4_pred(&sA_meta[stage][load_row], A_meta_b + (safe_m * K_blocks + k_blk), vm);
            }
        }
        if (load_row < BN_TILE) {
            int64_t gn = n_cta + load_row;
            bool vn = (gn < N);
            int64_t safe_n = vn ? gn : 0;
            cp_async_cg_16_pred(
                &sB_pay[stage][load_row][load_chunk * 4],
                B_pay_b + (safe_n * K_blocks + k_blk) * 32 + load_chunk * 16,
                vn
            );
            if (load_chunk == 0) {
                cp_async_ca_4_pred(&sB_meta[stage][load_row], B_meta_b + (safe_n * K_blocks + k_blk), vn);
            }
        }
        cp_async_commit();
    };

    float acc[WARP_M_TILES][WARP_N_TILES][4];
    #pragma unroll
    for (int m = 0; m < WARP_M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < WARP_N_TILES; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < K_blocks) issue_stage(s, s);
    }

    const int deq_r_base = tid_cta >> 3;  // 0..31
    const int deq_chunk = tid_cta & 7;    // 0..7 (each chunk = 8 elements = 1 L2 subgroup!)

    for (int64_t k_blk = 0; k_blk < K_blocks; ++k_blk) {
        int cur = static_cast<int>(k_blk % STAGES);
        int64_t next_k = k_blk + (STAGES - 1);
        if (next_k < K_blocks) {
            issue_stage(static_cast<int>(next_k % STAGES), next_k);
            cp_async_wait<STAGES - 1>();
        } else {
            int rem = static_cast<int>(K_blocks - 1 - k_blk);
            if (rem >= 1) cp_async_wait<1>();
            else cp_async_wait<0>();
        }
        __syncthreads();

        // Collaborative 256-thread dequantization of A (2 passes) & B (4 passes) into XOR-swizzled BF16 SMEM
        #pragma unroll
        for (int p = 0; p < (BM_TILE / 32); ++p) {
            int r = p * 32 + deq_r_base;
            uint32_t pay_w = sA_pay[cur][r][deq_chunk];
            uint32_t meta_r = sA_meta[cur][r];
            uint16_t sl1 = e6m2_to_bf16_bits(meta_r);
            uint32_t e2 = (meta_r >> (8U + deq_chunk)) & 1U;
            uint32_t e3_lo = (meta_r >> (16U + 2U * deq_chunk)) & 1U;
            uint32_t e3_hi = (meta_r >> (17U + 2U * deq_chunk)) & 1U;
            uint16_t sc_lo = sl1 - static_cast<uint16_t>((e2 + e3_lo) << 7);
            uint16_t sc_hi = sl1 - static_cast<uint16_t>((e2 + e3_hi) << 7);
            uint32_t sc_lo_x2 = sc_lo | (static_cast<uint32_t>(sc_lo) << 16);
            uint32_t sc_hi_x2 = sc_hi | (static_cast<uint32_t>(sc_hi) << 16);
            uint4 v;
            v.x = mul_bf16x2_bits(s_qlut[pay_w & 0xFFU], sc_lo_x2);
            v.y = mul_bf16x2_bits(s_qlut[(pay_w >> 8) & 0xFFU], sc_lo_x2);
            v.z = mul_bf16x2_bits(s_qlut[(pay_w >> 16) & 0xFFU], sc_hi_x2);
            v.w = mul_bf16x2_bits(s_qlut[(pay_w >> 24) & 0xFFU], sc_hi_x2);
            sA_bf16[r][deq_chunk ^ (r & 7)] = v;
        }
        #pragma unroll
        for (int p = 0; p < (BN_TILE / 32); ++p) {
            int c = p * 32 + deq_r_base;
            uint32_t pay_w = sB_pay[cur][c][deq_chunk];
            uint32_t meta_c = sB_meta[cur][c];
            uint16_t sl1 = e6m2_to_bf16_bits(meta_c);
            uint32_t e2 = (meta_c >> (8U + deq_chunk)) & 1U;
            uint32_t e3_lo = (meta_c >> (16U + 2U * deq_chunk)) & 1U;
            uint32_t e3_hi = (meta_c >> (17U + 2U * deq_chunk)) & 1U;
            uint16_t sc_lo = sl1 - static_cast<uint16_t>((e2 + e3_lo) << 7);
            uint16_t sc_hi = sl1 - static_cast<uint16_t>((e2 + e3_hi) << 7);
            uint32_t sc_lo_x2 = sc_lo | (static_cast<uint32_t>(sc_lo) << 16);
            uint32_t sc_hi_x2 = sc_hi | (static_cast<uint32_t>(sc_hi) << 16);
            uint4 v;
            v.x = mul_bf16x2_bits(s_qlut[pay_w & 0xFFU], sc_lo_x2);
            v.y = mul_bf16x2_bits(s_qlut[(pay_w >> 8) & 0xFFU], sc_lo_x2);
            v.z = mul_bf16x2_bits(s_qlut[(pay_w >> 16) & 0xFFU], sc_hi_x2);
            v.w = mul_bf16x2_bits(s_qlut[(pay_w >> 24) & 0xFFU], sc_hi_x2);
            sB_bf16[c][deq_chunk ^ (c & 7)] = v;
        }
        __syncthreads();

        // Execute 4 k_steps using ldmatrix.x4 directly from conflict-free XOR-swizzled BF16 SMEM
        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            int chunk_base = k_step * 2;
            uint32_t b_frag[4][2];
            #pragma unroll
            for (int n_pair = 0; n_pair < (WARP_N_TILES / 2); ++n_pair) {
                int c_row = wx * (WARP_N_TILES * 8) + n_pair * 16 + ((lane & 16) ? 8 : 0) + (lane & 7);
                int c_chk = chunk_base + ((lane >> 3) & 1);
                uint32_t b4[4];
                ldmatrix_m8n8_x4(b4, &sB_bf16[c_row][c_chk ^ (c_row & 7)]);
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
                ldmatrix_m8n8_x4(a_frag, &sA_bf16[a_row][a_chk ^ (a_row & 7)]);

                #pragma unroll
                for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                    mma_m16n8k16_bf16(acc[m_sub][n_sub], a_frag, b_frag[n_sub], acc[m_sub][n_sub]);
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

            if (gm0 < M && gn0 < N) C_b[gm0 * N + gn0] = from_float<OutT>(acc[m_sub][n_sub][0] + b0);
            if (gm0 < M && gn1 < N) C_b[gm0 * N + gn1] = from_float<OutT>(acc[m_sub][n_sub][1] + b1);
            if (gm1 < M && gn0 < N) C_b[gm1 * N + gn0] = from_float<OutT>(acc[m_sub][n_sub][2] + b0);
            if (gm1 < M && gn1 < N) C_b[gm1 * N + gn1] = from_float<OutT>(acc[m_sub][n_sub][3] + b1);
        }
    }
}

template <typename OutT, int BM_TILE, int BN_TILE, int NUM_WARPS, int STAGES>
__global__ void hif4_gemm_bf16_tc_kernel(
    const uint8_t* __restrict__ A_pay,
    const uint32_t* __restrict__ A_meta,
    const uint8_t* __restrict__ B_pay,
    const uint32_t* __restrict__ B_meta,
    const OutT* __restrict__ bias,
    OutT* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K_blocks,
    int64_t batch_stride_A_pay,
    int64_t batch_stride_A_meta,
    int64_t batch_stride_B_pay,
    int64_t batch_stride_B_meta,
    int64_t batch_stride_C
) {
    constexpr int PAY_STRIDE = 12;
    constexpr int WARPS_Y = (BM_TILE == 16) ? 1 : 2;
    constexpr int WARPS_X = NUM_WARPS / WARPS_Y;
    constexpr int WARP_M_TILES = BM_TILE / (WARPS_Y * 16);
    constexpr int WARP_N_TILES = BN_TILE / (WARPS_X * 8);

    __shared__ __align__(16) uint32_t sA_pay[STAGES][BM_TILE][PAY_STRIDE];
    __shared__ __align__(16) uint32_t sB_pay[STAGES][BN_TILE][PAY_STRIDE];
    __shared__ __align__(16) uint32_t sA_meta[STAGES][BM_TILE];
    __shared__ __align__(16) uint32_t sB_meta[STAGES][BN_TILE];
    __shared__ uint32_t s_qlut[256];  // 1 KB S1P2 byte -> bf16x2(z0/4, z1/4)

    const int tid_cta = threadIdx.x;
    for (int b = tid_cta; b < 256; b += NUM_WARPS * 32) {
        constexpr uint64_t kLo = 0x3F403F003E800000ULL;
        constexpr uint64_t kHi = 0x3FE03FC03FA03F80ULL;
        uint32_t n0 = static_cast<uint32_t>(b) & 0x0FU;
        uint32_t n1 = (static_cast<uint32_t>(b) >> 4) & 0x0FU;
        uint32_t m0 = n0 & 0x7U, m1 = n1 & 0x7U;
        uint32_t bf0 = static_cast<uint32_t>((((m0 < 4U) ? kLo : kHi) >> ((m0 & 3U) * 16U)) & 0xFFFFU) | ((n0 & 0x8U) << 12);
        uint32_t bf1 = static_cast<uint32_t>((((m1 < 4U) ? kLo : kHi) >> ((m1 & 3U) * 16U)) & 0xFFFFU) | ((n1 & 0x8U) << 12);
        s_qlut[b] = bf0 | (bf1 << 16);
    }

    const int64_t batch_id = static_cast<int64_t>(blockIdx.z);
    const int64_t m_cta = static_cast<int64_t>(blockIdx.x) * BM_TILE;
    const int64_t n_cta = static_cast<int64_t>(blockIdx.y) * BN_TILE;

    const uint8_t* A_pay_b = A_pay + batch_id * batch_stride_A_pay;
    const uint32_t* A_meta_b = A_meta + batch_id * batch_stride_A_meta;
    const uint8_t* B_pay_b = B_pay + batch_id * batch_stride_B_pay;
    const uint32_t* B_meta_b = B_meta + batch_id * batch_stride_B_meta;
    OutT* C_b = C + batch_id * batch_stride_C;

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
            cp_async_cg_16_pred(
                &sA_pay[stage][load_row][load_chunk * 4],
                A_pay_b + (safe_m * K_blocks + k_blk) * 32 + load_chunk * 16,
                vm
            );
            if (load_chunk == 0) {
                cp_async_ca_4_pred(&sA_meta[stage][load_row], A_meta_b + (safe_m * K_blocks + k_blk), vm);
            }
        }
        if (load_row < BN_TILE) {
            int64_t gn = n_cta + load_row;
            bool vn = (gn < N);
            int64_t safe_n = vn ? gn : 0;
            cp_async_cg_16_pred(
                &sB_pay[stage][load_row][load_chunk * 4],
                B_pay_b + (safe_n * K_blocks + k_blk) * 32 + load_chunk * 16,
                vn
            );
            if (load_chunk == 0) {
                cp_async_ca_4_pred(&sB_meta[stage][load_row], B_meta_b + (safe_n * K_blocks + k_blk), vn);
            }
        }
        cp_async_commit();
    };

    float acc[WARP_M_TILES][WARP_N_TILES][4];
    #pragma unroll
    for (int m = 0; m < WARP_M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < WARP_N_TILES; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < K_blocks) issue_stage(s, s);
    }

    const int tid_sh = tid * 8;

    for (int64_t k_blk = 0; k_blk < K_blocks; ++k_blk) {
        int cur = static_cast<int>(k_blk % STAGES);
        int64_t next_k = k_blk + (STAGES - 1);
        if (next_k < K_blocks) {
            issue_stage(static_cast<int>(next_k % STAGES), next_k);
            cp_async_wait<STAGES - 1>();
        } else {
            int rem = static_cast<int>(K_blocks - 1 - k_blk);
            if (rem >= 1) cp_async_wait<1>();
            else cp_async_wait<0>();
        }
        __syncthreads();

        // Cache only metadata in registers (8..16 regs total, avoiding register spill!)
        uint32_t a_meta_reg[WARP_M_TILES][2];
        uint16_t a_sl1_bf16[WARP_M_TILES][2];
        #pragma unroll
        for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
            int r0 = wy * (WARP_M_TILES * 16) + m_sub * 16 + groupID;
            int r1 = r0 + 8;
            a_meta_reg[m_sub][0] = sA_meta[cur][r0];
            a_meta_reg[m_sub][1] = sA_meta[cur][r1];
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

        #pragma unroll 1
        for (int k_step = 0; k_step < 4; ++k_step) {
            uint32_t b_bf16[WARP_N_TILES][2];
            #pragma unroll
            for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                int c0 = wx * (WARP_N_TILES * 8) + n_sub * 8 + groupID;
                uint2 bw = *reinterpret_cast<const uint2*>(&sB_pay[cur][c0][k_step * 2]);
                uint8_t byte_lo = static_cast<uint8_t>((bw.x >> tid_sh) & 0xFFU);
                uint8_t byte_hi = static_cast<uint8_t>((bw.y >> tid_sh) & 0xFFU);
                b_bf16[n_sub][0] = mul_bf16x2_bits(
                    s_qlut[byte_lo], get_byte_scale_bf16x2(b_meta_reg[n_sub], b_sl1_bf16[n_sub], k_step, tid, 0)
                );
                b_bf16[n_sub][1] = mul_bf16x2_bits(
                    s_qlut[byte_hi], get_byte_scale_bf16x2(b_meta_reg[n_sub], b_sl1_bf16[n_sub], k_step, tid, 1)
                );
            }

            #pragma unroll
            for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
                int r0 = wy * (WARP_M_TILES * 16) + m_sub * 16 + groupID;
                int r1 = r0 + 8;
                uint2 aw0 = *reinterpret_cast<const uint2*>(&sA_pay[cur][r0][k_step * 2]);
                uint2 aw1 = *reinterpret_cast<const uint2*>(&sA_pay[cur][r1][k_step * 2]);
                uint32_t a_bf16[4];
                a_bf16[0] = mul_bf16x2_bits(
                    s_qlut[(aw0.x >> tid_sh) & 0xFFU],
                    get_byte_scale_bf16x2(a_meta_reg[m_sub][0], a_sl1_bf16[m_sub][0], k_step, tid, 0)
                );
                a_bf16[1] = mul_bf16x2_bits(
                    s_qlut[(aw1.x >> tid_sh) & 0xFFU],
                    get_byte_scale_bf16x2(a_meta_reg[m_sub][1], a_sl1_bf16[m_sub][1], k_step, tid, 0)
                );
                a_bf16[2] = mul_bf16x2_bits(
                    s_qlut[(aw0.y >> tid_sh) & 0xFFU],
                    get_byte_scale_bf16x2(a_meta_reg[m_sub][0], a_sl1_bf16[m_sub][0], k_step, tid, 1)
                );
                a_bf16[3] = mul_bf16x2_bits(
                    s_qlut[(aw1.y >> tid_sh) & 0xFFU],
                    get_byte_scale_bf16x2(a_meta_reg[m_sub][1], a_sl1_bf16[m_sub][1], k_step, tid, 1)
                );

                #pragma unroll
                for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                    mma_m16n8k16_bf16(acc[m_sub][n_sub], a_bf16, b_bf16[n_sub], acc[m_sub][n_sub]);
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

            if (gm0 < M && gn0 < N) C_b[gm0 * N + gn0] = from_float<OutT>(acc[m_sub][n_sub][0] + b0);
            if (gm0 < M && gn1 < N) C_b[gm0 * N + gn1] = from_float<OutT>(acc[m_sub][n_sub][1] + b1);
            if (gm1 < M && gn0 < N) C_b[gm1 * N + gn0] = from_float<OutT>(acc[m_sub][n_sub][2] + b0);
            if (gm1 < M && gn1 < N) C_b[gm1 * N + gn1] = from_float<OutT>(acc[m_sub][n_sub][3] + b1);
        }
    }
}

// =============================================================================
// Host Dispatch Launcher
// =============================================================================
template <typename OutT>
void launch_hif4_gemm_sm120(
    const uint8_t* A_pay,
    const uint32_t* A_meta,
    const uint8_t* B_pay,
    const uint32_t* B_meta,
    const OutT* bias,
    OutT* C,
    int64_t batch,
    int64_t M,
    int64_t N,
    int64_t K_blocks,
    int64_t batch_stride_A_pay,
    int64_t batch_stride_A_meta,
    int64_t batch_stride_B_pay,
    int64_t batch_stride_B_meta,
    int64_t batch_stride_C,
    int mode,
    cudaStream_t stream
) {
    if (batch == 0 || M == 0 || N == 0) return;

    int chosen_mode = mode;
    if (chosen_mode == 0) {
        chosen_mode = 2;
    }

    constexpr int64_t kMaxBatchPerLaunch = 65535;
    for (int64_t b0 = 0; b0 < batch; b0 += kMaxBatchPerLaunch) {
        int64_t cur_batch = batch - b0;
        if (cur_batch > kMaxBatchPerLaunch) cur_batch = kMaxBatchPerLaunch;

        const uint8_t* A_pay_chunk = A_pay + b0 * batch_stride_A_pay;
        const uint32_t* A_meta_chunk = A_meta + b0 * batch_stride_A_meta;
        const uint8_t* B_pay_chunk = B_pay + b0 * batch_stride_B_pay;
        const uint32_t* B_meta_chunk = B_meta + b0 * batch_stride_B_meta;
        OutT* C_chunk = C + b0 * batch_stride_C;

        if (chosen_mode == 1) {
            if (M <= 48) {
                dim3 block(128);
                dim3 grid(
                    static_cast<unsigned int>((M + 15) / 16),
                    static_cast<unsigned int>((N + 63) / 64),
                    static_cast<unsigned int>(cur_batch)
                );
                hif4_gemm_s4_karatsuba_kernel<OutT, 16, 64, 4, 3><<<grid, block, 0, stream>>>(
                    A_pay_chunk, A_meta_chunk, B_pay_chunk, B_meta_chunk, bias, C_chunk,
                    M, N, K_blocks,
                    batch_stride_A_pay, batch_stride_A_meta,
                    batch_stride_B_pay, batch_stride_B_meta, batch_stride_C
                );
            } else {
                dim3 block(256);
                dim3 grid(
                    static_cast<unsigned int>((M + 63) / 64),
                    static_cast<unsigned int>((N + 127) / 128),
                    static_cast<unsigned int>(cur_batch)
                );
                hif4_gemm_s4_karatsuba_kernel<OutT, 64, 128, 8, 3><<<grid, block, 0, stream>>>(
                    A_pay_chunk, A_meta_chunk, B_pay_chunk, B_meta_chunk, bias, C_chunk,
                    M, N, K_blocks,
                    batch_stride_A_pay, batch_stride_A_meta,
                    batch_stride_B_pay, batch_stride_B_meta, batch_stride_C
                );
            }
        } else {
            if (M <= 48) {
                if (N <= 64) {
                    dim3 block(128);
                    dim3 grid(
                        static_cast<unsigned int>((M + 15) / 16),
                        static_cast<unsigned int>((N + 63) / 64),
                        static_cast<unsigned int>(cur_batch)
                    );
                    hif4_gemm_bf16_tc_kernel<OutT, 16, 64, 4, 3><<<grid, block, 0, stream>>>(
                        A_pay_chunk, A_meta_chunk, B_pay_chunk, B_meta_chunk, bias, C_chunk,
                        M, N, K_blocks,
                        batch_stride_A_pay, batch_stride_A_meta,
                        batch_stride_B_pay, batch_stride_B_meta, batch_stride_C
                    );
                } else {
                    dim3 block(256);
                    dim3 grid(
                        static_cast<unsigned int>((M + 15) / 16),
                        static_cast<unsigned int>((N + 127) / 128),
                        static_cast<unsigned int>(cur_batch)
                    );
                    hif4_gemm_bf16_tc_kernel<OutT, 16, 128, 8, 3><<<grid, block, 0, stream>>>(
                        A_pay_chunk, A_meta_chunk, B_pay_chunk, B_meta_chunk, bias, C_chunk,
                        M, N, K_blocks,
                        batch_stride_A_pay, batch_stride_A_meta,
                        batch_stride_B_pay, batch_stride_B_meta, batch_stride_C
                    );
                }
            } else {
                dim3 block(256);
                dim3 grid(
                    static_cast<unsigned int>((M + 63) / 64),
                    static_cast<unsigned int>((N + 127) / 128),
                    static_cast<unsigned int>(cur_batch)
                );
                hif4_gemm_bf16_tc_ldmatrix_kernel<OutT, 64, 128, 8, 2><<<grid, block, 0, stream>>>(
                    A_pay_chunk, A_meta_chunk, B_pay_chunk, B_meta_chunk, bias, C_chunk,
                    M, N, K_blocks,
                    batch_stride_A_pay, batch_stride_A_meta,
                    batch_stride_B_pay, batch_stride_B_meta, batch_stride_C
                );
            }
        }
    }
}

template void launch_hif4_gemm_sm120<float>(
    const uint8_t*, const uint32_t*, const uint8_t*, const uint32_t*, const float*, float*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int, cudaStream_t
);
template void launch_hif4_gemm_sm120<__nv_bfloat16>(
    const uint8_t*, const uint32_t*, const uint8_t*, const uint32_t*, const __nv_bfloat16*, __nv_bfloat16*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int, cudaStream_t
);
template void launch_hif4_gemm_sm120<__half>(
    const uint8_t*, const uint32_t*, const uint8_t*, const uint32_t*, const __half*, __half*,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int, cudaStream_t
);

}  // namespace hif4

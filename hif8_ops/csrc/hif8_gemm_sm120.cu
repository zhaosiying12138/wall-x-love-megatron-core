#include "hif8_common.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace hif8 {

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst_addr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_m8n8_x4(uint32_t* r, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float* d, const uint32_t* a, const uint32_t* b, const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

// -----------------------------------------------------------------------------
// SM120 HiF8 -> BF16 LUT Tensor Core GEMM (BM=64, BN=128, BK=32, 8 warps, ldmatrix.x4)
// Also instantiated for BM=16, BN=64/128 for small M <= 48.
// -----------------------------------------------------------------------------
template <typename OutT, int BM_TILE, int BN_TILE, int NUM_WARPS, bool K_ALIGNED_16>
__global__ void hif8_gemm_sm120_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const OutT* __restrict__ bias,
    OutT* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K,
    float out_scale,
    int64_t batch_stride_A,
    int64_t batch_stride_B,
    int64_t batch_stride_C
) {
    constexpr int BK = 32;
    constexpr int STAGES = 2;
    constexpr int HIF8_STRIDE = 48;  // 48B/row: 16B-aligned for cp.async (32B payload + 16B pad)
    constexpr int WARPS_Y = (BM_TILE == 16) ? 1 : 2;
    constexpr int WARPS_X = NUM_WARPS / WARPS_Y;
    constexpr int WARP_M_TILES = BM_TILE / (WARPS_Y * 16);
    constexpr int WARP_N_TILES = BN_TILE / (WARPS_X * 8);

    __shared__ __align__(16) uint8_t sA_hif8[STAGES][BM_TILE][HIF8_STRIDE];
    __shared__ __align__(16) uint8_t sB_hif8[STAGES][BN_TILE][HIF8_STRIDE];
    __shared__ __align__(16) uint4 sA_bf16[BM_TILE][4];   // 32 bf16 = 4 x uint4 (XOR swizzled)
    __shared__ __align__(16) uint4 sB_bf16[BN_TILE][4];
    __shared__ uint16_t s_lut[256];

    const int tid_cta = threadIdx.x;
    init_hif8_bf16_lut(s_lut, tid_cta, NUM_WARPS * 32);

    const int64_t batch_id = static_cast<int64_t>(blockIdx.z);
    const int64_t m_cta = static_cast<int64_t>(blockIdx.x) * BM_TILE;
    const int64_t n_cta = static_cast<int64_t>(blockIdx.y) * BN_TILE;

    const uint8_t* A_b = A + batch_id * batch_stride_A;
    const uint8_t* B_b = B + batch_id * batch_stride_B;
    OutT* C_b = C + batch_id * batch_stride_C;

    const int warp_id = tid_cta >> 5;
    const int lane = tid_cta & 31;
    const int wy = (WARPS_Y == 1) ? 0 : (warp_id / WARPS_X);
    const int wx = (WARPS_Y == 1) ? warp_id : (warp_id % WARPS_X);
    const int groupID = lane >> 2;
    const int tid = lane & 3;

    const int load_row = tid_cta >> 1;
    const int load_chunk = tid_cta & 1;

    auto issue_stage = [&](int stage, int64_t k_base) {
        if constexpr (K_ALIGNED_16) {
            if (load_row < BM_TILE) {
                int64_t gm = m_cta + load_row;
                int64_t gk = k_base + load_chunk * 16;
                bool valid = (gm < M) && (gk < K);
                const void* src = valid ? (A_b + gm * K + gk) : A_b;
                cp_async_cg_16_pred(&sA_hif8[stage][load_row][load_chunk * 16], src, valid);
            }
            if (load_row < BN_TILE) {
                int64_t gn = n_cta + load_row;
                int64_t gk = k_base + load_chunk * 16;
                bool valid = (gn < N) && (gk < K);
                const void* src = valid ? (B_b + gn * K + gk) : B_b;
                cp_async_cg_16_pred(&sB_hif8[stage][load_row][load_chunk * 16], src, valid);
            }
            cp_async_commit();
        } else {
            // Safe arbitrary-K load (zero-pads k >= K)
            const int num_threads = NUM_WARPS * 32;
            for (int idx = tid_cta; idx < BM_TILE * BK; idx += num_threads) {
                int r = idx / BK;
                int k = idx % BK;
                int64_t gm = m_cta + r;
                int64_t gk = k_base + k;
                sA_hif8[stage][r][k] = (gm < M && gk < K) ? A_b[gm * K + gk] : 0U;
            }
            for (int idx = tid_cta; idx < BN_TILE * BK; idx += num_threads) {
                int c = idx / BK;
                int k = idx % BK;
                int64_t gn = n_cta + c;
                int64_t gk = k_base + k;
                sB_hif8[stage][c][k] = (gn < N && gk < K) ? B_b[gn * K + gk] : 0U;
            }
        }
    };

    float acc[WARP_M_TILES][WARP_N_TILES][4];
    #pragma unroll
    for (int m = 0; m < WARP_M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < WARP_N_TILES; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;

    const int64_t num_k_tiles = (K + BK - 1) / BK;
    if (num_k_tiles > 0) {
        issue_stage(0, 0);
        if constexpr (!K_ALIGNED_16) __syncthreads();
    }

    const int deq_r_base = tid_cta >> 2;  // 0..63 (for 256 threads) or 0..31 (for 128 threads)
    const int deq_chunk = tid_cta & 3;    // 0..3 (each chunk = 8 HiF8 bytes = 8 bf16s = uint4)
    constexpr int DEQ_ROW_STEP = (NUM_WARPS * 32) / 4;

    auto decode_8_hif8 = [&](const uint8_t* ptr) -> uint4 {
        uint32_t w0 = *reinterpret_cast<const uint32_t*>(ptr);
        uint32_t w1 = *reinterpret_cast<const uint32_t*>(ptr + 4);
        uint4 v;
        v.x = static_cast<uint32_t>(s_lut[w0 & 0xFFU]) | (static_cast<uint32_t>(s_lut[(w0 >> 8) & 0xFFU]) << 16);
        v.y = static_cast<uint32_t>(s_lut[(w0 >> 16) & 0xFFU]) | (static_cast<uint32_t>(s_lut[(w0 >> 24) & 0xFFU]) << 16);
        v.z = static_cast<uint32_t>(s_lut[w1 & 0xFFU]) | (static_cast<uint32_t>(s_lut[(w1 >> 8) & 0xFFU]) << 16);
        v.w = static_cast<uint32_t>(s_lut[(w1 >> 16) & 0xFFU]) | (static_cast<uint32_t>(s_lut[(w1 >> 24) & 0xFFU]) << 16);
        return v;
    };

    for (int64_t k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        int cur = static_cast<int>(k_tile & 1LL);
        int nxt = cur ^ 1;
        if constexpr (K_ALIGNED_16) {
            if (k_tile + 1 < num_k_tiles) {
                issue_stage(nxt, (k_tile + 1) * BK);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        } else {
            if (k_tile + 1 < num_k_tiles) {
                issue_stage(nxt, (k_tile + 1) * BK);
            }
        }

        // Collaborative HiF8 -> BF16 LUT decode into XOR-swizzled SMEM
        #pragma unroll
        for (int r = deq_r_base; r < BM_TILE; r += DEQ_ROW_STEP) {
            sA_bf16[r][deq_chunk ^ (r & 3)] = decode_8_hif8(&sA_hif8[cur][r][deq_chunk * 8]);
        }
        #pragma unroll
        for (int c = deq_r_base; c < BN_TILE; c += DEQ_ROW_STEP) {
            sB_bf16[c][deq_chunk ^ (c & 3)] = decode_8_hif8(&sB_hif8[cur][c][deq_chunk * 8]);
        }
        __syncthreads();

        // Execute 2 k_steps (k=0..15, k=16..31) with ldmatrix.x4
        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int chunk_base = k_step * 2;
            uint32_t b_frag[WARP_N_TILES][2];
            #pragma unroll
            for (int n_pair = 0; n_pair < (WARP_N_TILES / 2); ++n_pair) {
                int c_row = wx * (WARP_N_TILES * 8) + n_pair * 16 + ((lane & 16) ? 8 : 0) + (lane & 7);
                int c_chk = chunk_base + ((lane >> 3) & 1);
                uint32_t b4[4];
                ldmatrix_m8n8_x4(b4, &sB_bf16[c_row][c_chk ^ (c_row & 3)]);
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
                ldmatrix_m8n8_x4(a_frag, &sA_bf16[a_row][a_chk ^ (a_row & 3)]);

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

            if (gm0 < M && gn0 < N) C_b[gm0 * N + gn0] = from_float<OutT>(acc[m_sub][n_sub][0] * out_scale + b0);
            if (gm0 < M && gn1 < N) C_b[gm0 * N + gn1] = from_float<OutT>(acc[m_sub][n_sub][1] * out_scale + b1);
            if (gm1 < M && gn0 < N) C_b[gm1 * N + gn0] = from_float<OutT>(acc[m_sub][n_sub][2] * out_scale + b0);
            if (gm1 < M && gn1 < N) C_b[gm1 * N + gn1] = from_float<OutT>(acc[m_sub][n_sub][3] * out_scale + b1);
        }
    }
}

template <typename OutT>
void launch_hif8_gemm_sm120(
    const uint8_t* A,
    const uint8_t* B,
    const OutT* bias,
    OutT* C,
    int64_t batch,
    int64_t M,
    int64_t N,
    int64_t K,
    float out_scale,
    int64_t batch_stride_A,
    int64_t batch_stride_B,
    int64_t batch_stride_C,
    cudaStream_t stream
) {
    if (batch == 0 || M == 0 || N == 0 || K == 0) return;
    bool aligned16 = ((K & 15LL) == 0LL);

    constexpr int64_t kMaxBatchPerLaunch = 65535;
    for (int64_t b0 = 0; b0 < batch; b0 += kMaxBatchPerLaunch) {
        int64_t cur_batch = batch - b0;
        if (cur_batch > kMaxBatchPerLaunch) cur_batch = kMaxBatchPerLaunch;
        const uint8_t* A_c = A + b0 * batch_stride_A;
        const uint8_t* B_c = B + b0 * batch_stride_B;
        OutT* C_c = C + b0 * batch_stride_C;

        if (M <= 48) {
            if (N <= 64) {
                dim3 block(128);
                dim3 grid(static_cast<unsigned int>((M + 15) / 16),
                          static_cast<unsigned int>((N + 63) / 64),
                          static_cast<unsigned int>(cur_batch));
                if (aligned16) {
                    hif8_gemm_sm120_kernel<OutT, 16, 64, 4, true><<<grid, block, 0, stream>>>(
                        A_c, B_c, bias, C_c, M, N, K, out_scale, batch_stride_A, batch_stride_B, batch_stride_C
                    );
                } else {
                    hif8_gemm_sm120_kernel<OutT, 16, 64, 4, false><<<grid, block, 0, stream>>>(
                        A_c, B_c, bias, C_c, M, N, K, out_scale, batch_stride_A, batch_stride_B, batch_stride_C
                    );
                }
            } else {
                dim3 block(256);
                dim3 grid(static_cast<unsigned int>((M + 15) / 16),
                          static_cast<unsigned int>((N + 127) / 128),
                          static_cast<unsigned int>(cur_batch));
                if (aligned16) {
                    hif8_gemm_sm120_kernel<OutT, 16, 128, 8, true><<<grid, block, 0, stream>>>(
                        A_c, B_c, bias, C_c, M, N, K, out_scale, batch_stride_A, batch_stride_B, batch_stride_C
                    );
                } else {
                    hif8_gemm_sm120_kernel<OutT, 16, 128, 8, false><<<grid, block, 0, stream>>>(
                        A_c, B_c, bias, C_c, M, N, K, out_scale, batch_stride_A, batch_stride_B, batch_stride_C
                    );
                }
            }
        } else {
            dim3 block(256);
            dim3 grid(static_cast<unsigned int>((M + 63) / 64),
                      static_cast<unsigned int>((N + 127) / 128),
                      static_cast<unsigned int>(cur_batch));
            if (aligned16) {
                hif8_gemm_sm120_kernel<OutT, 64, 128, 8, true><<<grid, block, 0, stream>>>(
                    A_c, B_c, bias, C_c, M, N, K, out_scale, batch_stride_A, batch_stride_B, batch_stride_C
                );
            } else {
                hif8_gemm_sm120_kernel<OutT, 64, 128, 8, false><<<grid, block, 0, stream>>>(
                    A_c, B_c, bias, C_c, M, N, K, out_scale, batch_stride_A, batch_stride_B, batch_stride_C
                );
            }
        }
    }
}

template void launch_hif8_gemm_sm120<float>(
    const uint8_t*, const uint8_t*, const float*, float*,
    int64_t, int64_t, int64_t, int64_t, float, int64_t, int64_t, int64_t, cudaStream_t
);
template void launch_hif8_gemm_sm120<__nv_bfloat16>(
    const uint8_t*, const uint8_t*, const __nv_bfloat16*, __nv_bfloat16*,
    int64_t, int64_t, int64_t, int64_t, float, int64_t, int64_t, int64_t, cudaStream_t
);
template void launch_hif8_gemm_sm120<__half>(
    const uint8_t*, const uint8_t*, const __half*, __half*,
    int64_t, int64_t, int64_t, int64_t, float, int64_t, int64_t, int64_t, cudaStream_t
);

}  // namespace hif8

#include "hif8_common.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace hif8 {

__device__ __forceinline__ float f8_warp_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFU, val, offset);
    }
    return val;
}

__device__ __forceinline__ float f8_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float f8_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float f8_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

__device__ __forceinline__ void f8_cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst_addr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void f8_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void f8_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void f8_ldmatrix_m8n8_x4(uint32_t* r, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void f8_mma_m16n8k16_bf16(float* d, const uint32_t* a, const uint32_t* b, const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

// =============================================================================
// 1. Fused RMSNorm + HiF8 Quantize & Backward
// =============================================================================
template <typename T, int NUM_WARPS>
__global__ void hif8_rmsnorm_quant_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    uint8_t* __restrict__ out,
    float* __restrict__ inv_rms_out,
    int64_t rows,
    int64_t cols,
    float eps,
    float inv_scale,
    RoundMode rmode,
    uint64_t seed,
    bool saturate
) {
    __shared__ float s_sum[NUM_WARPS];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_threads = NUM_WARPS * 32;
    const T* x_row = x + row * cols;

    float local_sq = 0.0f;
    for (int64_t c = tid; c < cols; c += num_threads) {
        float v = to_float(x_row[c]);
        local_sq += v * v;
    }
    local_sq = f8_warp_sum(local_sq);
    if (lane == 0) s_sum[warp_id] = local_sq;
    __syncthreads();

    if (warp_id == 0) {
        float tq = (lane < NUM_WARPS) ? s_sum[lane] : 0.0f;
        tq = f8_warp_sum(tq);
        if (lane == 0) {
            float inv_rms = rsqrtf(tq / static_cast<float>(cols) + eps);
            s_sum[0] = inv_rms;
            if (inv_rms_out != nullptr) inv_rms_out[row] = inv_rms;
        }
    }
    __syncthreads();

    const float inv_rms = s_sum[0];
    uint8_t* out_row = out + row * cols;
    for (int64_t c = tid; c < cols; c += num_threads) {
        float y = to_float(x_row[c]) * inv_rms * to_float(weight[c]) * inv_scale;
        float ru = 0.0f;
        if (rmode == RoundMode::SR || rmode == RoundMode::HYBRID) {
            int64_t idx = row * cols + c;
            uint4 r = philox_4x32_10(static_cast<uint64_t>(idx >> 2), seed);
            int lq = static_cast<int>(idx & 3LL);
            uint32_t rv = (lq == 0) ? r.x : ((lq == 1) ? r.y : ((lq == 2) ? r.z : r.w));
            ru = uint32_to_uniform01(rv);
        }
        out_row[c] = float_to_hif8(y, rmode, ru, saturate);
    }
}

template <typename T, int NUM_WARPS>
__global__ void hif8_rmsnorm_bwd_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const float* __restrict__ inv_rms,
    T* __restrict__ dx,
    float* __restrict__ d_weight_acc,
    int64_t rows,
    int64_t cols
) {
    __shared__ float s_dot[NUM_WARPS];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_threads = NUM_WARPS * 32;

    const T* dy_row = dy + row * cols;
    const T* x_row = x + row * cols;
    T* dx_row = dx + row * cols;
    const float r = inv_rms[row];

    float local_dot = 0.0f;
    for (int64_t c = tid; c < cols; c += num_threads) {
        local_dot += to_float(dy_row[c]) * to_float(weight[c]) * to_float(x_row[c]);
    }
    local_dot = f8_warp_sum(local_dot);
    if (lane == 0) s_dot[warp_id] = local_dot;
    __syncthreads();

    if (warp_id == 0) {
        float td = (lane < NUM_WARPS) ? s_dot[lane] : 0.0f;
        td = f8_warp_sum(td);
        if (lane == 0) s_dot[0] = td;
    }
    __syncthreads();

    const float mean_dot = (s_dot[0] * r * r) / static_cast<float>(cols);
    for (int64_t c = tid; c < cols; c += num_threads) {
        float g = to_float(dy_row[c]);
        float xv = to_float(x_row[c]);
        float w = to_float(weight[c]);
        dx_row[c] = from_float<T>(r * (g * w - xv * mean_dot));
        if (d_weight_acc != nullptr) atomicAdd(&d_weight_acc[c], g * xv * r);
    }
}

// =============================================================================
// 2. Fused SwiGLU + HiF8 Quantize & Backward
// =============================================================================
template <typename T>
__global__ void hif8_swiglu_quant_kernel(
    const T* __restrict__ x,
    uint8_t* __restrict__ out,
    int64_t rows,
    int64_t H,
    float inv_scale,
    RoundMode rmode,
    uint64_t seed,
    bool saturate
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const T* x_row = x + row * (2 * H);
    uint8_t* out_row = out + row * H;
    const int64_t col_stride = static_cast<int64_t>(gridDim.y) * blockDim.x;
    for (int64_t c = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
         c < H;
         c += col_stride) {
        float g = to_float(x_row[c]);
        float u = to_float(x_row[H + c]);
        float y = f8_silu(g) * u * inv_scale;
        float ru = 0.0f;
        if (rmode == RoundMode::SR || rmode == RoundMode::HYBRID) {
            int64_t idx = row * H + c;
            uint4 r = philox_4x32_10(static_cast<uint64_t>(idx >> 2), seed);
            int lq = static_cast<int>(idx & 3LL);
            uint32_t rv = (lq == 0) ? r.x : ((lq == 1) ? r.y : ((lq == 2) ? r.z : r.w));
            ru = uint32_to_uniform01(rv);
        }
        out_row[c] = float_to_hif8(y, rmode, ru, saturate);
    }
}

template <typename T>
__global__ void hif8_swiglu_bwd_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    T* __restrict__ dx,
    int64_t rows,
    int64_t H
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = rows * H;
    if (idx >= total) return;
    int64_t row = idx / H;
    int64_t col = idx % H;
    float d = to_float(dy[idx]);
    float gate = to_float(x[row * (2 * H) + col]);
    float up = to_float(x[row * (2 * H) + H + col]);
    float sig = 1.0f / (1.0f + expf(-gate));
    float silu_g = gate * sig;
    float d_silu = sig * (1.0f + gate * (1.0f - sig));
    dx[row * (2 * H) + col] = from_float<T>(d * up * d_silu);
    dx[row * (2 * H) + H + col] = from_float<T>(d * silu_g);
}

// =============================================================================
// 3. Holistic GEMM + Epilogue Activation (+ direct HiF8 quant output)
// Act: 0 = none, 1 = silu, 2 = gelu_tanh, 3 = gelu_exact
// =============================================================================
template <typename OutT, int BM_TILE, int BN_TILE, int NUM_WARPS, int EPILOGUE_ACT, bool OUT_HIF8, bool K_ALIGNED_16>
__global__ void hif8_fused_gemm_act_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const OutT* __restrict__ bias,
    OutT* __restrict__ C_out,
    uint8_t* __restrict__ C_hif8,
    int64_t M,
    int64_t N,
    int64_t K,
    float out_scale,
    float inv_scale_out,
    RoundMode rmode_out,
    uint64_t seed_out,
    bool saturate_out
) {
    constexpr int BK = 32;
    constexpr int STAGES = 2;
    constexpr int HIF8_STRIDE = 48;
    constexpr int WARPS_Y = (BM_TILE == 16) ? 1 : 2;
    constexpr int WARPS_X = NUM_WARPS / WARPS_Y;
    constexpr int WARP_M_TILES = BM_TILE / (WARPS_Y * 16);
    constexpr int WARP_N_TILES = BN_TILE / (WARPS_X * 8);

    __shared__ __align__(16) uint8_t sA_hif8[STAGES][BM_TILE][HIF8_STRIDE];
    __shared__ __align__(16) uint8_t sB_hif8[STAGES][BN_TILE][HIF8_STRIDE];
    __shared__ __align__(16) uint4 sA_bf16[BM_TILE][4];
    __shared__ __align__(16) uint4 sB_bf16[BN_TILE][4];
    __shared__ uint16_t s_lut[256];

    const int tid_cta = threadIdx.x;
    init_hif8_bf16_lut(s_lut, tid_cta, NUM_WARPS * 32);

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

    auto issue_stage = [&](int stage, int64_t k_base) {
        if constexpr (K_ALIGNED_16) {
            if (load_row < BM_TILE) {
                int64_t gm = m_cta + load_row;
                int64_t gk = k_base + load_chunk * 16;
                bool valid = (gm < M) && (gk < K);
                f8_cp_async_cg_16_pred(&sA_hif8[stage][load_row][load_chunk * 16], valid ? (A + gm * K + gk) : A, valid);
            }
            if (load_row < BN_TILE) {
                int64_t gn = n_cta + load_row;
                int64_t gk = k_base + load_chunk * 16;
                bool valid = (gn < N) && (gk < K);
                f8_cp_async_cg_16_pred(&sB_hif8[stage][load_row][load_chunk * 16], valid ? (B + gn * K + gk) : B, valid);
            }
            f8_cp_async_commit();
        } else {
            const int num_threads = NUM_WARPS * 32;
            for (int idx = tid_cta; idx < BM_TILE * BK; idx += num_threads) {
                int r = idx / BK, k = idx % BK;
                int64_t gm = m_cta + r, gk = k_base + k;
                sA_hif8[stage][r][k] = (gm < M && gk < K) ? A[gm * K + gk] : 0U;
            }
            for (int idx = tid_cta; idx < BN_TILE * BK; idx += num_threads) {
                int c = idx / BK, k = idx % BK;
                int64_t gn = n_cta + c, gk = k_base + k;
                sB_hif8[stage][c][k] = (gn < N && gk < K) ? B[gn * K + gk] : 0U;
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

    const int deq_r_base = tid_cta >> 2;
    const int deq_chunk = tid_cta & 3;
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
                f8_cp_async_wait<1>();
            } else {
                f8_cp_async_wait<0>();
            }
            __syncthreads();
        } else {
            if (k_tile + 1 < num_k_tiles) issue_stage(nxt, (k_tile + 1) * BK);
        }

        #pragma unroll
        for (int r = deq_r_base; r < BM_TILE; r += DEQ_ROW_STEP) {
            sA_bf16[r][deq_chunk ^ (r & 3)] = decode_8_hif8(&sA_hif8[cur][r][deq_chunk * 8]);
        }
        #pragma unroll
        for (int c = deq_r_base; c < BN_TILE; c += DEQ_ROW_STEP) {
            sB_bf16[c][deq_chunk ^ (c & 3)] = decode_8_hif8(&sB_hif8[cur][c][deq_chunk * 8]);
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int chunk_base = k_step * 2;
            uint32_t b_frag[WARP_N_TILES][2];
            #pragma unroll
            for (int n_pair = 0; n_pair < (WARP_N_TILES / 2); ++n_pair) {
                int c_row = wx * (WARP_N_TILES * 8) + n_pair * 16 + ((lane & 16) ? 8 : 0) + (lane & 7);
                int c_chk = chunk_base + ((lane >> 3) & 1);
                uint32_t b4[4];
                f8_ldmatrix_m8n8_x4(b4, &sB_bf16[c_row][c_chk ^ (c_row & 3)]);
                b_frag[n_pair * 2][0] = b4[0]; b_frag[n_pair * 2][1] = b4[1];
                b_frag[n_pair * 2 + 1][0] = b4[2]; b_frag[n_pair * 2 + 1][1] = b4[3];
            }
            #pragma unroll
            for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
                int a_row = wy * (WARP_M_TILES * 16) + m_sub * 16 + ((lane & 8) ? 8 : 0) + (lane & 7);
                int a_chk = chunk_base + ((lane >> 4) & 1);
                uint32_t a_frag[4];
                f8_ldmatrix_m8n8_x4(a_frag, &sA_bf16[a_row][a_chk ^ (a_row & 3)]);
                #pragma unroll
                for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                    f8_mma_m16n8k16_bf16(acc[m_sub][n_sub], a_frag, b_frag[n_sub], acc[m_sub][n_sub]);
                }
            }
        }
        __syncthreads();
    }

    auto apply_epilogue = [](float v) -> float {
        if constexpr (EPILOGUE_ACT == 1) return f8_silu(v);
        else if constexpr (EPILOGUE_ACT == 2) return f8_gelu_tanh(v);
        else if constexpr (EPILOGUE_ACT == 3) return f8_gelu_exact(v);
        else return v;
    };

    auto store_elem = [&](int64_t gm, int64_t gn, float val) {
        if (gm >= M || gn >= N) return;
        if constexpr (OUT_HIF8) {
            float ru = 0.0f;
            if (rmode_out == RoundMode::SR || rmode_out == RoundMode::HYBRID) {
                int64_t idx = gm * N + gn;
                uint4 r = philox_4x32_10(static_cast<uint64_t>(idx >> 2), seed_out);
                int lq = static_cast<int>(idx & 3LL);
                uint32_t rv = (lq == 0) ? r.x : ((lq == 1) ? r.y : ((lq == 2) ? r.z : r.w));
                ru = uint32_to_uniform01(rv);
            }
            C_hif8[gm * N + gn] = float_to_hif8(val * inv_scale_out, rmode_out, ru, saturate_out);
        } else {
            C_out[gm * N + gn] = from_float<OutT>(val);
        }
    };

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
            store_elem(gm0, gn0, apply_epilogue(acc[m_sub][n_sub][0] * out_scale + b0));
            store_elem(gm0, gn1, apply_epilogue(acc[m_sub][n_sub][1] * out_scale + b1));
            store_elem(gm1, gn0, apply_epilogue(acc[m_sub][n_sub][2] * out_scale + b0));
            store_elem(gm1, gn1, apply_epilogue(acc[m_sub][n_sub][3] * out_scale + b1));
        }
    }
}

// =============================================================================
// 4. Holistic Paired-N GEMM(fc1) + SwiGLU + Direct HiF8 Quantize Kernel
// =============================================================================
template <typename BiasT, int BM_TILE, int NUM_WARPS, bool K_ALIGNED_16>
__global__ void hif8_fused_gemm_swiglu_quant_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ W,  // [2*H, K]
    const BiasT* __restrict__ bias,
    uint8_t* __restrict__ C_hif8,   // [M, H]
    int64_t M,
    int64_t H,
    int64_t K,
    float out_scale,
    float inv_scale_out,
    RoundMode rmode_out,
    uint64_t seed_out,
    bool saturate_out
) {
    constexpr int BN_TILE = 64;
    constexpr int BK = 32;
    constexpr int STAGES = 2;
    constexpr int HIF8_STRIDE = 48;
    constexpr int WARPS_Y = (BM_TILE == 16) ? 1 : 4;
    constexpr int WARPS_X = NUM_WARPS / WARPS_Y;
    constexpr int WARP_M_TILES = BM_TILE / (WARPS_Y * 16);
    constexpr int WARP_N_TILES = BN_TILE / (WARPS_X * 8);

    __shared__ __align__(16) uint8_t sA_hif8[STAGES][BM_TILE][HIF8_STRIDE];
    __shared__ __align__(16) uint8_t sBg_hif8[STAGES][BN_TILE][HIF8_STRIDE];
    __shared__ __align__(16) uint8_t sBu_hif8[STAGES][BN_TILE][HIF8_STRIDE];
    __shared__ __align__(16) uint4 sA_bf16[BM_TILE][4];
    __shared__ __align__(16) uint4 sBg_bf16[BN_TILE][4];
    __shared__ __align__(16) uint4 sBu_bf16[BN_TILE][4];
    __shared__ uint16_t s_lut[256];

    const int tid_cta = threadIdx.x;
    init_hif8_bf16_lut(s_lut, tid_cta, NUM_WARPS * 32);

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

    auto issue_stage = [&](int stage, int64_t k_base) {
        if constexpr (K_ALIGNED_16) {
            if (load_row < BM_TILE) {
                int64_t gm = m_cta + load_row;
                int64_t gk = k_base + load_chunk * 16;
                bool valid = (gm < M) && (gk < K);
                f8_cp_async_cg_16_pred(&sA_hif8[stage][load_row][load_chunk * 16], valid ? (A + gm * K + gk) : A, valid);
            }
            if (load_row < BN_TILE) {
                int64_t gn = n_cta + load_row;
                int64_t gk = k_base + load_chunk * 16;
                bool valid = (gn < H) && (gk < K);
                f8_cp_async_cg_16_pred(&sBg_hif8[stage][load_row][load_chunk * 16], valid ? (W + gn * K + gk) : W, valid);
                f8_cp_async_cg_16_pred(&sBu_hif8[stage][load_row][load_chunk * 16], valid ? (W + (H + gn) * K + gk) : W, valid);
            }
            f8_cp_async_commit();
        } else {
            const int num_threads = NUM_WARPS * 32;
            for (int idx = tid_cta; idx < BM_TILE * BK; idx += num_threads) {
                int r = idx / BK, k = idx % BK;
                int64_t gm = m_cta + r, gk = k_base + k;
                sA_hif8[stage][r][k] = (gm < M && gk < K) ? A[gm * K + gk] : 0U;
            }
            for (int idx = tid_cta; idx < BN_TILE * BK; idx += num_threads) {
                int c = idx / BK, k = idx % BK;
                int64_t gn = n_cta + c, gk = k_base + k;
                bool v = (gn < H && gk < K);
                sBg_hif8[stage][c][k] = v ? W[gn * K + gk] : 0U;
                sBu_hif8[stage][c][k] = v ? W[(H + gn) * K + gk] : 0U;
            }
        }
    };

    float acc_g[WARP_M_TILES][WARP_N_TILES][4];
    float acc_u[WARP_M_TILES][WARP_N_TILES][4];
    #pragma unroll
    for (int m = 0; m < WARP_M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < WARP_N_TILES; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) { acc_g[m][n][i] = 0.0f; acc_u[m][n][i] = 0.0f; }

    const int64_t num_k_tiles = (K + BK - 1) / BK;
    if (num_k_tiles > 0) {
        issue_stage(0, 0);
        if constexpr (!K_ALIGNED_16) __syncthreads();
    }

    const int deq_r_base = tid_cta >> 2;
    const int deq_chunk = tid_cta & 3;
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
                f8_cp_async_wait<1>();
            } else {
                f8_cp_async_wait<0>();
            }
            __syncthreads();
        } else {
            if (k_tile + 1 < num_k_tiles) issue_stage(nxt, (k_tile + 1) * BK);
        }

        #pragma unroll
        for (int r = deq_r_base; r < BM_TILE; r += DEQ_ROW_STEP) {
            sA_bf16[r][deq_chunk ^ (r & 3)] = decode_8_hif8(&sA_hif8[cur][r][deq_chunk * 8]);
        }
        #pragma unroll
        for (int c = deq_r_base; c < BN_TILE; c += DEQ_ROW_STEP) {
            sBg_bf16[c][deq_chunk ^ (c & 3)] = decode_8_hif8(&sBg_hif8[cur][c][deq_chunk * 8]);
            sBu_bf16[c][deq_chunk ^ (c & 3)] = decode_8_hif8(&sBu_hif8[cur][c][deq_chunk * 8]);
        }
        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int chunk_base = k_step * 2;
            uint32_t bg_frag[WARP_N_TILES][2];
            uint32_t bu_frag[WARP_N_TILES][2];
            #pragma unroll
            for (int n_pair = 0; n_pair < (WARP_N_TILES / 2); ++n_pair) {
                int c_row = wx * (WARP_N_TILES * 8) + n_pair * 16 + ((lane & 16) ? 8 : 0) + (lane & 7);
                int c_chk = chunk_base + ((lane >> 3) & 1);
                uint32_t b4g[4], b4u[4];
                f8_ldmatrix_m8n8_x4(b4g, &sBg_bf16[c_row][c_chk ^ (c_row & 3)]);
                f8_ldmatrix_m8n8_x4(b4u, &sBu_bf16[c_row][c_chk ^ (c_row & 3)]);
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
                f8_ldmatrix_m8n8_x4(a_frag, &sA_bf16[a_row][a_chk ^ (a_row & 3)]);
                #pragma unroll
                for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
                    f8_mma_m16n8k16_bf16(acc_g[m_sub][n_sub], a_frag, bg_frag[n_sub], acc_g[m_sub][n_sub]);
                    f8_mma_m16n8k16_bf16(acc_u[m_sub][n_sub], a_frag, bu_frag[n_sub], acc_u[m_sub][n_sub]);
                }
            }
        }
        __syncthreads();
    }

    auto store_sw = [&](int64_t gm, int64_t gn, float g_val, float u_val) {
        if (gm >= M || gn >= H) return;
        float y = f8_silu(g_val) * u_val * inv_scale_out;
        float ru = 0.0f;
        if (rmode_out == RoundMode::SR || rmode_out == RoundMode::HYBRID) {
            int64_t idx = gm * H + gn;
            uint4 r = philox_4x32_10(static_cast<uint64_t>(idx >> 2), seed_out);
            int lq = static_cast<int>(idx & 3LL);
            uint32_t rv = (lq == 0) ? r.x : ((lq == 1) ? r.y : ((lq == 2) ? r.z : r.w));
            ru = uint32_to_uniform01(rv);
        }
        C_hif8[gm * H + gn] = float_to_hif8(y, rmode_out, ru, saturate_out);
    };

    #pragma unroll
    for (int m_sub = 0; m_sub < WARP_M_TILES; ++m_sub) {
        int64_t gm0 = m_cta + wy * (WARP_M_TILES * 16) + m_sub * 16 + groupID;
        int64_t gm1 = gm0 + 8;
        #pragma unroll
        for (int n_sub = 0; n_sub < WARP_N_TILES; ++n_sub) {
            int64_t gn0 = n_cta + wx * (WARP_N_TILES * 8) + n_sub * 8 + tid * 2;
            int64_t gn1 = gn0 + 1;
            float bg0 = (bias != nullptr && gn0 < H) ? to_float(bias[gn0]) : 0.0f;
            float bg1 = (bias != nullptr && gn1 < H) ? to_float(bias[gn1]) : 0.0f;
            float bu0 = (bias != nullptr && gn0 < H) ? to_float(bias[H + gn0]) : 0.0f;
            float bu1 = (bias != nullptr && gn1 < H) ? to_float(bias[H + gn1]) : 0.0f;
            store_sw(gm0, gn0, acc_g[m_sub][n_sub][0] * out_scale + bg0, acc_u[m_sub][n_sub][0] * out_scale + bu0);
            store_sw(gm0, gn1, acc_g[m_sub][n_sub][1] * out_scale + bg1, acc_u[m_sub][n_sub][1] * out_scale + bu1);
            store_sw(gm1, gn0, acc_g[m_sub][n_sub][2] * out_scale + bg0, acc_u[m_sub][n_sub][2] * out_scale + bu0);
            store_sw(gm1, gn1, acc_g[m_sub][n_sub][3] * out_scale + bg1, acc_u[m_sub][n_sub][3] * out_scale + bu1);
        }
    }
}

// =============================================================================
// 5. Holistic Fused Varlen GQA HiF8 FlashAttention Forward & Backward
// Br = 32, Bc = 32, 2 warps (64 threads):
//   - Zero [L, L] HBM materialization
//   - Quantizes Q, K, V, P (fwd) and dO, P, dS, (opt) dQ, dK, dV (bwd) in HiF8
//   - Zero atomicAdd in backward (GQA group_size accumulated in registers!)
//   - Supports D = 80 (ViT) and D = 128 (MoT), causal/non-causal, arbitrary cu_seqlens
// =============================================================================
__device__ __forceinline__ float f8_subwarp4_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, 1));
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, 2));
    return val;
}

__device__ __forceinline__ float f8_subwarp4_sum(float val) {
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 1);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 2);
    return val;
}

template <typename T, int D_PAD>
__global__ void hif8_sdpa_varlen_fwd_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_k,
    T* __restrict__ O,
    float* __restrict__ LSE,
    int64_t num_docs,
    int64_t H_q,
    int64_t H_kv,
    int64_t D,
    int64_t num_q_blks,
    bool causal,
    float softmax_scale,
    RoundMode rmode,
    uint64_t seed
) {
    constexpr int BR = 32;
    constexpr int BC = 32;
    constexpr int D_STRIDE = D_PAD + 8;
    constexpr int S_STRIDE = BC + 8;
    constexpr int D_N_TILES = D_PAD / 8;  // 10 for D=80, 16 for D=128

    __shared__ uint16_t sQ[BR][D_STRIDE];
    __shared__ uint16_t sK[BC][D_STRIDE];
    __shared__ uint16_t sV[BC][D_STRIDE];
    __shared__ uint16_t sP[BR][S_STRIDE];
    __shared__ uint16_t s_lut[256];

    const int tid_cta = threadIdx.x;  // 0..63 (2 warps)
    init_hif8_bf16_lut(s_lut, tid_cta, 64);

    int64_t lin = static_cast<int64_t>(blockIdx.x);
    int64_t q_blk = lin % num_q_blks;
    int64_t tmp = lin / num_q_blks;
    int64_t q_head = tmp % H_q;
    int64_t doc_id = tmp / H_q;
    if (doc_id >= num_docs) return;

    int64_t qs = cu_seqlens_q[doc_id];
    int64_t qe = cu_seqlens_q[doc_id + 1];
    int64_t ks = cu_seqlens_k[doc_id];
    int64_t ke = cu_seqlens_k[doc_id + 1];
    int64_t lq = qe - qs;
    int64_t lk = ke - ks;
    int64_t q_base = q_blk * BR;
    if (q_base >= lq || lk <= 0) return;

    int64_t kv_head = q_head / (H_q / H_kv);
    const int warp_id = tid_cta >> 5;
    const int lane = tid_cta & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;

    auto quant_load_tile = [&](const T* src, int64_t seq_off, int64_t seq_len, int64_t head, int64_t n_heads,
                               int64_t blk_start, int rows_tile, uint16_t dst[][D_STRIDE], uint64_t salt) {
        for (int idx = tid_cta; idx < rows_tile * D_PAD; idx += 64) {
            int r = idx / D_PAD;
            int d = idx % D_PAD;
            int64_t pos = blk_start + r;
            uint16_t bf = 0U;
            if (pos < seq_len && d < D) {
                float val = to_float(src[((seq_off + pos) * n_heads + head) * D + d]);
                float ru = 0.0f;
                if (rmode == RoundMode::SR || rmode == RoundMode::HYBRID) {
                    uint64_t qid = static_cast<uint64_t>(((seq_off + pos) * n_heads + head) * D + d);
                    uint4 rnd = philox_4x32_10(qid >> 2, seed ^ salt);
                    int lq_i = static_cast<int>(qid & 3ULL);
                    uint32_t rv = (lq_i == 0) ? rnd.x : ((lq_i == 1) ? rnd.y : ((lq_i == 2) ? rnd.z : rnd.w));
                    ru = uint32_to_uniform01(rv);
                }
                uint8_t c = float_to_hif8(val, rmode, ru, true);
                bf = s_lut[c];
            }
            dst[r][d] = bf;
        }
    };

    __syncthreads();
    quant_load_tile(Q, qs, lq, q_head, H_q, q_base, BR, sQ, 0x11ULL);
    __syncthreads();

    float o_acc[D_N_TILES][4];
    #pragma unroll
    for (int d = 0; d < D_N_TILES; ++d)
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_acc[d][i] = 0.0f;

    float m_old0 = -1e30f, m_old1 = -1e30f;
    float l_old0 = 0.0f, l_old1 = 0.0f;

    const int64_t num_kv_blks = (lk + BC - 1) / BC;
    const int64_t causal_offset = lk - lq;
    const int r0_local = warp_id * 16 + groupID;
    const int r1_local = r0_local + 8;

    for (int64_t kv_blk = 0; kv_blk < num_kv_blks; ++kv_blk) {
        int64_t k_base = kv_blk * BC;
        if (causal && k_base > (q_base + BR - 1 + causal_offset)) {
            break;
        }

        quant_load_tile(K, ks, lk, kv_head, H_kv, k_base, BC, sK, 0x22ULL);
        quant_load_tile(V, ks, lk, kv_head, H_kv, k_base, BC, sV, 0x33ULL);
        __syncthreads();

        // S_tile = Q_hif8 @ K_hif8^T  ([32, 32], warp owns 16 rows x 32 cols)
        float s_acc[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_acc[n][i] = 0.0f;

        #pragma unroll
        for (int kd = 0; kd < D_PAD; kd += 16) {
            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(&sQ[r0_local][kd + tid * 2]);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(&sQ[r1_local][kd + tid * 2]);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(&sQ[r0_local][kd + 8 + tid * 2]);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(&sQ[r1_local][kd + 8 + tid * 2]);

            #pragma unroll
            for (int n_sub = 0; n_sub < 4; ++n_sub) {
                int c_row = n_sub * 8 + groupID;
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&sK[c_row][kd + tid * 2]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&sK[c_row][kd + 8 + tid * 2]);
                f8_mma_m16n8k16_bf16(s_acc[n_sub], a_frag, b_frag, s_acc[n_sub]);
            }
        }

        // Masking + Online Softmax + In-Register HiF8 Quantization of P_tile
        float rmax0 = m_old0, rmax1 = m_old1;
        int64_t gq0 = q_base + r0_local;
        int64_t gq1 = q_base + r1_local;

        #pragma unroll
        for (int n_sub = 0; n_sub < 4; ++n_sub) {
            int64_t gk0 = k_base + n_sub * 8 + tid * 2;
            int64_t gk1 = gk0 + 1;
            float s00 = s_acc[n_sub][0] * softmax_scale;
            float s01 = s_acc[n_sub][1] * softmax_scale;
            float s10 = s_acc[n_sub][2] * softmax_scale;
            float s11 = s_acc[n_sub][3] * softmax_scale;

            if (gk0 >= lk || (causal && gk0 > gq0 + causal_offset)) s00 = -INFINITY;
            if (gk1 >= lk || (causal && gk1 > gq0 + causal_offset)) s01 = -INFINITY;
            if (gk0 >= lk || (causal && gk0 > gq1 + causal_offset)) s10 = -INFINITY;
            if (gk1 >= lk || (causal && gk1 > gq1 + causal_offset)) s11 = -INFINITY;

            s_acc[n_sub][0] = s00; s_acc[n_sub][1] = s01;
            s_acc[n_sub][2] = s10; s_acc[n_sub][3] = s11;

            rmax0 = fmaxf(rmax0, fmaxf(s00, s01));
            rmax1 = fmaxf(rmax1, fmaxf(s10, s11));
        }

        float m_new0 = f8_subwarp4_max(rmax0);
        float m_new1 = f8_subwarp4_max(rmax1);
        float scale_o0 = (m_new0 > -1e29f && m_old0 > -1e29f) ? expf(m_old0 - m_new0) : 0.0f;
        float scale_o1 = (m_new1 > -1e29f && m_old1 > -1e29f) ? expf(m_old1 - m_new1) : 0.0f;

        #pragma unroll
        for (int d = 0; d < D_N_TILES; ++d) {
            o_acc[d][0] *= scale_o0; o_acc[d][1] *= scale_o0;
            o_acc[d][2] *= scale_o1; o_acc[d][3] *= scale_o1;
        }

        float rsum0 = 0.0f, rsum1 = 0.0f;
        #pragma unroll
        for (int n_sub = 0; n_sub < 4; ++n_sub) {
            int ln0 = n_sub * 8 + tid * 2;
            int ln1 = ln0 + 1;
            auto quant_p = [&](float s_val, float m_new, int64_t r_id, int64_t c_id) -> uint16_t {
                if (!isfinite(s_val) || m_new <= -1e29f) return 0U;
                float p = expf(s_val - m_new);
                float ru = 0.0f;
                if (rmode == RoundMode::SR || rmode == RoundMode::HYBRID) {
                    uint64_t pid = static_cast<uint64_t>(((qs + r_id) * H_q + q_head) * lk + c_id);
                    uint4 rnd = philox_4x32_10(pid >> 2, seed ^ 0x44ULL);
                    int lq_i = static_cast<int>(pid & 3ULL);
                    uint32_t rv = (lq_i == 0) ? rnd.x : ((lq_i == 1) ? rnd.y : ((lq_i == 2) ? rnd.z : rnd.w));
                    ru = uint32_to_uniform01(rv);
                }
                return s_lut[float_to_hif8(p, rmode, ru, true)];
            };

            uint16_t bp00 = quant_p(s_acc[n_sub][0], m_new0, gq0, k_base + ln0);
            uint16_t bp01 = quant_p(s_acc[n_sub][1], m_new0, gq0, k_base + ln1);
            uint16_t bp10 = quant_p(s_acc[n_sub][2], m_new1, gq1, k_base + ln0);
            uint16_t bp11 = quant_p(s_acc[n_sub][3], m_new1, gq1, k_base + ln1);

            sP[r0_local][ln0] = bp00; sP[r0_local][ln1] = bp01;
            sP[r1_local][ln0] = bp10; sP[r1_local][ln1] = bp11;

            rsum0 += __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bp00))
                   + __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bp01));
            rsum1 += __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bp10))
                   + __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bp11));
        }

        l_old0 = l_old0 * scale_o0 + f8_subwarp4_sum(rsum0);
        l_old1 = l_old1 * scale_o1 + f8_subwarp4_sum(rsum1);
        m_old0 = m_new0;
        m_old1 = m_new1;
        __syncwarp();

        // O_acc += P_hif8 @ V_hif8 ([32, 32] @ [32, D_PAD])
        #pragma unroll
        for (int kk = 0; kk < BC; kk += 16) {
            uint32_t p_frag[4];
            p_frag[0] = *reinterpret_cast<const uint32_t*>(&sP[r0_local][kk + tid * 2]);
            p_frag[1] = *reinterpret_cast<const uint32_t*>(&sP[r1_local][kk + tid * 2]);
            p_frag[2] = *reinterpret_cast<const uint32_t*>(&sP[r0_local][kk + 8 + tid * 2]);
            p_frag[3] = *reinterpret_cast<const uint32_t*>(&sP[r1_local][kk + 8 + tid * 2]);

            #pragma unroll
            for (int d_sub = 0; d_sub < D_N_TILES; ++d_sub) {
                int gd = d_sub * 8 + groupID;
                uint32_t v_frag[2];
                v_frag[0] = static_cast<uint32_t>(sV[kk + tid * 2][gd]) | (static_cast<uint32_t>(sV[kk + tid * 2 + 1][gd]) << 16);
                v_frag[1] = static_cast<uint32_t>(sV[kk + 8 + tid * 2][gd]) | (static_cast<uint32_t>(sV[kk + 8 + tid * 2 + 1][gd]) << 16);
                f8_mma_m16n8k16_bf16(o_acc[d_sub], p_frag, v_frag, o_acc[d_sub]);
            }
        }
        __syncthreads();
    }

    // Write O and LSE
    float inv_l0 = (l_old0 > 0.0f) ? (1.0f / l_old0) : 0.0f;
    float inv_l1 = (l_old1 > 0.0f) ? (1.0f / l_old1) : 0.0f;
    int64_t gq0 = q_base + r0_local;
    int64_t gq1 = q_base + r1_local;

    if (tid == 0) {
        if (gq0 < lq) LSE[(qs + gq0) * H_q + q_head] = (l_old0 > 0.0f) ? (m_old0 + logf(l_old0)) : -INFINITY;
        if (gq1 < lq) LSE[(qs + gq1) * H_q + q_head] = (l_old1 > 0.0f) ? (m_old1 + logf(l_old1)) : -INFINITY;
    }

    #pragma unroll
    for (int d_sub = 0; d_sub < D_N_TILES; ++d_sub) {
        int d0 = d_sub * 8 + tid * 2;
        int d1 = d0 + 1;
        if (gq0 < lq && d0 < D) O[((qs + gq0) * H_q + q_head) * D + d0] = from_float<T>(o_acc[d_sub][0] * inv_l0);
        if (gq0 < lq && d1 < D) O[((qs + gq0) * H_q + q_head) * D + d1] = from_float<T>(o_acc[d_sub][1] * inv_l0);
        if (gq1 < lq && d0 < D) O[((qs + gq1) * H_q + q_head) * D + d0] = from_float<T>(o_acc[d_sub][2] * inv_l1);
        if (gq1 < lq && d1 < D) O[((qs + gq1) * H_q + q_head) * D + d1] = from_float<T>(o_acc[d_sub][3] * inv_l1);
    }
}

// Preprocess D_i = sum_d (O_i * dO_i)
template <typename T>
__global__ void hif8_sdpa_bwd_preprocess_D_kernel(
    const T* __restrict__ O,
    const T* __restrict__ dO,
    float* __restrict__ D_buf,
    int64_t total_q,
    int64_t H_q,
    int64_t D,
    RoundMode rmode_bwd,
    uint64_t seed
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= total_q * H_q) return;
    const T* o_row = O + row * D;
    const T* do_row = dO + row * D;
    float acc = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += 32) {
        float ov = to_float(o_row[d]);
        float dv = to_float(do_row[d]);
        float ru = 0.0f;
        if (rmode_bwd == RoundMode::SR || rmode_bwd == RoundMode::HYBRID) {
            uint64_t id = static_cast<uint64_t>(row * D + d);
            uint4 rnd = philox_4x32_10(id >> 2, seed ^ 0x55ULL);
            int lq = static_cast<int>(id & 3ULL);
            uint32_t rv = (lq == 0) ? rnd.x : ((lq == 1) ? rnd.y : ((lq == 2) ? rnd.z : rnd.w));
            ru = uint32_to_uniform01(rv);
        }
        float dv_q = hif8_to_float(float_to_hif8(dv, rmode_bwd, ru, true));
        acc += ov * dv_q;
    }
    acc = f8_warp_sum(acc);
    if (threadIdx.x == 0) D_buf[row] = acc;
}

// Backward dK, dV Kernel (KV-tile outer loop + GQA Q-heads in-register -> zero atomicAdd!)
template <typename T, int D_PAD>
__global__ void hif8_sdpa_bwd_dk_dv_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    const T* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_k,
    T* __restrict__ dK,
    T* __restrict__ dV,
    int64_t num_docs,
    int64_t H_q,
    int64_t H_kv,
    int64_t D,
    int64_t num_kv_blks,
    bool causal,
    float softmax_scale,
    RoundMode rmode_fwd,
    RoundMode rmode_bwd,
    bool quantize_grads_hif8,
    uint64_t seed
) {
    constexpr int BR = 32;
    constexpr int BC = 32;
    constexpr int D_STRIDE = D_PAD + 8;
    constexpr int S_STRIDE = BC + 8;
    constexpr int D_N_TILES = D_PAD / 8;

    __shared__ uint16_t sQ[BR][D_STRIDE];
    __shared__ uint16_t sdO[BR][D_STRIDE];
    __shared__ uint16_t sK[BC][D_STRIDE];
    __shared__ uint16_t sV[BC][D_STRIDE];
    __shared__ uint16_t sP[BR][S_STRIDE];
    __shared__ uint16_t sdS[BR][S_STRIDE];
    __shared__ float sL[BR];
    __shared__ float sD[BR];
    __shared__ uint16_t s_lut[256];

    const int tid_cta = threadIdx.x;  // 0..63 (2 warps)
    init_hif8_bf16_lut(s_lut, tid_cta, 64);

    int64_t lin = static_cast<int64_t>(blockIdx.x);
    int64_t kv_blk = lin % num_kv_blks;
    int64_t tmp = lin / num_kv_blks;
    int64_t kv_head = tmp % H_kv;
    int64_t doc_id = tmp / H_kv;
    if (doc_id >= num_docs) return;

    int64_t qs = cu_seqlens_q[doc_id];
    int64_t qe = cu_seqlens_q[doc_id + 1];
    int64_t ks = cu_seqlens_k[doc_id];
    int64_t ke = cu_seqlens_k[doc_id + 1];
    int64_t lq = qe - qs;
    int64_t lk = ke - ks;
    int64_t k_base = kv_blk * BC;
    if (k_base >= lk || lq <= 0) return;

    const int warp_id = tid_cta >> 5;
    const int lane = tid_cta & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int r0_local = warp_id * 16 + groupID;
    const int r1_local = r0_local + 8;

    auto quant_load = [&](const T* src, int64_t seq_off, int64_t seq_len, int64_t head, int64_t n_heads,
                          int64_t blk_start, int rows_tile, uint16_t dst[][D_STRIDE], RoundMode rm, uint64_t salt) {
        for (int idx = tid_cta; idx < rows_tile * D_PAD; idx += 64) {
            int r = idx / D_PAD;
            int d = idx % D_PAD;
            int64_t pos = blk_start + r;
            uint16_t bf = 0U;
            if (pos < seq_len && d < D) {
                float val = to_float(src[((seq_off + pos) * n_heads + head) * D + d]);
                float ru = 0.0f;
                if (rm == RoundMode::SR || rm == RoundMode::HYBRID) {
                    uint64_t qid = static_cast<uint64_t>(((seq_off + pos) * n_heads + head) * D + d);
                    uint4 rnd = philox_4x32_10(qid >> 2, seed ^ salt);
                    int lqi = static_cast<int>(qid & 3ULL);
                    uint32_t rv = (lqi == 0) ? rnd.x : ((lqi == 1) ? rnd.y : ((lqi == 2) ? rnd.z : rnd.w));
                    ru = uint32_to_uniform01(rv);
                }
                bf = s_lut[float_to_hif8(val, rm, ru, true)];
            }
            dst[r][d] = bf;
        }
    };

    __syncthreads();
    quant_load(K, ks, lk, kv_head, H_kv, k_base, BC, sK, rmode_fwd, 0x22ULL);
    quant_load(V, ks, lk, kv_head, H_kv, k_base, BC, sV, rmode_fwd, 0x33ULL);
    __syncthreads();

    float dk_acc[D_N_TILES][4];
    float dv_acc[D_N_TILES][4];
    #pragma unroll
    for (int d = 0; d < D_N_TILES; ++d)
        #pragma unroll
        for (int i = 0; i < 4; ++i) { dk_acc[d][i] = 0.0f; dv_acc[d][i] = 0.0f; }

    const int64_t group_size = H_q / H_kv;
    const int64_t num_q_blks = (lq + BR - 1) / BR;
    const int64_t causal_offset = lk - lq;

    for (int64_t g = 0; g < group_size; ++g) {
        int64_t q_head = kv_head * group_size + g;
        for (int64_t q_blk = 0; q_blk < num_q_blks; ++q_blk) {
            int64_t q_base = q_blk * BR;
            if (causal && (k_base > q_base + BR - 1 + causal_offset)) {
                continue;
            }

            quant_load(Q, qs, lq, q_head, H_q, q_base, BR, sQ, rmode_fwd, 0x11ULL);
            quant_load(dO, qs, lq, q_head, H_q, q_base, BR, sdO, rmode_bwd, 0x55ULL);
            if (tid_cta < BR) {
                int64_t gq = q_base + tid_cta;
                sL[tid_cta] = (gq < lq) ? LSE[(qs + gq) * H_q + q_head] : 0.0f;
                sD[tid_cta] = (gq < lq) ? D_buf[(qs + gq) * H_q + q_head] : 0.0f;
            }
            __syncthreads();

            float s_acc[4][4], dp_acc[4][4];
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                #pragma unroll
                for (int i = 0; i < 4; ++i) { s_acc[n][i] = 0.0f; dp_acc[n][i] = 0.0f; }

            #pragma unroll
            for (int kd = 0; kd < D_PAD; kd += 16) {
                uint32_t q_frag[4], do_frag[4];
                q_frag[0] = *reinterpret_cast<const uint32_t*>(&sQ[r0_local][kd + tid * 2]);
                q_frag[1] = *reinterpret_cast<const uint32_t*>(&sQ[r1_local][kd + tid * 2]);
                q_frag[2] = *reinterpret_cast<const uint32_t*>(&sQ[r0_local][kd + 8 + tid * 2]);
                q_frag[3] = *reinterpret_cast<const uint32_t*>(&sQ[r1_local][kd + 8 + tid * 2]);

                do_frag[0] = *reinterpret_cast<const uint32_t*>(&sdO[r0_local][kd + tid * 2]);
                do_frag[1] = *reinterpret_cast<const uint32_t*>(&sdO[r1_local][kd + tid * 2]);
                do_frag[2] = *reinterpret_cast<const uint32_t*>(&sdO[r0_local][kd + 8 + tid * 2]);
                do_frag[3] = *reinterpret_cast<const uint32_t*>(&sdO[r1_local][kd + 8 + tid * 2]);

                #pragma unroll
                for (int n_sub = 0; n_sub < 4; ++n_sub) {
                    int c_row = n_sub * 8 + groupID;
                    uint32_t k_frag[2], v_frag[2];
                    k_frag[0] = *reinterpret_cast<const uint32_t*>(&sK[c_row][kd + tid * 2]);
                    k_frag[1] = *reinterpret_cast<const uint32_t*>(&sK[c_row][kd + 8 + tid * 2]);
                    v_frag[0] = *reinterpret_cast<const uint32_t*>(&sV[c_row][kd + tid * 2]);
                    v_frag[1] = *reinterpret_cast<const uint32_t*>(&sV[c_row][kd + 8 + tid * 2]);
                    f8_mma_m16n8k16_bf16(s_acc[n_sub], q_frag, k_frag, s_acc[n_sub]);
                    f8_mma_m16n8k16_bf16(dp_acc[n_sub], do_frag, v_frag, dp_acc[n_sub]);
                }
            }

            float l0 = sL[r0_local], l1 = sL[r1_local];
            float d0 = sD[r0_local], d1 = sD[r1_local];
            int64_t gq0 = q_base + r0_local, gq1 = q_base + r1_local;

            #pragma unroll
            for (int n_sub = 0; n_sub < 4; ++n_sub) {
                int ln0 = n_sub * 8 + tid * 2;
                int ln1 = ln0 + 1;
                int64_t gk0 = k_base + ln0, gk1 = k_base + ln1;

                auto compute_p_ds = [&](float s_val, float dp_val, float l_val, float d_val, int64_t rq, int64_t rk,
                                        uint16_t& bp_out, uint16_t& bds_out) {
                    bool valid = (rq < lq) && (rk < lk) && (!causal || rk <= rq + causal_offset) && isfinite(l_val);
                    if (!valid) {
                        bp_out = 0U; bds_out = 0U; return;
                    }
                    float p = expf(s_val * softmax_scale - l_val);
                    float ru_p = 0.0f, ru_ds = 0.0f;
                    if (rmode_bwd == RoundMode::SR || rmode_bwd == RoundMode::HYBRID) {
                        uint64_t pid = static_cast<uint64_t>(((qs + rq) * H_q + q_head) * lk + rk);
                        uint4 r1_u = philox_4x32_10(pid >> 2, seed ^ 0x66ULL);
                        uint4 r2_u = philox_4x32_10(pid >> 2, seed ^ 0x77ULL);
                        int lqi = static_cast<int>(pid & 3ULL);
                        uint32_t rv1 = (lqi == 0) ? r1_u.x : ((lqi == 1) ? r1_u.y : ((lqi == 2) ? r1_u.z : r1_u.w));
                        uint32_t rv2 = (lqi == 0) ? r2_u.x : ((lqi == 1) ? r2_u.y : ((lqi == 2) ? r2_u.z : r2_u.w));
                        ru_p = uint32_to_uniform01(rv1);
                        ru_ds = uint32_to_uniform01(rv2);
                    }
                    uint16_t bp = s_lut[float_to_hif8(p, rmode_bwd, ru_p, true)];
                    float p_q = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bp));
                    float ds = p_q * (dp_val - d_val);
                    uint16_t bds = s_lut[float_to_hif8(ds, rmode_bwd, ru_ds, true)];
                    bp_out = bp;
                    bds_out = bds;
                };

                uint16_t bp00, bp01, bp10, bp11, ds00, ds01, ds10, ds11;
                compute_p_ds(s_acc[n_sub][0], dp_acc[n_sub][0], l0, d0, gq0, gk0, bp00, ds00);
                compute_p_ds(s_acc[n_sub][1], dp_acc[n_sub][1], l0, d0, gq0, gk1, bp01, ds01);
                compute_p_ds(s_acc[n_sub][2], dp_acc[n_sub][2], l1, d1, gq1, gk0, bp10, ds10);
                compute_p_ds(s_acc[n_sub][3], dp_acc[n_sub][3], l1, d1, gq1, gk1, bp11, ds11);

                sP[r0_local][ln0] = bp00; sP[r0_local][ln1] = bp01;
                sP[r1_local][ln0] = bp10; sP[r1_local][ln1] = bp11;
                sdS[r0_local][ln0] = ds00; sdS[r0_local][ln1] = ds01;
                sdS[r1_local][ln0] = ds10; sdS[r1_local][ln1] = ds11;
            }
            __syncthreads();

            // dV_acc += P^T @ dO, dK_acc += dS^T @ Q (warp owns 16 rows of K/V)
            #pragma unroll
            for (int kk = 0; kk < BR; kk += 16) {
                uint32_t pt_frag[4], dst_frag[4];
                pt_frag[0] = static_cast<uint32_t>(sP[kk + tid * 2][r0_local]) | (static_cast<uint32_t>(sP[kk + tid * 2 + 1][r0_local]) << 16);
                pt_frag[1] = static_cast<uint32_t>(sP[kk + tid * 2][r1_local]) | (static_cast<uint32_t>(sP[kk + tid * 2 + 1][r1_local]) << 16);
                pt_frag[2] = static_cast<uint32_t>(sP[kk + 8 + tid * 2][r0_local]) | (static_cast<uint32_t>(sP[kk + 8 + tid * 2 + 1][r0_local]) << 16);
                pt_frag[3] = static_cast<uint32_t>(sP[kk + 8 + tid * 2][r1_local]) | (static_cast<uint32_t>(sP[kk + 8 + tid * 2 + 1][r1_local]) << 16);

                dst_frag[0] = static_cast<uint32_t>(sdS[kk + tid * 2][r0_local]) | (static_cast<uint32_t>(sdS[kk + tid * 2 + 1][r0_local]) << 16);
                dst_frag[1] = static_cast<uint32_t>(sdS[kk + tid * 2][r1_local]) | (static_cast<uint32_t>(sdS[kk + tid * 2 + 1][r1_local]) << 16);
                dst_frag[2] = static_cast<uint32_t>(sdS[kk + 8 + tid * 2][r0_local]) | (static_cast<uint32_t>(sdS[kk + 8 + tid * 2 + 1][r0_local]) << 16);
                dst_frag[3] = static_cast<uint32_t>(sdS[kk + 8 + tid * 2][r1_local]) | (static_cast<uint32_t>(sdS[kk + 8 + tid * 2 + 1][r1_local]) << 16);

                #pragma unroll
                for (int d_sub = 0; d_sub < D_N_TILES; ++d_sub) {
                    int gd = d_sub * 8 + groupID;
                    uint32_t do_frag[2], q_frag[2];
                    do_frag[0] = static_cast<uint32_t>(sdO[kk + tid * 2][gd]) | (static_cast<uint32_t>(sdO[kk + tid * 2 + 1][gd]) << 16);
                    do_frag[1] = static_cast<uint32_t>(sdO[kk + 8 + tid * 2][gd]) | (static_cast<uint32_t>(sdO[kk + 8 + tid * 2 + 1][gd]) << 16);
                    q_frag[0] = static_cast<uint32_t>(sQ[kk + tid * 2][gd]) | (static_cast<uint32_t>(sQ[kk + tid * 2 + 1][gd]) << 16);
                    q_frag[1] = static_cast<uint32_t>(sQ[kk + 8 + tid * 2][gd]) | (static_cast<uint32_t>(sQ[kk + 8 + tid * 2 + 1][gd]) << 16);
                    f8_mma_m16n8k16_bf16(dv_acc[d_sub], pt_frag, do_frag, dv_acc[d_sub]);
                    f8_mma_m16n8k16_bf16(dk_acc[d_sub], dst_frag, q_frag, dk_acc[d_sub]);
                }
            }
            __syncthreads();
        }
    }

    int64_t gk0 = k_base + r0_local;
    int64_t gk1 = k_base + r1_local;
    auto write_grad = [&](T* dst, int64_t pos_k, int d_idx, float val, uint64_t salt) {
        if (pos_k >= lk || d_idx >= D) return;
        float v_out = val;
        if (quantize_grads_hif8) {
            float ru = 0.0f;
            if (rmode_bwd == RoundMode::SR || rmode_bwd == RoundMode::HYBRID) {
                uint64_t id = static_cast<uint64_t>(((ks + pos_k) * H_kv + kv_head) * D + d_idx);
                uint4 rnd = philox_4x32_10(id >> 2, seed ^ salt);
                int lqi = static_cast<int>(id & 3ULL);
                uint32_t rv = (lqi == 0) ? rnd.x : ((lqi == 1) ? rnd.y : ((lqi == 2) ? rnd.z : rnd.w));
                ru = uint32_to_uniform01(rv);
            }
            v_out = hif8_to_float(float_to_hif8(v_out, rmode_bwd, ru, true));
        }
        dst[((ks + pos_k) * H_kv + kv_head) * D + d_idx] = from_float<T>(v_out);
    };

    #pragma unroll
    for (int d_sub = 0; d_sub < D_N_TILES; ++d_sub) {
        int d0 = d_sub * 8 + tid * 2;
        int d1 = d0 + 1;
        write_grad(dV, gk0, d0, dv_acc[d_sub][0], 0x88ULL);
        write_grad(dV, gk0, d1, dv_acc[d_sub][1], 0x88ULL);
        write_grad(dV, gk1, d0, dv_acc[d_sub][2], 0x88ULL);
        write_grad(dV, gk1, d1, dv_acc[d_sub][3], 0x88ULL);

        write_grad(dK, gk0, d0, dk_acc[d_sub][0] * softmax_scale, 0x99ULL);
        write_grad(dK, gk0, d1, dk_acc[d_sub][1] * softmax_scale, 0x99ULL);
        write_grad(dK, gk1, d0, dk_acc[d_sub][2] * softmax_scale, 0x99ULL);
        write_grad(dK, gk1, d1, dk_acc[d_sub][3] * softmax_scale, 0x99ULL);
    }
}

// Backward dQ Kernel (Q-tile outer loop -> zero atomicAdd!)
template <typename T, int D_PAD>
__global__ void hif8_sdpa_bwd_dq_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    const T* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_k,
    T* __restrict__ dQ,
    int64_t num_docs,
    int64_t H_q,
    int64_t H_kv,
    int64_t D,
    int64_t num_q_blks,
    bool causal,
    float softmax_scale,
    RoundMode rmode_fwd,
    RoundMode rmode_bwd,
    bool quantize_grads_hif8,
    uint64_t seed
) {
    constexpr int BR = 32;
    constexpr int BC = 32;
    constexpr int D_STRIDE = D_PAD + 8;
    constexpr int S_STRIDE = BC + 8;
    constexpr int D_N_TILES = D_PAD / 8;

    __shared__ uint16_t sQ[BR][D_STRIDE];
    __shared__ uint16_t sdO[BR][D_STRIDE];
    __shared__ uint16_t sK[BC][D_STRIDE];
    __shared__ uint16_t sV[BC][D_STRIDE];
    __shared__ uint16_t sdS[BR][S_STRIDE];
    __shared__ uint16_t s_lut[256];

    const int tid_cta = threadIdx.x;
    init_hif8_bf16_lut(s_lut, tid_cta, 64);

    int64_t lin = static_cast<int64_t>(blockIdx.x);
    int64_t q_blk = lin % num_q_blks;
    int64_t tmp = lin / num_q_blks;
    int64_t q_head = tmp % H_q;
    int64_t doc_id = tmp / H_q;
    if (doc_id >= num_docs) return;

    int64_t qs = cu_seqlens_q[doc_id];
    int64_t qe = cu_seqlens_q[doc_id + 1];
    int64_t ks = cu_seqlens_k[doc_id];
    int64_t ke = cu_seqlens_k[doc_id + 1];
    int64_t lq = qe - qs;
    int64_t lk = ke - ks;
    int64_t q_base = q_blk * BR;
    if (q_base >= lq || lk <= 0) return;

    int64_t kv_head = q_head / (H_q / H_kv);
    const int warp_id = tid_cta >> 5;
    const int lane = tid_cta & 31;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int r0_local = warp_id * 16 + groupID;
    const int r1_local = r0_local + 8;

    auto quant_load = [&](const T* src, int64_t seq_off, int64_t seq_len, int64_t head, int64_t n_heads,
                          int64_t blk_start, int rows_tile, uint16_t dst[][D_STRIDE], RoundMode rm, uint64_t salt) {
        for (int idx = tid_cta; idx < rows_tile * D_PAD; idx += 64) {
            int r = idx / D_PAD;
            int d = idx % D_PAD;
            int64_t pos = blk_start + r;
            uint16_t bf = 0U;
            if (pos < seq_len && d < D) {
                float val = to_float(src[((seq_off + pos) * n_heads + head) * D + d]);
                float ru = 0.0f;
                if (rm == RoundMode::SR || rm == RoundMode::HYBRID) {
                    uint64_t qid = static_cast<uint64_t>(((seq_off + pos) * n_heads + head) * D + d);
                    uint4 rnd = philox_4x32_10(qid >> 2, seed ^ salt);
                    int lqi = static_cast<int>(qid & 3ULL);
                    uint32_t rv = (lqi == 0) ? rnd.x : ((lqi == 1) ? rnd.y : ((lqi == 2) ? rnd.z : rnd.w));
                    ru = uint32_to_uniform01(rv);
                }
                bf = s_lut[float_to_hif8(val, rm, ru, true)];
            }
            dst[r][d] = bf;
        }
    };

    __syncthreads();
    quant_load(Q, qs, lq, q_head, H_q, q_base, BR, sQ, rmode_fwd, 0x11ULL);
    quant_load(dO, qs, lq, q_head, H_q, q_base, BR, sdO, rmode_bwd, 0x55ULL);
    __syncthreads();

    int64_t gq0 = q_base + r0_local;
    int64_t gq1 = q_base + r1_local;
    float l0 = (gq0 < lq) ? LSE[(qs + gq0) * H_q + q_head] : 0.0f;
    float l1 = (gq1 < lq) ? LSE[(qs + gq1) * H_q + q_head] : 0.0f;
    float d0 = (gq0 < lq) ? D_buf[(qs + gq0) * H_q + q_head] : 0.0f;
    float d1 = (gq1 < lq) ? D_buf[(qs + gq1) * H_q + q_head] : 0.0f;

    float dq_acc[D_N_TILES][4];
    #pragma unroll
    for (int d = 0; d < D_N_TILES; ++d)
        #pragma unroll
        for (int i = 0; i < 4; ++i) dq_acc[d][i] = 0.0f;

    const int64_t num_kv_blks = (lk + BC - 1) / BC;
    const int64_t causal_offset = lk - lq;

    for (int64_t kv_blk = 0; kv_blk < num_kv_blks; ++kv_blk) {
        int64_t k_base = kv_blk * BC;
        if (causal && (k_base > q_base + BR - 1 + causal_offset)) {
            break;
        }
        quant_load(K, ks, lk, kv_head, H_kv, k_base, BC, sK, rmode_fwd, 0x22ULL);
        quant_load(V, ks, lk, kv_head, H_kv, k_base, BC, sV, rmode_fwd, 0x33ULL);
        __syncthreads();

        float s_acc[4][4], dp_acc[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) { s_acc[n][i] = 0.0f; dp_acc[n][i] = 0.0f; }

        #pragma unroll
        for (int kd = 0; kd < D_PAD; kd += 16) {
            uint32_t q_frag[4], do_frag[4];
            q_frag[0] = *reinterpret_cast<const uint32_t*>(&sQ[r0_local][kd + tid * 2]);
            q_frag[1] = *reinterpret_cast<const uint32_t*>(&sQ[r1_local][kd + tid * 2]);
            q_frag[2] = *reinterpret_cast<const uint32_t*>(&sQ[r0_local][kd + 8 + tid * 2]);
            q_frag[3] = *reinterpret_cast<const uint32_t*>(&sQ[r1_local][kd + 8 + tid * 2]);

            do_frag[0] = *reinterpret_cast<const uint32_t*>(&sdO[r0_local][kd + tid * 2]);
            do_frag[1] = *reinterpret_cast<const uint32_t*>(&sdO[r1_local][kd + tid * 2]);
            do_frag[2] = *reinterpret_cast<const uint32_t*>(&sdO[r0_local][kd + 8 + tid * 2]);
            do_frag[3] = *reinterpret_cast<const uint32_t*>(&sdO[r1_local][kd + 8 + tid * 2]);

            #pragma unroll
            for (int n_sub = 0; n_sub < 4; ++n_sub) {
                int c_row = n_sub * 8 + groupID;
                uint32_t k_frag[2], v_frag[2];
                k_frag[0] = *reinterpret_cast<const uint32_t*>(&sK[c_row][kd + tid * 2]);
                k_frag[1] = *reinterpret_cast<const uint32_t*>(&sK[c_row][kd + 8 + tid * 2]);
                v_frag[0] = *reinterpret_cast<const uint32_t*>(&sV[c_row][kd + tid * 2]);
                v_frag[1] = *reinterpret_cast<const uint32_t*>(&sV[c_row][kd + 8 + tid * 2]);
                f8_mma_m16n8k16_bf16(s_acc[n_sub], q_frag, k_frag, s_acc[n_sub]);
                f8_mma_m16n8k16_bf16(dp_acc[n_sub], do_frag, v_frag, dp_acc[n_sub]);
            }
        }

        #pragma unroll
        for (int n_sub = 0; n_sub < 4; ++n_sub) {
            int ln0 = n_sub * 8 + tid * 2;
            int ln1 = ln0 + 1;
            int64_t gk0 = k_base + ln0, gk1 = k_base + ln1;

            auto comp_ds = [&](float s_val, float dp_val, float l_val, float d_val, int64_t rq, int64_t rk) -> uint16_t {
                bool valid = (rq < lq) && (rk < lk) && (!causal || rk <= rq + causal_offset) && isfinite(l_val);
                if (!valid) return 0U;
                float p = expf(s_val * softmax_scale - l_val);
                float ru_p = 0.0f, ru_ds = 0.0f;
                if (rmode_bwd == RoundMode::SR || rmode_bwd == RoundMode::HYBRID) {
                    uint64_t pid = static_cast<uint64_t>(((qs + rq) * H_q + q_head) * lk + rk);
                    uint4 r1_u = philox_4x32_10(pid >> 2, seed ^ 0x66ULL);
                    uint4 r2_u = philox_4x32_10(pid >> 2, seed ^ 0x77ULL);
                    int lqi = static_cast<int>(pid & 3ULL);
                    uint32_t rv1 = (lqi == 0) ? r1_u.x : ((lqi == 1) ? r1_u.y : ((lqi == 2) ? r1_u.z : r1_u.w));
                    uint32_t rv2 = (lqi == 0) ? r2_u.x : ((lqi == 1) ? r2_u.y : ((lqi == 2) ? r2_u.z : r2_u.w));
                    ru_p = uint32_to_uniform01(rv1);
                    ru_ds = uint32_to_uniform01(rv2);
                }
                float p_q = hif8_to_float(float_to_hif8(p, rmode_bwd, ru_p, true));
                return s_lut[float_to_hif8(p_q * (dp_val - d_val), rmode_bwd, ru_ds, true)];
            };

            sdS[r0_local][ln0] = comp_ds(s_acc[n_sub][0], dp_acc[n_sub][0], l0, d0, gq0, gk0);
            sdS[r0_local][ln1] = comp_ds(s_acc[n_sub][1], dp_acc[n_sub][1], l0, d0, gq0, gk1);
            sdS[r1_local][ln0] = comp_ds(s_acc[n_sub][2], dp_acc[n_sub][2], l1, d1, gq1, gk0);
            sdS[r1_local][ln1] = comp_ds(s_acc[n_sub][3], dp_acc[n_sub][3], l1, d1, gq1, gk1);
        }
        __syncwarp();

        // dQ_acc += dS_hif8 @ K_hif8
        #pragma unroll
        for (int kk = 0; kk < BC; kk += 16) {
            uint32_t ds_frag[4];
            ds_frag[0] = *reinterpret_cast<const uint32_t*>(&sdS[r0_local][kk + tid * 2]);
            ds_frag[1] = *reinterpret_cast<const uint32_t*>(&sdS[r1_local][kk + tid * 2]);
            ds_frag[2] = *reinterpret_cast<const uint32_t*>(&sdS[r0_local][kk + 8 + tid * 2]);
            ds_frag[3] = *reinterpret_cast<const uint32_t*>(&sdS[r1_local][kk + 8 + tid * 2]);

            #pragma unroll
            for (int d_sub = 0; d_sub < D_N_TILES; ++d_sub) {
                int gd = d_sub * 8 + groupID;
                uint32_t k_frag[2];
                k_frag[0] = static_cast<uint32_t>(sK[kk + tid * 2][gd]) | (static_cast<uint32_t>(sK[kk + tid * 2 + 1][gd]) << 16);
                k_frag[1] = static_cast<uint32_t>(sK[kk + 8 + tid * 2][gd]) | (static_cast<uint32_t>(sK[kk + 8 + tid * 2 + 1][gd]) << 16);
                f8_mma_m16n8k16_bf16(dq_acc[d_sub], ds_frag, k_frag, dq_acc[d_sub]);
            }
        }
        __syncthreads();
    }

    auto write_dq = [&](int64_t pos_q, int d_idx, float val) {
        if (pos_q >= lq || d_idx >= D) return;
        float v_out = val * softmax_scale;
        if (quantize_grads_hif8) {
            float ru = 0.0f;
            if (rmode_bwd == RoundMode::SR || rmode_bwd == RoundMode::HYBRID) {
                uint64_t id = static_cast<uint64_t>(((qs + pos_q) * H_q + q_head) * D + d_idx);
                uint4 rnd = philox_4x32_10(id >> 2, seed ^ 0xAAULL);
                int lqi = static_cast<int>(id & 3ULL);
                uint32_t rv = (lqi == 0) ? rnd.x : ((lqi == 1) ? rnd.y : ((lqi == 2) ? rnd.z : rnd.w));
                ru = uint32_to_uniform01(rv);
            }
            v_out = hif8_to_float(float_to_hif8(v_out, rmode_bwd, ru, true));
        }
        dQ[((qs + pos_q) * H_q + q_head) * D + d_idx] = from_float<T>(v_out);
    };

    #pragma unroll
    for (int d_sub = 0; d_sub < D_N_TILES; ++d_sub) {
        int d0 = d_sub * 8 + tid * 2;
        int d1 = d0 + 1;
        write_dq(gq0, d0, dq_acc[d_sub][0]);
        write_dq(gq0, d1, dq_acc[d_sub][1]);
        write_dq(gq1, d0, dq_acc[d_sub][2]);
        write_dq(gq1, d1, dq_acc[d_sub][3]);
    }
}

// =============================================================================
// Host Launchers
// =============================================================================
template <typename T>
void launch_hif8_rmsnorm_quant(
    const T* x, const T* weight, uint8_t* out, float* inv_rms_out,
    int64_t rows, int64_t cols, float eps, float scale, int rmode, uint64_t seed, bool saturate, cudaStream_t stream
) {
    if (rows == 0 || cols == 0) return;
    constexpr int NUM_WARPS = 8;
    hif8_rmsnorm_quant_kernel<T, NUM_WARPS><<<static_cast<unsigned int>(rows), NUM_WARPS * 32, 0, stream>>>(
        x, weight, out, inv_rms_out, rows, cols, eps, 1.0f / scale, static_cast<RoundMode>(rmode), seed, saturate
    );
}

template <typename T>
void launch_hif8_rmsnorm_bwd(
    const T* dy, const T* x, const T* weight, const float* inv_rms,
    T* dx, float* d_weight_acc, int64_t rows, int64_t cols, cudaStream_t stream
) {
    if (rows == 0 || cols == 0) return;
    constexpr int NUM_WARPS = 8;
    hif8_rmsnorm_bwd_kernel<T, NUM_WARPS><<<static_cast<unsigned int>(rows), NUM_WARPS * 32, 0, stream>>>(
        dy, x, weight, inv_rms, dx, d_weight_acc, rows, cols
    );
}

template <typename T>
void launch_hif8_swiglu_quant(
    const T* x, uint8_t* out, int64_t rows, int64_t H, float scale, int rmode, uint64_t seed, bool saturate, cudaStream_t stream
) {
    if (rows == 0 || H == 0) return;
    int threads = 256;
    int64_t grid_y = (H + threads - 1) / threads;
    if (grid_y > 65535) grid_y = 65535;
    dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(grid_y));
    hif8_swiglu_quant_kernel<T><<<grid, threads, 0, stream>>>(
        x, out, rows, H, 1.0f / scale, static_cast<RoundMode>(rmode), seed, saturate
    );
}

template <typename T>
void launch_hif8_swiglu_bwd(const T* dy, const T* x, T* dx, int64_t rows, int64_t H, cudaStream_t stream) {
    int64_t total = rows * H;
    if (total == 0) return;
    int threads = 256;
    hif8_swiglu_bwd_kernel<T><<<static_cast<unsigned int>((total + threads - 1) / threads), threads, 0, stream>>>(
        dy, x, dx, rows, H
    );
}

template <typename OutT>
void launch_hif8_fused_gemm_act(
    const uint8_t* A, const uint8_t* B, const OutT* bias, OutT* C_out, uint8_t* C_hif8,
    int64_t M, int64_t N, int64_t K, float out_scale, float scale_out,
    int act_kind, bool out_hif8, int rmode_out, uint64_t seed_out, bool saturate_out, cudaStream_t stream
) {
    if (M == 0 || N == 0 || K == 0) return;
    bool aligned16 = ((K & 15LL) == 0LL);
    float inv_scale_out = 1.0f / scale_out;
    RoundMode rm = static_cast<RoundMode>(rmode_out);

    #define DISPATCH_F8_GA(BM, BN, NW, ACT, OH, AL) \
        hif8_fused_gemm_act_kernel<OutT, BM, BN, NW, ACT, OH, AL><<<grid, block, 0, stream>>>( \
            A, B, bias, C_out, C_hif8, M, N, K, out_scale, inv_scale_out, rm, seed_out, saturate_out)

    #define DISPATCH_F8_GA_ACT(BM, BN, NW, OH, AL) \
        if (act_kind == 1) DISPATCH_F8_GA(BM, BN, NW, 1, OH, AL); \
        else if (act_kind == 2) DISPATCH_F8_GA(BM, BN, NW, 2, OH, AL); \
        else if (act_kind == 3) DISPATCH_F8_GA(BM, BN, NW, 3, OH, AL); \
        else DISPATCH_F8_GA(BM, BN, NW, 0, OH, AL);

    if (M <= 48) {
        dim3 block(128);
        dim3 grid(static_cast<unsigned int>((M + 15) / 16), static_cast<unsigned int>((N + 63) / 64));
        if (out_hif8) {
            if (aligned16) { DISPATCH_F8_GA_ACT(16, 64, 4, true, true); }
            else { DISPATCH_F8_GA_ACT(16, 64, 4, true, false); }
        } else {
            if (aligned16) { DISPATCH_F8_GA_ACT(16, 64, 4, false, true); }
            else { DISPATCH_F8_GA_ACT(16, 64, 4, false, false); }
        }
    } else {
        dim3 block(256);
        dim3 grid(static_cast<unsigned int>((M + 63) / 64), static_cast<unsigned int>((N + 127) / 128));
        if (out_hif8) {
            if (aligned16) { DISPATCH_F8_GA_ACT(64, 128, 8, true, true); }
            else { DISPATCH_F8_GA_ACT(64, 128, 8, true, false); }
        } else {
            if (aligned16) { DISPATCH_F8_GA_ACT(64, 128, 8, false, true); }
            else { DISPATCH_F8_GA_ACT(64, 128, 8, false, false); }
        }
    }
    #undef DISPATCH_F8_GA_ACT
    #undef DISPATCH_F8_GA
}

template <typename BiasT>
void launch_hif8_fused_gemm_swiglu_quant(
    const uint8_t* A, const uint8_t* W, const BiasT* bias, uint8_t* C_hif8,
    int64_t M, int64_t H, int64_t K, float out_scale, float scale_out,
    int rmode_out, uint64_t seed_out, bool saturate_out, cudaStream_t stream
) {
    if (M == 0 || H == 0 || K == 0) return;
    bool aligned16 = ((K & 15LL) == 0LL);
    float inv_scale_out = 1.0f / scale_out;
    RoundMode rm = static_cast<RoundMode>(rmode_out);
    if (M <= 48) {
        dim3 block(128);
        dim3 grid(static_cast<unsigned int>((M + 15) / 16), static_cast<unsigned int>((H + 63) / 64));
        if (aligned16) {
            hif8_fused_gemm_swiglu_quant_kernel<BiasT, 16, 4, true><<<grid, block, 0, stream>>>(
                A, W, bias, C_hif8, M, H, K, out_scale, inv_scale_out, rm, seed_out, saturate_out
            );
        } else {
            hif8_fused_gemm_swiglu_quant_kernel<BiasT, 16, 4, false><<<grid, block, 0, stream>>>(
                A, W, bias, C_hif8, M, H, K, out_scale, inv_scale_out, rm, seed_out, saturate_out
            );
        }
    } else {
        dim3 block(256);
        dim3 grid(static_cast<unsigned int>((M + 63) / 64), static_cast<unsigned int>((H + 63) / 64));
        if (aligned16) {
            hif8_fused_gemm_swiglu_quant_kernel<BiasT, 64, 8, true><<<grid, block, 0, stream>>>(
                A, W, bias, C_hif8, M, H, K, out_scale, inv_scale_out, rm, seed_out, saturate_out
            );
        } else {
            hif8_fused_gemm_swiglu_quant_kernel<BiasT, 64, 8, false><<<grid, block, 0, stream>>>(
                A, W, bias, C_hif8, M, H, K, out_scale, inv_scale_out, rm, seed_out, saturate_out
            );
        }
    }
}

template <typename T>
void launch_hif8_sdpa_varlen_fwd(
    const T* Q, const T* K, const T* V,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_k,
    T* O, float* LSE,
    int64_t num_docs, int64_t H_q, int64_t H_kv, int64_t D, int64_t max_seqlen_q,
    bool causal, float softmax_scale, int round_mode, uint64_t seed, cudaStream_t stream
) {
    if (num_docs == 0 || max_seqlen_q == 0) return;
    int64_t num_q_blks = (max_seqlen_q + 31) / 32;
    int64_t total_grid = num_docs * H_q * num_q_blks;
    RoundMode rm = static_cast<RoundMode>(round_mode);

    if (D <= 32) {
        hif8_sdpa_varlen_fwd_kernel<T, 32><<<static_cast<unsigned int>(total_grid), 64, 0, stream>>>(
            Q, K, V, cu_seqlens_q, cu_seqlens_k, O, LSE, num_docs, H_q, H_kv, D, num_q_blks, causal, softmax_scale, rm, seed
        );
    } else if (D <= 64) {
        hif8_sdpa_varlen_fwd_kernel<T, 64><<<static_cast<unsigned int>(total_grid), 64, 0, stream>>>(
            Q, K, V, cu_seqlens_q, cu_seqlens_k, O, LSE, num_docs, H_q, H_kv, D, num_q_blks, causal, softmax_scale, rm, seed
        );
    } else if (D <= 80) {
        hif8_sdpa_varlen_fwd_kernel<T, 80><<<static_cast<unsigned int>(total_grid), 64, 0, stream>>>(
            Q, K, V, cu_seqlens_q, cu_seqlens_k, O, LSE, num_docs, H_q, H_kv, D, num_q_blks, causal, softmax_scale, rm, seed
        );
    } else if (D <= 96) {
        hif8_sdpa_varlen_fwd_kernel<T, 96><<<static_cast<unsigned int>(total_grid), 64, 0, stream>>>(
            Q, K, V, cu_seqlens_q, cu_seqlens_k, O, LSE, num_docs, H_q, H_kv, D, num_q_blks, causal, softmax_scale, rm, seed
        );
    } else {
        hif8_sdpa_varlen_fwd_kernel<T, 128><<<static_cast<unsigned int>(total_grid), 64, 0, stream>>>(
            Q, K, V, cu_seqlens_q, cu_seqlens_k, O, LSE, num_docs, H_q, H_kv, D, num_q_blks, causal, softmax_scale, rm, seed
        );
    }
}

template <typename T>
void launch_hif8_sdpa_varlen_bwd(
    const T* Q, const T* K, const T* V, const T* O, const T* dO, const float* LSE,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_k,
    T* dQ, T* dK, T* dV, float* D_buf,
    int64_t total_q, int64_t num_docs, int64_t H_q, int64_t H_kv, int64_t D,
    int64_t max_seqlen_q, int64_t max_seqlen_k,
    bool causal, float softmax_scale, int round_mode_fwd, int round_mode_bwd,
    bool quantize_grads_hif8, uint64_t seed, cudaStream_t stream
) {
    if (num_docs == 0 || max_seqlen_q == 0 || max_seqlen_k == 0) return;
    RoundMode rm_f = static_cast<RoundMode>(round_mode_fwd);
    RoundMode rm_b = static_cast<RoundMode>(round_mode_bwd);

    hif8_sdpa_bwd_preprocess_D_kernel<T><<<static_cast<unsigned int>(total_q * H_q), 32, 0, stream>>>(
        O, dO, D_buf, total_q, H_q, D, rm_b, seed
    );

    int64_t num_kv_blks = (max_seqlen_k + 31) / 32;
    int64_t grid_kv = num_docs * H_kv * num_kv_blks;
    int64_t num_q_blks = (max_seqlen_q + 31) / 32;
    int64_t grid_q = num_docs * H_q * num_q_blks;

    #define LAUNCH_BWD_PAIR(DPAD) \
        hif8_sdpa_bwd_dk_dv_kernel<T, DPAD><<<static_cast<unsigned int>(grid_kv), 64, 0, stream>>>( \
            Q, K, V, dO, LSE, D_buf, cu_seqlens_q, cu_seqlens_k, dK, dV, \
            num_docs, H_q, H_kv, D, num_kv_blks, causal, softmax_scale, rm_f, rm_b, quantize_grads_hif8, seed); \
        hif8_sdpa_bwd_dq_kernel<T, DPAD><<<static_cast<unsigned int>(grid_q), 64, 0, stream>>>( \
            Q, K, V, dO, LSE, D_buf, cu_seqlens_q, cu_seqlens_k, dQ, \
            num_docs, H_q, H_kv, D, num_q_blks, causal, softmax_scale, rm_f, rm_b, quantize_grads_hif8, seed)

    if (D <= 32) { LAUNCH_BWD_PAIR(32); }
    else if (D <= 64) { LAUNCH_BWD_PAIR(64); }
    else if (D <= 80) { LAUNCH_BWD_PAIR(80); }
    else if (D <= 96) { LAUNCH_BWD_PAIR(96); }
    else { LAUNCH_BWD_PAIR(128); }
    #undef LAUNCH_BWD_PAIR
}

#define INST_HIF8_FUSED(T) \
    template void launch_hif8_rmsnorm_quant<T>(const T*, const T*, uint8_t*, float*, int64_t, int64_t, float, float, int, uint64_t, bool, cudaStream_t); \
    template void launch_hif8_rmsnorm_bwd<T>(const T*, const T*, const T*, const float*, T*, float*, int64_t, int64_t, cudaStream_t); \
    template void launch_hif8_swiglu_quant<T>(const T*, uint8_t*, int64_t, int64_t, float, int, uint64_t, bool, cudaStream_t); \
    template void launch_hif8_swiglu_bwd<T>(const T*, const T*, T*, int64_t, int64_t, cudaStream_t); \
    template void launch_hif8_fused_gemm_act<T>(const uint8_t*, const uint8_t*, const T*, T*, uint8_t*, int64_t, int64_t, int64_t, float, float, int, bool, int, uint64_t, bool, cudaStream_t); \
    template void launch_hif8_fused_gemm_swiglu_quant<T>(const uint8_t*, const uint8_t*, const T*, uint8_t*, int64_t, int64_t, int64_t, float, float, int, uint64_t, bool, cudaStream_t); \
    template void launch_hif8_sdpa_varlen_fwd<T>(const T*, const T*, const T*, const int32_t*, const int32_t*, T*, float*, int64_t, int64_t, int64_t, int64_t, int64_t, bool, float, int, uint64_t, cudaStream_t); \
    template void launch_hif8_sdpa_varlen_bwd<T>(const T*, const T*, const T*, const T*, const T*, const float*, const int32_t*, const int32_t*, T*, T*, T*, float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool, float, int, int, bool, uint64_t, cudaStream_t);

INST_HIF8_FUSED(float)
INST_HIF8_FUSED(__nv_bfloat16)
INST_HIF8_FUSED(__half)

}  // namespace hif8

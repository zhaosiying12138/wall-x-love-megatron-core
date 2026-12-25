#include "hif4_common.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace hif4 {

// -----------------------------------------------------------------------------
// Warp sum reduction helper
// -----------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum_f32(float val) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFU, val, offset);
    }
    return val;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float gelu_exact_f32(float x) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

// =============================================================================
// 1. Fused RMSNorm + HiF4 Quantize (arbitrary rows, cols)
// =============================================================================
template <typename T, int NUM_WARPS>
__global__ void hif4_rmsnorm_quant_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    uint8_t* __restrict__ payload,
    uint32_t* __restrict__ meta,
    float* __restrict__ inv_rms_out,  // optional, can be nullptr
    int64_t rows,
    int64_t cols,
    int64_t num_blocks,
    float eps,
    bool stochastic,
    uint64_t seed,
    bool nan_on_inf
) {
    __shared__ float s_sum[NUM_WARPS];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_threads = NUM_WARPS * 32;

    const T* x_row = x + row * cols;

    // Pass 1: sum of squares
    float local_sq = 0.0f;
    for (int64_t c = tid; c < cols; c += num_threads) {
        float v = to_float(x_row[c]);
        local_sq += v * v;
    }
    local_sq = warp_sum_f32(local_sq);
    if (lane == 0) {
        s_sum[warp_id] = local_sq;
    }
    __syncthreads();

    float total_sq = (lane < NUM_WARPS) ? s_sum[lane] : 0.0f;
    if (warp_id == 0) {
        total_sq = warp_sum_f32(total_sq);
        if (lane == 0) {
            float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);
            s_sum[0] = inv_rms;
            if (inv_rms_out != nullptr) {
                inv_rms_out[row] = inv_rms;
            }
        }
    }
    __syncthreads();

    const float inv_rms = s_sum[0];

    // Pass 2: normalize + quantize per 64-element block in registers
    for (int64_t blk = warp_id; blk < num_blocks; blk += NUM_WARPS) {
        int64_t col0 = blk * 64 + lane * 2;
        int64_t col1 = col0 + 1;
        bool valid0 = (col0 < cols);
        bool valid1 = (col1 < cols);

        float y0 = valid0 ? (to_float(x_row[col0]) * inv_rms * to_float(weight[col0])) : 0.0f;
        float y1 = valid1 ? (to_float(x_row[col1]) * inv_rms * to_float(weight[col1])) : 0.0f;

        uint64_t quad_idx = (static_cast<uint64_t>(row) * static_cast<uint64_t>(num_blocks)
                             + static_cast<uint64_t>(blk)) * 16ULL
                            + static_cast<uint64_t>(lane >> 1);

        uint32_t blk_meta = 0U;
        uint8_t packed = warp_quantize_64_block(
            y0, y1, valid0, valid1, stochastic, quad_idx, seed, nan_on_inf, blk_meta
        );

        int64_t blk_linear = row * num_blocks + blk;
        payload[blk_linear * 32 + lane] = packed;
        if (lane == 0) {
            meta[blk_linear] = blk_meta;
        }
    }
}

// =============================================================================
// 2. Fused LayerNorm + HiF4 Quantize (arbitrary rows, cols; optional weight/bias)
// =============================================================================
template <typename T, int NUM_WARPS>
__global__ void hif4_layernorm_quant_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    uint8_t* __restrict__ payload,
    uint32_t* __restrict__ meta,
    float* __restrict__ mean_out,
    float* __restrict__ inv_std_out,
    int64_t rows,
    int64_t cols,
    int64_t num_blocks,
    float eps,
    bool stochastic,
    uint64_t seed,
    bool nan_on_inf
) {
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_sq[NUM_WARPS];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_threads = NUM_WARPS * 32;

    const T* x_row = x + row * cols;

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (int64_t c = tid; c < cols; c += num_threads) {
        float v = to_float(x_row[c]);
        local_sum += v;
        local_sq += v * v;
    }
    local_sum = warp_sum_f32(local_sum);
    local_sq = warp_sum_f32(local_sq);
    if (lane == 0) {
        s_sum[warp_id] = local_sum;
        s_sq[warp_id] = local_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float ts = (lane < NUM_WARPS) ? s_sum[lane] : 0.0f;
        float tq = (lane < NUM_WARPS) ? s_sq[lane] : 0.0f;
        ts = warp_sum_f32(ts);
        tq = warp_sum_f32(tq);
        if (lane == 0) {
            float inv_n = 1.0f / static_cast<float>(cols);
            float mean = ts * inv_n;
            float var = fmaxf(tq * inv_n - mean * mean, 0.0f);
            float inv_std = rsqrtf(var + eps);
            s_sum[0] = mean;
            s_sq[0] = inv_std;
            if (mean_out != nullptr) mean_out[row] = mean;
            if (inv_std_out != nullptr) inv_std_out[row] = inv_std;
        }
    }
    __syncthreads();

    const float mean = s_sum[0];
    const float inv_std = s_sq[0];

    for (int64_t blk = warp_id; blk < num_blocks; blk += NUM_WARPS) {
        int64_t col0 = blk * 64 + lane * 2;
        int64_t col1 = col0 + 1;
        bool valid0 = (col0 < cols);
        bool valid1 = (col1 < cols);

        float y0 = 0.0f, y1 = 0.0f;
        if (valid0) {
            y0 = (to_float(x_row[col0]) - mean) * inv_std;
            if (weight != nullptr) y0 *= to_float(weight[col0]);
            if (bias != nullptr) y0 += to_float(bias[col0]);
        }
        if (valid1) {
            y1 = (to_float(x_row[col1]) - mean) * inv_std;
            if (weight != nullptr) y1 *= to_float(weight[col1]);
            if (bias != nullptr) y1 += to_float(bias[col1]);
        }

        uint64_t quad_idx = (static_cast<uint64_t>(row) * static_cast<uint64_t>(num_blocks)
                             + static_cast<uint64_t>(blk)) * 16ULL
                            + static_cast<uint64_t>(lane >> 1);

        uint32_t blk_meta = 0U;
        uint8_t packed = warp_quantize_64_block(
            y0, y1, valid0, valid1, stochastic, quad_idx, seed, nan_on_inf, blk_meta
        );

        int64_t blk_linear = row * num_blocks + blk;
        payload[blk_linear * 32 + lane] = packed;
        if (lane == 0) {
            meta[blk_linear] = blk_meta;
        }
    }
}

// =============================================================================
// 3. Fused Elementwise Activations (SiLU / GELU) + HiF4 Quantize
// =============================================================================
enum class ActKind : int {
    SILU = 0,
    GELU_TANH = 1,
    GELU_EXACT = 2
};

template <typename T, int WARPS_PER_CTA, ActKind KIND>
__global__ void hif4_act_quant_kernel(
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

    const T* x_row = x + row * cols;
    auto apply_act = [](float v) -> float {
        if constexpr (KIND == ActKind::SILU) {
            return silu_f32(v);
        } else if constexpr (KIND == ActKind::GELU_TANH) {
            return gelu_tanh_f32(v);
        } else {
            return gelu_exact_f32(v);
        }
    };

    const int64_t blk_stride = static_cast<int64_t>(gridDim.y) * WARPS_PER_CTA;
    for (int64_t blk = static_cast<int64_t>(blockIdx.y) * WARPS_PER_CTA + warp_id;
         blk < num_blocks;
         blk += blk_stride) {
        const int64_t col0 = blk * 64 + lane * 2;
        const int64_t col1 = col0 + 1;
        bool valid0 = (col0 < cols);
        bool valid1 = (col1 < cols);

        float y0 = valid0 ? apply_act(to_float(x_row[col0])) : 0.0f;
        float y1 = valid1 ? apply_act(to_float(x_row[col1])) : 0.0f;

        uint64_t quad_idx = (static_cast<uint64_t>(row) * static_cast<uint64_t>(num_blocks)
                             + static_cast<uint64_t>(blk)) * 16ULL
                            + static_cast<uint64_t>(lane >> 1);

        uint32_t blk_meta = 0U;
        uint8_t packed = warp_quantize_64_block(
            y0, y1, valid0, valid1, stochastic, quad_idx, seed, nan_on_inf, blk_meta
        );

        int64_t blk_linear = row * num_blocks + blk;
        payload[blk_linear * 32 + lane] = packed;
        if (lane == 0) {
            meta[blk_linear] = blk_meta;
        }
    }
}

// =============================================================================
// 4. Fused SwiGLU + HiF4 Quantize: input [rows, 2*H] -> HiF4 [rows, H]
// =============================================================================
template <typename T, int WARPS_PER_CTA>
__global__ void hif4_swiglu_quant_kernel(
    const T* __restrict__ x,
    uint8_t* __restrict__ payload,
    uint32_t* __restrict__ meta,
    int64_t rows,
    int64_t H,
    int64_t num_blocks,
    bool stochastic,
    uint64_t seed,
    bool nan_on_inf
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const T* x_row = x + row * (2 * H);
    const int64_t blk_stride = static_cast<int64_t>(gridDim.y) * WARPS_PER_CTA;
    for (int64_t blk = static_cast<int64_t>(blockIdx.y) * WARPS_PER_CTA + warp_id;
         blk < num_blocks;
         blk += blk_stride) {
        const int64_t col0 = blk * 64 + lane * 2;
        const int64_t col1 = col0 + 1;
        bool valid0 = (col0 < H);
        bool valid1 = (col1 < H);

        float y0 = 0.0f, y1 = 0.0f;
        if (valid0) {
            float g0 = to_float(x_row[col0]);
            float u0 = to_float(x_row[H + col0]);
            y0 = silu_f32(g0) * u0;
        }
        if (valid1) {
            float g1 = to_float(x_row[col1]);
            float u1 = to_float(x_row[H + col1]);
            y1 = silu_f32(g1) * u1;
        }

        uint64_t quad_idx = (static_cast<uint64_t>(row) * static_cast<uint64_t>(num_blocks)
                             + static_cast<uint64_t>(blk)) * 16ULL
                            + static_cast<uint64_t>(lane >> 1);

        uint32_t blk_meta = 0U;
        uint8_t packed = warp_quantize_64_block(
            y0, y1, valid0, valid1, stochastic, quad_idx, seed, nan_on_inf, blk_meta
        );

        int64_t blk_linear = row * num_blocks + blk;
        payload[blk_linear * 32 + lane] = packed;
        if (lane == 0) {
            meta[blk_linear] = blk_meta;
        }
    }
}

// =============================================================================
// 5. Exact BF16/FP32 Backward Kernels for Fused Wrappers
// =============================================================================
template <typename T, int NUM_WARPS>
__global__ void hif4_rmsnorm_bwd_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const float* __restrict__ inv_rms,
    T* __restrict__ dx,
    float* __restrict__ d_weight_acc,  // zeroed [cols] fp32 buffer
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
        float g = to_float(dy_row[c]);
        float xv = to_float(x_row[c]);
        float w = to_float(weight[c]);
        local_dot += g * w * xv;
    }
    local_dot = warp_sum_f32(local_dot);
    if (lane == 0) s_dot[warp_id] = local_dot;
    __syncthreads();

    if (warp_id == 0) {
        float td = (lane < NUM_WARPS) ? s_dot[lane] : 0.0f;
        td = warp_sum_f32(td);
        if (lane == 0) s_dot[0] = td;
    }
    __syncthreads();

    const float mean_dot = (s_dot[0] * r * r) / static_cast<float>(cols);

    for (int64_t c = tid; c < cols; c += num_threads) {
        float g = to_float(dy_row[c]);
        float xv = to_float(x_row[c]);
        float w = to_float(weight[c]);
        float dx_val = r * (g * w - xv * mean_dot);
        dx_row[c] = from_float<T>(dx_val);
        if (d_weight_acc != nullptr) {
            atomicAdd(&d_weight_acc[c], g * xv * r);
        }
    }
}

template <typename T, int NUM_WARPS>
__global__ void hif4_layernorm_bwd_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const float* __restrict__ mean_buf,
    const float* __restrict__ inv_std_buf,
    T* __restrict__ dx,
    float* __restrict__ d_weight_acc,
    float* __restrict__ d_bias_acc,
    int64_t rows,
    int64_t cols
) {
    __shared__ float s_m1[NUM_WARPS];
    __shared__ float s_m2[NUM_WARPS];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_threads = NUM_WARPS * 32;

    const T* dy_row = dy + row * cols;
    const T* x_row = x + row * cols;
    T* dx_row = dx + row * cols;
    const float mean = mean_buf[row];
    const float inv_std = inv_std_buf[row];

    float l1 = 0.0f;
    float l2 = 0.0f;
    for (int64_t c = tid; c < cols; c += num_threads) {
        float g = to_float(dy_row[c]);
        float x_hat = (to_float(x_row[c]) - mean) * inv_std;
        float w = (weight != nullptr) ? to_float(weight[c]) : 1.0f;
        float dx_hat = g * w;
        l1 += dx_hat;
        l2 += dx_hat * x_hat;
    }
    l1 = warp_sum_f32(l1);
    l2 = warp_sum_f32(l2);
    if (lane == 0) {
        s_m1[warp_id] = l1;
        s_m2[warp_id] = l2;
    }
    __syncthreads();

    if (warp_id == 0) {
        float t1 = (lane < NUM_WARPS) ? s_m1[lane] : 0.0f;
        float t2 = (lane < NUM_WARPS) ? s_m2[lane] : 0.0f;
        t1 = warp_sum_f32(t1);
        t2 = warp_sum_f32(t2);
        if (lane == 0) {
            float inv_n = 1.0f / static_cast<float>(cols);
            s_m1[0] = t1 * inv_n;
            s_m2[0] = t2 * inv_n;
        }
    }
    __syncthreads();

    const float mean_dxhat = s_m1[0];
    const float mean_dxhat_xhat = s_m2[0];

    for (int64_t c = tid; c < cols; c += num_threads) {
        float g = to_float(dy_row[c]);
        float x_hat = (to_float(x_row[c]) - mean) * inv_std;
        float w = (weight != nullptr) ? to_float(weight[c]) : 1.0f;
        float dx_hat = g * w;
        float dx_val = inv_std * (dx_hat - mean_dxhat - x_hat * mean_dxhat_xhat);
        dx_row[c] = from_float<T>(dx_val);
        if (d_weight_acc != nullptr) atomicAdd(&d_weight_acc[c], g * x_hat);
        if (d_bias_acc != nullptr) atomicAdd(&d_bias_acc[c], g);
    }
}

template <typename T, ActKind KIND>
__global__ void hif4_act_bwd_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    T* __restrict__ dx,
    int64_t numel
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float g = to_float(dy[idx]);
    float xv = to_float(x[idx]);
    float deriv = 0.0f;
    if constexpr (KIND == ActKind::SILU) {
        float sig = 1.0f / (1.0f + expf(-xv));
        deriv = sig * (1.0f + xv * (1.0f - sig));
    } else if constexpr (KIND == ActKind::GELU_TANH) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        float x3 = xv * xv * xv;
        float inner = kSqrt2OverPi * (xv + kCoeff * x3);
        float th = tanhf(inner);
        float sech2 = 1.0f - th * th;
        float d_inner = kSqrt2OverPi * (1.0f + 3.0f * kCoeff * xv * xv);
        deriv = 0.5f * (1.0f + th) + 0.5f * xv * sech2 * d_inner;
    } else {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        constexpr float kInvSqrt2Pi = 0.3989422804014327f;
        float cdf = 0.5f * (1.0f + erff(xv * kInvSqrt2));
        float pdf = kInvSqrt2Pi * expf(-0.5f * xv * xv);
        deriv = cdf + xv * pdf;
    }
    dx[idx] = from_float<T>(g * deriv);
}

template <typename T>
__global__ void hif4_swiglu_bwd_kernel(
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
// Host Launchers
// =============================================================================
template <typename T>
void launch_hif4_rmsnorm_quant(
    const T* x, const T* weight, uint8_t* payload, uint32_t* meta, float* inv_rms_out,
    int64_t rows, int64_t cols, float eps, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
) {
    if (rows == 0 || cols == 0) return;
    constexpr int NUM_WARPS = 8;
    int64_t num_blocks = (cols + 63) / 64;
    hif4_rmsnorm_quant_kernel<T, NUM_WARPS><<<static_cast<unsigned int>(rows), NUM_WARPS * 32, 0, stream>>>(
        x, weight, payload, meta, inv_rms_out, rows, cols, num_blocks, eps, stochastic, seed, nan_on_inf
    );
}

template <typename T>
void launch_hif4_layernorm_quant(
    const T* x, const T* weight, const T* bias, uint8_t* payload, uint32_t* meta,
    float* mean_out, float* inv_std_out,
    int64_t rows, int64_t cols, float eps, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
) {
    if (rows == 0 || cols == 0) return;
    constexpr int NUM_WARPS = 8;
    int64_t num_blocks = (cols + 63) / 64;
    hif4_layernorm_quant_kernel<T, NUM_WARPS><<<static_cast<unsigned int>(rows), NUM_WARPS * 32, 0, stream>>>(
        x, weight, bias, payload, meta, mean_out, inv_std_out, rows, cols, num_blocks, eps, stochastic, seed, nan_on_inf
    );
}

template <typename T>
void launch_hif4_silu_quant(
    const T* x, uint8_t* payload, uint32_t* meta,
    int64_t rows, int64_t cols, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
) {
    if (rows == 0 || cols == 0) return;
    constexpr int WARPS = 4;
    int64_t num_blocks = (cols + 63) / 64;
    int64_t grid_y = (num_blocks + WARPS - 1) / WARPS;
    if (grid_y > 65535) grid_y = 65535;
    dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(grid_y));
    hif4_act_quant_kernel<T, WARPS, ActKind::SILU><<<grid, WARPS * 32, 0, stream>>>(
        x, payload, meta, rows, cols, num_blocks, stochastic, seed, nan_on_inf
    );
}

template <typename T>
void launch_hif4_gelu_quant(
    const T* x, uint8_t* payload, uint32_t* meta,
    int64_t rows, int64_t cols, bool approx_tanh, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
) {
    if (rows == 0 || cols == 0) return;
    constexpr int WARPS = 4;
    int64_t num_blocks = (cols + 63) / 64;
    int64_t grid_y = (num_blocks + WARPS - 1) / WARPS;
    if (grid_y > 65535) grid_y = 65535;
    dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(grid_y));
    if (approx_tanh) {
        hif4_act_quant_kernel<T, WARPS, ActKind::GELU_TANH><<<grid, WARPS * 32, 0, stream>>>(
            x, payload, meta, rows, cols, num_blocks, stochastic, seed, nan_on_inf
        );
    } else {
        hif4_act_quant_kernel<T, WARPS, ActKind::GELU_EXACT><<<grid, WARPS * 32, 0, stream>>>(
            x, payload, meta, rows, cols, num_blocks, stochastic, seed, nan_on_inf
        );
    }
}

template <typename T>
void launch_hif4_swiglu_quant(
    const T* x, uint8_t* payload, uint32_t* meta,
    int64_t rows, int64_t H, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
) {
    if (rows == 0 || H == 0) return;
    constexpr int WARPS = 4;
    int64_t num_blocks = (H + 63) / 64;
    int64_t grid_y = (num_blocks + WARPS - 1) / WARPS;
    if (grid_y > 65535) grid_y = 65535;
    dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(grid_y));
    hif4_swiglu_quant_kernel<T, WARPS><<<grid, WARPS * 32, 0, stream>>>(
        x, payload, meta, rows, H, num_blocks, stochastic, seed, nan_on_inf
    );
}

template <typename T>
void launch_hif4_rmsnorm_bwd(
    const T* dy, const T* x, const T* weight, const float* inv_rms,
    T* dx, float* d_weight_acc, int64_t rows, int64_t cols, cudaStream_t stream
) {
    if (rows == 0 || cols == 0) return;
    constexpr int NUM_WARPS = 8;
    hif4_rmsnorm_bwd_kernel<T, NUM_WARPS><<<static_cast<unsigned int>(rows), NUM_WARPS * 32, 0, stream>>>(
        dy, x, weight, inv_rms, dx, d_weight_acc, rows, cols
    );
}

template <typename T>
void launch_hif4_layernorm_bwd(
    const T* dy, const T* x, const T* weight, const float* mean_buf, const float* inv_std_buf,
    T* dx, float* d_weight_acc, float* d_bias_acc, int64_t rows, int64_t cols, cudaStream_t stream
) {
    if (rows == 0 || cols == 0) return;
    constexpr int NUM_WARPS = 8;
    hif4_layernorm_bwd_kernel<T, NUM_WARPS><<<static_cast<unsigned int>(rows), NUM_WARPS * 32, 0, stream>>>(
        dy, x, weight, mean_buf, inv_std_buf, dx, d_weight_acc, d_bias_acc, rows, cols
    );
}

template <typename T>
void launch_hif4_silu_bwd(const T* dy, const T* x, T* dx, int64_t numel, cudaStream_t stream) {
    if (numel == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((numel + threads - 1) / threads);
    hif4_act_bwd_kernel<T, ActKind::SILU><<<blocks, threads, 0, stream>>>(dy, x, dx, numel);
}

template <typename T>
void launch_hif4_gelu_bwd(const T* dy, const T* x, T* dx, int64_t numel, bool approx_tanh, cudaStream_t stream) {
    if (numel == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((numel + threads - 1) / threads);
    if (approx_tanh) {
        hif4_act_bwd_kernel<T, ActKind::GELU_TANH><<<blocks, threads, 0, stream>>>(dy, x, dx, numel);
    } else {
        hif4_act_bwd_kernel<T, ActKind::GELU_EXACT><<<blocks, threads, 0, stream>>>(dy, x, dx, numel);
    }
}

template <typename T>
void launch_hif4_swiglu_bwd(const T* dy, const T* x, T* dx, int64_t rows, int64_t H, cudaStream_t stream) {
    int64_t total = rows * H;
    if (total == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    hif4_swiglu_bwd_kernel<T><<<blocks, threads, 0, stream>>>(dy, x, dx, rows, H);
}

#define INSTANTIATE_FUSED(T) \
    template void launch_hif4_rmsnorm_quant<T>(const T*, const T*, uint8_t*, uint32_t*, float*, int64_t, int64_t, float, bool, uint64_t, bool, cudaStream_t); \
    template void launch_hif4_layernorm_quant<T>(const T*, const T*, const T*, uint8_t*, uint32_t*, float*, float*, int64_t, int64_t, float, bool, uint64_t, bool, cudaStream_t); \
    template void launch_hif4_silu_quant<T>(const T*, uint8_t*, uint32_t*, int64_t, int64_t, bool, uint64_t, bool, cudaStream_t); \
    template void launch_hif4_gelu_quant<T>(const T*, uint8_t*, uint32_t*, int64_t, int64_t, bool, bool, uint64_t, bool, cudaStream_t); \
    template void launch_hif4_swiglu_quant<T>(const T*, uint8_t*, uint32_t*, int64_t, int64_t, bool, uint64_t, bool, cudaStream_t); \
    template void launch_hif4_rmsnorm_bwd<T>(const T*, const T*, const T*, const float*, T*, float*, int64_t, int64_t, cudaStream_t); \
    template void launch_hif4_layernorm_bwd<T>(const T*, const T*, const T*, const float*, const float*, T*, float*, float*, int64_t, int64_t, cudaStream_t); \
    template void launch_hif4_silu_bwd<T>(const T*, const T*, T*, int64_t, cudaStream_t); \
    template void launch_hif4_gelu_bwd<T>(const T*, const T*, T*, int64_t, bool, cudaStream_t); \
    template void launch_hif4_swiglu_bwd<T>(const T*, const T*, T*, int64_t, int64_t, cudaStream_t);

INSTANTIATE_FUSED(float)
INSTANTIATE_FUSED(__nv_bfloat16)
INSTANTIATE_FUSED(__half)

}  // namespace hif4

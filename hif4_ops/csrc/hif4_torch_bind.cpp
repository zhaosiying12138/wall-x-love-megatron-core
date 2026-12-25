#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <tuple>
#include <vector>

namespace hif4 {

template <typename T>
void launch_hif4_quantize_1d(
    const T* x, uint8_t* payload, uint32_t* meta,
    int64_t rows, int64_t cols, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
);

template <typename T>
void launch_hif4_quantize_transpose(
    const T* x, uint8_t* payload_t, uint32_t* meta_t,
    int64_t R, int64_t C, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
);

template <typename T>
void launch_hif4_dequantize(
    const uint8_t* payload, const uint32_t* meta, T* out,
    int64_t rows, int64_t cols, cudaStream_t stream
);

template <typename T>
void launch_hif4_rht64(
    const T* x, const float* signs, T* out,
    int64_t rows, int64_t in_cols, int64_t out_cols, bool inverse, cudaStream_t stream
);

template <typename OutT>
void launch_hif4_gemm_sm120(
    const uint8_t* A_pay, const uint32_t* A_meta,
    const uint8_t* B_pay, const uint32_t* B_meta,
    const OutT* bias, OutT* C,
    int64_t batch, int64_t M, int64_t N, int64_t K_blocks,
    int64_t batch_stride_A_pay, int64_t batch_stride_A_meta,
    int64_t batch_stride_B_pay, int64_t batch_stride_B_meta,
    int64_t batch_stride_C, int mode, cudaStream_t stream
);

template <typename T>
void launch_hif4_rmsnorm_quant(
    const T* x, const T* weight, uint8_t* payload, uint32_t* meta, float* inv_rms_out,
    int64_t rows, int64_t cols, float eps, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
);

template <typename T>
void launch_hif4_layernorm_quant(
    const T* x, const T* weight, const T* bias, uint8_t* payload, uint32_t* meta,
    float* mean_out, float* inv_std_out,
    int64_t rows, int64_t cols, float eps, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
);

template <typename T>
void launch_hif4_silu_quant(
    const T* x, uint8_t* payload, uint32_t* meta,
    int64_t rows, int64_t cols, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
);

template <typename T>
void launch_hif4_gelu_quant(
    const T* x, uint8_t* payload, uint32_t* meta,
    int64_t rows, int64_t cols, bool approx_tanh, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
);

template <typename T>
void launch_hif4_swiglu_quant(
    const T* x, uint8_t* payload, uint32_t* meta,
    int64_t rows, int64_t H, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
);

template <typename T>
void launch_hif4_rmsnorm_bwd(
    const T* dy, const T* x, const T* weight, const float* inv_rms,
    T* dx, float* d_weight_acc, int64_t rows, int64_t cols, cudaStream_t stream
);

template <typename T>
void launch_hif4_layernorm_bwd(
    const T* dy, const T* x, const T* weight, const float* mean_buf, const float* inv_std_buf,
    T* dx, float* d_weight_acc, float* d_bias_acc, int64_t rows, int64_t cols, cudaStream_t stream
);

template <typename T>
void launch_hif4_silu_bwd(const T* dy, const T* x, T* dx, int64_t numel, cudaStream_t stream);

template <typename T>
void launch_hif4_gelu_bwd(const T* dy, const T* x, T* dx, int64_t numel, bool approx_tanh, cudaStream_t stream);

template <typename T>
void launch_hif4_swiglu_bwd(const T* dy, const T* x, T* dx, int64_t rows, int64_t H, cudaStream_t stream);

template <typename InT, typename OutT>
void launch_hif4_fused_rmsnorm_gemm(
    const InT* X, const InT* gamma, const uint8_t* B_pay, const uint32_t* B_meta,
    const OutT* bias, OutT* C, float* inv_rms_out,
    int64_t M, int64_t N, int64_t K, float eps,
    bool stochastic, uint64_t seed, bool nan_on_inf, int mode, cudaStream_t stream
);

template <typename InT, typename OutT>
void launch_hif4_fused_swiglu_gemm(
    const InT* gate_up, const uint8_t* B_pay, const uint32_t* B_meta,
    const OutT* bias, OutT* C,
    int64_t M, int64_t N, int64_t H,
    bool stochastic, uint64_t seed, bool nan_on_inf, int mode, cudaStream_t stream
);

template <typename InT, typename OutT>
void launch_hif4_fused_gelu_gemm(
    const InT* X, const uint8_t* B_pay, const uint32_t* B_meta,
    const OutT* bias, OutT* C,
    int64_t M, int64_t N, int64_t K, bool approx_tanh,
    bool stochastic, uint64_t seed, bool nan_on_inf, int mode, cudaStream_t stream
);

template <typename InT, typename OutT>
void launch_hif4_fused_silu_gemm(
    const InT* X, const uint8_t* B_pay, const uint32_t* B_meta,
    const OutT* bias, OutT* C,
    int64_t M, int64_t N, int64_t K,
    bool stochastic, uint64_t seed, bool nan_on_inf, int mode, cudaStream_t stream
);

template <typename OutT>
void launch_hif4_fused_gemm_act(
    const uint8_t* A_pay, const uint32_t* A_meta,
    const uint8_t* B_pay, const uint32_t* B_meta,
    const OutT* bias, OutT* C_out, uint8_t* C_pay, uint32_t* C_meta,
    int64_t M, int64_t N, int64_t K_blocks,
    int act_kind, bool out_hif4, bool stochastic_out, uint64_t seed_out, bool nan_on_inf, cudaStream_t stream
);

template <typename BiasT>
void launch_hif4_fused_gemm_swiglu_quant(
    const uint8_t* A_pay, const uint32_t* A_meta,
    const uint8_t* W_pay, const uint32_t* W_meta,
    const BiasT* bias,
    uint8_t* C_pay, uint32_t* C_meta,
    int64_t M, int64_t H, int64_t K_blocks,
    bool stochastic_out, uint64_t seed_out, bool nan_on_inf, cudaStream_t stream
);

template <typename T>
void launch_hif4_fused_rht_quant(
    const T* x, const float* signs, uint8_t* payload, uint32_t* meta,
    int64_t rows, int64_t cols, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
);

template <typename T>
void launch_hif4_fused_rht_quant_transpose(
    const T* x, const float* signs, uint8_t* payload_t, uint32_t* meta_t,
    int64_t R, int64_t C, bool stochastic, uint64_t seed, bool nan_on_inf, cudaStream_t stream
);

}  // namespace hif4

namespace {

inline uint32_t* get_meta_ptr(const torch::Tensor& meta) {
    TORCH_CHECK(
        meta.scalar_type() == torch::kInt32 || meta.scalar_type() == torch::kUInt32,
        "meta tensor must be int32 or uint32"
    );
    return reinterpret_cast<uint32_t*>(meta.data_ptr());
}

inline std::vector<int64_t> make_prefix_shape(const torch::Tensor& x, int64_t last1, int64_t last2 = -1) {
    std::vector<int64_t> s;
    for (int64_t i = 0; i < x.dim() - 1; ++i) {
        s.push_back(x.size(i));
    }
    s.push_back(last1);
    if (last2 >= 0) s.push_back(last2);
    return s;
}

#define DISPATCH_F16_BF16_F32(SCALAR_TYPE, NAME, ...) \
    switch (SCALAR_TYPE) { \
        case torch::kFloat32: { using scalar_t = float; __VA_ARGS__; break; } \
        case torch::kBFloat16: { using scalar_t = __nv_bfloat16; __VA_ARGS__; break; } \
        case torch::kHalf: { using scalar_t = __half; __VA_ARGS__; break; } \
        default: TORCH_CHECK(false, NAME, ": unsupported dtype ", SCALAR_TYPE); \
    } \
    C10_CUDA_KERNEL_LAUNCH_CHECK();

std::tuple<torch::Tensor, torch::Tensor> quantize_1d_op(
    torch::Tensor x,
    bool stochastic,
    int64_t seed,
    bool nan_on_inf
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA tensor");
    TORCH_CHECK(x.dim() >= 1, "x must have >= 1 dim");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();

    int64_t cols = x.size(-1);
    int64_t rows = (cols > 0) ? (x.numel() / cols) : 0;
    int64_t num_blocks = (cols + 63) / 64;

    auto pay_shape = make_prefix_shape(x, num_blocks, 32);
    auto meta_shape = make_prefix_shape(x, num_blocks);
    auto payload = torch::empty(pay_shape, x.options().dtype(torch::kUInt8));
    auto meta = torch::empty(meta_shape, x.options().dtype(torch::kInt32));

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "quantize_1d", {
        hif4::launch_hif4_quantize_1d<scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            payload.data_ptr<uint8_t>(),
            get_meta_ptr(meta),
            rows, cols, stochastic, static_cast<uint64_t>(seed), nan_on_inf, stream
        );
    });
    return {payload, meta};
}

std::tuple<torch::Tensor, torch::Tensor> quantize_transpose_op(
    torch::Tensor x,
    bool stochastic,
    int64_t seed,
    bool nan_on_inf
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2, "x must be 2D CUDA tensor");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();

    int64_t R = x.size(0);
    int64_t C = x.size(1);
    int64_t num_r_blocks = (R + 63) / 64;

    auto payload_t = torch::empty({C, num_r_blocks, 32}, x.options().dtype(torch::kUInt8));
    auto meta_t = torch::empty({C, num_r_blocks}, x.options().dtype(torch::kInt32));

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "quantize_transpose", {
        hif4::launch_hif4_quantize_transpose<scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            payload_t.data_ptr<uint8_t>(),
            get_meta_ptr(meta_t),
            R, C, stochastic, static_cast<uint64_t>(seed), nan_on_inf, stream
        );
    });
    return {payload_t, meta_t};
}

torch::Tensor dequantize_op(
    torch::Tensor payload,
    torch::Tensor meta,
    int64_t cols,
    torch::ScalarType out_dtype
) {
    TORCH_CHECK(payload.is_cuda() && meta.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(payload.dim() >= 2 && payload.size(-1) == 32, "payload must be [..., num_blocks, 32]");
    c10::cuda::CUDAGuard guard(payload.device());
    payload = payload.contiguous();
    meta = meta.contiguous();

    int64_t num_blocks = payload.size(-2);
    int64_t rows = (num_blocks > 0) ? (payload.numel() / (num_blocks * 32)) : 0;
    if (cols < 0) cols = num_blocks * 64;

    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < payload.dim() - 2; ++i) {
        out_shape.push_back(payload.size(i));
    }
    out_shape.push_back(cols);

    auto out = torch::empty(out_shape, payload.options().dtype(out_dtype));
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(out_dtype, "dequantize", {
        hif4::launch_hif4_dequantize<scalar_t>(
            payload.data_ptr<uint8_t>(),
            get_meta_ptr(meta),
            reinterpret_cast<scalar_t*>(out.data_ptr()),
            rows, cols, stream
        );
    });
    return out;
}

torch::Tensor rht64_op(
    torch::Tensor x,
    torch::Tensor signs,
    int64_t out_cols,
    bool inverse
) {
    TORCH_CHECK(x.is_cuda() && signs.is_cuda(), "x and signs must be CUDA tensors");
    TORCH_CHECK(signs.scalar_type() == torch::kFloat32 && signs.numel() == 64, "signs must be fp32[64]");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    signs = signs.contiguous();

    int64_t in_cols = x.size(-1);
    int64_t rows = (in_cols > 0) ? (x.numel() / in_cols) : 0;
    if (out_cols <= 0) out_cols = in_cols;

    auto out_shape = make_prefix_shape(x, out_cols);
    auto out = torch::empty(out_shape, x.options());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "rht64", {
        hif4::launch_hif4_rht64<scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            signs.data_ptr<float>(),
            reinterpret_cast<scalar_t*>(out.data_ptr()),
            rows, in_cols, out_cols, inverse, stream
        );
    });
    return out;
}

torch::Tensor gemm_op(
    torch::Tensor A_pay,
    torch::Tensor A_meta,
    torch::Tensor B_pay,
    torch::Tensor B_meta,
    c10::optional<torch::Tensor> bias_opt,
    torch::ScalarType out_dtype,
    int64_t mode
) {
    TORCH_CHECK(A_pay.is_cuda() && B_pay.is_cuda(), "GEMM inputs must be CUDA tensors");
    c10::cuda::CUDAGuard guard(A_pay.device());
    A_pay = A_pay.contiguous();
    A_meta = A_meta.contiguous();
    B_pay = B_pay.contiguous();
    B_meta = B_meta.contiguous();

    bool is_batched = (A_pay.dim() == 4);
    TORCH_CHECK(A_pay.dim() == 3 || A_pay.dim() == 4, "A_pay must be 3D or 4D");
    TORCH_CHECK(B_pay.dim() == 3 || B_pay.dim() == 4, "B_pay must be 3D or 4D");

    int64_t batch = is_batched ? A_pay.size(0) : 1;
    int64_t M = is_batched ? A_pay.size(1) : A_pay.size(0);
    int64_t K_blocks = is_batched ? A_pay.size(2) : A_pay.size(1);

    int64_t B_batch = (B_pay.dim() == 4) ? B_pay.size(0) : 1;
    int64_t N = (B_pay.dim() == 4) ? B_pay.size(1) : B_pay.size(0);
    int64_t BK_blocks = (B_pay.dim() == 4) ? B_pay.size(2) : B_pay.size(1);

    TORCH_CHECK(K_blocks == BK_blocks, "K_blocks mismatch between A and B");
    TORCH_CHECK(B_batch == 1 || B_batch == batch, "B batch size must be 1 or match A");

    int64_t bs_A_pay = is_batched ? (M * K_blocks * 32) : 0;
    int64_t bs_A_meta = is_batched ? (M * K_blocks) : 0;
    int64_t bs_B_pay = (B_batch == batch && is_batched) ? (N * K_blocks * 32) : 0;
    int64_t bs_B_meta = (B_batch == batch && is_batched) ? (N * K_blocks) : 0;
    int64_t bs_C = M * N;

    std::vector<int64_t> out_shape = is_batched ? std::vector<int64_t>{batch, M, N} : std::vector<int64_t>{M, N};
    auto C = torch::empty(out_shape, A_pay.options().dtype(out_dtype));

    torch::Tensor bias_cast;
    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda(), "bias must be CUDA tensor");
        bias_cast = bias_opt->to(out_dtype).contiguous();
        TORCH_CHECK(bias_cast.numel() == N, "bias numel must equal N");
        bias_ptr = bias_cast.data_ptr();
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(out_dtype, "gemm", {
        hif4::launch_hif4_gemm_sm120<scalar_t>(
            A_pay.data_ptr<uint8_t>(),
            get_meta_ptr(A_meta),
            B_pay.data_ptr<uint8_t>(),
            get_meta_ptr(B_meta),
            reinterpret_cast<const scalar_t*>(bias_ptr),
            reinterpret_cast<scalar_t*>(C.data_ptr()),
            batch, M, N, K_blocks,
            bs_A_pay, bs_A_meta, bs_B_pay, bs_B_meta, bs_C,
            static_cast<int>(mode), stream
        );
    });
    return C;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rmsnorm_quant_op(
    torch::Tensor x,
    torch::Tensor weight,
    double eps,
    bool stochastic,
    int64_t seed,
    bool nan_on_inf,
    bool save_stats
) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    weight = weight.to(x.scalar_type()).contiguous();

    int64_t cols = x.size(-1);
    int64_t rows = (cols > 0) ? (x.numel() / cols) : 0;
    int64_t num_blocks = (cols + 63) / 64;

    auto payload = torch::empty(make_prefix_shape(x, num_blocks, 32), x.options().dtype(torch::kUInt8));
    auto meta = torch::empty(make_prefix_shape(x, num_blocks), x.options().dtype(torch::kInt32));
    auto inv_rms = save_stats
        ? torch::empty({rows}, x.options().dtype(torch::kFloat32))
        : torch::empty({0}, x.options().dtype(torch::kFloat32));

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "rmsnorm_quant", {
        hif4::launch_hif4_rmsnorm_quant<scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            reinterpret_cast<const scalar_t*>(weight.data_ptr()),
            payload.data_ptr<uint8_t>(),
            get_meta_ptr(meta),
            save_stats ? inv_rms.data_ptr<float>() : nullptr,
            rows, cols, static_cast<float>(eps),
            stochastic, static_cast<uint64_t>(seed), nan_on_inf, stream
        );
    });
    return {payload, meta, inv_rms};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> layernorm_quant_op(
    torch::Tensor x,
    c10::optional<torch::Tensor> weight_opt,
    c10::optional<torch::Tensor> bias_opt,
    double eps,
    bool stochastic,
    int64_t seed,
    bool nan_on_inf,
    bool save_stats
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA tensor");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();

    int64_t cols = x.size(-1);
    int64_t rows = (cols > 0) ? (x.numel() / cols) : 0;
    int64_t num_blocks = (cols + 63) / 64;

    torch::Tensor w_t, b_t;
    const void* w_ptr = nullptr;
    const void* b_ptr = nullptr;
    if (weight_opt.has_value() && weight_opt->defined()) {
        TORCH_CHECK(weight_opt->is_cuda(), "weight must be CUDA tensor");
        w_t = weight_opt->to(x.scalar_type()).contiguous();
        w_ptr = w_t.data_ptr();
    }
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda(), "bias must be CUDA tensor");
        b_t = bias_opt->to(x.scalar_type()).contiguous();
        b_ptr = b_t.data_ptr();
    }

    auto payload = torch::empty(make_prefix_shape(x, num_blocks, 32), x.options().dtype(torch::kUInt8));
    auto meta = torch::empty(make_prefix_shape(x, num_blocks), x.options().dtype(torch::kInt32));
    auto mean_buf = save_stats
        ? torch::empty({rows}, x.options().dtype(torch::kFloat32))
        : torch::empty({0}, x.options().dtype(torch::kFloat32));
    auto inv_std_buf = save_stats
        ? torch::empty({rows}, x.options().dtype(torch::kFloat32))
        : torch::empty({0}, x.options().dtype(torch::kFloat32));

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "layernorm_quant", {
        hif4::launch_hif4_layernorm_quant<scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            reinterpret_cast<const scalar_t*>(w_ptr),
            reinterpret_cast<const scalar_t*>(b_ptr),
            payload.data_ptr<uint8_t>(),
            get_meta_ptr(meta),
            save_stats ? mean_buf.data_ptr<float>() : nullptr,
            save_stats ? inv_std_buf.data_ptr<float>() : nullptr,
            rows, cols, static_cast<float>(eps),
            stochastic, static_cast<uint64_t>(seed), nan_on_inf, stream
        );
    });
    return {payload, meta, mean_buf, inv_std_buf};
}

std::tuple<torch::Tensor, torch::Tensor> silu_quant_op(
    torch::Tensor x, bool stochastic, int64_t seed, bool nan_on_inf
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA tensor");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    int64_t cols = x.size(-1);
    int64_t rows = (cols > 0) ? (x.numel() / cols) : 0;
    int64_t num_blocks = (cols + 63) / 64;
    auto payload = torch::empty(make_prefix_shape(x, num_blocks, 32), x.options().dtype(torch::kUInt8));
    auto meta = torch::empty(make_prefix_shape(x, num_blocks), x.options().dtype(torch::kInt32));
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "silu_quant", {
        hif4::launch_hif4_silu_quant<scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            payload.data_ptr<uint8_t>(), get_meta_ptr(meta),
            rows, cols, stochastic, static_cast<uint64_t>(seed), nan_on_inf, stream
        );
    });
    return {payload, meta};
}

std::tuple<torch::Tensor, torch::Tensor> gelu_quant_op(
    torch::Tensor x, bool approx_tanh, bool stochastic, int64_t seed, bool nan_on_inf
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA tensor");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    int64_t cols = x.size(-1);
    int64_t rows = (cols > 0) ? (x.numel() / cols) : 0;
    int64_t num_blocks = (cols + 63) / 64;
    auto payload = torch::empty(make_prefix_shape(x, num_blocks, 32), x.options().dtype(torch::kUInt8));
    auto meta = torch::empty(make_prefix_shape(x, num_blocks), x.options().dtype(torch::kInt32));
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "gelu_quant", {
        hif4::launch_hif4_gelu_quant<scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            payload.data_ptr<uint8_t>(), get_meta_ptr(meta),
            rows, cols, approx_tanh, stochastic, static_cast<uint64_t>(seed), nan_on_inf, stream
        );
    });
    return {payload, meta};
}

std::tuple<torch::Tensor, torch::Tensor> swiglu_quant_op(
    torch::Tensor x, bool stochastic, int64_t seed, bool nan_on_inf
) {
    TORCH_CHECK(x.is_cuda() && (x.size(-1) % 2 == 0), "swiglu input last dim must be even CUDA tensor");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    int64_t cols = x.size(-1);
    int64_t H = cols / 2;
    int64_t rows = (cols > 0) ? (x.numel() / cols) : 0;
    int64_t num_blocks = (H + 63) / 64;
    auto payload = torch::empty(make_prefix_shape(x, num_blocks, 32), x.options().dtype(torch::kUInt8));
    auto meta = torch::empty(make_prefix_shape(x, num_blocks), x.options().dtype(torch::kInt32));
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "swiglu_quant", {
        hif4::launch_hif4_swiglu_quant<scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            payload.data_ptr<uint8_t>(), get_meta_ptr(meta),
            rows, H, stochastic, static_cast<uint64_t>(seed), nan_on_inf, stream
        );
    });
    return {payload, meta};
}

std::tuple<torch::Tensor, torch::Tensor> rmsnorm_bwd_op(
    torch::Tensor dy, torch::Tensor x, torch::Tensor weight, torch::Tensor inv_rms
) {
    TORCH_CHECK(dy.is_cuda() && x.is_cuda() && weight.is_cuda(), "CUDA tensors required");
    c10::cuda::CUDAGuard guard(x.device());
    dy = dy.to(x.scalar_type()).contiguous();
    x = x.contiguous();
    weight = weight.to(x.scalar_type()).contiguous();
    inv_rms = inv_rms.contiguous();

    int64_t cols = x.size(-1);
    int64_t rows = (cols > 0) ? (x.numel() / cols) : 0;
    auto dx = torch::empty_like(x);
    auto dw_acc = torch::zeros({cols}, x.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    DISPATCH_F16_BF16_F32(x.scalar_type(), "rmsnorm_bwd", {
        hif4::launch_hif4_rmsnorm_bwd<scalar_t>(
            reinterpret_cast<const scalar_t*>(dy.data_ptr()),
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            reinterpret_cast<const scalar_t*>(weight.data_ptr()),
            inv_rms.data_ptr<float>(),
            reinterpret_cast<scalar_t*>(dx.data_ptr()),
            dw_acc.data_ptr<float>(),
            rows, cols, stream
        );
    });
    return {dx, dw_acc.to(weight.scalar_type())};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> layernorm_bwd_op(
    torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> weight_opt,
    bool has_bias, torch::Tensor mean_buf, torch::Tensor inv_std_buf
) {
    TORCH_CHECK(dy.is_cuda() && x.is_cuda(), "CUDA tensors required");
    c10::cuda::CUDAGuard guard(x.device());
    dy = dy.to(x.scalar_type()).contiguous();
    x = x.contiguous();
    mean_buf = mean_buf.contiguous();
    inv_std_buf = inv_std_buf.contiguous();

    int64_t cols = x.size(-1);
    int64_t rows = (cols > 0) ? (x.numel() / cols) : 0;
    auto dx = torch::empty_like(x);

    bool has_w = weight_opt.has_value() && weight_opt->defined();
    torch::Tensor w_t;
    const void* w_ptr = nullptr;
    torch::Tensor dw_acc = has_w
        ? torch::zeros({cols}, x.options().dtype(torch::kFloat32))
        : torch::empty({0}, x.options().dtype(torch::kFloat32));
    if (has_w) {
        TORCH_CHECK(weight_opt->is_cuda(), "weight must be CUDA tensor");
        w_t = weight_opt->to(x.scalar_type()).contiguous();
        w_ptr = w_t.data_ptr();
    }
    torch::Tensor db_acc = has_bias
        ? torch::zeros({cols}, x.options().dtype(torch::kFloat32))
        : torch::empty({0}, x.options().dtype(torch::kFloat32));

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "layernorm_bwd", {
        hif4::launch_hif4_layernorm_bwd<scalar_t>(
            reinterpret_cast<const scalar_t*>(dy.data_ptr()),
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            reinterpret_cast<const scalar_t*>(w_ptr),
            mean_buf.data_ptr<float>(),
            inv_std_buf.data_ptr<float>(),
            reinterpret_cast<scalar_t*>(dx.data_ptr()),
            has_w ? dw_acc.data_ptr<float>() : nullptr,
            has_bias ? db_acc.data_ptr<float>() : nullptr,
            rows, cols, stream
        );
    });
    return {
        dx,
        has_w ? dw_acc.to(x.scalar_type()) : torch::Tensor(),
        has_bias ? db_acc.to(x.scalar_type()) : torch::Tensor()
    };
}

torch::Tensor silu_bwd_op(torch::Tensor dy, torch::Tensor x) {
    c10::cuda::CUDAGuard guard(x.device());
    dy = dy.to(x.scalar_type()).contiguous();
    x = x.contiguous();
    auto dx = torch::empty_like(x);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "silu_bwd", {
        hif4::launch_hif4_silu_bwd<scalar_t>(
            reinterpret_cast<const scalar_t*>(dy.data_ptr()),
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            reinterpret_cast<scalar_t*>(dx.data_ptr()),
            x.numel(), stream
        );
    });
    return dx;
}

torch::Tensor gelu_bwd_op(torch::Tensor dy, torch::Tensor x, bool approx_tanh) {
    c10::cuda::CUDAGuard guard(x.device());
    dy = dy.to(x.scalar_type()).contiguous();
    x = x.contiguous();
    auto dx = torch::empty_like(x);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "gelu_bwd", {
        hif4::launch_hif4_gelu_bwd<scalar_t>(
            reinterpret_cast<const scalar_t*>(dy.data_ptr()),
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            reinterpret_cast<scalar_t*>(dx.data_ptr()),
            x.numel(), approx_tanh, stream
        );
    });
    return dx;
}

torch::Tensor swiglu_bwd_op(torch::Tensor dy, torch::Tensor x) {
    c10::cuda::CUDAGuard guard(x.device());
    dy = dy.to(x.scalar_type()).contiguous();
    x = x.contiguous();
    int64_t cols = x.size(-1);
    int64_t H = cols / 2;
    int64_t rows = (cols > 0) ? (x.numel() / cols) : 0;
    auto dx = torch::empty_like(x);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "swiglu_bwd", {
        hif4::launch_hif4_swiglu_bwd<scalar_t>(
            reinterpret_cast<const scalar_t*>(dy.data_ptr()),
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            reinterpret_cast<scalar_t*>(dx.data_ptr()),
            rows, H, stream
        );
    });
    return dx;
}

// -----------------------------------------------------------------------------
// Holistic Compound Ops Bindings
// -----------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> fused_rmsnorm_gemm_op(
    torch::Tensor x,
    torch::Tensor norm_weight,
    torch::Tensor B_pay,
    torch::Tensor B_meta,
    c10::optional<torch::Tensor> bias_opt,
    double eps,
    bool stochastic,
    int64_t seed,
    bool nan_on_inf,
    int64_t mode,
    bool save_stats
) {
    TORCH_CHECK(x.is_cuda() && norm_weight.is_cuda() && B_pay.is_cuda() && B_meta.is_cuda(), "CUDA tensors required");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    norm_weight = norm_weight.to(x.scalar_type()).contiguous();
    B_pay = B_pay.contiguous();
    B_meta = B_meta.contiguous();

    int64_t K = x.size(-1);
    int64_t M = (K > 0) ? (x.numel() / K) : 0;
    int64_t N = B_pay.size(0);
    int64_t K_blocks = (K + 63) / 64;
    TORCH_CHECK(B_pay.size(1) == K_blocks, "K_blocks mismatch");

    auto out = torch::empty(make_prefix_shape(x, N), x.options());
    auto inv_rms = save_stats
        ? torch::empty({M}, x.options().dtype(torch::kFloat32))
        : torch::empty({0}, x.options().dtype(torch::kFloat32));

    torch::Tensor bias_cast;
    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda(), "bias must be CUDA tensor");
        bias_cast = bias_opt->to(x.scalar_type()).contiguous();
        bias_ptr = bias_cast.data_ptr();
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "fused_rmsnorm_gemm", {
        hif4::launch_hif4_fused_rmsnorm_gemm<scalar_t, scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            reinterpret_cast<const scalar_t*>(norm_weight.data_ptr()),
            B_pay.data_ptr<uint8_t>(),
            get_meta_ptr(B_meta),
            reinterpret_cast<const scalar_t*>(bias_ptr),
            reinterpret_cast<scalar_t*>(out.data_ptr()),
            save_stats ? inv_rms.data_ptr<float>() : nullptr,
            M, N, K, static_cast<float>(eps),
            stochastic, static_cast<uint64_t>(seed), nan_on_inf, static_cast<int>(mode), stream
        );
    });
    return {out, inv_rms};
}

torch::Tensor fused_swiglu_gemm_op(
    torch::Tensor gate_up,
    torch::Tensor B_pay,
    torch::Tensor B_meta,
    c10::optional<torch::Tensor> bias_opt,
    bool stochastic,
    int64_t seed,
    bool nan_on_inf,
    int64_t mode
) {
    TORCH_CHECK(gate_up.is_cuda() && B_pay.is_cuda() && B_meta.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(gate_up.size(-1) % 2 == 0, "gate_up last dim must be even");
    c10::cuda::CUDAGuard guard(gate_up.device());
    gate_up = gate_up.contiguous();
    B_pay = B_pay.contiguous();
    B_meta = B_meta.contiguous();

    int64_t H = gate_up.size(-1) / 2;
    int64_t M = (H > 0) ? (gate_up.numel() / (2 * H)) : 0;
    int64_t N = B_pay.size(0);
    TORCH_CHECK(B_pay.size(1) == (H + 63) / 64, "K_blocks mismatch");

    auto out = torch::empty(make_prefix_shape(gate_up, N), gate_up.options());
    torch::Tensor bias_cast;
    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda(), "bias must be CUDA tensor");
        bias_cast = bias_opt->to(gate_up.scalar_type()).contiguous();
        bias_ptr = bias_cast.data_ptr();
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(gate_up.scalar_type(), "fused_swiglu_gemm", {
        hif4::launch_hif4_fused_swiglu_gemm<scalar_t, scalar_t>(
            reinterpret_cast<const scalar_t*>(gate_up.data_ptr()),
            B_pay.data_ptr<uint8_t>(),
            get_meta_ptr(B_meta),
            reinterpret_cast<const scalar_t*>(bias_ptr),
            reinterpret_cast<scalar_t*>(out.data_ptr()),
            M, N, H,
            stochastic, static_cast<uint64_t>(seed), nan_on_inf, static_cast<int>(mode), stream
        );
    });
    return out;
}

torch::Tensor fused_gelu_gemm_op(
    torch::Tensor x,
    torch::Tensor B_pay,
    torch::Tensor B_meta,
    c10::optional<torch::Tensor> bias_opt,
    bool approx_tanh,
    bool stochastic,
    int64_t seed,
    bool nan_on_inf,
    int64_t mode
) {
    TORCH_CHECK(x.is_cuda() && B_pay.is_cuda() && B_meta.is_cuda(), "CUDA tensors required");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    B_pay = B_pay.contiguous();
    B_meta = B_meta.contiguous();

    int64_t K = x.size(-1);
    int64_t M = (K > 0) ? (x.numel() / K) : 0;
    int64_t N = B_pay.size(0);
    TORCH_CHECK(B_pay.size(1) == (K + 63) / 64, "K_blocks mismatch");

    auto out = torch::empty(make_prefix_shape(x, N), x.options());
    torch::Tensor bias_cast;
    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda(), "bias must be CUDA tensor");
        bias_cast = bias_opt->to(x.scalar_type()).contiguous();
        bias_ptr = bias_cast.data_ptr();
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "fused_gelu_gemm", {
        hif4::launch_hif4_fused_gelu_gemm<scalar_t, scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            B_pay.data_ptr<uint8_t>(),
            get_meta_ptr(B_meta),
            reinterpret_cast<const scalar_t*>(bias_ptr),
            reinterpret_cast<scalar_t*>(out.data_ptr()),
            M, N, K, approx_tanh,
            stochastic, static_cast<uint64_t>(seed), nan_on_inf, static_cast<int>(mode), stream
        );
    });
    return out;
}

torch::Tensor fused_silu_gemm_op(
    torch::Tensor x,
    torch::Tensor B_pay,
    torch::Tensor B_meta,
    c10::optional<torch::Tensor> bias_opt,
    bool stochastic,
    int64_t seed,
    bool nan_on_inf,
    int64_t mode
) {
    TORCH_CHECK(x.is_cuda() && B_pay.is_cuda() && B_meta.is_cuda(), "CUDA tensors required");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    B_pay = B_pay.contiguous();
    B_meta = B_meta.contiguous();

    int64_t K = x.size(-1);
    int64_t M = (K > 0) ? (x.numel() / K) : 0;
    int64_t N = B_pay.size(0);
    TORCH_CHECK(B_pay.size(1) == (K + 63) / 64, "K_blocks mismatch");

    auto out = torch::empty(make_prefix_shape(x, N), x.options());
    torch::Tensor bias_cast;
    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda(), "bias must be CUDA tensor");
        bias_cast = bias_opt->to(x.scalar_type()).contiguous();
        bias_ptr = bias_cast.data_ptr();
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "fused_silu_gemm", {
        hif4::launch_hif4_fused_silu_gemm<scalar_t, scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            B_pay.data_ptr<uint8_t>(),
            get_meta_ptr(B_meta),
            reinterpret_cast<const scalar_t*>(bias_ptr),
            reinterpret_cast<scalar_t*>(out.data_ptr()),
            M, N, K,
            stochastic, static_cast<uint64_t>(seed), nan_on_inf, static_cast<int>(mode), stream
        );
    });
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_gemm_act_op(
    torch::Tensor A_pay,
    torch::Tensor A_meta,
    torch::Tensor B_pay,
    torch::Tensor B_meta,
    c10::optional<torch::Tensor> bias_opt,
    int64_t act_kind,
    bool out_hif4,
    bool stochastic_out,
    int64_t seed_out,
    bool nan_on_inf,
    torch::ScalarType out_dtype
) {
    TORCH_CHECK(A_pay.is_cuda() && B_pay.is_cuda(), "CUDA tensors required");
    c10::cuda::CUDAGuard guard(A_pay.device());
    A_pay = A_pay.contiguous();
    A_meta = A_meta.contiguous();
    B_pay = B_pay.contiguous();
    B_meta = B_meta.contiguous();

    int64_t M = A_pay.size(0);
    int64_t K_blocks = A_pay.size(1);
    int64_t N = B_pay.size(0);
    TORCH_CHECK(B_pay.size(1) == K_blocks, "K_blocks mismatch");

    int64_t N_blocks = (N + 63) / 64;
    auto C_out = out_hif4
        ? torch::empty({0}, A_pay.options().dtype(out_dtype))
        : torch::empty({M, N}, A_pay.options().dtype(out_dtype));
    auto C_pay = out_hif4
        ? torch::empty({M, N_blocks, 32}, A_pay.options().dtype(torch::kUInt8))
        : torch::empty({0}, A_pay.options().dtype(torch::kUInt8));
    auto C_meta = out_hif4
        ? torch::empty({M, N_blocks}, A_pay.options().dtype(torch::kInt32))
        : torch::empty({0}, A_pay.options().dtype(torch::kInt32));

    torch::Tensor bias_cast;
    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda(), "bias must be CUDA tensor");
        bias_cast = bias_opt->to(out_dtype).contiguous();
        bias_ptr = bias_cast.data_ptr();
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(out_dtype, "fused_gemm_act", {
        hif4::launch_hif4_fused_gemm_act<scalar_t>(
            A_pay.data_ptr<uint8_t>(),
            get_meta_ptr(A_meta),
            B_pay.data_ptr<uint8_t>(),
            get_meta_ptr(B_meta),
            reinterpret_cast<const scalar_t*>(bias_ptr),
            out_hif4 ? nullptr : reinterpret_cast<scalar_t*>(C_out.data_ptr()),
            out_hif4 ? C_pay.data_ptr<uint8_t>() : nullptr,
            out_hif4 ? get_meta_ptr(C_meta) : nullptr,
            M, N, K_blocks, static_cast<int>(act_kind), out_hif4,
            stochastic_out, static_cast<uint64_t>(seed_out), nan_on_inf, stream
        );
    });
    return {C_out, C_pay, C_meta};
}

std::tuple<torch::Tensor, torch::Tensor> fused_gemm_swiglu_quant_op(
    torch::Tensor A_pay,
    torch::Tensor A_meta,
    torch::Tensor W_pay,
    torch::Tensor W_meta,
    c10::optional<torch::Tensor> bias_opt,
    bool stochastic_out,
    int64_t seed_out,
    bool nan_on_inf
) {
    TORCH_CHECK(A_pay.is_cuda() && W_pay.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(W_pay.size(0) % 2 == 0, "W_pay first dim must be even (2*H)");
    c10::cuda::CUDAGuard guard(A_pay.device());
    A_pay = A_pay.contiguous();
    A_meta = A_meta.contiguous();
    W_pay = W_pay.contiguous();
    W_meta = W_meta.contiguous();

    int64_t M = A_pay.size(0);
    int64_t K_blocks = A_pay.size(1);
    int64_t H = W_pay.size(0) / 2;
    TORCH_CHECK(W_pay.size(1) == K_blocks, "K_blocks mismatch");

    int64_t H_blocks = (H + 63) / 64;
    auto C_pay = torch::empty({M, H_blocks, 32}, A_pay.options().dtype(torch::kUInt8));
    auto C_meta = torch::empty({M, H_blocks}, A_pay.options().dtype(torch::kInt32));

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda(), "bias must be CUDA tensor");
        auto b_c = bias_opt->contiguous();
        TORCH_CHECK(b_c.numel() == 2 * H, "bias numel must equal 2*H");
        DISPATCH_F16_BF16_F32(b_c.scalar_type(), "fused_gemm_swiglu_quant", {
            hif4::launch_hif4_fused_gemm_swiglu_quant<scalar_t>(
                A_pay.data_ptr<uint8_t>(), get_meta_ptr(A_meta),
                W_pay.data_ptr<uint8_t>(), get_meta_ptr(W_meta),
                reinterpret_cast<const scalar_t*>(b_c.data_ptr()),
                C_pay.data_ptr<uint8_t>(), get_meta_ptr(C_meta),
                M, H, K_blocks, stochastic_out, static_cast<uint64_t>(seed_out), nan_on_inf, stream
            );
        });
    } else {
        hif4::launch_hif4_fused_gemm_swiglu_quant<__nv_bfloat16>(
            A_pay.data_ptr<uint8_t>(), get_meta_ptr(A_meta),
            W_pay.data_ptr<uint8_t>(), get_meta_ptr(W_meta),
            nullptr,
            C_pay.data_ptr<uint8_t>(), get_meta_ptr(C_meta),
            M, H, K_blocks, stochastic_out, static_cast<uint64_t>(seed_out), nan_on_inf, stream
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {C_pay, C_meta};
}

std::tuple<torch::Tensor, torch::Tensor> fused_rht_quant_op(
    torch::Tensor x,
    torch::Tensor signs,
    bool stochastic,
    int64_t seed,
    bool nan_on_inf
) {
    TORCH_CHECK(x.is_cuda() && signs.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(signs.scalar_type() == torch::kFloat32 && signs.numel() == 64, "signs must be fp32[64]");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    signs = signs.contiguous();

    int64_t cols = x.size(-1);
    int64_t rows = (cols > 0) ? (x.numel() / cols) : 0;
    int64_t num_blocks = (cols + 63) / 64;

    auto payload = torch::empty(make_prefix_shape(x, num_blocks, 32), x.options().dtype(torch::kUInt8));
    auto meta = torch::empty(make_prefix_shape(x, num_blocks), x.options().dtype(torch::kInt32));

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "fused_rht_quant", {
        hif4::launch_hif4_fused_rht_quant<scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            signs.data_ptr<float>(),
            payload.data_ptr<uint8_t>(),
            get_meta_ptr(meta),
            rows, cols, stochastic, static_cast<uint64_t>(seed), nan_on_inf, stream
        );
    });
    return {payload, meta};
}

std::tuple<torch::Tensor, torch::Tensor> fused_rht_quant_transpose_op(
    torch::Tensor x,
    torch::Tensor signs,
    bool stochastic,
    int64_t seed,
    bool nan_on_inf
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && signs.is_cuda(), "2D CUDA x and CUDA signs required");
    TORCH_CHECK(signs.scalar_type() == torch::kFloat32 && signs.numel() == 64, "signs must be fp32[64]");
    c10::cuda::CUDAGuard guard(x.device());
    x = x.contiguous();
    signs = signs.contiguous();

    int64_t R = x.size(0);
    int64_t C = x.size(1);
    int64_t num_r_blocks = (R + 63) / 64;

    auto payload_t = torch::empty({C, num_r_blocks, 32}, x.options().dtype(torch::kUInt8));
    auto meta_t = torch::empty({C, num_r_blocks}, x.options().dtype(torch::kInt32));

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_F16_BF16_F32(x.scalar_type(), "fused_rht_quant_transpose", {
        hif4::launch_hif4_fused_rht_quant_transpose<scalar_t>(
            reinterpret_cast<const scalar_t*>(x.data_ptr()),
            signs.data_ptr<float>(),
            payload_t.data_ptr<uint8_t>(),
            get_meta_ptr(meta_t),
            R, C, stochastic, static_cast<uint64_t>(seed), nan_on_inf, stream
        );
    });
    return {payload_t, meta_t};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_1d", &quantize_1d_op, "HiF4 1D block-64 quantize");
    m.def("quantize_transpose", &quantize_transpose_op, "HiF4 fused transpose + 1D quantize");
    m.def("dequantize", &dequantize_op, "HiF4 1D dequantize");
    m.def("rht64", &rht64_op, "Block-64 Sylvester Walsh-Hadamard transform");
    m.def("gemm", &gemm_op, "SM120 HiF4 Tensor Core GEMM (Path A s4 Karatsuba / Path B bf16 TC)");
    m.def("rmsnorm_quant", &rmsnorm_quant_op, "Fused RMSNorm + HiF4 quantize");
    m.def("layernorm_quant", &layernorm_quant_op, "Fused LayerNorm + HiF4 quantize");
    m.def("silu_quant", &silu_quant_op, "Fused SiLU + HiF4 quantize");
    m.def("gelu_quant", &gelu_quant_op, "Fused GELU + HiF4 quantize");
    m.def("swiglu_quant", &swiglu_quant_op, "Fused SwiGLU + HiF4 quantize");
    m.def("rmsnorm_bwd", &rmsnorm_bwd_op, "RMSNorm backward");
    m.def("layernorm_bwd", &layernorm_bwd_op, "LayerNorm backward");
    m.def("silu_bwd", &silu_bwd_op, "SiLU backward");
    m.def("gelu_bwd", &gelu_bwd_op, "GELU backward");
    m.def("swiglu_bwd", &swiglu_bwd_op, "SwiGLU backward");
    m.def("fused_rmsnorm_gemm", &fused_rmsnorm_gemm_op, "Holistic single-kernel RMSNorm + HiF4 + SM120 GEMM");
    m.def("fused_swiglu_gemm", &fused_swiglu_gemm_op, "Holistic single-kernel SwiGLU + HiF4 + SM120 GEMM");
    m.def("fused_gelu_gemm", &fused_gelu_gemm_op, "Holistic single-kernel GELU + HiF4 + SM120 GEMM");
    m.def("fused_silu_gemm", &fused_silu_gemm_op, "Holistic single-kernel SiLU + HiF4 + SM120 GEMM");
    m.def("fused_gemm_act", &fused_gemm_act_op, "Holistic SM120 GEMM + epilogue activation (+ optional HiF4 output)");
    m.def("fused_gemm_swiglu_quant", &fused_gemm_swiglu_quant_op, "Holistic paired-N GEMM(fc1) + SwiGLU + HiF4 quantize");
    m.def("fused_rht_quant", &fused_rht_quant_op, "Fused RHT64 + HiF4 quantize (no BF16 intermediate)");
    m.def("fused_rht_quant_transpose", &fused_rht_quant_transpose_op, "Fused RHT64 + transpose + HiF4 quantize");
}

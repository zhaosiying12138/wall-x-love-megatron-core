#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <vector>

namespace hif8 {

template <typename T>
void launch_hif8_quantize(
    const T* x, uint8_t* out, int64_t numel,
    float scale, int round_mode, uint64_t seed, bool saturate,
    cudaStream_t stream);

template <typename T>
void launch_hif8_quantize_transpose(
    const T* x, uint8_t* out_t, int64_t R, int64_t C,
    float scale, int round_mode, uint64_t seed, bool saturate,
    cudaStream_t stream);

template <typename T>
void launch_hif8_dequantize(
    const uint8_t* codes, T* out, int64_t numel, float scale,
    cudaStream_t stream);

template <typename OutT>
void launch_hif8_gemm_sm120(
    const uint8_t* A, const uint8_t* B, const OutT* bias, OutT* C,
    int64_t batch, int64_t M, int64_t N, int64_t K, float out_scale,
    int64_t batch_stride_A, int64_t batch_stride_B, int64_t batch_stride_C,
    cudaStream_t stream);

template <typename T>
void launch_hif8_rmsnorm_quant(
    const T* x, const T* weight, uint8_t* out, float* inv_rms_out,
    int64_t rows, int64_t cols, float eps, float scale,
    int rmode, uint64_t seed, bool saturate, cudaStream_t stream);

template <typename T>
void launch_hif8_rmsnorm_bwd(
    const T* dy, const T* x, const T* weight, const float* inv_rms,
    T* dx, float* d_weight_acc, int64_t rows, int64_t cols,
    cudaStream_t stream);

template <typename T>
void launch_hif8_swiglu_quant(
    const T* x, uint8_t* out, int64_t rows, int64_t H,
    float scale, int rmode, uint64_t seed, bool saturate,
    cudaStream_t stream);

template <typename T>
void launch_hif8_swiglu_bwd(
    const T* dy, const T* x, T* dx, int64_t rows, int64_t H,
    cudaStream_t stream);

template <typename OutT>
void launch_hif8_fused_gemm_act(
    const uint8_t* A, const uint8_t* B, const OutT* bias,
    OutT* C_out, uint8_t* C_hif8,
    int64_t M, int64_t N, int64_t K, float out_scale, float scale_out,
    int act_kind, bool out_hif8, int rmode_out, uint64_t seed_out, bool saturate_out,
    cudaStream_t stream);

template <typename BiasT>
void launch_hif8_fused_gemm_swiglu_quant(
    const uint8_t* A, const uint8_t* W, const BiasT* bias,
    uint8_t* C_hif8, int64_t M, int64_t H, int64_t K,
    float out_scale, float scale_out, int rmode_out, uint64_t seed_out, bool saturate_out,
    cudaStream_t stream);

template <typename T>
void launch_hif8_sdpa_varlen_fwd(
    const T* Q, const T* K, const T* V,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_k,
    T* O, float* LSE,
    int64_t num_docs, int64_t H_q, int64_t H_kv, int64_t D,
    int64_t max_seqlen_q, bool causal, float softmax_scale,
    int round_mode, uint64_t seed, cudaStream_t stream);

template <typename T>
void launch_hif8_sdpa_varlen_bwd(
    const T* Q, const T* K, const T* V, const T* O, const T* dO, const float* LSE,
    const int32_t* cu_seqlens_q, const int32_t* cu_seqlens_k,
    T* dQ, T* dK, T* dV, float* D_buf,
    int64_t total_q, int64_t num_docs, int64_t H_q, int64_t H_kv, int64_t D,
    int64_t max_seqlen_q, int64_t max_seqlen_k, bool causal, float softmax_scale,
    int round_mode_fwd, int round_mode_bwd, bool quantize_grads_hif8,
    uint64_t seed, cudaStream_t stream);

} // namespace hif8

namespace {

inline torch::ScalarType resolve_out_dtype(int64_t out_dtype) {
    if (out_dtype == 0) return torch::kBFloat16;
    if (out_dtype == 1) return torch::kFloat16;
    if (out_dtype == 2) return torch::kFloat32;
    TORCH_CHECK(false, "Invalid out_dtype: expected 0 (bf16), 1 (fp16), or 2 (fp32)");
}

#define HIF8_DISPATCH_FLOAT_TYPES(STYPE, ...) \
    switch (STYPE) { \
        case torch::kBFloat16: { using scalar_t = __nv_bfloat16; __VA_ARGS__(); break; } \
        case torch::kFloat16:  { using scalar_t = __half; __VA_ARGS__(); break; } \
        case torch::kFloat32:  { using scalar_t = float; __VA_ARGS__(); break; } \
        default: TORCH_CHECK(false, "Unsupported HiF8 float dtype (expected bf16, fp16, or fp32)"); \
    }

torch::Tensor quantize(
    torch::Tensor x,
    double scale,
    int64_t round_mode,
    int64_t seed,
    bool saturate
) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    c10::cuda::CUDAGuard guard(x.device());
    auto xc = x.contiguous();
    auto out = torch::empty(xc.sizes(), xc.options().dtype(torch::kUInt8));
    if (xc.numel() == 0) return out;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    HIF8_DISPATCH_FLOAT_TYPES(xc.scalar_type(), [&]() {
        hif8::launch_hif8_quantize<scalar_t>(
            reinterpret_cast<const scalar_t*>(xc.data_ptr()),
            out.data_ptr<uint8_t>(),
            xc.numel(),
            static_cast<float>(scale),
            static_cast<int>(round_mode),
            static_cast<uint64_t>(seed),
            saturate,
            stream
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor quantize_transpose(
    torch::Tensor x,
    double scale,
    int64_t round_mode,
    int64_t seed,
    bool saturate
) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "x must be 2D [R, C]");
    c10::cuda::CUDAGuard guard(x.device());
    auto xc = x.contiguous();
    int64_t R = xc.size(0);
    int64_t C = xc.size(1);
    auto out = torch::empty({C, R}, xc.options().dtype(torch::kUInt8));
    if (R == 0 || C == 0) return out;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    HIF8_DISPATCH_FLOAT_TYPES(xc.scalar_type(), [&]() {
        hif8::launch_hif8_quantize_transpose<scalar_t>(
            reinterpret_cast<const scalar_t*>(xc.data_ptr()),
            out.data_ptr<uint8_t>(),
            R, C,
            static_cast<float>(scale),
            static_cast<int>(round_mode),
            static_cast<uint64_t>(seed),
            saturate,
            stream
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor dequantize(
    torch::Tensor codes,
    double scale,
    int64_t out_dtype
) {
    TORCH_CHECK(codes.is_cuda(), "codes must be a CUDA tensor");
    TORCH_CHECK(codes.scalar_type() == torch::kUInt8, "codes must be uint8");
    c10::cuda::CUDAGuard guard(codes.device());
    auto cc = codes.contiguous();
    auto stype = resolve_out_dtype(out_dtype);
    auto out = torch::empty(cc.sizes(), cc.options().dtype(stype));
    if (cc.numel() == 0) return out;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    HIF8_DISPATCH_FLOAT_TYPES(stype, [&]() {
        hif8::launch_hif8_dequantize<scalar_t>(
            cc.data_ptr<uint8_t>(),
            reinterpret_cast<scalar_t*>(out.data_ptr()),
            cc.numel(),
            static_cast<float>(scale),
            stream
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor gemm(
    torch::Tensor A,
    torch::Tensor B,
    c10::optional<torch::Tensor> bias_opt,
    double out_scale,
    int64_t out_dtype
) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
    TORCH_CHECK(A.scalar_type() == torch::kUInt8 && B.scalar_type() == torch::kUInt8,
                "A and B must be uint8 HiF8 codes");
    TORCH_CHECK(A.dim() >= 2 && B.dim() >= 2, "A and B must have at least 2 dimensions");
    c10::cuda::CUDAGuard guard(A.device());

    auto Ac = A.contiguous();
    auto Bc = B.contiguous();
    int64_t M = Ac.size(-2);
    int64_t K = Ac.size(-1);
    int64_t N = Bc.size(-2);
    TORCH_CHECK(Bc.size(-1) == K, "GEMM K mismatch between A and B");

    int64_t batch_A = Ac.numel() / std::max<int64_t>(M * K, 1);
    int64_t batch_B = Bc.numel() / std::max<int64_t>(N * K, 1);
    TORCH_CHECK(batch_B == 1 || batch_B == batch_A,
                "B batch count must be 1 or match A batch count");

    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < Ac.dim() - 2; ++i) out_shape.push_back(Ac.size(i));
    out_shape.push_back(M);
    out_shape.push_back(N);

    auto stype = resolve_out_dtype(out_dtype);
    auto C = torch::empty(out_shape, Ac.options().dtype(stype));
    if (M == 0 || N == 0 || batch_A == 0) return C;
    if (K == 0) {
        C.zero_();
        return C;
    }

    torch::Tensor bias_c;
    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda(), "bias must be a CUDA tensor");
        TORCH_CHECK(bias_opt->dim() == 1 && bias_opt->size(0) == N, "bias must have shape [N]");
        bias_c = bias_opt->to(stype).contiguous();
        bias_ptr = bias_c.data_ptr();
    }

    int64_t stride_A = M * K;
    int64_t stride_B = (batch_B == 1) ? 0 : (N * K);
    int64_t stride_C = M * N;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    HIF8_DISPATCH_FLOAT_TYPES(stype, [&]() {
        hif8::launch_hif8_gemm_sm120<scalar_t>(
            Ac.data_ptr<uint8_t>(),
            Bc.data_ptr<uint8_t>(),
            reinterpret_cast<const scalar_t*>(bias_ptr),
            reinterpret_cast<scalar_t*>(C.data_ptr()),
            batch_A, M, N, K,
            static_cast<float>(out_scale),
            stride_A, stride_B, stride_C,
            stream
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

std::vector<torch::Tensor> rmsnorm_quant(
    torch::Tensor x,
    torch::Tensor weight,
    double eps,
    double scale,
    int64_t round_mode,
    int64_t seed,
    bool saturate,
    bool return_inv_rms
) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "x and weight must be CUDA tensors");
    TORCH_CHECK(x.dim() >= 1 && weight.dim() == 1, "Invalid dims for rmsnorm_quant");
    TORCH_CHECK(x.size(-1) == weight.size(0), "weight size mismatch");
    TORCH_CHECK(x.scalar_type() == weight.scalar_type(), "x and weight dtype must match");
    c10::cuda::CUDAGuard guard(x.device());

    auto xc = x.contiguous();
    auto wc = weight.contiguous();
    int64_t cols = xc.size(-1);
    int64_t rows = xc.numel() / std::max<int64_t>(cols, 1);

    auto out = torch::empty(xc.sizes(), xc.options().dtype(torch::kUInt8));
    torch::Tensor inv_rms;
    float* inv_rms_ptr = nullptr;
    if (return_inv_rms) {
        std::vector<int64_t> rshape(xc.sizes().begin(), xc.sizes().end() - 1);
        inv_rms = torch::empty(rshape, xc.options().dtype(torch::kFloat32));
        inv_rms_ptr = inv_rms.data_ptr<float>();
    } else {
        inv_rms = torch::empty({0}, xc.options().dtype(torch::kFloat32));
    }
    if (rows == 0 || cols == 0) return {out, inv_rms};

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    HIF8_DISPATCH_FLOAT_TYPES(xc.scalar_type(), [&]() {
        hif8::launch_hif8_rmsnorm_quant<scalar_t>(
            reinterpret_cast<const scalar_t*>(xc.data_ptr()),
            reinterpret_cast<const scalar_t*>(wc.data_ptr()),
            out.data_ptr<uint8_t>(),
            inv_rms_ptr,
            rows, cols,
            static_cast<float>(eps),
            static_cast<float>(scale),
            static_cast<int>(round_mode),
            static_cast<uint64_t>(seed),
            saturate,
            stream
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, inv_rms};
}

std::vector<torch::Tensor> rmsnorm_bwd(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor inv_rms
) {
    TORCH_CHECK(dy.is_cuda() && x.is_cuda() && weight.is_cuda() && inv_rms.is_cuda(),
                "All rmsnorm_bwd inputs must be CUDA tensors");
    TORCH_CHECK(dy.sizes() == x.sizes(), "dy and x shapes must match");
    TORCH_CHECK(dy.scalar_type() == x.scalar_type() && weight.scalar_type() == x.scalar_type(),
                "dy, x, weight dtypes must match");
    TORCH_CHECK(inv_rms.scalar_type() == torch::kFloat32, "inv_rms must be float32");
    c10::cuda::CUDAGuard guard(x.device());

    auto dyc = dy.contiguous();
    auto xc = x.contiguous();
    auto wc = weight.contiguous();
    auto irc = inv_rms.contiguous();
    int64_t cols = xc.size(-1);
    int64_t rows = xc.numel() / std::max<int64_t>(cols, 1);

    auto dx = torch::empty_like(xc);
    auto d_weight_acc = torch::zeros({cols}, xc.options().dtype(torch::kFloat32));
    if (rows == 0 || cols == 0) {
        return {dx, d_weight_acc.to(xc.scalar_type())};
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    HIF8_DISPATCH_FLOAT_TYPES(xc.scalar_type(), [&]() {
        hif8::launch_hif8_rmsnorm_bwd<scalar_t>(
            reinterpret_cast<const scalar_t*>(dyc.data_ptr()),
            reinterpret_cast<const scalar_t*>(xc.data_ptr()),
            reinterpret_cast<const scalar_t*>(wc.data_ptr()),
            irc.data_ptr<float>(),
            reinterpret_cast<scalar_t*>(dx.data_ptr()),
            d_weight_acc.data_ptr<float>(),
            rows, cols,
            stream
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, d_weight_acc.to(xc.scalar_type())};
}

torch::Tensor swiglu_quant(
    torch::Tensor x,
    double scale,
    int64_t round_mode,
    int64_t seed,
    bool saturate
) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.dim() >= 1 && (x.size(-1) % 2 == 0), "x last dim must be even (2*H)");
    c10::cuda::CUDAGuard guard(x.device());

    auto xc = x.contiguous();
    int64_t H = xc.size(-1) / 2;
    int64_t rows = xc.numel() / std::max<int64_t>(2 * H, 1);
    std::vector<int64_t> out_shape(xc.sizes().begin(), xc.sizes().end());
    out_shape.back() = H;
    auto out = torch::empty(out_shape, xc.options().dtype(torch::kUInt8));
    if (rows == 0 || H == 0) return out;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    HIF8_DISPATCH_FLOAT_TYPES(xc.scalar_type(), [&]() {
        hif8::launch_hif8_swiglu_quant<scalar_t>(
            reinterpret_cast<const scalar_t*>(xc.data_ptr()),
            out.data_ptr<uint8_t>(),
            rows, H,
            static_cast<float>(scale),
            static_cast<int>(round_mode),
            static_cast<uint64_t>(seed),
            saturate,
            stream
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor swiglu_bwd(
    torch::Tensor dy,
    torch::Tensor x
) {
    TORCH_CHECK(dy.is_cuda() && x.is_cuda(), "dy and x must be CUDA tensors");
    TORCH_CHECK(dy.scalar_type() == x.scalar_type(), "dy and x dtypes must match");
    TORCH_CHECK(x.size(-1) == dy.size(-1) * 2, "x last dim must be 2 * dy last dim");
    c10::cuda::CUDAGuard guard(x.device());

    auto dyc = dy.contiguous();
    auto xc = x.contiguous();
    int64_t H = dyc.size(-1);
    int64_t rows = dyc.numel() / std::max<int64_t>(H, 1);
    auto dx = torch::empty_like(xc);
    if (rows == 0 || H == 0) return dx;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    HIF8_DISPATCH_FLOAT_TYPES(xc.scalar_type(), [&]() {
        hif8::launch_hif8_swiglu_bwd<scalar_t>(
            reinterpret_cast<const scalar_t*>(dyc.data_ptr()),
            reinterpret_cast<const scalar_t*>(xc.data_ptr()),
            reinterpret_cast<scalar_t*>(dx.data_ptr()),
            rows, H,
            stream
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}

torch::Tensor fused_gemm_act(
    torch::Tensor A,
    torch::Tensor B,
    c10::optional<torch::Tensor> bias_opt,
    double out_scale,
    double scale_out,
    int64_t act_kind,
    bool out_hif8,
    int64_t out_dtype,
    int64_t round_mode_out,
    int64_t seed_out,
    bool saturate_out
) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "fused_gemm_act expects 2D A and B");
    TORCH_CHECK(A.scalar_type() == torch::kUInt8 && B.scalar_type() == torch::kUInt8,
                "A and B must be uint8 HiF8 codes");
    c10::cuda::CUDAGuard guard(A.device());

    auto Ac = A.contiguous();
    auto Bc = B.contiguous();
    int64_t M = Ac.size(0);
    int64_t K = Ac.size(1);
    int64_t N = Bc.size(0);
    TORCH_CHECK(Bc.size(1) == K, "GEMM K mismatch");

    auto stype = resolve_out_dtype(out_dtype);
    torch::Tensor bias_c;
    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda(), "bias must be a CUDA tensor");
        TORCH_CHECK(bias_opt->dim() == 1 && bias_opt->size(0) == N, "bias must have shape [N]");
        bias_c = bias_opt->to(stype).contiguous();
        bias_ptr = bias_c.data_ptr();
    }

    torch::Tensor C_out;
    torch::Tensor C_hif8;
    if (out_hif8) {
        C_hif8 = torch::empty({M, N}, Ac.options().dtype(torch::kUInt8));
    } else {
        C_out = torch::empty({M, N}, Ac.options().dtype(stype));
    }
    if (M == 0 || N == 0) return out_hif8 ? C_hif8 : C_out;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    HIF8_DISPATCH_FLOAT_TYPES(stype, [&]() {
        hif8::launch_hif8_fused_gemm_act<scalar_t>(
            Ac.data_ptr<uint8_t>(),
            Bc.data_ptr<uint8_t>(),
            reinterpret_cast<const scalar_t*>(bias_ptr),
            out_hif8 ? nullptr : reinterpret_cast<scalar_t*>(C_out.data_ptr()),
            out_hif8 ? C_hif8.data_ptr<uint8_t>() : nullptr,
            M, N, K,
            static_cast<float>(out_scale),
            static_cast<float>(scale_out),
            static_cast<int>(act_kind),
            out_hif8,
            static_cast<int>(round_mode_out),
            static_cast<uint64_t>(seed_out),
            saturate_out,
            stream
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_hif8 ? C_hif8 : C_out;
}

torch::Tensor fused_gemm_swiglu_quant(
    torch::Tensor A,
    torch::Tensor W,
    c10::optional<torch::Tensor> bias_opt,
    double out_scale,
    double scale_out,
    int64_t round_mode_out,
    int64_t seed_out,
    bool saturate_out,
    int64_t bias_dtype
) {
    TORCH_CHECK(A.is_cuda() && W.is_cuda(), "A and W must be CUDA tensors");
    TORCH_CHECK(A.dim() == 2 && W.dim() == 2, "fused_gemm_swiglu_quant expects 2D A and W");
    TORCH_CHECK(A.scalar_type() == torch::kUInt8 && W.scalar_type() == torch::kUInt8,
                "A and W must be uint8 HiF8 codes");
    TORCH_CHECK(W.size(0) % 2 == 0, "W rows must be even (2*H)");
    TORCH_CHECK(W.size(1) == A.size(1), "GEMM K mismatch");
    c10::cuda::CUDAGuard guard(A.device());

    auto Ac = A.contiguous();
    auto Wc = W.contiguous();
    int64_t M = Ac.size(0);
    int64_t K = Ac.size(1);
    int64_t H = Wc.size(0) / 2;

    auto out = torch::empty({M, H}, Ac.options().dtype(torch::kUInt8));
    if (M == 0 || H == 0) return out;

    auto stype = resolve_out_dtype(bias_dtype);
    torch::Tensor bias_c;
    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda(), "bias must be a CUDA tensor");
        TORCH_CHECK(bias_opt->dim() == 1 && bias_opt->size(0) == 2 * H, "bias must have shape [2*H]");
        stype = bias_opt->scalar_type();
        bias_c = bias_opt->contiguous();
        bias_ptr = bias_c.data_ptr();
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    HIF8_DISPATCH_FLOAT_TYPES(stype, [&]() {
        hif8::launch_hif8_fused_gemm_swiglu_quant<scalar_t>(
            Ac.data_ptr<uint8_t>(),
            Wc.data_ptr<uint8_t>(),
            reinterpret_cast<const scalar_t*>(bias_ptr),
            out.data_ptr<uint8_t>(),
            M, H, K,
            static_cast<float>(out_scale),
            static_cast<float>(scale_out),
            static_cast<int>(round_mode_out),
            static_cast<uint64_t>(seed_out),
            saturate_out,
            stream
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> sdpa_varlen_fwd(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor cu_seqlens_q,
    torch::Tensor cu_seqlens_k,
    int64_t max_seqlen_q,
    bool causal,
    double softmax_scale,
    int64_t round_mode,
    int64_t seed
) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(), "Q, K, V must be CUDA tensors");
    TORCH_CHECK(cu_seqlens_q.is_cuda() && cu_seqlens_k.is_cuda(),
                "cu_seqlens_q and cu_seqlens_k must be CUDA tensors");
    TORCH_CHECK(Q.dim() == 3 && K.dim() == 3 && V.dim() == 3,
                "Q, K, V must be [total_tokens, heads, D]");
    TORCH_CHECK(cu_seqlens_q.scalar_type() == torch::kInt32 &&
                cu_seqlens_k.scalar_type() == torch::kInt32,
                "cu_seqlens must be int32");
    TORCH_CHECK(Q.scalar_type() == K.scalar_type() && Q.scalar_type() == V.scalar_type(),
                "Q, K, V dtypes must match");
    c10::cuda::CUDAGuard guard(Q.device());

    auto Qc = Q.contiguous();
    auto Kc = K.contiguous();
    auto Vc = V.contiguous();
    auto cuq = cu_seqlens_q.contiguous();
    auto cuk = cu_seqlens_k.contiguous();

    int64_t total_q = Qc.size(0);
    int64_t H_q = Qc.size(1);
    int64_t D = Qc.size(2);
    int64_t H_kv = Kc.size(1);
    int64_t num_docs = cuq.size(0) - 1;

    TORCH_CHECK(Kc.size(2) == D && Vc.size(2) == D && Vc.size(1) == H_kv && Vc.size(0) == Kc.size(0),
                "K/V shape mismatch");
    TORCH_CHECK(D <= 128 && (H_q % H_kv == 0), "Require D <= 128 and H_q divisible by H_kv");
    TORCH_CHECK(num_docs >= 0 && cuk.size(0) == num_docs + 1, "cu_seqlens size mismatch");

    auto O = torch::empty_like(Qc);
    auto LSE = torch::empty({total_q, H_q}, Qc.options().dtype(torch::kFloat32));
    if (total_q == 0 || num_docs == 0 || max_seqlen_q == 0) {
        O.zero_();
        LSE.zero_();
        return {O, LSE};
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    HIF8_DISPATCH_FLOAT_TYPES(Qc.scalar_type(), [&]() {
        hif8::launch_hif8_sdpa_varlen_fwd<scalar_t>(
            reinterpret_cast<const scalar_t*>(Qc.data_ptr()),
            reinterpret_cast<const scalar_t*>(Kc.data_ptr()),
            reinterpret_cast<const scalar_t*>(Vc.data_ptr()),
            cuq.data_ptr<int32_t>(),
            cuk.data_ptr<int32_t>(),
            reinterpret_cast<scalar_t*>(O.data_ptr()),
            LSE.data_ptr<float>(),
            num_docs, H_q, H_kv, D, max_seqlen_q, causal,
            static_cast<float>(softmax_scale),
            static_cast<int>(round_mode),
            static_cast<uint64_t>(seed),
            stream
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {O, LSE};
}

std::vector<torch::Tensor> sdpa_varlen_bwd(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor O,
    torch::Tensor dO,
    torch::Tensor LSE,
    torch::Tensor cu_seqlens_q,
    torch::Tensor cu_seqlens_k,
    int64_t max_seqlen_q,
    int64_t max_seqlen_k,
    bool causal,
    double softmax_scale,
    int64_t round_mode_fwd,
    int64_t round_mode_bwd,
    bool quantize_grads_hif8,
    int64_t seed
) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda() && O.is_cuda() && dO.is_cuda() && LSE.is_cuda(),
                "Q, K, V, O, dO, LSE must be CUDA tensors");
    TORCH_CHECK(cu_seqlens_q.is_cuda() && cu_seqlens_k.is_cuda(),
                "cu_seqlens_q and cu_seqlens_k must be CUDA tensors");
    c10::cuda::CUDAGuard guard(Q.device());

    auto Qc = Q.contiguous();
    auto Kc = K.contiguous();
    auto Vc = V.contiguous();
    auto Oc = O.contiguous();
    auto dOc = dO.contiguous();
    auto LSEc = LSE.to(torch::kFloat32).contiguous();
    auto cuq = cu_seqlens_q.contiguous();
    auto cuk = cu_seqlens_k.contiguous();

    int64_t total_q = Qc.size(0);
    int64_t H_q = Qc.size(1);
    int64_t D = Qc.size(2);
    int64_t H_kv = Kc.size(1);
    int64_t num_docs = cuq.size(0) - 1;

    auto dQ = torch::zeros_like(Qc);
    auto dK = torch::zeros_like(Kc);
    auto dV = torch::zeros_like(Vc);
    if (total_q == 0 || num_docs == 0 || max_seqlen_q == 0 || max_seqlen_k == 0) {
        return {dQ, dK, dV};
    }

    auto D_buf = torch::empty({total_q * H_q}, Qc.options().dtype(torch::kFloat32));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    HIF8_DISPATCH_FLOAT_TYPES(Qc.scalar_type(), [&]() {
        hif8::launch_hif8_sdpa_varlen_bwd<scalar_t>(
            reinterpret_cast<const scalar_t*>(Qc.data_ptr()),
            reinterpret_cast<const scalar_t*>(Kc.data_ptr()),
            reinterpret_cast<const scalar_t*>(Vc.data_ptr()),
            reinterpret_cast<const scalar_t*>(Oc.data_ptr()),
            reinterpret_cast<const scalar_t*>(dOc.data_ptr()),
            LSEc.data_ptr<float>(),
            cuq.data_ptr<int32_t>(),
            cuk.data_ptr<int32_t>(),
            reinterpret_cast<scalar_t*>(dQ.data_ptr()),
            reinterpret_cast<scalar_t*>(dK.data_ptr()),
            reinterpret_cast<scalar_t*>(dV.data_ptr()),
            D_buf.data_ptr<float>(),
            total_q, num_docs, H_q, H_kv, D,
            max_seqlen_q, max_seqlen_k, causal,
            static_cast<float>(softmax_scale),
            static_cast<int>(round_mode_fwd),
            static_cast<int>(round_mode_bwd),
            quantize_grads_hif8,
            static_cast<uint64_t>(seed),
            stream
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dQ, dK, dV};
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize", &quantize, "Quantize tensor to HiFloat8");
    m.def("quantize_transpose", &quantize_transpose, "Quantize + transpose 2D tensor to HiFloat8");
    m.def("dequantize", &dequantize, "Dequantize HiFloat8 codes to bf16/fp16/fp32");
    m.def("gemm", &gemm, "SM120 Tensor Core HiFloat8 GEMM C = out_scale * (A @ B^T) + bias");
    m.def("rmsnorm_quant", &rmsnorm_quant, "Fused RMSNorm + HiFloat8 quantization");
    m.def("rmsnorm_bwd", &rmsnorm_bwd, "RMSNorm backward");
    m.def("swiglu_quant", &swiglu_quant, "Fused SwiGLU + HiFloat8 quantization");
    m.def("swiglu_bwd", &swiglu_bwd, "SwiGLU backward");
    m.def("fused_gemm_act", &fused_gemm_act, "Fused HiFloat8 GEMM + bias + activation (+ quantize)");
    m.def("fused_gemm_swiglu_quant", &fused_gemm_swiglu_quant, "Fused HiFloat8 GEMM + SwiGLU + quantize");
    m.def("sdpa_varlen_fwd", &sdpa_varlen_fwd, "Holistic HiFloat8 Varlen GQA FlashAttention forward");
    m.def("sdpa_varlen_bwd", &sdpa_varlen_bwd, "Holistic HiFloat8 Varlen GQA FlashAttention backward");
}

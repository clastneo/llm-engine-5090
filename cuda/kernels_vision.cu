// Native Blackwell sm_120a CUDA Vision Encoder for Qwen3.8-27B (qwen3_5_vision).
// Implements exact 27-layer BF16 Vision Transformer:
// - 3D Patch Embed (Conv3d [1152, 3, 2, 16, 16] via cuBLAS BF16 GEMM) + bias
// - Bilinear 48x48 Pos Embed interpolation (align_corners=True, 2x2 merge-block order)
// - Axial 2D Vision Rotary Positional Embedding (theta=10000, head_dim=72, spatial_dim=36)
// - 27x ViT Blocks (LayerNorm + QKV + 2D RoPE + Full FP32 Multi-Head Attention + Proj + GELU-tanh MLP)
// - 2x2 Spatial Merger (LayerNorm(1152) -> [S/4, 4608] -> FC1 + exact GELU -> FC2 -> [S/4, 5120] FP32)

#include "config.hpp"
#include "common.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace llm5090 {

constexpr int VIS_DEPTH = 27;
constexpr int VIS_DIM = 1152;
constexpr int VIS_HEADS = 16;
constexpr int VIS_HEAD_DIM = 72;   // 1152 / 16
constexpr int VIS_MLP_DIM = 4304;
constexpr int VIS_MERGE_DIM = 4608; // 1152 * 4
constexpr int VIS_OUT_DIM = 5120;
constexpr int VIS_PATCH_IN = 1536;  // 3 * 2 * 16 * 16
constexpr int VIS_POS_SIDE = 48;    // sqrt(2304)
constexpr float VIS_LN_EPS = 1e-6f;
constexpr float VIS_ROPE_THETA = 10000.0f;

struct CVisionBlock {
    const void* norm1_w;
    const void* norm1_b;
    const void* qkv_w;
    const void* qkv_b;
    const void* proj_w;
    const void* proj_b;
    const void* norm2_w;
    const void* norm2_b;
    const void* fc1_w;
    const void* fc1_b;
    const void* fc2_w;
    const void* fc2_b;
};

struct CVisionWeights {
    const void* patch_w;
    const void* patch_b;
    const void* pos_embed;
    CVisionBlock blocks[VIS_DEPTH];
    const void* merger_norm_w;
    const void* merger_norm_b;
    const void* merger_fc1_w;
    const void* merger_fc1_b;
    const void* merger_fc2_w;
    const void* merger_fc2_b;
};

struct CVisionScratch {
    void* patches_bf16; // [max_patches, 1536] BF16
    float* hidden_f32;  // [max_patches, 1152] FP32
    void* norm_bf16;    // [max_patches, 1152] BF16
    float* qkv_f32;     // [max_patches, 3456] FP32
    void* attn_bf16;    // [max_patches, 1152] BF16
    float* mlp_f32;     // [max_patches, 4304] FP32 (>= (max_patches/4)*4608)
    void* mlp_bf16;     // [max_patches, 4304] BF16 (>= (max_patches/4)*4608)
    float* out_f32;     // [max_patches/4, 5120] FP32
};

namespace {

static cublasHandle_t g_vis_cublas = nullptr;

static cublasHandle_t get_vis_cublas(cudaStream_t s) {
    if (!g_vis_cublas) {
        if (cublasCreate(&g_vis_cublas) != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "[vision] cublasCreate failed\n");
            std::exit(1);
        }
        cublasSetMathMode(g_vis_cublas, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(g_vis_cublas, s);
    return g_vis_cublas;
}

// Compute C[M_tokens, N_out] FP32 = A[M_tokens, K] BF16 @ W[N_out, K]^T BF16
static void vis_gemm_bf16_f32(
    cublasHandle_t h,
    const void* A_bf16,
    const void* W_bf16,
    float* C_f32,
    int M_tokens,
    int N_out,
    int K) {
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N_out, M_tokens, K,
        &alpha, W_bf16, CUDA_R_16BF, K,
        A_bf16, CUDA_R_16BF, K,
        &beta, C_f32, CUDA_R_32F, N_out,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[vision] cublasGemmEx failed: %d (M=%d N=%d K=%d)\n", (int)st, M_tokens, N_out, K);
        std::exit(1);
    }
}

// Add patch_embed bias + bilinearly interpolated 48x48 pos_embed (align_corners=True, 2x2 merge-block order)
__global__ void vis_add_bias_and_pos_kernel(
    float* __restrict__ hidden,            // [S, 1152] in-place
    const __nv_bfloat16* __restrict__ bias,// [1152]
    const __nv_bfloat16* __restrict__ pos, // [2304, 1152]
    int h_p,
    int w_p) {
    int p = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= VIS_DIM) return;

    int w_m = w_p >> 1;
    int mb_h = p / (w_m * 4);
    int rem = p - mb_h * (w_m * 4);
    int mb_w = rem >> 2;
    int sub = rem & 3;
    int hp = (mb_h << 1) + (sub >> 1);
    int wp = (mb_w << 1) + (sub & 1);

    float fy = (h_p > 1) ? ((float)hp * (float)(VIS_POS_SIDE - 1) / (float)(h_p - 1)) : 0.0f;
    float fx = (w_p > 1) ? ((float)wp * (float)(VIS_POS_SIDE - 1) / (float)(w_p - 1)) : 0.0f;
    int y0 = (int)floorf(fy);
    int x0 = (int)floorf(fx);
    int y1 = min(y0 + 1, VIS_POS_SIDE - 1);
    int x1 = min(x0 + 1, VIS_POS_SIDE - 1);
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;

    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;

    float pe =
        w00 * __bfloat162float(pos[(size_t)(y0 * VIS_POS_SIDE + x0) * VIS_DIM + c]) +
        w01 * __bfloat162float(pos[(size_t)(y0 * VIS_POS_SIDE + x1) * VIS_DIM + c]) +
        w10 * __bfloat162float(pos[(size_t)(y1 * VIS_POS_SIDE + x0) * VIS_DIM + c]) +
        w11 * __bfloat162float(pos[(size_t)(y1 * VIS_POS_SIDE + x1) * VIS_DIM + c]);

    size_t idx = (size_t)p * VIS_DIM + c;
    hidden[idx] += __bfloat162float(bias[c]) + pe;
}

// Standard LayerNorm(VIS_DIM=1152, eps=1e-6) FP32 -> BF16
__global__ void __launch_bounds__(256)
vis_layernorm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out) {
    int p = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float* xp = x + (size_t)p * VIS_DIM;
    __nv_bfloat16* op = out + (size_t)p * VIS_DIM;

    float sum = 0.0f;
    for (int c = tid; c < VIS_DIM; c += 256) sum += xp[c];
    sum = warp_sum(sum);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    __shared__ float s_mean, s_inv;
    if (warp == 0) {
        float t = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) s_mean = t * (1.0f / (float)VIS_DIM);
    }
    __syncthreads();
    float mean = s_mean;

    float vsq = 0.0f;
    for (int c = tid; c < VIS_DIM; c += 256) {
        float d = xp[c] - mean;
        vsq = fmaf(d, d, vsq);
    }
    vsq = warp_sum(vsq);
    if (lane == 0) sm[warp] = vsq;
    __syncthreads();
    if (warp == 0) {
        float t = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) s_inv = rsqrtf(t * (1.0f / (float)VIS_DIM) + VIS_LN_EPS);
    }
    __syncthreads();
    float inv = s_inv;

    for (int c = tid; c < VIS_DIM; c += 256) {
        float y = (xp[c] - mean) * inv * __bfloat162float(w[c]) + __bfloat162float(b[c]);
        op[c] = __float2bfloat16(y);
    }
}

// Add qkv bias + apply Axial 2D Vision RoPE in-place on qkv[S, 3, 16, 72]
__global__ void __launch_bounds__(256)
vis_qkv_bias_rope_kernel(
    float* __restrict__ qkv,               // [S, 3456]
    const __nv_bfloat16* __restrict__ bias,// [3456]
    int h_p,
    int w_p) {
    int p = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    float* row = qkv + (size_t)p * (3 * VIS_DIM);

    // 1. Add bias to all 3456 elements
    for (int i = tid; i < 3 * VIS_DIM; i += 256) {
        row[i] += __bfloat162float(bias[i]);
    }
    __syncthreads();

    // 2. Compute (hp, wp) for patch p in 2x2 merge-block order
    int w_m = w_p >> 1;
    int mb_h = p / (w_m * 4);
    int rem = p - mb_h * (w_m * 4);
    int mb_w = rem >> 2;
    int sub = rem & 3;
    int hp = (mb_h << 1) + (sub >> 1);
    int wp = (mb_w << 1) + (sub & 1);

    // 3. Apply 2D RoPE on Q (qkv[0..1151]) and K (qkv[1152..2303])
    //    For each head h in 0..15 and half-dim j in 0..35:
    //      if j < 18: angle = hp * inv_freq[j]
    //      else:      angle = wp * inv_freq[j - 18]
    //      rotate_half pairs (j, j + 36):
    //        out[j]      = x[j] * cos - x[j + 36] * sin
    //        out[j + 36] = x[j + 36] * cos + x[j] * sin
    __shared__ float sm_cos[36];
    __shared__ float sm_sin[36];
    if (tid < 36) {
        int fi = (tid < 18) ? tid : (tid - 18);
        float inv_f = 1.0f / powf(VIS_ROPE_THETA, (float)(2 * fi) / 36.0f);
        float ang = (float)((tid < 18) ? hp : wp) * inv_f;
        sincosf(ang, &sm_sin[tid], &sm_cos[tid]);
    }
    __syncthreads();

    // 16 heads * 36 pairs = 576 pairs each for Q and K
    for (int idx = tid; idx < VIS_HEADS * 36; idx += 256) {
        int h = idx / 36;
        int j = idx - h * 36;
        float c = sm_cos[j];
        float s = sm_sin[j];
        // Q
        float* qh = row + h * VIS_HEAD_DIM;
        float q0 = qh[j], q1 = qh[j + 36];
        qh[j]      = q0 * c - q1 * s;
        qh[j + 36] = q1 * c + q0 * s;
        // K
        float* kh = row + VIS_DIM + h * VIS_HEAD_DIM;
        float k0 = kh[j], k1 = kh[j + 36];
        kh[j]      = k0 * c - k1 * s;
        kh[j + 36] = k1 * c + k0 * s;
    }
}

// Non-causal Vision Full Attention: Grid dim3(S, VIS_HEADS=16), Block 128 (4 warps split K!)
__global__ void __launch_bounds__(128)
vis_full_attn_kernel(
    const float* __restrict__ qkv, // [S, 3, 16, 72]
    __nv_bfloat16* __restrict__ out_bf16, // [S, 1152]
    int S) {
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5; // 0..3
    int lane = tid & 31;

    const float scale = 0.11785113019775793f; // 1 / sqrt(72)
    const float* qp = qkv + (size_t)qi * (3 * VIS_DIM) + h * VIS_HEAD_DIM;
    float qr0 = qp[lane] * scale;
    float qr1 = qp[lane + 32] * scale;
    float qr2 = (lane < 8) ? (qp[lane + 64] * scale) : 0.0f;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    for (int ki = warp; ki < S; ki += 4) {
        const float* kp = qkv + (size_t)ki * (3 * VIS_DIM) + VIS_DIM + h * VIS_HEAD_DIM;
        float dot = qr0 * kp[lane] + qr1 * kp[lane + 32];
        if (lane < 8) dot = fmaf(qr2, kp[lane + 64], dot);
        dot = warp_sum(dot);

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * alpha + p;
        m = m_new;

        const float* vp = qkv + (size_t)ki * (3 * VIS_DIM) + 2 * VIS_DIM + h * VIS_HEAD_DIM;
        a0 = fmaf(p, vp[lane], a0 * alpha);
        a1 = fmaf(p, vp[lane + 32], a1 * alpha);
        if (lane < 8) a2 = fmaf(p, vp[lane + 64], a2 * alpha);
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_a[4][VIS_HEAD_DIM];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    sm_a[warp][lane] = a0;
    sm_a[warp][lane + 32] = a1;
    if (lane < 8) sm_a[warp][lane + 64] = a2;
    __syncthreads();

    if (tid < VIS_HEAD_DIM) {
        float m_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
        float l_tot = 0.0f;
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - m_max);
                l_tot += sm_l[w] * sc;
                acc = fmaf(sm_a[w][tid], sc, acc);
            }
        }
        float ov = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
        out_bf16[(size_t)qi * VIS_DIM + h * VIS_HEAD_DIM + tid] = __float2bfloat16(ov);
    }
}

// Residual add + bias: dst[s, c] += src[s, c] + bias[c]
__global__ void vis_res_add_bias_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const __nv_bfloat16* __restrict__ bias,
    int rows,
    int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)rows * cols;
    if (idx >= tot) return;
    int c = (int)(idx % cols);
    dst[idx] += src[idx] + __bfloat162float(bias[c]);
}

// Bias add in-place: dst[s, c] += bias[c]
__global__ void vis_add_bias_kernel(
    float* __restrict__ dst,
    const __nv_bfloat16* __restrict__ bias,
    int rows,
    int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)rows * cols;
    if (idx >= tot) return;
    int c = (int)(idx % cols);
    dst[idx] += __bfloat162float(bias[c]);
}

// Bias + GELU (tanh approx for ViT MLP, or exact erf for Merger) -> BF16
template <bool EXACT_ERF>
__global__ void vis_bias_gelu_bf16_kernel(
    const float* __restrict__ src,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ dst,
    int rows,
    int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)rows * cols;
    if (idx >= tot) return;
    int c = (int)(idx % cols);
    float x = src[idx] + __bfloat162float(bias[c]);
    float y;
    if constexpr (EXACT_ERF) {
        y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    } else {
        float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        y = 0.5f * x * (1.0f + tanhf(inner));
    }
    dst[idx] = __float2bfloat16(y);
}

} // namespace
} // namespace llm5090

extern "C" {

void qwen38_vision_encode_frame_pair(
    const llm5090::CVisionWeights* w,
    const llm5090::CVisionScratch* sc,
    int32_t h_p,
    int32_t w_p,
    void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    cublasHandle_t h = llm5090::get_vis_cublas(s);

    const int S = h_p * w_p;
    const int M_out = S / 4;

    // 1. Patch Embed: [S, 1536] BF16 @ [1152, 1536]^T -> hidden_f32 [S, 1152]
    llm5090::vis_gemm_bf16_f32(h, sc->patches_bf16, w->patch_w, sc->hidden_f32, S, llm5090::VIS_DIM, llm5090::VIS_PATCH_IN);

    // 2. Add patch_embed bias + bilinearly interpolated 48x48 pos_embed
    dim3 g_pe(S, (llm5090::VIS_DIM + 255) / 256);
    llm5090::vis_add_bias_and_pos_kernel<<<g_pe, 256, 0, s>>>(
        sc->hidden_f32,
        static_cast<const __nv_bfloat16*>(w->patch_b),
        static_cast<const __nv_bfloat16*>(w->pos_embed),
        h_p, w_p);

    // 3. 27x ViT Blocks
    const int blk_dim_grid = (S * llm5090::VIS_DIM + 255) / 256;
    const int blk_mlp_grid = (S * llm5090::VIS_MLP_DIM + 255) / 256;
    for (int l = 0; l < llm5090::VIS_DEPTH; ++l) {
        const llm5090::CVisionBlock& b = w->blocks[l];

        // norm1 -> norm_bf16
        llm5090::vis_layernorm_f32_to_bf16_kernel<<<S, 256, 0, s>>>(
            sc->hidden_f32,
            static_cast<const __nv_bfloat16*>(b.norm1_w),
            static_cast<const __nv_bfloat16*>(b.norm1_b),
            static_cast<__nv_bfloat16*>(sc->norm_bf16));

        // qkv GEMM -> qkv_f32 [S, 3456]
        llm5090::vis_gemm_bf16_f32(h, sc->norm_bf16, b.qkv_w, sc->qkv_f32, S, 3 * llm5090::VIS_DIM, llm5090::VIS_DIM);

        // qkv bias + axial 2D RoPE on Q, K
        llm5090::vis_qkv_bias_rope_kernel<<<S, 256, 0, s>>>(
            sc->qkv_f32,
            static_cast<const __nv_bfloat16*>(b.qkv_b),
            h_p, w_p);

        // Non-causal full attention -> attn_bf16 [S, 1152]
        dim3 g_attn(S, llm5090::VIS_HEADS);
        llm5090::vis_full_attn_kernel<<<g_attn, 128, 0, s>>>(
            sc->qkv_f32, static_cast<__nv_bfloat16*>(sc->attn_bf16), S);

        // proj GEMM -> qkv_f32[0..S*1152] temp, then residual add + proj_b -> hidden_f32
        llm5090::vis_gemm_bf16_f32(h, sc->attn_bf16, b.proj_w, sc->qkv_f32, S, llm5090::VIS_DIM, llm5090::VIS_DIM);
        llm5090::vis_res_add_bias_kernel<<<blk_dim_grid, 256, 0, s>>>(
            sc->hidden_f32, sc->qkv_f32, static_cast<const __nv_bfloat16*>(b.proj_b), S, llm5090::VIS_DIM);

        // norm2 -> norm_bf16
        llm5090::vis_layernorm_f32_to_bf16_kernel<<<S, 256, 0, s>>>(
            sc->hidden_f32,
            static_cast<const __nv_bfloat16*>(b.norm2_w),
            static_cast<const __nv_bfloat16*>(b.norm2_b),
            static_cast<__nv_bfloat16*>(sc->norm_bf16));

        // MLP fc1 -> mlp_f32 -> gelu_tanh -> mlp_bf16
        llm5090::vis_gemm_bf16_f32(h, sc->norm_bf16, b.fc1_w, sc->mlp_f32, S, llm5090::VIS_MLP_DIM, llm5090::VIS_DIM);
        llm5090::vis_bias_gelu_bf16_kernel<false><<<blk_mlp_grid, 256, 0, s>>>(
            sc->mlp_f32, static_cast<const __nv_bfloat16*>(b.fc1_b), static_cast<__nv_bfloat16*>(sc->mlp_bf16), S, llm5090::VIS_MLP_DIM);

        // MLP fc2 -> qkv_f32 temp, then residual add + fc2_b -> hidden_f32
        llm5090::vis_gemm_bf16_f32(h, sc->mlp_bf16, b.fc2_w, sc->qkv_f32, S, llm5090::VIS_DIM, llm5090::VIS_MLP_DIM);
        llm5090::vis_res_add_bias_kernel<<<blk_dim_grid, 256, 0, s>>>(
            sc->hidden_f32, sc->qkv_f32, static_cast<const __nv_bfloat16*>(b.fc2_b), S, llm5090::VIS_DIM);
    }

    // 4. Spatial Merger (2x2 contiguous blocks!):
    //    norm(1152) -> norm_bf16 viewed as [M_out, 4608] -> fc1 -> exact GELU -> fc2 -> out_f32 [M_out, 5120]
    llm5090::vis_layernorm_f32_to_bf16_kernel<<<S, 256, 0, s>>>(
        sc->hidden_f32,
        static_cast<const __nv_bfloat16*>(w->merger_norm_w),
        static_cast<const __nv_bfloat16*>(w->merger_norm_b),
        static_cast<__nv_bfloat16*>(sc->norm_bf16));

    llm5090::vis_gemm_bf16_f32(h, sc->norm_bf16, w->merger_fc1_w, sc->mlp_f32, M_out, llm5090::VIS_MERGE_DIM, llm5090::VIS_MERGE_DIM);
    int m_fc1_grid = (M_out * llm5090::VIS_MERGE_DIM + 255) / 256;
    llm5090::vis_bias_gelu_bf16_kernel<true><<<m_fc1_grid, 256, 0, s>>>(
        sc->mlp_f32, static_cast<const __nv_bfloat16*>(w->merger_fc1_b), static_cast<__nv_bfloat16*>(sc->mlp_bf16), M_out, llm5090::VIS_MERGE_DIM);

    llm5090::vis_gemm_bf16_f32(h, sc->mlp_bf16, w->merger_fc2_w, sc->out_f32, M_out, llm5090::VIS_OUT_DIM, llm5090::VIS_MERGE_DIM);
    int m_fc2_grid = (M_out * llm5090::VIS_OUT_DIM + 255) / 256;
    llm5090::vis_add_bias_kernel<<<m_fc2_grid, 256, 0, s>>>(
        sc->out_f32, static_cast<const __nv_bfloat16*>(w->merger_fc2_b), M_out, llm5090::VIS_OUT_DIM);
}

} // extern "C"

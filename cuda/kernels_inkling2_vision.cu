// Clean-room Blackwell sm_120a CUDA Vision Encoder for Inkling-2-Mini (Inkling2VisionModel).
// Built strictly from official Inkling2VisionConfig & Inkling2VisionModel mathematical specification:
// - 23-layer BF16 ViT: hidden=1024, heads=16, head_dim=64, mlp=4096, patch=20, merge=2, ln_eps=1e-5
// - Class token (class_embedding + cls_position_embedding) at index 0 + bilinear 32x32 pos_embed (align_corners=False)
// - Pre-LayerNorm (ln_pre) + 2D Axial Pairwise RoPE (width channels 0..31, height channels 32..63, 1-indexed patches)
// - LayerScale (ls_1.gamma, ls_2.gamma) + exact erf GELU + 2x2 Spatial Merger (proj_in [4096,4096] -> GELU -> proj_out [2304,4096])

#include "config.hpp"
#include "common.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace ink2vis {

using llm5090::warp_sum;

constexpr int DEPTH = 23;
constexpr int DIM = 1024;
constexpr int HEADS = 16;
constexpr int HD = 64;
constexpr int MLP_DIM = 4096;
constexpr int MERGE_DIM = 4096; // 4 * 1024
constexpr int OUT_DIM = 2304;
constexpr int PATCH_IN = 1200;  // 20 * 20 * 3 (HWC)
constexpr int POS_SIDE = 32;    // 32 * 32 = 1024
constexpr float LN_EPS = 1e-5f;
constexpr float ROPE_THETA = 10000.0f;

struct CInk2VisBlock {
    const void* ln1_w;
    const void* ln1_b;
    const void* q_w;
    const void* q_b;
    const void* k_w;
    const void* k_b;
    const void* v_w;
    const void* v_b;
    const void* out_w;
    const void* out_b;
    const void* ls1_g;
    const void* ln2_w;
    const void* ln2_b;
    const void* fc1_w;
    const void* fc1_b;
    const void* fc2_w;
    const void* fc2_b;
    const void* ls2_g;
};

struct CInk2VisWeights {
    const void* class_emb;
    const void* cls_pos_emb;
    const void* patch_w;
    const void* pos_emb;
    const void* ln_pre_w;
    const void* ln_pre_b;
    CInk2VisBlock blocks[DEPTH];
    const void* proj_in_w;
    const void* proj_out_w;
};

struct CInk2VisScratch {
    void* patches_bf16; // [max_patches, 1200] BF16
    float* hidden_f32;  // [1 + max_patches, 1024] FP32
    void* norm_bf16;    // [1 + max_patches, 1024] BF16
    float* q_f32;       // [1 + max_patches, 1024] FP32
    float* k_f32;       // [1 + max_patches, 1024] FP32
    float* v_f32;       // [1 + max_patches, 1024] FP32
    void* attn_bf16;    // [1 + max_patches, 1024] BF16
    float* mlp_f32;     // [1 + max_patches, 4096] FP32
    void* mlp_bf16;     // [1 + max_patches, 4096] BF16
    float* out_f32;     // [max_patches / 4, 2304] FP32
};

namespace {

static cublasHandle_t g_ink2_vis_cublas = nullptr;

static cublasHandle_t get_cublas(cudaStream_t s) {
    if (!g_ink2_vis_cublas) {
        if (cublasCreate(&g_ink2_vis_cublas) != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "[ink2-vision] cublasCreate failed\n");
            std::exit(1);
        }
        cublasSetMathMode(g_ink2_vis_cublas, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(g_ink2_vis_cublas, s);
    return g_ink2_vis_cublas;
}

static void gemm_bf16_f32(
    cublasHandle_t h,
    const void* A_bf16,
    const void* W_bf16,
    float* C_f32,
    int M, int N, int K) {
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha, W_bf16, CUDA_R_16BF, K,
        A_bf16, CUDA_R_16BF, K,
        &beta, C_f32, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[ink2-vision] cublasGemmEx failed: %d (M=%d N=%d K=%d)\n", (int)st, M, N, K);
        std::exit(1);
    }
}

// Row 0 = class_emb + cls_pos_emb; Row 1..N = patch_emb + bilinear 32x32 pos_emb (align_corners=False)
__global__ void ink2_vis_cls_and_pos_kernel(
    float* __restrict__ hidden, // [1 + N, 1024]
    const __nv_bfloat16* __restrict__ class_emb,
    const __nv_bfloat16* __restrict__ cls_pos_emb,
    const __nv_bfloat16* __restrict__ pos_emb, // [1024, 1024]
    int h_p, int w_p) {
    int row = blockIdx.x; // 0..N
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= DIM) return;

    if (row == 0) {
        hidden[c] = __bfloat162float(class_emb[c]) + __bfloat162float(cls_pos_emb[c]);
        return;
    }

    int p = row - 1;
    int w_m = w_p >> 1;
    int mb_h = p / (w_m * 4);
    int rem = p - mb_h * (w_m * 4);
    int mb_w = rem >> 2;
    int sub = rem & 3;
    int hp = (mb_h << 1) + (sub >> 1);
    int wp = (mb_w << 1) + (sub & 1);

    // Bilinear align_corners=False: ((coord + 0.5) * 32 / size) - 0.5, clamped to [0, 31]
    float fy = fminf(fmaxf(((float)hp + 0.5f) * (float)POS_SIDE / (float)h_p - 0.5f, 0.0f), (float)(POS_SIDE - 1));
    float fx = fminf(fmaxf(((float)wp + 0.5f) * (float)POS_SIDE / (float)w_p - 0.5f, 0.0f), (float)(POS_SIDE - 1));
    int y0 = (int)floorf(fy);
    int x0 = (int)floorf(fx);
    int y1 = min(y0 + 1, POS_SIDE - 1);
    int x1 = min(x0 + 1, POS_SIDE - 1);
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;

    float pe =
        (1.0f - wy) * (1.0f - wx) * __bfloat162float(pos_emb[(size_t)(y0 * POS_SIDE + x0) * DIM + c]) +
        (1.0f - wy) * wx          * __bfloat162float(pos_emb[(size_t)(y0 * POS_SIDE + x1) * DIM + c]) +
        wy          * (1.0f - wx) * __bfloat162float(pos_emb[(size_t)(y1 * POS_SIDE + x0) * DIM + c]) +
        wy          * wx          * __bfloat162float(pos_emb[(size_t)(y1 * POS_SIDE + x1) * DIM + c]);

    hidden[(size_t)row * DIM + c] += pe;
}

template <bool WRITE_F32>
__global__ void __launch_bounds__(256)
ink2_vis_layernorm_kernel(
    float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out_bf16) {
    int s = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float* xp = x + (size_t)s * DIM;

    // 1024 / 256 = 4 elements per thread
    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = xp[tid + i * 256];
        sum += v[i];
    }
    sum = warp_sum(sum);
    __shared__ float sm[8], s_mean, s_inv;
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) s_mean = t * (1.0f / (float)DIM);
    }
    __syncthreads();
    float mean = s_mean;

    float vsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float d = v[i] - mean;
        vsq = fmaf(d, d, vsq);
    }
    vsq = warp_sum(vsq);
    if (lane == 0) sm[warp] = vsq;
    __syncthreads();
    if (warp == 0) {
        float t = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) s_inv = rsqrtf(t * (1.0f / (float)DIM) + LN_EPS);
    }
    __syncthreads();
    float inv = s_inv;

    __nv_bfloat16* op = out_bf16 ? (out_bf16 + (size_t)s * DIM) : nullptr;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = tid + i * 256;
        float y = (v[i] - mean) * inv * __bfloat162float(w[c]) + __bfloat162float(b[c]);
        if constexpr (WRITE_F32) {
            xp[c] = y;
        } else {
            op[c] = __float2bfloat16(y);
        }
    }
}

// Add Q/K/V biases + apply Inkling2 Axial 2D Pairwise RoPE on Q & K!
// CLS (row=0) sits at (0, 0); patch p (row=p+1) sits at (hp+1, wp+1).
// Channels 0..31 = width pairs (2k, 2k+1); Channels 32..63 = height pairs (32+2k, 32+2k+1).
__global__ void __launch_bounds__(256)
ink2_vis_qkv_bias_rope_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    const __nv_bfloat16* __restrict__ qb,
    const __nv_bfloat16* __restrict__ kb,
    const __nv_bfloat16* __restrict__ vb,
    int h_p, int w_p) {
    int row = blockIdx.x; // 0..S-1
    int tid = threadIdx.x;
    float* qr = q + (size_t)row * DIM;
    float* kr = k + (size_t)row * DIM;
    float* vr = v + (size_t)row * DIM;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = tid + i * 256;
        qr[c] += __bfloat162float(qb[c]);
        kr[c] += __bfloat162float(kb[c]);
        vr[c] += __bfloat162float(vb[c]);
    }
    __syncthreads();

    if (row == 0) return; // CLS at (0, 0) -> cos=1, sin=0 -> identity!

    int p = row - 1;
    int w_m = w_p >> 1;
    int mb_h = p / (w_m * 4);
    int rem = p - mb_h * (w_m * 4);
    int mb_w = rem >> 2;
    int sub = rem & 3;
    int pos_h = (mb_h << 1) + (sub >> 1) + 1;
    int pos_w = (mb_w << 1) + (sub & 1) + 1;

    __shared__ float sc_cos[32], sc_sin[32];
    if (tid < 32) {
        int fi = (tid < 16) ? tid : (tid - 16);
        float inv_f = 1.0f / powf(ROPE_THETA, (float)(2 * fi) / 32.0f);
        float ang = (float)((tid < 16) ? pos_w : pos_h) * inv_f;
        sincosf(ang, &sc_sin[tid], &sc_cos[tid]);
    }
    __syncthreads();

    // 16 heads * 32 pairs = 512 pairs (2 pairs per thread!)
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int pidx = tid + i * 256; // 0..511
        int h = pidx >> 5;        // 0..15
        int pr = pidx & 31;       // 0..31
        float c = sc_cos[pr];
        float s = sc_sin[pr];
        int off = h * HD + pr * 2;

        float q0 = qr[off], q1 = qr[off + 1];
        qr[off]     = q0 * c - q1 * s;
        qr[off + 1] = q1 * c + q0 * s;

        float k0 = kr[off], k1 = kr[off + 1];
        kr[off]     = k0 * c - k1 * s;
        kr[off + 1] = k1 * c + k0 * s;
    }
}

// Non-causal full attention: Grid (S, 16), Block 128 (4 warps split K, HD=64 -> 2 elems/lane!)
__global__ void __launch_bounds__(128)
ink2_vis_full_attn_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    __nv_bfloat16* __restrict__ out_bf16,
    int S) {
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    constexpr float scale = 0.125f; // 1 / sqrt(64)
    const float* qp = q + (size_t)qi * DIM + h * HD;
    float qr0 = qp[lane] * scale;
    float qr1 = qp[lane + 32] * scale;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;

    for (int ki = warp; ki < S; ki += 4) {
        const float* kp = k + (size_t)ki * DIM + h * HD;
        float dot = warp_sum(fmaf(qr0, kp[lane], qr1 * kp[lane + 32]));
        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * alpha + p;
        m = m_new;

        const float* vp = v + (size_t)ki * DIM + h * HD;
        a0 = fmaf(p, vp[lane], a0 * alpha);
        a1 = fmaf(p, vp[lane + 32], a1 * alpha);
    }

    __shared__ float sm_m[4], sm_l[4], sm_a[4][HD];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    sm_a[warp][lane] = a0;
    sm_a[warp][lane + 32] = a1;
    __syncthreads();

    if (tid < HD) {
        float m_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
        float l_tot = 0.0f, acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - m_max);
                l_tot += sm_l[w] * sc;
                acc = fmaf(sm_a[w][tid], sc, acc);
            }
        }
        float ov = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
        out_bf16[(size_t)qi * DIM + h * HD + tid] = __float2bfloat16(ov);
    }
}

// Residual + LayerScale * (src + bias)
__global__ void ink2_vis_res_ls_bias_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ gamma,
    int rows, int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)rows * cols;
    if (idx >= tot) return;
    int c = (int)(idx % cols);
    float y = src[idx] + __bfloat162float(bias[c]);
    dst[idx] = fmaf(__bfloat162float(gamma[c]), y, dst[idx]);
}

// Exact erf GELU (optional bias) -> BF16
__global__ void ink2_vis_gelu_bf16_kernel(
    const float* __restrict__ src,
    const __nv_bfloat16* __restrict__ bias, // nullable!
    __nv_bfloat16* __restrict__ dst,
    int rows, int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)rows * cols;
    if (idx >= tot) return;
    float x = src[idx];
    if (bias) x += __bfloat162float(bias[idx % cols]);
    float y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    dst[idx] = __float2bfloat16(y);
}

__global__ void ink2_vis_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

} // namespace
} // namespace ink2vis

extern "C" {

void ink2_vision_encode_image(
    const ink2vis::CInk2VisWeights* w,
    const ink2vis::CInk2VisScratch* sc,
    int32_t h_p,
    int32_t w_p,
    void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    cublasHandle_t h = ink2vis::get_cublas(s);

    const int N = h_p * w_p;   // native 20x20 patches
    const int S = N + 1;       // + 1 CLS token at index 0
    const int M_out = N / 4;   // merged visual tokens

    // 1. Patch Embed -> hidden_f32[1..S] (skip CLS at row 0!)
    ink2vis::gemm_bf16_f32(
        h, sc->patches_bf16, w->patch_w,
        sc->hidden_f32 + ink2vis::DIM,
        N, ink2vis::DIM, ink2vis::PATCH_IN);

    // 2. Write CLS at row 0 + add bilinear 32x32 pos_emb (align_corners=False) to rows 1..N
    dim3 g_pe(S, (ink2vis::DIM + 255) / 256);
    ink2vis::ink2_vis_cls_and_pos_kernel<<<g_pe, 256, 0, s>>>(
        sc->hidden_f32,
        static_cast<const __nv_bfloat16*>(w->class_emb),
        static_cast<const __nv_bfloat16*>(w->cls_pos_emb),
        static_cast<const __nv_bfloat16*>(w->pos_emb),
        h_p, w_p);

    // 3. Pre-LayerNorm in-place (FP32)
    ink2vis::ink2_vis_layernorm_kernel<true><<<S, 256, 0, s>>>(
        sc->hidden_f32,
        static_cast<const __nv_bfloat16*>(w->ln_pre_w),
        static_cast<const __nv_bfloat16*>(w->ln_pre_b),
        nullptr);

    // 4. 23x ViT Encoder Layers
    const int dim_grid = (S * ink2vis::DIM + 255) / 256;
    const int mlp_grid = (S * ink2vis::MLP_DIM + 255) / 256;
    for (int l = 0; l < ink2vis::DEPTH; ++l) {
        const ink2vis::CInk2VisBlock& b = w->blocks[l];

        ink2vis::ink2_vis_layernorm_kernel<false><<<S, 256, 0, s>>>(
            sc->hidden_f32,
            static_cast<const __nv_bfloat16*>(b.ln1_w),
            static_cast<const __nv_bfloat16*>(b.ln1_b),
            static_cast<__nv_bfloat16*>(sc->norm_bf16));

        ink2vis::gemm_bf16_f32(h, sc->norm_bf16, b.q_w, sc->q_f32, S, ink2vis::DIM, ink2vis::DIM);
        ink2vis::gemm_bf16_f32(h, sc->norm_bf16, b.k_w, sc->k_f32, S, ink2vis::DIM, ink2vis::DIM);
        ink2vis::gemm_bf16_f32(h, sc->norm_bf16, b.v_w, sc->v_f32, S, ink2vis::DIM, ink2vis::DIM);

        ink2vis::ink2_vis_qkv_bias_rope_kernel<<<S, 256, 0, s>>>(
            sc->q_f32, sc->k_f32, sc->v_f32,
            static_cast<const __nv_bfloat16*>(b.q_b),
            static_cast<const __nv_bfloat16*>(b.k_b),
            static_cast<const __nv_bfloat16*>(b.v_b),
            h_p, w_p);

        ink2vis::ink2_vis_full_attn_kernel<<<dim3(S, ink2vis::HEADS), 128, 0, s>>>(
            sc->q_f32, sc->k_f32, sc->v_f32,
            static_cast<__nv_bfloat16*>(sc->attn_bf16), S);

        ink2vis::gemm_bf16_f32(h, sc->attn_bf16, b.out_w, sc->q_f32, S, ink2vis::DIM, ink2vis::DIM);
        ink2vis::ink2_vis_res_ls_bias_kernel<<<dim_grid, 256, 0, s>>>(
            sc->hidden_f32, sc->q_f32,
            static_cast<const __nv_bfloat16*>(b.out_b),
            static_cast<const __nv_bfloat16*>(b.ls1_g),
            S, ink2vis::DIM);

        ink2vis::ink2_vis_layernorm_kernel<false><<<S, 256, 0, s>>>(
            sc->hidden_f32,
            static_cast<const __nv_bfloat16*>(b.ln2_w),
            static_cast<const __nv_bfloat16*>(b.ln2_b),
            static_cast<__nv_bfloat16*>(sc->norm_bf16));

        ink2vis::gemm_bf16_f32(h, sc->norm_bf16, b.fc1_w, sc->mlp_f32, S, ink2vis::MLP_DIM, ink2vis::DIM);
        ink2vis::ink2_vis_gelu_bf16_kernel<<<mlp_grid, 256, 0, s>>>(
            sc->mlp_f32, static_cast<const __nv_bfloat16*>(b.fc1_b),
            static_cast<__nv_bfloat16*>(sc->mlp_bf16), S, ink2vis::MLP_DIM);

        ink2vis::gemm_bf16_f32(h, sc->mlp_bf16, b.fc2_w, sc->q_f32, S, ink2vis::DIM, ink2vis::MLP_DIM);
        ink2vis::ink2_vis_res_ls_bias_kernel<<<dim_grid, 256, 0, s>>>(
            sc->hidden_f32, sc->q_f32,
            static_cast<const __nv_bfloat16*>(b.fc2_b),
            static_cast<const __nv_bfloat16*>(b.ls2_g),
            S, ink2vis::DIM);
    }

    // 5. 2x2 Spatial Merger (drop CLS row 0, view patch_states[1..S] as [M_out, 4096] BF16)
    size_t patch_elems = (size_t)N * ink2vis::DIM;
    ink2vis::ink2_vis_f32_to_bf16_kernel<<<(int)((patch_elems + 255) / 256), 256, 0, s>>>(
        sc->hidden_f32 + ink2vis::DIM,
        static_cast<__nv_bfloat16*>(sc->norm_bf16),
        patch_elems);

    ink2vis::gemm_bf16_f32(h, sc->norm_bf16, w->proj_in_w, sc->mlp_f32, M_out, ink2vis::MERGE_DIM, ink2vis::MERGE_DIM);
    int m_grid = (M_out * ink2vis::MERGE_DIM + 255) / 256;
    ink2vis::ink2_vis_gelu_bf16_kernel<<<m_grid, 256, 0, s>>>(
        sc->mlp_f32, nullptr, static_cast<__nv_bfloat16*>(sc->mlp_bf16), M_out, ink2vis::MERGE_DIM);

    ink2vis::gemm_bf16_f32(h, sc->mlp_bf16, w->proj_out_w, sc->out_f32, M_out, ink2vis::OUT_DIM, ink2vis::MERGE_DIM);
}

} // extern "C"

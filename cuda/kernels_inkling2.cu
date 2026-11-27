// Clean-room Blackwell sm_120a CUDA kernels for Inkling-2-Mini (Inkling2LoopForConditionalGeneration).
// Built strictly from official Inkling2Loop mathematical specification & checkpoint layout.
//
// Architecture:
// - Hidden=2304, 24 physical -> 48 effective layers (loop core 6..17 x 3 passes)
// - AttnRes (block size 6) + Cross-Pass Message Attention + Low-Rank MessageGate (rank=64)
// - Static SConv(k=4, /sqrt(5)) & Global Dynamic SConv(k=4, /3.0)
// - GQA 24Q/8KV, head_dim=128, Q/K L2Clip(22.627417), Global LogScale, V unweighted RMSNorm
// - Learned RelativePositionBias (d_rel=16, rel_extent=1024) + Per-Token Attention Sinks + Gated Output
// - 128-Expert Top-8 MoE: NVFP4 (L0..19, amax/2688.0) & MXFP8 (L20..23, UE8M0 block-32),
//   interleaved w13 (gate=2j, up=2j+1) + SoftcappedSwiGLU(4.0, 25.0)
// - 512K Group-32 Asymmetric Q4 / FP8 / BF16 KV cache (8 effective global layers + 40 SWA 1024-ring layers)
// - Optional 48-visit Runtime Fisher-LDA Ablation + Unembed BF16 Softcap(30.0) + GPU Sampler

#include "config.hpp"
#include "common.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace ink2 {

using llm5090::ld_stream_u4;
using llm5090::ld_stream_u2;
using llm5090::ld_scale_u8;
using llm5090::ld_scale_u16;
using llm5090::pdl_wait;
using llm5090::pdl_trigger;
using llm5090::launch_pdl;
using llm5090::cvt_e2m1x8_to_half2x4;
using llm5090::cvt_e4m3x2_to_half2;
using llm5090::cvt_e4m3_to_float;
using llm5090::warp_sum;
using llm5090::half_warp_sum;
using llm5090::quarter_warp_sum;
using llm5090::sub4_sum;
using llm5090::warp_max;
using llm5090::KVFormat;
using llm5090::SampleConfig;

constexpr int H = 2304;
constexpr int NUM_HEADS = 24;
constexpr int NUM_KV_HEADS = 8;
constexpr int GQA = 3; // 24 / 8
constexpr int HD = 128;
constexpr int Q_DIM = NUM_HEADS * HD;     // 3072
constexpr int KV_DIM = NUM_KV_HEADS * HD; // 1024
constexpr int D_REL = 16;
constexpr int REL_DIM = NUM_HEADS * D_REL; // 384
constexpr int REL_EXTENT = 1024;
constexpr int SWA_WIN = 1024;
constexpr int SWA_RING_CAP = 2048; // 2x window -> zero-cost speculative KV rollback!
constexpr int GATE_RANK = 64;
constexpr int NUM_EXPERTS = 128;
constexpr int TOP_K = 8;
constexpr int INTER = 1152;
constexpr int UNPADDED_VOCAB = 200058;
constexpr int KV_Q4_GROUPS = HD / 32; // 4
constexpr int SPLIT_K = 64;
constexpr int SWA_SPLIT_K = 8;
constexpr int LM_BLOCKS = 1024;

constexpr float RMS_EPS = 1e-6f;
constexpr float QK_CLIP = 22.627416997969522f;
constexpr float REL_CLIP = 8.0f;
constexpr float LOG_SCALE_ALPHA = 0.1f;
constexpr float LOG_SCALE_FLOOR = 8192.0f;
constexpr float INV_SQRT_HD = 0.08838834764831845f;   // 1 / sqrt(128)
constexpr float INV_SQRT_H = 0.020833333333333332f;   // 1 / sqrt(2304) = 1/48
constexpr float INV_SQRT_5 = 0.4472135954999579f;     // 1 / sqrt(5)
constexpr float INV_SQRT_9 = 0.3333333333333333f;     // 1 / 3
constexpr float GATE_SOFTCAP = 4.0f;
constexpr float UP_SOFTCAP = 25.0f;
constexpr float LOGIT_SOFTCAP = 30.0f;
constexpr float ROUTE_SCALE = 8.0f;

static cublasHandle_t g_cublas = nullptr;

static cublasHandle_t get_cublas(cudaStream_t stream) {
    if (!g_cublas) {
        cublasStatus_t st = cublasCreate(&g_cublas);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "[ink2] cublasCreate failed: %d\n", (int)st);
            std::exit(1);
        }
        cublasSetMathMode(g_cublas, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(g_cublas, stream);
    return g_cublas;
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t s) {
    uint32_t bits = static_cast<uint32_t>(s) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float softcap(float x, float cap) {
    return cap * tanhf(x / cap);
}

__device__ __forceinline__ float compute_log_scale(int pos) {
    float r = static_cast<float>(pos + 1) * (1.0f / LOG_SCALE_FLOOR);
    return (r > 1.0f) ? (1.0f + LOG_SCALE_ALPHA * logf(r)) : 1.0f;
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float u64_to_u01(uint64_t x) {
    return static_cast<float>((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

// ============================================================================
// 1. Embed Lookup + Standard Weighted RMSNorm (D = 2304, NO +1!)
// ============================================================================
__global__ void __launch_bounds__(256)
embed_norm_kernel(
    const __nv_bfloat16* __restrict__ embed,
    const __nv_bfloat16* __restrict__ norm_w,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int tok = tokens[b];
    if (tok < 0) tok = 0;

    const __nv_bfloat16* src = embed + (size_t)tok * H;
    float* dst = out + (size_t)b * H;

    // 2304 / 256 = 9 elements per thread!
    float vals[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = tid + i * 256;
        float v = __bfloat162float(src[c]);
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) s_inv = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
    }
    __syncthreads();
    float ir = s_inv;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = tid + i * 256;
        dst[c] = vals[i] * ir * __bfloat162float(norm_w[c]);
    }
}

// Standard weighted RMSNorm F32 -> FP16 (and optional BF16/F32)
__global__ void __launch_bounds__(256)
rmsnorm_f16_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __half* __restrict__ out_h) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float* xb = x + (size_t)b * H;
    __half* oh = out_h + (size_t)b * H;

    pdl_wait();

    float vals[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = tid + i * 256;
        float v = xb[c];
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    __shared__ float s_inv;
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) s_inv = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
    }
    __syncthreads();
    float ir = s_inv;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = tid + i * 256;
        oh[c] = __float2half(vals[i] * ir * __bfloat162float(w[c]));
    }
    pdl_trigger();
}

// ============================================================================
// 2. Zero-Spill Compile-Time Vectorized AttnRes Block Attention & Cross-Pass Message Attention
//    S_CONST = n_blocks + 1 (1..5), Q_CONST = num_queries (1, 3, 4) -> 100% register-resident!
//    Computes all Q_CONST query dot-products in ONE __syncthreads() pair (0 local memory spills!).
// ============================================================================
template <int S_CONST, int Q_CONST>
__global__ void __launch_bounds__(256)
attn_res_exact_kernel(
    const float* __restrict__ block_states, // [n_blocks, stride_B, H]
    int block_stride_tokens,
    const float* __restrict__ partial,      // [B, H]
    const float* __restrict__ queries,      // [Q_CONST, H]
    float* __restrict__ out,                // [Q_CONST, B, H] (optional if out_h != nullptr)
    const __nv_bfloat16* __restrict__ norm_w, // optional fused RMSNorm weight (only Q_CONST==1)
    __half* __restrict__ out_h) {           // optional fused FP16 output
    constexpr int N_BLOCKS = S_CONST - 1;
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float sm_s[S_CONST][8];
    __shared__ float sm_q[Q_CONST][S_CONST][8];
    __shared__ float s_inv[S_CONST];
    __shared__ float s_w[Q_CONST][S_CONST];

    pdl_wait();

    float4 v_reg[S_CONST][3];
    #pragma unroll
    for (int s = 0; s < S_CONST; ++s) {
        const float* src = (s < N_BLOCKS)
            ? (block_states + ((size_t)s * block_stride_tokens + b) * H)
            : (partial + (size_t)b * H);
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int c4 = tid + i * 256;
            if (c4 < (H >> 2)) {
                float4 v = *reinterpret_cast<const float4*>(src + (c4 << 2));
                v_reg[s][i] = v;
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        }
        sq = warp_sum(sq);
        if (lane == 0) sm_s[s][warp] = sq;
    }
    __syncthreads();
    if (warp < S_CONST) {
        float tot = warp_sum((lane < 8) ? sm_s[warp][lane] : 0.0f);
        if (lane == 0) s_inv[warp] = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < S_CONST; ++s) {
        float ir = s_inv[s];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            v_reg[s][i].x *= ir;
            v_reg[s][i].y *= ir;
            v_reg[s][i].z *= ir;
            v_reg[s][i].w *= ir;
        }
    }

    // Batched dot-products across ALL Q_CONST queries x ALL S_CONST states in ONE __syncthreads()!
    #pragma unroll
    for (int q = 0; q < Q_CONST; ++q) {
        const float* qp = queries + (size_t)q * H;
        float4 q_reg[3];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int c4 = tid + i * 256;
            if (c4 < (H >> 2)) q_reg[i] = __ldg(reinterpret_cast<const float4*>(qp + (c4 << 2)));
        }
        #pragma unroll
        for (int s = 0; s < S_CONST; ++s) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int c4 = tid + i * 256;
                if (c4 < (H >> 2)) {
                    dot = fmaf(q_reg[i].x, v_reg[s][i].x,
                          fmaf(q_reg[i].y, v_reg[s][i].y,
                          fmaf(q_reg[i].z, v_reg[s][i].z,
                          fmaf(q_reg[i].w, v_reg[s][i].w, dot))));
                }
            }
            dot = warp_sum(dot);
            if (lane == 0) sm_q[q][s][warp] = dot;
        }
    }
    __syncthreads();
    if (warp < Q_CONST) {
        int q = warp;
        #pragma unroll
        for (int s = 0; s < S_CONST; ++s) {
            float tot = warp_sum((lane < 8) ? sm_q[q][s][lane] : 0.0f);
            if (lane == 0) s_w[q][s] = tot * INV_SQRT_H;
        }
        if (lane == 0) {
            float mx = s_w[q][0];
            #pragma unroll
            for (int s = 1; s < S_CONST; ++s) mx = fmaxf(mx, s_w[q][s]);
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < S_CONST; ++s) {
                float e = __expf(s_w[q][s] - mx);
                s_w[q][s] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            #pragma unroll
            for (int s = 0; s < S_CONST; ++s) s_w[q][s] *= inv;
        }
    }
    __syncthreads();

    if constexpr (Q_CONST == 1) {
        if (norm_w != nullptr && out_h != nullptr) {
            float4 acc_r[3];
            float sqo = 0.0f;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int c4 = tid + i * 256;
                if (c4 < (H >> 2)) {
                    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    #pragma unroll
                    for (int s = 0; s < S_CONST; ++s) {
                        float w = s_w[0][s];
                        a.x = fmaf(w, v_reg[s][i].x, a.x);
                        a.y = fmaf(w, v_reg[s][i].y, a.y);
                        a.z = fmaf(w, v_reg[s][i].z, a.z);
                        a.w = fmaf(w, v_reg[s][i].w, a.w);
                    }
                    acc_r[i] = a;
                    sqo = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sqo))));
                }
            }
            sqo = warp_sum(sqo);
            if (lane == 0) sm_s[0][warp] = sqo;
            __syncthreads();
            if (warp == 0) {
                float tot = warp_sum((lane < 8) ? sm_s[0][lane] : 0.0f);
                if (lane == 0) s_inv[0] = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
            }
            __syncthreads();
            float ir = s_inv[0];
            __half* oh = out_h + (size_t)b * H;
            float* of = (out != nullptr) ? (out + (size_t)b * H) : nullptr;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int c4 = tid + i * 256;
                if (c4 < (H >> 2)) {
                    int c = c4 << 2;
                    uint2 wr = *reinterpret_cast<const uint2*>(norm_w + c);
                    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
                    float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
                    float v0 = acc_r[i].x * ir * w0.x;
                    float v1 = acc_r[i].y * ir * w0.y;
                    float v2 = acc_r[i].z * ir * w1.x;
                    float v3 = acc_r[i].w * ir * w1.y;
                    *reinterpret_cast<__half2*>(oh + c) = __floats2half2_rn(v0, v1);
                    *reinterpret_cast<__half2*>(oh + c + 2) = __floats2half2_rn(v2, v3);
                    if (of != nullptr) {
                        *reinterpret_cast<float4*>(of + c) = make_float4(v0, v1, v2, v3);
                    }
                }
            }
            pdl_trigger();
            return;
        }
    }

    #pragma unroll
    for (int q = 0; q < Q_CONST; ++q) {
        float* dst = out + ((size_t)q * gridDim.x + b) * H;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int c4 = tid + i * 256;
            if (c4 < (H >> 2)) {
                float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int s = 0; s < S_CONST; ++s) {
                    float w = s_w[q][s];
                    a.x = fmaf(w, v_reg[s][i].x, a.x);
                    a.y = fmaf(w, v_reg[s][i].y, a.y);
                    a.z = fmaf(w, v_reg[s][i].z, a.z);
                    a.w = fmaf(w, v_reg[s][i].w, a.w);
                }
                *reinterpret_cast<float4*>(dst + (c4 << 2)) = a;
            }
        }
    }
    pdl_trigger();
}

template <int S_CONST, int Q_CONST>
static inline void launch_attn_res_exact(
    const float* block_states, int block_stride_tokens,
    const float* partial, const float* queries,
    float* out, const __nv_bfloat16* norm_w, __half* out_h,
    int B, cudaStream_t s) {
    if (B <= 8) {
        launch_pdl(attn_res_exact_kernel<S_CONST, Q_CONST>, dim3(B), 256, s,
            block_states, block_stride_tokens, partial, queries, out, norm_w, out_h);
    } else {
        attn_res_exact_kernel<S_CONST, Q_CONST><<<B, 256, 0, s>>>(
            block_states, block_stride_tokens, partial, queries, out, norm_w, out_h);
    }
}

static inline void dispatch_attn_res_exact(
    const float* block_states, int n_blocks, int block_stride_tokens,
    const float* partial, const float* queries, int num_queries,
    float* out, const __nv_bfloat16* norm_w, __half* out_h,
    int B, cudaStream_t s) {
    int S = n_blocks + 1;
    if (num_queries == 1) {
        switch (S) {
            case 1: launch_attn_res_exact<1, 1>(block_states, block_stride_tokens, partial, queries, out, norm_w, out_h, B, s); return;
            case 2: launch_attn_res_exact<2, 1>(block_states, block_stride_tokens, partial, queries, out, norm_w, out_h, B, s); return;
            case 3: launch_attn_res_exact<3, 1>(block_states, block_stride_tokens, partial, queries, out, norm_w, out_h, B, s); return;
            case 4: launch_attn_res_exact<4, 1>(block_states, block_stride_tokens, partial, queries, out, norm_w, out_h, B, s); return;
            default: launch_attn_res_exact<5, 1>(block_states, block_stride_tokens, partial, queries, out, norm_w, out_h, B, s); return;
        }
    } else if (num_queries == 3) {
        switch (S) {
            case 1: launch_attn_res_exact<1, 3>(block_states, block_stride_tokens, partial, queries, out, nullptr, nullptr, B, s); return;
            case 2: launch_attn_res_exact<2, 3>(block_states, block_stride_tokens, partial, queries, out, nullptr, nullptr, B, s); return;
            case 3: launch_attn_res_exact<3, 3>(block_states, block_stride_tokens, partial, queries, out, nullptr, nullptr, B, s); return;
            case 4: launch_attn_res_exact<4, 3>(block_states, block_stride_tokens, partial, queries, out, nullptr, nullptr, B, s); return;
            default: launch_attn_res_exact<5, 3>(block_states, block_stride_tokens, partial, queries, out, nullptr, nullptr, B, s); return;
        }
    } else {
        switch (S) {
            case 2: launch_attn_res_exact<2, 4>(block_states, block_stride_tokens, partial, queries, out, nullptr, nullptr, B, s); return;
            case 3: launch_attn_res_exact<3, 4>(block_states, block_stride_tokens, partial, queries, out, nullptr, nullptr, B, s); return;
            case 4: launch_attn_res_exact<4, 4>(block_states, block_stride_tokens, partial, queries, out, nullptr, nullptr, B, s); return;
            default: launch_attn_res_exact<5, 4>(block_states, block_stride_tokens, partial, queries, out, nullptr, nullptr, B, s); return;
        }
    }
}

// ============================================================================
// 3. Multi-SM Batch-Shared PDL Low-Rank MessageGate (rank=64) + Weighted RMSNorm -> FP16
// ============================================================================
__global__ void __launch_bounds__(256)
mg_stage1_norm_pair_kernel(
    const float* __restrict__ h_in,
    const float* __restrict__ m_in,
    __nv_bfloat16* __restrict__ hn_out,
    __nv_bfloat16* __restrict__ mn_out) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float* hb = h_in + (size_t)b * H;
    const float* mb = m_in + (size_t)b * H;
    __nv_bfloat16* ho = hn_out + (size_t)b * H;
    __nv_bfloat16* mo = mn_out + (size_t)b * H;

    pdl_wait();

    float4 hr[3], mr[3];
    float sqh = 0.0f, sqm = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int c4 = tid + i * 256;
        if (c4 < (H >> 2)) {
            float4 hv = *reinterpret_cast<const float4*>(hb + (c4 << 2));
            float4 mv = *reinterpret_cast<const float4*>(mb + (c4 << 2));
            hr[i] = hv; mr[i] = mv;
            sqh = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sqh))));
            sqm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, sqm))));
        }
    }
    sqh = warp_sum(sqh);
    sqm = warp_sum(sqm);
    __shared__ float smh[8], smm[8], s_ih, s_im;
    if (lane == 0) { smh[warp] = sqh; smm[warp] = sqm; }
    __syncthreads();
    if (warp == 0) {
        float th = warp_sum((lane < 8) ? smh[lane] : 0.0f);
        float tm = warp_sum((lane < 8) ? smm[lane] : 0.0f);
        if (lane == 0) {
            s_ih = rsqrtf(th * (1.0f / (float)H) + RMS_EPS);
            s_im = rsqrtf(tm * (1.0f / (float)H) + RMS_EPS);
        }
    }
    __syncthreads();
    float ih = s_ih, im = s_im;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int c4 = tid + i * 256;
        if (c4 < (H >> 2)) {
            int c = c4 << 2;
            *reinterpret_cast<__nv_bfloat162*>(ho + c) = __floats2bfloat162_rn(hr[i].x * ih, hr[i].y * ih);
            *reinterpret_cast<__nv_bfloat162*>(ho + c + 2) = __floats2bfloat162_rn(hr[i].z * ih, hr[i].w * ih);
            *reinterpret_cast<__nv_bfloat162*>(mo + c) = __floats2bfloat162_rn(mr[i].x * im, mr[i].y * im);
            *reinterpret_cast<__nv_bfloat162*>(mo + c + 2) = __floats2bfloat162_rn(mr[i].z * im, mr[i].w * im);
        }
    }
    pdl_trigger();
}

// 64 CTAs (1 row/CTA) x 96 threads (3-warp Split-K, 288/96 = 3 exact iters per half!) + batch-shared w_dn!
template <int B_CONST>
__global__ void __launch_bounds__(96)
mg_stage2_down_batched_kernel(
    const __nv_bfloat16* __restrict__ w_dn, // [64, 4608]
    const __nv_bfloat16* __restrict__ hn,   // [B_CONST, 2304]
    const __nv_bfloat16* __restrict__ mn,   // [B_CONST, 2304]
    float* __restrict__ z_out) {            // [B_CONST, 64]
    int r = blockIdx.x;
    int tid = threadIdx.x; // 0..95
    int lane = tid & 31;
    int warp = tid >> 5;   // 0..2

    pdl_wait();

    const uint4* wr0 = reinterpret_cast<const uint4*>(w_dn + (size_t)r * (2 * H));
    const uint4* wr1 = reinterpret_cast<const uint4*>(w_dn + (size_t)r * (2 * H) + H);

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    #pragma unroll
    for (int blk = tid; blk < (H >> 3); blk += 96) {
        uint4 w0 = ld_stream_u4(wr0 + blk);
        uint4 w1 = ld_stream_u4(wr1 + blk);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        float2 fw00 = __bfloat1622float2(wb0[0]), fw01 = __bfloat1622float2(wb0[1]);
        float2 fw02 = __bfloat1622float2(wb0[2]), fw03 = __bfloat1622float2(wb0[3]);
        float2 fw10 = __bfloat1622float2(wb1[0]), fw11 = __bfloat1622float2(wb1[1]);
        float2 fw12 = __bfloat1622float2(wb1[2]), fw13 = __bfloat1622float2(wb1[3]);
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            uint4 x0 = __ldg(reinterpret_cast<const uint4*>(hn + (size_t)b * H) + blk);
            uint4 x1 = __ldg(reinterpret_cast<const uint4*>(mn + (size_t)b * H) + blk);
            const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float2 fx00 = __bfloat1622float2(xb0[0]), fx01 = __bfloat1622float2(xb0[1]);
            float2 fx02 = __bfloat1622float2(xb0[2]), fx03 = __bfloat1622float2(xb0[3]);
            float2 fx10 = __bfloat1622float2(xb1[0]), fx11 = __bfloat1622float2(xb1[1]);
            float2 fx12 = __bfloat1622float2(xb1[2]), fx13 = __bfloat1622float2(xb1[3]);
            acc[b] = fmaf(fw00.x, fx00.x, fmaf(fw00.y, fx00.y, fmaf(fw01.x, fx01.x, fmaf(fw01.y, fx01.y,
                     fmaf(fw02.x, fx02.x, fmaf(fw02.y, fx02.y, fmaf(fw03.x, fx03.x, fmaf(fw03.y, fx03.y, acc[b]))))))));
            acc[b] = fmaf(fw10.x, fx10.x, fmaf(fw10.y, fx10.y, fmaf(fw11.x, fx11.x, fmaf(fw11.y, fx11.y,
                     fmaf(fw12.x, fx12.x, fmaf(fw12.y, fx12.y, fmaf(fw13.x, fx13.x, fmaf(fw13.y, fx13.y, acc[b]))))))));
        }
    }

    __shared__ float sm[3][B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]);
        if (lane == 0) sm[warp][b] = s;
    }
    __syncthreads();
    if (tid < B_CONST) {
        z_out[(size_t)tid * GATE_RANK + r] = sm[0][tid] + sm[1][tid] + sm[2][tid];
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(128)
mg_stage2_down_kernel(
    const __nv_bfloat16* __restrict__ w_dn, // [64, 4608]
    const __nv_bfloat16* __restrict__ hn,   // [B, 2304]
    const __nv_bfloat16* __restrict__ mn,   // [B, 2304]
    float* __restrict__ z_out) {            // [B, 64]
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp; // 0..63
    int b = blockIdx.y;
    if (r >= GATE_RANK) return;

    const uint4* wr0 = reinterpret_cast<const uint4*>(w_dn + (size_t)r * (2 * H));
    const uint4* wr1 = reinterpret_cast<const uint4*>(w_dn + (size_t)r * (2 * H) + H);
    const uint4* h4 = reinterpret_cast<const uint4*>(hn + (size_t)b * H);
    const uint4* m4 = reinterpret_cast<const uint4*>(mn + (size_t)b * H);

    float acc = 0.0f;
    for (int blk = lane; blk < (H >> 3); blk += 32) {
        uint4 w0 = ld_stream_u4(wr0 + blk);
        uint4 x0 = __ldg(h4 + blk);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fw = __bfloat1622float2(wb0[k]), fx = __bfloat1622float2(xb0[k]);
            acc = fmaf(fw.x, fx.x, fmaf(fw.y, fx.y, acc));
        }
        uint4 w1 = ld_stream_u4(wr1 + blk);
        uint4 x1 = __ldg(m4 + blk);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fw = __bfloat1622float2(wb1[k]), fx = __bfloat1622float2(xb1[k]);
            acc = fmaf(fw.x, fx.x, fmaf(fw.y, fx.y, acc));
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) z_out[(size_t)b * GATE_RANK + r] = acc;
}

__global__ void __launch_bounds__(64)
mg_stage3_up_blend_kernel(
    const float* __restrict__ h_in,
    const float* __restrict__ m_in,
    const __nv_bfloat16* __restrict__ w_fg, // [2304, 64]
    const __nv_bfloat16* __restrict__ w_gn, // [2304, 64]
    const float* __restrict__ z_in,         // [B, 64]
    float* __restrict__ out_f32) {          // [B, 2304]
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int c = blockIdx.x * 64 + tid; // 36 blocks * 64 = 2304!
    if (c >= H) return;

    pdl_wait();

    __shared__ float sz[GATE_RANK];
    sz[tid] = z_in[(size_t)b * GATE_RANK + tid];
    __syncthreads();

    const uint4* wf = reinterpret_cast<const uint4*>(w_fg + (size_t)c * GATE_RANK);
    const uint4* wg = reinterpret_cast<const uint4*>(w_gn + (size_t)c * GATE_RANK);
    float df = 0.0f, dg = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < (GATE_RANK >> 3); ++blk) {
        uint4 vf = ld_stream_u4(wf + blk);
        uint4 vg = ld_stream_u4(wg + blk);
        const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&vf);
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
        int r = blk << 3;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 ff = __bfloat1622float2(bf[k]);
            float2 fg = __bfloat1622float2(bg[k]);
            float z0 = sz[r + k * 2], z1 = sz[r + k * 2 + 1];
            df = fmaf(ff.x, z0, fmaf(ff.y, z1, df));
            dg = fmaf(fg.x, z0, fmaf(fg.y, z1, dg));
        }
    }
    float hv = h_in[(size_t)b * H + c];
    float mv = m_in[(size_t)b * H + c];
    out_f32[(size_t)b * H + c] = (1.0f - llm5090::fast_tanh(df)) * hv + llm5090::fast_tanh(dg) * mv;
    pdl_trigger();
}

// Fused 3-way Q/K/V MessageGate kernels (runs Q, K, V in parallel across 3x SMs + PDL!)
__global__ void __launch_bounds__(256)
mg_qkv_stage1_kernel(
    const float* __restrict__ hq, const float* __restrict__ hk, const float* __restrict__ hv,
    const float* __restrict__ mq, const float* __restrict__ mk, const float* __restrict__ mv,
    __nv_bfloat16* __restrict__ hmn_out) { // [3 * B * 2 * H]
    int b = blockIdx.x;
    int which = blockIdx.y; // 0=q, 1=k, 2=v
    int B = gridDim.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float* hb = ((which == 0) ? hq : (which == 1 ? hk : hv)) + (size_t)b * H;
    const float* mb = ((which == 0) ? mq : (which == 1 ? mk : mv)) + (size_t)b * H;
    __nv_bfloat16* ho = hmn_out + ((size_t)(which * B + b) * 2 + 0) * H;
    __nv_bfloat16* mo = hmn_out + ((size_t)(which * B + b) * 2 + 1) * H;

    pdl_wait();

    float4 hr[3], mr[3];
    float sqh = 0.0f, sqm = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int c4 = tid + i * 256;
        if (c4 < (H >> 2)) {
            float4 hv4 = *reinterpret_cast<const float4*>(hb + (c4 << 2));
            float4 mv4 = *reinterpret_cast<const float4*>(mb + (c4 << 2));
            hr[i] = hv4; mr[i] = mv4;
            sqh = fmaf(hv4.x, hv4.x, fmaf(hv4.y, hv4.y, fmaf(hv4.z, hv4.z, fmaf(hv4.w, hv4.w, sqh))));
            sqm = fmaf(mv4.x, mv4.x, fmaf(mv4.y, mv4.y, fmaf(mv4.z, mv4.z, fmaf(mv4.w, mv4.w, sqm))));
        }
    }
    sqh = warp_sum(sqh); sqm = warp_sum(sqm);
    __shared__ float smh[8], smm[8], s_ih, s_im;
    if (lane == 0) { smh[warp] = sqh; smm[warp] = sqm; }
    __syncthreads();
    if (warp == 0) {
        float th = warp_sum((lane < 8) ? smh[lane] : 0.0f);
        float tm = warp_sum((lane < 8) ? smm[lane] : 0.0f);
        if (lane == 0) {
            s_ih = rsqrtf(th * (1.0f / (float)H) + RMS_EPS);
            s_im = rsqrtf(tm * (1.0f / (float)H) + RMS_EPS);
        }
    }
    __syncthreads();
    float ih = s_ih, im = s_im;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int c4 = tid + i * 256;
        if (c4 < (H >> 2)) {
            int c = c4 << 2;
            *reinterpret_cast<__nv_bfloat162*>(ho + c) = __floats2bfloat162_rn(hr[i].x * ih, hr[i].y * ih);
            *reinterpret_cast<__nv_bfloat162*>(ho + c + 2) = __floats2bfloat162_rn(hr[i].z * ih, hr[i].w * ih);
            *reinterpret_cast<__nv_bfloat162*>(mo + c) = __floats2bfloat162_rn(mr[i].x * im, mr[i].y * im);
            *reinterpret_cast<__nv_bfloat162*>(mo + c + 2) = __floats2bfloat162_rn(mr[i].z * im, mr[i].w * im);
        }
    }
    pdl_trigger();
}

// 192 CTAs (64 rows x 3 QKV) x 96 threads (3-warp Split-K, 576/96 = 6 exact iters!) + batch-shared wdn!
template <int B_CONST>
__global__ void __launch_bounds__(96)
mg_qkv_stage2_batched_kernel(
    const __nv_bfloat16* __restrict__ wdn_q,
    const __nv_bfloat16* __restrict__ wdn_k,
    const __nv_bfloat16* __restrict__ wdn_v,
    const __nv_bfloat16* __restrict__ hmn, // [3 * B_CONST * 2 * H]
    float* __restrict__ z_out) {           // [3 * B_CONST * 64]
    int r = blockIdx.x;     // 0..63
    int which = blockIdx.y; // 0..2
    int tid = threadIdx.x;  // 0..95
    int lane = tid & 31;
    int warp = tid >> 5;    // 0..2

    pdl_wait();

    const __nv_bfloat16* wdn = (which == 0) ? wdn_q : (which == 1 ? wdn_k : wdn_v);
    const uint4* wr = reinterpret_cast<const uint4*>(wdn + (size_t)r * (2 * H));

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    #pragma unroll
    for (int blk = tid; blk < ((2 * H) >> 3); blk += 96) {
        uint4 w8 = ld_stream_u4(wr + blk);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 fw0 = __bfloat1622float2(wb[0]), fw1 = __bfloat1622float2(wb[1]);
        float2 fw2 = __bfloat1622float2(wb[2]), fw3 = __bfloat1622float2(wb[3]);
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            int wb_idx = which * B_CONST + b;
            uint4 x8 = __ldg(reinterpret_cast<const uint4*>(hmn + (size_t)wb_idx * (2 * H)) + blk);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x8);
            float2 fx0 = __bfloat1622float2(xb[0]), fx1 = __bfloat1622float2(xb[1]);
            float2 fx2 = __bfloat1622float2(xb[2]), fx3 = __bfloat1622float2(xb[3]);
            acc[b] = fmaf(fw0.x, fx0.x, fmaf(fw0.y, fx0.y, fmaf(fw1.x, fx1.x, fmaf(fw1.y, fx1.y,
                     fmaf(fw2.x, fx2.x, fmaf(fw2.y, fx2.y, fmaf(fw3.x, fx3.x, fmaf(fw3.y, fx3.y, acc[b]))))))));
        }
    }

    __shared__ float sm[3][B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]);
        if (lane == 0) sm[warp][b] = s;
    }
    __syncthreads();
    if (tid < B_CONST) {
        int wb_idx = which * B_CONST + tid;
        z_out[(size_t)wb_idx * GATE_RANK + r] = sm[0][tid] + sm[1][tid] + sm[2][tid];
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(128)
mg_qkv_stage2_kernel(
    const __nv_bfloat16* __restrict__ wdn_q,
    const __nv_bfloat16* __restrict__ wdn_k,
    const __nv_bfloat16* __restrict__ wdn_v,
    const __nv_bfloat16* __restrict__ hmn, // [3 * B * 2 * H]
    float* __restrict__ z_out,             // [3 * B * 64]
    int B) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    int wb_idx = blockIdx.y; // 0..3*B-1
    int which = wb_idx / B;
    if (r >= GATE_RANK) return;

    const __nv_bfloat16* wdn = (which == 0) ? wdn_q : (which == 1 ? wdn_k : wdn_v);
    const uint4* wr = reinterpret_cast<const uint4*>(wdn + (size_t)r * (2 * H));
    const uint4* x4 = reinterpret_cast<const uint4*>(hmn + (size_t)wb_idx * (2 * H));
    float acc = 0.0f;
    for (int blk = lane; blk < ((2 * H) >> 3); blk += 32) {
        uint4 w8 = ld_stream_u4(wr + blk);
        uint4 x8 = __ldg(x4 + blk);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x8);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fw = __bfloat1622float2(wb[k]), fx = __bfloat1622float2(xb[k]);
            acc = fmaf(fw.x, fx.x, fmaf(fw.y, fx.y, acc));
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) z_out[(size_t)wb_idx * GATE_RANK + r] = acc;
}

__global__ void __launch_bounds__(64)
mg_qkv_stage3_kernel(
    const float* __restrict__ hq, const float* __restrict__ hk, const float* __restrict__ hv,
    const float* __restrict__ mq, const float* __restrict__ mk, const float* __restrict__ mv,
    const __nv_bfloat16* __restrict__ wfg_q, const __nv_bfloat16* __restrict__ wgn_q,
    const __nv_bfloat16* __restrict__ wfg_k, const __nv_bfloat16* __restrict__ wgn_k,
    const __nv_bfloat16* __restrict__ wfg_v, const __nv_bfloat16* __restrict__ wgn_v,
    const float* __restrict__ z_in,
    float* __restrict__ out_f32, // [3 * B * H]
    int B) {
    int wb_idx = blockIdx.y;
    int which = wb_idx / B;
    int b = wb_idx - which * B;
    int tid = threadIdx.x;
    int c = blockIdx.x * 64 + tid; // 36 blocks * 64 = 2304!
    if (c >= H) return;

    pdl_wait();

    __shared__ float sz[GATE_RANK];
    sz[tid] = z_in[(size_t)wb_idx * GATE_RANK + tid];
    __syncthreads();

    const __nv_bfloat16* wfg = (which == 0) ? wfg_q : (which == 1 ? wfg_k : wfg_v);
    const __nv_bfloat16* wgn = (which == 0) ? wgn_q : (which == 1 ? wgn_k : wgn_v);
    const uint4* wf = reinterpret_cast<const uint4*>(wfg + (size_t)c * GATE_RANK);
    const uint4* wg = reinterpret_cast<const uint4*>(wgn + (size_t)c * GATE_RANK);
    float df = 0.0f, dg = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < (GATE_RANK >> 3); ++blk) {
        uint4 vf = ld_stream_u4(wf + blk);
        uint4 vg = ld_stream_u4(wg + blk);
        const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&vf);
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
        int r = blk << 3;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 ff = __bfloat1622float2(bf[k]);
            float2 fg = __bfloat1622float2(bg[k]);
            float z0 = sz[r + k * 2], z1 = sz[r + k * 2 + 1];
            df = fmaf(ff.x, z0, fmaf(ff.y, z1, df));
            dg = fmaf(fg.x, z0, fmaf(fg.y, z1, dg));
        }
    }
    const float* hb = (which == 0) ? hq : (which == 1 ? hk : hv);
    const float* mb = (which == 0) ? mq : (which == 1 ? mk : mv);
    float hv0 = hb[(size_t)b * H + c];
    float mv0 = mb[(size_t)b * H + c];
    out_f32[(size_t)wb_idx * H + c] = (1.0f - llm5090::fast_tanh(df)) * hv0 + llm5090::fast_tanh(dg) * mv0;
    pdl_trigger();
}

__global__ void __launch_bounds__(256)
rmsnorm_qkv_f16_kernel(
    const float* __restrict__ in_f32, // [3 * B * H]
    const __nv_bfloat16* __restrict__ wq,
    const __nv_bfloat16* __restrict__ wk,
    const __nv_bfloat16* __restrict__ wv,
    __half* __restrict__ oq,
    __half* __restrict__ ok,
    __half* __restrict__ ov,
    int B) {
    int wb_idx = blockIdx.x; // 0..3*B-1
    int which = wb_idx / B;
    int b = wb_idx - which * B;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float* xb = in_f32 + (size_t)wb_idx * H;
    const __nv_bfloat16* w = (which == 0) ? wq : (which == 1 ? wk : wv);
    __half* oh = ((which == 0) ? oq : (which == 1 ? ok : ov)) + (size_t)b * H;

    pdl_wait();

    float4 vr[3];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int c4 = tid + i * 256;
        if (c4 < (H >> 2)) {
            float4 v = *reinterpret_cast<const float4*>(xb + (c4 << 2));
            vr[i] = v;
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    }
    sq = warp_sum(sq);
    __shared__ float sm[8], s_inv;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) s_inv = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
    }
    __syncthreads();
    float ir = s_inv;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int c4 = tid + i * 256;
        if (c4 < (H >> 2)) {
            int c = c4 << 2;
            uint2 wr = *reinterpret_cast<const uint2*>(w + c);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
            float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
            *reinterpret_cast<__half2*>(oh + c) = __floats2half2_rn(vr[i].x * ir * w0.x, vr[i].y * ir * w0.y);
            *reinterpret_cast<__half2*>(oh + c + 2) = __floats2half2_rn(vr[i].z * ir * w1.x, vr[i].w * ir * w1.y);
        }
    }
    pdl_trigger();
}

// ============================================================================
// 4. Blackwell sm_120a BF16 & FP8 Tensor Core (mma.m16n8k16) + PDL Dense GEMVs
//    + Fused Attention QKV/R/Gate/Sink/Dyn (B=1..8) + cuBLAS Prefill GEMM
// ============================================================================
using llm5090::LinearWeight;
using llm5090::WeightKind;
using llm5090::mma_m16n8k16_f32_f16;
using llm5090::mma_m16n8k16_f32_bf16;

__device__ __forceinline__ void decode_fp8_chunk32_f16(uint4 q0, uint4 q1, uint32_t (&o)[16]) {
    const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        __half2 h0 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(words[w] & 0xFFFFu));
        __half2 h1 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(words[w] >> 16));
        o[2 * w + 0] = *reinterpret_cast<uint32_t*>(&h0);
        o[2 * w + 1] = *reinterpret_cast<uint32_t*>(&h1);
    }
}

template <int B_CONST>
__global__ void __launch_bounds__(128)
bf16_linear_h_kernel(
    const __nv_bfloat16* __restrict__ w,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    int n_chunks8 = K >> 3;

    pdl_wait();

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    for (int blk = lane; blk < n_chunks8; blk += 32) {
        uint4 w8 = ld_stream_u4(wr + blk);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 w0 = __bfloat1622float2(wb[0]);
        float2 w1 = __bfloat1622float2(wb[1]);
        float2 w2 = __bfloat1622float2(wb[2]);
        float2 w3 = __bfloat1622float2(wb[3]);
        int koff = blk << 3;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            uint4 x8 = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff));
            const __half2* xb = reinterpret_cast<const __half2*>(&x8);
            float2 x0 = __half22float2(xb[0]);
            float2 x1 = __half22float2(xb[1]);
            float2 x2 = __half22float2(xb[2]);
            float2 x3 = __half22float2(xb[3]);
            acc[b] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y,
                     fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                     fmaf(w2.x, x2.x, fmaf(w2.y, x2.y,
                     fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[b]))))))));
        }
    }
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]);
        if (lane == 0) y[(size_t)b * N + row] = s;
    }
    pdl_trigger();
}

// B=1 PDL FP8 GEMV (16 threads/row -> 8 rows/CTA, exact for K=2304 (9 iters) & K=3072 (12 iters), half2 ALU!)
__global__ void __launch_bounds__(128)
fp8_linear_b1_pdl_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K) {
    int hw = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int row = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const uint4* wr = reinterpret_cast<const uint4*>(w_data + (size_t)row * K);
    float rsc = __ldg(row_scales + row);
    int n_vec16 = K >> 4;

    pdl_wait();

    float acc = 0.0f;
    for (int v = lane; v < n_vec16; v += 16) {
        uint4 w16 = ld_stream_u4(wr + v);
        int koff = v << 4;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_h + koff);
        uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
        const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
        const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
        __half2 p0 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.x & 0xFFFFu)), xb0[0]);
        __half2 p1 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.x >> 16)), xb0[1]);
        p0 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.y & 0xFFFFu)), xb0[2], p0);
        p1 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.y >> 16)), xb0[3], p1);
        p0 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.z & 0xFFFFu)), xb1[0], p0);
        p1 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.z >> 16)), xb1[1], p1);
        p0 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.w & 0xFFFFu)), xb1[2], p0);
        p1 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.w >> 16)), xb1[3], p1);
        float2 pf = __half22float2(__hadd2(p0, p1));
        acc += pf.x + pf.y;
    }
    float s = half_warp_sum(acc) * rsc;
    if (lane == 0) y[row] = s;
    pdl_trigger();
}

// B=1 Zero-Tail-Waste Half-Warp (16 threads/row, 8 rows/CTA, 144/16 = 9 EXACT iters!) FP8 Fused Attn Projs!
__global__ void __launch_bounds__(128)
fused_attn_projs_fp8_b1_kernel(
    const void* __restrict__ wq, const float* __restrict__ sq,
    const void* __restrict__ wk, const float* __restrict__ sk,
    const void* __restrict__ wv, const float* __restrict__ sv,
    const void* __restrict__ wr, const float* __restrict__ sr,
    const void* __restrict__ wg, const float* __restrict__ sg,
    const __nv_bfloat16* __restrict__ wsink,
    const __nv_bfloat16* __restrict__ wk_dyn,
    const __nv_bfloat16* __restrict__ wv_dyn,
    const __half* __restrict__ xq_h,
    const __half* __restrict__ xk_h,
    const __half* __restrict__ xv_h,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    float* __restrict__ out_r,
    float* __restrict__ out_g,
    float* __restrict__ out_sink,
    float* __restrict__ out_k_dyn,
    float* __restrict__ out_v_dyn) {
    int hw = threadIdx.x >> 4;   // 0..7 (8 rows/CTA)
    int lane = threadIdx.x & 15; // 0..15 (144/16 = 9 EXACT iters, 0% tail waste!)
    int gid = blockIdx.x * 8 + hw;

    constexpr int O0 = Q_DIM;                  // 3072
    constexpr int O1 = O0 + KV_DIM;            // 4096
    constexpr int O2 = O1 + KV_DIM;            // 5120
    constexpr int O3 = O2 + REL_DIM;           // 5504
    constexpr int O4 = O3 + Q_DIM;             // 8576
    constexpr int O5 = O4 + NUM_HEADS;         // 8600
    constexpr int O6 = O5 + 32;                // 8632
    constexpr int O7 = O6 + 32;                // 8664

    const void* wp = nullptr;
    const float* rsp = nullptr;
    const __half* xp = xq_h;
    float* op = nullptr;
    int row = 0;
    bool row_is_bf16 = false;

    if (gid < O0)      { wp = wq; rsp = sq; xp = xq_h; op = out_q; row = gid; }
    else if (gid < O1) { wp = wk; rsp = sk; xp = xk_h; op = out_k; row = gid - O0; }
    else if (gid < O2) { wp = wv; rsp = sv; xp = xv_h; op = out_v; row = gid - O1; }
    else if (gid < O3) { wp = wr; rsp = sr; xp = xq_h; op = out_r; row = gid - O2; }
    else if (gid < O4) { wp = wg; rsp = sg; xp = xq_h; op = out_g; row = gid - O3; }
    else if (gid < O5) { wp = wsink; xp = xq_h; op = out_sink; row = gid - O4; row_is_bf16 = true; }
    else if (gid < O6) { if (!wk_dyn) return; wp = wk_dyn; xp = xk_h; op = out_k_dyn; row = gid - O5; row_is_bf16 = true; }
    else if (gid < O7) { if (!wv_dyn) return; wp = wv_dyn; xp = xv_h; op = out_v_dyn; row = gid - O6; row_is_bf16 = true; }
    else return;

    pdl_wait();

    if (!row_is_bf16) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(wp) + (size_t)row * H);
        float rsc = __ldg(rsp + row);
        float acc = 0.0f;
        #pragma unroll
        for (int blk = lane; blk < (H >> 4); blk += 16) {
            uint4 w16 = ld_stream_u4(wr4 + blk);
            const uint4* x4 = reinterpret_cast<const uint4*>(xp + (blk << 4));
            uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 p0 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.x & 0xFFFFu)), xb0[0]);
            __half2 p1 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.x >> 16)), xb0[1]);
            p0 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.y & 0xFFFFu)), xb0[2], p0);
            p1 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.y >> 16)), xb0[3], p1);
            p0 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.z & 0xFFFFu)), xb1[0], p0);
            p1 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.z >> 16)), xb1[1], p1);
            p0 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.w & 0xFFFFu)), xb1[2], p0);
            p1 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.w >> 16)), xb1[3], p1);
            float2 pf = __half22float2(__hadd2(p0, p1));
            acc += pf.x + pf.y;
        }
        float s = half_warp_sum(acc) * rsc;
        if (lane == 0) op[row] = s;
    } else {
        const uint4* wr4 = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(wp) + (size_t)row * H);
        float acc = 0.0f;
        for (int blk = lane; blk < (H >> 3); blk += 16) {
            uint4 w8 = ld_stream_u4(wr4 + blk);
            uint4 x8 = __ldg(reinterpret_cast<const uint4*>(xp + (blk << 3)));
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
            const __half2* xb = reinterpret_cast<const __half2*>(&x8);
            float2 w0 = __bfloat1622float2(wb[0]), x0 = __half22float2(xb[0]);
            float2 w1 = __bfloat1622float2(wb[1]), x1 = __half22float2(xb[1]);
            float2 w2 = __bfloat1622float2(wb[2]), x2 = __half22float2(xb[2]);
            float2 w3 = __bfloat1622float2(wb[3]), x3 = __half22float2(xb[3]);
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                  fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc))))))));
        }
        float s = half_warp_sum(acc);
        if (lane == 0) op[row] = s;
    }
    pdl_trigger();
}

// B=2..8 Blackwell Tensor Core (mma.m16n8k16.f32.f16) FP8 Linear GEMV!
template <int B_CONST, int K_DIM, int SPLITK>
__global__ void __launch_bounds__(SPLITK * 32)
fp8_linear_mma_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N) {
    constexpr int TOTAL_U = K_DIM / (128 * SPLITK);
    static_assert(TOTAL_U * 128 * SPLITK == K_DIM);
    __shared__ float cs[SPLITK][16][8];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = blockIdx.x * 16;
    int ra = r0 + g, rb = r0 + g + 8;
    bool la = (ra < N), lb = (rb < N);
    int c_warp = warp * (4 * TOTAL_U) + t;
    bool lx = (g < B_CONST);
    const __half* xg = lx ? (x_h + (size_t)g * K_DIM) : nullptr;

    pdl_wait();

    float d[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int u = 0; u < TOTAL_U; ++u) {
        int c = c_warp + 4 * u;
        uint4 aq0 = la ? ld_stream_u4(w_data + (size_t)ra * K_DIM + (size_t)c * 32) : make_uint4(0, 0, 0, 0);
        uint4 aq1 = la ? ld_stream_u4(w_data + (size_t)ra * K_DIM + (size_t)c * 32 + 16) : make_uint4(0, 0, 0, 0);
        uint4 bq0 = lb ? ld_stream_u4(w_data + (size_t)rb * K_DIM + (size_t)c * 32) : make_uint4(0, 0, 0, 0);
        uint4 bq1 = lb ? ld_stream_u4(w_data + (size_t)rb * K_DIM + (size_t)c * 32 + 16) : make_uint4(0, 0, 0, 0);

        uint32_t xw[16];
        int col = c * 32;
        if (lx) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                uint4 q = __ldg(reinterpret_cast<const uint4*>(xg + col + 8 * v));
                xw[4 * v + 0] = q.x; xw[4 * v + 1] = q.y;
                xw[4 * v + 2] = q.z; xw[4 * v + 3] = q.w;
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 16; ++v) xw[v] = 0u;
        }
        uint32_t a[16], b[16];
        decode_fp8_chunk32_f16(aq0, aq1, a);
        decode_fp8_chunk32_f16(bq0, bq1, b);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            mma_m16n8k16_f32_f16(d[0], d[1], d[2], d[3],
                                 a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1],
                                 xw[2 * i], xw[2 * i + 1],
                                 d[0], d[1], d[2], d[3]);
        }
    }

    cs[warp][g][2 * t] = d[0];
    cs[warp][g][2 * t + 1] = d[1];
    cs[warp][g + 8][2 * t] = d[2];
    cs[warp][g + 8][2 * t + 1] = d[3];
    __syncthreads();

    for (int k = threadIdx.x; k < 16 * B_CONST; k += SPLITK * 32) {
        int r = k / B_CONST;
        int m = k % B_CONST;
        int row = r0 + r;
        if (row < N) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < SPLITK; ++w) s += cs[w][r][m];
            y[(size_t)m * N + row] = s * row_scales[row];
        }
    }
    pdl_trigger();
}

// Fused B=1..8 Attention Input Projections (BF16 or FP8 for Q/K/V/R/Gate + BF16 for Sink/Dyn) in 1 launch!
template <int B_CONST, bool IS_FP8>
__global__ void __launch_bounds__(128)
fused_attn_projs_kernel(
    const void* __restrict__ wq, const float* __restrict__ sq,
    const void* __restrict__ wk, const float* __restrict__ sk,
    const void* __restrict__ wv, const float* __restrict__ sv,
    const void* __restrict__ wr, const float* __restrict__ sr,
    const void* __restrict__ wg, const float* __restrict__ sg,
    const __nv_bfloat16* __restrict__ wsink,
    const __nv_bfloat16* __restrict__ wk_dyn,
    const __nv_bfloat16* __restrict__ wv_dyn,
    const __half* __restrict__ xq_h,
    const __half* __restrict__ xk_h,
    const __half* __restrict__ xv_h,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    float* __restrict__ out_r,
    float* __restrict__ out_g,
    float* __restrict__ out_sink,
    float* __restrict__ out_k_dyn,
    float* __restrict__ out_v_dyn) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = blockIdx.x * 4 + warp;

    constexpr int O0 = Q_DIM;                  // 3072
    constexpr int O1 = O0 + KV_DIM;            // 4096
    constexpr int O2 = O1 + KV_DIM;            // 5120
    constexpr int O3 = O2 + REL_DIM;           // 5504
    constexpr int O4 = O3 + Q_DIM;             // 8576
    constexpr int O5 = O4 + NUM_HEADS;         // 8600
    constexpr int O6 = O5 + 32;                // 8632
    constexpr int O7 = O6 + 32;                // 8664

    const void* wp = nullptr;
    const float* rsp = nullptr;
    const __half* xp = xq_h;
    float* op = nullptr;
    int row = 0, out_n = 0;
    bool row_is_bf16 = !IS_FP8;

    if (gid < O0)      { wp = wq; rsp = sq; xp = xq_h; op = out_q; row = gid; out_n = Q_DIM; }
    else if (gid < O1) { wp = wk; rsp = sk; xp = xk_h; op = out_k; row = gid - O0; out_n = KV_DIM; }
    else if (gid < O2) { wp = wv; rsp = sv; xp = xv_h; op = out_v; row = gid - O1; out_n = KV_DIM; }
    else if (gid < O3) { wp = wr; rsp = sr; xp = xq_h; op = out_r; row = gid - O2; out_n = REL_DIM; }
    else if (gid < O4) { wp = wg; rsp = sg; xp = xq_h; op = out_g; row = gid - O3; out_n = Q_DIM; }
    else if (gid < O5) { wp = wsink; xp = xq_h; op = out_sink; row = gid - O4; out_n = NUM_HEADS; row_is_bf16 = true; }
    else if (gid < O6) { if (!wk_dyn) return; wp = wk_dyn; xp = xk_h; op = out_k_dyn; row = gid - O5; out_n = 32; row_is_bf16 = true; }
    else if (gid < O7) { if (!wv_dyn) return; wp = wv_dyn; xp = xv_h; op = out_v_dyn; row = gid - O6; out_n = 32; row_is_bf16 = true; }
    else return;

    pdl_wait();

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    if (row_is_bf16) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(wp) + (size_t)row * H);
        for (int blk = lane; blk < (H >> 3); blk += 32) {
            uint4 w8 = ld_stream_u4(wr4 + blk);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
            float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
            float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
            int koff = blk << 3;
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                uint4 x8 = __ldg(reinterpret_cast<const uint4*>(xp + (size_t)b * H + koff));
                const __half2* xb = reinterpret_cast<const __half2*>(&x8);
                float2 x0 = __half22float2(xb[0]), x1 = __half22float2(xb[1]);
                float2 x2 = __half22float2(xb[2]), x3 = __half22float2(xb[3]);
                acc[b] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                         fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[b]))))))));
            }
        }
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float s = warp_sum(acc[b]);
            if (lane == 0) op[(size_t)b * out_n + row] = s;
        }
    } else {
        const uint4* wr4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(wp) + (size_t)row * H);
        float rsc = rsp[row];
        for (int blk = lane; blk < (H >> 4); blk += 32) {
            uint4 w16 = ld_stream_u4(wr4 + blk);
            const uint32_t ws[4] = {w16.x, w16.y, w16.z, w16.w};
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wf[2 * j + 0] = __half22float2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(ws[j] & 0xFFFFu)));
                wf[2 * j + 1] = __half22float2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(ws[j] >> 16)));
            }
            int koff = blk << 4;
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x4 = reinterpret_cast<const uint4*>(xp + (size_t)b * H + koff);
                uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
                const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xb0[j]);
                    acc[b] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[b]));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xb1[j]);
                    acc[b] = fmaf(wf[4 + j].x, xf.x, fmaf(wf[4 + j].y, xf.y, acc[b]));
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float s = warp_sum(acc[b]) * rsc;
            if (lane == 0) op[(size_t)b * out_n + row] = s;
        }
    }
    pdl_trigger();
}

// Blackwell Tensor Core Zero-Shuffle 64B FP8 helper (shared by fused_attn_projs_tc & unembed_tc)
__device__ __forceinline__ void ink2_mma_fp8_chunk16(
    float& d0, float& d1, float& d2, float& d3,
    uint4 raw0, uint4 raw1, uint4 xq0, uint4 xq1) {
    auto step8 = [&](uint32_t w0_lo, uint32_t w0_hi, uint32_t w1_lo, uint32_t w1_hi, uint4 xq) {
        __half2 a0 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w0_lo & 0xFFFFu));
        __half2 a1 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w0_lo >> 16));
        __half2 a2 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w0_hi & 0xFFFFu));
        __half2 a3 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w0_hi >> 16));
        __half2 b0 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w1_lo & 0xFFFFu));
        __half2 b1 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w1_lo >> 16));
        __half2 b2 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w1_hi & 0xFFFFu));
        __half2 b3 = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w1_hi >> 16));
        mma_m16n8k16_f32_f16(d0, d1, d2, d3,
            *reinterpret_cast<uint32_t*>(&a0), *reinterpret_cast<uint32_t*>(&b0),
            *reinterpret_cast<uint32_t*>(&a1), *reinterpret_cast<uint32_t*>(&b1),
            xq.x, xq.y, d0, d1, d2, d3);
        mma_m16n8k16_f32_f16(d0, d1, d2, d3,
            *reinterpret_cast<uint32_t*>(&a2), *reinterpret_cast<uint32_t*>(&b2),
            *reinterpret_cast<uint32_t*>(&a3), *reinterpret_cast<uint32_t*>(&b3),
            xq.z, xq.w, d0, d1, d2, d3);
    };
    step8(raw0.x, raw0.y, raw1.x, raw1.y, xq0);
    step8(raw0.z, raw0.w, raw1.z, raw1.w, xq1);
}

// Blackwell Tensor Core Fused B=2..8 Attention Projections (FP8 Q/K/V/R/Gate + exact BF16 Sink/Dyn)
template <int B_CONST>
__global__ void __launch_bounds__(128)
fused_attn_projs_tc_kernel(
    const void* __restrict__ wq, const float* __restrict__ sq,
    const void* __restrict__ wk, const float* __restrict__ sk,
    const void* __restrict__ wv, const float* __restrict__ sv,
    const void* __restrict__ wr, const float* __restrict__ sr,
    const void* __restrict__ wg, const float* __restrict__ sg,
    const __nv_bfloat16* __restrict__ wsink,
    const __nv_bfloat16* __restrict__ wk_dyn,
    const __nv_bfloat16* __restrict__ wv_dyn,
    const __half* __restrict__ xq_h,
    const __half* __restrict__ xk_h,
    const __half* __restrict__ xv_h,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    float* __restrict__ out_r,
    float* __restrict__ out_g,
    float* __restrict__ out_sink,
    float* __restrict__ out_k_dyn,
    float* __restrict__ out_v_dyn) {
    pdl_wait();
    constexpr int O0 = Q_DIM;                  // 3072 (192 x 16)
    constexpr int O1 = O0 + KV_DIM;            // 4096 (256 x 16)
    constexpr int O2 = O1 + KV_DIM;            // 5120 (320 x 16)
    constexpr int O3 = O2 + REL_DIM;           // 5504 (344 x 16)
    constexpr int O4 = O3 + Q_DIM;             // 8576 (536 x 16)

    __shared__ float sm[4][16][8];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row_base = blockIdx.x * 16;

    if (row_base < O4) {
        const uint8_t* wp;
        const float* rsp;
        const __half* xp;
        float* op;
        int local_base, out_n;
        if (row_base < O0)      { wp = static_cast<const uint8_t*>(wq); rsp = sq; xp = xq_h; op = out_q; local_base = row_base;      out_n = Q_DIM; }
        else if (row_base < O1) { wp = static_cast<const uint8_t*>(wk); rsp = sk; xp = xk_h; op = out_k; local_base = row_base - O0; out_n = KV_DIM; }
        else if (row_base < O2) { wp = static_cast<const uint8_t*>(wv); rsp = sv; xp = xv_h; op = out_v; local_base = row_base - O1; out_n = KV_DIM; }
        else if (row_base < O3) { wp = static_cast<const uint8_t*>(wr); rsp = sr; xp = xq_h; op = out_r; local_base = row_base - O2; out_n = REL_DIM; }
        else                    { wp = static_cast<const uint8_t*>(wg); rsp = sg; xp = xq_h; op = out_g; local_base = row_base - O3; out_n = Q_DIM; }

        int g = lane >> 2;
        int t = lane & 3;
        int r0 = local_base + g;
        int r1 = r0 + 8;
        const uint4* wr0 = reinterpret_cast<const uint4*>(wp + (size_t)r0 * H);
        const uint4* wr1 = reinterpret_cast<const uint4*>(wp + (size_t)r1 * H);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        // H = 2304 -> 144 chunks of 16 -> 9 iters per warp (4 warps x 4 threads = 16 chunks/iter!)
        for (int base_c = warp * 4; base_c < (H >> 4); base_c += 16) {
            int c = base_c + t;
            uint4 raw0 = ld_stream_u4(wr0 + c);
            uint4 raw1 = ld_stream_u4(wr1 + c);
            uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0;
            if (g < B_CONST) {
                const uint4* x4 = reinterpret_cast<const uint4*>(xp + (size_t)g * H + (c << 4));
                xq0 = __ldg(x4 + 0); xq1 = __ldg(x4 + 1);
            }
            ink2_mma_fp8_chunk16(d0, d1, d2, d3, raw0, raw1, xq0, xq1);
        }

        sm[warp][g][t * 2 + 0] = d0;
        sm[warp][g][t * 2 + 1] = d1;
        sm[warp][g + 8][t * 2 + 0] = d2;
        sm[warp][g + 8][t * 2 + 1] = d3;
        __syncthreads();

        int r_loc = tid >> 3;
        int b = tid & 7;
        if (b < B_CONST) {
            int out_row = local_base + r_loc;
            float rsc = __ldg(rsp + out_row);
            float s = (sm[0][r_loc][b] + sm[1][r_loc][b] + sm[2][r_loc][b] + sm[3][r_loc][b]) * rsc;
            op[(size_t)b * out_n + out_row] = s;
        }
    } else {
        // 4-Warp Split-K BF16 Tensor Core for sink[24] (CTAs 536..537), k_dyn[32] (538..539), v_dyn[32] (540..541)!
        int tail_cta = blockIdx.x - (O4 >> 4); // 0..5
        const __nv_bfloat16* wp = nullptr;
        const __half* xp = xq_h;
        float* op = nullptr;
        int local_base = 0, out_n = 0;
        if (tail_cta < 2) {
            wp = wsink; xp = xq_h; op = out_sink; local_base = tail_cta * 16; out_n = NUM_HEADS;
        } else if (tail_cta < 4) {
            if (!wk_dyn) { pdl_trigger(); return; }
            wp = wk_dyn; xp = xk_h; op = out_k_dyn; local_base = (tail_cta - 2) * 16; out_n = 32;
        } else if (tail_cta < 6) {
            if (!wv_dyn) { pdl_trigger(); return; }
            wp = wv_dyn; xp = xv_h; op = out_v_dyn; local_base = (tail_cta - 4) * 16; out_n = 32;
        } else {
            pdl_trigger();
            return;
        }

        int g = lane >> 2;
        int t = lane & 3;
        int r0 = local_base + g;
        int r1 = r0 + 8;
        bool v0 = (r0 < out_n);
        bool v1 = (r1 < out_n);
        const uint4* wr0 = reinterpret_cast<const uint4*>(wp + (size_t)(v0 ? r0 : 0) * H);
        const uint4* wr1 = reinterpret_cast<const uint4*>(wp + (size_t)(v1 ? r1 : 0) * H);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int base_c = warp * 4; base_c < (H >> 3); base_c += 16) {
            int c = base_c + t;
            uint4 w0 = v0 ? ld_stream_u4(wr0 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 w1 = v1 ? ld_stream_u4(wr1 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 x_f16 = make_uint4(0u, 0u, 0u, 0u);
            if (g < B_CONST) {
                x_f16 = __ldg(reinterpret_cast<const uint4*>(xp + (size_t)g * H + (c << 3)));
            }
            const __half2* xh = reinterpret_cast<const __half2*>(&x_f16);
            float2 f0 = __half22float2(xh[0]), f1 = __half22float2(xh[1]);
            float2 f2 = __half22float2(xh[2]), f3 = __half22float2(xh[3]);
            __nv_bfloat162 xb0 = __floats2bfloat162_rn(f0.x, f0.y);
            __nv_bfloat162 xb1 = __floats2bfloat162_rn(f1.x, f1.y);
            __nv_bfloat162 xb2 = __floats2bfloat162_rn(f2.x, f2.y);
            __nv_bfloat162 xb3 = __floats2bfloat162_rn(f3.x, f3.y);
            mma_m16n8k16_f32_bf16(d0, d1, d2, d3,
                w0.x, w1.x, w0.y, w1.y,
                *reinterpret_cast<uint32_t*>(&xb0), *reinterpret_cast<uint32_t*>(&xb1),
                d0, d1, d2, d3);
            mma_m16n8k16_f32_bf16(d0, d1, d2, d3,
                w0.z, w1.z, w0.w, w1.w,
                *reinterpret_cast<uint32_t*>(&xb2), *reinterpret_cast<uint32_t*>(&xb3),
                d0, d1, d2, d3);
        }

        sm[warp][g][t * 2 + 0] = d0;
        sm[warp][g][t * 2 + 1] = d1;
        sm[warp][g + 8][t * 2 + 0] = d2;
        sm[warp][g + 8][t * 2 + 1] = d3;
        __syncthreads();

        int r_loc = tid >> 3;
        int b = tid & 7;
        int out_row = local_base + r_loc;
        if (b < B_CONST && out_row < out_n) {
            float s = sm[0][r_loc][b] + sm[1][r_loc][b] + sm[2][r_loc][b] + sm[3][r_loc][b];
            op[(size_t)b * out_n + out_row] = s;
        }
    }
    pdl_trigger();
}

__global__ void fp8_dequant_to_bf16_kernel(
    const uint8_t* __restrict__ src_fp8,
    const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ dst_bf16,
    int N, int K) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_vec = ((size_t)N * K) >> 1;
    if (idx >= total_vec) return;
    int row = (int)((idx << 1) / K);
    float rsc = row_scales[row];
    uint16_t packed = reinterpret_cast<const uint16_t*>(src_fp8)[idx];
    float2 f = __half22float2(cvt_e4m3x2_to_half2(packed));
    reinterpret_cast<__nv_bfloat162*>(dst_bf16)[idx] = __floats2bfloat162_rn(f.x * rsc, f.y * rsc);
}

__global__ void f16_to_bf16_vec_kernel(const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        uint2 h4 = *reinterpret_cast<const uint2*>(src + i);
        const __half2* hp = reinterpret_cast<const __half2*>(&h4);
        float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
        uint2 o;
        o.x = *reinterpret_cast<uint32_t*>(&b0);
        o.y = *reinterpret_cast<uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(dst + i) = o;
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) dst[k] = __float2bfloat16(__half2float(src[k]));
    }
}

// ============================================================================
// 5. Static SConv (k=4, /sqrt(5)) & Dynamic SConv (k=4, /3.0)
//    Static conv_w layout: [C, 4] where w[3] weights current token t, w[2] -> t-1, w[1] -> t-2, w[0] -> t-3
//    Dynamic static_w layout: [4, C] where static_w[0] weights current token t, [1] -> t-1, [2] -> t-2, [3] -> t-3
//    Dynamic dyn_w layout: [B, 8, 4] where dyn_w[b, h, 0] weights current token t, [1] -> t-1, ...
//    conv_state layout: [3, C] where [0]=t-3, [1]=t-2, [2]=t-1
// ============================================================================
__global__ void __launch_bounds__(256)
static_sconv_kernel(
    float* __restrict__ x,                   // [B, C] in-place
    const __nv_bfloat16* __restrict__ w_bf16,// [C, 4]
    float* __restrict__ state,               // [3, C]
    float* __restrict__ state_hist,          // optional [8, hist_stride_f32] for B=2..8 rollback
    size_t hist_stride_f32,
    int C, int B) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    pdl_wait();

    float w0 = __bfloat162float(w_bf16[c * 4 + 0]); // t-3
    float w1 = __bfloat162float(w_bf16[c * 4 + 1]); // t-2
    float w2 = __bfloat162float(w_bf16[c * 4 + 2]); // t-1
    float w3 = __bfloat162float(w_bf16[c * 4 + 3]); // t

    float s0 = state[0 * C + c];
    float s1 = state[1 * C + c];
    float s2 = state[2 * C + c];

    for (int b = 0; b < B; ++b) {
        float cur = x[(size_t)b * C + c];
        float conv = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * cur)));
        x[(size_t)b * C + c] = (conv + cur) * INV_SQRT_5;
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (state_hist != nullptr) {
            float* hb = state_hist + (size_t)b * hist_stride_f32;
            hb[0 * C + c] = s0;
            hb[1 * C + c] = s1;
            hb[2 * C + c] = s2;
        }
    }
    state[0 * C + c] = s0;
    state[1 * C + c] = s1;
    state[2 * C + c] = s2;
    pdl_trigger();
}

__global__ void __launch_bounds__(256)
dynamic_sconv_kernel(
    float* __restrict__ x,                    // [B, 1024] in-place
    const __nv_bfloat16* __restrict__ sw_bf16,// [4, 1024] lag=0..3
    const float* __restrict__ dyn_w,          // [B, 32] -> [B, 8, 4] lag=0..3
    float* __restrict__ state,                // [3, 1024] [0]=t-3,[1]=t-2,[2]=t-1
    float* __restrict__ state_hist,           // optional [8, hist_stride_f32]
    size_t hist_stride_f32,
    int B) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= KV_DIM) return;
    int kvh = c / HD;

    pdl_wait();

    float sw0 = __bfloat162float(sw_bf16[0 * KV_DIM + c]); // lag 0 (t)
    float sw1 = __bfloat162float(sw_bf16[1 * KV_DIM + c]); // lag 1 (t-1)
    float sw2 = __bfloat162float(sw_bf16[2 * KV_DIM + c]); // lag 2 (t-2)
    float sw3 = __bfloat162float(sw_bf16[3 * KV_DIM + c]); // lag 3 (t-3)

    float s0 = state[0 * KV_DIM + c]; // t-3
    float s1 = state[1 * KV_DIM + c]; // t-2
    float s2 = state[2 * KV_DIM + c]; // t-1

    for (int b = 0; b < B; ++b) {
        const float* dw = dyn_w + (size_t)b * 32 + kvh * 4;
        float cur = x[(size_t)b * KV_DIM + c];
        float conv = fmaf(sw0 + dw[0], cur,
                     fmaf(sw1 + dw[1], s2,
                     fmaf(sw2 + dw[2], s1, (sw3 + dw[3]) * s0)));
        x[(size_t)b * KV_DIM + c] = (conv + cur) * INV_SQRT_9;
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (state_hist != nullptr) {
            float* hb = state_hist + (size_t)b * hist_stride_f32;
            hb[0 * KV_DIM + c] = s0;
            hb[1 * KV_DIM + c] = s1;
            hb[2 * KV_DIM + c] = s2;
        }
    }
    state[0 * KV_DIM + c] = s0;
    state[1 * KV_DIM + c] = s1;
    state[2 * KV_DIM + c] = s2;
    pdl_trigger();
}

// ============================================================================
// 6. Fused Single-Launch Prep Q, R, K, V + Store KV Cache (grid = (56, B), 128 threads, PDL!)
//    Eliminates 96 kernel launches/step + 128-bit vectorized r_proj loads!
//    - blockIdx.x 0..23:  Q: * q_scale -> L2Clip(22.627417) -> * log_scale (if global)
//    - blockIdx.x 24..47: R: * rel_scale -> L2Clip(8.0) -> * log_scale -> @ rel_proj[16, 1024] -> rel_bias
//    - blockIdx.x 48..55: K: L2Clip -> k_cache; V: unweighted RMSNorm -> v_cache
// ============================================================================
__global__ void __launch_bounds__(128)
prep_qkr_store_kv_fused_kernel(
    float* __restrict__ q,                     // [B, 24, 128] in-place
    const __nv_bfloat16* __restrict__ q_scale, // [24, 128]
    const float* __restrict__ r_in,            // [B, 24, 16]
    const __nv_bfloat16* __restrict__ r_scale, // [24, 16]
    const __nv_bfloat16* __restrict__ r_proj,  // [16, 1024]
    float* __restrict__ rel_bias,              // [B, 24, 1024]
    const float* __restrict__ k_in,            // [B, 8, 128]
    const float* __restrict__ v_in,            // [B, 8, 128]
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    void* __restrict__ k_scale,
    void* __restrict__ v_scale,
    int kv_fmt,
    int kv_cap,
    int is_global,
    const int32_t* __restrict__ d_pos) {
    int slot_id = blockIdx.x; // 0..55
    int b = blockIdx.y;
    int tid = threadIdx.x;    // 0..127
    int lane = tid & 31;
    int warp = tid >> 5;
    int pos = *d_pos + b;

    pdl_wait();

    __shared__ float smk[4], smv[4];
    __shared__ float s_km, s_vm;
    __shared__ float sr[D_REL];

    if (slot_id < NUM_HEADS) {
        int h = slot_id;
        float* qh = q + ((size_t)b * NUM_HEADS + h) * HD;
        float v = qh[tid] * __bfloat162float(q_scale[h * HD + tid]);
        float sq = warp_sum(v * v);
        if (lane == 0) smk[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = warp_sum((lane < 4) ? smk[lane] : 0.0f);
            if (lane == 0) {
                float norm = sqrtf(tot);
                float clip = fminf(1.0f, QK_CLIP / (norm + 1e-6f));
                float lsc = is_global ? compute_log_scale(pos) : 1.0f;
                s_km = clip * lsc;
            }
        }
        __syncthreads();
        qh[tid] = v * s_km;
    } else if (slot_id < 2 * NUM_HEADS) {
        int h = slot_id - NUM_HEADS;
        if (tid < D_REL) {
            float v = r_in[((size_t)b * NUM_HEADS + h) * D_REL + tid] * __bfloat162float(r_scale[h * D_REL + tid]);
            float sq = half_warp_sum(v * v);
            float clip = fminf(1.0f, REL_CLIP / (sqrtf(sq) + 1e-6f));
            float lsc = is_global ? compute_log_scale(pos) : 1.0f;
            sr[tid] = v * (clip * lsc);
        }
        __syncthreads();

        // Vectorized 128-bit loads: 128 threads x 8 consecutive d's = 1024 exact!
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k = 0; k < D_REL; ++k) {
            float rk = sr[k];
            uint4 rp = __ldg(reinterpret_cast<const uint4*>(r_proj + k * REL_EXTENT) + tid);
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rp);
            float2 f0 = __bfloat1622float2(rb[0]), f1 = __bfloat1622float2(rb[1]);
            float2 f2 = __bfloat1622float2(rb[2]), f3 = __bfloat1622float2(rb[3]);
            acc[0] = fmaf(rk, f0.x, acc[0]); acc[1] = fmaf(rk, f0.y, acc[1]);
            acc[2] = fmaf(rk, f1.x, acc[2]); acc[3] = fmaf(rk, f1.y, acc[3]);
            acc[4] = fmaf(rk, f2.x, acc[4]); acc[5] = fmaf(rk, f2.y, acc[5]);
            acc[6] = fmaf(rk, f3.x, acc[6]); acc[7] = fmaf(rk, f3.y, acc[7]);
        }
        float* out = rel_bias + ((size_t)b * NUM_HEADS + h) * REL_EXTENT + tid * 8;
        *reinterpret_cast<float4*>(out) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(out + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    } else {
        int kvh = slot_id - 2 * NUM_HEADS; // 0..7
        int is_swa = is_global ? 0 : 1;
        int slot = is_swa ? (pos & (SWA_RING_CAP - 1)) : pos;
        if (is_swa || slot < kv_cap) {
            const float* kh = k_in + ((size_t)b * NUM_KV_HEADS + kvh) * HD;
            const float* vh = v_in + ((size_t)b * NUM_KV_HEADS + kvh) * HD;
            float kv = kh[tid];
            float vv = vh[tid];
            float ksq = warp_sum(kv * kv);
            float vsq = warp_sum(vv * vv);
            if (lane == 0) { smk[warp] = ksq; smv[warp] = vsq; }
            __syncthreads();
            if (warp == 0) {
                float tk = warp_sum((lane < 4) ? smk[lane] : 0.0f);
                float tv = warp_sum((lane < 4) ? smv[lane] : 0.0f);
                if (lane == 0) {
                    s_km = fminf(1.0f, QK_CLIP / (sqrtf(tk) + 1e-6f));
                    s_vm = rsqrtf(tv * (1.0f / (float)HD) + RMS_EPS);
                }
            }
            __syncthreads();
            kv *= s_km;
            vv *= s_vm;

            size_t tok_off = (size_t)slot * KV_DIM + kvh * HD;
            if (kv_fmt == 0) {
                reinterpret_cast<__nv_bfloat16*>(k_cache)[tok_off + tid] = __float2bfloat16(kv);
                reinterpret_cast<__nv_bfloat16*>(v_cache)[tok_off + tid] = __float2bfloat16(vv);
            } else if (kv_fmt == 1) {
                float kmx = warp_max(fabsf(kv));
                float vmx = warp_max(fabsf(vv));
                if (lane == 0) { smk[warp] = kmx; smv[warp] = vmx; }
                __syncthreads();
                if (warp == 0) {
                    float tk = warp_max((lane < 4) ? smk[lane] : 0.0f);
                    float tv = warp_max((lane < 4) ? smv[lane] : 0.0f);
                    if (lane == 0) {
                        float ksc = fmaxf(tk / 448.0f, 1e-8f);
                        float vsc = fmaxf(tv / 448.0f, 1e-8f);
                        reinterpret_cast<float*>(k_scale)[(size_t)slot * NUM_KV_HEADS + kvh] = ksc;
                        reinterpret_cast<float*>(v_scale)[(size_t)slot * NUM_KV_HEADS + kvh] = vsc;
                        s_km = 1.0f / ksc;
                        s_vm = 1.0f / vsc;
                    }
                }
                __syncthreads();
                __nv_fp8_e4m3 kq(kv * s_km);
                __nv_fp8_e4m3 vq(vv * s_vm);
                reinterpret_cast<uint8_t*>(k_cache)[tok_off + tid] = kq.__x;
                reinterpret_cast<uint8_t*>(v_cache)[tok_off + tid] = vq.__x;
            } else {
                float kmin = kv, kmax = kv, vmin = vv, vmax = vv;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    kmin = fminf(kmin, __shfl_xor_sync(0xffffffffu, kmin, off));
                    kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, off));
                    vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, off));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
                }
                float ksc = fmaxf((kmax - kmin) * (1.0f / 15.0f), 1e-8f);
                float vsc = fmaxf((vmax - vmin) * (1.0f / 15.0f), 1e-8f);
                int kq = max(0, min(15, __float2int_rn((kv - kmin) / ksc)));
                int vq = max(0, min(15, __float2int_rn((vv - vmin) / vsc)));
                int kq_hi = __shfl_down_sync(0xffffffffu, kq, 1);
                int vq_hi = __shfl_down_sync(0xffffffffu, vq, 1);
                if ((lane & 1) == 0) {
                    size_t byte_idx = (size_t)slot * (KV_DIM >> 1) + (kvh * HD + tid) / 2;
                    reinterpret_cast<uint8_t*>(k_cache)[byte_idx] = static_cast<uint8_t>(kq | (kq_hi << 4));
                    reinterpret_cast<uint8_t*>(v_cache)[byte_idx] = static_cast<uint8_t>(vq | (vq_hi << 4));
                }
                if (lane == 0) {
                    size_t sc_idx = ((size_t)slot * NUM_KV_HEADS + kvh) * KV_Q4_GROUPS + warp;
                    reinterpret_cast<__half2*>(k_scale)[sc_idx] = __floats2half2_rn(ksc, kmin);
                    reinterpret_cast<__half2*>(v_scale)[sc_idx] = __floats2half2_rn(vsc, vmin);
                }
            }
        }
    }
    pdl_trigger();
}

// ============================================================================
// 7. Attention Decode (Split-K Global + Direct SWA Ring) & Prefill
//    Supports BF16 / FP8 / Group-32 Asym Q4 KV, RelativePositionBias, Attention Sinks,
//    and Fused Gated Output (* sigmoid(gate_attn)) -> FP16!
// ============================================================================
__device__ __forceinline__ float4 load_kv_f4(
    const void* cache, const void* scale, int kv_fmt, int slot, int kvh, int d4) {
    // d4 is element index multiple of 4 (0, 4, 8, ..., 124)
    if (kv_fmt == 0) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(cache) + (size_t)slot * KV_DIM + kvh * HD + d4;
        uint2 raw = *reinterpret_cast<const uint2*>(p);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if (kv_fmt == 1) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(cache) + (size_t)slot * KV_DIM + kvh * HD + d4;
        uint32_t raw = *reinterpret_cast<const uint32_t*>(p);
        float sc = __ldg(reinterpret_cast<const float*>(scale) + (size_t)slot * NUM_KV_HEADS + kvh);
        float2 f0 = __half22float2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw & 0xFFFFu)));
        float2 f1 = __half22float2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw >> 16)));
        return make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
    } else {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(cache) + (size_t)slot * (KV_DIM >> 1) + (kvh * HD + d4) / 2;
        uint16_t raw = *reinterpret_cast<const uint16_t*>(p);
        int grp = d4 >> 5;
        float2 sm = __half22float2(__ldg(reinterpret_cast<const __half2*>(scale) + ((size_t)slot * NUM_KV_HEADS + kvh) * KV_Q4_GROUPS + grp));
        float sc = sm.x, mn = sm.y;
        return make_float4(
            fmaf(static_cast<float>(raw & 0xFu), sc, mn),
            fmaf(static_cast<float>((raw >> 4) & 0xFu), sc, mn),
            fmaf(static_cast<float>((raw >> 8) & 0xFu), sc, mn),
            fmaf(static_cast<float>((raw >> 12) & 0xFu), sc, mn));
    }
}

// GQA=3 KV-Grouped Split-K SWA Decode Stage 1: grid = (SWA_SPLIT_K=8, NUM_KV_HEADS=8, B) -> 3x less KV HBM!
__global__ void __launch_bounds__(128)
attn_swa_splitk_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ rel_bias,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const void* __restrict__ k_scale,
    const void* __restrict__ v_scale,
    int kv_fmt,
    float* __restrict__ split_buf, // [B, NUM_HEADS, SWA_SPLIT_K, HD + 4]
    const int32_t* __restrict__ d_pos) {
    int sp = blockIdx.x;
    int kvh = blockIdx.y; // 0..7
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int d4 = lane * 4;

    pdl_wait();

    int qpos = *d_pos + b;
    int start_t = (qpos >= SWA_WIN) ? (qpos - SWA_WIN + 1) : 0;
    int end_t = qpos + 1;
    int win_len = end_t - start_t;
    int chunk = (win_len + SWA_SPLIT_K - 1) / SWA_SPLIT_K;
    int t0 = start_t + sp * chunk;
    int t1 = min(end_t, t0 + chunk);

    if (t0 >= t1) {
        if (tid < GQA) {
            int h = kvh * GQA + tid;
            float* out_sp = split_buf + (((size_t)b * NUM_HEADS + h) * SWA_SPLIT_K + sp) * (HD + 4);
            out_sp[HD] = -1e30f;
            out_sp[HD + 1] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    float4 qv[GQA];
    const float* rb[GQA];
    float m[GQA], l[GQA];
    float4 acc[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int h = kvh * GQA + g;
        qv[g] = *reinterpret_cast<const float4*>(q_in + ((size_t)b * NUM_HEADS + h) * HD + d4);
        rb[g] = rel_bias + ((size_t)b * NUM_HEADS + h) * REL_EXTENT;
        m[g] = -1e30f;
        l[g] = 0.0f;
        acc[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int t = t0 + warp; t < t1; t += 4) {
        int slot = t & (SWA_RING_CAP - 1);
        float4 kv = load_kv_f4(k_cache, k_scale, kv_fmt, slot, kvh, d4);
        float4 vv = load_kv_f4(v_cache, v_scale, kv_fmt, slot, kvh, d4);
        int dist = qpos - t;
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float dot = fmaf(qv[g].x, kv.x, fmaf(qv[g].y, kv.y, fmaf(qv[g].z, kv.z, qv[g].w * kv.w)));
            float score = warp_sum(dot) * INV_SQRT_HD + rb[g][dist];
            float mn = fmaxf(m[g], score);
            float al = expf(m[g] - mn);
            float p = expf(score - mn);
            acc[g].x = fmaf(acc[g].x, al, p * vv.x);
            acc[g].y = fmaf(acc[g].y, al, p * vv.y);
            acc[g].z = fmaf(acc[g].z, al, p * vv.z);
            acc[g].w = fmaf(acc[g].w, al, p * vv.w);
            l[g] = l[g] * al + p;
            m[g] = mn;
        }
    }

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][HD];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (lane == 0) { sm_m[warp] = m[g]; sm_l[warp] = l[g]; }
        *reinterpret_cast<float4*>(&sm_o[warp][d4]) = acc[g];
        __syncthreads();
        if (warp == 0) {
            float gm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float gl = 0.0f;
            float4 go = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sm_l[w] > 0.0f) {
                    float sc = expf(sm_m[w] - gm);
                    gl += sm_l[w] * sc;
                    float4 wo = *reinterpret_cast<const float4*>(&sm_o[w][d4]);
                    go.x = fmaf(wo.x, sc, go.x);
                    go.y = fmaf(wo.y, sc, go.y);
                    go.z = fmaf(wo.z, sc, go.z);
                    go.w = fmaf(wo.w, sc, go.w);
                }
            }
            int h = kvh * GQA + g;
            float* out_sp = split_buf + (((size_t)b * NUM_HEADS + h) * SWA_SPLIT_K + sp) * (HD + 4);
            *reinterpret_cast<float4*>(out_sp + d4) = go;
            if (lane == 0) { out_sp[HD] = gm; out_sp[HD + 1] = gl; }
        }
        __syncthreads();
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(128)
attn_swa_reduce_kernel(
    const float* __restrict__ split_buf,
    const float* __restrict__ gate_in,
    const float* __restrict__ sink_in,
    __half* __restrict__ out_h) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127

    pdl_wait();

    const float* base = split_buf + ((size_t)b * NUM_HEADS + h) * SWA_SPLIT_K * (HD + 4);
    __shared__ float sm_m[SWA_SPLIT_K], sm_l[SWA_SPLIT_K], s_gl;

    if (tid < SWA_SPLIT_K) {
        sm_m[tid] = base[tid * (HD + 4) + HD];
        sm_l[tid] = base[tid * (HD + 4) + HD + 1];
    }
    __syncthreads();

    if (tid == 0) {
        float sink_logit = sink_in[(size_t)b * NUM_HEADS + h];
        float gm = sink_logit;
        #pragma unroll
        for (int s = 0; s < SWA_SPLIT_K; ++s) gm = fmaxf(gm, sm_m[s]);
        float gl = expf(sink_logit - gm);
        #pragma unroll
        for (int s = 0; s < SWA_SPLIT_K; ++s) {
            if (sm_l[s] > 0.0f) {
                float sc = expf(sm_m[s] - gm);
                gl += sm_l[s] * sc;
                sm_m[s] = sc;
            } else {
                sm_m[s] = 0.0f;
            }
        }
        s_gl = 1.0f / gl;
    }
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < SWA_SPLIT_K; ++s) {
        float sc = sm_m[s];
        if (sc > 0.0f) acc = fmaf(base[s * (HD + 4) + tid], sc, acc);
    }
    float g = gate_in[((size_t)b * NUM_HEADS + h) * HD + tid];
    float out_v = (acc * s_gl) / (1.0f + expf(-g));
    out_h[((size_t)b * NUM_HEADS + h) * HD + tid] = __float2half(out_v);
    pdl_trigger();
}

// Single-pass SWA decode (used for prefill B > 8)
__global__ void __launch_bounds__(128)
attn_swa_decode_kernel(
    const float* __restrict__ q_in,       // [B, 24, 128]
    const float* __restrict__ gate_in,    // [B, 24, 128]
    const float* __restrict__ rel_bias,   // [B, 24, 1024]
    const float* __restrict__ sink_in,    // [B, 24]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const void* __restrict__ k_scale,
    const void* __restrict__ v_scale,
    int kv_fmt,
    __half* __restrict__ out_h,           // [B, 3072]
    const int32_t* __restrict__ d_pos) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int kvh = h / GQA;
    int d4 = lane * 4;

    int qpos = *d_pos + b;
    int start_t = (qpos >= SWA_WIN) ? (qpos - SWA_WIN + 1) : 0;
    int end_t = qpos + 1;

    const float* qh = q_in + ((size_t)b * NUM_HEADS + h) * HD;
    float4 qv = *reinterpret_cast<const float4*>(qh + d4);
    const float* rb = rel_bias + ((size_t)b * NUM_HEADS + h) * REL_EXTENT;

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int t = start_t + warp; t < end_t; t += 4) {
        int slot = t & (SWA_RING_CAP - 1);
        float4 kv = load_kv_f4(k_cache, k_scale, kv_fmt, slot, kvh, d4);
        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        dot = warp_sum(dot);
        int dist = qpos - t;
        float score = dot * INV_SQRT_HD + rb[dist];
        float4 vv = load_kv_f4(v_cache, v_scale, kv_fmt, slot, kvh, d4);

        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        acc.x = fmaf(acc.x, alpha, p * vv.x);
        acc.y = fmaf(acc.y, alpha, p * vv.y);
        acc.z = fmaf(acc.z, alpha, p * vv.z);
        acc.w = fmaf(acc.w, alpha, p * vv.w);
        l = l * alpha + p;
        m = m_new;
    }

    // Reduce 4 warps + include Attention Sink!
    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][HD];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    *reinterpret_cast<float4*>(&sm_o[warp][d4]) = acc;
    __syncthreads();

    if (warp == 0) {
        float sink_logit = sink_in[(size_t)b * NUM_HEADS + h];
        float gm = sink_logit;
        #pragma unroll
        for (int w = 0; w < 4; ++w) gm = fmaxf(gm, sm_m[w]);

        float gl = expf(sink_logit - gm); // sink absorbs probability mass with 0 value!
        float4 go = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - gm);
                gl += sm_l[w] * sc;
                float4 wo = *reinterpret_cast<const float4*>(&sm_o[w][d4]);
                go.x = fmaf(wo.x, sc, go.x);
                go.y = fmaf(wo.y, sc, go.y);
                go.z = fmaf(wo.z, sc, go.z);
                go.w = fmaf(wo.w, sc, go.w);
            }
        }
        float inv_l = 1.0f / gl;
        const float* gh = gate_in + ((size_t)b * NUM_HEADS + h) * HD;
        float4 gv = *reinterpret_cast<const float4*>(gh + d4);
        float4 res = make_float4(
            go.x * inv_l / (1.0f + expf(-gv.x)),
            go.y * inv_l / (1.0f + expf(-gv.y)),
            go.z * inv_l / (1.0f + expf(-gv.z)),
            go.w * inv_l / (1.0f + expf(-gv.w)));
        __half* oh = out_h + ((size_t)b * NUM_HEADS + h) * HD + d4;
        *reinterpret_cast<__half2*>(oh) = __floats2half2_rn(res.x, res.y);
        *reinterpret_cast<__half2*>(oh + 2) = __floats2half2_rn(res.z, res.w);
    }
}

// GQA=3 KV-Grouped Global Split-K Stage 1: grid = (SPLIT_K=64, NUM_KV_HEADS=8, B) -> 3x less KV HBM at 64K-512K!
__global__ void __launch_bounds__(128)
attn_global_splitk_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ rel_bias,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const void* __restrict__ k_scale,
    const void* __restrict__ v_scale,
    int kv_fmt,
    float* __restrict__ split_buf, // [B, NUM_HEADS, SPLIT_K, HD + 4]
    const int32_t* __restrict__ d_pos) {
    int sp = blockIdx.x;
    int kvh = blockIdx.y; // 0..7
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int d4 = lane * 4;

    pdl_wait();

    int qpos = *d_pos + b;
    int seq_len = qpos + 1;
    int chunk = (seq_len + SPLIT_K - 1) / SPLIT_K;
    int t0 = sp * chunk;
    int t1 = min(seq_len, t0 + chunk);

    if (t0 >= t1) {
        if (tid < GQA) {
            int h = kvh * GQA + tid;
            float* out_sp = split_buf + (((size_t)b * NUM_HEADS + h) * SPLIT_K + sp) * (HD + 4);
            out_sp[HD] = -1e30f;
            out_sp[HD + 1] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    float4 qv[GQA];
    const float* rb[GQA];
    float m[GQA], l[GQA];
    float4 acc[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int h = kvh * GQA + g;
        qv[g] = *reinterpret_cast<const float4*>(q_in + ((size_t)b * NUM_HEADS + h) * HD + d4);
        rb[g] = rel_bias + ((size_t)b * NUM_HEADS + h) * REL_EXTENT;
        m[g] = -1e30f;
        l[g] = 0.0f;
        acc[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int t = t0 + warp; t < t1; t += 4) {
        float4 kv = load_kv_f4(k_cache, k_scale, kv_fmt, t, kvh, d4);
        float4 vv = load_kv_f4(v_cache, v_scale, kv_fmt, t, kvh, d4);
        int dist = qpos - t;
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float dot = fmaf(qv[g].x, kv.x, fmaf(qv[g].y, kv.y, fmaf(qv[g].z, kv.z, qv[g].w * kv.w)));
            float bias = (dist < REL_EXTENT) ? rb[g][dist] : 0.0f;
            float score = warp_sum(dot) * INV_SQRT_HD + bias;
            float mn = fmaxf(m[g], score);
            float al = expf(m[g] - mn);
            float p = expf(score - mn);
            acc[g].x = fmaf(acc[g].x, al, p * vv.x);
            acc[g].y = fmaf(acc[g].y, al, p * vv.y);
            acc[g].z = fmaf(acc[g].z, al, p * vv.z);
            acc[g].w = fmaf(acc[g].w, al, p * vv.w);
            l[g] = l[g] * al + p;
            m[g] = mn;
        }
    }

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][HD];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (lane == 0) { sm_m[warp] = m[g]; sm_l[warp] = l[g]; }
        *reinterpret_cast<float4*>(&sm_o[warp][d4]) = acc[g];
        __syncthreads();
        if (warp == 0) {
            float gm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float gl = 0.0f;
            float4 go = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sm_l[w] > 0.0f) {
                    float sc = expf(sm_m[w] - gm);
                    gl += sm_l[w] * sc;
                    float4 wo = *reinterpret_cast<const float4*>(&sm_o[w][d4]);
                    go.x = fmaf(wo.x, sc, go.x);
                    go.y = fmaf(wo.y, sc, go.y);
                    go.z = fmaf(wo.z, sc, go.z);
                    go.w = fmaf(wo.w, sc, go.w);
                }
            }
            int h = kvh * GQA + g;
            float* out_sp = split_buf + (((size_t)b * NUM_HEADS + h) * SPLIT_K + sp) * (HD + 4);
            *reinterpret_cast<float4*>(out_sp + d4) = go;
            if (lane == 0) { out_sp[HD] = gm; out_sp[HD + 1] = gl; }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// Global Split-K Stage 2 Reduce + Attention Sink + Fused Gated Output -> FP16
__global__ void __launch_bounds__(128)
attn_global_reduce_kernel(
    const float* __restrict__ split_buf,
    const float* __restrict__ gate_in,
    const float* __restrict__ sink_in,
    __half* __restrict__ out_h) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127

    pdl_wait();

    const float* base = split_buf + ((size_t)b * NUM_HEADS + h) * SPLIT_K * (HD + 4);
    __shared__ float sm_m[SPLIT_K], sm_l[SPLIT_K], s_gl;

    if (tid < SPLIT_K) {
        sm_m[tid] = base[tid * (HD + 4) + HD];
        sm_l[tid] = base[tid * (HD + 4) + HD + 1];
    }
    __syncthreads();

    if (tid == 0) {
        float sink_logit = sink_in[(size_t)b * NUM_HEADS + h];
        float gm = sink_logit;
        for (int s = 0; s < SPLIT_K; ++s) gm = fmaxf(gm, sm_m[s]);
        float gl = expf(sink_logit - gm);
        for (int s = 0; s < SPLIT_K; ++s) {
            if (sm_l[s] > 0.0f) {
                float sc = expf(sm_m[s] - gm);
                gl += sm_l[s] * sc;
                sm_m[s] = sc; // store rescale factor in sm_m!
            } else {
                sm_m[s] = 0.0f;
            }
        }
        s_gl = 1.0f / gl;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int s = 0; s < SPLIT_K; ++s) {
        float sc = sm_m[s];
        if (sc > 0.0f) acc = fmaf(base[s * (HD + 4) + tid], sc, acc);
    }
    float g = gate_in[((size_t)b * NUM_HEADS + h) * HD + tid];
    float out_v = (acc * s_gl) / (1.0f + expf(-g));
    out_h[((size_t)b * NUM_HEADS + h) * HD + tid] = __float2half(out_v);
    pdl_trigger();
}

// GQA=3 x Q-Tile=8 Tiled Flash Prefill Attention (both SWA and Global):
// Grid = (NUM_KV_HEADS=8, ceil(B/8)), Block = 256 (8 warps = 1 query token/warp, each warp holds all 3 GQA Q-heads!)
// Cooperatively loads KV_TILE=8 KV pairs into __shared__ once -> 24x LESS HBM KV traffic vs scalar 1-query kernel!
template <bool IS_SWA>
__global__ void __launch_bounds__(256)
attn_prefill_tiled_kernel(
    const float* __restrict__ q_in,       // [B, 24, 128]
    const float* __restrict__ gate_in,    // [B, 24, 128]
    const float* __restrict__ rel_bias,   // [B, 24, 1024]
    const float* __restrict__ sink_in,    // [B, 24]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const void* __restrict__ k_scale,
    const void* __restrict__ v_scale,
    int kv_fmt,
    __half* __restrict__ out_h,           // [B, 3072]
    const int32_t* __restrict__ d_pos,
    int B) {
    int kvh = blockIdx.x;  // 0..7
    int b0  = blockIdx.y * 8;
    int tid = threadIdx.x; // 0..255
    int warp = tid >> 5;   // 0..7 -> query offset within tile
    int lane = tid & 31;   // 0..31 -> d4 = lane * 4
    int d4 = lane * 4;

    int b = b0 + warp;
    bool valid_q = (b < B);
    int base_pos = *d_pos;
    int qpos = base_pos + b;
    int start_t = (IS_SWA && qpos >= SWA_WIN) ? (qpos - SWA_WIN + 1) : 0;
    int end_t = qpos + 1;

    int min_qpos = base_pos + b0;
    int max_qpos = base_pos + min(B - 1, b0 + 7);
    int tile_start_t = (IS_SWA && min_qpos >= SWA_WIN) ? (min_qpos - SWA_WIN + 1) : 0;
    int tile_end_t = max_qpos + 1;

    float4 qv[GQA];
    const float* rb[GQA];
    float m[GQA], l[GQA];
    float4 acc[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int h = kvh * GQA + g;
        if (valid_q) {
            qv[g] = *reinterpret_cast<const float4*>(q_in + ((size_t)b * NUM_HEADS + h) * HD + d4);
            rb[g] = rel_bias + ((size_t)b * NUM_HEADS + h) * REL_EXTENT;
        } else {
            qv[g] = make_float4(0.f, 0.f, 0.f, 0.f);
            rb[g] = nullptr;
        }
        m[g] = -1e30f;
        l[g] = 0.0f;
        acc[g] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    __shared__ float4 sm_k[8][32]; // 8 KV tokens x 128 floats (4 KB)
    __shared__ float4 sm_v[8][32]; // 8 KV tokens x 128 floats (4 KB)

    for (int t0 = tile_start_t; t0 < tile_end_t; t0 += 8) {
        int t_load = t0 + warp;
        if (t_load < tile_end_t) {
            int slot = IS_SWA ? (t_load & (SWA_RING_CAP - 1)) : t_load;
            sm_k[warp][lane] = load_kv_f4(k_cache, k_scale, kv_fmt, slot, kvh, d4);
            sm_v[warp][lane] = load_kv_f4(v_cache, v_scale, kv_fmt, slot, kvh, d4);
        }
        __syncthreads();

        if (valid_q) {
            int n_kv = min(8, tile_end_t - t0);
            for (int j = 0; j < n_kv; ++j) {
                int t = t0 + j;
                if (t < start_t || t >= end_t) continue;
                float4 kv = sm_k[j][lane];
                float4 vv = sm_v[j][lane];
                int dist = qpos - t;
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    float dot = fmaf(qv[g].x, kv.x, fmaf(qv[g].y, kv.y, fmaf(qv[g].z, kv.z, qv[g].w * kv.w)));
                    float bias = (IS_SWA || dist < REL_EXTENT) ? rb[g][dist] : 0.0f;
                    float score = warp_sum(dot) * INV_SQRT_HD + bias;
                    float mn = fmaxf(m[g], score);
                    float al = expf(m[g] - mn);
                    float p = expf(score - mn);
                    acc[g].x = fmaf(acc[g].x, al, p * vv.x);
                    acc[g].y = fmaf(acc[g].y, al, p * vv.y);
                    acc[g].z = fmaf(acc[g].z, al, p * vv.z);
                    acc[g].w = fmaf(acc[g].w, al, p * vv.w);
                    l[g] = l[g] * al + p;
                    m[g] = mn;
                }
            }
        }
        __syncthreads();
    }

    if (!valid_q) return;
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int h = kvh * GQA + g;
        float sink_logit = sink_in[(size_t)b * NUM_HEADS + h];
        float gm = fmaxf(sink_logit, m[g]);
        float sc_o = (l[g] > 0.0f) ? expf(m[g] - gm) : 0.0f;
        float gl = expf(sink_logit - gm) + l[g] * sc_o;
        float inv_l = sc_o / gl;
        const float* gh = gate_in + ((size_t)b * NUM_HEADS + h) * HD;
        float4 gv = *reinterpret_cast<const float4*>(gh + d4);
        float4 res = make_float4(
            acc[g].x * inv_l / (1.0f + expf(-gv.x)),
            acc[g].y * inv_l / (1.0f + expf(-gv.y)),
            acc[g].z * inv_l / (1.0f + expf(-gv.z)),
            acc[g].w * inv_l / (1.0f + expf(-gv.w)));
        __half* oh = out_h + ((size_t)b * NUM_HEADS + h) * HD + d4;
        *reinterpret_cast<__half2*>(oh) = __floats2half2_rn(res.x, res.y);
        *reinterpret_cast<__half2*>(oh + 2) = __floats2half2_rn(res.z, res.w);
    }
}

// Prefill Attention (both SWA and Global): grid = (NUM_HEADS, B), 128 threads
__global__ void __launch_bounds__(128)
attn_prefill_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const float* __restrict__ rel_bias,
    const float* __restrict__ sink_in,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const void* __restrict__ k_scale,
    const void* __restrict__ v_scale,
    int kv_fmt,
    int is_swa,
    __half* __restrict__ out_h,
    const int32_t* __restrict__ d_pos) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int kvh = h / GQA;
    int d4 = lane * 4;

    int qpos = *d_pos + b;
    int start_t = (is_swa && qpos >= SWA_WIN) ? (qpos - SWA_WIN + 1) : 0;
    int end_t = qpos + 1;

    const float* qh = q_in + ((size_t)b * NUM_HEADS + h) * HD;
    float4 qv = *reinterpret_cast<const float4*>(qh + d4);
    const float* rb = rel_bias + ((size_t)b * NUM_HEADS + h) * REL_EXTENT;

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int t = start_t + warp; t < end_t; t += 4) {
        int slot = is_swa ? (t & (SWA_RING_CAP - 1)) : t;
        float4 kv = load_kv_f4(k_cache, k_scale, kv_fmt, slot, kvh, d4);
        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        dot = warp_sum(dot);
        int dist = qpos - t;
        float bias = (dist < REL_EXTENT) ? rb[dist] : 0.0f;
        float score = dot * INV_SQRT_HD + bias;
        float4 vv = load_kv_f4(v_cache, v_scale, kv_fmt, slot, kvh, d4);

        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        acc.x = fmaf(acc.x, alpha, p * vv.x);
        acc.y = fmaf(acc.y, alpha, p * vv.y);
        acc.z = fmaf(acc.z, alpha, p * vv.z);
        acc.w = fmaf(acc.w, alpha, p * vv.w);
        l = l * alpha + p;
        m = m_new;
    }

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][HD];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    *reinterpret_cast<float4*>(&sm_o[warp][d4]) = acc;
    __syncthreads();

    if (warp == 0) {
        float sink_logit = sink_in[(size_t)b * NUM_HEADS + h];
        float gm = sink_logit;
        #pragma unroll
        for (int w = 0; w < 4; ++w) gm = fmaxf(gm, sm_m[w]);

        float gl = expf(sink_logit - gm);
        float4 go = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - gm);
                gl += sm_l[w] * sc;
                float4 wo = *reinterpret_cast<const float4*>(&sm_o[w][d4]);
                go.x = fmaf(wo.x, sc, go.x);
                go.y = fmaf(wo.y, sc, go.y);
                go.z = fmaf(wo.z, sc, go.z);
                go.w = fmaf(wo.w, sc, go.w);
            }
        }
        float inv_l = 1.0f / gl;
        const float* gh = gate_in + ((size_t)b * NUM_HEADS + h) * HD;
        float4 gv = *reinterpret_cast<const float4*>(gh + d4);
        float4 res = make_float4(
            go.x * inv_l / (1.0f + expf(-gv.x)),
            go.y * inv_l / (1.0f + expf(-gv.y)),
            go.z * inv_l / (1.0f + expf(-gv.z)),
            go.w * inv_l / (1.0f + expf(-gv.w)));
        __half* oh = out_h + ((size_t)b * NUM_HEADS + h) * HD + d4;
        *reinterpret_cast<__half2*>(oh) = __floats2half2_rn(res.x, res.y);
        *reinterpret_cast<__half2*>(oh + 2) = __floats2half2_rn(res.z, res.w);
    }
}

// ============================================================================
// 8. Multi-SM Batch-Shared PDL 128-Expert Top-8 Router
//    Stage 1: 128 CTAs x 96 threads (3-warp Split-K, 288/96 = 3 exact iters!) + batch-shared gate_w!
//    Stage 2: 1-barrier 4-warp local-top-8 -> warp-0 merge (down from 16 barriers -> 1!)
// ============================================================================
template <int B_CONST>
__global__ void __launch_bounds__(96)
moe_router_proj_batched_kernel(
    const __half* __restrict__ x_h,           // [B_CONST, 2304]
    const __nv_bfloat16* __restrict__ gate_w, // [128, 2304]
    float* __restrict__ router_logits) {      // [B_CONST, 128]
    int e = blockIdx.x;    // 0..127 across 128 SMs!
    int tid = threadIdx.x; // 0..95
    int lane = tid & 31;
    int warp = tid >> 5;   // 0..2

    pdl_wait();

    const uint4* wr = reinterpret_cast<const uint4*>(gate_w + (size_t)e * H);
    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    #pragma unroll
    for (int blk = tid; blk < (H >> 3); blk += 96) {
        uint4 w8 = ld_stream_u4(wr + blk);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
        float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
        int koff = blk << 3;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            uint4 x8 = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * H + koff));
            const __half2* xb2 = reinterpret_cast<const __half2*>(&x8);
            float2 x0 = __half22float2(xb2[0]), x1 = __half22float2(xb2[1]);
            float2 x2 = __half22float2(xb2[2]), x3 = __half22float2(xb2[3]);
            acc[b] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y,
                     fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                     fmaf(w2.x, x2.x, fmaf(w2.y, x2.y,
                     fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[b]))))))));
        }
    }

    __shared__ float sm[3][B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]);
        if (lane == 0) sm[warp][b] = s;
    }
    __syncthreads();
    if (tid < B_CONST) {
        router_logits[(size_t)tid * NUM_EXPERTS + e] = sm[0][tid] + sm[1][tid] + sm[2][tid];
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(128)
moe_router_proj_kernel(
    const __half* __restrict__ x_h,           // [B, 2304]
    const __nv_bfloat16* __restrict__ gate_w, // [128, 2304]
    float* __restrict__ router_logits) {      // [B, 128]
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 4 + warp; // 0..127 across 32 blocks!
    int b = blockIdx.y;
    if (e >= NUM_EXPERTS) return;

    const __half* xb = x_h + (size_t)b * H;
    const uint4* wr = reinterpret_cast<const uint4*>(gate_w + (size_t)e * H);
    float acc = 0.0f;
    for (int blk = lane; blk < (H >> 3); blk += 32) {
        uint4 w8 = ld_stream_u4(wr + blk);
        uint4 x8 = __ldg(reinterpret_cast<const uint4*>(xb + (blk << 3)));
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        const __half2* xb2 = reinterpret_cast<const __half2*>(&x8);
        float2 w0 = __bfloat1622float2(wb[0]), x0 = __half22float2(xb2[0]);
        float2 w1 = __bfloat1622float2(wb[1]), x1 = __half22float2(xb2[1]);
        float2 w2 = __bfloat1622float2(wb[2]), x2 = __half22float2(xb2[2]);
        float2 w3 = __bfloat1622float2(wb[3]), x3 = __half22float2(xb2[3]);
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y,
              fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
              fmaf(w2.x, x2.x, fmaf(w2.y, x2.y,
              fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc))))))));
    }
    float logit = warp_sum(acc);
    if (lane == 0) router_logits[(size_t)b * NUM_EXPERTS + e] = logit;
}

__global__ void __launch_bounds__(128)
moe_router_topk_kernel(
    const float* __restrict__ router_logits, // [B, 128]
    const float* __restrict__ gate_bias,     // [128]
    int32_t* __restrict__ topk_ids,          // [B, 8]
    float* __restrict__ topk_weights) {      // [B, 8]
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    int lane = tid & 31;
    int warp = tid >> 5;

    pdl_wait();

    float logit = router_logits[(size_t)b * NUM_EXPERTS + tid];
    float sc = 1.0f / (1.0f + __expf(-logit));
    float biased = sc + __ldg(gate_bias + tid);

    __shared__ float s_cand_b[32];
    __shared__ float s_cand_sc[32];
    __shared__ int32_t s_cand_e[32];

    // Each warp picks its local top-8 among its 32 experts with ZERO __syncthreads()!
    float my_b = biased;
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        float v = my_b;
        int idx = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (tid == idx) {
            s_cand_b[warp * TOP_K + k] = v;
            s_cand_sc[warp * TOP_K + k] = sc;
            s_cand_e[warp * TOP_K + k] = idx;
            my_b = -1e30f;
        }
    }
    __syncthreads();

    // Warp 0 merges 32 candidates (4 warps x 8) into final exact top-8 with ZERO barriers!
    if (warp == 0) {
        float cb = s_cand_b[lane];
        float csc = s_cand_sc[lane];
        int ce = s_cand_e[lane];
        int sel_e[TOP_K];
        float sel_sc[TOP_K];
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            float v = cb;
            int idx = ce;
            int clane = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                int oi = __shfl_xor_sync(0xffffffffu, idx, off);
                int ol = __shfl_xor_sync(0xffffffffu, clane, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; clane = ol; }
            }
            float w_sc = __shfl_sync(0xffffffffu, csc, clane);
            sel_e[k] = idx;
            sel_sc[k] = w_sc;
            if (lane == clane) cb = -1e30f;
        }
        if (lane == 0) {
            float wsum = 0.0f;
            #pragma unroll
            for (int k = 0; k < TOP_K; ++k) wsum += sel_sc[k];
            float inv = ROUTE_SCALE / (wsum + 1e-20f);
            #pragma unroll
            for (int k = 0; k < TOP_K; ++k) {
                topk_ids[b * TOP_K + k] = sel_e[k];
                topk_weights[b * TOP_K + k] = sel_sc[k] * inv;
            }
        }
    }
    pdl_trigger();
}

// ============================================================================
// 9. Zero-Tail-Waste NVFP4 MoE Kernels (L0..19):
//    - w13: 8 threads/row (16 rows/CTA, 72/8 = 9 EXACT iters, 128B coalesced, 0% tail waste!)
//    - w2_sum: All-8-Experts-Parallel-In-1-Warp (4 threads/expert, 36/4 = 9 EXACT iters, 0 atomics!)
// ============================================================================
__global__ void __launch_bounds__(128)
moe_nvfp4_w13_kernel(
    const uint8_t* __restrict__ w13_data,   // [128, 2304, 1152]
    const uint8_t* __restrict__ w13_scales, // [128, 2304, 144]
    const float* __restrict__ w13_factors,  // [128] = amax / denom
    const __half* __restrict__ x_h,         // [B, 2304]
    const int32_t* __restrict__ topk_ids,   // [B, 8]
    __half* __restrict__ inter_h) {         // [B, 8, 1152]
    int qw = threadIdx.x >> 3;  // 0..15 (16 rows/CTA)
    int lane = threadIdx.x & 7; // 0..7  (72/8 = 9 EXACT iters!)
    int j = blockIdx.x * 16 + qw; // 0..1151
    int pair = blockIdx.y;        // 0..B*8-1
    if (j >= INTER) return;

    pdl_wait();

    int b = pair / TOP_K;
    int e = topk_ids[pair];
    const __half* xb = x_h + (size_t)b * H;

    constexpr size_t EXP_DATA_STRIDE = (size_t)(2 * INTER) * (H >> 1);
    constexpr size_t EXP_SCALE_STRIDE = (size_t)(2 * INTER) * (H >> 4);
    int row_g = 2 * j;
    int row_u = 2 * j + 1;

    const uint4* g_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row_g * (H >> 1));
    const uint16_t* gs_row = reinterpret_cast<const uint16_t*>(w13_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row_g * (H >> 4));
    const uint4* u_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row_u * (H >> 1));
    const uint16_t* us_row = reinterpret_cast<const uint16_t*>(w13_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row_u * (H >> 4));

    float acc_g = 0.0f, acc_u = 0.0f;
    constexpr int N_PAIRS = H >> 5; // 72 = 9 * 8 exact!
    #pragma unroll
    for (int pair32 = lane; pair32 < N_PAIRS; pair32 += 8) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xb + (pair32 << 5));
        uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
        uint4 xv2 = __ldg(x4 + 2), xv3 = __ldg(x4 + 3);
        const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
        const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
        const __half2* xb2 = reinterpret_cast<const __half2*>(&xv2);
        const __half2* xb3 = reinterpret_cast<const __half2*>(&xv3);

        uint4 gw16 = ld_stream_u4(g_row + pair32);
        float2 gsc = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(gs_row + pair32)));
        __half2 h0, h1, h2, h3;
        cvt_e2m1x8_to_half2x4(gw16.x, h0, h1, h2, h3);
        __half2 p0 = __hmul2(h0, xb0[0]), p1 = __hmul2(h1, xb0[1]);
        p0 = __hfma2(h2, xb0[2], p0); p1 = __hfma2(h3, xb0[3], p1);
        cvt_e2m1x8_to_half2x4(gw16.y, h0, h1, h2, h3);
        p0 = __hfma2(h0, xb1[0], p0); p1 = __hfma2(h1, xb1[1], p1);
        p0 = __hfma2(h2, xb1[2], p0); p1 = __hfma2(h3, xb1[3], p1);
        float2 pf = __half22float2(__hadd2(p0, p1));
        acc_g = fmaf(pf.x + pf.y, gsc.x, acc_g);

        cvt_e2m1x8_to_half2x4(gw16.z, h0, h1, h2, h3);
        p0 = __hmul2(h0, xb2[0]); p1 = __hmul2(h1, xb2[1]);
        p0 = __hfma2(h2, xb2[2], p0); p1 = __hfma2(h3, xb2[3], p1);
        cvt_e2m1x8_to_half2x4(gw16.w, h0, h1, h2, h3);
        p0 = __hfma2(h0, xb3[0], p0); p1 = __hfma2(h1, xb3[1], p1);
        p0 = __hfma2(h2, xb3[2], p0); p1 = __hfma2(h3, xb3[3], p1);
        pf = __half22float2(__hadd2(p0, p1));
        acc_g = fmaf(pf.x + pf.y, gsc.y, acc_g);

        uint4 uw16 = ld_stream_u4(u_row + pair32);
        float2 usc = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(us_row + pair32)));
        cvt_e2m1x8_to_half2x4(uw16.x, h0, h1, h2, h3);
        __half2 q0 = __hmul2(h0, xb0[0]), q1 = __hmul2(h1, xb0[1]);
        q0 = __hfma2(h2, xb0[2], q0); q1 = __hfma2(h3, xb0[3], q1);
        cvt_e2m1x8_to_half2x4(uw16.y, h0, h1, h2, h3);
        q0 = __hfma2(h0, xb1[0], q0); q1 = __hfma2(h1, xb1[1], q1);
        q0 = __hfma2(h2, xb1[2], q0); q1 = __hfma2(h3, xb1[3], q1);
        float2 qf = __half22float2(__hadd2(q0, q1));
        acc_u = fmaf(qf.x + qf.y, usc.x, acc_u);

        cvt_e2m1x8_to_half2x4(uw16.z, h0, h1, h2, h3);
        q0 = __hmul2(h0, xb2[0]); q1 = __hmul2(h1, xb2[1]);
        q0 = __hfma2(h2, xb2[2], q0); q1 = __hfma2(h3, xb2[3], q1);
        cvt_e2m1x8_to_half2x4(uw16.w, h0, h1, h2, h3);
        q0 = __hfma2(h0, xb3[0], q0); q1 = __hfma2(h1, xb3[1], q1);
        q0 = __hfma2(h2, xb3[2], q0); q1 = __hfma2(h3, xb3[3], q1);
        qf = __half22float2(__hadd2(q0, q1));
        acc_u = fmaf(qf.x + qf.y, usc.y, acc_u);
    }

    float fac = __ldg(w13_factors + e);
    float g = quarter_warp_sum(acc_g) * fac;
    float u = quarter_warp_sum(acc_u) * fac;
    if (lane == 0) {
        float act = softcap(g, GATE_SOFTCAP) * (1.0f / (1.0f + __expf(-g))) * softcap(u, UP_SOFTCAP);
        inter_h[(size_t)pair * INTER + j] = __float2half(act);
    }
    pdl_trigger();
}

// All-8-Experts-Parallel-In-1-Warp NVFP4 Down Projection + Deterministic Weighted Sum!
// 4 lanes per expert x 8 experts = 32 lanes (1 warp/row, 4 rows/CTA, 36/4 = 9 EXACT iters, 0% tail waste!)
// CACHE_L2=false (B=1): ld.global.cs streaming; CACHE_L2=true (B=2..8): grid=(B, H/4) + __ldg for 96MB L2 expert reuse!
template <bool CACHE_L2>
__global__ void __launch_bounds__(128)
moe_nvfp4_w2_sum_kernel(
    const uint8_t* __restrict__ w2_data,   // [128, 2304, 576]
    const uint8_t* __restrict__ w2_scales, // [128, 2304, 72]
    const float* __restrict__ w2_factors,  // [128]
    const __half* __restrict__ inter_h,    // [B, 8, 1152]
    const int32_t* __restrict__ topk_ids,  // [B, 8]
    const float* __restrict__ topk_weights,// [B, 8]
    float* __restrict__ y_out) {           // [B, 2304]
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (CACHE_L2 ? blockIdx.y : blockIdx.x) * 4 + warp; // 0..2303
    int b   = CACHE_L2 ? blockIdx.x : blockIdx.y;
    if (row >= H) return;

    pdl_wait();

    int k = lane >> 2; // 0..7 (all 8 experts in parallel!)
    int t = lane & 3;  // 0..3 (4 lanes x 16B = 64B coalesced, 36/4 = 9 exact iters!)
    int pair = b * TOP_K + k;
    int e = topk_ids[pair];
    float rw = topk_weights[pair] * __ldg(w2_factors + e);

    constexpr size_t EXP_DATA_STRIDE = (size_t)H * (INTER >> 1);
    constexpr size_t EXP_SCALE_STRIDE = (size_t)H * (INTER >> 4);
    constexpr int N_PAIRS = INTER >> 5; // 36 = 9 * 4 exact!

    const __half* ih = inter_h + (size_t)pair * INTER;
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row * (INTER >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(w2_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row * (INTER >> 4));

    float acc = 0.0f;
    #pragma unroll
    for (int pair32 = t; pair32 < N_PAIRS; pair32 += 4) {
        uint4 w16 = CACHE_L2 ? __ldg(w_row + pair32) : ld_stream_u4(w_row + pair32);
        uint16_t s16 = CACHE_L2 ? __ldg(s_row + pair32) : ld_scale_u16(s_row + pair32);
        float2 sc = __half22float2(cvt_e4m3x2_to_half2(s16));
        const uint4* x4 = reinterpret_cast<const uint4*>(ih + (pair32 << 5));
        uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
        const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
        const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
        __half2 h0, h1, h2, h3;
        cvt_e2m1x8_to_half2x4(w16.x, h0, h1, h2, h3);
        __half2 p0 = __hmul2(h0, xb0[0]), p1 = __hmul2(h1, xb0[1]);
        p0 = __hfma2(h2, xb0[2], p0); p1 = __hfma2(h3, xb0[3], p1);
        cvt_e2m1x8_to_half2x4(w16.y, h0, h1, h2, h3);
        p0 = __hfma2(h0, xb1[0], p0); p1 = __hfma2(h1, xb1[1], p1);
        p0 = __hfma2(h2, xb1[2], p0); p1 = __hfma2(h3, xb1[3], p1);
        float2 pf = __half22float2(__hadd2(p0, p1));
        acc = fmaf(pf.x + pf.y, sc.x, acc);

        xv0 = __ldg(x4 + 2); xv1 = __ldg(x4 + 3);
        xb0 = reinterpret_cast<const __half2*>(&xv0);
        xb1 = reinterpret_cast<const __half2*>(&xv1);
        cvt_e2m1x8_to_half2x4(w16.z, h0, h1, h2, h3);
        p0 = __hmul2(h0, xb0[0]); p1 = __hmul2(h1, xb0[1]);
        p0 = __hfma2(h2, xb0[2], p0); p1 = __hfma2(h3, xb0[3], p1);
        cvt_e2m1x8_to_half2x4(w16.w, h0, h1, h2, h3);
        p0 = __hfma2(h0, xb1[0], p0); p1 = __hfma2(h1, xb1[1], p1);
        p0 = __hfma2(h2, xb1[2], p0); p1 = __hfma2(h3, xb1[3], p1);
        pf = __half22float2(__hadd2(p0, p1));
        acc = fmaf(pf.x + pf.y, sc.y, acc);
    }

    // Reduce 4 lanes per expert -> scale by rw -> deterministic warp-reduce across all 8 experts!
    float ev = sub4_sum(acc) * rw;
    ev += __shfl_xor_sync(0xffffffffu, ev, 16);
    ev += __shfl_xor_sync(0xffffffffu, ev, 8);
    ev += __shfl_xor_sync(0xffffffffu, ev, 4);
    if (lane == 0) y_out[(size_t)b * H + row] = ev;
    pdl_trigger();
}

// ============================================================================
// 10. Zero-Tail-Waste MXFP8 MoE Kernels (L20..23): E4M3FN + UE8M0 block-32 scale
// ============================================================================
__device__ __forceinline__ float dot_e4m3x8_f32(uint4 w16, const uint4* x4) {
    uint4 x0 = __ldg(x4), x1 = __ldg(x4 + 1);
    const __half2* xb0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* xb1 = reinterpret_cast<const __half2*>(&x1);
    __half2 p0 = __hmul2(cvt_e4m3x2_to_half2((uint16_t)(w16.x & 0xFFFFu)), xb0[0]);
    __half2 p1 = __hmul2(cvt_e4m3x2_to_half2((uint16_t)(w16.x >> 16)), xb0[1]);
    p0 = __hfma2(cvt_e4m3x2_to_half2((uint16_t)(w16.y & 0xFFFFu)), xb0[2], p0);
    p1 = __hfma2(cvt_e4m3x2_to_half2((uint16_t)(w16.y >> 16)), xb0[3], p1);
    p0 = __hfma2(cvt_e4m3x2_to_half2((uint16_t)(w16.z & 0xFFFFu)), xb1[0], p0);
    p1 = __hfma2(cvt_e4m3x2_to_half2((uint16_t)(w16.z >> 16)), xb1[1], p1);
    p0 = __hfma2(cvt_e4m3x2_to_half2((uint16_t)(w16.w & 0xFFFFu)), xb1[2], p0);
    p1 = __hfma2(cvt_e4m3x2_to_half2((uint16_t)(w16.w >> 16)), xb1[3], p1);
    float2 pf = __half22float2(__hadd2(p0, p1));
    return pf.x + pf.y;
}

__device__ __forceinline__ float dot_mxfp8_block32(
    const uint4* w_blk, uint8_t ue8m0_s, const uint4* x_blk) {
    uint4 w0 = ld_stream_u4(w_blk);
    uint4 w1 = ld_stream_u4(w_blk + 1);
    float sc = ue8m0_to_float(ue8m0_s);
    return (dot_e4m3x8_f32(w0, x_blk) + dot_e4m3x8_f32(w1, x_blk + 2)) * sc;
}

__global__ void __launch_bounds__(128)
moe_mxfp8_w13_kernel(
    const uint8_t* __restrict__ w13_data,   // [128, 2304, 2304]
    const uint8_t* __restrict__ w13_scales, // [128, 2304, 72]
    const __half* __restrict__ x_h,         // [B, 2304]
    const int32_t* __restrict__ topk_ids,   // [B, 8]
    __half* __restrict__ inter_h) {         // [B, 8, 1152]
    int qw = threadIdx.x >> 3;  // 0..15 (16 rows/CTA)
    int lane = threadIdx.x & 7; // 0..7  (72/8 = 9 EXACT iters!)
    int j = blockIdx.x * 16 + qw;
    int pair = blockIdx.y;
    if (j >= INTER) return;

    pdl_wait();

    int b = pair / TOP_K;
    int e = topk_ids[pair];
    const __half* xb = x_h + (size_t)b * H;

    constexpr size_t EXP_DATA_STRIDE = (size_t)(2 * INTER) * H;
    constexpr size_t EXP_SCALE_STRIDE = (size_t)(2 * INTER) * (H >> 5);
    int row_g = 2 * j;
    int row_u = 2 * j + 1;

    const uint4* g_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row_g * H);
    const uint8_t* gs_row = w13_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row_g * (H >> 5);
    const uint4* u_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row_u * H);
    const uint8_t* us_row = w13_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row_u * (H >> 5);

    float acc_g = 0.0f, acc_u = 0.0f;
    constexpr int N_BLK = H >> 5; // 72 = 9 * 8 exact!
    #pragma unroll
    for (int blk = lane; blk < N_BLK; blk += 8) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xb + (blk << 5));
        acc_g += dot_mxfp8_block32(g_row + blk * 2, ld_scale_u8(gs_row + blk), x4);
        acc_u += dot_mxfp8_block32(u_row + blk * 2, ld_scale_u8(us_row + blk), x4);
    }

    float g = quarter_warp_sum(acc_g);
    float u = quarter_warp_sum(acc_u);
    if (lane == 0) {
        float act = softcap(g, GATE_SOFTCAP) * (1.0f / (1.0f + __expf(-g))) * softcap(u, UP_SOFTCAP);
        inter_h[(size_t)pair * INTER + j] = __float2half(act);
    }
    pdl_trigger();
}

template <bool CACHE_L2>
__global__ void __launch_bounds__(128)
moe_mxfp8_w2_sum_kernel(
    const uint8_t* __restrict__ w2_data,   // [128, 2304, 1152]
    const uint8_t* __restrict__ w2_scales, // [128, 2304, 36]
    const __half* __restrict__ inter_h,    // [B, 8, 1152]
    const int32_t* __restrict__ topk_ids,  // [B, 8]
    const float* __restrict__ topk_weights,// [B, 8]
    float* __restrict__ y_out) {           // [B, 2304]
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (CACHE_L2 ? blockIdx.y : blockIdx.x) * 4 + warp;
    int b   = CACHE_L2 ? blockIdx.x : blockIdx.y;
    if (row >= H) return;

    pdl_wait();

    int k = lane >> 2; // 0..7
    int t = lane & 3;  // 0..3 (36/4 = 9 EXACT iters!)
    int pair = b * TOP_K + k;
    int e = topk_ids[pair];
    float rw = topk_weights[pair];

    constexpr size_t EXP_DATA_STRIDE = (size_t)H * INTER;
    constexpr size_t EXP_SCALE_STRIDE = (size_t)H * (INTER >> 5);
    constexpr int N_BLK = INTER >> 5; // 36 = 9 * 4 exact!

    const __half* ih = inter_h + (size_t)pair * INTER;
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row * INTER);
    const uint8_t* s_row = w2_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row * (INTER >> 5);

    float acc = 0.0f;
    #pragma unroll
    for (int blk = t; blk < N_BLK; blk += 4) {
        const uint4* x4 = reinterpret_cast<const uint4*>(ih + (blk << 5));
        if constexpr (CACHE_L2) {
            uint4 w0 = __ldg(w_row + blk * 2);
            uint4 w1 = __ldg(w_row + blk * 2 + 1);
            float sc = ue8m0_to_float(__ldg(s_row + blk));
            acc = fmaf(dot_e4m3x8_f32(w0, x4) + dot_e4m3x8_f32(w1, x4 + 2), sc, acc);
        } else {
            acc += dot_mxfp8_block32(w_row + blk * 2, ld_scale_u8(s_row + blk), x4);
        }
    }
    float ev = sub4_sum(acc) * rw;
    ev += __shfl_xor_sync(0xffffffffu, ev, 16);
    ev += __shfl_xor_sync(0xffffffffu, ev, 8);
    ev += __shfl_xor_sync(0xffffffffu, ev, 4);
    if (lane == 0) y_out[(size_t)b * H + row] = ev;
    pdl_trigger();
}

// ============================================================================
// 10b. Compact Active-Expert GPU-Grouped MoE (B >= 2):
//      Builds compact active_experts list inside exp_offsets[129..257] so grid.y
//      launches ONLY min(B*8, 128) CTAs with ZERO empty-expert CTA overhead!
// ============================================================================
__global__ void __launch_bounds__(128)
moe_group_tokens_zero_y_kernel(
    const int32_t* __restrict__ topk_ids, // [B * 8]
    int total_pairs,
    int32_t* __restrict__ exp_offsets,    // [0..128]=offsets, [129]=num_active, [130..257]=active_experts
    int32_t* __restrict__ sorted_pairs,   // [B * 8]
    float* __restrict__ y_out,            // [B * H] (zeroed only when do_zero_y != 0)
    int total_y_elems,
    int do_zero_y) {
    pdl_wait();
    int tid = threadIdx.x; // 0..127 (one thread per expert!)
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ int32_t s_ids[64];
    __shared__ int32_t w_sum_cnt[4];
    __shared__ int32_t w_sum_act[4];

    if (do_zero_y) {
        float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        int y_vec4 = total_y_elems >> 2;
        float4* y4 = reinterpret_cast<float4*>(y_out);
        for (int i = tid; i < y_vec4; i += 128) y4[i] = z4;
    }

    int cnt = 0;
    if (total_pairs <= 64) {
        if (tid < total_pairs) s_ids[tid] = topk_ids[tid];
        __syncthreads();
        for (int i = 0; i < total_pairs; ++i) {
            if (s_ids[i] == tid) cnt++;
        }
    } else {
        for (int i = 0; i < total_pairs; ++i) {
            if (topk_ids[i] == tid) cnt++;
        }
    }

    // 4-warp parallel inclusive scan of cnt (for exp_offsets) and act=(cnt>0) (for compact active_experts!)
    int act = (cnt > 0) ? 1 : 0;
    int p_cnt = cnt;
    int p_act = act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xffffffffu, p_cnt, off);
        int va = __shfl_up_sync(0xffffffffu, p_act, off);
        if (lane >= off) { p_cnt += vc; p_act += va; }
    }
    if (lane == 31) {
        w_sum_cnt[warp] = p_cnt;
        w_sum_act[warp] = p_act;
    }
    __syncthreads();

    int w_base_cnt = 0;
    int w_base_act = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < warp) {
            w_base_cnt += w_sum_cnt[w];
            w_base_act += w_sum_act[w];
        }
    }
    int excl_cnt = w_base_cnt + p_cnt - cnt;
    int excl_act = w_base_act + p_act - act;

    exp_offsets[tid] = excl_cnt;
    if (act) exp_offsets[130 + excl_act] = tid;
    if (tid == 127) {
        exp_offsets[NUM_EXPERTS] = w_base_cnt + p_cnt;
        exp_offsets[129] = w_base_act + p_act;
    }

    int write_pos = excl_cnt;
    if (total_pairs <= 64) {
        for (int i = 0; i < total_pairs; ++i) {
            if (s_ids[i] == tid) sorted_pairs[write_pos++] = i;
        }
    } else {
        for (int i = 0; i < total_pairs; ++i) {
            if (topk_ids[i] == tid) sorted_pairs[write_pos++] = i;
        }
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(128)
moe_nvfp4_w13_grouped_kernel(
    const uint8_t* __restrict__ w13_data,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_factors,
    const __half* __restrict__ x_h,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    __half* __restrict__ inter_h) {
    pdl_wait();
    int slot = blockIdx.y;
    int num_active = exp_offsets[129];
    if (slot >= num_active) return;

    int qw = threadIdx.x >> 3;  // 0..15 (16 rows/CTA)
    int lane = threadIdx.x & 7; // 0..7  (72/8 = 9 EXACT iters!)
    int j = blockIdx.x * 16 + qw;
    if (j >= INTER) return;

    int e = exp_offsets[130 + slot];
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];

    constexpr size_t EXP_DATA_STRIDE = (size_t)(2 * INTER) * (H >> 1);
    constexpr size_t EXP_SCALE_STRIDE = (size_t)(2 * INTER) * (H >> 4);
    const uint4* g_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_DATA_STRIDE + (size_t)(2 * j) * (H >> 1));
    const uint16_t* gs_row = reinterpret_cast<const uint16_t*>(w13_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)(2 * j) * (H >> 4));
    const uint4* u_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_DATA_STRIDE + (size_t)(2 * j + 1) * (H >> 1));
    const uint16_t* us_row = reinterpret_cast<const uint16_t*>(w13_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)(2 * j + 1) * (H >> 4));
    float fac = __ldg(w13_factors + e);

    // Fast path for single-token expert (common at B=2..6, minimal register pressure -> max occupancy!)
    if (end - start == 1) {
        int pair = sorted_pairs[start];
        int tok = pair / TOP_K;
        const __half* xb = x_h + (size_t)tok * H;
        float acc_g = 0.0f, acc_u = 0.0f;
        #pragma unroll
        for (int pair32 = lane; pair32 < (H >> 5); pair32 += 8) {
            const uint4* x4 = reinterpret_cast<const uint4*>(xb + (pair32 << 5));
            uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
            uint4 xv2 = __ldg(x4 + 2), xv3 = __ldg(x4 + 3);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            const __half2* xb2 = reinterpret_cast<const __half2*>(&xv2);
            const __half2* xb3 = reinterpret_cast<const __half2*>(&xv3);

            uint4 gw16 = ld_stream_u4(g_row + pair32);
            float2 gsc = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(gs_row + pair32)));
            __half2 h0, h1, h2, h3;
            cvt_e2m1x8_to_half2x4(gw16.x, h0, h1, h2, h3);
            __half2 p0 = __hmul2(h0, xb0[0]), p1 = __hmul2(h1, xb0[1]);
            p0 = __hfma2(h2, xb0[2], p0); p1 = __hfma2(h3, xb0[3], p1);
            cvt_e2m1x8_to_half2x4(gw16.y, h0, h1, h2, h3);
            p0 = __hfma2(h0, xb1[0], p0); p1 = __hfma2(h1, xb1[1], p1);
            p0 = __hfma2(h2, xb1[2], p0); p1 = __hfma2(h3, xb1[3], p1);
            float2 pf = __half22float2(__hadd2(p0, p1));
            acc_g = fmaf(pf.x + pf.y, gsc.x, acc_g);

            cvt_e2m1x8_to_half2x4(gw16.z, h0, h1, h2, h3);
            p0 = __hmul2(h0, xb2[0]); p1 = __hmul2(h1, xb2[1]);
            p0 = __hfma2(h2, xb2[2], p0); p1 = __hfma2(h3, xb2[3], p1);
            cvt_e2m1x8_to_half2x4(gw16.w, h0, h1, h2, h3);
            p0 = __hfma2(h0, xb3[0], p0); p1 = __hfma2(h1, xb3[1], p1);
            p0 = __hfma2(h2, xb3[2], p0); p1 = __hfma2(h3, xb3[3], p1);
            pf = __half22float2(__hadd2(p0, p1));
            acc_g = fmaf(pf.x + pf.y, gsc.y, acc_g);

            uint4 uw16 = ld_stream_u4(u_row + pair32);
            float2 usc = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(us_row + pair32)));
            cvt_e2m1x8_to_half2x4(uw16.x, h0, h1, h2, h3);
            __half2 q0 = __hmul2(h0, xb0[0]), q1 = __hmul2(h1, xb0[1]);
            q0 = __hfma2(h2, xb0[2], q0); q1 = __hfma2(h3, xb0[3], q1);
            cvt_e2m1x8_to_half2x4(uw16.y, h0, h1, h2, h3);
            q0 = __hfma2(h0, xb1[0], q0); q1 = __hfma2(h1, xb1[1], q1);
            q0 = __hfma2(h2, xb1[2], q0); q1 = __hfma2(h3, xb1[3], q1);
            float2 qf = __half22float2(__hadd2(q0, q1));
            acc_u = fmaf(qf.x + qf.y, usc.x, acc_u);

            cvt_e2m1x8_to_half2x4(uw16.z, h0, h1, h2, h3);
            q0 = __hmul2(h0, xb2[0]); q1 = __hmul2(h1, xb2[1]);
            q0 = __hfma2(h2, xb2[2], q0); q1 = __hfma2(h3, xb2[3], q1);
            cvt_e2m1x8_to_half2x4(uw16.w, h0, h1, h2, h3);
            q0 = __hfma2(h0, xb3[0], q0); q1 = __hfma2(h1, xb3[1], q1);
            q0 = __hfma2(h2, xb3[2], q0); q1 = __hfma2(h3, xb3[3], q1);
            qf = __half22float2(__hadd2(q0, q1));
            acc_u = fmaf(qf.x + qf.y, usc.y, acc_u);
        }
        float g = quarter_warp_sum(acc_g) * fac;
        float u = quarter_warp_sum(acc_u) * fac;
        if (lane == 0) {
            float act = softcap(g, GATE_SOFTCAP) * (1.0f / (1.0f + __expf(-g))) * softcap(u, UP_SOFTCAP);
            inter_h[(size_t)pair * INTER + j] = __float2half(act);
        }
        pdl_trigger();
        return;
    }

    // Multi-token expert deduplicated path (TILE=8 -> 2x fewer HBM weight reloads during prefill!)
    constexpr int TILE = 8;
    for (int t0 = start; t0 < end; t0 += TILE) {
        int n = min(TILE, end - t0);
        int pairs[TILE];
        int toks[TILE];
        float ag[TILE], au[TILE];
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            pairs[t] = (t < n) ? sorted_pairs[t0 + t] : 0;
            toks[t] = pairs[t] / TOP_K;
            ag[t] = 0.0f;
            au[t] = 0.0f;
        }

        for (int pair32 = lane; pair32 < (H >> 5); pair32 += 8) {
            int koff = pair32 << 5;
            __half2 h0, h1, h2, h3;
            auto accum8 = [&](uint32_t w8, int k_sub, float sc, float* acc_arr) {
                cvt_e2m1x8_to_half2x4(w8, h0, h1, h2, h3);
                for (int t = 0; t < n; ++t) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)toks[t] * H + k_sub));
                    const __half2* xb = reinterpret_cast<const __half2*>(&xv);
                    __half2 p0 = __hmul2(h0, xb[0]), p1 = __hmul2(h1, xb[1]);
                    p0 = __hfma2(h2, xb[2], p0); p1 = __hfma2(h3, xb[3], p1);
                    float2 pf = __half22float2(__hadd2(p0, p1));
                    acc_arr[t] = fmaf(pf.x + pf.y, sc, acc_arr[t]);
                }
            };
            uint4 gw16 = ld_stream_u4(g_row + pair32);
            float2 gsc = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(gs_row + pair32)));
            accum8(gw16.x, koff + 0,  gsc.x, ag);
            accum8(gw16.y, koff + 8,  gsc.x, ag);
            accum8(gw16.z, koff + 16, gsc.y, ag);
            accum8(gw16.w, koff + 24, gsc.y, ag);

            uint4 uw16 = ld_stream_u4(u_row + pair32);
            float2 usc = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(us_row + pair32)));
            accum8(uw16.x, koff + 0,  usc.x, au);
            accum8(uw16.y, koff + 8,  usc.x, au);
            accum8(uw16.z, koff + 16, usc.y, au);
            accum8(uw16.w, koff + 24, usc.y, au);
        }

        for (int t = 0; t < n; ++t) {
            float g = quarter_warp_sum(ag[t]) * fac;
            float u = quarter_warp_sum(au[t]) * fac;
            if (lane == 0) {
                float act = softcap(g, GATE_SOFTCAP) * (1.0f / (1.0f + __expf(-g))) * softcap(u, UP_SOFTCAP);
                inter_h[(size_t)pairs[t] * INTER + j] = __float2half(act);
            }
        }
    }
    pdl_trigger();
}

// Zero-Tail-Waste 4-Thread/Row Expert-Deduplicated NVFP4 w2 (32 rows/CTA, 36/4 = 9 EXACT iters, PDL!)
__global__ void __launch_bounds__(128)
moe_nvfp4_w2_grouped_kernel(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_factors,
    const __half* __restrict__ inter_h,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    float* __restrict__ y_out) {
    pdl_wait();
    int slot = blockIdx.y;
    int num_active = exp_offsets[129];
    if (slot >= num_active) { pdl_trigger(); return; }

    int r_loc = threadIdx.x >> 2; // 0..31 (32 rows/CTA)
    int t_lane = threadIdx.x & 3; // 0..3  (36/4 = 9 EXACT iters, 64B coalesced, 0% tail waste!)
    int row = blockIdx.x * 32 + r_loc;
    if (row >= H) { pdl_trigger(); return; }

    int e = exp_offsets[130 + slot];
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];

    constexpr size_t EXP_DATA_STRIDE = (size_t)H * (INTER >> 1);
    constexpr size_t EXP_SCALE_STRIDE = (size_t)H * (INTER >> 4);
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row * (INTER >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(w2_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row * (INTER >> 4));
    float fac = __ldg(w2_factors + e);

    if (end - start == 1) {
        int pair = sorted_pairs[start];
        const __half* ih = inter_h + (size_t)pair * INTER;
        float acc = 0.0f;
        #pragma unroll
        for (int pair32 = t_lane; pair32 < (INTER >> 5); pair32 += 4) {
            uint4 w16 = ld_stream_u4(w_row + pair32);
            float2 sc = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(s_row + pair32)));
            const uint4* x4 = reinterpret_cast<const uint4*>(ih + (pair32 << 5));
            uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 h0, h1, h2, h3;
            cvt_e2m1x8_to_half2x4(w16.x, h0, h1, h2, h3);
            __half2 p0 = __hmul2(h0, xb0[0]), p1 = __hmul2(h1, xb0[1]);
            p0 = __hfma2(h2, xb0[2], p0); p1 = __hfma2(h3, xb0[3], p1);
            cvt_e2m1x8_to_half2x4(w16.y, h0, h1, h2, h3);
            p0 = __hfma2(h0, xb1[0], p0); p1 = __hfma2(h1, xb1[1], p1);
            p0 = __hfma2(h2, xb1[2], p0); p1 = __hfma2(h3, xb1[3], p1);
            float2 pf = __half22float2(__hadd2(p0, p1));
            acc = fmaf(pf.x + pf.y, sc.x, acc);

            xv0 = __ldg(x4 + 2); xv1 = __ldg(x4 + 3);
            xb0 = reinterpret_cast<const __half2*>(&xv0);
            xb1 = reinterpret_cast<const __half2*>(&xv1);
            cvt_e2m1x8_to_half2x4(w16.z, h0, h1, h2, h3);
            p0 = __hmul2(h0, xb0[0]); p1 = __hmul2(h1, xb0[1]);
            p0 = __hfma2(h2, xb0[2], p0); p1 = __hfma2(h3, xb0[3], p1);
            cvt_e2m1x8_to_half2x4(w16.w, h0, h1, h2, h3);
            p0 = __hfma2(h0, xb1[0], p0); p1 = __hfma2(h1, xb1[1], p1);
            p0 = __hfma2(h2, xb1[2], p0); p1 = __hfma2(h3, xb1[3], p1);
            pf = __half22float2(__hadd2(p0, p1));
            acc = fmaf(pf.x + pf.y, sc.y, acc);
        }
        float v = sub4_sum(acc) * fac * topk_weights[pair];
        if (t_lane == 0) {
            int tok = pair / TOP_K;
            atomicAdd(&y_out[(size_t)tok * H + row], v);
        }
        pdl_trigger();
        return;
    }

    constexpr int TILE = 8;
    for (int t0 = start; t0 < end; t0 += TILE) {
        int n = min(TILE, end - t0);
        int pairs[TILE];
        float acc[TILE];
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            pairs[t] = (t < n) ? sorted_pairs[t0 + t] : 0;
            acc[t] = 0.0f;
        }

        for (int pair32 = t_lane; pair32 < (INTER >> 5); pair32 += 4) {
            uint4 w16 = ld_stream_u4(w_row + pair32);
            float2 sc = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(s_row + pair32)));
            int koff = pair32 << 5;
            __half2 h0, h1, h2, h3;
            auto accum8 = [&](uint32_t w8, int k_sub, float s_val) {
                cvt_e2m1x8_to_half2x4(w8, h0, h1, h2, h3);
                for (int t = 0; t < n; ++t) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(inter_h + (size_t)pairs[t] * INTER + k_sub));
                    const __half2* xb = reinterpret_cast<const __half2*>(&xv);
                    __half2 p0 = __hmul2(h0, xb[0]), p1 = __hmul2(h1, xb[1]);
                    p0 = __hfma2(h2, xb[2], p0); p1 = __hfma2(h3, xb[3], p1);
                    float2 pf = __half22float2(__hadd2(p0, p1));
                    acc[t] = fmaf(pf.x + pf.y, s_val, acc[t]);
                }
            };
            accum8(w16.x, koff + 0,  sc.x);
            accum8(w16.y, koff + 8,  sc.x);
            accum8(w16.z, koff + 16, sc.y);
            accum8(w16.w, koff + 24, sc.y);
        }

        for (int t = 0; t < n; ++t) {
            float v = sub4_sum(acc[t]) * fac * topk_weights[pairs[t]];
            if (t_lane == 0) {
                int tok = pairs[t] / TOP_K;
                atomicAdd(&y_out[(size_t)tok * H + row], v);
            }
        }
    }
    pdl_trigger();
}

// ============================================================================
// 10c. Blackwell sm_120a Tensor Core (mma.m16n8k16) Grouped NVFP4 MoE (B > 8)
//      3 warps/CTA (96 threads): exact 6 iters for H=2304 & exact 3 iters for INTER=1152!
//      Unpacks NVFP4 weights ONCE per 16 tokens (2x8 MMA tiles) -> ~5x faster 4K prefill!
// ============================================================================
__device__ __forceinline__ void ink2_mma_nvfp4_chunk32_2x(
    float& da0, float& da1, float& da2, float& da3,
    float& db0, float& db1, float& db2, float& db3,
    uint4 raw0, uint4 raw1,
    __half2 s0_lo, __half2 s0_hi, __half2 s1_lo, __half2 s1_hi,
    uint4 xa0, uint4 xa1, uint4 xa2, uint4 xa3,
    uint4 xb0, uint4 xb1, uint4 xb2, uint4 xb3,
    bool has_B) {
    auto step8 = [&](uint32_t w0, uint32_t w1, __half2 sc0, __half2 sc1, uint4 xa, uint4 xb) {
        __half2 a0, a1, a2, a3, b0, b1, b2, b3;
        cvt_e2m1x8_to_half2x4(w0, a0, a1, a2, a3);
        cvt_e2m1x8_to_half2x4(w1, b0, b1, b2, b3);
        a0 = __hmul2(a0, sc0); a1 = __hmul2(a1, sc0); a2 = __hmul2(a2, sc0); a3 = __hmul2(a3, sc0);
        b0 = __hmul2(b0, sc1); b1 = __hmul2(b1, sc1); b2 = __hmul2(b2, sc1); b3 = __hmul2(b3, sc1);
        uint32_t ua0 = *reinterpret_cast<uint32_t*>(&a0);
        uint32_t ua1 = *reinterpret_cast<uint32_t*>(&a1);
        uint32_t ua2 = *reinterpret_cast<uint32_t*>(&a2);
        uint32_t ua3 = *reinterpret_cast<uint32_t*>(&a3);
        uint32_t ub0 = *reinterpret_cast<uint32_t*>(&b0);
        uint32_t ub1 = *reinterpret_cast<uint32_t*>(&b1);
        uint32_t ub2 = *reinterpret_cast<uint32_t*>(&b2);
        uint32_t ub3 = *reinterpret_cast<uint32_t*>(&b3);
        mma_m16n8k16_f32_f16(da0, da1, da2, da3, ua0, ub0, ua1, ub1, xa.x, xa.y, da0, da1, da2, da3);
        mma_m16n8k16_f32_f16(da0, da1, da2, da3, ua2, ub2, ua3, ub3, xa.z, xa.w, da0, da1, da2, da3);
        if (has_B) {
            mma_m16n8k16_f32_f16(db0, db1, db2, db3, ua0, ub0, ua1, ub1, xb.x, xb.y, db0, db1, db2, db3);
            mma_m16n8k16_f32_f16(db0, db1, db2, db3, ua2, ub2, ua3, ub3, xb.z, xb.w, db0, db1, db2, db3);
        }
    };
    step8(raw0.x, raw1.x, s0_lo, s1_lo, xa0, xb0);
    step8(raw0.y, raw1.y, s0_lo, s1_lo, xa1, xb1);
    step8(raw0.z, raw1.z, s0_hi, s1_hi, xa2, xb2);
    step8(raw0.w, raw1.w, s0_hi, s1_hi, xa3, xb3);
}

__global__ void __launch_bounds__(96)
moe_nvfp4_w13_grouped_tc_kernel(
    const uint8_t* __restrict__ w13_data,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_factors,
    const __half* __restrict__ x_h,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    __half* __restrict__ inter_h) {
    int slot = blockIdx.y;
    int num_active = exp_offsets[129];
    if (slot >= num_active) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..2 (3 warps split H/32=72 -> 6 EXACT iters!)
    int lane = tid & 31;
    int g = lane >> 2;     // 0..7
    int t = lane & 3;      // 0..3

    int row_base = blockIdx.x * 16; // INTER=1152 = 72 * 16 exact
    int j0 = row_base + g;
    int j1 = j0 + 8;

    int e = exp_offsets[130 + slot];
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    if (start >= end) return;

    constexpr size_t EXP_DATA_STRIDE = (size_t)(2 * INTER) * (H >> 1);
    constexpr size_t EXP_SCALE_STRIDE = (size_t)(2 * INTER) * (H >> 4);
    const uint8_t* e_data = w13_data + (size_t)e * EXP_DATA_STRIDE;
    const uint8_t* e_scale = w13_scales + (size_t)e * EXP_SCALE_STRIDE;

    const uint4* wg0 = reinterpret_cast<const uint4*>(e_data + (size_t)(2 * j0) * (H >> 1));
    const uint4* wg1 = reinterpret_cast<const uint4*>(e_data + (size_t)(2 * j1) * (H >> 1));
    const uint16_t* sg0 = reinterpret_cast<const uint16_t*>(e_scale + (size_t)(2 * j0) * (H >> 4));
    const uint16_t* sg1 = reinterpret_cast<const uint16_t*>(e_scale + (size_t)(2 * j1) * (H >> 4));

    const uint4* wu0 = reinterpret_cast<const uint4*>(e_data + (size_t)(2 * j0 + 1) * (H >> 1));
    const uint4* wu1 = reinterpret_cast<const uint4*>(e_data + (size_t)(2 * j1 + 1) * (H >> 1));
    const uint16_t* su0 = reinterpret_cast<const uint16_t*>(e_scale + (size_t)(2 * j0 + 1) * (H >> 4));
    const uint16_t* su1 = reinterpret_cast<const uint16_t*>(e_scale + (size_t)(2 * j1 + 1) * (H >> 4));
    float fac = __ldg(w13_factors + e);

    __shared__ int32_t s_pairs[16];
    __shared__ int32_t s_toks[16];
    __shared__ float sm_g[3][16][17];
    __shared__ float sm_u[3][16][17];

    for (int t0 = start; t0 < end; t0 += 16) {
        int n = min(16, end - t0);
        if (tid < n) {
            int p = sorted_pairs[t0 + tid];
            s_pairs[tid] = p;
            s_toks[tid] = p / TOP_K;
        }
        __syncthreads();

        bool has_B = (n > 8);
        int tokA = (g < n) ? s_toks[g] : -1;
        int tokB = (g + 8 < n) ? s_toks[g + 8] : -1;

        float dga0 = 0.0f, dga1 = 0.0f, dga2 = 0.0f, dga3 = 0.0f;
        float dgb0 = 0.0f, dgb1 = 0.0f, dgb2 = 0.0f, dgb3 = 0.0f;
        float dua0 = 0.0f, dua1 = 0.0f, dua2 = 0.0f, dua3 = 0.0f;
        float dub0 = 0.0f, dub1 = 0.0f, dub2 = 0.0f, dub3 = 0.0f;

        #pragma unroll 2
        for (int base_c = warp * 4; base_c < (H >> 5); base_c += 12) {
            int c = base_c + t;
            uint4 xa0 = make_uint4(0u, 0u, 0u, 0u), xa1 = xa0, xa2 = xa0, xa3 = xa0;
            uint4 xb0 = xa0, xb1 = xa0, xb2 = xa0, xb3 = xa0;
            if (tokA >= 0) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)tokA * H + (c << 5));
                xa0 = __ldg(xp + 0); xa1 = __ldg(xp + 1); xa2 = __ldg(xp + 2); xa3 = __ldg(xp + 3);
            }
            if (tokB >= 0) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)tokB * H + (c << 5));
                xb0 = __ldg(xp + 0); xb1 = __ldg(xp + 1); xb2 = __ldg(xp + 2); xb3 = __ldg(xp + 3);
            }

            uint4 rg0 = ld_stream_u4(wg0 + c);
            uint4 rg1 = ld_stream_u4(wg1 + c);
            __half2 hsg0 = cvt_e4m3x2_to_half2(ld_scale_u16(sg0 + c));
            __half2 hsg1 = cvt_e4m3x2_to_half2(ld_scale_u16(sg1 + c));
            ink2_mma_nvfp4_chunk32_2x(
                dga0, dga1, dga2, dga3, dgb0, dgb1, dgb2, dgb3,
                rg0, rg1, __low2half2(hsg0), __high2half2(hsg0), __low2half2(hsg1), __high2half2(hsg1),
                xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, has_B);

            uint4 ru0 = ld_stream_u4(wu0 + c);
            uint4 ru1 = ld_stream_u4(wu1 + c);
            __half2 hsu0 = cvt_e4m3x2_to_half2(ld_scale_u16(su0 + c));
            __half2 hsu1 = cvt_e4m3x2_to_half2(ld_scale_u16(su1 + c));
            ink2_mma_nvfp4_chunk32_2x(
                dua0, dua1, dua2, dua3, dub0, dub1, dub2, dub3,
                ru0, ru1, __low2half2(hsu0), __high2half2(hsu0), __low2half2(hsu1), __high2half2(hsu1),
                xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, has_B);
        }

        sm_g[warp][g][t * 2 + 0] = dga0;
        sm_g[warp][g][t * 2 + 1] = dga1;
        sm_g[warp][g + 8][t * 2 + 0] = dga2;
        sm_g[warp][g + 8][t * 2 + 1] = dga3;
        sm_u[warp][g][t * 2 + 0] = dua0;
        sm_u[warp][g][t * 2 + 1] = dua1;
        sm_u[warp][g + 8][t * 2 + 0] = dua2;
        sm_u[warp][g + 8][t * 2 + 1] = dua3;
        if (has_B) {
            sm_g[warp][g][8 + t * 2 + 0] = dgb0;
            sm_g[warp][g][8 + t * 2 + 1] = dgb1;
            sm_g[warp][g + 8][8 + t * 2 + 0] = dgb2;
            sm_g[warp][g + 8][8 + t * 2 + 1] = dgb3;
            sm_u[warp][g][8 + t * 2 + 0] = dub0;
            sm_u[warp][g][8 + t * 2 + 1] = dub1;
            sm_u[warp][g + 8][8 + t * 2 + 0] = dub2;
            sm_u[warp][g + 8][8 + t * 2 + 1] = dub3;
        }
        __syncthreads();

        int total = n * 16;
        for (int idx = tid; idx < total; idx += 96) {
            int t_loc = idx >> 4;
            int r_loc = idx & 15;
            float gv = (sm_g[0][r_loc][t_loc] + sm_g[1][r_loc][t_loc] + sm_g[2][r_loc][t_loc]) * fac;
            float uv = (sm_u[0][r_loc][t_loc] + sm_u[1][r_loc][t_loc] + sm_u[2][r_loc][t_loc]) * fac;
            float act = softcap(gv, GATE_SOFTCAP) * (1.0f / (1.0f + __expf(-gv))) * softcap(uv, UP_SOFTCAP);
            inter_h[(size_t)s_pairs[t_loc] * INTER + (row_base + r_loc)] = __float2half(act);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(96)
moe_nvfp4_w2_grouped_tc_kernel(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_factors,
    const __half* __restrict__ inter_h,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    float* __restrict__ y_out) {
    int slot = blockIdx.y;
    int num_active = exp_offsets[129];
    if (slot >= num_active) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..2 (3 warps split INTER/32=36 -> 3 EXACT iters!)
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int row_base = blockIdx.x * 16; // H=2304 = 144 * 16 exact
    int r0 = row_base + g;
    int r1 = r0 + 8;

    int e = exp_offsets[130 + slot];
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    if (start >= end) return;

    constexpr size_t EXP_DATA_STRIDE = (size_t)H * (INTER >> 1);
    constexpr size_t EXP_SCALE_STRIDE = (size_t)H * (INTER >> 4);
    const uint4* w0 = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_DATA_STRIDE + (size_t)r0 * (INTER >> 1));
    const uint4* w1 = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_DATA_STRIDE + (size_t)r1 * (INTER >> 1));
    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(w2_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)r0 * (INTER >> 4));
    const uint16_t* s1 = reinterpret_cast<const uint16_t*>(w2_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)r1 * (INTER >> 4));
    float fac = __ldg(w2_factors + e);

    __shared__ int32_t s_pairs[16];
    __shared__ int32_t s_toks[16];
    __shared__ float s_rw[16];
    __shared__ float sm[3][16][17];

    for (int t0 = start; t0 < end; t0 += 16) {
        int n = min(16, end - t0);
        if (tid < n) {
            int p = sorted_pairs[t0 + tid];
            s_pairs[tid] = p;
            s_toks[tid] = p / TOP_K;
            s_rw[tid] = topk_weights[p] * fac;
        }
        __syncthreads();

        bool has_B = (n > 8);
        int pairA = (g < n) ? s_pairs[g] : -1;
        int pairB = (g + 8 < n) ? s_pairs[g + 8] : -1;

        float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
        float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;

        #pragma unroll
        for (int base_c = warp * 4; base_c < (INTER >> 5); base_c += 12) {
            int c = base_c + t;
            uint4 xa0 = make_uint4(0u, 0u, 0u, 0u), xa1 = xa0, xa2 = xa0, xa3 = xa0;
            uint4 xb0 = xa0, xb1 = xa0, xb2 = xa0, xb3 = xa0;
            if (pairA >= 0) {
                const uint4* xp = reinterpret_cast<const uint4*>(inter_h + (size_t)pairA * INTER + (c << 5));
                xa0 = __ldg(xp + 0); xa1 = __ldg(xp + 1); xa2 = __ldg(xp + 2); xa3 = __ldg(xp + 3);
            }
            if (pairB >= 0) {
                const uint4* xp = reinterpret_cast<const uint4*>(inter_h + (size_t)pairB * INTER + (c << 5));
                xb0 = __ldg(xp + 0); xb1 = __ldg(xp + 1); xb2 = __ldg(xp + 2); xb3 = __ldg(xp + 3);
            }
            uint4 rw0 = ld_stream_u4(w0 + c);
            uint4 rw1 = ld_stream_u4(w1 + c);
            __half2 hsc0 = cvt_e4m3x2_to_half2(ld_scale_u16(s0 + c));
            __half2 hsc1 = cvt_e4m3x2_to_half2(ld_scale_u16(s1 + c));
            ink2_mma_nvfp4_chunk32_2x(
                da0, da1, da2, da3, db0, db1, db2, db3,
                rw0, rw1, __low2half2(hsc0), __high2half2(hsc0), __low2half2(hsc1), __high2half2(hsc1),
                xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, has_B);
        }

        sm[warp][g][t * 2 + 0] = da0;
        sm[warp][g][t * 2 + 1] = da1;
        sm[warp][g + 8][t * 2 + 0] = da2;
        sm[warp][g + 8][t * 2 + 1] = da3;
        if (has_B) {
            sm[warp][g][8 + t * 2 + 0] = db0;
            sm[warp][g][8 + t * 2 + 1] = db1;
            sm[warp][g + 8][8 + t * 2 + 0] = db2;
            sm[warp][g + 8][8 + t * 2 + 1] = db3;
        }
        __syncthreads();

        int total = n * 16;
        for (int idx = tid; idx < total; idx += 96) {
            int t_loc = idx >> 4;
            int r_loc = idx & 15;
            float v = (sm[0][r_loc][t_loc] + sm[1][r_loc][t_loc] + sm[2][r_loc][t_loc]) * s_rw[t_loc];
            atomicAdd(&y_out[(size_t)s_toks[t_loc] * H + (row_base + r_loc)], v);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(128)
moe_mxfp8_w13_grouped_kernel(
    const uint8_t* __restrict__ w13_data,
    const uint8_t* __restrict__ w13_scales,
    const __half* __restrict__ x_h,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    __half* __restrict__ inter_h) {
    pdl_wait();
    int slot = blockIdx.y;
    int num_active = exp_offsets[129];
    if (slot >= num_active) return;

    int qw = threadIdx.x >> 3;  // 0..15 (16 rows/CTA)
    int lane = threadIdx.x & 7; // 0..7  (72/8 = 9 EXACT iters!)
    int j = blockIdx.x * 16 + qw;
    if (j >= INTER) return;

    int e = exp_offsets[130 + slot];
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];

    constexpr size_t EXP_DATA_STRIDE = (size_t)(2 * INTER) * H;
    constexpr size_t EXP_SCALE_STRIDE = (size_t)(2 * INTER) * (H >> 5);
    const uint4* g_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_DATA_STRIDE + (size_t)(2 * j) * H);
    const uint8_t* gs_row = w13_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)(2 * j) * (H >> 5);
    const uint4* u_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_DATA_STRIDE + (size_t)(2 * j + 1) * H);
    const uint8_t* us_row = w13_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)(2 * j + 1) * (H >> 5);

    constexpr int TILE = 8;
    for (int t0 = start; t0 < end; t0 += TILE) {
        int n = min(TILE, end - t0);
        int pairs[TILE], toks[TILE];
        float ag[TILE], au[TILE];
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            pairs[t] = (t < n) ? sorted_pairs[t0 + t] : 0;
            toks[t] = pairs[t] / TOP_K;
            ag[t] = 0.0f;
            au[t] = 0.0f;
        }
        for (int blk = lane; blk < (H >> 5); blk += 8) {
            uint4 gw0 = ld_stream_u4(g_row + blk * 2), gw1 = ld_stream_u4(g_row + blk * 2 + 1);
            float gsc = ue8m0_to_float(ld_scale_u8(gs_row + blk));
            uint4 uw0 = ld_stream_u4(u_row + blk * 2), uw1 = ld_stream_u4(u_row + blk * 2 + 1);
            float usc = ue8m0_to_float(ld_scale_u8(us_row + blk));

            for (int t = 0; t < n; ++t) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)toks[t] * H + (blk << 5));
                ag[t] = fmaf(dot_e4m3x8_f32(gw0, x4) + dot_e4m3x8_f32(gw1, x4 + 2), gsc, ag[t]);
                au[t] = fmaf(dot_e4m3x8_f32(uw0, x4) + dot_e4m3x8_f32(uw1, x4 + 2), usc, au[t]);
            }
        }
        for (int t = 0; t < n; ++t) {
            float g = quarter_warp_sum(ag[t]);
            float u = quarter_warp_sum(au[t]);
            if (lane == 0) {
                float act = softcap(g, GATE_SOFTCAP) * (1.0f / (1.0f + __expf(-g))) * softcap(u, UP_SOFTCAP);
                inter_h[(size_t)pairs[t] * INTER + j] = __float2half(act);
            }
        }
    }
    pdl_trigger();
}

// Zero-Tail-Waste 4-Thread/Row Expert-Deduplicated MXFP8 w2 (32 rows/CTA, 36/4 = 9 EXACT iters, PDL!)
__global__ void __launch_bounds__(128)
moe_mxfp8_w2_grouped_kernel(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scales,
    const __half* __restrict__ inter_h,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    float* __restrict__ y_out) {
    pdl_wait();
    int slot = blockIdx.y;
    int num_active = exp_offsets[129];
    if (slot >= num_active) { pdl_trigger(); return; }

    int r_loc = threadIdx.x >> 2; // 0..31 (32 rows/CTA)
    int t_lane = threadIdx.x & 3; // 0..3  (36/4 = 9 EXACT iters!)
    int row = blockIdx.x * 32 + r_loc;
    if (row >= H) { pdl_trigger(); return; }

    int e = exp_offsets[130 + slot];
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];

    constexpr size_t EXP_DATA_STRIDE = (size_t)H * INTER;
    constexpr size_t EXP_SCALE_STRIDE = (size_t)H * (INTER >> 5);
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row * INTER);
    const uint8_t* s_row = w2_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row * (INTER >> 5);

    if (end - start == 1) {
        int pair = sorted_pairs[start];
        const __half* ih = inter_h + (size_t)pair * INTER;
        float acc = 0.0f;
        #pragma unroll
        for (int blk = t_lane; blk < (INTER >> 5); blk += 4) {
            const uint4* x4 = reinterpret_cast<const uint4*>(ih + (blk << 5));
            acc += dot_mxfp8_block32(w_row + blk * 2, ld_scale_u8(s_row + blk), x4);
        }
        float v = sub4_sum(acc) * topk_weights[pair];
        if (t_lane == 0) {
            int tok = pair / TOP_K;
            atomicAdd(&y_out[(size_t)tok * H + row], v);
        }
        pdl_trigger();
        return;
    }

    constexpr int TILE = 8;
    for (int t0 = start; t0 < end; t0 += TILE) {
        int n = min(TILE, end - t0);
        int pairs[TILE];
        float acc[TILE];
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            pairs[t] = (t < n) ? sorted_pairs[t0 + t] : 0;
            acc[t] = 0.0f;
        }
        for (int blk = t_lane; blk < (INTER >> 5); blk += 4) {
            uint4 w0 = ld_stream_u4(w_row + blk * 2), w1 = ld_stream_u4(w_row + blk * 2 + 1);
            float sc = ue8m0_to_float(ld_scale_u8(s_row + blk));
            for (int t = 0; t < n; ++t) {
                const uint4* x4 = reinterpret_cast<const uint4*>(inter_h + (size_t)pairs[t] * INTER + (blk << 5));
                acc[t] = fmaf(dot_e4m3x8_f32(w0, x4) + dot_e4m3x8_f32(w1, x4 + 2), sc, acc[t]);
            }
        }
        for (int t = 0; t < n; ++t) {
            float v = sub4_sum(acc[t]) * topk_weights[pairs[t]];
            if (t_lane == 0) {
                int tok = pairs[t] / TOP_K;
                atomicAdd(&y_out[(size_t)tok * H + row], v);
            }
        }
    }
    pdl_trigger();
}

// ============================================================================
// 10d. Blackwell sm_120a Tensor Core (mma.m16n8k16) Grouped MXFP8 MoE (L20..23, B > 8)
//      3 warps/CTA (96 threads): exact 6 iters for H=2304 & exact 3 iters for INTER=1152!
// ============================================================================
__device__ __forceinline__ void ink2_mma_mxfp8_chunk32_2x(
    float& da0, float& da1, float& da2, float& da3,
    float& db0, float& db1, float& db2, float& db3,
    uint4 r0_lo, uint4 r0_hi,
    uint4 r1_lo, uint4 r1_hi,
    __half2 sc0, __half2 sc1,
    uint4 xa0, uint4 xa1, uint4 xa2, uint4 xa3,
    uint4 xb0, uint4 xb1, uint4 xb2, uint4 xb3,
    bool has_B) {
    auto step8_fp8 = [&](uint32_t w0_a, uint32_t w0_b, uint32_t w1_a, uint32_t w1_b, uint4 xa, uint4 xb) {
        __half2 a0 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w0_a & 0xFFFFu)), sc0);
        __half2 a1 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w0_a >> 16)), sc0);
        __half2 a2 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w0_b & 0xFFFFu)), sc0);
        __half2 a3 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w0_b >> 16)), sc0);
        __half2 b0 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w1_a & 0xFFFFu)), sc1);
        __half2 b1 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w1_a >> 16)), sc1);
        __half2 b2 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w1_b & 0xFFFFu)), sc1);
        __half2 b3 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w1_b >> 16)), sc1);
        uint32_t ua0 = *reinterpret_cast<uint32_t*>(&a0), ub0 = *reinterpret_cast<uint32_t*>(&b0);
        uint32_t ua1 = *reinterpret_cast<uint32_t*>(&a1), ub1 = *reinterpret_cast<uint32_t*>(&b1);
        uint32_t ua2 = *reinterpret_cast<uint32_t*>(&a2), ub2 = *reinterpret_cast<uint32_t*>(&b2);
        uint32_t ua3 = *reinterpret_cast<uint32_t*>(&a3), ub3 = *reinterpret_cast<uint32_t*>(&b3);
        mma_m16n8k16_f32_f16(da0, da1, da2, da3, ua0, ub0, ua1, ub1, xa.x, xa.y, da0, da1, da2, da3);
        mma_m16n8k16_f32_f16(da0, da1, da2, da3, ua2, ub2, ua3, ub3, xa.z, xa.w, da0, da1, da2, da3);
        if (has_B) {
            mma_m16n8k16_f32_f16(db0, db1, db2, db3, ua0, ub0, ua1, ub1, xb.x, xb.y, db0, db1, db2, db3);
            mma_m16n8k16_f32_f16(db0, db1, db2, db3, ua2, ub2, ua3, ub3, xb.z, xb.w, db0, db1, db2, db3);
        }
    };
    step8_fp8(r0_lo.x, r0_lo.y, r1_lo.x, r1_lo.y, xa0, xb0);
    step8_fp8(r0_lo.z, r0_lo.w, r1_lo.z, r1_lo.w, xa1, xb1);
    step8_fp8(r0_hi.x, r0_hi.y, r1_hi.x, r1_hi.y, xa2, xb2);
    step8_fp8(r0_hi.z, r0_hi.w, r1_hi.z, r1_hi.w, xa3, xb3);
}

__global__ void __launch_bounds__(96)
moe_mxfp8_w13_grouped_tc_kernel(
    const uint8_t* __restrict__ w13_data,
    const uint8_t* __restrict__ w13_scales,
    const __half* __restrict__ x_h,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    __half* __restrict__ inter_h) {
    int slot = blockIdx.y;
    int num_active = exp_offsets[129];
    if (slot >= num_active) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int row_base = blockIdx.x * 16;
    int j0 = row_base + g;
    int j1 = j0 + 8;

    int e = exp_offsets[130 + slot];
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    if (start >= end) return;

    constexpr size_t EXP_DATA_STRIDE = (size_t)(2 * INTER) * H;
    constexpr size_t EXP_SCALE_STRIDE = (size_t)(2 * INTER) * (H >> 5);
    const uint8_t* e_data = w13_data + (size_t)e * EXP_DATA_STRIDE;
    const uint8_t* e_scale = w13_scales + (size_t)e * EXP_SCALE_STRIDE;

    const uint4* wg0 = reinterpret_cast<const uint4*>(e_data + (size_t)(2 * j0) * H);
    const uint4* wg1 = reinterpret_cast<const uint4*>(e_data + (size_t)(2 * j1) * H);
    const uint8_t* sg0 = e_scale + (size_t)(2 * j0) * (H >> 5);
    const uint8_t* sg1 = e_scale + (size_t)(2 * j1) * (H >> 5);

    const uint4* wu0 = reinterpret_cast<const uint4*>(e_data + (size_t)(2 * j0 + 1) * H);
    const uint4* wu1 = reinterpret_cast<const uint4*>(e_data + (size_t)(2 * j1 + 1) * H);
    const uint8_t* su0 = e_scale + (size_t)(2 * j0 + 1) * (H >> 5);
    const uint8_t* su1 = e_scale + (size_t)(2 * j1 + 1) * (H >> 5);

    __shared__ int32_t s_pairs[16];
    __shared__ int32_t s_toks[16];
    __shared__ float sm_g[3][16][17];
    __shared__ float sm_u[3][16][17];

    for (int t0 = start; t0 < end; t0 += 16) {
        int n = min(16, end - t0);
        if (tid < n) {
            int p = sorted_pairs[t0 + tid];
            s_pairs[tid] = p;
            s_toks[tid] = p / TOP_K;
        }
        __syncthreads();

        bool has_B = (n > 8);
        int tokA = (g < n) ? s_toks[g] : -1;
        int tokB = (g + 8 < n) ? s_toks[g + 8] : -1;

        float dga0 = 0.0f, dga1 = 0.0f, dga2 = 0.0f, dga3 = 0.0f;
        float dgb0 = 0.0f, dgb1 = 0.0f, dgb2 = 0.0f, dgb3 = 0.0f;
        float dua0 = 0.0f, dua1 = 0.0f, dua2 = 0.0f, dua3 = 0.0f;
        float dub0 = 0.0f, dub1 = 0.0f, dub2 = 0.0f, dub3 = 0.0f;

        #pragma unroll 1
        for (int base_c = warp * 4; base_c < (H >> 5); base_c += 12) {
            int c = base_c + t;
            uint4 xa0 = make_uint4(0u, 0u, 0u, 0u), xa1 = xa0, xa2 = xa0, xa3 = xa0;
            uint4 xb0 = xa0, xb1 = xa0, xb2 = xa0, xb3 = xa0;
            if (tokA >= 0) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)tokA * H + (c << 5));
                xa0 = __ldg(xp + 0); xa1 = __ldg(xp + 1); xa2 = __ldg(xp + 2); xa3 = __ldg(xp + 3);
            }
            if (tokB >= 0) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)tokB * H + (c << 5));
                xb0 = __ldg(xp + 0); xb1 = __ldg(xp + 1); xb2 = __ldg(xp + 2); xb3 = __ldg(xp + 3);
            }
            {
                uint4 r0a = ld_stream_u4(wg0 + c * 2), r0b = ld_stream_u4(wg0 + c * 2 + 1);
                uint4 r1a = ld_stream_u4(wg1 + c * 2), r1b = ld_stream_u4(wg1 + c * 2 + 1);
                __half2 sc0 = __float2half2_rn(ue8m0_to_float(ld_scale_u8(sg0 + c)));
                __half2 sc1 = __float2half2_rn(ue8m0_to_float(ld_scale_u8(sg1 + c)));
                ink2_mma_mxfp8_chunk32_2x(dga0, dga1, dga2, dga3, dgb0, dgb1, dgb2, dgb3,
                    r0a, r0b, r1a, r1b, sc0, sc1, xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, has_B);
            }
            {
                uint4 r0a = ld_stream_u4(wu0 + c * 2), r0b = ld_stream_u4(wu0 + c * 2 + 1);
                uint4 r1a = ld_stream_u4(wu1 + c * 2), r1b = ld_stream_u4(wu1 + c * 2 + 1);
                __half2 sc0 = __float2half2_rn(ue8m0_to_float(ld_scale_u8(su0 + c)));
                __half2 sc1 = __float2half2_rn(ue8m0_to_float(ld_scale_u8(su1 + c)));
                ink2_mma_mxfp8_chunk32_2x(dua0, dua1, dua2, dua3, dub0, dub1, dub2, dub3,
                    r0a, r0b, r1a, r1b, sc0, sc1, xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, has_B);
            }
        }

        sm_g[warp][g][t * 2 + 0] = dga0; sm_g[warp][g][t * 2 + 1] = dga1;
        sm_g[warp][g + 8][t * 2 + 0] = dga2; sm_g[warp][g + 8][t * 2 + 1] = dga3;
        sm_u[warp][g][t * 2 + 0] = dua0; sm_u[warp][g][t * 2 + 1] = dua1;
        sm_u[warp][g + 8][t * 2 + 0] = dua2; sm_u[warp][g + 8][t * 2 + 1] = dua3;
        if (has_B) {
            sm_g[warp][g][8 + t * 2 + 0] = dgb0; sm_g[warp][g][8 + t * 2 + 1] = dgb1;
            sm_g[warp][g + 8][8 + t * 2 + 0] = dgb2; sm_g[warp][g + 8][8 + t * 2 + 1] = dgb3;
            sm_u[warp][g][8 + t * 2 + 0] = dub0; sm_u[warp][g][8 + t * 2 + 1] = dub1;
            sm_u[warp][g + 8][8 + t * 2 + 0] = dub2; sm_u[warp][g + 8][8 + t * 2 + 1] = dub3;
        }
        __syncthreads();

        int total = n * 16;
        for (int idx = tid; idx < total; idx += 96) {
            int t_loc = idx >> 4;
            int r_loc = idx & 15;
            float gv = sm_g[0][r_loc][t_loc] + sm_g[1][r_loc][t_loc] + sm_g[2][r_loc][t_loc];
            float uv = sm_u[0][r_loc][t_loc] + sm_u[1][r_loc][t_loc] + sm_u[2][r_loc][t_loc];
            float act = softcap(gv, GATE_SOFTCAP) * (1.0f / (1.0f + __expf(-gv))) * softcap(uv, UP_SOFTCAP);
            inter_h[(size_t)s_pairs[t_loc] * INTER + (row_base + r_loc)] = __float2half(act);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(96)
moe_mxfp8_w2_grouped_tc_kernel(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scales,
    const __half* __restrict__ inter_h,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    float* __restrict__ y_out) {
    int slot = blockIdx.y;
    int num_active = exp_offsets[129];
    if (slot >= num_active) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int row_base = blockIdx.x * 16;
    int r0 = row_base + g;
    int r1 = r0 + 8;

    int e = exp_offsets[130 + slot];
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    if (start >= end) return;

    constexpr size_t EXP_DATA_STRIDE = (size_t)H * INTER;
    constexpr size_t EXP_SCALE_STRIDE = (size_t)H * (INTER >> 5);
    const uint8_t* e_data = w2_data + (size_t)e * EXP_DATA_STRIDE;
    const uint8_t* e_scale = w2_scales + (size_t)e * EXP_SCALE_STRIDE;

    const uint4* w0 = reinterpret_cast<const uint4*>(e_data + (size_t)r0 * INTER);
    const uint4* w1 = reinterpret_cast<const uint4*>(e_data + (size_t)r1 * INTER);
    const uint8_t* s0 = e_scale + (size_t)r0 * (INTER >> 5);
    const uint8_t* s1 = e_scale + (size_t)r1 * (INTER >> 5);

    __shared__ int32_t s_pairs[16];
    __shared__ int32_t s_toks[16];
    __shared__ float s_rw[16];
    __shared__ float sm[3][16][17];

    for (int t0 = start; t0 < end; t0 += 16) {
        int n = min(16, end - t0);
        if (tid < n) {
            int p = sorted_pairs[t0 + tid];
            s_pairs[tid] = p;
            s_toks[tid] = p / TOP_K;
            s_rw[tid] = topk_weights[p];
        }
        __syncthreads();

        bool has_B = (n > 8);
        int pairA = (g < n) ? s_pairs[g] : -1;
        int pairB = (g + 8 < n) ? s_pairs[g + 8] : -1;

        float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
        float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;

        #pragma unroll 1
        for (int base_c = warp * 4; base_c < (INTER >> 5); base_c += 12) {
            int c = base_c + t;
            uint4 xa0 = make_uint4(0u, 0u, 0u, 0u), xa1 = xa0, xa2 = xa0, xa3 = xa0;
            uint4 xb0 = xa0, xb1 = xa0, xb2 = xa0, xb3 = xa0;
            if (pairA >= 0) {
                const uint4* xp = reinterpret_cast<const uint4*>(inter_h + (size_t)pairA * INTER + (c << 5));
                xa0 = __ldg(xp + 0); xa1 = __ldg(xp + 1); xa2 = __ldg(xp + 2); xa3 = __ldg(xp + 3);
            }
            if (pairB >= 0) {
                const uint4* xp = reinterpret_cast<const uint4*>(inter_h + (size_t)pairB * INTER + (c << 5));
                xb0 = __ldg(xp + 0); xb1 = __ldg(xp + 1); xb2 = __ldg(xp + 2); xb3 = __ldg(xp + 3);
            }
            uint4 r0a = ld_stream_u4(w0 + c * 2), r0b = ld_stream_u4(w0 + c * 2 + 1);
            uint4 r1a = ld_stream_u4(w1 + c * 2), r1b = ld_stream_u4(w1 + c * 2 + 1);
            __half2 sc0 = __float2half2_rn(ue8m0_to_float(ld_scale_u8(s0 + c)));
            __half2 sc1 = __float2half2_rn(ue8m0_to_float(ld_scale_u8(s1 + c)));
            ink2_mma_mxfp8_chunk32_2x(da0, da1, da2, da3, db0, db1, db2, db3,
                r0a, r0b, r1a, r1b, sc0, sc1, xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, has_B);
        }

        sm[warp][g][t * 2 + 0] = da0; sm[warp][g][t * 2 + 1] = da1;
        sm[warp][g + 8][t * 2 + 0] = da2; sm[warp][g + 8][t * 2 + 1] = da3;
        if (has_B) {
            sm[warp][g][8 + t * 2 + 0] = db0; sm[warp][g][8 + t * 2 + 1] = db1;
            sm[warp][g + 8][8 + t * 2 + 0] = db2; sm[warp][g + 8][8 + t * 2 + 1] = db3;
        }
        __syncthreads();

        int total = n * 16;
        for (int idx = tid; idx < total; idx += 96) {
            int t_loc = idx >> 4;
            int r_loc = idx & 15;
            float v = (sm[0][r_loc][t_loc] + sm[1][r_loc][t_loc] + sm[2][r_loc][t_loc]) * s_rw[t_loc];
            atomicAdd(&y_out[(size_t)s_toks[t_loc] * H + (row_base + r_loc)], v);
        }
        __syncthreads();
    }
}

// ============================================================================
// 11. Optional Fisher-LDA Ablation + Residual Update
//     If is_boundary == 1: dst = y_ablated (and block_dst = residual_src)
//     If is_boundary == 0: dst = residual_src + y_ablated
// ============================================================================
__global__ void __launch_bounds__(256)
ablate_and_res_kernel(
    const float* __restrict__ res_src,   // [B, 2304]
    const float* __restrict__ y_in,      // [B, 2304]
    float* __restrict__ dst,             // [B, 2304] (may alias res_src!)
    float* __restrict__ block_dst,       // optional [B, 2304] if is_boundary
    const float* __restrict__ abl_dir,   // optional [2304]
    const float* __restrict__ abl_det,   // optional [2304]
    float abl_w,
    float abl_off,
    float abl_thresh,
    int is_boundary) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    const float* rb = res_src + (size_t)b * H;
    const float* yb = y_in + (size_t)b * H;
    float* db = dst + (size_t)b * H;
    float* bb = block_dst ? (block_dst + (size_t)b * H) : nullptr;

    pdl_wait();

    float k = 0.0f;
    if (abl_dir != nullptr && abl_w != 0.0f) {
        float dr = 0.0f, dd = 0.0f;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int c = tid + i * 256;
            float yv = yb[c];
            dr = fmaf(yv, __ldg(abl_dir + c), dr);
            if (abl_det != nullptr) dd = fmaf(yv, __ldg(abl_det + c), dd);
        }
        dr = warp_sum(dr);
        dd = warp_sum(dd);
        __shared__ float sm_r[8], sm_d[8], s_k;
        if (lane == 0) { sm_r[warp] = dr; sm_d[warp] = dd; }
        __syncthreads();
        if (warp == 0) {
            float tr = warp_sum((lane < 8) ? sm_r[lane] : 0.0f);
            float td = abl_det ? warp_sum((lane < 8) ? sm_d[lane] : 0.0f) : 0.0f;
            if (lane == 0) {
                s_k = (!abl_det || td > abl_thresh) ? (abl_w * fmaxf(tr - abl_off, 0.0f)) : 0.0f;
            }
        }
        __syncthreads();
        k = s_k;
    }

    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = tid + i * 256;
        float rv = rb[c];
        float yv = yb[c];
        if (k != 0.0f) yv -= k * __ldg(abl_dir + c);
        if (is_boundary) {
            if (bb != nullptr) bb[c] = rv;
            db[c] = yv;
        } else {
            db[c] = rv + yv;
        }
    }
    pdl_trigger();
}

// MPK-Inspired Fused Post-Attn / Post-MLP Static SConv + Residual / Block-Boundary Update!
// Eliminates 96 kernel launches + 96 d_y HBM round-trips per forward pass when ablation is off!
__global__ void __launch_bounds__(256)
static_sconv_res_fused_kernel(
    float* __restrict__ res_x,               // [B, H] read & updated in-place
    const float* __restrict__ y_in,          // [B, H]
    float* __restrict__ block_dst,           // optional [B, H] if is_boundary
    const __nv_bfloat16* __restrict__ w_bf16,// [H, 4]
    float* __restrict__ state,               // [3, H]
    float* __restrict__ state_hist,          // optional [8, hist_stride_f32]
    size_t hist_stride_f32,
    int is_boundary,
    int B) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;

    pdl_wait();

    float w0 = __bfloat162float(w_bf16[c * 4 + 0]);
    float w1 = __bfloat162float(w_bf16[c * 4 + 1]);
    float w2 = __bfloat162float(w_bf16[c * 4 + 2]);
    float w3 = __bfloat162float(w_bf16[c * 4 + 3]);

    float s0 = state[0 * H + c];
    float s1 = state[1 * H + c];
    float s2 = state[2 * H + c];

    for (int b = 0; b < B; ++b) {
        size_t idx = (size_t)b * H + c;
        float cur = y_in[idx];
        float conv = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * cur)));
        float yv = (conv + cur) * INV_SQRT_5;
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (state_hist != nullptr) {
            float* hb = state_hist + (size_t)b * hist_stride_f32;
            hb[0 * H + c] = s0;
            hb[1 * H + c] = s1;
            hb[2 * H + c] = s2;
        }
        float rv = res_x[idx];
        if (is_boundary) {
            if (block_dst != nullptr) block_dst[idx] = rv;
            res_x[idx] = yv;
        } else {
            res_x[idx] = rv + yv;
        }
    }
    state[0 * H + c] = s0;
    state[1 * H + c] = s1;
    state[2 * H + c] = s2;
    pdl_trigger();
}

// ============================================================================
// 12. Batched BF16 / FP8 Unembed [200058, 2304] + Softcap(30.0)
//     + Fast 2-Pass 256-Bin Histogram Sampler + Exact Leviathan/Chen Rejection!
// ============================================================================
template <int B_CONST, bool IS_FP8, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
unembed_softcap_batched_kernel(
    const void* __restrict__ w_data,
    const float* __restrict__ row_scales, // FP8 only
    const __half* __restrict__ x_h,       // [B_CONST, H]
    float* __restrict__ out_logits,       // optional [B_CONST, UNPADDED_VOCAB]
    float* __restrict__ block_max_val,    // [B_CONST, LM_BLOCKS]
    int32_t* __restrict__ block_max_idx) {// [B_CONST, LM_BLOCKS]
    int bid = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    pdl_wait();

    float best_v[B_CONST];
    int32_t best_i[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) { best_v[b] = -1e30f; best_i[b] = 0; }

    int stride = LM_BLOCKS * 4;
    for (int row = bid * 4 + warp; row < UNPADDED_VOCAB; row += stride) {
        float acc[B_CONST];
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

        if constexpr (!IS_FP8) {
            const uint4* wr = reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(w_data) + (size_t)row * H);
            for (int blk = lane; blk < (H >> 3); blk += 32) {
                uint4 w8 = ld_stream_u4(wr + blk);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
                float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
                float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
                int koff = blk << 3;
                #pragma unroll
                for (int b = 0; b < B_CONST; ++b) {
                    uint4 x8 = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * H + koff));
                    const __half2* xb2 = reinterpret_cast<const __half2*>(&x8);
                    float2 x0 = __half22float2(xb2[0]), x1 = __half22float2(xb2[1]);
                    float2 x2 = __half22float2(xb2[2]), x3 = __half22float2(xb2[3]);
                    acc[b] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                             fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[b]))))))));
                }
            }
        } else {
            const uint4* wr = reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(w_data) + (size_t)row * H);
            for (int blk = lane; blk < (H >> 4); blk += 32) {
                uint4 w16 = ld_stream_u4(wr + blk);
                int koff = blk << 4;
                // Process 8 FP8 weights at a time in half2 (4 regs vs 16 regs for float2 wf[8]) -> higher occupancy at B=5..8!
                __half2 wh[4];
                auto accum8_u = [&](uint32_t p0, uint32_t p1, int k_sub) {
                    wh[0] = cvt_e4m3x2_to_half2(static_cast<uint16_t>(p0 & 0xFFFFu));
                    wh[1] = cvt_e4m3x2_to_half2(static_cast<uint16_t>(p0 >> 16));
                    wh[2] = cvt_e4m3x2_to_half2(static_cast<uint16_t>(p1 & 0xFFFFu));
                    wh[3] = cvt_e4m3x2_to_half2(static_cast<uint16_t>(p1 >> 16));
                    #pragma unroll
                    for (int b = 0; b < B_CONST; ++b) {
                        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * H + k_sub));
                        const __half2* xb = reinterpret_cast<const __half2*>(&xv);
                        __half2 s0 = __hmul2(wh[0], xb[0]);
                        __half2 s1 = __hmul2(wh[1], xb[1]);
                        s0 = __hfma2(wh[2], xb[2], s0);
                        s1 = __hfma2(wh[3], xb[3], s1);
                        float2 f = __half22float2(__hadd2(s0, s1));
                        acc[b] += f.x + f.y;
                    }
                };
                accum8_u(w16.x, w16.y, koff);
                accum8_u(w16.z, w16.w, koff + 8);
            }
        }

        float rsc = IS_FP8 ? row_scales[row] : 1.0f;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float v = softcap(warp_sum(acc[b]) * rsc, LOGIT_SOFTCAP);
            if (lane == 0) {
                if constexpr (WRITE_LOGITS) out_logits[(size_t)b * UNPADDED_VOCAB + row] = v;
                if (v > best_v[b]) { best_v[b] = v; best_i[b] = row; }
            }
        }
    }

    __shared__ float sm_v[4];
    __shared__ int32_t sm_i[4];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        if (lane == 0) { sm_v[warp] = best_v[b]; sm_i[warp] = best_i[b]; }
        __syncthreads();
        if (warp == 0 && lane == 0) {
            float bv = sm_v[0];
            int32_t bi = sm_i[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) { bv = sm_v[w]; bi = sm_i[w]; }
            }
            block_max_val[(size_t)b * LM_BLOCKS + bid] = bv;
            block_max_idx[(size_t)b * LM_BLOCKS + bid] = bi;
        }
        __syncthreads();
    }
    pdl_trigger();
}

// Zero-Tail-Waste Half-Warp B=1 FP8 Unembed [200058, 2304] (16 threads/row, 8 rows/CTA, 144/16 = 9 EXACT iters!)
template <bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
unembed_softcap_fp8_b1_kernel(
    const void* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    float* __restrict__ out_logits,
    float* __restrict__ block_max_val,
    int32_t* __restrict__ block_max_idx) {
    int bid = blockIdx.x;
    int hw = threadIdx.x >> 4;   // 0..7 (8 rows/CTA)
    int lane = threadIdx.x & 15; // 0..15 (144/16 = 9 EXACT iters, 0% tail waste!)

    pdl_wait();

    float best_v = -1e30f;
    int32_t best_i = 0;

    int stride = LM_BLOCKS * 8;
    for (int row = bid * 8 + hw; row < UNPADDED_VOCAB; row += stride) {
        const uint4* wr = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_data) + (size_t)row * H);
        float acc = 0.0f;
        #pragma unroll
        for (int blk = lane; blk < (H >> 4); blk += 16) {
            uint4 w16 = ld_stream_u4(wr + blk);
            const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (blk << 4));
            uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 p0 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.x & 0xFFFFu)), xb0[0]);
            __half2 p1 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.x >> 16)), xb0[1]);
            p0 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.y & 0xFFFFu)), xb0[2], p0);
            p1 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.y >> 16)), xb0[3], p1);
            p0 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.z & 0xFFFFu)), xb1[0], p0);
            p1 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.z >> 16)), xb1[1], p1);
            p0 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.w & 0xFFFFu)), xb1[2], p0);
            p1 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.w >> 16)), xb1[3], p1);
            float2 pf = __half22float2(__hadd2(p0, p1));
            acc += pf.x + pf.y;
        }
        float v = softcap(half_warp_sum(acc) * __ldg(row_scales + row), LOGIT_SOFTCAP);
        if (lane == 0) {
            if constexpr (WRITE_LOGITS) out_logits[row] = v;
            if (v > best_v || (v == best_v && row < best_i)) { best_v = v; best_i = row; }
        }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) { sm_v[hw] = best_v; sm_i[hw] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sm_v[0];
        int32_t bi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) { bv = sm_v[w]; bi = sm_i[w]; }
        }
        block_max_val[bid] = bv;
        block_max_idx[bid] = bi;
    }
    pdl_trigger();
}

// Blackwell Tensor Core 4-Warp Split-K Batched FP8 Unembed [200058, 2304] + Softcap(30.0) (B=2..8)
template <int B_CONST, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
unembed_softcap_tc_kernel(
    const void* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,       // [B_CONST, H]
    float* __restrict__ out_logits,       // optional [B_CONST, UNPADDED_VOCAB]
    float* __restrict__ block_max_val,    // [B_CONST, LM_BLOCKS]
    int32_t* __restrict__ block_max_idx) {// [B_CONST, LM_BLOCKS]
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int n_tiles = (UNPADDED_VOCAB + 15) >> 4;
    int r_loc = tid >> 3;
    int b_loc = tid & 7;

    pdl_wait();

    __shared__ float sm[4][16][8];
    __shared__ float sm_bv[16][8];
    __shared__ int32_t sm_bi[16][8];

    float my_bv = -1e30f;
    int32_t my_bi = 0;

    for (int tile = bid; tile < n_tiles; tile += LM_BLOCKS) {
        int row_base = tile << 4;
        int r0 = row_base + g;
        int r1 = r0 + 8;
        bool v0 = (r0 < UNPADDED_VOCAB);
        bool v1 = (r1 < UNPADDED_VOCAB);

        const uint4* wr0 = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(w_data) + (size_t)(v0 ? r0 : 0) * H);
        const uint4* wr1 = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(w_data) + (size_t)(v1 ? r1 : 0) * H);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int base_c = warp * 4; base_c < (H >> 4); base_c += 16) {
            int c = base_c + t;
            uint4 raw0 = v0 ? ld_stream_u4(wr0 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw1 = v1 ? ld_stream_u4(wr1 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0;
            if (g < B_CONST) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)g * H + (c << 4));
                xq0 = __ldg(xp + 0); xq1 = __ldg(xp + 1);
            }
            ink2_mma_fp8_chunk16(d0, d1, d2, d3, raw0, raw1, xq0, xq1);
        }

        sm[warp][g][t * 2 + 0] = d0;
        sm[warp][g][t * 2 + 1] = d1;
        sm[warp][g + 8][t * 2 + 0] = d2;
        sm[warp][g + 8][t * 2 + 1] = d3;
        __syncthreads();

        int out_row = row_base + r_loc;
        if (b_loc < B_CONST && out_row < UNPADDED_VOCAB) {
            float rsc = __ldg(row_scales + out_row);
            float raw_v = (sm[0][r_loc][b_loc] + sm[1][r_loc][b_loc] + sm[2][r_loc][b_loc] + sm[3][r_loc][b_loc]) * rsc;
            float v = softcap(raw_v, LOGIT_SOFTCAP);
            if constexpr (WRITE_LOGITS) out_logits[(size_t)b_loc * UNPADDED_VOCAB + out_row] = v;
            if (v > my_bv || (v == my_bv && out_row < my_bi)) { my_bv = v; my_bi = out_row; }
        }
        __syncthreads();
    }

    sm_bv[r_loc][b_loc] = my_bv;
    sm_bi[r_loc][b_loc] = my_bi;
    __syncthreads();

    if (tid < B_CONST) {
        int b = tid;
        float bv = sm_bv[0][b];
        int32_t bi = sm_bi[0][b];
        #pragma unroll
        for (int r = 1; r < 16; ++r) {
            if (sm_bv[r][b] > bv || (sm_bv[r][b] == bv && sm_bi[r][b] < bi)) {
                bv = sm_bv[r][b];
                bi = sm_bi[r][b];
            }
        }
        block_max_val[(size_t)b * LM_BLOCKS + bid] = bv;
        block_max_idx[(size_t)b * LM_BLOCKS + bid] = bi;
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(1024)
argmax_or_stoch_fast_kernel(
    const float* __restrict__ bv,
    const int32_t* __restrict__ bi,
    const float* __restrict__ logits, // optional [B, UNPADDED_VOCAB]
    const SampleConfig* __restrict__ cfg,
    const int32_t* __restrict__ d_pos,
    int32_t* __restrict__ out_tokens) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float best_v = bv[(size_t)b * LM_BLOCKS + tid];
    int32_t best_i = bi[(size_t)b * LM_BLOCKS + tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[32];
    __shared__ int32_t sm_i[32];
    __shared__ float s_max_l, s_tau;
    __shared__ int32_t s_argmax;
    __shared__ unsigned long long hist_sum[256];
    __shared__ uint32_t hist_cnt[256];

    if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float gv = sm_v[lane];
        int32_t gi = sm_i[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, gv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off);
            if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
        if (lane == 0) { s_max_l = gv; s_argmax = gi; }
    }
    __syncthreads();

    if (cfg == nullptr || logits == nullptr || cfg->inv_temp <= 0.0f || cfg->top_k == 1) {
        if (tid == 0) out_tokens[b] = s_argmax;
        return;
    }

    const float* lb = logits + (size_t)b * UNPADDED_VOCAB;
    float max_l = s_max_l;
    float inv_t = cfg->inv_temp;
    float top_p = cfg->top_p;
    int32_t top_k = cfg->top_k;
    int32_t pos = d_pos ? (*d_pos + b) : b;

    constexpr float HIST_RANGE = 20.0f;
    constexpr float HIST_SCALE = 256.0f / HIST_RANGE;
    if ((top_p > 0.0f && top_p < 0.9999f) || top_k > 0) {
        if (tid < 256) { hist_sum[tid] = 0ULL; hist_cnt[tid] = 0u; }
        __syncthreads();
        for (int i = tid; i < UNPADDED_VOCAB; i += 1024) {
            float d = (max_l - lb[i]) * inv_t;
            if (d < HIST_RANGE) {
                int bin = max(0, min(255, (int)(d * HIST_SCALE)));
                atomicAdd(&hist_sum[bin], (unsigned long long)(__expf(-d) * 16777216.0f + 0.5f));
                atomicAdd(&hist_cnt[bin], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            double total_z = 0.0;
            for (int k = 0; k < 256; ++k) total_z += (double)hist_sum[k];
            double cum_z = 0.0;
            uint32_t cum_c = 0u;
            int cut_bin = 255;
            double target_z = (top_p > 0.0f && top_p < 1.0f) ? ((double)top_p * total_z) : total_z;
            for (int k = 0; k < 256; ++k) {
                cum_z += (double)hist_sum[k];
                cum_c += hist_cnt[k];
                if ((top_p > 0.0f && top_p < 0.9999f && cum_z >= target_z) ||
                    (top_k > 0 && cum_c >= (uint32_t)top_k)) { cut_bin = k; break; }
            }
            s_tau = max_l - ((float)(cut_bin + 1) / HIST_SCALE) / inv_t;
        }
        __syncthreads();
    } else {
        if (tid == 0) s_tau = max_l - HIST_RANGE / inv_t;
        __syncthreads();
    }

    float tau = s_tau;
    float best_s = -1e30f;
    int32_t best_t = s_argmax;
    uint64_t bseed = cfg->seed ^ ((uint64_t)(uint32_t)pos * 0x9e3779b97f4a7c15ULL);
    for (int i = tid; i < UNPADDED_VOCAB; i += 1024) {
        float lv = lb[i];
        if (lv >= tau) {
            uint64_t h = splitmix64(bseed ^ ((uint64_t)(uint32_t)i * 0xbf58476d1ce4e5b9ULL));
            float u = fmaxf(u64_to_u01(h), 1e-7f);
            float sc = (lv - max_l) * inv_t + (-logf(-logf(u)));
            if (sc > best_s) { best_s = sc; best_t = i; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float os = __shfl_xor_sync(0xffffffffu, best_s, off);
        int32_t ot = __shfl_xor_sync(0xffffffffu, best_t, off);
        if (os > best_s || (os == best_s && ot < best_t)) { best_s = os; best_t = ot; }
    }
    if (lane == 0) { sm_v[warp] = best_s; sm_i[warp] = best_t; }
    __syncthreads();
    if (warp == 0) {
        float bs = sm_v[lane];
        int32_t bt = sm_i[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_xor_sync(0xffffffffu, bs, off);
            int32_t ot = __shfl_xor_sync(0xffffffffu, bt, off);
            if (os > bs || (os == bs && ot < bt)) { bs = os; bt = ot; }
        }
        if (lane == 0) out_tokens[b] = bt;
    }
}

// Exact Leviathan/Chen Stochastic Rejection Sampling (100% lossless distribution at T > 0!)
// Handles both DSpark pruned/full draft_probs and Prompt-Lookup delta distributions!
__global__ void __launch_bounds__(1024)
spec_verify_stoch_kernel(
    const float* __restrict__ target_logits,   // [B, UNPADDED_VOCAB]
    const float* __restrict__ blk_max_val,     // [B, LM_BLOCKS]
    const int32_t* __restrict__ blk_max_idx,   // [B, LM_BLOCKS]
    const int32_t* __restrict__ draft_tokens,  // [B - 1]
    const float* __restrict__ draft_probs,     // [B - 1, Vd]
    const float* __restrict__ draft_q_sel,     // [B - 1]
    const int32_t* __restrict__ inv_draft_lut, // optional [UNPADDED_VOCAB] -> draft idx or -1
    const int32_t* __restrict__ d_draft_is_delta,
    int Vd,
    int B,
    const SampleConfig* __restrict__ cfg,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ out_accepted,
    int32_t* __restrict__ out_num_accepted,
    int32_t* __restrict__ d_next_anchor) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float sm_v[32];
    __shared__ int32_t sm_i[32];
    __shared__ unsigned long long hist_sum[256];
    __shared__ uint32_t hist_cnt[256];
    __shared__ float s_max_l, s_tau, s_inv_z;
    __shared__ int32_t s_argmax, s_accept, s_picked;

    const int32_t base_pos = *d_pos;
    const float inv_t = cfg->inv_temp;
    const float top_p = cfg->top_p;
    const int32_t top_k = cfg->top_k;
    const bool is_delta = (d_draft_is_delta != nullptr && *d_draft_is_delta != 0);
    constexpr float HIST_RANGE = 20.0f;
    constexpr float HIST_SCALE = 256.0f / HIST_RANGE;

    for (int step = 0; step < B; ++step) {
        const float* lb = target_logits + (size_t)step * UNPADDED_VOCAB;

        // 1. Reduce max logit for step
        float bv = blk_max_val[(size_t)step * LM_BLOCKS + tid];
        int32_t bi = blk_max_idx[(size_t)step * LM_BLOCKS + tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float gv = sm_v[lane]; int32_t gi = sm_i[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, gv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) { s_max_l = gv; s_argmax = gi; }
        }
        __syncthreads();
        float max_l = s_max_l;

        // 2. Compute top-p/top-k threshold tau
        if ((top_p > 0.0f && top_p < 0.9999f) || top_k > 0) {
            if (tid < 256) { hist_sum[tid] = 0ULL; hist_cnt[tid] = 0u; }
            __syncthreads();
            for (int i = tid; i < UNPADDED_VOCAB; i += 1024) {
                float d = (max_l - lb[i]) * inv_t;
                if (d < HIST_RANGE) {
                    int bin = max(0, min(255, (int)(d * HIST_SCALE)));
                    atomicAdd(&hist_sum[bin], (unsigned long long)(__expf(-d) * 16777216.0f + 0.5f));
                    atomicAdd(&hist_cnt[bin], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                double total_z = 0.0;
                for (int k = 0; k < 256; ++k) total_z += (double)hist_sum[k];
                double cum_z = 0.0;
                uint32_t cum_c = 0u;
                int cut_bin = 255;
                double target_z = (top_p > 0.0f && top_p < 1.0f) ? ((double)top_p * total_z) : total_z;
                for (int k = 0; k < 256; ++k) {
                    cum_z += (double)hist_sum[k];
                    cum_c += hist_cnt[k];
                    if ((top_p > 0.0f && top_p < 0.9999f && cum_z >= target_z) ||
                        (top_k > 0 && cum_c >= (uint32_t)top_k)) { cut_bin = k; break; }
                }
                s_tau = max_l - ((float)(cut_bin + 1) / HIST_SCALE) / inv_t;
            }
            __syncthreads();
        } else {
            if (tid == 0) s_tau = max_l - HIST_RANGE / inv_t;
            __syncthreads();
        }

        // 3. Exact partition function Z over filtered target distribution p(x)
        float tau = s_tau;
        float loc_z = 0.0f;
        for (int i = tid; i < UNPADDED_VOCAB; i += 1024) {
            float lv = lb[i];
            if (lv >= tau) loc_z += __expf((lv - max_l) * inv_t);
        }
        loc_z = warp_sum(loc_z);
        if (lane == 0) sm_v[warp] = loc_z;
        __syncthreads();
        if (warp == 0) {
            float tot_z = warp_sum(sm_v[lane]);
            if (lane == 0) s_inv_z = (tot_z > 0.0f) ? (1.0f / tot_z) : 0.0f;
        }
        __syncthreads();
        float inv_z = s_inv_z;

        uint64_t step_seed = cfg->seed ^ ((uint64_t)(uint32_t)(base_pos + step) * 0x9e3779b97f4a7c15ULL);

        // 4. If step < B - 1: Leviathan/Chen accept test r < p(d_step) / q(d_step)
        if (step < B - 1) {
            int32_t dtok = draft_tokens[step];
            if (tid == 0) {
                float lv = (dtok >= 0 && dtok < UNPADDED_VOCAB) ? lb[dtok] : -1e30f;
                float p_d = (lv >= tau) ? (__expf((lv - max_l) * inv_t) * inv_z) : 0.0f;
                float q_d = is_delta ? 1.0f : draft_q_sel[step];
                float r = u64_to_u01(splitmix64(step_seed ^ 0xA5A55A5A12345678ULL));
                bool acc = (q_d > 0.0f) && (p_d >= q_d || r * q_d < p_d);
                s_accept = acc ? 1 : 0;
                if (acc) out_accepted[step] = dtok;
            }
            __syncthreads();
            if (s_accept != 0) continue;

            // Rejected! Sample from exact residual distribution norm(max(0, p(x) - q(x))) via Gumbel-max!
            const float* q_row = (!is_delta && draft_probs != nullptr) ? (draft_probs + (size_t)step * Vd) : nullptr;
            float best_s = -1e30f;
            int32_t best_t = s_argmax;
            for (int i = tid; i < UNPADDED_VOCAB; i += 1024) {
                float lv = lb[i];
                if (lv >= tau) {
                    float px = __expf((lv - max_l) * inv_t) * inv_z;
                    float qx = 0.0f;
                    if (is_delta) {
                        qx = (i == dtok) ? 1.0f : 0.0f;
                    } else if (q_row != nullptr) {
                        int32_t di = inv_draft_lut ? inv_draft_lut[i] : ((i < Vd) ? i : -1);
                        if (di >= 0) qx = q_row[di];
                    }
                    float res = px - qx;
                    if (res > 1e-12f) {
                        uint64_t h = splitmix64(step_seed ^ ((uint64_t)(uint32_t)i * 0xbf58476d1ce4e5b9ULL));
                        float u = fmaxf(u64_to_u01(h), 1e-7f);
                        float sc = logf(res) + (-logf(-logf(u)));
                        if (sc > best_s) { best_s = sc; best_t = i; }
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float os = __shfl_xor_sync(0xffffffffu, best_s, off);
                int32_t ot = __shfl_xor_sync(0xffffffffu, best_t, off);
                if (os > best_s || (os == best_s && ot < best_t)) { best_s = os; best_t = ot; }
            }
            if (lane == 0) { sm_v[warp] = best_s; sm_i[warp] = best_t; }
            __syncthreads();
            if (warp == 0) {
                float bs = sm_v[lane]; int32_t bt = sm_i[lane];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float os = __shfl_xor_sync(0xffffffffu, bs, off);
                    int32_t ot = __shfl_xor_sync(0xffffffffu, bt, off);
                    if (os > bs || (os == bs && ot < bt)) { bs = os; bt = ot; }
                }
                if (lane == 0) s_picked = bt;
            }
            __syncthreads();
            if (tid == 0) {
                out_accepted[step] = s_picked;
                int n_acc = step + 1;
                *out_num_accepted = n_acc;
                *d_pos = base_pos + n_acc;
                *d_next_anchor = s_picked;
            }
            return;
        }

        // 5. All B-1 drafts accepted! Sample exact bonus token from p_{B-1}(x)!
        float best_s = -1e30f;
        int32_t best_t = s_argmax;
        for (int i = tid; i < UNPADDED_VOCAB; i += 1024) {
            float lv = lb[i];
            if (lv >= tau) {
                uint64_t h = splitmix64(step_seed ^ ((uint64_t)(uint32_t)i * 0xbf58476d1ce4e5b9ULL));
                float u = fmaxf(u64_to_u01(h), 1e-7f);
                float sc = (lv - max_l) * inv_t + (-logf(-logf(u)));
                if (sc > best_s) { best_s = sc; best_t = i; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_xor_sync(0xffffffffu, best_s, off);
            int32_t ot = __shfl_xor_sync(0xffffffffu, best_t, off);
            if (os > best_s || (os == best_s && ot < best_t)) { best_s = os; best_t = ot; }
        }
        if (lane == 0) { sm_v[warp] = best_s; sm_i[warp] = best_t; }
        __syncthreads();
        if (warp == 0) {
            float bs = sm_v[lane]; int32_t bt = sm_i[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float os = __shfl_xor_sync(0xffffffffu, bs, off);
                int32_t ot = __shfl_xor_sync(0xffffffffu, bt, off);
                if (os > bs || (os == bs && ot < bt)) { bs = os; bt = ot; }
            }
            if (lane == 0) s_picked = bt;
        }
        __syncthreads();
        if (tid == 0) {
            out_accepted[B - 1] = s_picked;
            *out_num_accepted = B;
            *d_pos = base_pos + B;
            *d_next_anchor = s_picked;
        }
    }
}

__global__ void set_pos_kernel(int32_t* d_pos, int32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_pos = val;
}

// GPU-side conditional SConv state rollback inside CUDA Graph (eliminates host branch + post-sync D2D copy!)
__global__ void __launch_bounds__(256)
rollback_conv_if_needed_kernel(
    uint4* __restrict__ conv_base,
    const uint4* __restrict__ conv_hist_base,
    const int32_t* __restrict__ d_num_acc,
    int32_t batch_b,
    size_t conv_total_u4) {
    int32_t n_acc = *d_num_acc;
    if (n_acc >= batch_b || n_acc < 1) return;
    const uint4* src = conv_hist_base + (size_t)(n_acc - 1) * conv_total_u4;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < conv_total_u4; i += stride) {
        conv_base[i] = src[i];
    }
}

} // namespace ink2

extern "C" {

void ink2_set_pos(int32_t* d_pos, int32_t val, void* stream) {
    ink2::set_pos_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(d_pos, val);
}

void ink2_rollback_conv_if_needed(
    void* conv_base, const void* conv_hist_base, const int32_t* d_num_acc,
    int32_t batch_b, size_t conv_total_bytes, void* stream) {
    size_t u4_cnt = conv_total_bytes >> 4;
    int blocks = (int)((u4_cnt + 255) / 256);
    if (blocks > 512) blocks = 512;
    ink2::rollback_conv_if_needed_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint4*>(conv_base),
        static_cast<const uint4*>(conv_hist_base),
        d_num_acc, batch_b, u4_cnt);
}

void ink2_embed_norm(
    const void* embed, const void* norm_w, const int32_t* tokens, float* out, int32_t B, void* stream) {
    ink2::embed_norm_kernel<<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(embed), static_cast<const __nv_bfloat16*>(norm_w), tokens, out);
}

void ink2_rmsnorm_f16(
    const float* x, const void* norm_w, void* out_h, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B == 1) {
        llm5090::launch_pdl(ink2::rmsnorm_f16_kernel, dim3(1), 256, s,
            x, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h));
    } else {
        ink2::rmsnorm_f16_kernel<<<B, 256, 0, s>>>(
            x, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h));
    }
}

void ink2_attn_res(
    const float* block_states, int32_t n_blocks, int32_t block_stride_tokens,
    const float* partial, const float* queries, int32_t num_queries,
    float* out, int32_t B, void* stream) {
    ink2::dispatch_attn_res_exact(
        block_states, n_blocks, block_stride_tokens, partial, queries, num_queries,
        out, nullptr, nullptr, B, static_cast<cudaStream_t>(stream));
}

void ink2_attn_res_norm_f16(
    const float* block_states, int32_t n_blocks, int32_t block_stride_tokens,
    const float* partial, const float* query, const void* norm_w,
    void* out_h, int32_t B, void* stream) {
    ink2::dispatch_attn_res_exact(
        block_states, n_blocks, block_stride_tokens, partial, query, 1,
        nullptr, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h),
        B, static_cast<cudaStream_t>(stream));
}

void ink2_attn_res_norm_f32_f16(
    const float* block_states, int32_t n_blocks, int32_t block_stride_tokens,
    const float* partial, const float* query, const void* norm_w,
    float* out_f32, void* out_h, int32_t B, void* stream) {
    ink2::dispatch_attn_res_exact(
        block_states, n_blocks, block_stride_tokens, partial, query, 1,
        out_f32, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h),
        B, static_cast<cudaStream_t>(stream));
}

void ink2_message_gate_qkv_norm_f16(
    const float* hq, const float* hk, const float* hv,
    const float* mq, const float* mk, const float* mv,
    const void* wdn_q, const void* wfg_q, const void* wgn_q, const void* nw_q,
    const void* wdn_k, const void* wfg_k, const void* wgn_k, const void* nw_k,
    const void* wdn_v, const void* wfg_v, const void* wgn_v, const void* nw_v,
    void* scratch_bf16, float* scratch_z, float* scratch_out,
    void* oq_h, void* ok_h, void* ov_h, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    __nv_bfloat16* hmn = static_cast<__nv_bfloat16*>(scratch_bf16);
    const __nv_bfloat16* dq = static_cast<const __nv_bfloat16*>(wdn_q);
    const __nv_bfloat16* dk = static_cast<const __nv_bfloat16*>(wdn_k);
    const __nv_bfloat16* dv = static_cast<const __nv_bfloat16*>(wdn_v);
    if (B <= 8) {
        llm5090::launch_pdl(ink2::mg_qkv_stage1_kernel, dim3(B, 3), 256, s, hq, hk, hv, mq, mk, mv, hmn);
        switch (B) {
            case 1: llm5090::launch_pdl(ink2::mg_qkv_stage2_batched_kernel<1>, dim3(ink2::GATE_RANK, 3), 96, s, dq, dk, dv, hmn, scratch_z); break;
            case 2: llm5090::launch_pdl(ink2::mg_qkv_stage2_batched_kernel<2>, dim3(ink2::GATE_RANK, 3), 96, s, dq, dk, dv, hmn, scratch_z); break;
            case 3: llm5090::launch_pdl(ink2::mg_qkv_stage2_batched_kernel<3>, dim3(ink2::GATE_RANK, 3), 96, s, dq, dk, dv, hmn, scratch_z); break;
            case 4: llm5090::launch_pdl(ink2::mg_qkv_stage2_batched_kernel<4>, dim3(ink2::GATE_RANK, 3), 96, s, dq, dk, dv, hmn, scratch_z); break;
            case 5: llm5090::launch_pdl(ink2::mg_qkv_stage2_batched_kernel<5>, dim3(ink2::GATE_RANK, 3), 96, s, dq, dk, dv, hmn, scratch_z); break;
            case 6: llm5090::launch_pdl(ink2::mg_qkv_stage2_batched_kernel<6>, dim3(ink2::GATE_RANK, 3), 96, s, dq, dk, dv, hmn, scratch_z); break;
            case 7: llm5090::launch_pdl(ink2::mg_qkv_stage2_batched_kernel<7>, dim3(ink2::GATE_RANK, 3), 96, s, dq, dk, dv, hmn, scratch_z); break;
            case 8: llm5090::launch_pdl(ink2::mg_qkv_stage2_batched_kernel<8>, dim3(ink2::GATE_RANK, 3), 96, s, dq, dk, dv, hmn, scratch_z); break;
        }
        llm5090::launch_pdl(ink2::mg_qkv_stage3_kernel, dim3((ink2::H + 63) / 64, 3 * B), 64, s,
            hq, hk, hv, mq, mk, mv,
            static_cast<const __nv_bfloat16*>(wfg_q), static_cast<const __nv_bfloat16*>(wgn_q),
            static_cast<const __nv_bfloat16*>(wfg_k), static_cast<const __nv_bfloat16*>(wgn_k),
            static_cast<const __nv_bfloat16*>(wfg_v), static_cast<const __nv_bfloat16*>(wgn_v),
            scratch_z, scratch_out, B);
        llm5090::launch_pdl(ink2::rmsnorm_qkv_f16_kernel, dim3(3 * B), 256, s,
            scratch_out,
            static_cast<const __nv_bfloat16*>(nw_q),
            static_cast<const __nv_bfloat16*>(nw_k),
            static_cast<const __nv_bfloat16*>(nw_v),
            static_cast<__half*>(oq_h), static_cast<__half*>(ok_h), static_cast<__half*>(ov_h), B);
    } else {
        ink2::mg_qkv_stage1_kernel<<<dim3(B, 3), 256, 0, s>>>(hq, hk, hv, mq, mk, mv, hmn);
        ink2::mg_qkv_stage2_kernel<<<dim3(ink2::GATE_RANK / 4, 3 * B), 128, 0, s>>>(dq, dk, dv, hmn, scratch_z, B);
        ink2::mg_qkv_stage3_kernel<<<dim3((ink2::H + 63) / 64, 3 * B), 64, 0, s>>>(
            hq, hk, hv, mq, mk, mv,
            static_cast<const __nv_bfloat16*>(wfg_q), static_cast<const __nv_bfloat16*>(wgn_q),
            static_cast<const __nv_bfloat16*>(wfg_k), static_cast<const __nv_bfloat16*>(wgn_k),
            static_cast<const __nv_bfloat16*>(wfg_v), static_cast<const __nv_bfloat16*>(wgn_v),
            scratch_z, scratch_out, B);
        ink2::rmsnorm_qkv_f16_kernel<<<3 * B, 256, 0, s>>>(
            scratch_out,
            static_cast<const __nv_bfloat16*>(nw_q),
            static_cast<const __nv_bfloat16*>(nw_k),
            static_cast<const __nv_bfloat16*>(nw_v),
            static_cast<__half*>(oq_h), static_cast<__half*>(ok_h), static_cast<__half*>(ov_h), B);
    }
}

void ink2_message_gate_norm_f16(
    const float* h_in, const float* m_in,
    const void* w_dn, const void* w_fg, const void* w_gn, const void* norm_w,
    void* scratch_bf16, float* scratch_z, float* scratch_out,
    void* out_h, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    __nv_bfloat16* hn = static_cast<__nv_bfloat16*>(scratch_bf16);
    __nv_bfloat16* mn = hn + (size_t)B * ink2::H;
    const __nv_bfloat16* wd = static_cast<const __nv_bfloat16*>(w_dn);
    if (B <= 8) {
        llm5090::launch_pdl(ink2::mg_stage1_norm_pair_kernel, dim3(B), 256, s, h_in, m_in, hn, mn);
        switch (B) {
            case 1: llm5090::launch_pdl(ink2::mg_stage2_down_batched_kernel<1>, dim3(ink2::GATE_RANK), 96, s, wd, hn, mn, scratch_z); break;
            case 2: llm5090::launch_pdl(ink2::mg_stage2_down_batched_kernel<2>, dim3(ink2::GATE_RANK), 96, s, wd, hn, mn, scratch_z); break;
            case 3: llm5090::launch_pdl(ink2::mg_stage2_down_batched_kernel<3>, dim3(ink2::GATE_RANK), 96, s, wd, hn, mn, scratch_z); break;
            case 4: llm5090::launch_pdl(ink2::mg_stage2_down_batched_kernel<4>, dim3(ink2::GATE_RANK), 96, s, wd, hn, mn, scratch_z); break;
            case 5: llm5090::launch_pdl(ink2::mg_stage2_down_batched_kernel<5>, dim3(ink2::GATE_RANK), 96, s, wd, hn, mn, scratch_z); break;
            case 6: llm5090::launch_pdl(ink2::mg_stage2_down_batched_kernel<6>, dim3(ink2::GATE_RANK), 96, s, wd, hn, mn, scratch_z); break;
            case 7: llm5090::launch_pdl(ink2::mg_stage2_down_batched_kernel<7>, dim3(ink2::GATE_RANK), 96, s, wd, hn, mn, scratch_z); break;
            case 8: llm5090::launch_pdl(ink2::mg_stage2_down_batched_kernel<8>, dim3(ink2::GATE_RANK), 96, s, wd, hn, mn, scratch_z); break;
        }
        llm5090::launch_pdl(ink2::mg_stage3_up_blend_kernel, dim3((ink2::H + 63) / 64, B), 64, s,
            h_in, m_in, static_cast<const __nv_bfloat16*>(w_fg),
            static_cast<const __nv_bfloat16*>(w_gn), scratch_z, scratch_out);
        llm5090::launch_pdl(ink2::rmsnorm_f16_kernel, dim3(B), 256, s,
            scratch_out, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h));
    } else {
        ink2::mg_stage1_norm_pair_kernel<<<B, 256, 0, s>>>(h_in, m_in, hn, mn);
        ink2::mg_stage2_down_kernel<<<dim3(ink2::GATE_RANK / 4, B), 128, 0, s>>>(wd, hn, mn, scratch_z);
        ink2::mg_stage3_up_blend_kernel<<<dim3((ink2::H + 63) / 64, B), 64, 0, s>>>(
            h_in, m_in, static_cast<const __nv_bfloat16*>(w_fg),
            static_cast<const __nv_bfloat16*>(w_gn), scratch_z, scratch_out);
        ink2::rmsnorm_f16_kernel<<<B, 256, 0, s>>>(
            scratch_out, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h));
    }
}

extern "C" void le5090_launch_prefill_gemm_h(const llm5090::LinearWeight* w, const void* x_h, float* y, void* w_f16_scratch, int32_t B, void* stream);

void ink2_linear_h(
    const llm5090::LinearWeight* w, const void* x_h, float* y,
    void* bf16_scratch, void* w_bf16_scratch, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* xh = static_cast<const __half*>(x_h);
    int32_t N = w->rows, K = w->cols;

    if (w->kind == llm5090::WeightKind::FP8 && B >= 32 && w_bf16_scratch != nullptr) {
        le5090_launch_prefill_gemm_h(w, x_h, y, w_bf16_scratch, B, stream);
        return;
    }

    if (B <= 8) {
        if (w->kind == llm5090::WeightKind::FP8) {
            const uint8_t* wd = static_cast<const uint8_t*>(w->data);
            const float* rs = w->row_scales;
            if (B == 1) {
                int grid = (N + 7) / 8;
                llm5090::launch_pdl(ink2::fp8_linear_b1_pdl_kernel, dim3(grid), 128, s, wd, rs, xh, y, N, K);
                return;
            }
            if (K == 3072) {
                int mgrid = (N + 15) / 16;
                switch (B) {
                    case 2: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<2, 3072, 8>, dim3(mgrid), 256, s, wd, rs, xh, y, N); return;
                    case 3: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<3, 3072, 8>, dim3(mgrid), 256, s, wd, rs, xh, y, N); return;
                    case 4: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<4, 3072, 8>, dim3(mgrid), 256, s, wd, rs, xh, y, N); return;
                    case 5: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<5, 3072, 8>, dim3(mgrid), 256, s, wd, rs, xh, y, N); return;
                    case 6: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<6, 3072, 8>, dim3(mgrid), 256, s, wd, rs, xh, y, N); return;
                    case 7: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<7, 3072, 8>, dim3(mgrid), 256, s, wd, rs, xh, y, N); return;
                    case 8: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<8, 3072, 8>, dim3(mgrid), 256, s, wd, rs, xh, y, N); return;
                }
            } else if (K == 2304) {
                int mgrid = (N + 15) / 16;
                switch (B) {
                    case 2: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<2, 2304, 6>, dim3(mgrid), 192, s, wd, rs, xh, y, N); return;
                    case 3: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<3, 2304, 6>, dim3(mgrid), 192, s, wd, rs, xh, y, N); return;
                    case 4: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<4, 2304, 6>, dim3(mgrid), 192, s, wd, rs, xh, y, N); return;
                    case 5: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<5, 2304, 6>, dim3(mgrid), 192, s, wd, rs, xh, y, N); return;
                    case 6: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<6, 2304, 6>, dim3(mgrid), 192, s, wd, rs, xh, y, N); return;
                    case 7: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<7, 2304, 6>, dim3(mgrid), 192, s, wd, rs, xh, y, N); return;
                    case 8: llm5090::launch_pdl(ink2::fp8_linear_mma_kernel<8, 2304, 6>, dim3(mgrid), 192, s, wd, rs, xh, y, N); return;
                }
            }
        }
        const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w->data);
        int grid = (N + 3) / 4;
        switch (B) {
            case 1: llm5090::launch_pdl(ink2::bf16_linear_h_kernel<1>, dim3(grid), 128, s, wb, xh, y, N, K); break;
            case 2: ink2::bf16_linear_h_kernel<2><<<grid, 128, 0, s>>>(wb, xh, y, N, K); break;
            case 3: ink2::bf16_linear_h_kernel<3><<<grid, 128, 0, s>>>(wb, xh, y, N, K); break;
            case 4: ink2::bf16_linear_h_kernel<4><<<grid, 128, 0, s>>>(wb, xh, y, N, K); break;
            case 5: ink2::bf16_linear_h_kernel<5><<<grid, 128, 0, s>>>(wb, xh, y, N, K); break;
            case 6: ink2::bf16_linear_h_kernel<6><<<grid, 128, 0, s>>>(wb, xh, y, N, K); break;
            case 7: ink2::bf16_linear_h_kernel<7><<<grid, 128, 0, s>>>(wb, xh, y, N, K); break;
            case 8: ink2::bf16_linear_h_kernel<8><<<grid, 128, 0, s>>>(wb, xh, y, N, K); break;
        }
        return;
    }

    // B > 8: cuBLAS BF16 Tensor Core GEMM (dequantizes FP8 -> BF16 scratch on the fly)
    const void* w_bf16 = w->data;
    if (w->kind == llm5090::WeightKind::FP8) {
        size_t total_vec = ((size_t)N * K) >> 1;
        ink2::fp8_dequant_to_bf16_kernel<<<(int)((total_vec + 255) / 256), 256, 0, s>>>(
            static_cast<const uint8_t*>(w->data), w->row_scales,
            static_cast<__nv_bfloat16*>(w_bf16_scratch), N, K);
        w_bf16 = w_bf16_scratch;
    }
    size_t x_elems = (size_t)B * K;
    __nv_bfloat16* x_bf16 = static_cast<__nv_bfloat16*>(bf16_scratch);
    int blocks = (int)((((x_elems + 3) / 4) + 255) / 256);
    ink2::f16_to_bf16_vec_kernel<<<blocks, 256, 0, s>>>(xh, x_bf16, x_elems);
    cublasHandle_t h = ink2::get_cublas(s);
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, B, K,
        &alpha, w_bf16, CUDA_R_16BF, K,
        x_bf16, CUDA_R_16BF, K,
        &beta, y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[ink2] cublasGemmEx failed: %d\n", (int)st);
        std::exit(1);
    }
}

void ink2_bf16_linear_h(
    const void* w, const void* x_h, float* y, void* bf16_scratch,
    int32_t N, int32_t K, int32_t B, void* stream) {
    llm5090::LinearWeight lw{};
    lw.kind = llm5090::WeightKind::BF16;
    lw.rows = N;
    lw.cols = K;
    lw.data = const_cast<void*>(w);
    ink2_linear_h(&lw, x_h, y, bf16_scratch, nullptr, B, stream);
}

void ink2_fused_attn_projs(
    const llm5090::LinearWeight* wq, const llm5090::LinearWeight* wk, const llm5090::LinearWeight* wv,
    const llm5090::LinearWeight* wr, const llm5090::LinearWeight* wg,
    const void* wsink, const void* wk_dyn, const void* wv_dyn,
    const void* xq_h, const void* xk_h, const void* xv_h,
    float* out_q, float* out_k, float* out_v,
    float* out_r, float* out_g, float* out_sink,
    float* out_k_dyn, float* out_v_dyn,
    int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    int total = (wk_dyn != nullptr) ? 8664 : 8600;
    int grid = (total + 3) / 4;
    int grid_tc = (wk_dyn != nullptr) ? 542 : 538; // 536 FP8 CTAs + 2 sink + (2 k_dyn + 2 v_dyn) BF16 TC CTAs!
    const __nv_bfloat16* ws = static_cast<const __nv_bfloat16*>(wsink);
    const __nv_bfloat16* wkd = static_cast<const __nv_bfloat16*>(wk_dyn);
    const __nv_bfloat16* wvd = static_cast<const __nv_bfloat16*>(wv_dyn);
    const __half* xq = static_cast<const __half*>(xq_h);
    const __half* xk = static_cast<const __half*>(xk_h);
    const __half* xv = static_cast<const __half*>(xv_h);
    bool is_fp8 = (wq->kind == llm5090::WeightKind::FP8);
    if (is_fp8) {
        switch (B) {
            case 1: llm5090::launch_pdl(ink2::fused_attn_projs_fp8_b1_kernel, dim3((total + 7) / 8), 128, s, wq->data, wq->row_scales, wk->data, wk->row_scales, wv->data, wv->row_scales, wr->data, wr->row_scales, wg->data, wg->row_scales, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 2: llm5090::launch_pdl(ink2::fused_attn_projs_tc_kernel<2>, dim3(grid_tc), 128, s, wq->data, wq->row_scales, wk->data, wk->row_scales, wv->data, wv->row_scales, wr->data, wr->row_scales, wg->data, wg->row_scales, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 3: llm5090::launch_pdl(ink2::fused_attn_projs_tc_kernel<3>, dim3(grid_tc), 128, s, wq->data, wq->row_scales, wk->data, wk->row_scales, wv->data, wv->row_scales, wr->data, wr->row_scales, wg->data, wg->row_scales, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 4: llm5090::launch_pdl(ink2::fused_attn_projs_tc_kernel<4>, dim3(grid_tc), 128, s, wq->data, wq->row_scales, wk->data, wk->row_scales, wv->data, wv->row_scales, wr->data, wr->row_scales, wg->data, wg->row_scales, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 5: llm5090::launch_pdl(ink2::fused_attn_projs_tc_kernel<5>, dim3(grid_tc), 128, s, wq->data, wq->row_scales, wk->data, wk->row_scales, wv->data, wv->row_scales, wr->data, wr->row_scales, wg->data, wg->row_scales, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 6: llm5090::launch_pdl(ink2::fused_attn_projs_tc_kernel<6>, dim3(grid_tc), 128, s, wq->data, wq->row_scales, wk->data, wk->row_scales, wv->data, wv->row_scales, wr->data, wr->row_scales, wg->data, wg->row_scales, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 7: llm5090::launch_pdl(ink2::fused_attn_projs_tc_kernel<7>, dim3(grid_tc), 128, s, wq->data, wq->row_scales, wk->data, wk->row_scales, wv->data, wv->row_scales, wr->data, wr->row_scales, wg->data, wg->row_scales, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 8: llm5090::launch_pdl(ink2::fused_attn_projs_tc_kernel<8>, dim3(grid_tc), 128, s, wq->data, wq->row_scales, wk->data, wk->row_scales, wv->data, wv->row_scales, wr->data, wr->row_scales, wg->data, wg->row_scales, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
        }
    } else {
        switch (B) {
            case 1: llm5090::launch_pdl(ink2::fused_attn_projs_kernel<1, false>, dim3(grid), 128, s, wq->data, (const float*)nullptr, wk->data, (const float*)nullptr, wv->data, (const float*)nullptr, wr->data, (const float*)nullptr, wg->data, (const float*)nullptr, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 2: llm5090::launch_pdl(ink2::fused_attn_projs_kernel<2, false>, dim3(grid), 128, s, wq->data, (const float*)nullptr, wk->data, (const float*)nullptr, wv->data, (const float*)nullptr, wr->data, (const float*)nullptr, wg->data, (const float*)nullptr, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 3: llm5090::launch_pdl(ink2::fused_attn_projs_kernel<3, false>, dim3(grid), 128, s, wq->data, (const float*)nullptr, wk->data, (const float*)nullptr, wv->data, (const float*)nullptr, wr->data, (const float*)nullptr, wg->data, (const float*)nullptr, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 4: llm5090::launch_pdl(ink2::fused_attn_projs_kernel<4, false>, dim3(grid), 128, s, wq->data, (const float*)nullptr, wk->data, (const float*)nullptr, wv->data, (const float*)nullptr, wr->data, (const float*)nullptr, wg->data, (const float*)nullptr, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 5: llm5090::launch_pdl(ink2::fused_attn_projs_kernel<5, false>, dim3(grid), 128, s, wq->data, (const float*)nullptr, wk->data, (const float*)nullptr, wv->data, (const float*)nullptr, wr->data, (const float*)nullptr, wg->data, (const float*)nullptr, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 6: llm5090::launch_pdl(ink2::fused_attn_projs_kernel<6, false>, dim3(grid), 128, s, wq->data, (const float*)nullptr, wk->data, (const float*)nullptr, wv->data, (const float*)nullptr, wr->data, (const float*)nullptr, wg->data, (const float*)nullptr, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 7: llm5090::launch_pdl(ink2::fused_attn_projs_kernel<7, false>, dim3(grid), 128, s, wq->data, (const float*)nullptr, wk->data, (const float*)nullptr, wv->data, (const float*)nullptr, wr->data, (const float*)nullptr, wg->data, (const float*)nullptr, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
            case 8: llm5090::launch_pdl(ink2::fused_attn_projs_kernel<8, false>, dim3(grid), 128, s, wq->data, (const float*)nullptr, wk->data, (const float*)nullptr, wv->data, (const float*)nullptr, wr->data, (const float*)nullptr, wg->data, (const float*)nullptr, ws, wkd, wvd, xq, xk, xv, out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn); break;
        }
    }
}

void ink2_static_sconv(
    float* x, const void* w_bf16, float* state, float* state_hist, size_t hist_stride_f32,
    int32_t C, int32_t B, void* stream) {
    int grid = (C + 255) / 256;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B == 1) {
        llm5090::launch_pdl(ink2::static_sconv_kernel, dim3(grid), 256, s,
            x, static_cast<const __nv_bfloat16*>(w_bf16), state, state_hist, hist_stride_f32, C, B);
    } else {
        ink2::static_sconv_kernel<<<grid, 256, 0, s>>>(
            x, static_cast<const __nv_bfloat16*>(w_bf16), state, state_hist, hist_stride_f32, C, B);
    }
}

void ink2_dynamic_sconv(
    float* x, const void* sw_bf16, const float* dyn_w, float* state, float* state_hist, size_t hist_stride_f32,
    int32_t B, void* stream) {
    int grid = (ink2::KV_DIM + 255) / 256;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B == 1) {
        llm5090::launch_pdl(ink2::dynamic_sconv_kernel, dim3(grid), 256, s,
            x, static_cast<const __nv_bfloat16*>(sw_bf16), dyn_w, state, state_hist, hist_stride_f32, B);
    } else {
        ink2::dynamic_sconv_kernel<<<grid, 256, 0, s>>>(
            x, static_cast<const __nv_bfloat16*>(sw_bf16), dyn_w, state, state_hist, hist_stride_f32, B);
    }
}

void ink2_prep_qkr_store_kv(
    float* q, const void* q_scale,
    const float* r_in, const void* r_scale, const void* r_proj, float* rel_bias,
    const float* k_in, const float* v_in,
    void* k_cache, void* v_cache, void* k_scale, void* v_scale,
    int32_t kv_fmt, int32_t kv_cap, int32_t is_global, int32_t B,
    const int32_t* d_pos, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    dim3 g(2 * ink2::NUM_HEADS + ink2::NUM_KV_HEADS, B); // 56 CTAs x B in ONE launch!
    const __nv_bfloat16* qs = static_cast<const __nv_bfloat16*>(q_scale);
    const __nv_bfloat16* rs = static_cast<const __nv_bfloat16*>(r_scale);
    const __nv_bfloat16* rp = static_cast<const __nv_bfloat16*>(r_proj);
    if (B <= 8) {
        llm5090::launch_pdl(ink2::prep_qkr_store_kv_fused_kernel, g, 128, s,
            q, qs, r_in, rs, rp, rel_bias, k_in, v_in, k_cache, v_cache, k_scale, v_scale,
            kv_fmt, kv_cap, is_global, d_pos);
    } else {
        ink2::prep_qkr_store_kv_fused_kernel<<<g, 128, 0, s>>>(
            q, qs, r_in, rs, rp, rel_bias, k_in, v_in, k_cache, v_cache, k_scale, v_scale,
            kv_fmt, kv_cap, is_global, d_pos);
    }
}

void ink2_attn_forward(
    const float* q, const float* gate, const float* rel_bias, const float* sink,
    const void* k_cache, const void* v_cache, const void* k_scale, const void* v_scale,
    int32_t kv_fmt, int32_t is_global, float* split_buf, void* out_h,
    int32_t B, const int32_t* d_pos, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    __half* oh = static_cast<__half*>(out_h);
    if (!is_global) {
        if (B <= 8) {
            llm5090::launch_pdl(ink2::attn_swa_splitk_kernel, dim3(ink2::SWA_SPLIT_K, ink2::NUM_KV_HEADS, B), 128, s,
                q, rel_bias, k_cache, v_cache, k_scale, v_scale, kv_fmt, split_buf, d_pos);
            llm5090::launch_pdl(ink2::attn_swa_reduce_kernel, dim3(ink2::NUM_HEADS, B), 128, s,
                split_buf, gate, sink, oh);
        } else {
            ink2::attn_prefill_tiled_kernel<true><<<dim3(ink2::NUM_KV_HEADS, (B + 7) / 8), 256, 0, s>>>(
                q, gate, rel_bias, sink, k_cache, v_cache, k_scale, v_scale, kv_fmt, oh, d_pos, B);
        }
    } else if (B <= 8) {
        llm5090::launch_pdl(ink2::attn_global_splitk_kernel, dim3(ink2::SPLIT_K, ink2::NUM_KV_HEADS, B), 128, s,
            q, rel_bias, k_cache, v_cache, k_scale, v_scale, kv_fmt, split_buf, d_pos);
        llm5090::launch_pdl(ink2::attn_global_reduce_kernel, dim3(ink2::NUM_HEADS, B), 128, s,
            split_buf, gate, sink, oh);
    } else {
        ink2::attn_prefill_tiled_kernel<false><<<dim3(ink2::NUM_KV_HEADS, (B + 7) / 8), 256, 0, s>>>(
            q, gate, rel_bias, sink, k_cache, v_cache, k_scale, v_scale, kv_fmt, oh, d_pos, B);
    }
}

void ink2_moe_router(
    const void* x_h, const void* gate_w, const float* gate_bias,
    float* router_logits, int32_t* topk_ids, float* topk_weights, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* xh = static_cast<const __half*>(x_h);
    const __nv_bfloat16* gw = static_cast<const __nv_bfloat16*>(gate_w);
    if (B <= 8) {
        switch (B) {
            case 1: llm5090::launch_pdl(ink2::moe_router_proj_batched_kernel<1>, dim3(ink2::NUM_EXPERTS), 96, s, xh, gw, router_logits); break;
            case 2: llm5090::launch_pdl(ink2::moe_router_proj_batched_kernel<2>, dim3(ink2::NUM_EXPERTS), 96, s, xh, gw, router_logits); break;
            case 3: llm5090::launch_pdl(ink2::moe_router_proj_batched_kernel<3>, dim3(ink2::NUM_EXPERTS), 96, s, xh, gw, router_logits); break;
            case 4: llm5090::launch_pdl(ink2::moe_router_proj_batched_kernel<4>, dim3(ink2::NUM_EXPERTS), 96, s, xh, gw, router_logits); break;
            case 5: llm5090::launch_pdl(ink2::moe_router_proj_batched_kernel<5>, dim3(ink2::NUM_EXPERTS), 96, s, xh, gw, router_logits); break;
            case 6: llm5090::launch_pdl(ink2::moe_router_proj_batched_kernel<6>, dim3(ink2::NUM_EXPERTS), 96, s, xh, gw, router_logits); break;
            case 7: llm5090::launch_pdl(ink2::moe_router_proj_batched_kernel<7>, dim3(ink2::NUM_EXPERTS), 96, s, xh, gw, router_logits); break;
            case 8: llm5090::launch_pdl(ink2::moe_router_proj_batched_kernel<8>, dim3(ink2::NUM_EXPERTS), 96, s, xh, gw, router_logits); break;
        }
        llm5090::launch_pdl(ink2::moe_router_topk_kernel, dim3(B), 128, s, router_logits, gate_bias, topk_ids, topk_weights);
    } else {
        ink2::moe_router_proj_kernel<<<dim3(ink2::NUM_EXPERTS / 4, B), 128, 0, s>>>(xh, gw, router_logits);
        ink2::moe_router_topk_kernel<<<B, 128, 0, s>>>(router_logits, gate_bias, topk_ids, topk_weights);
    }
}

void ink2_moe_nvfp4(
    const void* w13_data, const uint8_t* w13_scales, const float* w13_factors,
    const void* w2_data, const uint8_t* w2_scales, const float* w2_factors,
    const void* x_h, const int32_t* topk_ids, const float* topk_weights,
    void* inter_h, int32_t* exp_offsets, int32_t* sorted_pairs,
    float* y_out, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint8_t* d13 = static_cast<const uint8_t*>(w13_data);
    const uint8_t* d2 = static_cast<const uint8_t*>(w2_data);
    const __half* xh = static_cast<const __half*>(x_h);
    __half* ih = static_cast<__half*>(inter_h);

    if (B == 1) {
        dim3 g1((ink2::INTER + 15) / 16, ink2::TOP_K);
        dim3 g2((ink2::H + 3) / 4, 1);
        llm5090::launch_pdl(ink2::moe_nvfp4_w13_kernel, g1, 128, s, d13, w13_scales, w13_factors, xh, topk_ids, ih);
        llm5090::launch_pdl(ink2::moe_nvfp4_w2_sum_kernel<false>, g2, 128, s, d2, w2_scales, w2_factors, ih, topk_ids, topk_weights, y_out);
    } else if (B <= 8) {
        int max_act = (B * ink2::TOP_K < ink2::NUM_EXPERTS) ? (B * ink2::TOP_K) : ink2::NUM_EXPERTS;
        llm5090::launch_pdl(ink2::moe_group_tokens_zero_y_kernel, dim3(1), 128, s,
            topk_ids, B * ink2::TOP_K, exp_offsets, sorted_pairs, y_out, B * ink2::H, 0);
        dim3 g1((ink2::INTER + 15) / 16, max_act);
        llm5090::launch_pdl(ink2::moe_nvfp4_w13_grouped_kernel, g1, 128, s,
            d13, w13_scales, w13_factors, xh, exp_offsets, sorted_pairs, ih);
        dim3 g2(B, (ink2::H + 3) / 4);
        llm5090::launch_pdl(ink2::moe_nvfp4_w2_sum_kernel<true>, g2, 128, s,
            d2, w2_scales, w2_factors, ih, topk_ids, topk_weights, y_out);
    } else {
        ink2::moe_group_tokens_zero_y_kernel<<<1, 128, 0, s>>>(topk_ids, B * ink2::TOP_K, exp_offsets, sorted_pairs, y_out, B * ink2::H, 1);
        dim3 g1(ink2::INTER / 16, ink2::NUM_EXPERTS);
        ink2::moe_nvfp4_w13_grouped_tc_kernel<<<g1, 96, 0, s>>>(d13, w13_scales, w13_factors, xh, exp_offsets, sorted_pairs, ih);
        dim3 g2(ink2::H / 16, ink2::NUM_EXPERTS);
        ink2::moe_nvfp4_w2_grouped_tc_kernel<<<g2, 96, 0, s>>>(d2, w2_scales, w2_factors, ih, topk_weights, exp_offsets, sorted_pairs, y_out);
    }
}

void ink2_moe_mxfp8(
    const void* w13_data, const uint8_t* w13_scales,
    const void* w2_data, const uint8_t* w2_scales,
    const void* x_h, const int32_t* topk_ids, const float* topk_weights,
    void* inter_h, int32_t* exp_offsets, int32_t* sorted_pairs,
    float* y_out, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint8_t* d13 = static_cast<const uint8_t*>(w13_data);
    const uint8_t* d2 = static_cast<const uint8_t*>(w2_data);
    const __half* xh = static_cast<const __half*>(x_h);
    __half* ih = static_cast<__half*>(inter_h);

    if (B == 1) {
        dim3 g1((ink2::INTER + 15) / 16, ink2::TOP_K);
        dim3 g2((ink2::H + 3) / 4, 1);
        llm5090::launch_pdl(ink2::moe_mxfp8_w13_kernel, g1, 128, s, d13, w13_scales, xh, topk_ids, ih);
        llm5090::launch_pdl(ink2::moe_mxfp8_w2_sum_kernel<false>, g2, 128, s, d2, w2_scales, ih, topk_ids, topk_weights, y_out);
    } else if (B <= 8) {
        int max_act = (B * ink2::TOP_K < ink2::NUM_EXPERTS) ? (B * ink2::TOP_K) : ink2::NUM_EXPERTS;
        llm5090::launch_pdl(ink2::moe_group_tokens_zero_y_kernel, dim3(1), 128, s,
            topk_ids, B * ink2::TOP_K, exp_offsets, sorted_pairs, y_out, B * ink2::H, 0);
        dim3 g1((ink2::INTER + 15) / 16, max_act);
        llm5090::launch_pdl(ink2::moe_mxfp8_w13_grouped_kernel, g1, 128, s,
            d13, w13_scales, xh, exp_offsets, sorted_pairs, ih);
        dim3 g2(B, (ink2::H + 3) / 4);
        llm5090::launch_pdl(ink2::moe_mxfp8_w2_sum_kernel<true>, g2, 128, s,
            d2, w2_scales, ih, topk_ids, topk_weights, y_out);
    } else {
        ink2::moe_group_tokens_zero_y_kernel<<<1, 128, 0, s>>>(topk_ids, B * ink2::TOP_K, exp_offsets, sorted_pairs, y_out, B * ink2::H, 1);
        dim3 g1(ink2::INTER / 16, ink2::NUM_EXPERTS);
        ink2::moe_mxfp8_w13_grouped_tc_kernel<<<g1, 96, 0, s>>>(d13, w13_scales, xh, exp_offsets, sorted_pairs, ih);
        dim3 g2(ink2::H / 16, ink2::NUM_EXPERTS);
        ink2::moe_mxfp8_w2_grouped_tc_kernel<<<g2, 96, 0, s>>>(d2, w2_scales, ih, topk_weights, exp_offsets, sorted_pairs, y_out);
    }
}

void ink2_ablate_and_res(
    const float* res_src, const float* y_in, float* dst, float* block_dst,
    const float* abl_dir, const float* abl_det,
    float abl_w, float abl_off, float abl_thresh,
    int32_t is_boundary, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B == 1) {
        llm5090::launch_pdl(ink2::ablate_and_res_kernel, dim3(1), 256, s,
            res_src, y_in, dst, block_dst, abl_dir, abl_det, abl_w, abl_off, abl_thresh, is_boundary);
    } else {
        ink2::ablate_and_res_kernel<<<B, 256, 0, s>>>(
            res_src, y_in, dst, block_dst, abl_dir, abl_det, abl_w, abl_off, abl_thresh, is_boundary);
    }
}

void ink2_static_sconv_ablate_res(
    float* res_x, float* y_in, float* block_dst,
    const void* w_bf16, float* state, float* state_hist, size_t hist_stride_f32,
    const float* abl_dir, const float* abl_det,
    float abl_w, float abl_off, float abl_thresh,
    int32_t is_boundary, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (abl_dir == nullptr || abl_w == 0.0f) {
        int grid = (ink2::H + 255) / 256;
        if (B <= 8) {
            llm5090::launch_pdl(ink2::static_sconv_res_fused_kernel, dim3(grid), 256, s,
                res_x, static_cast<const float*>(y_in), block_dst,
                static_cast<const __nv_bfloat16*>(w_bf16), state, state_hist, hist_stride_f32, is_boundary, B);
        } else {
            ink2::static_sconv_res_fused_kernel<<<grid, 256, 0, s>>>(
                res_x, y_in, block_dst, static_cast<const __nv_bfloat16*>(w_bf16),
                state, state_hist, hist_stride_f32, is_boundary, B);
        }
    } else {
        ink2_static_sconv(y_in, w_bf16, state, state_hist, hist_stride_f32, ink2::H, B, stream);
        ink2_ablate_and_res(res_x, y_in, res_x, block_dst, abl_dir, abl_det, abl_w, abl_off, abl_thresh, is_boundary, B, stream);
    }
}

static void launch_unembed_batched(
    const llm5090::LinearWeight* unembed, const __half* xh,
    float* out_logits, float* scratch_val, int32_t* scratch_idx,
    int32_t B, cudaStream_t s) {
    bool is_fp8 = (unembed->kind == llm5090::WeightKind::FP8);
    bool wr = (out_logits != nullptr);
    const void* wd = unembed->data;
    const float* rs = unembed->row_scales;
    if (is_fp8) {
        if (wr) {
            switch (B) {
                case 1: llm5090::launch_pdl(ink2::unembed_softcap_fp8_b1_kernel<true>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, out_logits, scratch_val, scratch_idx); break;
                case 2: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<2, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, out_logits, scratch_val, scratch_idx); break;
                case 3: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<3, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, out_logits, scratch_val, scratch_idx); break;
                case 4: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<4, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, out_logits, scratch_val, scratch_idx); break;
                case 5: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<5, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, out_logits, scratch_val, scratch_idx); break;
                case 6: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<6, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, out_logits, scratch_val, scratch_idx); break;
                case 7: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<7, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, out_logits, scratch_val, scratch_idx); break;
                case 8: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<8, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, out_logits, scratch_val, scratch_idx); break;
            }
        } else {
            switch (B) {
                case 1: llm5090::launch_pdl(ink2::unembed_softcap_fp8_b1_kernel<false>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 2: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<2, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 3: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<3, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 4: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<4, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 5: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<5, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 6: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<6, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 7: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<7, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 8: llm5090::launch_pdl(ink2::unembed_softcap_tc_kernel<8, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, rs, xh, (float*)nullptr, scratch_val, scratch_idx); break;
            }
        }
    } else {
        if (wr) {
            switch (B) {
                case 1: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<1, false, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, out_logits, scratch_val, scratch_idx); break;
                case 2: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<2, false, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, out_logits, scratch_val, scratch_idx); break;
                case 3: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<3, false, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, out_logits, scratch_val, scratch_idx); break;
                case 4: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<4, false, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, out_logits, scratch_val, scratch_idx); break;
                case 5: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<5, false, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, out_logits, scratch_val, scratch_idx); break;
                case 6: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<6, false, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, out_logits, scratch_val, scratch_idx); break;
                case 7: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<7, false, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, out_logits, scratch_val, scratch_idx); break;
                case 8: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<8, false, true>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, out_logits, scratch_val, scratch_idx); break;
            }
        } else {
            switch (B) {
                case 1: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<1, false, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 2: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<2, false, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 3: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<3, false, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 4: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<4, false, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 5: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<5, false, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 6: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<6, false, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 7: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<7, false, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, (float*)nullptr, scratch_val, scratch_idx); break;
                case 8: llm5090::launch_pdl(ink2::unembed_softcap_batched_kernel<8, false, false>, dim3(ink2::LM_BLOCKS), 128, s, wd, (const float*)nullptr, xh, (float*)nullptr, scratch_val, scratch_idx); break;
            }
        }
    }
}

void ink2_lm_head_sample(
    const llm5090::LinearWeight* unembed, const void* x_h,
    int32_t* out_tokens, float* out_logits,
    float* scratch_val, int32_t* scratch_idx,
    const llm5090::SampleConfig* sample_cfg, const int32_t* d_pos,
    int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* xh = static_cast<const __half*>(x_h);
    launch_unembed_batched(unembed, xh, out_logits, scratch_val, scratch_idx, B, s);
    ink2::argmax_or_stoch_fast_kernel<<<B, 1024, 0, s>>>(
        scratch_val, scratch_idx, out_logits, sample_cfg, d_pos, out_tokens);
}

void ink2_lm_head_verify_stoch(
    const llm5090::LinearWeight* unembed, const void* x_h,
    float* target_logits, float* scratch_val, int32_t* scratch_idx,
    const int32_t* draft_tokens, const float* draft_probs, const float* draft_q_sel,
    const int32_t* inv_draft_lut, const int32_t* d_draft_is_delta,
    int32_t Vd, int32_t B,
    const llm5090::SampleConfig* sample_cfg,
    int32_t* d_pos, int32_t* out_accepted, int32_t* out_num_accepted, int32_t* d_next_anchor,
    void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* xh = static_cast<const __half*>(x_h);
    launch_unembed_batched(unembed, xh, target_logits, scratch_val, scratch_idx, B, s);
    ink2::spec_verify_stoch_kernel<<<1, 1024, 0, s>>>(
        target_logits, scratch_val, scratch_idx,
        draft_tokens, draft_probs, draft_q_sel, inv_draft_lut, d_draft_is_delta,
        Vd, B, sample_cfg, d_pos, out_accepted, out_num_accepted, d_next_anchor);
}

} // extern "C"

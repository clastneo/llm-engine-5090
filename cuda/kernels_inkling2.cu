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
using llm5090::launch_pdl;
using llm5090::cvt_e2m1x8_to_half2x4;
using llm5090::cvt_e4m3x2_to_half2;
using llm5090::cvt_e4m3_to_float;
using llm5090::warp_sum;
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
}

// ============================================================================
// 2. Vectorized AttnRes Block Attention Residual & Cross-Pass Message Attention
//    Optional fused weighted RMSNorm -> FP16 when norm_w != nullptr && num_queries == 1!
// ============================================================================
template <int MAX_S, int MAX_Q>
__global__ void __launch_bounds__(256)
attn_res_kernel(
    const float* __restrict__ block_states, // [n_blocks, stride_B, H]
    int n_blocks,
    int block_stride_tokens,
    const float* __restrict__ partial,      // [B, H]
    const float* __restrict__ queries,      // [num_queries, H]
    int num_queries,
    float* __restrict__ out,                // [num_queries, B, H] (optional if out_h != nullptr)
    const __nv_bfloat16* __restrict__ norm_w, // optional fused RMSNorm weight (only num_queries==1)
    __half* __restrict__ out_h) {           // optional fused FP16 output
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int S = n_blocks + 1;

    __shared__ float sm[8];
    __shared__ float s_inv[MAX_S];
    __shared__ float s_w[MAX_Q][MAX_S];

    // 2304 / 4 = 576 float4s -> threads 0..255 handle up to 3 float4s (i=0,1,2; c4 = tid + i*256 < 576)
    float4 v_reg[MAX_S][3];
    for (int s = 0; s < S; ++s) {
        const float* src = (s < n_blocks)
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
        if (lane == 0) sm[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
            if (lane == 0) s_inv[s] = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
        }
        __syncthreads();
        float ir = s_inv[s];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            v_reg[s][i].x *= ir;
            v_reg[s][i].y *= ir;
            v_reg[s][i].z *= ir;
            v_reg[s][i].w *= ir;
        }
    }

    for (int q = 0; q < num_queries; ++q) {
        const float* qp = queries + (size_t)q * H;
        float4 q_reg[3];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int c4 = tid + i * 256;
            if (c4 < (H >> 2)) q_reg[i] = __ldg(reinterpret_cast<const float4*>(qp + (c4 << 2)));
        }

        for (int s = 0; s < S; ++s) {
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
            if (lane == 0) sm[warp] = dot;
            __syncthreads();
            if (warp == 0) {
                float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
                if (lane == 0) s_w[q][s] = tot * INV_SQRT_H;
            }
            __syncthreads();
        }
        if (tid == 0) {
            float mx = s_w[q][0];
            for (int s = 1; s < S; ++s) mx = fmaxf(mx, s_w[q][s]);
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) {
                float e = expf(s_w[q][s] - mx);
                s_w[q][s] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            for (int s = 0; s < S; ++s) s_w[q][s] *= inv;
        }
        __syncthreads();

        if (norm_w != nullptr && out_h != nullptr && num_queries == 1) {
            float4 acc_r[3];
            float sqo = 0.0f;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int c4 = tid + i * 256;
                if (c4 < (H >> 2)) {
                    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int s = 0; s < S; ++s) {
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
            if (lane == 0) sm[warp] = sqo;
            __syncthreads();
            if (warp == 0) {
                float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
                if (lane == 0) s_inv[0] = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
            }
            __syncthreads();
            float ir = s_inv[0];
            __half* oh = out_h + (size_t)b * H;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int c4 = tid + i * 256;
                if (c4 < (H >> 2)) {
                    int c = c4 << 2;
                    uint2 wr = *reinterpret_cast<const uint2*>(norm_w + c);
                    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
                    float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
                    *reinterpret_cast<__half2*>(oh + c) = __floats2half2_rn(acc_r[i].x * ir * w0.x, acc_r[i].y * ir * w0.y);
                    *reinterpret_cast<__half2*>(oh + c + 2) = __floats2half2_rn(acc_r[i].z * ir * w1.x, acc_r[i].w * ir * w1.y);
                }
            }
        } else {
            float* dst = out + ((size_t)q * gridDim.x + b) * H;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int c4 = tid + i * 256;
                if (c4 < (H >> 2)) {
                    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int s = 0; s < S; ++s) {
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
    }
}

// ============================================================================
// 3. Multi-SM Low-Rank MessageGate (rank=64) + Weighted RMSNorm -> FP16
//    Stage 1: unweighted RMSNorm(h) & unweighted RMSNorm(m) -> tmp_hn, tmp_mn (1 block, 18 KB)
//    Stage 2: z[64] = W_down[64, 4608] @ [hn, mn] across 16 SMs (16 blocks x 4 warps!)
//    Stage 3: tmp_out[2304] = (1 - tanh(W_fg @ z)) * h + tanh(W_gn @ z) * m across 18 SMs!
//    Stage 4: weighted RMSNorm(tmp_out, norm_w) -> out_h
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

    float hr[9], mr[9];
    float sqh = 0.0f, sqm = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = tid + i * 256;
        float hv = hb[c], mv = mb[c];
        hr[i] = hv; mr[i] = mv;
        sqh = fmaf(hv, hv, sqh);
        sqm = fmaf(mv, mv, sqm);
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
    for (int i = 0; i < 9; ++i) {
        int c = tid + i * 256;
        ho[c] = __float2bfloat16(hr[i] * ih);
        mo[c] = __float2bfloat16(mr[i] * im);
    }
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

__global__ void __launch_bounds__(128)
mg_stage3_up_blend_kernel(
    const float* __restrict__ h_in,
    const float* __restrict__ m_in,
    const __nv_bfloat16* __restrict__ w_fg, // [2304, 64]
    const __nv_bfloat16* __restrict__ w_gn, // [2304, 64]
    const float* __restrict__ z_in,         // [B, 64]
    float* __restrict__ out_f32) {          // [B, 2304]
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int c = blockIdx.x * 128 + tid; // 18 blocks * 128 = 2304!
    if (c >= H) return;

    __shared__ float sz[GATE_RANK];
    if (tid < GATE_RANK) sz[tid] = z_in[(size_t)b * GATE_RANK + tid];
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
    out_f32[(size_t)b * H + c] = (1.0f - tanhf(df)) * hv + tanhf(dg) * mv;
}

// Fused 3-way Q/K/V MessageGate kernels (runs Q, K, V in parallel across 3x SMs -> cuts 12 launches to 4!)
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

__global__ void __launch_bounds__(128)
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
    int c = blockIdx.x * 128 + tid;
    if (c >= H) return;

    __shared__ float sz[GATE_RANK];
    if (tid < GATE_RANK) sz[tid] = z_in[(size_t)wb_idx * GATE_RANK + tid];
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
    out_f32[(size_t)wb_idx * H + c] = (1.0f - tanhf(df)) * hv0 + tanhf(dg) * mv0;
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
}

// ============================================================================
// 4. Fast Blackwell BF16 GEMV (B=1..8) + Fused Attention QKV/R/Gate/Sink B=1
//    + cuBLAS BF16 Prefill GEMM (B > 8)
// ============================================================================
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
}

// Fused B=1 Attention Input Projections (6 matrices in 1 launch! Supports distinct q_in, k_in, v_in!)
__global__ void __launch_bounds__(128)
fused_attn_projs_b1_kernel(
    const __nv_bfloat16* __restrict__ wq,    // [3072, 2304]
    const __nv_bfloat16* __restrict__ wk,    // [1024, 2304]
    const __nv_bfloat16* __restrict__ wv,    // [1024, 2304]
    const __nv_bfloat16* __restrict__ wr,    // [384, 2304]
    const __nv_bfloat16* __restrict__ wg,    // [3072, 2304]
    const __nv_bfloat16* __restrict__ wsink, // [24, 2304]
    const __nv_bfloat16* __restrict__ wk_dyn,// optional [32, 2304] (global only)
    const __nv_bfloat16* __restrict__ wv_dyn,// optional [32, 2304] (global only)
    const __half* __restrict__ xq_h,         // [2304]
    const __half* __restrict__ xk_h,         // [2304]
    const __half* __restrict__ xv_h,         // [2304]
    float* __restrict__ out_q,               // [3072]
    float* __restrict__ out_k,               // [1024]
    float* __restrict__ out_v,               // [1024]
    float* __restrict__ out_r,               // [384]
    float* __restrict__ out_g,               // [3072]
    float* __restrict__ out_sink,            // [24]
    float* __restrict__ out_k_dyn,           // optional [32]
    float* __restrict__ out_v_dyn) {         // optional [32]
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

    const __nv_bfloat16* wp = nullptr;
    const __half* xp = xq_h;
    float* op = nullptr;
    int row = 0;

    if (gid < O0)      { wp = wq; xp = xq_h; op = out_q; row = gid; }
    else if (gid < O1) { wp = wk; xp = xk_h; op = out_k; row = gid - O0; }
    else if (gid < O2) { wp = wv; xp = xv_h; op = out_v; row = gid - O1; }
    else if (gid < O3) { wp = wr; xp = xq_h; op = out_r; row = gid - O2; }
    else if (gid < O4) { wp = wg; xp = xq_h; op = out_g; row = gid - O3; }
    else if (gid < O5) { wp = wsink; xp = xq_h; op = out_sink; row = gid - O4; }
    else if (gid < O6) { if (!wk_dyn) return; wp = wk_dyn; xp = xk_h; op = out_k_dyn; row = gid - O5; }
    else if (gid < O7) { if (!wv_dyn) return; wp = wv_dyn; xp = xv_h; op = out_v_dyn; row = gid - O6; }
    else return;

    const uint4* wr4 = reinterpret_cast<const uint4*>(wp + (size_t)row * H);
    float acc = 0.0f;
    for (int blk = lane; blk < (H >> 3); blk += 32) {
        uint4 w8 = ld_stream_u4(wr4 + blk);
        uint4 x8 = __ldg(reinterpret_cast<const uint4*>(xp + (blk << 3)));
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        const __half2* xb = reinterpret_cast<const __half2*>(&x8);
        float2 w0 = __bfloat1622float2(wb[0]), x0 = __half22float2(xb[0]);
        float2 w1 = __bfloat1622float2(wb[1]), x1 = __half22float2(xb[1]);
        float2 w2 = __bfloat1622float2(wb[2]), x2 = __half22float2(xb[2]);
        float2 w3 = __bfloat1622float2(wb[3]), x3 = __half22float2(xb[3]);
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y,
              fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
              fmaf(w2.x, x2.x, fmaf(w2.y, x2.y,
              fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc))))))));
    }
    float s = warp_sum(acc);
    if (lane == 0) op[row] = s;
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
}

// ============================================================================
// 6. Prep Q, R, K, V + Store KV Cache (BF16 / FP8 / Group-32 Asym Q4)
//    - Q: * q_scale -> L2Clip(22.627417) -> * log_scale (if global)
//    - R: * rel_scale -> L2Clip(8.0) -> * log_scale (if global) -> @ rel_proj[16, 1024] -> rel_bias[B, 24, 1024]
//    - K: L2Clip(22.627417) -> store into k_cache[slot]
//    - V: unweighted RMSNorm(eps=1e-6) -> store into v_cache[slot]
// ============================================================================
__global__ void __launch_bounds__(128)
prep_q_kernel(
    float* __restrict__ q,                     // [B, 24, 128] in-place
    const __nv_bfloat16* __restrict__ q_scale, // [24, 128]
    const int32_t* __restrict__ d_pos,
    int is_global) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int lane = tid & 31;
    int warp = tid >> 5;
    int pos = *d_pos + b;

    float* qh = q + ((size_t)b * NUM_HEADS + h) * HD;
    float v = qh[tid] * __bfloat162float(q_scale[h * HD + tid]);
    float sq = warp_sum(v * v);
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    __shared__ float s_mult;
    if (warp == 0) {
        float tot = warp_sum((lane < 4) ? sm[lane] : 0.0f);
        if (lane == 0) {
            float norm = sqrtf(tot);
            float clip = fminf(1.0f, QK_CLIP / (norm + 1e-6f));
            float lsc = is_global ? compute_log_scale(pos) : 1.0f;
            s_mult = clip * lsc;
        }
    }
    __syncthreads();
    qh[tid] = v * s_mult;
}

__global__ void __launch_bounds__(256)
prep_rel_bias_kernel(
    const float* __restrict__ r_in,            // [B, 24, 16]
    const __nv_bfloat16* __restrict__ r_scale, // [24, 16]
    const __nv_bfloat16* __restrict__ r_proj,  // [16, 1024]
    float* __restrict__ rel_bias,              // [B, 24, 1024]
    const int32_t* __restrict__ d_pos,
    int is_global) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int pos = *d_pos + b;

    __shared__ float sr[D_REL];
    if (tid < D_REL) {
        float v = r_in[((size_t)b * NUM_HEADS + h) * D_REL + tid] * __bfloat162float(r_scale[h * D_REL + tid]);
        sr[tid] = v;
    }
    __syncthreads();
    if (tid == 0) {
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < D_REL; ++k) sq = fmaf(sr[k], sr[k], sq);
        float clip = fminf(1.0f, REL_CLIP / (sqrtf(sq) + 1e-6f));
        float lsc = is_global ? compute_log_scale(pos) : 1.0f;
        float mult = clip * lsc;
        #pragma unroll
        for (int k = 0; k < D_REL; ++k) sr[k] *= mult;
    }
    __syncthreads();

    float* out = rel_bias + ((size_t)b * NUM_HEADS + h) * REL_EXTENT;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = tid + i * 256; // 0..1023
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < D_REL; ++k) {
            acc = fmaf(sr[k], __bfloat162float(__ldg(r_proj + k * REL_EXTENT + d)), acc);
        }
        out[d] = acc;
    }
}

__global__ void __launch_bounds__(128)
prep_store_kv_kernel(
    const float* __restrict__ k_in, // [B, 8, 128]
    const float* __restrict__ v_in, // [B, 8, 128]
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    void* __restrict__ k_scale,
    void* __restrict__ v_scale,
    int kv_fmt,
    int kv_cap,
    int is_swa,
    const int32_t* __restrict__ d_pos) {
    int kvh = blockIdx.x; // 0..7
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int lane = tid & 31;
    int warp = tid >> 5;
    int pos = *d_pos + b;
    int slot = is_swa ? (pos & (SWA_RING_CAP - 1)) : pos;
    if (!is_swa && slot >= kv_cap) return;

    const float* kh = k_in + ((size_t)b * NUM_KV_HEADS + kvh) * HD;
    const float* vh = v_in + ((size_t)b * NUM_KV_HEADS + kvh) * HD;

    // K: L2 clip(22.627417); V: unweighted RMSNorm(eps=1e-6)
    float kv = kh[tid];
    float vv = vh[tid];
    float ksq = warp_sum(kv * kv);
    float vsq = warp_sum(vv * vv);
    __shared__ float smk[4], smv[4];
    if (lane == 0) { smk[warp] = ksq; smv[warp] = vsq; }
    __syncthreads();
    __shared__ float s_km, s_vm;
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
        // BF16
        reinterpret_cast<__nv_bfloat16*>(k_cache)[tok_off + tid] = __float2bfloat16(kv);
        reinterpret_cast<__nv_bfloat16*>(v_cache)[tok_off + tid] = __float2bfloat16(vv);
    } else if (kv_fmt == 1) {
        // FP8 E4M3 (per-head FP32 scale)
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
        // Group-32 Asymmetric Q4 (each warp = 1 group of 32 dims!)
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
        int kq = __float2int_rn((kv - kmin) / ksc);
        int vq = __float2int_rn((vv - vmin) / vsc);
        kq = max(0, min(15, kq));
        vq = max(0, min(15, vq));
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

// Split-K SWA Decode Stage 1: grid = (SWA_SPLIT_K=8, NUM_HEADS=24, B) -> 192 blocks (100% RTX 5090 occupancy!)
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
    int h = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int kvh = h / GQA;
    int d4 = lane * 4;

    int qpos = *d_pos + b;
    int start_t = (qpos >= SWA_WIN) ? (qpos - SWA_WIN + 1) : 0;
    int end_t = qpos + 1;
    int win_len = end_t - start_t;
    int chunk = (win_len + SWA_SPLIT_K - 1) / SWA_SPLIT_K;
    int t0 = start_t + sp * chunk;
    int t1 = min(end_t, t0 + chunk);

    float* out_sp = split_buf + (((size_t)b * NUM_HEADS + h) * SWA_SPLIT_K + sp) * (HD + 4);
    if (t0 >= t1) {
        if (tid == 0) { out_sp[HD] = -1e30f; out_sp[HD + 1] = 0.0f; }
        return;
    }

    const float* qh = q_in + ((size_t)b * NUM_HEADS + h) * HD;
    float4 qv = *reinterpret_cast<const float4*>(qh + d4);
    const float* rb = rel_bias + ((size_t)b * NUM_HEADS + h) * REL_EXTENT;

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int t = t0 + warp; t < t1; t += 4) {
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

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][HD];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    *reinterpret_cast<float4*>(&sm_o[warp][d4]) = acc;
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
        *reinterpret_cast<float4*>(out_sp + d4) = go;
        if (lane == 0) { out_sp[HD] = gm; out_sp[HD + 1] = gl; }
    }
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

// Global Split-K Stage 1: grid = (SPLIT_K, NUM_HEADS, B), 128 threads (4 warps)
__global__ void __launch_bounds__(128)
attn_global_splitk_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ rel_bias,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const void* __restrict__ k_scale,
    const void* __restrict__ v_scale,
    int kv_fmt,
    float* __restrict__ split_buf, // [B, NUM_HEADS, SPLIT_K, HD + 2]
    const int32_t* __restrict__ d_pos) {
    int sp = blockIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int kvh = h / GQA;
    int d4 = lane * 4;

    int qpos = *d_pos + b;
    int seq_len = qpos + 1;
    int chunk = (seq_len + SPLIT_K - 1) / SPLIT_K;
    int t0 = sp * chunk;
    int t1 = min(seq_len, t0 + chunk);

    float* out_sp = split_buf + (((size_t)b * NUM_HEADS + h) * SPLIT_K + sp) * (HD + 4);
    if (t0 >= t1) {
        if (tid == 0) { out_sp[HD] = -1e30f; out_sp[HD + 1] = 0.0f; }
        return;
    }

    const float* qh = q_in + ((size_t)b * NUM_HEADS + h) * HD;
    float4 qv = *reinterpret_cast<const float4*>(qh + d4);
    const float* rb = rel_bias + ((size_t)b * NUM_HEADS + h) * REL_EXTENT;

    float m = -1e30f;
    float l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int t = t0 + warp; t < t1; t += 4) {
        float4 kv = load_kv_f4(k_cache, k_scale, kv_fmt, t, kvh, d4);
        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        dot = warp_sum(dot);
        int dist = qpos - t;
        float bias = (dist < REL_EXTENT) ? rb[dist] : 0.0f;
        float score = dot * INV_SQRT_HD + bias;
        float4 vv = load_kv_f4(v_cache, v_scale, kv_fmt, t, kvh, d4);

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
        *reinterpret_cast<float4*>(out_sp + d4) = go;
        if (lane == 0) { out_sp[HD] = gm; out_sp[HD + 1] = gl; }
    }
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
// 8. Multi-SM 128-Expert Top-8 Router (FP32 sigmoid + bias + renormalize * 8.0)
//    Stage 1: 32 blocks x 4 warps = 128 experts across 32 SMs!
//    Stage 2: 1 block x 128 threads -> parallel top-8 selection!
// ============================================================================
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

    float logit = router_logits[(size_t)b * NUM_EXPERTS + tid];
    float sc = 1.0f / (1.0f + expf(-logit));
    float biased = sc + gate_bias[tid];

    __shared__ float s_sc[NUM_EXPERTS];
    __shared__ float s_b[NUM_EXPERTS];
    __shared__ float w_mv[4];
    __shared__ int w_mi[4];
    __shared__ int sel_e[TOP_K];
    s_sc[tid] = sc;
    s_b[tid] = biased;
    __syncthreads();

    // 8 parallel warp-reduced argmax iterations across 128 experts!
    for (int k = 0; k < TOP_K; ++k) {
        float v = s_b[tid];
        int idx = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { w_mv[warp] = v; w_mi[warp] = idx; }
        __syncthreads();
        if (tid == 0) {
            float bv = w_mv[0]; int bi = w_mi[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (w_mv[w] > bv || (w_mv[w] == bv && w_mi[w] < bi)) { bv = w_mv[w]; bi = w_mi[w]; }
            }
            sel_e[k] = bi;
            s_b[bi] = -1e30f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) wsum += s_sc[sel_e[k]];
        float inv = ROUTE_SCALE / (wsum + 1e-20f);
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            topk_ids[b * TOP_K + k] = sel_e[k];
            topk_weights[b * TOP_K + k] = s_sc[sel_e[k]] * inv;
        }
    }
}

// ============================================================================
// 9. NVFP4 MoE Kernels (L0..19): Interleaved w13 (row 2j=gate, 2j+1=up)
//    + SoftcappedSwiGLU(4.0, 25.0) + Down Projection
//    Decode B=1..8: grid = (INTER/4, B*TOP_K), zero host sync, 100% Graphable!
// ============================================================================
__global__ void __launch_bounds__(128)
moe_nvfp4_w13_kernel(
    const uint8_t* __restrict__ w13_data,   // [128, 2304, 1152]
    const uint8_t* __restrict__ w13_scales, // [128, 2304, 144]
    const float* __restrict__ w13_factors,  // [128] = amax / denom
    const __half* __restrict__ x_h,         // [B, 2304]
    const int32_t* __restrict__ topk_ids,   // [B, 8]
    __half* __restrict__ inter_h) {         // [B, 8, 1152]
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp; // 0..1151
    int pair = blockIdx.y;         // 0..B*8-1
    if (j >= INTER) return;

    int b = pair / TOP_K;
    int e = topk_ids[pair];
    const __half* xb = x_h + (size_t)b * H;

    constexpr size_t EXP_DATA_STRIDE = (size_t)(2 * INTER) * (H >> 1);
    constexpr size_t EXP_SCALE_STRIDE = (size_t)(2 * INTER) * (H >> 4);
    int row_g = 2 * j;
    int row_u = 2 * j + 1;

    const uint2* g_row = reinterpret_cast<const uint2*>(w13_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row_g * (H >> 1));
    const uint8_t* gs_row = w13_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row_g * (H >> 4);
    const uint2* u_row = reinterpret_cast<const uint2*>(w13_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row_u * (H >> 1));
    const uint8_t* us_row = w13_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row_u * (H >> 4);

    float acc_g = 0.0f, acc_u = 0.0f;
    constexpr int N_BLK = H >> 4; // 144
    for (int blk = lane; blk < N_BLK; blk += 32) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xb + (blk << 4));
        uint4 xv0 = __ldg(x4);
        uint4 xv1 = __ldg(x4 + 1);
        const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
        const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);

        uint2 gw8 = ld_stream_u2(g_row + blk);
        float gsc = cvt_e4m3_to_float(ld_scale_u8(gs_row + blk));
        __half2 h0, h1, h2, h3;
        cvt_e2m1x8_to_half2x4(gw8.x, h0, h1, h2, h3);
        __half2 p0 = __hmul2(h0, xb0[0]), p1 = __hmul2(h1, xb0[1]);
        p0 = __hfma2(h2, xb0[2], p0); p1 = __hfma2(h3, xb0[3], p1);
        cvt_e2m1x8_to_half2x4(gw8.y, h0, h1, h2, h3);
        p0 = __hfma2(h0, xb1[0], p0); p1 = __hfma2(h1, xb1[1], p1);
        p0 = __hfma2(h2, xb1[2], p0); p1 = __hfma2(h3, xb1[3], p1);
        float2 pf = __half22float2(__hadd2(p0, p1));
        acc_g = fmaf(pf.x + pf.y, gsc, acc_g);

        uint2 uw8 = ld_stream_u2(u_row + blk);
        float usc = cvt_e4m3_to_float(ld_scale_u8(us_row + blk));
        cvt_e2m1x8_to_half2x4(uw8.x, h0, h1, h2, h3);
        __half2 q0 = __hmul2(h0, xb0[0]), q1 = __hmul2(h1, xb0[1]);
        q0 = __hfma2(h2, xb0[2], q0); q1 = __hfma2(h3, xb0[3], q1);
        cvt_e2m1x8_to_half2x4(uw8.y, h0, h1, h2, h3);
        q0 = __hfma2(h0, xb1[0], q0); q1 = __hfma2(h1, xb1[1], q1);
        q0 = __hfma2(h2, xb1[2], q0); q1 = __hfma2(h3, xb1[3], q1);
        float2 qf = __half22float2(__hadd2(q0, q1));
        acc_u = fmaf(qf.x + qf.y, usc, acc_u);
    }

    float fac = __ldg(w13_factors + e);
    float g = warp_sum(acc_g) * fac;
    float u = warp_sum(acc_u) * fac;
    if (lane == 0) {
        // Inkling2LoopSoftcappedSwiGLU: softcap(g, 4.0) * sigmoid(g) * softcap(u, 25.0)
        float act = softcap(g, GATE_SOFTCAP) * (1.0f / (1.0f + expf(-g))) * softcap(u, UP_SOFTCAP);
        inter_h[(size_t)pair * INTER + j] = __float2half(act);
    }
}

// NVFP4 Down Projection + Weighted Sum across TOP_K=8: grid = (H/4, B), zero atomics!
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
    int row = blockIdx.x * 4 + warp; // 0..2303
    int b = blockIdx.y;
    if (row >= H) return;

    constexpr size_t EXP_DATA_STRIDE = (size_t)H * (INTER >> 1);
    constexpr size_t EXP_SCALE_STRIDE = (size_t)H * (INTER >> 4);
    constexpr int N_BLK = INTER >> 4; // 72

    float total = 0.0f;
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        int pair = b * TOP_K + k;
        int e = topk_ids[pair];
        float rw = topk_weights[pair] * __ldg(w2_factors + e);
        const __half* ih = inter_h + (size_t)pair * INTER;
        const uint2* w_row = reinterpret_cast<const uint2*>(w2_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row * (INTER >> 1));
        const uint8_t* s_row = w2_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row * (INTER >> 4);

        float acc = 0.0f;
        for (int blk = lane; blk < N_BLK; blk += 32) {
            uint2 w8 = ld_stream_u2(w_row + blk);
            float sc = cvt_e4m3_to_float(ld_scale_u8(s_row + blk));
            const uint4* x4 = reinterpret_cast<const uint4*>(ih + (blk << 4));
            uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 h0, h1, h2, h3;
            cvt_e2m1x8_to_half2x4(w8.x, h0, h1, h2, h3);
            __half2 p0 = __hmul2(h0, xb0[0]), p1 = __hmul2(h1, xb0[1]);
            p0 = __hfma2(h2, xb0[2], p0); p1 = __hfma2(h3, xb0[3], p1);
            cvt_e2m1x8_to_half2x4(w8.y, h0, h1, h2, h3);
            p0 = __hfma2(h0, xb1[0], p0); p1 = __hfma2(h1, xb1[1], p1);
            p0 = __hfma2(h2, xb1[2], p0); p1 = __hfma2(h3, xb1[3], p1);
            float2 pf = __half22float2(__hadd2(p0, p1));
            acc = fmaf(pf.x + pf.y, sc, acc);
        }
        total = fmaf(warp_sum(acc), rw, total);
    }
    if (lane == 0) y_out[(size_t)b * H + row] = total;
}

// ============================================================================
// 10. MXFP8 MoE Kernels (L20..23): E4M3FN + UE8M0 block-32 scale
//     Interleaved w13 (row 2j=gate, 2j+1=up) + SoftcappedSwiGLU(4.0, 25.0)
// ============================================================================
__device__ __forceinline__ float dot_e4m3x8_f32(uint4 w16, const uint4* x4) {
    uint4 x0 = __ldg(x4), x1 = __ldg(x4 + 1);
    const __half2* xb0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* xb1 = reinterpret_cast<const __half2*>(&x1);
    float acc = 0.0f;
    const uint32_t ws[4] = {w16.x, w16.y, w16.z, w16.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wlo = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(ws[i] & 0xFFFFu)));
        float2 whi = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(ws[i] >> 16)));
        float2 xlo = __half22float2((i < 2) ? xb0[i * 2] : xb1[(i - 2) * 2]);
        float2 xhi = __half22float2((i < 2) ? xb0[i * 2 + 1] : xb1[(i - 2) * 2 + 1]);
        acc = fmaf(wlo.x, xlo.x, fmaf(wlo.y, xlo.y, fmaf(whi.x, xhi.x, fmaf(whi.y, xhi.y, acc))));
    }
    return acc;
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
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    int pair = blockIdx.y;
    if (j >= INTER) return;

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
    constexpr int N_BLK = H >> 5; // 72
    for (int blk = lane; blk < N_BLK; blk += 32) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xb + (blk << 5));
        acc_g += dot_mxfp8_block32(g_row + blk * 2, ld_scale_u8(gs_row + blk), x4);
        acc_u += dot_mxfp8_block32(u_row + blk * 2, ld_scale_u8(us_row + blk), x4);
    }

    float g = warp_sum(acc_g);
    float u = warp_sum(acc_u);
    if (lane == 0) {
        float act = softcap(g, GATE_SOFTCAP) * (1.0f / (1.0f + expf(-g))) * softcap(u, UP_SOFTCAP);
        inter_h[(size_t)pair * INTER + j] = __float2half(act);
    }
}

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
    int row = blockIdx.x * 4 + warp;
    int b = blockIdx.y;
    if (row >= H) return;

    constexpr size_t EXP_DATA_STRIDE = (size_t)H * INTER;
    constexpr size_t EXP_SCALE_STRIDE = (size_t)H * (INTER >> 5);
    constexpr int N_BLK = INTER >> 5; // 36

    float total = 0.0f;
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        int pair = b * TOP_K + k;
        int e = topk_ids[pair];
        float rw = topk_weights[pair];
        const __half* ih = inter_h + (size_t)pair * INTER;
        const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row * INTER);
        const uint8_t* s_row = w2_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row * (INTER >> 5);

        float acc = 0.0f;
        for (int blk = lane; blk < N_BLK; blk += 32) {
            const uint4* x4 = reinterpret_cast<const uint4*>(ih + (blk << 5));
            acc += dot_mxfp8_block32(w_row + blk * 2, ld_scale_u8(s_row + blk), x4);
        }
        total = fmaf(warp_sum(acc), rw, total);
    }
    if (lane == 0) y_out[(size_t)b * H + row] = total;
}

// ============================================================================
// 10b. GPU-Grouped MoE Prefill (B > 8): Streams each expert's weights ONCE
//      for all tokens assigned to it! ~5x-10x faster prefill!
// ============================================================================
__global__ void __launch_bounds__(128)
moe_group_tokens_kernel(
    const int32_t* __restrict__ topk_ids, // [B * 8]
    int total_pairs,
    int32_t* __restrict__ exp_offsets,    // [129]
    int32_t* __restrict__ sorted_pairs) { // [B * 8]
    int tid = threadIdx.x; // 0..127 (one thread per expert!)
    __shared__ int32_t counts[NUM_EXPERTS];
    __shared__ int32_t offs[NUM_EXPERTS + 1];

    int cnt = 0;
    for (int i = 0; i < total_pairs; ++i) {
        if (topk_ids[i] == tid) cnt++;
    }
    counts[tid] = cnt;
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            offs[e] = acc;
            acc += counts[e];
        }
        offs[NUM_EXPERTS] = acc;
    }
    __syncthreads();

    exp_offsets[tid] = offs[tid];
    if (tid == 0) exp_offsets[NUM_EXPERTS] = offs[NUM_EXPERTS];

    int write_pos = offs[tid];
    for (int i = 0; i < total_pairs; ++i) {
        if (topk_ids[i] == tid) {
            sorted_pairs[write_pos++] = i;
        }
    }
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
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    int e = blockIdx.y; // 0..127
    if (j >= INTER) return;

    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    if (start >= end) return;

    constexpr size_t EXP_DATA_STRIDE = (size_t)(2 * INTER) * (H >> 1);
    constexpr size_t EXP_SCALE_STRIDE = (size_t)(2 * INTER) * (H >> 4);
    const uint2* g_row = reinterpret_cast<const uint2*>(w13_data + (size_t)e * EXP_DATA_STRIDE + (size_t)(2 * j) * (H >> 1));
    const uint8_t* gs_row = w13_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)(2 * j) * (H >> 4);
    const uint2* u_row = reinterpret_cast<const uint2*>(w13_data + (size_t)e * EXP_DATA_STRIDE + (size_t)(2 * j + 1) * (H >> 1));
    const uint8_t* us_row = w13_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)(2 * j + 1) * (H >> 4);
    float fac = __ldg(w13_factors + e);

    // Tile up to 8 pairs at a time per weight stream pass!
    constexpr int TILE = 8;
    for (int t0 = start; t0 < end; t0 += TILE) {
        int n = min(TILE, end - t0);
        int pairs[TILE];
        int toks[TILE];
        float ag[TILE], au[TILE];
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            if (t < n) {
                pairs[t] = sorted_pairs[t0 + t];
                toks[t] = pairs[t] / TOP_K;
            } else {
                pairs[t] = 0;
                toks[t] = 0;
            }
            ag[t] = 0.0f;
            au[t] = 0.0f;
        }

        for (int blk = lane; blk < (H >> 4); blk += 32) {
            uint2 gw8 = ld_stream_u2(g_row + blk);
            float gsc = cvt_e4m3_to_float(ld_scale_u8(gs_row + blk));
            uint2 uw8 = ld_stream_u2(u_row + blk);
            float usc = cvt_e4m3_to_float(ld_scale_u8(us_row + blk));
            __half2 gh0, gh1, gh2, gh3, gh4, gh5, gh6, gh7;
            __half2 uh0, uh1, uh2, uh3, uh4, uh5, uh6, uh7;
            cvt_e2m1x8_to_half2x4(gw8.x, gh0, gh1, gh2, gh3);
            cvt_e2m1x8_to_half2x4(gw8.y, gh4, gh5, gh6, gh7);
            cvt_e2m1x8_to_half2x4(uw8.x, uh0, uh1, uh2, uh3);
            cvt_e2m1x8_to_half2x4(uw8.y, uh4, uh5, uh6, uh7);

            for (int t = 0; t < n; ++t) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)toks[t] * H + (blk << 4));
                uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
                const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
                __half2 p0 = __hmul2(gh0, xb0[0]), p1 = __hmul2(gh1, xb0[1]);
                p0 = __hfma2(gh2, xb0[2], p0); p1 = __hfma2(gh3, xb0[3], p1);
                p0 = __hfma2(gh4, xb1[0], p0); p1 = __hfma2(gh5, xb1[1], p1);
                p0 = __hfma2(gh6, xb1[2], p0); p1 = __hfma2(gh7, xb1[3], p1);
                float2 pf = __half22float2(__hadd2(p0, p1));
                ag[t] = fmaf(pf.x + pf.y, gsc, ag[t]);

                __half2 q0 = __hmul2(uh0, xb0[0]), q1 = __hmul2(uh1, xb0[1]);
                q0 = __hfma2(uh2, xb0[2], q0); q1 = __hfma2(uh3, xb0[3], q1);
                q0 = __hfma2(uh4, xb1[0], q0); q1 = __hfma2(uh5, xb1[1], q1);
                q0 = __hfma2(uh6, xb1[2], q0); q1 = __hfma2(uh7, xb1[3], q1);
                float2 qf = __half22float2(__hadd2(q0, q1));
                au[t] = fmaf(qf.x + qf.y, usc, au[t]);
            }
        }

        for (int t = 0; t < n; ++t) {
            float g = warp_sum(ag[t]) * fac;
            float u = warp_sum(au[t]) * fac;
            if (lane == 0) {
                float act = softcap(g, GATE_SOFTCAP) * (1.0f / (1.0f + expf(-g))) * softcap(u, UP_SOFTCAP);
                inter_h[(size_t)pairs[t] * INTER + j] = __float2half(act);
            }
        }
    }
}

__global__ void __launch_bounds__(128)
moe_nvfp4_w2_grouped_kernel(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_factors,
    const __half* __restrict__ inter_h,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    float* __restrict__ y_out) { // zeroed beforehand, atomicAdd per token!
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int e = blockIdx.y;
    if (row >= H) return;

    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    if (start >= end) return;

    constexpr size_t EXP_DATA_STRIDE = (size_t)H * (INTER >> 1);
    constexpr size_t EXP_SCALE_STRIDE = (size_t)H * (INTER >> 4);
    const uint2* w_row = reinterpret_cast<const uint2*>(w2_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row * (INTER >> 1));
    const uint8_t* s_row = w2_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row * (INTER >> 4);
    float fac = __ldg(w2_factors + e);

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

        for (int blk = lane; blk < (INTER >> 4); blk += 32) {
            uint2 w8 = ld_stream_u2(w_row + blk);
            float sc = cvt_e4m3_to_float(ld_scale_u8(s_row + blk));
            __half2 h0, h1, h2, h3, h4, h5, h6, h7;
            cvt_e2m1x8_to_half2x4(w8.x, h0, h1, h2, h3);
            cvt_e2m1x8_to_half2x4(w8.y, h4, h5, h6, h7);

            for (int t = 0; t < n; ++t) {
                const uint4* x4 = reinterpret_cast<const uint4*>(inter_h + (size_t)pairs[t] * INTER + (blk << 4));
                uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
                const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
                __half2 p0 = __hmul2(h0, xb0[0]), p1 = __hmul2(h1, xb0[1]);
                p0 = __hfma2(h2, xb0[2], p0); p1 = __hfma2(h3, xb0[3], p1);
                p0 = __hfma2(h4, xb1[0], p0); p1 = __hfma2(h5, xb1[1], p1);
                p0 = __hfma2(h6, xb1[2], p0); p1 = __hfma2(h7, xb1[3], p1);
                float2 pf = __half22float2(__hadd2(p0, p1));
                acc[t] = fmaf(pf.x + pf.y, sc, acc[t]);
            }
        }

        for (int t = 0; t < n; ++t) {
            float v = warp_sum(acc[t]) * fac * topk_weights[pairs[t]];
            if (lane == 0) {
                int tok = pairs[t] / TOP_K;
                atomicAdd(&y_out[(size_t)tok * H + row], v);
            }
        }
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
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    int e = blockIdx.y;
    if (j >= INTER) return;

    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    if (start >= end) return;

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
        for (int blk = lane; blk < (H >> 5); blk += 32) {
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
            float g = warp_sum(ag[t]);
            float u = warp_sum(au[t]);
            if (lane == 0) {
                float act = softcap(g, GATE_SOFTCAP) * (1.0f / (1.0f + expf(-g))) * softcap(u, UP_SOFTCAP);
                inter_h[(size_t)pairs[t] * INTER + j] = __float2half(act);
            }
        }
    }
}

__global__ void __launch_bounds__(128)
moe_mxfp8_w2_grouped_kernel(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scales,
    const __half* __restrict__ inter_h,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    float* __restrict__ y_out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int e = blockIdx.y;
    if (row >= H) return;

    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    if (start >= end) return;

    constexpr size_t EXP_DATA_STRIDE = (size_t)H * INTER;
    constexpr size_t EXP_SCALE_STRIDE = (size_t)H * (INTER >> 5);
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_DATA_STRIDE + (size_t)row * INTER);
    const uint8_t* s_row = w2_scales + (size_t)e * EXP_SCALE_STRIDE + (size_t)row * (INTER >> 5);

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
        for (int blk = lane; blk < (INTER >> 5); blk += 32) {
            uint4 w0 = ld_stream_u4(w_row + blk * 2), w1 = ld_stream_u4(w_row + blk * 2 + 1);
            float sc = ue8m0_to_float(ld_scale_u8(s_row + blk));
            for (int t = 0; t < n; ++t) {
                const uint4* x4 = reinterpret_cast<const uint4*>(inter_h + (size_t)pairs[t] * INTER + (blk << 5));
                acc[t] = fmaf(dot_e4m3x8_f32(w0, x4) + dot_e4m3x8_f32(w1, x4 + 2), sc, acc[t]);
            }
        }
        for (int t = 0; t < n; ++t) {
            float v = warp_sum(acc[t]) * topk_weights[pairs[t]];
            if (lane == 0) {
                int tok = pairs[t] / TOP_K;
                atomicAdd(&y_out[(size_t)tok * H + row], v);
            }
        }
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
}

// ============================================================================
// 12. BF16 Unembed [200058, 2304] + Final Logit Softcap (30.0) + GPU Sampler
// ============================================================================
__global__ void __launch_bounds__(128)
unembed_softcap_b1_kernel(
    const __nv_bfloat16* __restrict__ unembed, // [200058, 2304]
    const __half* __restrict__ x_h,            // [B, 2304]
    float* __restrict__ out_logits,            // optional [B, 200058]
    float* __restrict__ block_max_val,         // [B, LM_BLOCKS]
    int32_t* __restrict__ block_max_idx,       // [B, LM_BLOCKS]
    int B) {
    int bid = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const __half* xb = x_h + (size_t)b * H;
    float* lb = out_logits ? (out_logits + (size_t)b * UNPADDED_VOCAB) : nullptr;

    float best_v = -1e30f;
    int best_i = 0;

    int stride = LM_BLOCKS * 4;
    for (int row = bid * 4 + warp; row < UNPADDED_VOCAB; row += stride) {
        const uint4* wr = reinterpret_cast<const uint4*>(unembed + (size_t)row * H);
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
        float v = softcap(warp_sum(acc), LOGIT_SOFTCAP);
        if (lane == 0) {
            if (lb) lb[row] = v;
            if (v > best_v) { best_v = v; best_i = row; }
        }
    }

    __shared__ float sm_v[4];
    __shared__ int sm_i[4];
    if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = sm_v[0];
        int bi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sm_v[w] > bv) { bv = sm_v[w]; bi = sm_i[w]; }
        }
        block_max_val[(size_t)b * LM_BLOCKS + bid] = bv;
        block_max_idx[(size_t)b * LM_BLOCKS + bid] = bi;
    }
}

__global__ void __launch_bounds__(256)
argmax_reduce_kernel(
    const float* __restrict__ bv,
    const int32_t* __restrict__ bi,
    int32_t* __restrict__ out_tokens) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    const float* v = bv + (size_t)b * LM_BLOCKS;
    const int32_t* idx = bi + (size_t)b * LM_BLOCKS;

    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < LM_BLOCKS; i += 256) {
        float x = v[i];
        if (x > best_v) { best_v = x; best_i = idx[i]; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float gv = sm_v[0];
        int gi = sm_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) { gv = sm_v[w]; gi = sm_i[w]; }
        }
        out_tokens[b] = gi;
    }
}

// Stochastic Top-K / Top-P GPU sampler over [B, UNPADDED_VOCAB] logits
__global__ void __launch_bounds__(256)
stoch_sample_kernel(
    const float* __restrict__ logits,
    const SampleConfig* __restrict__ cfg,
    const int32_t* __restrict__ d_pos,
    int32_t* __restrict__ out_tokens) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float* lb = logits + (size_t)b * UNPADDED_VOCAB;

    float inv_t = cfg->inv_temp;
    float top_p = cfg->top_p;
    int top_k = cfg->top_k;
    if (top_k <= 0 || top_k > 64) top_k = 64;

    // 1. Greedy if inv_temp == 0
    if (inv_t <= 0.0f) {
        float best_v = -1e30f;
        int best_i = 0;
        for (int i = tid; i < UNPADDED_VOCAB; i += 256) {
            float v = lb[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        __shared__ float sm_v[8];
        __shared__ int sm_i[8];
        if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_i; }
        __syncthreads();
        if (tid == 0) {
            float gv = sm_v[0]; int gi = sm_i[0];
            for (int w = 1; w < 8; ++w) if (sm_v[w] > gv) { gv = sm_v[w]; gi = sm_i[w]; }
            out_tokens[b] = gi;
        }
        return;
    }

    // 2. Iteratively extract top-K candidates in shared memory (K <= 64, fast!)
    __shared__ float sm_v[8], cand_v[64];
    __shared__ int sm_i[8], cand_i[64];
    __shared__ float s_prev_max;
    __shared__ int s_prev_idx;

    if (tid == 0) { s_prev_max = 1e30f; s_prev_idx = -1; }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float bv = -1e30f;
        int bi = 0;
        float ceiling = s_prev_max;
        int cidx = s_prev_idx;
        for (int i = tid; i < UNPADDED_VOCAB; i += 256) {
            float v = lb[i];
            if ((v < ceiling || (v == ceiling && i > cidx)) && v > bv) {
                bv = v;
                bi = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = sm_v[0]; int gi = sm_i[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) { gv = sm_v[w]; gi = sm_i[w]; }
            }
            cand_v[k] = gv;
            cand_i[k] = gi;
            s_prev_max = gv;
            s_prev_idx = gi;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = cand_v[0];
        float probs[64];
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            probs[k] = expf((cand_v[k] - mx) * inv_t);
            sum += probs[k];
        }
        float inv_sum = 1.0f / sum;
        float cum = 0.0f;
        int cutoff = top_k;
        for (int k = 0; k < top_k; ++k) {
            probs[k] *= inv_sum;
            cum += probs[k];
            if (cum >= top_p) { cutoff = k + 1; break; }
        }
        float renorm = 0.0f;
        for (int k = 0; k < cutoff; ++k) renorm += probs[k];
        uint64_t h = splitmix64(cfg->seed ^ (static_cast<uint64_t>(*d_pos + b) * 0x9e3779b97f4a7c15ULL) ^ 0x517cc1b727220a95ULL);
        float u = u64_to_u01(h) * renorm;
        float acc = 0.0f;
        int picked = cand_i[0];
        for (int k = 0; k < cutoff; ++k) {
            acc += probs[k];
            if (u <= acc) { picked = cand_i[k]; break; }
        }
        out_tokens[b] = picked;
    }
}

__global__ void set_pos_kernel(int32_t* d_pos, int32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_pos = val;
}

__global__ void softcap_inplace_kernel(float* __restrict__ logits, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) logits[i] = softcap(logits[i], LOGIT_SOFTCAP);
}

} // namespace ink2

extern "C" {

void ink2_set_pos(int32_t* d_pos, int32_t val, void* stream) {
    ink2::set_pos_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(d_pos, val);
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
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B == 1) {
        llm5090::launch_pdl(ink2::attn_res_kernel<6, 4>, dim3(1), 256, s,
            block_states, n_blocks, block_stride_tokens, partial, queries, num_queries, out,
            static_cast<const __nv_bfloat16*>(nullptr), static_cast<__half*>(nullptr));
    } else {
        ink2::attn_res_kernel<6, 4><<<B, 256, 0, s>>>(
            block_states, n_blocks, block_stride_tokens, partial, queries, num_queries, out,
            nullptr, nullptr);
    }
}

void ink2_attn_res_norm_f16(
    const float* block_states, int32_t n_blocks, int32_t block_stride_tokens,
    const float* partial, const float* query, const void* norm_w,
    void* out_h, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* nw = static_cast<const __nv_bfloat16*>(norm_w);
    __half* oh = static_cast<__half*>(out_h);
    if (B == 1) {
        llm5090::launch_pdl(ink2::attn_res_kernel<6, 4>, dim3(1), 256, s,
            block_states, n_blocks, block_stride_tokens, partial, query, 1,
            static_cast<float*>(nullptr), nw, oh);
    } else {
        ink2::attn_res_kernel<6, 4><<<B, 256, 0, s>>>(
            block_states, n_blocks, block_stride_tokens, partial, query, 1, nullptr, nw, oh);
    }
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
    ink2::mg_qkv_stage1_kernel<<<dim3(B, 3), 256, 0, s>>>(hq, hk, hv, mq, mk, mv, hmn);
    ink2::mg_qkv_stage2_kernel<<<dim3(ink2::GATE_RANK / 4, 3 * B), 128, 0, s>>>(
        static_cast<const __nv_bfloat16*>(wdn_q),
        static_cast<const __nv_bfloat16*>(wdn_k),
        static_cast<const __nv_bfloat16*>(wdn_v),
        hmn, scratch_z, B);
    ink2::mg_qkv_stage3_kernel<<<dim3((ink2::H + 127) / 128, 3 * B), 128, 0, s>>>(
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

void ink2_message_gate_norm_f16(
    const float* h_in, const float* m_in,
    const void* w_dn, const void* w_fg, const void* w_gn, const void* norm_w,
    void* scratch_bf16, float* scratch_z, float* scratch_out,
    void* out_h, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    __nv_bfloat16* hn = static_cast<__nv_bfloat16*>(scratch_bf16);
    __nv_bfloat16* mn = hn + (size_t)B * ink2::H;
    ink2::mg_stage1_norm_pair_kernel<<<B, 256, 0, s>>>(h_in, m_in, hn, mn);
    ink2::mg_stage2_down_kernel<<<dim3(ink2::GATE_RANK / 4, B), 128, 0, s>>>(
        static_cast<const __nv_bfloat16*>(w_dn), hn, mn, scratch_z);
    ink2::mg_stage3_up_blend_kernel<<<dim3((ink2::H + 127) / 128, B), 128, 0, s>>>(
        h_in, m_in, static_cast<const __nv_bfloat16*>(w_fg),
        static_cast<const __nv_bfloat16*>(w_gn), scratch_z, scratch_out);
    ink2::rmsnorm_f16_kernel<<<B, 256, 0, s>>>(
        scratch_out, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h));
}

void ink2_bf16_linear_h(
    const void* w, const void* x_h, float* y, void* bf16_scratch,
    int32_t N, int32_t K, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w);
    const __half* xh = static_cast<const __half*>(x_h);
    if (B <= 8) {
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
    // B > 8: cuBLAS BF16 Tensor Core GEMM!
    size_t x_elems = (size_t)B * K;
    __nv_bfloat16* x_bf16 = static_cast<__nv_bfloat16*>(bf16_scratch);
    int blocks = (int)((((x_elems + 3) / 4) + 255) / 256);
    ink2::f16_to_bf16_vec_kernel<<<blocks, 256, 0, s>>>(xh, x_bf16, x_elems);
    cublasHandle_t h = ink2::get_cublas(s);
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, B, K,
        &alpha, wb, CUDA_R_16BF, K,
        x_bf16, CUDA_R_16BF, K,
        &beta, y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[ink2] cublasGemmEx failed: %d\n", (int)st);
        std::exit(1);
    }
}

void ink2_fused_attn_projs_b1(
    const void* wq, const void* wk, const void* wv,
    const void* wr, const void* wg, const void* wsink,
    const void* wk_dyn, const void* wv_dyn,
    const void* xq_h, const void* xk_h, const void* xv_h,
    float* out_q, float* out_k, float* out_v,
    float* out_r, float* out_g, float* out_sink,
    float* out_k_dyn, float* out_v_dyn,
    void* stream) {
    int total = (wk_dyn != nullptr) ? 8664 : 8600;
    int grid = (total + 3) / 4;
    llm5090::launch_pdl(
        ink2::fused_attn_projs_b1_kernel, dim3(grid), 128, static_cast<cudaStream_t>(stream),
        static_cast<const __nv_bfloat16*>(wq), static_cast<const __nv_bfloat16*>(wk),
        static_cast<const __nv_bfloat16*>(wv), static_cast<const __nv_bfloat16*>(wr),
        static_cast<const __nv_bfloat16*>(wg), static_cast<const __nv_bfloat16*>(wsink),
        static_cast<const __nv_bfloat16*>(wk_dyn), static_cast<const __nv_bfloat16*>(wv_dyn),
        static_cast<const __half*>(xq_h), static_cast<const __half*>(xk_h), static_cast<const __half*>(xv_h),
        out_q, out_k, out_v, out_r, out_g, out_sink, out_k_dyn, out_v_dyn);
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
    ink2::prep_q_kernel<<<dim3(ink2::NUM_HEADS, B), 128, 0, s>>>(
        q, static_cast<const __nv_bfloat16*>(q_scale), d_pos, is_global);
    ink2::prep_rel_bias_kernel<<<dim3(ink2::NUM_HEADS, B), 256, 0, s>>>(
        r_in, static_cast<const __nv_bfloat16*>(r_scale),
        static_cast<const __nv_bfloat16*>(r_proj), rel_bias, d_pos, is_global);
    ink2::prep_store_kv_kernel<<<dim3(ink2::NUM_KV_HEADS, B), 128, 0, s>>>(
        k_in, v_in, k_cache, v_cache, k_scale, v_scale, kv_fmt, kv_cap, is_global ? 0 : 1, d_pos);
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
            ink2::attn_swa_splitk_kernel<<<dim3(ink2::SWA_SPLIT_K, ink2::NUM_HEADS, B), 128, 0, s>>>(
                q, rel_bias, k_cache, v_cache, k_scale, v_scale, kv_fmt, split_buf, d_pos);
            ink2::attn_swa_reduce_kernel<<<dim3(ink2::NUM_HEADS, B), 128, 0, s>>>(
                split_buf, gate, sink, oh);
        } else {
            ink2::attn_swa_decode_kernel<<<dim3(ink2::NUM_HEADS, B), 128, 0, s>>>(
                q, gate, rel_bias, sink, k_cache, v_cache, k_scale, v_scale, kv_fmt, oh, d_pos);
        }
    } else if (B <= 8) {
        ink2::attn_global_splitk_kernel<<<dim3(ink2::SPLIT_K, ink2::NUM_HEADS, B), 128, 0, s>>>(
            q, rel_bias, k_cache, v_cache, k_scale, v_scale, kv_fmt, split_buf, d_pos);
        ink2::attn_global_reduce_kernel<<<dim3(ink2::NUM_HEADS, B), 128, 0, s>>>(
            split_buf, gate, sink, oh);
    } else {
        ink2::attn_prefill_kernel<<<dim3(ink2::NUM_HEADS, B), 128, 0, s>>>(
            q, gate, rel_bias, sink, k_cache, v_cache, k_scale, v_scale, kv_fmt, 0, oh, d_pos);
    }
}

void ink2_moe_router(
    const void* x_h, const void* gate_w, const float* gate_bias,
    float* router_logits, int32_t* topk_ids, float* topk_weights, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    ink2::moe_router_proj_kernel<<<dim3(ink2::NUM_EXPERTS / 4, B), 128, 0, s>>>(
        static_cast<const __half*>(x_h), static_cast<const __nv_bfloat16*>(gate_w), router_logits);
    ink2::moe_router_topk_kernel<<<B, 128, 0, s>>>(router_logits, gate_bias, topk_ids, topk_weights);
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

    if (B <= 8) {
        dim3 g1((ink2::INTER + 3) / 4, B * ink2::TOP_K);
        dim3 g2((ink2::H + 3) / 4, B);
        if (B == 1) {
            llm5090::launch_pdl(ink2::moe_nvfp4_w13_kernel, g1, 128, s, d13, w13_scales, w13_factors, xh, topk_ids, ih);
            llm5090::launch_pdl(ink2::moe_nvfp4_w2_sum_kernel, g2, 128, s, d2, w2_scales, w2_factors, ih, topk_ids, topk_weights, y_out);
        } else {
            ink2::moe_nvfp4_w13_kernel<<<g1, 128, 0, s>>>(d13, w13_scales, w13_factors, xh, topk_ids, ih);
            ink2::moe_nvfp4_w2_sum_kernel<<<g2, 128, 0, s>>>(d2, w2_scales, w2_factors, ih, topk_ids, topk_weights, y_out);
        }
    } else {
        ink2::moe_group_tokens_kernel<<<1, 128, 0, s>>>(topk_ids, B * ink2::TOP_K, exp_offsets, sorted_pairs);
        dim3 g1((ink2::INTER + 3) / 4, ink2::NUM_EXPERTS);
        ink2::moe_nvfp4_w13_grouped_kernel<<<g1, 128, 0, s>>>(d13, w13_scales, w13_factors, xh, exp_offsets, sorted_pairs, ih);
        CUDA_CHECK(cudaMemsetAsync(y_out, 0, (size_t)B * ink2::H * sizeof(float), s));
        dim3 g2((ink2::H + 3) / 4, ink2::NUM_EXPERTS);
        ink2::moe_nvfp4_w2_grouped_kernel<<<g2, 128, 0, s>>>(d2, w2_scales, w2_factors, ih, topk_weights, exp_offsets, sorted_pairs, y_out);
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

    if (B <= 8) {
        dim3 g1((ink2::INTER + 3) / 4, B * ink2::TOP_K);
        dim3 g2((ink2::H + 3) / 4, B);
        if (B == 1) {
            llm5090::launch_pdl(ink2::moe_mxfp8_w13_kernel, g1, 128, s, d13, w13_scales, xh, topk_ids, ih);
            llm5090::launch_pdl(ink2::moe_mxfp8_w2_sum_kernel, g2, 128, s, d2, w2_scales, ih, topk_ids, topk_weights, y_out);
        } else {
            ink2::moe_mxfp8_w13_kernel<<<g1, 128, 0, s>>>(d13, w13_scales, xh, topk_ids, ih);
            ink2::moe_mxfp8_w2_sum_kernel<<<g2, 128, 0, s>>>(d2, w2_scales, ih, topk_ids, topk_weights, y_out);
        }
    } else {
        ink2::moe_group_tokens_kernel<<<1, 128, 0, s>>>(topk_ids, B * ink2::TOP_K, exp_offsets, sorted_pairs);
        dim3 g1((ink2::INTER + 3) / 4, ink2::NUM_EXPERTS);
        ink2::moe_mxfp8_w13_grouped_kernel<<<g1, 128, 0, s>>>(d13, w13_scales, xh, exp_offsets, sorted_pairs, ih);
        CUDA_CHECK(cudaMemsetAsync(y_out, 0, (size_t)B * ink2::H * sizeof(float), s));
        dim3 g2((ink2::H + 3) / 4, ink2::NUM_EXPERTS);
        ink2::moe_mxfp8_w2_grouped_kernel<<<g2, 128, 0, s>>>(d2, w2_scales, ih, topk_weights, exp_offsets, sorted_pairs, y_out);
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

void ink2_lm_head_sample(
    const void* unembed, const void* x_h,
    int32_t* out_tokens, float* out_logits,
    float* scratch_val, int32_t* scratch_idx,
    const llm5090::SampleConfig* sample_cfg, const int32_t* d_pos,
    int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* wu = static_cast<const __nv_bfloat16*>(unembed);
    const __half* xh = static_cast<const __half*>(x_h);

    float* logits_dst = (sample_cfg != nullptr || out_logits != nullptr) ? out_logits : nullptr;
    ink2::unembed_softcap_b1_kernel<<<dim3(ink2::LM_BLOCKS, B), 128, 0, s>>>(
        wu, xh, logits_dst, scratch_val, scratch_idx, B);
    if (sample_cfg != nullptr) {
        ink2::stoch_sample_kernel<<<B, 256, 0, s>>>(out_logits, sample_cfg, d_pos, out_tokens);
    } else {
        ink2::argmax_reduce_kernel<<<B, 256, 0, s>>>(scratch_val, scratch_idx, out_tokens);
    }
}

} // extern "C"

// Official DSpark 3-Layer Block Drafter + Folded Markov RNN Head for Inkling-2-Mini (Blackwell sm_120a).
// Architecture & algorithm adapted from Inkling-2-Mini DSpark specification and squid5090 (Apache-2.0):
// - 4 target taps (visits 5, 23, 41, 48) fused via softmax(fuse_weight) -> 3 draft layer ctx KV + markov f_ring
// - 3 dense NVFP4 layers (L0/L2 SWA local BF16 ring, L1 global BF16/FP8/Q4 KV) over 8-row [anchor, mask x7] block
// - Blackwell Tensor Core mma.m16n8k16 NVFP4 base_logits[K, Vd] + folded Markov RNN (fold_w = unembed @ hidden_out_w)
// - Optional pruned bilingual draft vocab (49K/32K) + inverse LUT for exact Leviathan/Chen stochastic rejection sampling!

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

extern "C" void le5090_launch_linear_h(
    const llm5090::LinearWeight* w, const void* x_h, float* y, int32_t B, void* stream);

namespace ink2_ds {

using llm5090::LinearWeight;
using llm5090::WeightKind;
using llm5090::SampleConfig;
using llm5090::ld_stream_u4;
using llm5090::ld_stream_u2;
using llm5090::ld_scale_u16;
using llm5090::ld_scale_u8;
using llm5090::ld_dep_f32;
using llm5090::cvt_e2m1x8_to_half2x4;
using llm5090::cvt_e4m3x2_to_half2;
using llm5090::cvt_e4m3_to_float;
using llm5090::mma_m16n8k16_f32_f16;
using llm5090::pdl_wait;
using llm5090::pdl_trigger;
using llm5090::launch_pdl;
using llm5090::fast_sigmoid;
using llm5090::fast_tanh;
using llm5090::warp_sum;
using llm5090::half_warp_sum;
using llm5090::warp_max;

constexpr int H = 2304;
constexpr int NUM_HEADS = 24;
constexpr int NUM_KV_HEADS = 8;
constexpr int GQA = 3;
constexpr int HD = 128;
constexpr int Q_DIM = NUM_HEADS * HD;     // 3072
constexpr int KV_DIM = NUM_KV_HEADS * HD; // 1024
constexpr int QKV_STRIDE = Q_DIM + 2 * KV_DIM; // 5120
constexpr int MTP_LAYERS = 3;
constexpr int MTP_INTER = 9216;
constexpr int MTP_BLOCK = 8;
constexpr int MTP_MAX_DRAFTS = 7;
constexpr int MTP_MARKOV_RANK = 256;
constexpr int SWA_WIN = 1024;
constexpr int KV_Q4_GROUPS = HD / 32; // 4
constexpr int SPLIT_K = 64;
constexpr float RMS_EPS = 1e-6f;
constexpr float INV_SQRT_HD = 0.08838834764831845f;
constexpr float MTP_ROPE_THETA = 1000000.0f;
constexpr float FINAL_SOFTCAP = 30.0f;
constexpr int DSPARK_UNEMBED_BLOCKS = 680;
constexpr int MARKOV_BLOCKS = 340;

static cublasHandle_t g_ds_cublas = nullptr;
static cublasHandle_t get_ds_cublas(cudaStream_t stream) {
    if (!g_ds_cublas) {
        cublasCreate(&g_ds_cublas);
        cublasSetMathMode(g_ds_cublas, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(g_ds_cublas, stream);
    return g_ds_cublas;
}

__device__ __forceinline__ float hash_gumbel(uint64_t seed, int32_t pos, int32_t idx) {
    uint64_t h = seed ^ ((uint64_t)(uint32_t)pos * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(uint32_t)idx * 0xbf58476d1ce4e5b9ULL);
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    h ^= (h >> 31);
    float u = fmaxf((float)((h >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f), 1e-7f);
    return -logf(-logf(u));
}

__device__ __forceinline__ float nvfp4_block16_dot(uint2 w8, const __half2* xh) {
    __half2 wh[8];
    cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
    cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
    __half2 p0 = __hmul2(wh[0], xh[0]);
    __half2 p1 = __hmul2(wh[1], xh[1]);
    p0 = __hfma2(wh[2], xh[2], p0);
    p1 = __hfma2(wh[3], xh[3], p1);
    p0 = __hfma2(wh[4], xh[4], p0);
    p1 = __hfma2(wh[5], xh[5], p1);
    p0 = __hfma2(wh[6], xh[6], p0);
    p1 = __hfma2(wh[7], xh[7], p1);
    float2 pf = __half22float2(__hadd2(p0, p1));
    return pf.x + pf.y;
}

// ============================================================================
// Load-time setup kernels: split rnn_proj & fold unembed @ hidden_out
// ============================================================================
__global__ void split_dspark_rnn_kernel(
    const __nv_bfloat16* __restrict__ full_w, // [768, 5120]
    __nv_bfloat16* __restrict__ w_sp,         // [768, 512]
    __nv_bfloat16* __restrict__ w_h,          // [768, 2304]
    __nv_bfloat16* __restrict__ w_f) {        // [768, 2304]
    int r = blockIdx.x; // 0..767
    int c = threadIdx.x;
    const __nv_bfloat16* src = full_w + (size_t)r * (512 + 2 * H);
    for (int i = c; i < 512; i += 256) w_sp[(size_t)r * 512 + i] = src[i];
    for (int i = c; i < H; i += 256) w_h[(size_t)r * H + i] = src[512 + i];
    for (int i = c; i < H; i += 256) w_f[(size_t)r * H + i] = src[512 + H + i];
}

__global__ void compute_fold_b_kernel(
    const __nv_bfloat16* __restrict__ unembed_sub, // [Vd, 2304]
    const __nv_bfloat16* __restrict__ hidden_b,    // [2304]
    float* __restrict__ fold_b,                    // [Vd]
    int Vd) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= Vd) return;
    const uint4* wr = reinterpret_cast<const uint4*>(unembed_sub + (size_t)row * H);
    const uint4* br = reinterpret_cast<const uint4*>(hidden_b);
    float acc = 0.0f;
    for (int blk = lane; blk < (H >> 3); blk += 32) {
        uint4 w8 = ld_stream_u4(wr + blk);
        uint4 b8 = __ldg(br + blk);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&b8);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fw = __bfloat1622float2(wb[k]), fb = __bfloat1622float2(bb[k]);
            acc = fmaf(fw.x, fb.x, fmaf(fw.y, fb.y, acc));
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) fold_b[row] = acc;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void copy_taps_kernel(
    const float* __restrict__ src, float* __restrict__ taps, int slot, int B) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * H;
    if (idx < total) taps[(size_t)slot * total + idx] = src[idx];
}

// ============================================================================
// 1. DSpark Commit: mix 4 target taps -> 3 layer ctx KV caches + markov f_ring
// ============================================================================
__global__ void __launch_bounds__(256)
dspark_mix_h_kernel(
    const float* __restrict__ taps,       // [4, B, H]
    int B,
    const float* __restrict__ fuse_alpha, // [4, 4]
    const __nv_bfloat16* __restrict__ n0,
    const __nv_bfloat16* __restrict__ n1,
    const __nv_bfloat16* __restrict__ n2,
    const __nv_bfloat16* __restrict__ n3,
    __half* __restrict__ out_mix_h,       // [3, B, H] FP16 for NVFP4 w_kv_ctx!
    float* __restrict__ f_ring,           // [16, H]
    const int32_t* __restrict__ d_pos) {
    int b = blockIdx.x;
    int m = blockIdx.y; // 0..3
    int tid = threadIdx.x;
    float a0 = fuse_alpha[m * 4 + 0];
    float a1 = fuse_alpha[m * 4 + 1];
    float a2 = fuse_alpha[m * 4 + 2];
    float a3 = fuse_alpha[m * 4 + 3];

    const float* t0 = taps + ((size_t)0 * B + b) * H;
    const float* t1 = taps + ((size_t)1 * B + b) * H;
    const float* t2 = taps + ((size_t)2 * B + b) * H;
    const float* t3 = taps + ((size_t)3 * B + b) * H;

    float vals[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float v = a0 * t0[d] + a1 * t1[d] + a2 * t2[d] + a3 * t3[d];
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8], s_ir;
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        s_ir = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
    }
    __syncthreads();

    const __nv_bfloat16* nw = (m == 0) ? n0 : (m == 1 ? n1 : (m == 2 ? n2 : n3));
    float ir = s_ir;
    if (m < 3) {
        __half* dst = out_mix_h + ((size_t)m * B + b) * H;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int d = tid + i * 256;
            dst[d] = __float2half(vals[i] * ir * __bfloat162float(nw[d]));
        }
    } else {
        int slot = ((*d_pos) + b) & 15;
        float* dst = f_ring + (size_t)slot * H;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int d = tid + i * 256;
            dst[d] = vals[i] * ir * __bfloat162float(nw[d]);
        }
    }
}

template <int KV_FMT>
__device__ __forceinline__ void store_ds_kv_128(
    float v, int slot, int h, int tid, void* cache, void* scale, float* sm) {
    int lane = tid & 31;
    int warp = tid >> 5;
    size_t tok_off = (size_t)slot * KV_DIM + h * HD;
    if constexpr (KV_FMT == 0) {
        reinterpret_cast<__nv_bfloat16*>(cache)[tok_off + tid] = __float2bfloat16(v);
    } else if constexpr (KV_FMT == 1) {
        float mx = warp_max(fabsf(v));
        if (lane == 0) sm[warp] = mx;
        __syncthreads();
        __shared__ float s_inv;
        if (warp == 0) {
            float gm = warp_max((lane < 4) ? sm[lane] : 0.0f);
            if (lane == 0) {
                float sc = fmaxf(gm / 448.0f, 1e-8f);
                reinterpret_cast<float*>(scale)[(size_t)slot * NUM_KV_HEADS + h] = sc;
                s_inv = 1.0f / sc;
            }
        }
        __syncthreads();
        __nv_fp8_e4m3 q(v * s_inv);
        reinterpret_cast<uint8_t*>(cache)[tok_off + tid] = q.__x;
    } else {
        float mn = v, mx = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, off));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        float sc = fmaxf((mx - mn) * (1.0f / 15.0f), 1e-8f);
        int q = max(0, min(15, __float2int_rn((v - mn) / sc)));
        int q_hi = __shfl_down_sync(0xffffffffu, q, 1);
        if ((lane & 1) == 0) {
            size_t bidx = (size_t)slot * (KV_DIM >> 1) + (h * HD + tid) / 2;
            reinterpret_cast<uint8_t*>(cache)[bidx] = static_cast<uint8_t>(q | (q_hi << 4));
        }
        if (lane == 0) {
            size_t sidx = ((size_t)slot * NUM_KV_HEADS + h) * KV_Q4_GROUPS + warp;
            reinterpret_cast<__half2*>(scale)[sidx] = __floats2half2_rn(sc, mn);
        }
    }
}

template <int KV_FMT>
__global__ void __launch_bounds__(128)
dspark_store_ctx_kv_kernel(
    const float* __restrict__ kv,             // [sub_b, 2*1024]
    const __nv_bfloat16* __restrict__ k_norm, // [128]
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    void* __restrict__ k_scale,
    void* __restrict__ v_scale,
    int cap,
    int pos_offset,
    const int32_t* __restrict__ d_pos) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int pos = (*d_pos) + pos_offset + b;
    int slot = pos % cap;

    const float* kp = kv + (size_t)b * (2 * KV_DIM) + h * HD;
    const float* vp = kv + (size_t)b * (2 * KV_DIM) + KV_DIM + h * HD;

    __shared__ float sm[4];
    store_ds_kv_128<KV_FMT>(vp[tid], slot, h, tid, v_cache, v_scale, sm);
    __syncthreads();

    float kv_val = kp[tid];
    float sq = warp_sum(kv_val * kv_val);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    __shared__ float s_ir;
    if (tid == 0) s_ir = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / (float)HD) + RMS_EPS);
    __syncthreads();

    __shared__ float kn[HD];
    kn[tid] = kv_val * s_ir * __bfloat162float(k_norm[tid]);
    __syncthreads();

    if (tid < 64) {
        float freq = 1.0f / powf(MTP_ROPE_THETA, (float)(2 * tid) * (1.0f / (float)HD));
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = kn[tid], x1 = kn[tid + 64];
        kn[tid] = x0 * c - x1 * s;
        kn[tid + 64] = x0 * s + x1 * c;
    }
    __syncthreads();
    store_ds_kv_128<KV_FMT>(kn[tid], slot, h, tid, k_cache, k_scale, sm);
}

// ============================================================================
// 2. DSpark Draft Block Forward (3 Dense NVFP4 Layers + GQA=3 Context Attn)
// ============================================================================
__global__ void __launch_bounds__(256)
dspark_init_block_kernel(
    const __nv_bfloat16* __restrict__ embed,
    const __nv_bfloat16* __restrict__ embed_norm,
    const __nv_bfloat16* __restrict__ mask_embed,
    const int32_t* __restrict__ d_anchor,
    float* __restrict__ block_x) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    float* dst = block_x + (size_t)r * H;
    if (r == 0) {
        int tok = *d_anchor;
        if (tok < 0) tok = 0;
        const __nv_bfloat16* row = embed + (size_t)tok * H;
        float vals[9];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int d = tid + i * 256;
            float v = __bfloat162float(row[d]);
            vals[i] = v;
            sq = fmaf(v, v, sq);
        }
        sq = warp_sum(sq);
        __shared__ float sm[8], s_ir;
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += sm[i];
            s_ir = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
        }
        __syncthreads();
        float ir = s_ir;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int d = tid + i * 256;
            dst[d] = vals[i] * ir * __bfloat162float(embed_norm[d]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int d = tid + i * 256;
            dst[d] = __bfloat162float(mask_embed[d]);
        }
    }
}

__global__ void __launch_bounds__(256)
dspark_rmsnorm_h_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_f,
    __half* __restrict__ out_h) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    const float* xb = x + (size_t)r * H;
    float vals[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float v = xb[d];
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8], s_ir;
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        s_ir = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
    }
    __syncthreads();
    float ir = s_ir;
    float* of = out_f ? (out_f + (size_t)r * H) : nullptr;
    __half* oh = out_h + (size_t)r * H;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float v = vals[i] * ir * __bfloat162float(w[d]);
        oh[d] = __float2half(v);
        if (of) of[d] = v;
    }
}

// Fused block_x += y + RMSNorm(block_x) -> out_h (and optional out_f for rows 1..num_drafts)
__global__ void __launch_bounds__(256)
dspark_add_rmsnorm_h_kernel(
    float* __restrict__ x,
    const float* __restrict__ y,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_f,
    __half* __restrict__ out_h,
    int row_offset,
    int norm_count) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    float* xb = x + (size_t)r * H;
    const float* yb = y + (size_t)r * H;
    float vals[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float v = xb[d] + yb[d];
        xb[d] = v;
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    int nr = r - row_offset;
    if (nr < 0 || nr >= norm_count) return;
    sq = warp_sum(sq);
    __shared__ float sm[8], s_ir;
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        s_ir = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
    }
    __syncthreads();
    float ir = s_ir;
    float* of = out_f ? (out_f + (size_t)nr * H) : nullptr;
    __half* oh = out_h + (size_t)nr * H;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float v = vals[i] * ir * __bfloat162float(w[d]);
        oh[d] = __float2half(v);
        if (of) of[d] = v;
    }
}

__global__ void __launch_bounds__(128)
dspark_block_qk_rope_kernel(
    float* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    const int32_t* __restrict__ d_pos) {
    int r = blockIdx.x;
    int h = blockIdx.y; // 0..23 Q, 24..31 K
    int tid = threadIdx.x;
    int pos = (*d_pos) + r;

    float* vec = (h < 24)
        ? (qkv + (size_t)r * QKV_STRIDE + h * HD)
        : (qkv + (size_t)r * QKV_STRIDE + Q_DIM + (h - 24) * HD);
    const __nv_bfloat16* nw = (h < 24) ? q_norm : k_norm;

    float val = vec[tid];
    float sq = warp_sum(val * val);
    __shared__ float sm[4], s_ir;
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) s_ir = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / (float)HD) + RMS_EPS);
    __syncthreads();

    __shared__ float vn[HD];
    vn[tid] = val * s_ir * __bfloat162float(nw[tid]);
    __syncthreads();

    if (tid < 64) {
        float freq = 1.0f / powf(MTP_ROPE_THETA, (float)(2 * tid) * (1.0f / (float)HD));
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = vn[tid], x1 = vn[tid + 64];
        vec[tid] = x0 * c - x1 * s;
        vec[tid + 64] = x0 * s + x1 * c;
    }
}

__device__ __forceinline__ float4 load_ds_kv_f4(
    const void* cache, const void* scale, int kv_fmt, int slot, int kvh, int d4) {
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
        return make_float4(
            fmaf((float)(raw & 0xFu), sm.x, sm.y),
            fmaf((float)((raw >> 4) & 0xFu), sm.x, sm.y),
            fmaf((float)((raw >> 8) & 0xFu), sm.x, sm.y),
            fmaf((float)((raw >> 12) & 0xFu), sm.x, sm.y));
    }
}

// GQA=3 + 8-row grouped Split-K over DSpark Global Layer 1 context KV!
// Reads each global KV token ONCE across all 3 GQA heads x 8 block rows = 24 queries!
// Grid = (SPLIT_K=64, NUM_KV_HEADS=8) -> 512 CTAs, 128 threads (4 warps)!
__global__ void __launch_bounds__(128)
dspark_global_splitk_kernel(
    const float* __restrict__ qkv, // [8, QKV_STRIDE]
    const void* __restrict__ ck,
    const void* __restrict__ cv,
    const void* __restrict__ cks,
    const void* __restrict__ cvs,
    int kv_fmt,
    int cap,
    const int32_t* __restrict__ d_pos,
    float* __restrict__ split_buf) { // [24, 8, SPLIT_K, HD + 4]
    int sp = blockIdx.x;
    int kvh = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int d4 = lane * 4;

    int p = *d_pos;
    int max_win = max(0, cap - MTP_MAX_DRAFTS);
    int first = (p > max_win) ? (p - max_win) : 0;
    int total_len = p - first;
    int chunk = (total_len + SPLIT_K - 1) / SPLIT_K;
    int t0 = first + sp * chunk;
    int t1 = min(p, t0 + chunk);

    if (t0 >= t1 || p <= 0) {
        if (tid < 24) {
            int gq = tid / 8;
            int r = tid % 8;
            int h = kvh * GQA + gq;
            float* out_sp = split_buf + (((size_t)h * MTP_BLOCK + r) * SPLIT_K + sp) * (HD + 4);
            out_sp[HD] = -1e30f;
            out_sp[HD + 1] = 0.0f;
        }
        return;
    }

    // Load all 24 queries (3 GQA heads x 8 rows) into registers!
    float4 qv[24];
    float m[24], l[24];
    float4 acc[24];
    #pragma unroll
    for (int qi = 0; qi < 24; ++qi) {
        int gq = qi / 8;
        int r = qi % 8;
        int h = kvh * GQA + gq;
        qv[qi] = *reinterpret_cast<const float4*>(qkv + (size_t)r * QKV_STRIDE + h * HD + d4);
        m[qi] = -1e30f;
        l[qi] = 0.0f;
        acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int t = t0 + warp; t < t1; t += 4) {
        int slot = t % cap;
        float4 kv = load_ds_kv_f4(ck, cks, kv_fmt, slot, kvh, d4);
        float4 vv = load_ds_kv_f4(cv, cvs, kv_fmt, slot, kvh, d4);
        #pragma unroll
        for (int qi = 0; qi < 24; ++qi) {
            float dot = fmaf(qv[qi].x, kv.x, fmaf(qv[qi].y, kv.y, fmaf(qv[qi].z, kv.z, qv[qi].w * kv.w)));
            float sc = warp_sum(dot) * INV_SQRT_HD;
            float mn = fmaxf(m[qi], sc);
            float al = __expf(m[qi] - mn);
            float pw = __expf(sc - mn);
            acc[qi].x = fmaf(acc[qi].x, al, pw * vv.x);
            acc[qi].y = fmaf(acc[qi].y, al, pw * vv.y);
            acc[qi].z = fmaf(acc[qi].z, al, pw * vv.z);
            acc[qi].w = fmaf(acc[qi].w, al, pw * vv.w);
            l[qi] = l[qi] * al + pw;
            m[qi] = mn;
        }
    }

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][HD];
    for (int qi = 0; qi < 24; ++qi) {
        if (lane == 0) { sm_m[warp] = m[qi]; sm_l[warp] = l[qi]; }
        *reinterpret_cast<float4*>(&sm_o[warp][d4]) = acc[qi];
        __syncthreads();
        if (warp == 0) {
            float gm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float gl = 0.0f;
            float4 go = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sm_l[w] > 0.0f) {
                    float sc = __expf(sm_m[w] - gm);
                    gl += sm_l[w] * sc;
                    float4 wo = *reinterpret_cast<const float4*>(&sm_o[w][d4]);
                    go.x = fmaf(wo.x, sc, go.x);
                    go.y = fmaf(wo.y, sc, go.y);
                    go.z = fmaf(wo.z, sc, go.z);
                    go.w = fmaf(wo.w, sc, go.w);
                }
            }
            int gq = qi / 8;
            int r = qi % 8;
            int h = kvh * GQA + gq;
            float* out_sp = split_buf + (((size_t)h * MTP_BLOCK + r) * SPLIT_K + sp) * (HD + 4);
            *reinterpret_cast<float4*>(out_sp + d4) = go;
            if (lane == 0) { out_sp[HD] = gm; out_sp[HD + 1] = gl; }
        }
        __syncthreads();
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(256)
dspark_block_attn_kernel(
    const float* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ ck,
    const __nv_bfloat16* __restrict__ cv,
    const float* __restrict__ split_buf,
    int cap, int window,
    const int32_t* __restrict__ d_pos,
    __half* __restrict__ out_h) {
    int h = blockIdx.x;
    int r = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int kvh = h / GQA;
    int d_off = lane * 4;

    int p = *d_pos;
    bool has_bulk = (window == 0 && split_buf != nullptr && p > 0);
    int first = (window > 0 && p > window) ? (p - window) : 0;

    float4 qv = *reinterpret_cast<const float4*>(qkv + (size_t)r * QKV_STRIDE + h * HD + d_off);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_val = -1e30f, d_val = 0.0f;

    if (!has_bulk && window > 0) {
        for (int t = first + warp; t < p; t += 8) {
            int slot = t % cap;
            uint2 k4 = __ldg(reinterpret_cast<const uint2*>(ck + (size_t)slot * KV_DIM + kvh * HD + d_off));
            uint2 v4 = __ldg(reinterpret_cast<const uint2*>(cv + (size_t)slot * KV_DIM + kvh * HD + d_off));
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&k4);
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v4);
            float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);
            float2 vf0 = __bfloat1622float2(vb[0]), vf1 = __bfloat1622float2(vb[1]);
            float dot = fmaf(qv.x, kf0.x, fmaf(qv.y, kf0.y, fmaf(qv.z, kf1.x, qv.w * kf1.y)));
            float score = warp_sum(dot) * INV_SQRT_HD;
            float mn = fmaxf(m_val, score);
            float al = __expf(m_val - mn);
            float pw = __expf(score - mn);
            d_val = d_val * al + pw;
            acc0 = fmaf(pw, vf0.x, acc0 * al);
            acc1 = fmaf(pw, vf0.y, acc1 * al);
            acc2 = fmaf(pw, vf1.x, acc2 * al);
            acc3 = fmaf(pw, vf1.y, acc3 * al);
            m_val = mn;
        }
    }

    // Bidirectional block KV (all 8 rows: warp `w` handles row `w`)
    {
        float4 bkv = *reinterpret_cast<const float4*>(qkv + (size_t)warp * QKV_STRIDE + Q_DIM + kvh * HD + d_off);
        float4 bvv = *reinterpret_cast<const float4*>(qkv + (size_t)warp * QKV_STRIDE + Q_DIM + KV_DIM + kvh * HD + d_off);
        float dot = fmaf(qv.x, bkv.x, fmaf(qv.y, bkv.y, fmaf(qv.z, bkv.z, qv.w * bkv.w)));
        float score = warp_sum(dot) * INV_SQRT_HD;
        float mn = fmaxf(m_val, score);
        float al = __expf(m_val - mn);
        float pw = __expf(score - mn);
        d_val = d_val * al + pw;
        acc0 = fmaf(pw, bvv.x, acc0 * al);
        acc1 = fmaf(pw, bvv.y, acc1 * al);
        acc2 = fmaf(pw, bvv.z, acc2 * al);
        acc3 = fmaf(pw, bvv.w, acc3 * al);
        m_val = mn;
    }

    __shared__ float sm_m[8], sm_d[8], sm_acc[8][HD];
    if (lane == 0) { sm_m[warp] = m_val; sm_d[warp] = d_val; }
    sm_acc[warp][d_off + 0] = acc0;
    sm_acc[warp][d_off + 1] = acc1;
    sm_acc[warp][d_off + 2] = acc2;
    sm_acc[warp][d_off + 3] = acc3;
    __syncthreads();

    if (tid < HD) {
        float gm = sm_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sm_m[w]);

        const float* sp_base = has_bulk ? (split_buf + ((size_t)h * MTP_BLOCK + r) * SPLIT_K * (HD + 4)) : nullptr;
        if (has_bulk) {
            for (int s = 0; s < SPLIT_K; ++s) gm = fmaxf(gm, sp_base[s * (HD + 4) + HD]);
        }

        float gd = 0.0f, go = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_d[w] > 0.0f) {
                float sc = __expf(sm_m[w] - gm);
                gd += sm_d[w] * sc;
                go += sm_acc[w][tid] * sc;
            }
        }
        if (has_bulk) {
            for (int s = 0; s < SPLIT_K; ++s) {
                float sd = sp_base[s * (HD + 4) + HD + 1];
                if (sd > 0.0f) {
                    float sc = __expf(sp_base[s * (HD + 4) + HD] - gm);
                    gd += sd * sc;
                    go += sp_base[s * (HD + 4) + tid] * sc;
                }
            }
        }
        out_h[(size_t)r * Q_DIM + h * HD + tid] = __float2half(go / gd);
    }
}

__global__ void dspark_swiglu_h_kernel(const float* __restrict__ gu, __half* __restrict__ out_h, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * MTP_INTER;
    if (idx < total) {
        int b = idx / MTP_INTER;
        int j = idx % MTP_INTER;
        float g = gu[(size_t)b * (2 * MTP_INTER) + j];
        float u = gu[(size_t)b * (2 * MTP_INTER) + MTP_INTER + j];
        out_h[idx] = __float2half((g * fast_sigmoid(g)) * u);
    }
}

__global__ void dspark_add_res_kernel(float* __restrict__ x, const float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// ============================================================================
// 3. Folded Markov Head: TC NVFP4 Base Logits + Coalesced RNN + Online Softmax
// ============================================================================
template <int K_CONST>
__global__ void __launch_bounds__(192)
dspark_base_logits_nvfp4_mma_kernel(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float gscale,
    const __half* __restrict__ normed_h, // [K_CONST, H]
    const float* __restrict__ fold_b,    // [V]
    float* __restrict__ out_base,        // [K_CONST, V]
    int V) {
    constexpr int SPLITK = 6;
    constexpr int U = 3; // 6 * 3 * 128 = 2304 exact!
    constexpr int CB = H >> 1;
    constexpr int SB = H >> 4;
    __shared__ __half s_xh[K_CONST][H];
    __shared__ float cs[SPLITK][16][8];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int c_base = warp * (4 * U) + t;

    pdl_wait();

    int total_x = K_CONST * H;
    for (int i = tid; i < total_x; i += 192) s_xh[i / H][i % H] = normed_h[i];
    __syncthreads();

    uint32_t xw[U][16];
    bool lx = (g < K_CONST);
    #pragma unroll
    for (int u = 0; u < U; ++u) {
        int col = (c_base + 4 * u) * 32;
        if (lx) {
            const uint4* xp = reinterpret_cast<const uint4*>(&s_xh[g][col]);
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                uint4 q = xp[v];
                xw[u][4 * v + 0] = q.x; xw[u][4 * v + 1] = q.y;
                xw[u][4 * v + 2] = q.z; xw[u][4 * v + 3] = q.w;
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 16; ++v) xw[u][v] = 0;
        }
    }

    auto decode32 = [](uint4 q, uint16_t s, uint32_t (&o)[16]) {
        __half2 sc = cvt_e4m3x2_to_half2(s);
        __half2 slo = __low2half2(sc), shi = __high2half2(sc);
        const uint32_t words[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            __half2 h0, h1, h2, h3;
            cvt_e2m1x8_to_half2x4(words[w], h0, h1, h2, h3);
            __half2 sm = (w < 2) ? slo : shi;
            __half2 p0 = __hmul2(h0, sm), p1 = __hmul2(h1, sm), p2 = __hmul2(h2, sm), p3 = __hmul2(h3, sm);
            o[4 * w + 0] = *reinterpret_cast<uint32_t*>(&p0);
            o[4 * w + 1] = *reinterpret_cast<uint32_t*>(&p1);
            o[4 * w + 2] = *reinterpret_cast<uint32_t*>(&p2);
            o[4 * w + 3] = *reinterpret_cast<uint32_t*>(&p3);
        }
    };

    int n_tiles = (V + 15) / 16;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        int r0 = tile * 16;
        int ra = r0 + g, rb = r0 + g + 8;
        bool la = (ra < V), lb = (rb < V);

        uint4 aq[U], bq[U];
        uint16_t as[U], bs[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            int c = c_base + 4 * u;
            if (la) {
                aq[u] = ld_stream_u4(w_data + (size_t)ra * CB + (size_t)c * 16);
                as[u] = ld_scale_u16(w_scales + (size_t)ra * SB + (size_t)c * 2);
            } else { aq[u] = make_uint4(0, 0, 0, 0); as[u] = 0; }
            if (lb) {
                bq[u] = ld_stream_u4(w_data + (size_t)rb * CB + (size_t)c * 16);
                bs[u] = ld_scale_u16(w_scales + (size_t)rb * SB + (size_t)c * 2);
            } else { bq[u] = make_uint4(0, 0, 0, 0); bs[u] = 0; }
        }

        float d[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            uint32_t a[16], b[16];
            decode32(aq[u], as[u], a);
            decode32(bq[u], bs[u], b);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                mma_m16n8k16_f32_f16(d[0], d[1], d[2], d[3],
                                     a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1],
                                     xw[u][2 * i], xw[u][2 * i + 1],
                                     d[0], d[1], d[2], d[3]);
            }
        }
        cs[warp][g][2 * t] = d[0];
        cs[warp][g][2 * t + 1] = d[1];
        cs[warp][g + 8][2 * t] = d[2];
        cs[warp][g + 8][2 * t + 1] = d[3];
        __syncthreads();

        for (int idx = tid; idx < 16 * K_CONST; idx += 192) {
            int r = idx / K_CONST;
            int k = idx % K_CONST;
            int row = r0 + r;
            if (row < V) {
                float s = cs[0][r][k] + cs[1][r][k] + cs[2][r][k] + cs[3][r][k] + cs[4][r][k] + cs[5][r][k];
                float fb = fold_b ? __ldg(fold_b + row) : 0.0f;
                out_base[(size_t)k * V + row] = s * gscale + fb;
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

template <int B_CONST>
__global__ void __launch_bounds__(128)
bf16_matvec_batched_kernel(
    const __nv_bfloat16* __restrict__ w, // [N, H]
    const float* __restrict__ x,         // [B_CONST, H]
    float* __restrict__ y,               // [B_CONST, N]
    int N) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)row * H);
    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;
    for (int blk = lane; blk < (H >> 3); blk += 32) {
        uint4 w8 = ld_stream_u4(wr + blk);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
        float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            const float4* xf = reinterpret_cast<const float4*>(x + (size_t)b * H);
            float4 x0 = __ldg(xf + blk * 2);
            float4 x1 = __ldg(xf + blk * 2 + 1);
            acc[b] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w,
                     fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[b]))))))));
        }
    }
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]);
        if (lane == 0) y[(size_t)b * N + row] = s;
    }
}

__global__ void copy_f_prev_zero_state_kernel(
    const float* __restrict__ f_ring, const int32_t* __restrict__ d_pos,
    float* __restrict__ out_f, float* __restrict__ state) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        int prev_p = (*d_pos) - 1;
        out_f[i] = (prev_p >= 0) ? f_ring[(size_t)(prev_p & 15) * H + i] : 0.0f;
    }
    if (i < MTP_MARKOV_RANK) state[i] = 0.0f;
}

__global__ void __launch_bounds__(128)
markov_rnn_proj_kernel(
    const __nv_bfloat16* __restrict__ rnn_w_sp,  // [768, 512]
    const __nv_bfloat16* __restrict__ rnn_bias,  // [768]
    const __nv_bfloat16* __restrict__ markov_w1, // [201024, 256]
    const float* __restrict__ c_h_i,             // [768]
    const float* __restrict__ c_f,               // [768]
    const int32_t* __restrict__ prev_tok_ptr,    // [1]
    const float* __restrict__ state,             // [256]
    float* __restrict__ out_raw) {               // [768]
    __shared__ float sp[512];
    int tid = threadIdx.x;
    int prev_tok = *prev_tok_ptr;
    if (prev_tok < 0) prev_tok = 0;
    const __nv_bfloat16* w1_row = markov_w1 + (size_t)prev_tok * MTP_MARKOV_RANK;
    sp[tid]       = state[tid];
    sp[128 + tid] = state[128 + tid];
    sp[256 + tid] = __bfloat162float(w1_row[tid]);
    sp[384 + tid] = __bfloat162float(w1_row[128 + tid]);
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int base_r = blockIdx.x * 32 + warp * 8;
    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        int r = base_r + rr;
        const uint4* wr = reinterpret_cast<const uint4*>(rnn_w_sp + (size_t)r * 512);
        float acc = 0.0f;
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int v = lane + iter * 32;
            uint4 w8 = ld_stream_u4(wr + v);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
            float2 wf0 = __bfloat1622float2(wb[0]), wf1 = __bfloat1622float2(wb[1]);
            float2 wf2 = __bfloat1622float2(wb[2]), wf3 = __bfloat1622float2(wb[3]);
            const float4* xf = reinterpret_cast<const float4*>(sp + (v << 3));
            float4 x0 = xf[0], x1 = xf[1];
            acc = fmaf(wf0.x, x0.x, fmaf(wf0.y, x0.y, fmaf(wf1.x, x0.z, fmaf(wf1.y, x0.w,
                  fmaf(wf2.x, x1.x, fmaf(wf2.y, x1.y, fmaf(wf3.x, x1.z, fmaf(wf3.y, x1.w, acc))))))));
        }
        float val = warp_sum(acc);
        if (lane == 0) out_raw[r] = val + __bfloat162float(rnn_bias[r]) + c_h_i[r] + c_f[r];
    }
}

__global__ void __launch_bounds__(256)
markov_fold_stage1_nvfp4_kernel(
    const uint8_t* __restrict__ fold_data,
    const uint8_t* __restrict__ fold_scales,
    float fold_gscale,
    const float* __restrict__ base_logits,
    const float* __restrict__ raw_rnn,
    float* __restrict__ state,
    float* __restrict__ blk_val,
    int32_t* __restrict__ blk_idx,
    float* __restrict__ blk_cm,
    float* __restrict__ blk_csum,
    float* __restrict__ out_step_probs,
    const SampleConfig* __restrict__ sample_cfg,
    int V) {
    pdl_wait();
    const bool write_logits = (out_step_probs != nullptr) && (sample_cfg != nullptr && sample_cfg->inv_temp > 0.0f);
    __shared__ __half s_lh[256];
    int tid = threadIdx.x;
    float lat_v = fast_tanh(ld_dep_f32(raw_rnn + 512 + tid));
    s_lh[tid] = __float2half(lat_v);
    if (blockIdx.x == 0) {
        float gate = fast_sigmoid(ld_dep_f32(raw_rnn + tid));
        float cand = fast_tanh(ld_dep_f32(raw_rnn + 256 + tid));
        state[tid] = gate * state[tid] + (1.0f - gate) * cand;
    }
    __syncthreads();

    int r_in_blk = tid >> 4; // 0..15 (16 rows/CTA)
    int lane = tid & 15;     // 0..15 (16 blocks of 16 = 256 EXACT!)
    int gr = blockIdx.x * 16 + r_in_blk;
    int tr = gridDim.x * 16;

    float bv = -1e30f;
    int32_t bi = 0;
    float cm = -1e30f;
    float csum = 0.0f;

    for (int row = gr; row < V; row += tr) {
        const uint2* wr = reinterpret_cast<const uint2*>(fold_data + (size_t)row * 128);
        const uint8_t* sr = fold_scales + (size_t)row * 16;
        uint2 w8 = ld_stream_u2(wr + lane);
        float sc = cvt_e4m3_to_float(ld_scale_u8(sr + lane));
        const __half2* xh = reinterpret_cast<const __half2*>(s_lh + (lane << 4));
        float acc = half_warp_sum(nvfp4_block16_dot(w8, xh) * sc) * fold_gscale;
        if (lane == 0) {
            float total = base_logits[row] + acc;
            if (total > bv) { bv = total; bi = row; }
            float cap = fast_tanh(total * (1.0f / FINAL_SOFTCAP)) * FINAL_SOFTCAP;
            if (write_logits) out_step_probs[row] = cap;
            if (cap > cm) {
                csum = (csum > 0.0f) ? (csum * __expf(cm - cap) + 1.0f) : 1.0f;
                cm = cap;
            } else {
                csum += __expf(cap - cm);
            }
        }
    }

    __shared__ float sv[16], scm[16], scs[16];
    __shared__ int32_t si[16];
    if (lane == 0) { sv[r_in_blk] = bv; si[r_in_blk] = bi; scm[r_in_blk] = cm; scs[r_in_blk] = csum; }
    __syncthreads();
    if (tid == 0) {
        bv = sv[0]; bi = si[0]; cm = scm[0]; csum = scs[0];
        for (int w = 1; w < 16; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
            if (scs[w] > 0.0f) {
                float nm = fmaxf(cm, scm[w]);
                csum = (csum > 0.0f ? csum * __expf(cm - nm) : 0.0f) + scs[w] * __expf(scm[w] - nm);
                cm = nm;
            }
        }
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
        blk_cm[blockIdx.x] = cm;
        blk_csum[blockIdx.x] = csum;
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(1024)
markov_fold_stage2_kernel(
    const float* __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    const float* __restrict__ blk_cm,
    const float* __restrict__ blk_csum,
    const int32_t* __restrict__ draft_vocab_ids,
    int32_t* __restrict__ out_tok,
    float* __restrict__ out_conf,
    float* __restrict__ out_step_probs,
    float* __restrict__ out_q_sel,
    int32_t* __restrict__ d_draft_is_delta,
    const SampleConfig* __restrict__ sample_cfg,
    const int32_t* __restrict__ d_pos,
    int step_idx,
    int V) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float bv = -1e30f;
    int32_t bi = 0;
    float cm = -1e30f;
    float csum = 0.0f;
    for (int i = tid; i < MARKOV_BLOCKS; i += 1024) {
        float v = blk_val[i];
        int32_t idx = blk_idx[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        float bcm = blk_cm[i], bcs = blk_csum[i];
        if (bcs > 0.0f) {
            float nm = fmaxf(cm, bcm);
            csum = (csum > 0.0f ? csum * __expf(cm - nm) : 0.0f) + bcs * __expf(bcm - nm);
            cm = nm;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        float om = __shfl_xor_sync(0xffffffffu, cm, off);
        float os = __shfl_xor_sync(0xffffffffu, csum, off);
        if (os > 0.0f) {
            float nm = fmaxf(cm, om);
            csum = (csum > 0.0f ? csum * __expf(cm - nm) : 0.0f) + os * __expf(om - nm);
            cm = nm;
        }
    }
    __shared__ float sv[32], scm[32], scs[32];
    __shared__ int32_t si[32];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; scm[warp] = cm; scs[warp] = csum; }
    __syncthreads();

    const bool do_sample = (sample_cfg != nullptr && sample_cfg->inv_temp > 0.0f && out_step_probs != nullptr);
    if (!do_sample) {
        if (warp == 0) {
            bv = sv[lane]; bi = si[lane]; cm = scm[lane]; csum = scs[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                float om = __shfl_xor_sync(0xffffffffu, cm, off);
                float os = __shfl_xor_sync(0xffffffffu, csum, off);
                if (os > 0.0f) {
                    float nm = fmaxf(cm, om);
                    csum = (csum > 0.0f ? csum * __expf(cm - nm) : 0.0f) + os * __expf(om - nm);
                    cm = nm;
                }
            }
            if (lane == 0) {
                *out_tok = draft_vocab_ids ? draft_vocab_ids[bi] : bi;
                if (out_conf) *out_conf = (csum > 0.0f) ? (1.0f / csum) : 0.0f;
                if (step_idx == 0 && d_draft_is_delta) *d_draft_is_delta = 0;
            }
        }
        return;
    }

    __shared__ float s_max_cap, s_conf, s_tau, s_inv_z;
    __shared__ int32_t s_greedy, s_picked;
    __shared__ unsigned long long hist_sum[256];
    __shared__ uint32_t hist_cnt[256];

    if (warp == 0) {
        bv = sv[lane]; bi = si[lane]; cm = scm[lane]; csum = scs[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            float om = __shfl_xor_sync(0xffffffffu, cm, off);
            float os = __shfl_xor_sync(0xffffffffu, csum, off);
            if (os > 0.0f) {
                float nm = fmaxf(cm, om);
                csum = (csum > 0.0f ? csum * __expf(cm - nm) : 0.0f) + os * __expf(om - nm);
                cm = nm;
            }
        }
        if (lane == 0) {
            s_max_cap = cm;
            s_greedy = bi;
            s_conf = (csum > 0.0f) ? (1.0f / csum) : 0.0f;
        }
    }
    __syncthreads();

    int32_t top_k = sample_cfg->top_k;
    if (top_k == 1) {
        for (int row = tid; row < V; row += 1024) out_step_probs[row] = (row == s_greedy) ? 1.0f : 0.0f;
        __syncthreads();
        if (tid == 0) {
            int32_t pk = s_greedy;
            *out_tok = draft_vocab_ids ? draft_vocab_ids[pk] : pk;
            if (out_q_sel) *out_q_sel = 1.0f;
            if (out_conf) *out_conf = s_conf;
            if (step_idx == 0 && d_draft_is_delta) *d_draft_is_delta = 0;
        }
        return;
    }

    float max_cap = s_max_cap;
    float inv_temp = sample_cfg->inv_temp;
    float top_p = sample_cfg->top_p;
    uint64_t draft_seed = sample_cfg->seed ^ 0xD5A2C1B39E3779B9ULL;
    int32_t pos = (d_pos ? (*d_pos) : 0) + step_idx;
    float2* probs2 = reinterpret_cast<float2*>(out_step_probs);
    int V2 = V >> 1;

    constexpr float HIST_RANGE = 20.0f;
    constexpr float HIST_SCALE = 256.0f / HIST_RANGE;
    if ((top_p > 0.0f && top_p < 0.9999f) || top_k > 0) {
        if (tid < 256) { hist_sum[tid] = 0ULL; hist_cnt[tid] = 0u; }
        __syncthreads();
        auto add_hist = [&](float lv) {
            float d = (max_cap - lv) * inv_temp;
            if (d < HIST_RANGE) {
                int bin = max(0, min(255, (int)(d * HIST_SCALE)));
                atomicAdd(&hist_sum[bin], (unsigned long long)(__expf(-d) * 16777216.0f + 0.5f));
                atomicAdd(&hist_cnt[bin], 1u);
            }
        };
        for (int i = tid; i < V2; i += 1024) {
            float2 lv = probs2[i];
            add_hist(lv.x);
            add_hist(lv.y);
        }
        if ((V & 1) && tid == 0) add_hist(out_step_probs[V - 1]);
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
            s_tau = max_cap - ((float)(cut_bin + 1) / HIST_SCALE) / inv_temp;
        }
        __syncthreads();
    } else {
        if (tid == 0) s_tau = max_cap - HIST_RANGE / inv_temp;
        __syncthreads();
    }

    float tau = s_tau;
    float local_z = 0.0f;
    float best_s = -1e30f;
    int32_t best_t = s_greedy;
    for (int i = tid; i < V2; i += 1024) {
        float2 lv = probs2[i];
        float e0 = 0.0f, e1 = 0.0f;
        if (lv.x >= tau) {
            e0 = __expf((lv.x - max_cap) * inv_temp);
            local_z += e0;
            float sc = (lv.x - max_cap) * inv_temp + hash_gumbel(draft_seed, pos, 2 * i);
            if (sc > best_s) { best_s = sc; best_t = 2 * i; }
        }
        if (lv.y >= tau) {
            e1 = __expf((lv.y - max_cap) * inv_temp);
            local_z += e1;
            float sc = (lv.y - max_cap) * inv_temp + hash_gumbel(draft_seed, pos, 2 * i + 1);
            if (sc > best_s) { best_s = sc; best_t = 2 * i + 1; }
        }
        probs2[i] = make_float2(e0, e1);
    }
    if ((V & 1) && tid == 0) {
        float l = out_step_probs[V - 1];
        if (l >= tau) {
            float e = __expf((l - max_cap) * inv_temp);
            out_step_probs[V - 1] = e;
            local_z += e;
            float sc = (l - max_cap) * inv_temp + hash_gumbel(draft_seed, pos, V - 1);
            if (sc > best_s) { best_s = sc; best_t = V - 1; }
        } else {
            out_step_probs[V - 1] = 0.0f;
        }
    }
    local_z = warp_sum(local_z);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float os = __shfl_xor_sync(0xffffffffu, best_s, off);
        int32_t ot = __shfl_xor_sync(0xffffffffu, best_t, off);
        if (os > best_s || (os == best_s && ot < best_t)) { best_s = os; best_t = ot; }
    }
    if (lane == 0) { scs[warp] = local_z; sv[warp] = best_s; si[warp] = best_t; }
    __syncthreads();
    if (warp == 0) {
        float tot_z = warp_sum(scs[lane]);
        best_s = sv[lane];
        best_t = si[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_xor_sync(0xffffffffu, best_s, off);
            int32_t ot = __shfl_xor_sync(0xffffffffu, best_t, off);
            if (os > best_s || (os == best_s && ot < best_t)) { best_s = os; best_t = ot; }
        }
        if (lane == 0) {
            s_inv_z = (tot_z > 0.0f) ? (1.0f / tot_z) : 0.0f;
            s_picked = best_t;
        }
    }
    __syncthreads();

    float inv_z = s_inv_z;
    for (int i = tid; i < V2; i += 1024) {
        float2 pv = probs2[i];
        if (pv.x != 0.0f || pv.y != 0.0f) probs2[i] = make_float2(pv.x * inv_z, pv.y * inv_z);
    }
    if ((V & 1) && tid == 0 && out_step_probs[V - 1] != 0.0f) out_step_probs[V - 1] *= inv_z;
    __syncthreads();
    if (tid == 0) {
        int32_t pk = s_picked;
        *out_tok = draft_vocab_ids ? draft_vocab_ids[pk] : pk;
        if (out_q_sel) *out_q_sel = out_step_probs[pk];
        if (out_conf) *out_conf = s_conf;
        if (step_idx == 0 && d_draft_is_delta) *d_draft_is_delta = 0;
    }
}

__global__ void assemble_verify_tokens_kernel(
    const int32_t* __restrict__ d_anchor,
    const int32_t* __restrict__ d_drafts,
    int32_t* __restrict__ d_tokens,
    int num_drafts) {
    int i = threadIdx.x;
    if (i == 0) d_tokens[0] = *d_anchor;
    else if (i <= num_drafts) d_tokens[i] = d_drafts[i - 1];
}

__global__ void spec_verify_greedy_kernel(
    const int32_t* __restrict__ target_preds,
    const int32_t* __restrict__ draft_tokens,
    int B,
    int32_t* __restrict__ out_accepted,
    int32_t* __restrict__ out_num_accepted,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_next_anchor) {
    if (threadIdx.x != 0) return;
    int n_acc = 0;
    for (int i = 0; i < B - 1; ++i) {
        int32_t tp = target_preds[i];
        out_accepted[n_acc++] = tp;
        if (tp != draft_tokens[i]) {
            *out_num_accepted = n_acc;
            *d_pos += n_acc;
            *d_next_anchor = tp;
            return;
        }
    }
    int32_t bonus = target_preds[B - 1];
    out_accepted[n_acc++] = bonus;
    *out_num_accepted = n_acc;
    *d_pos += n_acc;
    *d_next_anchor = bonus;
}

} // namespace ink2_ds

extern "C" {

void ink2_copy_taps(const float* src, float* taps, int32_t slot, int32_t B, void* stream) {
    size_t total = (size_t)B * ink2_ds::H;
    int blocks = (int)((total + 255) / 256);
    ink2_ds::copy_taps_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, taps, slot, B);
}

void ink2_split_dspark_rnn(
    const void* full_w, void* w_sp, void* w_h, void* w_f) {
    ink2_ds::split_dspark_rnn_kernel<<<768, 256>>>(
        static_cast<const __nv_bfloat16*>(full_w),
        static_cast<__nv_bfloat16*>(w_sp),
        static_cast<__nv_bfloat16*>(w_h),
        static_cast<__nv_bfloat16*>(w_f));
}

void ink2_compute_dspark_fold(
    const void* unembed_sub_bf16, // [Vd, 2304] BF16
    const void* hidden_out_w_bf16,// [2304, 256] BF16 (row-major [2304, 256])
    const void* hidden_out_b_bf16,// [2304] BF16
    float* out_fold_b,            // [Vd] F32
    void* out_fold_w_bf16,        // [Vd, 256] BF16
    int32_t Vd) {
    // 1. fold_b[Vd] = unembed_sub @ hidden_out_b
    ink2_ds::compute_fold_b_kernel<<<(Vd + 3) / 4, 128>>>(
        static_cast<const __nv_bfloat16*>(unembed_sub_bf16),
        static_cast<const __nv_bfloat16*>(hidden_out_b_bf16),
        out_fold_b, Vd);

    // 2. fold_w_f32[Vd, 256] = unembed_sub[Vd, 2304] @ hidden_out_w[2304, 256]
    // In column-major cuBLAS: C_cm[256, Vd] = B_cm[256, 2304] @ A_cm[2304, Vd]
    // where B_cm = hidden_out_w (row-major [2304, 256] == col-major [256, 2304]),
    // A_cm = unembed_sub (row-major [Vd, 2304] == col-major [2304, Vd])!
    float* d_tmp_f32 = nullptr;
    size_t n_elems = (size_t)Vd * ink2_ds::MTP_MARKOV_RANK;
    CUDA_CHECK(cudaMalloc(&d_tmp_f32, n_elems * sizeof(float)));
    cublasHandle_t h = ink2_ds::get_ds_cublas(nullptr);
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_N, CUBLAS_OP_N,
        ink2_ds::MTP_MARKOV_RANK, Vd, ink2_ds::H,
        &alpha,
        hidden_out_w_bf16, CUDA_R_16BF, ink2_ds::MTP_MARKOV_RANK,
        unembed_sub_bf16, CUDA_R_16BF, ink2_ds::H,
        &beta,
        d_tmp_f32, CUDA_R_32F, ink2_ds::MTP_MARKOV_RANK,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[ink2-dspark] cublasGemmEx fold failed: %d\n", (int)st);
        std::exit(1);
    }
    ink2_ds::f32_to_bf16_kernel<<<(int)((n_elems + 255) / 256), 256>>>(
        d_tmp_f32, static_cast<__nv_bfloat16*>(out_fold_w_bf16), n_elems);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_tmp_f32));
}

void ink2_dspark_commit(
    const llm5090::Ink2DsparkWeights* dw,
    const float* taps,
    void** ctx_k, void** ctx_v,
    void** ctx_ks, void** ctx_vs,
    const int32_t* ctx_cap,
    int32_t global_kv_fmt,
    float* f_ring,
    void* scratch_mix_h,
    float* scratch_kv,
    int32_t B,
    const int32_t* d_pos,
    void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    __half* mix_h = static_cast<__half*>(scratch_mix_h);
    ink2_ds::dspark_mix_h_kernel<<<dim3(B, 4), 256, 0, s>>>(
        taps, B, dw->fuse_alpha,
        static_cast<const __nv_bfloat16*>(dw->layers[0].dflare_norm),
        static_cast<const __nv_bfloat16*>(dw->layers[1].dflare_norm),
        static_cast<const __nv_bfloat16*>(dw->layers[2].dflare_norm),
        static_cast<const __nv_bfloat16*>(dw->markov_dflare_norm),
        mix_h, f_ring, d_pos);
    for (int l = 0; l < ink2_ds::MTP_LAYERS; ++l) {
        const __half* mix_l = mix_h + (size_t)l * B * ink2_ds::H;
        int lfmt = dw->layers[l].is_local ? 0 : global_kv_fmt;
        const __nv_bfloat16* kn = static_cast<const __nv_bfloat16*>(dw->layers[l].k_norm_ctx);
        for (int off = 0; off < B; off += 8) {
            int sub_b = (B - off < 8) ? (B - off) : 8;
            le5090_launch_linear_h(&dw->layers[l].w_kv_ctx, mix_l + (size_t)off * ink2_ds::H, scratch_kv, sub_b, stream);
            if (lfmt == 1) {
                ink2_ds::dspark_store_ctx_kv_kernel<1><<<dim3(sub_b, ink2_ds::NUM_KV_HEADS), ink2_ds::HD, 0, s>>>(
                    scratch_kv, kn, ctx_k[l], ctx_v[l], ctx_ks[l], ctx_vs[l], ctx_cap[l], off, d_pos);
            } else if (lfmt == 2) {
                ink2_ds::dspark_store_ctx_kv_kernel<2><<<dim3(sub_b, ink2_ds::NUM_KV_HEADS), ink2_ds::HD, 0, s>>>(
                    scratch_kv, kn, ctx_k[l], ctx_v[l], ctx_ks[l], ctx_vs[l], ctx_cap[l], off, d_pos);
            } else {
                ink2_ds::dspark_store_ctx_kv_kernel<0><<<dim3(sub_b, ink2_ds::NUM_KV_HEADS), ink2_ds::HD, 0, s>>>(
                    scratch_kv, kn, ctx_k[l], ctx_v[l], ctx_ks[l], ctx_vs[l], ctx_cap[l], off, d_pos);
            }
        }
    }
}

void ink2_dspark_draft(
    const void* embed,
    const void* embed_norm,
    const llm5090::Ink2DsparkWeights* dw,
    const int32_t* d_anchor,
    const int32_t* d_pos,
    int32_t num_drafts,
    void** ctx_k, void** ctx_v,
    void** ctx_ks, void** ctx_vs,
    const int32_t* ctx_cap,
    int32_t global_kv_fmt,
    float* split_buf,
    const float* f_ring,
    float* ws,
    int32_t* out_drafts,
    float* out_conf,
    const llm5090::SampleConfig* sample_cfg,
    float* out_draft_probs,
    float* out_draft_q_sel,
    int32_t* out_draft_is_delta,
    void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (num_drafts < 1) num_drafts = 1;
    if (num_drafts > ink2_ds::MTP_MAX_DRAFTS) num_drafts = ink2_ds::MTP_MAX_DRAFTS;

    // Partition preallocated DSpark workspace (in floats, ~2M floats = 8 MiB)
    float* block_x     = ws;                                                     // 8 * 2304
    float* normed      = block_x + ink2_ds::MTP_BLOCK * ink2_ds::H;              // 8 * 2304
    __half* normed_h   = reinterpret_cast<__half*>(normed + ink2_ds::MTP_BLOCK * ink2_ds::H);
    float* qkv         = reinterpret_cast<float*>(normed_h + ink2_ds::MTP_BLOCK * ink2_ds::H);
    __half* attn_out_h = reinterpret_cast<__half*>(qkv + ink2_ds::MTP_BLOCK * ink2_ds::QKV_STRIDE);
    float* o_tmp       = reinterpret_cast<float*>(attn_out_h + ink2_ds::MTP_BLOCK * ink2_ds::Q_DIM);
    float* gu          = o_tmp + ink2_ds::MTP_BLOCK * ink2_ds::H;
    __half* swiglu_h   = reinterpret_cast<__half*>(gu + ink2_ds::MTP_BLOCK * (2 * ink2_ds::MTP_INTER));
    float* f_prev      = reinterpret_cast<float*>(swiglu_h + ink2_ds::MTP_BLOCK * ink2_ds::MTP_INTER);
    float* c_f         = f_prev + ink2_ds::H;
    float* c_h         = c_f + 3 * ink2_ds::MTP_MARKOV_RANK;
    float* state       = c_h + ink2_ds::MTP_MAX_DRAFTS * (3 * ink2_ds::MTP_MARKOV_RANK);
    float* raw_rnn     = state + ink2_ds::MTP_MARKOV_RANK;
    float* blk_val     = raw_rnn + 3 * ink2_ds::MTP_MARKOV_RANK;
    int32_t* blk_idx   = reinterpret_cast<int32_t*>(blk_val + ink2_ds::MARKOV_BLOCKS);
    float* blk_cm      = reinterpret_cast<float*>(blk_idx + ink2_ds::MARKOV_BLOCKS);
    float* blk_csum    = blk_cm + ink2_ds::MARKOV_BLOCKS;
    float* base_logits = blk_csum + ink2_ds::MARKOV_BLOCKS;

    // 1. Init 8-row block [anchor, mask x7] + initial input_norm
    ink2_ds::dspark_init_block_kernel<<<ink2_ds::MTP_BLOCK, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(embed),
        static_cast<const __nv_bfloat16*>(embed_norm),
        static_cast<const __nv_bfloat16*>(dw->mask_embed),
        d_anchor, block_x);
    ink2_ds::dspark_rmsnorm_h_kernel<<<ink2_ds::MTP_BLOCK, 256, 0, s>>>(
        block_x, static_cast<const __nv_bfloat16*>(dw->layers[0].input_norm), (float*)nullptr, normed_h);

    // 2. 3 dense NVFP4 DSpark layers (fused add_res + rmsnorm!)
    for (int l = 0; l < ink2_ds::MTP_LAYERS; ++l) {
        const llm5090::Ink2DsparkLayerWeights& dl = dw->layers[l];
        le5090_launch_linear_h(&dl.w_qkv, normed_h, qkv, ink2_ds::MTP_BLOCK, stream);
        ink2_ds::dspark_block_qk_rope_kernel<<<dim3(ink2_ds::MTP_BLOCK, ink2_ds::NUM_HEADS + ink2_ds::NUM_KV_HEADS), ink2_ds::HD, 0, s>>>(
            qkv, static_cast<const __nv_bfloat16*>(dl.q_norm), static_cast<const __nv_bfloat16*>(dl.k_norm), d_pos);
        if (!dl.is_local) {
            ink2_ds::dspark_global_splitk_kernel<<<dim3(ink2_ds::SPLIT_K, ink2_ds::NUM_KV_HEADS), 128, 0, s>>>(
                qkv, ctx_k[l], ctx_v[l], ctx_ks[l], ctx_vs[l], global_kv_fmt, ctx_cap[l], d_pos, split_buf);
        }
        ink2_ds::dspark_block_attn_kernel<<<dim3(ink2_ds::NUM_HEADS, ink2_ds::MTP_BLOCK), 256, 0, s>>>(
            qkv, static_cast<const __nv_bfloat16*>(ctx_k[l]), static_cast<const __nv_bfloat16*>(ctx_v[l]),
            dl.is_local ? (const float*)nullptr : split_buf, ctx_cap[l], dl.is_local ? ink2_ds::SWA_WIN : 0, d_pos, attn_out_h);
        le5090_launch_linear_h(&dl.w_o, attn_out_h, o_tmp, ink2_ds::MTP_BLOCK, stream);
        ink2_ds::dspark_add_rmsnorm_h_kernel<<<ink2_ds::MTP_BLOCK, 256, 0, s>>>(
            block_x, o_tmp, static_cast<const __nv_bfloat16*>(dl.post_norm), (float*)nullptr, normed_h, 0, ink2_ds::MTP_BLOCK);

        le5090_launch_linear_h(&dl.w_gu, normed_h, gu, ink2_ds::MTP_BLOCK, stream);
        ink2_ds::dspark_swiglu_h_kernel<<<(ink2_ds::MTP_BLOCK * ink2_ds::MTP_INTER + 255) / 256, 256, 0, s>>>(
            gu, swiglu_h, ink2_ds::MTP_BLOCK);
        le5090_launch_linear_h(&dl.w_down, swiglu_h, o_tmp, ink2_ds::MTP_BLOCK, stream);
        if (l + 1 < ink2_ds::MTP_LAYERS) {
            ink2_ds::dspark_add_rmsnorm_h_kernel<<<ink2_ds::MTP_BLOCK, 256, 0, s>>>(
                block_x, o_tmp, static_cast<const __nv_bfloat16*>(dw->layers[l + 1].input_norm), (float*)nullptr, normed_h, 0, ink2_ds::MTP_BLOCK);
        } else {
            // 3. Fused final add_res + final norm on rows 1..num_drafts -> normed (F32) + normed_h (F16)
            ink2_ds::dspark_add_rmsnorm_h_kernel<<<ink2_ds::MTP_BLOCK, 256, 0, s>>>(
                block_x, o_tmp, static_cast<const __nv_bfloat16*>(dw->norm_w), normed, normed_h, 1, num_drafts);
        }
    }

    // 4. Precompute Markov inputs + zero state (batched rnn_w_h reads 3.54 MB ONCE instead of 7x!)
    ink2_ds::copy_f_prev_zero_state_kernel<<<(ink2_ds::H + 255) / 256, 256, 0, s>>>(f_ring, d_pos, f_prev, state);
    ink2_ds::bf16_matvec_batched_kernel<1><<<768 / 4, 128, 0, s>>>(
        static_cast<const __nv_bfloat16*>(dw->rnn_w_f), f_prev, c_f, 768);
    const __nv_bfloat16* rwh = static_cast<const __nv_bfloat16*>(dw->rnn_w_h);
    switch (num_drafts) {
        case 1: ink2_ds::bf16_matvec_batched_kernel<1><<<768 / 4, 128, 0, s>>>(rwh, normed, c_h, 768); break;
        case 2: ink2_ds::bf16_matvec_batched_kernel<2><<<768 / 4, 128, 0, s>>>(rwh, normed, c_h, 768); break;
        case 3: ink2_ds::bf16_matvec_batched_kernel<3><<<768 / 4, 128, 0, s>>>(rwh, normed, c_h, 768); break;
        case 4: ink2_ds::bf16_matvec_batched_kernel<4><<<768 / 4, 128, 0, s>>>(rwh, normed, c_h, 768); break;
        case 5: ink2_ds::bf16_matvec_batched_kernel<5><<<768 / 4, 128, 0, s>>>(rwh, normed, c_h, 768); break;
        case 6: ink2_ds::bf16_matvec_batched_kernel<6><<<768 / 4, 128, 0, s>>>(rwh, normed, c_h, 768); break;
        case 7: ink2_ds::bf16_matvec_batched_kernel<7><<<768 / 4, 128, 0, s>>>(rwh, normed, c_h, 768); break;
        default: break;
    }

    // 5. TC NVFP4 base_logits[num_drafts, Vd] + inline fold_b
    int Vd = dw->draft_vocab_size;
    const uint8_t* ud = static_cast<const uint8_t*>(dw->unembed_draft.data);
    const uint8_t* us = dw->unembed_draft.scales;
    float ug = dw->unembed_draft.global_scale;
    switch (num_drafts) {
        case 1: llm5090::launch_pdl(ink2_ds::dspark_base_logits_nvfp4_mma_kernel<1>, dim3(ink2_ds::DSPARK_UNEMBED_BLOCKS), 192, s, ud, us, ug, normed_h, dw->fold_b, base_logits, Vd); break;
        case 2: llm5090::launch_pdl(ink2_ds::dspark_base_logits_nvfp4_mma_kernel<2>, dim3(ink2_ds::DSPARK_UNEMBED_BLOCKS), 192, s, ud, us, ug, normed_h, dw->fold_b, base_logits, Vd); break;
        case 3: llm5090::launch_pdl(ink2_ds::dspark_base_logits_nvfp4_mma_kernel<3>, dim3(ink2_ds::DSPARK_UNEMBED_BLOCKS), 192, s, ud, us, ug, normed_h, dw->fold_b, base_logits, Vd); break;
        case 4: llm5090::launch_pdl(ink2_ds::dspark_base_logits_nvfp4_mma_kernel<4>, dim3(ink2_ds::DSPARK_UNEMBED_BLOCKS), 192, s, ud, us, ug, normed_h, dw->fold_b, base_logits, Vd); break;
        case 5: llm5090::launch_pdl(ink2_ds::dspark_base_logits_nvfp4_mma_kernel<5>, dim3(ink2_ds::DSPARK_UNEMBED_BLOCKS), 192, s, ud, us, ug, normed_h, dw->fold_b, base_logits, Vd); break;
        case 6: llm5090::launch_pdl(ink2_ds::dspark_base_logits_nvfp4_mma_kernel<6>, dim3(ink2_ds::DSPARK_UNEMBED_BLOCKS), 192, s, ud, us, ug, normed_h, dw->fold_b, base_logits, Vd); break;
        case 7: llm5090::launch_pdl(ink2_ds::dspark_base_logits_nvfp4_mma_kernel<7>, dim3(ink2_ds::DSPARK_UNEMBED_BLOCKS), 192, s, ud, us, ug, normed_h, dw->fold_b, base_logits, Vd); break;
        default: break;
    }

    // 6. Sequential Markov steps
    for (int i = 0; i < num_drafts; ++i) {
        const int32_t* prev_ptr = (i == 0) ? d_anchor : (out_drafts + i - 1);
        ink2_ds::markov_rnn_proj_kernel<<<24, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(dw->rnn_w_sp),
            static_cast<const __nv_bfloat16*>(dw->rnn_bias),
            static_cast<const __nv_bfloat16*>(dw->markov_w1),
            c_h + i * 768, c_f, prev_ptr, state, raw_rnn);
        const float* bl_i = base_logits + (size_t)i * Vd;
        float* dp_i = out_draft_probs ? (out_draft_probs + (size_t)i * Vd) : (float*)nullptr;
        llm5090::launch_pdl(
            ink2_ds::markov_fold_stage1_nvfp4_kernel, dim3(ink2_ds::MARKOV_BLOCKS), 256, s,
            static_cast<const uint8_t*>(dw->fold_w.data), dw->fold_w.scales, dw->fold_w.global_scale,
            bl_i, raw_rnn, state, blk_val, blk_idx, blk_cm, blk_csum, dp_i, sample_cfg, Vd);
        ink2_ds::markov_fold_stage2_kernel<<<1, 1024, 0, s>>>(
            blk_val, blk_idx, blk_cm, blk_csum, dw->draft_vocab_ids,
            out_drafts + i, out_conf ? (out_conf + i) : (float*)nullptr,
            dp_i, out_draft_q_sel ? (out_draft_q_sel + i) : (float*)nullptr,
            out_draft_is_delta, sample_cfg, d_pos, i, Vd);
    }
}

void ink2_assemble_verify_tokens(
    const int32_t* d_anchor, const int32_t* d_drafts, int32_t* d_tokens, int32_t num_drafts, void* stream) {
    ink2_ds::assemble_verify_tokens_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        d_anchor, d_drafts, d_tokens, num_drafts);
}

void ink2_spec_verify_greedy(
    const int32_t* target_preds, const int32_t* draft_tokens, int32_t B,
    int32_t* out_accepted, int32_t* out_num_accepted,
    int32_t* d_pos, int32_t* d_next_anchor, void* stream) {
    ink2_ds::spec_verify_greedy_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        target_preds, draft_tokens, B, out_accepted, out_num_accepted, d_pos, d_next_anchor);
}

} // extern "C"

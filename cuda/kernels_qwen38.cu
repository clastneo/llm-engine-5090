// Blackwell sm_120a CUDA Kernels for Qwen3.8-27B (Qwen3_5ForConditionalGeneration).
// Implements:
// - Zero-centered RMSNorm (1 + weight) -> FP16 / FP32
// - Gated DeltaNet (48 layers): Causal Conv1d + SiLU, Register-Resident FP32 Gated Delta Rule,
//   and RMSNormGated (weight * rms(o) * silu(z))
// - Full Gated Attention (16 layers): Interleaved Q/Gate split, Q/K Zero-Centered RMSNorm,
//   Partial RoPE (64/256, theta=1e7), BF16/FP8/Group-32 Asym Q4 KV Cache, Split-K Decode &
//   Causal Prefill with fused sigmoid(gate) output gating
// - Dense SwiGLU MLP + Residual Add + Runtime Fisher-LDA Directional Ablation + Write Dump
// - NVFP4/FP8/BF16 LM Head (248,320 vocab, no softcap) + GPU Argmax / Top-K / Top-P Sampling

#include "config.hpp"

#include "common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace llm5090 {

namespace {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ============================================================================
// 1. Embedding Lookup (BF16 [248320, 5120] -> FP32 [B, 5120])
// ============================================================================
__global__ void q38_embed_lookup_kernel(
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out,
    int B) {
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= HIDDEN) return;
    int tok = tokens[b];
    if (tok < 0 || tok >= VOCAB_SIZE) tok = 0;
    out[(size_t)b * HIDDEN + c] = __bfloat162float(embed[(size_t)tok * HIDDEN + c]);
}

// ============================================================================
// 2. Zero-Centered RMSNorm: out = x * rsqrt(mean(x^2) + eps) * (1.0 + w)
//    1 CTA (256 threads) per token; vector float4 (5120 / 4 = 1280 float4s -> 5 per thread!)
// ============================================================================
template <bool WRITE_F16, bool WRITE_F32>
__global__ void __launch_bounds__(256)
q38_rmsnorm_zc_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __half* __restrict__ out_h,
    float* __restrict__ out_f) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float* xb = x + (size_t)b * HIDDEN;

    float sq = 0.0f;
    #pragma unroll
    for (int i = tid; i < HIDDEN / 4; i += 256) {
        float4 v = *reinterpret_cast<const float4*>(xb + i * 4);
        sq = fmaf(v.x, v.x, sq);
        sq = fmaf(v.y, v.y, sq);
        sq = fmaf(v.z, v.z, sq);
        sq = fmaf(v.w, v.w, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) inv_rms = rsqrtf(tot * (1.0f / (float)HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    float ir = inv_rms;

    __half* oh = WRITE_F16 ? (out_h + (size_t)b * HIDDEN) : nullptr;
    float* of = WRITE_F32 ? (out_f + (size_t)b * HIDDEN) : nullptr;

    #pragma unroll
    for (int i = tid; i < HIDDEN / 4; i += 256) {
        int c = i * 4;
        float4 v = *reinterpret_cast<const float4*>(xb + c);
        float w0 = 1.0f + __bfloat162float(w[c + 0]);
        float w1 = 1.0f + __bfloat162float(w[c + 1]);
        float w2 = 1.0f + __bfloat162float(w[c + 2]);
        float w3 = 1.0f + __bfloat162float(w[c + 3]);
        float y0 = v.x * ir * w0;
        float y1 = v.y * ir * w1;
        float y2 = v.z * ir * w2;
        float y3 = v.w * ir * w3;
        if constexpr (WRITE_F16) {
            *reinterpret_cast<__half2*>(oh + c) = __floats2half2_rn(y0, y1);
            *reinterpret_cast<__half2*>(oh + c + 2) = __floats2half2_rn(y2, y3);
        }
        if constexpr (WRITE_F32) {
            *reinterpret_cast<float4*>(of + c) = make_float4(y0, y1, y2, y3);
        }
    }
}

// ============================================================================
// 3. Gated DeltaNet: Causal 4-Tap Depthwise Conv1d + SiLU (in-place on qkv[B, 10240])
//    conv_state: [10240, 3] FP32 (oldest..newest: [t-3, t-2, t-1])
//    conv_w:     [10240, 4] FP32 (converted at load time from BF16/F32)
// ============================================================================
__global__ void q38_gdn_conv1d_silu_kernel(
    float* __restrict__ qkv,         // [B, GDN_CONV_DIM] in-place
    const float* __restrict__ conv_w,// [GDN_CONV_DIM, 4]
    float* __restrict__ conv_state,  // [GDN_CONV_DIM, 3]
    int B) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GDN_CONV_DIM) return;

    float4 w = *reinterpret_cast<const float4*>(conv_w + (size_t)c * 4);
    float* st = conv_state + (size_t)c * 3;
    float h0 = st[0];
    float h1 = st[1];
    float h2 = st[2];

    for (int b = 0; b < B; ++b) {
        float x = qkv[(size_t)b * GDN_CONV_DIM + c];
        float acc = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
        h0 = h1;
        h1 = h2;
        h2 = x;
        qkv[(size_t)b * GDN_CONV_DIM + c] = silu_f32(acc);
    }

    st[0] = h0;
    st[1] = h1;
    st[2] = h2;
}

// ============================================================================
// 4. 4-Warp K-Split 192-CTA Gated DeltaNet Recurrent Kernel (B >= 1: Decode + Verify + Prefill!)
//    4 CTAs/head x 4 warps (128 threads, 32 floats/thread -> 4x lower regs & 4x more warps/SM!)
// ============================================================================
__global__ void __launch_bounds__(128)
q38_gdn_recurrent_192cta_kernel(
    const float* __restrict__ qkv,     // [B, 10240]
    const float* __restrict__ a_proj,  // [B, 48]
    const float* __restrict__ b_proj,  // [B, 48]
    const float* __restrict__ a_log,   // [48]
    const float* __restrict__ dt_bias, // [48]
    float* __restrict__ state,         // [48, 128, 128]
    float* __restrict__ out,           // [B, 6144]
    int B) {
    int hv = blockIdx.x >> 2;          // 0..47
    int sub = blockIdx.x & 3;          // 0..3 -> 32 columns per CTA
    int hk = hv / GDN_V_PER_K;
    int tid = threadIdx.x;             // 0..127
    int warp = tid >> 5;               // 0..3 -> k in [warp*32 .. warp*32+31]
    int lane = tid & 31;               // 0..31 -> vd offset
    int vd = sub * 32 + lane;
    int k0 = warp * 32;

    float* S_base = state + (size_t)hv * (GDN_HEAD_DIM * GDN_HEAD_DIM) + (size_t)k0 * GDN_HEAD_DIM + vd;
    float s_col[32];
    #pragma unroll 8
    for (int i = 0; i < 32; ++i) {
        s_col[i] = S_base[i * GDN_HEAD_DIM];
    }

    const float neg_exp_a = -expf(__ldg(a_log + hv));
    const float dt_b = __ldg(dt_bias + hv);

    __shared__ float sm_q[GDN_HEAD_DIM];
    __shared__ float sm_k[GDN_HEAD_DIM];
    __shared__ float sm_red_q[4], sm_red_k[4];
    __shared__ float sm_kv[4][32];
    __shared__ float sm_ov[4][32];

    for (int t = 0; t < B; ++t) {
        const float* row = qkv + (size_t)t * GDN_CONV_DIM;
        float qv = __ldg(row + hk * GDN_HEAD_DIM + tid);
        float kv = __ldg(row + GDN_KEY_DIM + hk * GDN_HEAD_DIM + tid);
        float qsq = warp_sum(qv * qv);
        float ksq = warp_sum(kv * kv);
        if (lane == 0) { sm_red_q[warp] = qsq; sm_red_k[warp] = ksq; }
        __syncthreads();
        float inv_q = rsqrtf(sm_red_q[0] + sm_red_q[1] + sm_red_q[2] + sm_red_q[3] + 1e-6f) * GDN_INV_SQRT_K;
        float inv_k = rsqrtf(sm_red_k[0] + sm_red_k[1] + sm_red_k[2] + sm_red_k[3] + 1e-6f);
        sm_q[tid] = qv * inv_q;
        sm_k[tid] = kv * inv_k;
        __syncthreads();

        float g = neg_exp_a * softplus_f32(__ldg(a_proj + (size_t)t * GDN_NUM_V_HEADS + hv) + dt_b);
        float decay = __expf(g);
        float beta = sigmoid_f32(__ldg(b_proj + (size_t)t * GDN_NUM_V_HEADS + hv));
        float vt = __ldg(row + 2 * GDN_KEY_DIM + hv * GDN_HEAD_DIM + vd);

        float kv_part = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) {
            float sv = s_col[i] * decay;
            s_col[i] = sv;
            kv_part = fmaf(sv, sm_k[k0 + i], kv_part);
        }
        sm_kv[warp][lane] = kv_part;
        __syncthreads();

        float kv_mem = sm_kv[0][lane] + sm_kv[1][lane] + sm_kv[2][lane] + sm_kv[3][lane];
        float delta = (vt - kv_mem) * beta;
        float ov_part = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) {
            float sv = fmaf(sm_k[k0 + i], delta, s_col[i]);
            s_col[i] = sv;
            ov_part = fmaf(sv, sm_q[k0 + i], ov_part);
        }
        sm_ov[warp][lane] = ov_part;
        __syncthreads();

        if (warp == 0) {
            out[(size_t)t * GDN_VAL_DIM + hv * GDN_HEAD_DIM + vd] =
                sm_ov[0][lane] + sm_ov[1][lane] + sm_ov[2][lane] + sm_ov[3][lane];
        }
    }

    #pragma unroll 8
    for (int i = 0; i < 32; ++i) {
        S_base[i * GDN_HEAD_DIM] = s_col[i];
    }
}

// ============================================================================
// 4b. Parallel Pre-Prep + 384-CTA 2-Sync Half-Warp GDN Prefill Kernel (B > 8)
//     Hoists Q/K L2-norm + decay/beta out of serial loop (0 transcendentals in loop!),
//     doubles CTAs 192->384 (2.26 CTAs/SM -> zero wave-tail waste!), halves regs s_col[16],
//     and broadcasts Q/K via __shfl_sync (only 2 __syncthreads() per token vs 4!)
// ============================================================================
__global__ void __launch_bounds__(128)
q38_gdn_prefill_prep_kernel(
    float* __restrict__ qkv,           // [B, 10240] (q, k normalized in-place!)
    float* __restrict__ a_proj,        // [B, 48] -> overwritten with decay in-place!
    float* __restrict__ b_proj,        // [B, 48] -> overwritten with beta in-place!
    const float* __restrict__ a_log,   // [48]
    const float* __restrict__ dt_bias) // [48]
{
    int slot = blockIdx.x; // 0..15 = hk, 16 = decay/beta
    int t = blockIdx.y;
    int tid = threadIdx.x;

    if (slot < GDN_NUM_K_HEADS) {
        int warp = tid >> 5;
        int lane = tid & 31;
        float* row = qkv + (size_t)t * GDN_CONV_DIM;
        float qv = row[slot * GDN_HEAD_DIM + tid];
        float kv = row[GDN_KEY_DIM + slot * GDN_HEAD_DIM + tid];
        float qsq = warp_sum(qv * qv);
        float ksq = warp_sum(kv * kv);
        __shared__ float sm_q[4], sm_k[4];
        if (lane == 0) { sm_q[warp] = qsq; sm_k[warp] = ksq; }
        __syncthreads();
        float inv_q = rsqrtf(sm_q[0] + sm_q[1] + sm_q[2] + sm_q[3] + 1e-6f) * GDN_INV_SQRT_K;
        float inv_k = rsqrtf(sm_k[0] + sm_k[1] + sm_k[2] + sm_k[3] + 1e-6f);
        row[slot * GDN_HEAD_DIM + tid] = qv * inv_q;
        row[GDN_KEY_DIM + slot * GDN_HEAD_DIM + tid] = kv * inv_k;
    } else if (tid < GDN_NUM_V_HEADS) {
        float neg_exp_a = -expf(__ldg(a_log + tid));
        float dt_b = __ldg(dt_bias + tid);
        size_t idx = (size_t)t * GDN_NUM_V_HEADS + tid;
        float g = neg_exp_a * softplus_f32(a_proj[idx] + dt_b);
        a_proj[idx] = __expf(g);
        b_proj[idx] = sigmoid_f32(b_proj[idx]);
    }
}

__global__ void __launch_bounds__(128)
q38_gdn_recurrent_prefill_384cta_kernel(
    const float* __restrict__ qkv,     // [B, 10240] (pre-normalized q, k!)
    const float* __restrict__ decay_p, // [B, 48] (precomputed decay!)
    const float* __restrict__ beta_p,  // [B, 48] (precomputed beta!)
    float* __restrict__ state,         // [48, 128, 128]
    float* __restrict__ out,           // [B, 6144]
    int B) {
    int hv = blockIdx.x >> 3;          // 0..47
    int sub = blockIdx.x & 7;          // 0..7 -> 16 columns per CTA
    int hk = hv / GDN_V_PER_K;
    int tid = threadIdx.x;             // 0..127
    int hw = tid >> 4;                 // 0..7 -> k in [hw*16 .. hw*16+15]
    int lane16 = tid & 15;             // 0..15 -> vd offset
    int vd = sub * 16 + lane16;
    int k0 = hw * 16;

    float* S_base = state + (size_t)hv * (GDN_HEAD_DIM * GDN_HEAD_DIM) + (size_t)k0 * GDN_HEAD_DIM + vd;
    float s_col[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_col[i] = S_base[i * GDN_HEAD_DIM];
    }

    __shared__ float sm_kv[8][17];
    __shared__ float sm_ov[8][17];

    for (int t = 0; t < B; ++t) {
        const float* row = qkv + (size_t)t * GDN_CONV_DIM;
        float my_q = __ldg(row + hk * GDN_HEAD_DIM + k0 + lane16);
        float my_k = __ldg(row + GDN_KEY_DIM + hk * GDN_HEAD_DIM + k0 + lane16);
        float decay = __ldg(decay_p + (size_t)t * GDN_NUM_V_HEADS + hv);
        float beta  = __ldg(beta_p + (size_t)t * GDN_NUM_V_HEADS + hv);
        float vt    = __ldg(row + 2 * GDN_KEY_DIM + hv * GDN_HEAD_DIM + vd);

        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float ki = __shfl_sync(0xffffffffu, my_k, i, 16);
            float sv = s_col[i] * decay;
            s_col[i] = sv;
            kv_part = fmaf(sv, ki, kv_part);
        }
        sm_kv[hw][lane16] = kv_part;
        __syncthreads();

        float kv_mem = (sm_kv[0][lane16] + sm_kv[1][lane16] + sm_kv[2][lane16] + sm_kv[3][lane16])
                     + (sm_kv[4][lane16] + sm_kv[5][lane16] + sm_kv[6][lane16] + sm_kv[7][lane16]);
        float delta = (vt - kv_mem) * beta;

        float ov_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float ki = __shfl_sync(0xffffffffu, my_k, i, 16);
            float qi = __shfl_sync(0xffffffffu, my_q, i, 16);
            float sv = fmaf(ki, delta, s_col[i]);
            s_col[i] = sv;
            ov_part = fmaf(sv, qi, ov_part);
        }
        sm_ov[hw][lane16] = ov_part;
        __syncthreads();

        if (hw == 0) {
            out[(size_t)t * GDN_VAL_DIM + hv * GDN_HEAD_DIM + vd] =
                (sm_ov[0][lane16] + sm_ov[1][lane16] + sm_ov[2][lane16] + sm_ov[3][lane16])
              + (sm_ov[4][lane16] + sm_ov[5][lane16] + sm_ov[6][lane16] + sm_ov[7][lane16]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        S_base[i * GDN_HEAD_DIM] = s_col[i];
    }
}

// ============================================================================
// 5. Gated DeltaNet: Per-Head RMSNormGated (w * rms(o) * silu(z), NO +1!) -> FP16
//    Grid: dim3(48, B), Block: 128
// ============================================================================
__global__ void __launch_bounds__(128)
q38_gdn_norm_gate_f16_kernel(
    const float* __restrict__ o,       // [B, 6144]
    const float* __restrict__ z,       // [B, 6144]
    const float* __restrict__ norm_w,  // [128] FP32 (NOT zero-centered!)
    __half* __restrict__ out_h) {      // [B, 6144]
    int hv = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x; // 0..127
    int lane = d & 31;
    int warp = d >> 5;

    size_t idx = (size_t)b * GDN_VAL_DIM + hv * GDN_HEAD_DIM + d;
    float ov = o[idx];
    float sq = warp_sum(ov * ov);
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (warp == 0) {
        float tot = warp_sum((lane < 4) ? sm[lane] : 0.0f);
        if (lane == 0) inv_rms = rsqrtf(tot * (1.0f / (float)GDN_HEAD_DIM) + RMS_EPS);
    }
    __syncthreads();

    float zv = z[idx];
    float y = (ov * inv_rms * norm_w[d]) * silu_f32(zv);
    out_h[idx] = __float2half(y);
}

// ============================================================================
// 6. Full Gated Attention: Q/K Zero-Centered RMSNorm + Partial RoPE (64/256) + KV Store
//    Grid: dim3(NUM_HEADS + NUM_KV_HEADS, B) = dim3(28, B), Block: 256
//      blockIdx.x in 0..23: normalize + RoPE Q[h] -> q_out[b, h, 0..255]
//      blockIdx.x in 24..27: normalize + RoPE K[kvh] & store K,V -> KV cache (BF16/FP8/Q4)
// ============================================================================
template <int KV_FMT>
__global__ void __launch_bounds__(256)
q38_full_attn_prep_store_kernel(
    const float* __restrict__ qg,          // [B, 12288] ([Q_h(256), G_h(256)] per head)
    const float* __restrict__ k_in,        // [B, 1024]
    const float* __restrict__ v_in,        // [B, 1024]
    const __nv_bfloat16* __restrict__ q_norm_w, // [256] zero-centered (1+w)
    const __nv_bfloat16* __restrict__ k_norm_w, // [256] zero-centered (1+w)
    float* __restrict__ q_out,             // [B, 6144] FP32
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    __half* __restrict__ k_scale,
    __half* __restrict__ v_scale,
    int kv_cap,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_pos3,
    const int32_t* __restrict__ d_rope_delta) {
    int slot = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x; // 0..255
    int lane = d & 31;
    int warp = d >> 5;
    int pos = (*d_pos) + b;
    if (pos < 0 || pos >= kv_cap) return;

    int pos_t, pos_h, pos_w;
    if (d_pos3 != nullptr) {
        pos_t = d_pos3[b * 3 + 0];
        pos_h = d_pos3[b * 3 + 1];
        pos_w = d_pos3[b * 3 + 2];
    } else {
        int rpos = pos + (d_rope_delta != nullptr ? *d_rope_delta : 0);
        pos_t = rpos;
        pos_h = rpos;
        pos_w = rpos;
    }

    __shared__ float sm_red[8];
    __shared__ float sm_vec[HEAD_DIM];
    __shared__ float s_inv_rms;

    if (slot < NUM_HEADS) {
        int h = slot;
        float val = qg[(size_t)b * QG_DIM + h * (HEAD_DIM * 2) + d];
        float sq = warp_sum(val * val);
        if (lane == 0) sm_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = warp_sum((lane < 8) ? sm_red[lane] : 0.0f);
            if (lane == 0) s_inv_rms = rsqrtf(tot * (1.0f / (float)HEAD_DIM) + RMS_EPS);
        }
        __syncthreads();
        float normed = val * s_inv_rms * (1.0f + __bfloat162float(q_norm_w[d]));
        sm_vec[d] = normed;
        __syncthreads();

        float out_v = normed;
        if (d < ROPE_DIM) {
            int j = (d < ROPE_HALF) ? d : (d - ROPE_HALF);
            int p_axis = (j % 3 == 0) ? pos_t : ((j % 3 == 1) ? pos_h : pos_w);
            float inv_freq = 1.0f / powf(ROPE_THETA, (float)(2 * j) / (float)ROPE_DIM);
            float ang = (float)p_axis * inv_freq;
            float c, s;
            sincosf(ang, &s, &c);
            float a = sm_vec[j];
            float bp = sm_vec[j + ROPE_HALF];
            out_v = (d < ROPE_HALF) ? (a * c - bp * s) : (bp * c + a * s);
        }
        q_out[(size_t)b * Q_DIM + h * HEAD_DIM + d] = out_v;
        return;
    }

    // K/V head
    int kvh = slot - NUM_HEADS; // 0..3
    float kval = k_in[(size_t)b * KV_DIM + kvh * HEAD_DIM + d];
    float vval = v_in[(size_t)b * KV_DIM + kvh * HEAD_DIM + d];

    float sq = warp_sum(kval * kval);
    if (lane == 0) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm_red[lane] : 0.0f);
        if (lane == 0) s_inv_rms = rsqrtf(tot * (1.0f / (float)HEAD_DIM) + RMS_EPS);
    }
    __syncthreads();

    float knorm = kval * s_inv_rms * (1.0f + __bfloat162float(k_norm_w[d]));
    sm_vec[d] = knorm;
    __syncthreads();

    float krot = knorm;
    if (d < ROPE_DIM) {
        int j = (d < ROPE_HALF) ? d : (d - ROPE_HALF);
        int p_axis = (j % 3 == 0) ? pos_t : ((j % 3 == 1) ? pos_h : pos_w);
        float inv_freq = 1.0f / powf(ROPE_THETA, (float)(2 * j) / (float)ROPE_DIM);
        float ang = (float)p_axis * inv_freq;
        float c, s;
        sincosf(ang, &s, &c);
        float a = sm_vec[j];
        float bp = sm_vec[j + ROPE_HALF];
        krot = (d < ROPE_HALF) ? (a * c - bp * s) : (bp * c + a * s);
    }

    if constexpr (KV_FMT == 0) {
        // BF16 KV cache: [kv_cap, 4, 256]
        size_t off = ((size_t)pos * NUM_KV_HEADS + kvh) * HEAD_DIM + d;
        static_cast<__nv_bfloat16*>(k_cache)[off] = __float2bfloat16(krot);
        static_cast<__nv_bfloat16*>(v_cache)[off] = __float2bfloat16(vval);
    } else if constexpr (KV_FMT == 1) {
        // FP8 E4M3 KV cache + per-head FP16 scale
        float kmax = warp_max(fabsf(krot));
        float vmax = warp_max(fabsf(vval));
        __shared__ float sm_vmax[8];
        if (lane == 0) { sm_red[warp] = kmax; sm_vmax[warp] = vmax; }
        __syncthreads();
        __shared__ float sk_inv, sv_inv;
        if (warp == 0) {
            float km = warp_max((lane < 8) ? sm_red[lane] : 0.0f);
            float vm = warp_max((lane < 8) ? sm_vmax[lane] : 0.0f);
            if (lane == 0) {
                float sk = fmaxf(km / 448.0f, 1e-8f);
                float sv = fmaxf(vm / 448.0f, 1e-8f);
                k_scale[(size_t)pos * NUM_KV_HEADS + kvh] = __float2half(sk);
                v_scale[(size_t)pos * NUM_KV_HEADS + kvh] = __float2half(sv);
                sk_inv = 1.0f / sk;
                sv_inv = 1.0f / sv;
            }
        }
        __syncthreads();
        size_t off = ((size_t)pos * NUM_KV_HEADS + kvh) * HEAD_DIM + d;
        __nv_fp8_e4m3 qk(krot * sk_inv);
        __nv_fp8_e4m3 qv(vval * sv_inv);
        static_cast<uint8_t*>(k_cache)[off] = qk.__x;
        static_cast<uint8_t*>(v_cache)[off] = qv.__x;
    } else {
        // Group-32 Asymmetric Q4 KV cache! Each warp = 1 group of 32 dims (8 groups/head, zero SMEM sync!)
        int grp = warp; // 0..7
        float kmin = krot, kmax = krot;
        float vmin = vval, vmax = vval;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            kmin = fminf(kmin, __shfl_xor_sync(0xffffffff, kmin, off));
            kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffff, kmax, off));
            vmin = fminf(vmin, __shfl_xor_sync(0xffffffff, vmin, off));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffff, vmax, off));
        }
        float ks = fmaxf((kmax - kmin) * (1.0f / 15.0f), 1e-8f);
        float vs = fmaxf((vmax - vmin) * (1.0f / 15.0f), 1e-8f);
        float ks_h = __half2float(__float2half(ks));
        float km_h = __half2float(__float2half(kmin));
        float vs_h = __half2float(__float2half(vs));
        float vm_h = __half2float(__float2half(vmin));
        int qk = max(0, min(15, __float2int_rn((krot - km_h) / fmaxf(ks_h, 1e-8f))));
        int qv = max(0, min(15, __float2int_rn((vval - vm_h) / fmaxf(vs_h, 1e-8f))));
        int qk_hi = __shfl_down_sync(0xffffffff, qk, 1);
        int qv_hi = __shfl_down_sync(0xffffffff, qv, 1);
        if ((lane & 1) == 0) {
            size_t boff = ((size_t)pos * NUM_KV_HEADS + kvh) * (HEAD_DIM / 2) + (d >> 1);
            static_cast<uint8_t*>(k_cache)[boff] = (uint8_t)((qk & 0xF) | ((qk_hi & 0xF) << 4));
            static_cast<uint8_t*>(v_cache)[boff] = (uint8_t)((qv & 0xF) | ((qv_hi & 0xF) << 4));
        }
        if (lane == 0) {
            size_t soff = ((size_t)pos * NUM_KV_HEADS + kvh) * (KV_Q4_GROUPS_PER_HEAD * 2) + grp * 2;
            k_scale[soff + 0] = __float2half(ks_h);
            k_scale[soff + 1] = __float2half(km_h);
            v_scale[soff + 0] = __float2half(vs_h);
            v_scale[soff + 1] = __float2half(vm_h);
        }
    }
}

// Helper: load 8 dims (for lane in 0..31: dims [lane*8 .. lane*8 + 7]? No, let's use stride-32 or group-32 aligned!)
// Group-32 aligned: lane in 0..31 loads 1 element from each of the 8 groups: d = g*32 + lane!
// That way every lane reads 1 byte pair cleanly, and for Q4 each group g has 1 uniform (scale, min) across the whole warp!
template <int KV_FMT>
__device__ __forceinline__ void load_kv_head_8(
    const void* __restrict__ cache,
    const __half* __restrict__ scales,
    int pos, int kvh, int lane,
    float out[8]) {
    if constexpr (KV_FMT == 0) {
        const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(cache)
            + ((size_t)pos * NUM_KV_HEADS + kvh) * HEAD_DIM;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            out[g] = __bfloat162float(__ldg(p + g * 32 + lane));
        }
    } else if constexpr (KV_FMT == 1) {
        const uint8_t* p = static_cast<const uint8_t*>(cache)
            + ((size_t)pos * NUM_KV_HEADS + kvh) * HEAD_DIM;
        float sc = __half2float(__ldg(scales + (size_t)pos * NUM_KV_HEADS + kvh));
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            out[g] = cvt_e4m3_to_float(__ldg(p + g * 32 + lane)) * sc;
        }
    } else {
        const uint8_t* p = static_cast<const uint8_t*>(cache)
            + ((size_t)pos * NUM_KV_HEADS + kvh) * (HEAD_DIM / 2);
        const __half2* sp2 = reinterpret_cast<const __half2*>(
            scales + ((size_t)pos * NUM_KV_HEADS + kvh) * (KV_Q4_GROUPS_PER_HEAD * 2));
        int byte_in_grp = lane >> 1;
        int is_hi = lane & 1;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint8_t packed = __ldg(p + g * 16 + byte_in_grp);
            int q = is_hi ? (packed >> 4) : (packed & 0xF);
            float2 sm = __half22float2(__ldg(sp2 + g));
            out[g] = fmaf((float)q, sm.x, sm.y);
        }
    }
}

// ============================================================================
// 7. Full Gated Attention Decode (Split-K Stage 1 + Stage 2 with fused sigmoid(gate))
//    Stage 1: Grid dim3(NUM_KV_HEADS * KV_SPLIT_K, B) = dim3(256, B), Block 192 (6 warps = 6 Q heads/KV head)
//    Stage 2: Grid dim3(NUM_HEADS, B) = dim3(24, B), Block 256
//    split_buf layout: [B, NUM_HEADS, KV_SPLIT_K, HEAD_DIM + 2] FP32
// ============================================================================
template <int KV_FMT>
__global__ void __launch_bounds__(192)
q38_full_attn_decode_stage1_kernel(
    const float* __restrict__ q_in, // [B, 24, 256]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    float* __restrict__ split_buf,  // [B, 24, KV_SPLIT_K, 258]
    const int32_t* __restrict__ d_pos) {
    int kvh = blockIdx.x / KV_SPLIT_K;
    int sp = blockIdx.x % KV_SPLIT_K;
    int b = blockIdx.y;
    int warp = threadIdx.x >> 5; // 0..5 -> qh = kvh * 6 + warp
    int lane = threadIdx.x & 31;
    int qh = kvh * GQA_RATIO + warp;

    int seq_len = (*d_pos) + b + 1;
    int chunk = (seq_len + KV_SPLIT_K - 1) / KV_SPLIT_K;
    int t0 = sp * chunk;
    int t1 = min(t0 + chunk, seq_len);

    float* dst = split_buf + (((size_t)b * NUM_HEADS + qh) * KV_SPLIT_K + sp) * (HEAD_DIM + 2);
    if (t0 >= t1) {
        if (lane == 0) {
            dst[HEAD_DIM + 0] = -1e30f;
            dst[HEAD_DIM + 1] = 0.0f;
        }
        return;
    }

    const float* qp = q_in + ((size_t)b * NUM_HEADS + qh) * HEAD_DIM;
    float qr[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) qr[g] = qp[g * 32 + lane] * INV_SQRT_HEAD_DIM;

    float m = -1e30f;
    float l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int t = t0; t < t1; ++t) {
        float kv[8], vv[8];
        load_kv_head_8<KV_FMT>(k_cache, k_scale, t, kvh, lane, kv);
        float dot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) dot = fmaf(qr[g], kv[g], dot);
        dot = warp_sum(dot);

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * alpha + p;
        m = m_new;

        load_kv_head_8<KV_FMT>(v_cache, v_scale, t, kvh, lane, vv);
        #pragma unroll
        for (int g = 0; g < 8; ++g) acc[g] = fmaf(p, vv[g], acc[g] * alpha);
    }

    #pragma unroll
    for (int g = 0; g < 8; ++g) dst[g * 32 + lane] = acc[g];
    if (lane == 0) {
        dst[HEAD_DIM + 0] = m;
        dst[HEAD_DIM + 1] = l;
    }
}

__global__ void __launch_bounds__(256)
q38_full_attn_decode_stage2_kernel(
    const float* __restrict__ split_buf, // [B, 24, KV_SPLIT_K, 258]
    const float* __restrict__ qg,        // [B, 12288] (gate at h*512 + 256 + d)
    __half* __restrict__ out_h) {        // [B, 6144]
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x; // 0..255

    const float* base = split_buf + ((size_t)b * NUM_HEADS + qh) * KV_SPLIT_K * (HEAD_DIM + 2);

    __shared__ float sm_m[KV_SPLIT_K];
    __shared__ float sm_l[KV_SPLIT_K];
    if (d < KV_SPLIT_K) {
        sm_m[d] = base[(size_t)d * (HEAD_DIM + 2) + HEAD_DIM + 0];
        sm_l[d] = base[(size_t)d * (HEAD_DIM + 2) + HEAD_DIM + 1];
    }
    __syncthreads();

    float m_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < KV_SPLIT_K; ++s) {
        if (sm_l[s] > 0.0f) m_max = fmaxf(m_max, sm_m[s]);
    }
    float l_tot = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < KV_SPLIT_K; ++s) {
        float ls = sm_l[s];
        if (ls > 0.0f) {
            float w = expf(sm_m[s] - m_max);
            l_tot += ls * w;
            acc = fmaf(base[(size_t)s * (HEAD_DIM + 2) + d], w, acc);
        }
    }
    float o = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    float g = qg[(size_t)b * QG_DIM + qh * (HEAD_DIM * 2) + HEAD_DIM + d];
    out_h[(size_t)b * Q_DIM + qh * HEAD_DIM + d] = __float2half(o * sigmoid_f32(g));
}

// ============================================================================
// 8. Full Gated Attention Prefill (Grid: dim3(24, B), Block: 256 = 8 warps split K)
// GQA=3 Half-Group x Q-Tile=8 Tiled Flash-Attention Prefill (24x less KV HBM & Q4 dequant vs 1-query kernel!)
// Grid: dim3(NUM_KV_HEADS * 2 = 8, ceil(B / 8)), Block: 256 (8 warps = 1 query token/warp, 3 GQA heads/warp)
template <int KV_FMT>
__global__ void __launch_bounds__(256)
q38_full_attn_prefill_tiled_kernel(
    const float* __restrict__ q_in,  // [B, 24, 256]
    const float* __restrict__ qg,    // [B, 12288]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    __half* __restrict__ out_h,      // [B, 6144]
    const int32_t* __restrict__ d_pos,
    int B) {
    int hg = blockIdx.x;   // 0..7 (each KV head split into 2 half-groups of 3 GQA heads)
    int kvh = hg >> 1;     // 0..3
    int h0  = hg * 3;      // starting Q head (0,3,6,9,12,15,18,21)
    int b0  = blockIdx.y * 8;
    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..7 -> query index within tile
    int lane = tid & 31;

    int b = b0 + warp;
    bool valid_q = (b < B);
    int base_pos = *d_pos;
    int seq_len = base_pos + b + 1;
    int max_seq_len = base_pos + min(B - 1, b0 + 7) + 1;

    float qr[3][8];
    float acc[3][8];
    float m[3], l[3];
    #pragma unroll
    for (int q = 0; q < 3; ++q) {
        m[q] = -1e30f;
        l[q] = 0.0f;
        const float* qp = valid_q ? (q_in + ((size_t)b * NUM_HEADS + (h0 + q)) * HEAD_DIM) : nullptr;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            qr[q][g] = valid_q ? (qp[g * 32 + lane] * INV_SQRT_HEAD_DIM) : 0.0f;
            acc[q][g] = 0.0f;
        }
    }

    __shared__ float sm_k[8][HEAD_DIM];
    __shared__ float sm_v[8][HEAD_DIM];

    for (int t0 = 0; t0 < max_seq_len; t0 += 8) {
        int t_load = t0 + warp;
        if (t_load < max_seq_len) {
            float kv[8], vv[8];
            load_kv_head_8<KV_FMT>(k_cache, k_scale, t_load, kvh, lane, kv);
            load_kv_head_8<KV_FMT>(v_cache, v_scale, t_load, kvh, lane, vv);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                sm_k[warp][g * 32 + lane] = kv[g];
                sm_v[warp][g * 32 + lane] = vv[g];
            }
        }
        __syncthreads();

        if (valid_q) {
            int n_kv = min(8, seq_len - t0);
            for (int j = 0; j < n_kv; ++j) {
                float kv[8], vv[8];
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    kv[g] = sm_k[j][g * 32 + lane];
                    vv[g] = sm_v[j][g * 32 + lane];
                }
                #pragma unroll
                for (int q = 0; q < 3; ++q) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) dot = fmaf(qr[q][g], kv[g], dot);
                    dot = warp_sum(dot);
                    float mn = fmaxf(m[q], dot);
                    float al = expf(m[q] - mn);
                    float p = expf(dot - mn);
                    l[q] = l[q] * al + p;
                    m[q] = mn;
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) acc[q][g] = fmaf(p, vv[g], acc[q][g] * al);
                }
            }
        }
        __syncthreads();
    }

    if (!valid_q) return;
    #pragma unroll
    for (int q = 0; q < 3; ++q) {
        int qh = h0 + q;
        float inv_l = (l[q] > 0.0f) ? (1.0f / l[q]) : 0.0f;
        const float* gp = qg + (size_t)b * QG_DIM + qh * (HEAD_DIM * 2) + HEAD_DIM;
        __half* op = out_h + (size_t)b * Q_DIM + qh * HEAD_DIM;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int d = g * 32 + lane;
            float o = acc[q][g] * inv_l;
            op[d] = __float2half(o * sigmoid_f32(gp[d]));
        }
    }
}

// ============================================================================
// 8c. Blackwell TC Flash-Decoding stage 1 (wide copy path, B = 9..32)
//     Output contract identical to q38_full_attn_decode_stage1_kernel: FA
//     partials (unnormalized acc, m, l) per KV split in [B,24,KV_SPLIT_K,258].
//     QK^T / P@V on Tensor Cores with tile-level online softmax; the KV range is
//     split across blockIdx.z so wide copy passes get parallelism at long ctx.
//     grid = dim3(NUM_HEADS, ceil(B/16), KV_SPLIT_K), block = 128 (4 warps)
// ============================================================================
template <int KV_FMT>
__global__ void __launch_bounds__(128)
q38_full_attn_decode_tc_kernel(
    const float* __restrict__ q_in,   // [B, 24, 256]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    float* __restrict__ split_buf,    // [B, 24, KV_SPLIT_K, HEAD_DIM + 2]
    int B, const int32_t* __restrict__ d_pos) {
    constexpr int TQ = 16;
    constexpr int TK = 16;
    constexpr int DIM = HEAD_DIM;

    const int h = blockIdx.x;
    const int b0 = blockIdx.y * TQ;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int kvh = h / GQA_RATIO;
    const int m = lane >> 2, kk = (lane & 3) * 2;
    const int nq = min(TQ, B - b0);
    const int base_pos = *d_pos;
    const int seq_max = base_pos + B;
    const int chunk = (seq_max + KV_SPLIT_K - 1) / KV_SPLIT_K;
    const int t0 = sp * chunk;
    const int t1 = min(seq_max, t0 + chunk);

    const int srow = w * 4 + (lane >> 3);
    const int scol = (lane & 7) * 2;
    float m_row = -1e30f, l_row = 0.0f;

    if (t0 >= t1) {  // empty split: mark l = 0 so stage 2 skips it
        if (tid == 0) {
            for (int r = 0; r < nq; ++r) {
                float* dst = split_buf + (((size_t)(b0 + r) * NUM_HEADS + h) * KV_SPLIT_K + sp) * (DIM + 2);
                dst[DIM] = -1e30f;
                dst[DIM + 1] = 0.0f;
            }
        }
        return;
    }

    uint32_t qa[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int dbase = w * 64 + ks * 16;
        __half2 lo0 = __floats2half2_rn(0.f, 0.f), hi0 = lo0, lo1 = lo0, hi1 = lo0;
        if (m < nq) {
            const float* p = q_in + ((size_t)(b0 + m) * NUM_HEADS + h) * DIM + dbase;
            lo0 = __floats2half2_rn(p[kk] * INV_SQRT_HEAD_DIM, p[kk + 1] * INV_SQRT_HEAD_DIM);
            hi0 = __floats2half2_rn(p[kk + 8] * INV_SQRT_HEAD_DIM, p[kk + 9] * INV_SQRT_HEAD_DIM);
        }
        if (m + 8 < nq) {
            const float* p = q_in + ((size_t)(b0 + m + 8) * NUM_HEADS + h) * DIM + dbase;
            lo1 = __floats2half2_rn(p[kk] * INV_SQRT_HEAD_DIM, p[kk + 1] * INV_SQRT_HEAD_DIM);
            hi1 = __floats2half2_rn(p[kk + 8] * INV_SQRT_HEAD_DIM, p[kk + 9] * INV_SQRT_HEAD_DIM);
        }
        qa[ks][0] = *reinterpret_cast<uint32_t*>(&lo0);
        qa[ks][1] = *reinterpret_cast<uint32_t*>(&lo1);
        qa[ks][2] = *reinterpret_cast<uint32_t*>(&hi0);
        qa[ks][3] = *reinterpret_cast<uint32_t*>(&hi1);
    }

    __shared__ __half sm_k[TK][DIM + 8];
    __shared__ __half sm_vt[DIM][TK];
    __shared__ float sm_s[4][TQ][TK];
    __shared__ __half sm_p[TQ][TK];
    __shared__ float sm_alpha[TQ];

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int ta0 = t0 & ~(TK - 1);
    for (int tcur = ta0; tcur < t1; tcur += TK) {
        __syncthreads();
        #pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            const int tok = tcur + w * 4 + tt;
            const bool ok = (tok < t1) && (tok >= t0);
            float kv[8], vv[8];
            if (ok) {
                load_kv_head_8<KV_FMT>(k_cache, k_scale, tok, kvh, lane, kv);
                load_kv_head_8<KV_FMT>(v_cache, v_scale, tok, kvh, lane, vv);
            }
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                sm_k[tok - tcur][g * 32 + lane] = __float2half(ok ? kv[g] : 0.0f);
                sm_vt[g * 32 + lane][tok - tcur] = __float2half(ok ? vv[g] : 0.0f);
            }
        }
        __syncthreads();

        float cq[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) { cq[nt][0] = 0.f; cq[nt][1] = 0.f; cq[nt][2] = 0.f; cq[nt][3] = 0.f; }
        {
            const int n_in8 = lane >> 2, k0 = (lane & 3) * 2;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int koff = w * 64 + ks * 16 + k0;
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int tk = nt * 8 + n_in8;
                    __half2 b0h = *reinterpret_cast<const __half2*>(&sm_k[tk][koff]);
                    __half2 b1h = *reinterpret_cast<const __half2*>(&sm_k[tk][koff + 8]);
                    mma_m16n8k16_f32_f16(cq[nt][0], cq[nt][1], cq[nt][2], cq[nt][3],
                        qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                        *reinterpret_cast<uint32_t*>(&b0h), *reinterpret_cast<uint32_t*>(&b1h),
                        cq[nt][0], cq[nt][1], cq[nt][2], cq[nt][3]);
                }
            }
        }
        {
            const int mm = lane >> 2, n0 = (lane & 3) * 2;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col = nt * 8 + n0;
                sm_s[w][mm][col] = cq[nt][0];
                sm_s[w][mm][col + 1] = cq[nt][1];
                sm_s[w][mm + 8][col] = cq[nt][2];
                sm_s[w][mm + 8][col + 1] = cq[nt][3];
            }
        }
        __syncthreads();

        {
            const int row = srow, col = scol;
            const int pos_row = base_pos + b0 + row;
            float s0 = sm_s[0][row][col] + sm_s[1][row][col] + sm_s[2][row][col] + sm_s[3][row][col];
            float s1 = sm_s[0][row][col + 1] + sm_s[1][row][col + 1] + sm_s[2][row][col + 1] + sm_s[3][row][col + 1];
            const int tok0 = tcur + col, tok1v = tcur + col + 1;
            const bool ok0 = (row < nq) && (tok0 >= t0) && (tok0 <= pos_row);
            const bool ok1 = (row < nq) && (tok1v >= t0) && (tok1v <= pos_row);
            if (!ok0) s0 = -1e30f;
            if (!ok1) s1 = -1e30f;
            float mx = fmaxf(s0, s1);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            const float m_new = fmaxf(m_row, mx);
            const float alpha = (m_row <= -1e29f) ? 0.0f : expf(m_row - m_new);
            const float p0 = ok0 ? expf(s0 - m_new) : 0.0f;
            const float p1 = ok1 ? expf(s1 - m_new) : 0.0f;
            float rs = p0 + p1;
            rs += __shfl_xor_sync(0xffffffffu, rs, 1);
            rs += __shfl_xor_sync(0xffffffffu, rs, 2);
            rs += __shfl_xor_sync(0xffffffffu, rs, 4);
            l_row = l_row * alpha + rs;
            m_row = m_new;
            sm_p[row][col] = __float2half(p0);
            sm_p[row][col + 1] = __float2half(p1);
            if ((lane & 7) == 0) sm_alpha[row] = alpha;
        }
        __syncthreads();

        {
            const int mm = lane >> 2, k0 = (lane & 3) * 2;
            const float a_lo = sm_alpha[mm], a_hi = sm_alpha[mm + 8];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[nt][0] *= a_lo; acc[nt][1] *= a_lo;
                acc[nt][2] *= a_hi; acc[nt][3] *= a_hi;
            }
            const __half2 pa0 = *reinterpret_cast<const __half2*>(&sm_p[mm][k0]);
            const __half2 pa1 = *reinterpret_cast<const __half2*>(&sm_p[mm + 8][k0]);
            const __half2 pa2 = *reinterpret_cast<const __half2*>(&sm_p[mm][k0 + 8]);
            const __half2 pa3 = *reinterpret_cast<const __half2*>(&sm_p[mm + 8][k0 + 8]);
            const int n_dim = lane >> 2;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int dim = w * 64 + nt * 8 + n_dim;
                const __half2 vb0 = *reinterpret_cast<const __half2*>(&sm_vt[dim][k0]);
                const __half2 vb1 = *reinterpret_cast<const __half2*>(&sm_vt[dim][k0 + 8]);
                mma_m16n8k16_f32_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    *reinterpret_cast<const uint32_t*>(&pa0), *reinterpret_cast<const uint32_t*>(&pa1),
                    *reinterpret_cast<const uint32_t*>(&pa2), *reinterpret_cast<const uint32_t*>(&pa3),
                    *reinterpret_cast<const uint32_t*>(&vb0), *reinterpret_cast<const uint32_t*>(&vb1),
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }
    }

    // FA partials -> split buffer
    {
        const int mm = lane >> 2, n0 = (lane & 3) * 2;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = r ? (mm + 8) : mm;
            if (row >= nq) continue;
            float* dst = split_buf + (((size_t)(b0 + row) * NUM_HEADS + h) * KV_SPLIT_K + sp) * (DIM + 2);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int dim = w * 64 + nt * 8 + n0;
                dst[dim] = acc[nt][r * 2 + 0];
                dst[dim + 1] = acc[nt][r * 2 + 1];
            }
        }
        if ((lane & 7) == 0 && srow < nq) {
            float* dst = split_buf + (((size_t)(b0 + srow) * NUM_HEADS + h) * KV_SPLIT_K + sp) * (DIM + 2);
            dst[DIM] = m_row;
            dst[DIM + 1] = l_row;
        }
    }
}

// ============================================================================
// 8b. Blackwell TC Flash-Attention Prefill (v3): mma.m16n8k16 FP16 + FP32 acc.
//     grid = dim3(NUM_HEADS, ceil(B/PREFILL_TQ)), block = 128 (4 warps).
//     PREFILL_TQ queries/block in PREFILL_TQ/16 16-row mma groups, TILE_KV = 16 tokens/iter.
//     Warp w owns dim slice [w*64, w*64+64); QK^T partials combined in smem,
//     tile-level online softmax (1 exp per score per 16-token tile) + PV mma.
//     The KV tile is re-read once per query tile, so the query tile width divides the
//     attention's dominant traffic term (BENCHMARKS 1.26).
// ============================================================================
template <int KV_FMT>
__global__ void __launch_bounds__(128)
q38_full_attn_prefill_tc_kernel(
    const float* __restrict__ q_in,   // [B, 24, 256]
    const float* __restrict__ qg,     // [B, 12288]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    __half* __restrict__ out_h,       // [B, 6144]
    const int32_t* __restrict__ d_pos,
    int B) {
    constexpr int TQ = PREFILL_TQ;
    constexpr int NG = TQ / 16;   // 16-row mma groups per block
    constexpr int TK = 16;
    constexpr int DIM = HEAD_DIM;

    const int h = blockIdx.x;       // 0..23
    const int b0 = blockIdx.y * TQ;
    const int tid = threadIdx.x;    // 0..127
    const int w = tid >> 5;         // 0..3
    const int lane = tid & 31;
    const int kvh = h / GQA_RATIO;  // 0..3

    const int base_pos = *d_pos;
    const int nq = min(TQ, B - b0);
    const int last_b = min(B - 1, b0 + TQ - 1);
    const int t_end = base_pos + last_b + 1;

    // Q A-fragments preloaded: per row group, 4 k16-steps over this warp's 64-dim slice
    uint32_t qa[NG][4][4];
    {
        const int m = lane >> 2;
        const int kk = (lane & 3) * 2;
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            const int r0 = g * 16 + m;   // row within the block
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int dbase = w * 64 + ks * 16;
                __half2 h00 = __floats2half2_rn(0.f, 0.f), h01 = h00, h10 = h00, h11 = h00;
                if (r0 < nq) {
                    const float* p = q_in + ((size_t)(b0 + r0) * NUM_HEADS + h) * DIM + dbase;
                    h00 = __floats2half2_rn(p[kk] * INV_SQRT_HEAD_DIM, p[kk + 1] * INV_SQRT_HEAD_DIM);
                    h01 = __floats2half2_rn(p[kk + 8] * INV_SQRT_HEAD_DIM, p[kk + 9] * INV_SQRT_HEAD_DIM);
                }
                if (r0 + 8 < nq) {
                    const float* p = q_in + ((size_t)(b0 + r0 + 8) * NUM_HEADS + h) * DIM + dbase;
                    h10 = __floats2half2_rn(p[kk] * INV_SQRT_HEAD_DIM, p[kk + 1] * INV_SQRT_HEAD_DIM);
                    h11 = __floats2half2_rn(p[kk + 8] * INV_SQRT_HEAD_DIM, p[kk + 9] * INV_SQRT_HEAD_DIM);
                }
                qa[g][ks][0] = *reinterpret_cast<uint32_t*>(&h00); // A[m][k..k+1]
                qa[g][ks][1] = *reinterpret_cast<uint32_t*>(&h10); // A[m+8][k..k+1]
                qa[g][ks][2] = *reinterpret_cast<uint32_t*>(&h01); // A[m][k+8..k+9]
                qa[g][ks][3] = *reinterpret_cast<uint32_t*>(&h11); // A[m+8][k+8..k+9]
            }
        }
    }

    __shared__ __half sm_k[TK][DIM];   // K tile [token][dim]  (8 KiB)
    __shared__ __half sm_vt[DIM][TK];  // V tile [dim][token]  (8 KiB, transposed)
    __shared__ float sm_s[4][TQ][TK];  // warp QK partials
    __shared__ __half sm_p[TQ][TK];    // softmax P
    __shared__ float sm_alpha[TQ];
    __shared__ float sm_l[TQ];

    float acc[NG][8][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) { acc[g][i][0] = acc[g][i][1] = acc[g][i][2] = acc[g][i][3] = 0.f; }
    }

    const int srow = tid >> 3;               // softmax row of this thread (0..15), plus +16 per group
    const int scol = (tid & 7) * 2;          // even column pair
    float m_row[NG], l_row[NG];
    #pragma unroll
    for (int g = 0; g < NG; ++g) { m_row[g] = -1e30f; l_row[g] = 0.f; }

    for (int t0 = 0; t0 < t_end; t0 += TK) {
        __syncthreads(); // previous tile's PV reads finished

        // ---- load K/V tile: warp w loads tokens t0+4w .. t0+4w+3
        #pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            const int tok = t0 + w * 4 + tt;
            const int sl = w * 4 + tt;
            if (tok < t_end) {
                float kv[8], vv[8];
                load_kv_head_8<KV_FMT>(k_cache, k_scale, tok, kvh, lane, kv);
                load_kv_head_8<KV_FMT>(v_cache, v_scale, tok, kvh, lane, vv);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    sm_k[sl][g * 32 + lane] = __float2half(kv[g]);
                    sm_vt[g * 32 + lane][sl] = __float2half(vv[g]);
                }
            } else {
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    sm_k[sl][g * 32 + lane] = __float2half(0.f);
                    sm_vt[g * 32 + lane][sl] = __float2half(0.f);
                }
            }
        }
        __syncthreads();

        // ---- QK^T partial (this warp's 64-dim slice): per group, 4 k-steps x 2 kv n8-tiles
        float cq[NG][2][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) { cq[g][i][0] = cq[g][i][1] = cq[g][i][2] = cq[g][i][3] = 0.f; }
        }
        {
            const int n_in8 = lane >> 2;    // kv token within n8 tile
            const int k0 = (lane & 3) * 2;  // k offset within a 16-step
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int koff = w * 64 + ks * 16 + k0;
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int tok = nt * 8 + n_in8;
                        __half2 b0h = *reinterpret_cast<const __half2*>(&sm_k[tok][koff]);
                        __half2 b1h = *reinterpret_cast<const __half2*>(&sm_k[tok][koff + 8]);
                        mma_m16n8k16_f32_f16(
                            cq[g][nt][0], cq[g][nt][1], cq[g][nt][2], cq[g][nt][3],
                            qa[g][ks][0], qa[g][ks][1], qa[g][ks][2], qa[g][ks][3],
                            *reinterpret_cast<uint32_t*>(&b0h), *reinterpret_cast<uint32_t*>(&b1h),
                            cq[g][nt][0], cq[g][nt][1], cq[g][nt][2], cq[g][nt][3]);
                    }
                }
            }
        }
        // write warp partials
        {
            const int m = lane >> 2;
            const int n0 = (lane & 3) * 2;
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int row = g * 16 + m;
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    sm_s[w][row][nt * 8 + n0] = cq[g][nt][0];
                    sm_s[w][row][nt * 8 + n0 + 1] = cq[g][nt][1];
                    sm_s[w][row + 8][nt * 8 + n0] = cq[g][nt][2];
                    sm_s[w][row + 8][nt * 8 + n0 + 1] = cq[g][nt][3];
                }
            }
        }
        __syncthreads();

        // ---- combine partials + online softmax (2 elements per thread per row group)
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            const int row = g * 16 + srow;
            float s0 = 0.f, s1 = 0.f;
            #pragma unroll
            for (int ww = 0; ww < 4; ++ww) {
                s0 += sm_s[ww][row][scol];
                s1 += sm_s[ww][row][scol + 1];
            }
            const int pos_row = base_pos + b0 + row;
            const bool rv = (row < nq);
            const bool v0 = rv && (t0 + scol <= pos_row);
            const bool v1 = rv && (t0 + scol + 1 <= pos_row);
            if (!v0) s0 = -1e30f;
            if (!v1) s1 = -1e30f;
            float mx = fmaxf(s0, s1);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            const float m_new = fmaxf(m_row[g], mx);
            const float alpha = (m_row[g] <= -1e29f) ? 0.f : expf(m_row[g] - m_new);
            const float p0 = v0 ? expf(s0 - m_new) : 0.f;
            const float p1 = v1 ? expf(s1 - m_new) : 0.f;
            float sum = p0 + p1;
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);
            l_row[g] = l_row[g] * alpha + sum;
            m_row[g] = m_new;
            const __half2 ph = __floats2half2_rn(p0, p1);
            *reinterpret_cast<__half2*>(&sm_p[row][scol]) = ph;
            if (scol == 0) sm_alpha[row] = alpha;
        }
        __syncthreads();

        // ---- rescale accumulators + PV mma (P[TQx16] @ Vt[16 x 64-slice])
        {
            const int m = lane >> 2;
            const int k0 = (lane & 3) * 2;
            const int n_dim = lane >> 2;
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const float a_lo = sm_alpha[g * 16 + m];
                const float a_hi = sm_alpha[g * 16 + m + 8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[g][i][0] *= a_lo; acc[g][i][1] *= a_lo;
                    acc[g][i][2] *= a_hi; acc[g][i][3] *= a_hi;
                }
                const __half2 pa0 = *reinterpret_cast<const __half2*>(&sm_p[g * 16 + m][k0]);
                const __half2 pa1 = *reinterpret_cast<const __half2*>(&sm_p[g * 16 + m + 8][k0]);
                const __half2 pa2 = *reinterpret_cast<const __half2*>(&sm_p[g * 16 + m][k0 + 8]);
                const __half2 pa3 = *reinterpret_cast<const __half2*>(&sm_p[g * 16 + m + 8][k0 + 8]);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int dcol = w * 64 + nt * 8 + n_dim;
                    __half2 b0h = *reinterpret_cast<const __half2*>(&sm_vt[dcol][k0]);
                    __half2 b1h = *reinterpret_cast<const __half2*>(&sm_vt[dcol][k0 + 8]);
                    mma_m16n8k16_f32_f16(
                        acc[g][nt][0], acc[g][nt][1], acc[g][nt][2], acc[g][nt][3],
                        *reinterpret_cast<uint32_t*>(const_cast<__half2*>(&pa0)),
                        *reinterpret_cast<uint32_t*>(const_cast<__half2*>(&pa1)),
                        *reinterpret_cast<uint32_t*>(const_cast<__half2*>(&pa2)),
                        *reinterpret_cast<uint32_t*>(const_cast<__half2*>(&pa3)),
                        *reinterpret_cast<uint32_t*>(&b0h), *reinterpret_cast<uint32_t*>(&b1h),
                        acc[g][nt][0], acc[g][nt][1], acc[g][nt][2], acc[g][nt][3]);
                }
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < NG; ++g) sm_l[g * 16 + srow] = l_row[g];
    __syncthreads();
    {
        const int m = lane >> 2;
        const int n0 = (lane & 3) * 2;
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            #pragma unroll
            for (int half_ = 0; half_ < 2; ++half_) {
                const int row = g * 16 + m + half_ * 8;
                const int b = b0 + row;
                if (b >= B) continue;
                const float cl = sm_l[row];
                if (cl <= 0.f) continue;
                const float inv_l = 1.0f / cl;
                const float* gp = qg + (size_t)b * QG_DIM + (size_t)h * (HEAD_DIM * 2) + HEAD_DIM;
                __half* op = out_h + (size_t)b * Q_DIM + (size_t)h * HEAD_DIM;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int dcol = w * 64 + nt * 8 + n0;
                    const float o0 = acc[g][nt][half_ * 2 + 0] * inv_l * sigmoid_f32(gp[dcol]);
                    const float o1 = acc[g][nt][half_ * 2 + 1] * inv_l * sigmoid_f32(gp[dcol + 1]);
                    *reinterpret_cast<__half2*>(op + dcol) = __floats2half2_rn(o0, o1);
                }
            }
        }
    }
}

// ============================================================================
template <int KV_FMT>
__global__ void __launch_bounds__(256)
q38_full_attn_prefill_kernel(
    const float* __restrict__ q_in,  // [B, 24, 256]
    const float* __restrict__ qg,    // [B, 12288]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    __half* __restrict__ out_h,      // [B, 6144]
    const int32_t* __restrict__ d_pos) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int kvh = qh / GQA_RATIO;
    int tid = threadIdx.x;
    int warp = tid >> 5; // 0..7
    int lane = tid & 31;

    int seq_len = (*d_pos) + b + 1;
    const float* qp = q_in + ((size_t)b * NUM_HEADS + qh) * HEAD_DIM;
    float qr[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) qr[g] = qp[g * 32 + lane] * INV_SQRT_HEAD_DIM;

    float m = -1e30f;
    float l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int t = warp; t < seq_len; t += 8) {
        float kv[8], vv[8];
        load_kv_head_8<KV_FMT>(k_cache, k_scale, t, kvh, lane, kv);
        float dot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) dot = fmaf(qr[g], kv[g], dot);
        dot = warp_sum(dot);

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * alpha + p;
        m = m_new;

        load_kv_head_8<KV_FMT>(v_cache, v_scale, t, kvh, lane, vv);
        #pragma unroll
        for (int g = 0; g < 8; ++g) acc[g] = fmaf(p, vv[g], acc[g] * alpha);
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][HEAD_DIM];
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) sm_acc[warp][g * 32 + lane] = acc[g];
    __syncthreads();

    float m_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
    }
    float l_tot = 0.0f;
    float o_acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
            float sc = expf(sm_m[w] - m_max);
            l_tot += sm_l[w] * sc;
            o_acc = fmaf(sm_acc[w][tid], sc, o_acc);
        }
    }
    float o = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;
    float g = qg[(size_t)b * QG_DIM + qh * (HEAD_DIM * 2) + HEAD_DIM + tid];
    out_h[(size_t)b * Q_DIM + qh * HEAD_DIM + tid] = __float2half(o * sigmoid_f32(g));
}

// ============================================================================
// 9. SwiGLU: out_h[i] = f16(silu(gate[i]) * up[i]) over B * INTERMEDIATE
// ============================================================================
__global__ void q38_swiglu_f16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__ out_h,
    size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        float4 g = *reinterpret_cast<const float4*>(gate + i);
        float4 u = *reinterpret_cast<const float4*>(up + i);
        float y0 = silu_f32(g.x) * u.x;
        float y1 = silu_f32(g.y) * u.y;
        float y2 = silu_f32(g.z) * u.z;
        float y3 = silu_f32(g.w) * u.w;
        *reinterpret_cast<__half2*>(out_h + i) = __floats2half2_rn(y0, y1);
        *reinterpret_cast<__half2*>(out_h + i + 2) = __floats2half2_rn(y2, y3);
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) {
            out_h[k] = __float2half(silu_f32(gate[k]) * up[k]);
        }
    }
}

// ============================================================================
// 10. Residual Add + Optional Runtime Fisher-LDA Directional Ablation + Optional Write Dump
//     Formula when abl_r != nullptr:
//       y <- y - w * I(!abl_d || d.y > tau) * max(r.y - c, floor) * r
//     abl_p = {w, c (offset), floor, tau (threshold)}
//     Grid: B, Block: 256 (each thread handles 5 float4s = 20 floats, 256*20 = 5120!)
// ============================================================================
__global__ void __launch_bounds__(256)
q38_res_add_ablate_kernel(
    float* __restrict__ x,          // [B, 5120] residual stream (updated in-place)
    const float* __restrict__ y,    // [B, 5120] sublayer write
    const float* __restrict__ abl_r,// [5120] optional refusal direction
    const float* __restrict__ abl_d,// [5120] optional Fisher-LDA detector
    const float* __restrict__ abl_p,// [4] optional {w, offset, floor, threshold}
    float* __restrict__ dump_last,  // [5120] optional dump of raw y for token b == B-1
    int B) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    const float* yb = y + (size_t)b * HIDDEN;
    float* xb = x + (size_t)b * HIDDEN;

    if (dump_last != nullptr && b == B - 1) {
        #pragma unroll
        for (int i = tid; i < HIDDEN / 4; i += 256) {
            *reinterpret_cast<float4*>(dump_last + i * 4) =
                *reinterpret_cast<const float4*>(yb + i * 4);
        }
    }

    if (abl_r == nullptr) {
        #pragma unroll
        for (int i = tid; i < HIDDEN / 4; i += 256) {
            float4 xv = *reinterpret_cast<const float4*>(xb + i * 4);
            float4 yv = *reinterpret_cast<const float4*>(yb + i * 4);
            *reinterpret_cast<float4*>(xb + i * 4) =
                make_float4(xv.x + yv.x, xv.y + yv.y, xv.z + yv.z, xv.w + yv.w);
        }
        return;
    }

    float dr = 0.0f;
    float dd = 0.0f;
    #pragma unroll
    for (int i = tid; i < HIDDEN / 4; i += 256) {
        float4 yv = *reinterpret_cast<const float4*>(yb + i * 4);
        float4 rv = *reinterpret_cast<const float4*>(abl_r + i * 4);
        dr = fmaf(yv.x, rv.x, fmaf(yv.y, rv.y, fmaf(yv.z, rv.z, fmaf(yv.w, rv.w, dr))));
        if (abl_d != nullptr) {
            float4 dv = *reinterpret_cast<const float4*>(abl_d + i * 4);
            dd = fmaf(yv.x, dv.x, fmaf(yv.y, dv.y, fmaf(yv.z, dv.z, fmaf(yv.w, dv.w, dd))));
        }
    }
    dr = warp_sum(dr);
    dd = warp_sum(dd);
    __shared__ float sm_r[8];
    __shared__ float sm_d[8];
    __shared__ float s_coeff;
    if (lane == 0) {
        sm_r[warp] = dr;
        sm_d[warp] = dd;
    }
    __syncthreads();
    if (warp == 0) {
        float tot_r = warp_sum((lane < 8) ? sm_r[lane] : 0.0f);
        float tot_d = abl_d ? warp_sum((lane < 8) ? sm_d[lane] : 0.0f) : 0.0f;
        if (lane == 0) {
            float4 ap = __ldg(reinterpret_cast<const float4*>(abl_p));
            s_coeff = (!abl_d || tot_d > ap.w) ? (ap.x * fmaxf(tot_r - ap.y, ap.z)) : 0.0f;
        }
    }
    __syncthreads();
    float k = s_coeff;

    #pragma unroll
    for (int i = tid; i < HIDDEN / 4; i += 256) {
        float4 xv = *reinterpret_cast<const float4*>(xb + i * 4);
        float4 yv = *reinterpret_cast<const float4*>(yb + i * 4);
        float4 rv = *reinterpret_cast<const float4*>(abl_r + i * 4);
        *reinterpret_cast<float4*>(xb + i * 4) = make_float4(
            xv.x + (yv.x - k * rv.x),
            xv.y + (yv.y - k * rv.y),
            xv.z + (yv.z - k * rv.z),
            xv.w + (yv.w - k * rv.w));
    }
}

// ============================================================================
// 10b. FUSED Residual Add + Optional Fisher-LDA Ablation + Next Zero-Centered RMSNorm -> FP16
//      Eliminates 128 kernel launches + 2.5 MB residual round-trips per token!
// ============================================================================
__global__ void __launch_bounds__(256)
q38_res_add_ablate_rmsnorm_f16_kernel(
    float* __restrict__ x,               // [B, 5120] updated in-place
    const float* __restrict__ y,         // [B, 5120] sublayer write
    const __nv_bfloat16* __restrict__ w, // [5120] next layer norm weight (zero-centered 1+w)
    __half* __restrict__ out_h,          // [B, 5120] normalized FP16 output
    const float* __restrict__ abl_r,     // optional [5120]
    const float* __restrict__ abl_d,     // optional [5120]
    const float* __restrict__ abl_p) {   // optional [4]
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float* xb = x + (size_t)b * HIDDEN;
    const float* yb = y + (size_t)b * HIDDEN;
    __half* oh = out_h + (size_t)b * HIDDEN;

    pdl_wait();

    __shared__ float sm_a[8];
    __shared__ float sm_b[8];
    __shared__ float s_val;

    float k = 0.0f;
    if (abl_r != nullptr) {
        float dr = 0.0f, dd = 0.0f;
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            int c = (tid + i * 256) * 4;
            float4 yv = *reinterpret_cast<const float4*>(yb + c);
            float4 rv = *reinterpret_cast<const float4*>(abl_r + c);
            dr = fmaf(yv.x, rv.x, fmaf(yv.y, rv.y, fmaf(yv.z, rv.z, fmaf(yv.w, rv.w, dr))));
            if (abl_d != nullptr) {
                float4 dv = *reinterpret_cast<const float4*>(abl_d + c);
                dd = fmaf(yv.x, dv.x, fmaf(yv.y, dv.y, fmaf(yv.z, dv.z, fmaf(yv.w, dv.w, dd))));
            }
        }
        dr = warp_sum(dr);
        dd = warp_sum(dd);
        if (lane == 0) { sm_a[warp] = dr; sm_b[warp] = dd; }
        __syncthreads();
        if (warp == 0) {
            float tot_r = warp_sum((lane < 8) ? sm_a[lane] : 0.0f);
            float tot_d = abl_d ? warp_sum((lane < 8) ? sm_b[lane] : 0.0f) : 0.0f;
            if (lane == 0) {
                float4 ap = __ldg(reinterpret_cast<const float4*>(abl_p));
                s_val = (!abl_d || tot_d > ap.w) ? (ap.x * fmaxf(tot_r - ap.y, ap.z)) : 0.0f;
            }
        }
        __syncthreads();
        k = s_val;
    }

    float4 regs[5];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int c = (tid + i * 256) * 4;
        float4 xv = *reinterpret_cast<const float4*>(xb + c);
        float4 yv = *reinterpret_cast<const float4*>(yb + c);
        if (abl_r != nullptr) {
            float4 rv = *reinterpret_cast<const float4*>(abl_r + c);
            xv.x += yv.x - k * rv.x;
            xv.y += yv.y - k * rv.y;
            xv.z += yv.z - k * rv.z;
            xv.w += yv.w - k * rv.w;
        } else {
            xv.x += yv.x;
            xv.y += yv.y;
            xv.z += yv.z;
            xv.w += yv.w;
        }
        regs[i] = xv;
        *reinterpret_cast<float4*>(xb + c) = xv;
        sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
    }
    sq = warp_sum(sq);
    if (lane == 0) sm_a[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm_a[lane] : 0.0f);
        if (lane == 0) s_val = rsqrtf(tot * (1.0f / (float)HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    float ir = s_val;

    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int c = (tid + i * 256) * 4;
        float4 v = regs[i];
        float w0 = 1.0f + __bfloat162float(w[c + 0]);
        float w1 = 1.0f + __bfloat162float(w[c + 1]);
        float w2 = 1.0f + __bfloat162float(w[c + 2]);
        float w3 = 1.0f + __bfloat162float(w[c + 3]);
        *reinterpret_cast<__half2*>(oh + c) = __floats2half2_rn(v.x * ir * w0, v.y * ir * w1);
        *reinterpret_cast<__half2*>(oh + c + 2) = __floats2half2_rn(v.z * ir * w2, v.w * ir * w3);
    }
    pdl_trigger();
}

// ============================================================================
// 11. LM Head (248,320 x 5,120 NVFP4 / FP8 / BF16, NO softcap!) + GPU Argmax / Sampling
// ============================================================================
template <int KIND> // 0=BF16, 1=FP8, 2=NVFP4
__global__ void __launch_bounds__(256)
q38_lm_head_stage1_kernel(
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    const float* __restrict__ row_scales,
    float global_scale,
    const __half* __restrict__ x_h, // [B, 5120]
    float* __restrict__ out_logits, // optional [B, VOCAB_SIZE]
    float* __restrict__ scratch_val,// [B, LM_HEAD_BLOCKS]
    int32_t* __restrict__ scratch_idx,
    const SampleConfig* __restrict__ sample_cfg,
    int vocab_n,
    int B) {
    int bid = blockIdx.x;
    int b = blockIdx.y;
    int warp = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int global_warp = bid * 8 + warp;
    int stride = gridDim.x * 8;

    const __half* xb = x_h + (size_t)b * HIDDEN;
    pdl_wait();
    bool write_logits = (out_logits != nullptr) &&
                        (sample_cfg == nullptr || sample_cfg->inv_temp != 0.0f);
    float* lg = write_logits ? (out_logits + (size_t)b * vocab_n) : nullptr;

    float best_v = -1e30f;
    int best_i = 0;

    for (int row = global_warp; row < vocab_n; row += stride) {
        float acc = 0.0f;
        if constexpr (KIND == 2) {
            const uint4* w_row = reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(w_data) + (size_t)row * (HIDDEN / 2));
            const uint16_t* s_row = reinterpret_cast<const uint16_t*>(
                w_scales + (size_t)row * (HIDDEN / 16));
            // 5120 / 32 = 160 pairs -> 5 iterations per lane with 128-bit streaming loads!
            __half2 wh0, wh1, wh2, wh3;
            for (int pair = lane; pair < HIDDEN / 32; pair += 32) {
                uint4 w16 = ld_stream_u4(w_row + pair);
                float2 scf = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(s_row + pair)));
                int koff = pair << 5;
                // Block 0 (16 weights)
                const uint4* x4 = reinterpret_cast<const uint4*>(xb + koff);
                uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
                const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
                cvt_e2m1x8_to_half2x4(w16.x, wh0, wh1, wh2, wh3);
                __half2 p0 = __hmul2(wh0, xb0[0]), p1 = __hmul2(wh1, xb0[1]);
                p0 = __hfma2(wh2, xb0[2], p0); p1 = __hfma2(wh3, xb0[3], p1);
                cvt_e2m1x8_to_half2x4(w16.y, wh0, wh1, wh2, wh3);
                p0 = __hfma2(wh0, xb1[0], p0); p1 = __hfma2(wh1, xb1[1], p1);
                p0 = __hfma2(wh2, xb1[2], p0); p1 = __hfma2(wh3, xb1[3], p1);
                float2 pf = __half22float2(__hadd2(p0, p1));
                acc = fmaf(pf.x + pf.y, scf.x, acc);
                // Block 1 (16 weights)
                xv0 = __ldg(x4 + 2); xv1 = __ldg(x4 + 3);
                xb0 = reinterpret_cast<const __half2*>(&xv0);
                xb1 = reinterpret_cast<const __half2*>(&xv1);
                cvt_e2m1x8_to_half2x4(w16.z, wh0, wh1, wh2, wh3);
                p0 = __hmul2(wh0, xb0[0]); p1 = __hmul2(wh1, xb0[1]);
                p0 = __hfma2(wh2, xb0[2], p0); p1 = __hfma2(wh3, xb0[3], p1);
                cvt_e2m1x8_to_half2x4(w16.w, wh0, wh1, wh2, wh3);
                p0 = __hfma2(wh0, xb1[0], p0); p1 = __hfma2(wh1, xb1[1], p1);
                p0 = __hfma2(wh2, xb1[2], p0); p1 = __hfma2(wh3, xb1[3], p1);
                pf = __half22float2(__hadd2(p0, p1));
                acc = fmaf(pf.x + pf.y, scf.y, acc);
            }
            acc = warp_sum(acc) * global_scale;
        } else if constexpr (KIND == 1) {
            const uint4* w_row = reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(w_data) + (size_t)row * HIDDEN);
            for (int blk = lane; blk < HIDDEN / 16; blk += 32) {
                uint4 w16 = __ldg(w_row + blk);
                const uint32_t ws[4] = {w16.x, w16.y, w16.z, w16.w};
                const uint4* x4 = reinterpret_cast<const uint4*>(xb + (blk << 4));
                uint4 xv0 = __ldg(x4);
                uint4 xv1 = __ldg(x4 + 1);
                const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
                __half2 p0 = __hmul2(cvt_e4m3x2_to_half2((uint16_t)(ws[0] & 0xFFFFu)), xb0[0]);
                __half2 p1 = __hmul2(cvt_e4m3x2_to_half2((uint16_t)(ws[0] >> 16)), xb0[1]);
                p0 = __hfma2(cvt_e4m3x2_to_half2((uint16_t)(ws[1] & 0xFFFFu)), xb0[2], p0);
                p1 = __hfma2(cvt_e4m3x2_to_half2((uint16_t)(ws[1] >> 16)), xb0[3], p1);
                p0 = __hfma2(cvt_e4m3x2_to_half2((uint16_t)(ws[2] & 0xFFFFu)), xb1[0], p0);
                p1 = __hfma2(cvt_e4m3x2_to_half2((uint16_t)(ws[2] >> 16)), xb1[1], p1);
                p0 = __hfma2(cvt_e4m3x2_to_half2((uint16_t)(ws[3] & 0xFFFFu)), xb1[2], p0);
                p1 = __hfma2(cvt_e4m3x2_to_half2((uint16_t)(ws[3] >> 16)), xb1[3], p1);
                float2 pf = __half22float2(__hadd2(p0, p1));
                acc += pf.x + pf.y;
            }
            acc = warp_sum(acc) * __ldg(row_scales + row);
        } else {
            const __nv_bfloat16* w_row = static_cast<const __nv_bfloat16*>(w_data) + (size_t)row * HIDDEN;
            for (int k = lane * 4; k < HIDDEN; k += 128) {
                float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(xb + k));
                float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(xb + k + 2));
                acc = fmaf(__bfloat162float(w_row[k + 0]), x0.x, acc);
                acc = fmaf(__bfloat162float(w_row[k + 1]), x0.y, acc);
                acc = fmaf(__bfloat162float(w_row[k + 2]), x1.x, acc);
                acc = fmaf(__bfloat162float(w_row[k + 3]), x1.y, acc);
            }
            acc = warp_sum(acc);
        }

        if (lane == 0) {
            if (write_logits) lg[row] = acc;
            if (acc > best_v) {
                best_v = acc;
                best_i = row;
            }
        }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) {
        sm_v[warp] = best_v;
        sm_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float bv = sm_v[0];
        int32_t bi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > bv) { bv = sm_v[w]; bi = sm_i[w]; }
        }
        scratch_val[(size_t)b * LM_HEAD_BLOCKS + bid] = bv;
        scratch_idx[(size_t)b * LM_HEAD_BLOCKS + bid] = bi;
    }
    pdl_trigger();
}

// ============================================================================
// 11b. Batched NVFP4 LM Head Stage 1 (B = 2..8): 4-Warp Split-K Zero-Shuffle TC!
//      128 threads/CTA cooperate on 16 rows (8x less L2/TLB thrash!) with 64B ld_stream_u4!
// ============================================================================
template <int B_CONST, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
q38_lm_head_nvfp4_batched_kernel(
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float global_scale,
    const __half* __restrict__ x_h,   // [B_CONST, 5120]
    float* __restrict__ out_logits,   // optional [B_CONST, VOCAB_SIZE]
    float* __restrict__ scratch_val,  // [B_CONST, LM_HEAD_BLOCKS]
    int32_t* __restrict__ scratch_idx,// [B_CONST, LM_HEAD_BLOCKS]
    int vocab_n) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;       // 0..127
    int warp = tid >> 5;         // 0..3 (split-K across 4 warps)
    int lane = tid & 31;
    int g = lane >> 2;           // 0..7
    int t = lane & 3;            // 0..3

    int n_tiles = (vocab_n + 15) >> 4;
    int stride_tiles = gridDim.x;

    pdl_wait();

    __shared__ float sm[4][16][8];
    __shared__ float sm_bv[16][8];
    __shared__ int32_t sm_bi[16][8];

    int r_loc = tid >> 3; // 0..15
    int b_loc = tid & 7;  // 0..7
    float my_bv = -1e30f;
    int32_t my_bi = 0;

    for (int tile = bid; tile < n_tiles; tile += stride_tiles) {
        int row_base = tile << 4;
        int r0 = row_base + g;
        int r1 = r0 + 8;
        bool v0 = (r0 < vocab_n);
        bool v1 = (r1 < vocab_n);

        const uint4* wr0 = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(w_data) + (size_t)(v0 ? r0 : 0) * (HIDDEN / 2));
        const uint4* wr1 = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(w_data) + (size_t)(v1 ? r1 : 0) * (HIDDEN / 2));
        const uint16_t* sr0 = reinterpret_cast<const uint16_t*>(
            w_scales + (size_t)(v0 ? r0 : 0) * (HIDDEN / 16));
        const uint16_t* sr1 = reinterpret_cast<const uint16_t*>(
            w_scales + (size_t)(v1 ? r1 : 0) * (HIDDEN / 16));

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        // HIDDEN = 5120 -> 160 chunks of 32 weights -> 10 iters per warp (4 warps x 4 threads = 16 chunks/iter!)
        for (int base_c = warp * 4; base_c < (HIDDEN >> 5); base_c += 16) {
            int c = base_c + t;
            uint4 raw0 = v0 ? ld_stream_u4(wr0 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw1 = v1 ? ld_stream_u4(wr1 + c) : make_uint4(0u, 0u, 0u, 0u);
            __half2 hsc0 = v0 ? cvt_e4m3x2_to_half2(ld_scale_u16(sr0 + c)) : __float2half2_rn(0.0f);
            __half2 hsc1 = v1 ? cvt_e4m3x2_to_half2(ld_scale_u16(sr1 + c)) : __float2half2_rn(0.0f);
            __half2 s0_lo = __low2half2(hsc0), s0_hi = __high2half2(hsc0);
            __half2 s1_lo = __low2half2(hsc1), s1_hi = __high2half2(hsc1);

            uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0, xq2 = xq0, xq3 = xq0;
            if (g < B_CONST) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)g * HIDDEN + (c << 5));
                xq0 = __ldg(xp + 0); xq1 = __ldg(xp + 1);
                xq2 = __ldg(xp + 2); xq3 = __ldg(xp + 3);
            }

            auto step8 = [&](uint32_t w0, uint32_t w1, __half2 sc0, __half2 sc1, uint4 xq) {
                __half2 a0, a1, a2, a3, b0, b1, b2, b3;
                cvt_e2m1x8_to_half2x4(w0, a0, a1, a2, a3);
                cvt_e2m1x8_to_half2x4(w1, b0, b1, b2, b3);
                a0 = __hmul2(a0, sc0); a1 = __hmul2(a1, sc0); a2 = __hmul2(a2, sc0); a3 = __hmul2(a3, sc0);
                b0 = __hmul2(b0, sc1); b1 = __hmul2(b1, sc1); b2 = __hmul2(b2, sc1); b3 = __hmul2(b3, sc1);
                mma_m16n8k16_f32_f16(d0, d1, d2, d3,
                    *reinterpret_cast<uint32_t*>(&a0), *reinterpret_cast<uint32_t*>(&b0),
                    *reinterpret_cast<uint32_t*>(&a1), *reinterpret_cast<uint32_t*>(&b1),
                    xq.x, xq.y, d0, d1, d2, d3);
                mma_m16n8k16_f32_f16(d0, d1, d2, d3,
                    *reinterpret_cast<uint32_t*>(&a2), *reinterpret_cast<uint32_t*>(&b2),
                    *reinterpret_cast<uint32_t*>(&a3), *reinterpret_cast<uint32_t*>(&b3),
                    xq.z, xq.w, d0, d1, d2, d3);
            };
            step8(raw0.x, raw1.x, s0_lo, s1_lo, xq0);
            step8(raw0.y, raw1.y, s0_lo, s1_lo, xq1);
            step8(raw0.z, raw1.z, s0_hi, s1_hi, xq2);
            step8(raw0.w, raw1.w, s0_hi, s1_hi, xq3);
        }

        sm[warp][g][t * 2 + 0] = d0;
        sm[warp][g][t * 2 + 1] = d1;
        sm[warp][g + 8][t * 2 + 0] = d2;
        sm[warp][g + 8][t * 2 + 1] = d3;
        __syncthreads();

        int out_row = row_base + r_loc;
        if (b_loc < B_CONST && out_row < vocab_n) {
            float v = (sm[0][r_loc][b_loc] + sm[1][r_loc][b_loc] + sm[2][r_loc][b_loc] + sm[3][r_loc][b_loc]) * global_scale;
            if constexpr (WRITE_LOGITS) {
                out_logits[(size_t)b_loc * vocab_n + out_row] = v;
            }
            if (v > my_bv) { my_bv = v; my_bi = out_row; }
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
            if (sm_bv[r][b] > bv) { bv = sm_bv[r][b]; bi = sm_bi[r][b]; }
        }
        scratch_val[(size_t)b * LM_HEAD_BLOCKS + bid] = bv;
        scratch_idx[(size_t)b * LM_HEAD_BLOCKS + bid] = bi;
    }
    pdl_trigger();
}

// ============================================================================
// 11b-wide. Wide Batched NVFP4 LM Head Stage 1 (B = 9..32): reads 715MB LM Head ONCE!
// ============================================================================
template <int TILES_B, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
q38_lm_head_nvfp4_wide_kernel(
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float global_scale,
    const __half* __restrict__ x_h,   // [B, 5120]
    float* __restrict__ out_logits,   // optional [B, VOCAB_SIZE]
    float* __restrict__ scratch_val,  // [B, LM_HEAD_BLOCKS]
    int32_t* __restrict__ scratch_idx,// [B, LM_HEAD_BLOCKS]
    int vocab_n, int B) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int n_tiles = (vocab_n + 15) >> 4;
    int stride_tiles = gridDim.x;
    int r_loc = tid >> 3;
    int b_loc = tid & 7;

    pdl_wait();

    __shared__ float sm[4][16][8];
    __shared__ float sm_bv[16][8];
    __shared__ int32_t sm_bi[16][8];

    float my_bv[TILES_B];
    int32_t my_bi[TILES_B];
    #pragma unroll
    for (int tb = 0; tb < TILES_B; ++tb) { my_bv[tb] = -1e30f; my_bi[tb] = 0; }

    for (int tile = bid; tile < n_tiles; tile += stride_tiles) {
        int row_base = tile << 4;
        int r0 = row_base + g;
        int r1 = r0 + 8;
        bool v0 = (r0 < vocab_n);
        bool v1 = (r1 < vocab_n);

        const uint4* wr0 = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(w_data) + (size_t)(v0 ? r0 : 0) * (HIDDEN / 2));
        const uint4* wr1 = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(w_data) + (size_t)(v1 ? r1 : 0) * (HIDDEN / 2));
        const uint16_t* sr0 = reinterpret_cast<const uint16_t*>(
            w_scales + (size_t)(v0 ? r0 : 0) * (HIDDEN / 16));
        const uint16_t* sr1 = reinterpret_cast<const uint16_t*>(
            w_scales + (size_t)(v1 ? r1 : 0) * (HIDDEN / 16));

        float d0[TILES_B], d1[TILES_B], d2[TILES_B], d3[TILES_B];
        #pragma unroll
        for (int tb = 0; tb < TILES_B; ++tb) { d0[tb] = 0.0f; d1[tb] = 0.0f; d2[tb] = 0.0f; d3[tb] = 0.0f; }

        for (int base_c = warp * 4; base_c < (HIDDEN >> 5); base_c += 16) {
            int c = base_c + t;
            uint4 raw0 = v0 ? ld_stream_u4(wr0 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw1 = v1 ? ld_stream_u4(wr1 + c) : make_uint4(0u, 0u, 0u, 0u);
            __half2 hsc0 = v0 ? cvt_e4m3x2_to_half2(ld_scale_u16(sr0 + c)) : __float2half2_rn(0.0f);
            __half2 hsc1 = v1 ? cvt_e4m3x2_to_half2(ld_scale_u16(sr1 + c)) : __float2half2_rn(0.0f);
            __half2 s0_lo = __low2half2(hsc0), s0_hi = __high2half2(hsc0);
            __half2 s1_lo = __low2half2(hsc1), s1_hi = __high2half2(hsc1);

            auto step8 = [&](uint32_t w0, uint32_t w1, __half2 sc0, __half2 sc1, int k_sub) {
                __half2 a0, a1, a2, a3, b0, b1, b2, b3;
                cvt_e2m1x8_to_half2x4(w0, a0, a1, a2, a3);
                cvt_e2m1x8_to_half2x4(w1, b0, b1, b2, b3);
                a0 = __hmul2(a0, sc0); a1 = __hmul2(a1, sc0); a2 = __hmul2(a2, sc0); a3 = __hmul2(a3, sc0);
                b0 = __hmul2(b0, sc1); b1 = __hmul2(b1, sc1); b2 = __hmul2(b2, sc1); b3 = __hmul2(b3, sc1);
                uint32_t ua0 = *reinterpret_cast<uint32_t*>(&a0), ub0 = *reinterpret_cast<uint32_t*>(&b0);
                uint32_t ua1 = *reinterpret_cast<uint32_t*>(&a1), ub1 = *reinterpret_cast<uint32_t*>(&b1);
                uint32_t ua2 = *reinterpret_cast<uint32_t*>(&a2), ub2 = *reinterpret_cast<uint32_t*>(&b2);
                uint32_t ua3 = *reinterpret_cast<uint32_t*>(&a3), ub3 = *reinterpret_cast<uint32_t*>(&b3);
                #pragma unroll
                for (int tb = 0; tb < TILES_B; ++tb) {
                    int bg = tb * 8 + g;
                    uint4 xq = (bg < B) ? __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)bg * HIDDEN + k_sub)) : make_uint4(0u, 0u, 0u, 0u);
                    mma_m16n8k16_f32_f16(d0[tb], d1[tb], d2[tb], d3[tb], ua0, ub0, ua1, ub1, xq.x, xq.y, d0[tb], d1[tb], d2[tb], d3[tb]);
                    mma_m16n8k16_f32_f16(d0[tb], d1[tb], d2[tb], d3[tb], ua2, ub2, ua3, ub3, xq.z, xq.w, d0[tb], d1[tb], d2[tb], d3[tb]);
                }
            };
            int koff = c << 5;
            step8(raw0.x, raw1.x, s0_lo, s1_lo, koff + 0);
            step8(raw0.y, raw1.y, s0_lo, s1_lo, koff + 8);
            step8(raw0.z, raw1.z, s0_hi, s1_hi, koff + 16);
            step8(raw0.w, raw1.w, s0_hi, s1_hi, koff + 24);
        }

        int out_row = row_base + r_loc;
        #pragma unroll
        for (int tb = 0; tb < TILES_B; ++tb) {
            sm[warp][g][t * 2 + 0] = d0[tb];
            sm[warp][g][t * 2 + 1] = d1[tb];
            sm[warp][g + 8][t * 2 + 0] = d2[tb];
            sm[warp][g + 8][t * 2 + 1] = d3[tb];
            __syncthreads();
            int bg = tb * 8 + b_loc;
            if (bg < B && out_row < vocab_n) {
                float v = (sm[0][r_loc][b_loc] + sm[1][r_loc][b_loc] + sm[2][r_loc][b_loc] + sm[3][r_loc][b_loc]) * global_scale;
                if constexpr (WRITE_LOGITS) {
                    out_logits[(size_t)bg * vocab_n + out_row] = v;
                }
                if (v > my_bv[tb]) { my_bv[tb] = v; my_bi[tb] = out_row; }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int tb = 0; tb < TILES_B; ++tb) {
        sm_bv[r_loc][b_loc] = my_bv[tb];
        sm_bi[r_loc][b_loc] = my_bi[tb];
        __syncthreads();
        if (tid < 8) {
            int bg = tb * 8 + tid;
            if (bg < B) {
                float bv = sm_bv[0][tid];
                int32_t bi = sm_bi[0][tid];
                #pragma unroll
                for (int r = 1; r < 16; ++r) {
                    if (sm_bv[r][tid] > bv) { bv = sm_bv[r][tid]; bi = sm_bi[r][tid]; }
                }
                scratch_val[(size_t)bg * LM_HEAD_BLOCKS + bid] = bv;
                scratch_idx[(size_t)bg * LM_HEAD_BLOCKS + bid] = bi;
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// ============================================================================
// 11c. MTP Fusion Kernel: concat([zc_rmsnorm(embed, w_emb), zc_rmsnorm(hidden, w_hid)]) -> FP16 [B, 10240]
//      Grid: dim3(2, B) (blockIdx.x=0 -> embed -> out[0..5119], blockIdx.x=1 -> hidden -> out[5120..10239])
// ============================================================================
__global__ void __launch_bounds__(256)
q38_mtp_prep_fc_f16_kernel(
    const float* __restrict__ emb_f32,     // [B, 5120]
    const float* __restrict__ hid_f32,     // [B, 5120]
    const __nv_bfloat16* __restrict__ w_emb,
    const __nv_bfloat16* __restrict__ w_hid,
    __half* __restrict__ out_h) {          // [B, 10240]
    int half_id = blockIdx.x; // 0 = emb, 1 = hid
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    const float* xb = (half_id == 0 ? emb_f32 : hid_f32) + (size_t)b * HIDDEN;
    const __nv_bfloat16* w = (half_id == 0 ? w_emb : w_hid);
    __half* oh = out_h + (size_t)b * (2 * HIDDEN) + (size_t)half_id * HIDDEN;

    float sq = 0.0f;
    #pragma unroll
    for (int i = tid; i < HIDDEN / 4; i += 256) {
        float4 v = *reinterpret_cast<const float4*>(xb + i * 4);
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    sq = warp_sum(sq);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) inv_rms = rsqrtf(tot * (1.0f / (float)HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    float ir = inv_rms;

    #pragma unroll
    for (int i = tid; i < HIDDEN / 4; i += 256) {
        int c = i * 4;
        float4 v = *reinterpret_cast<const float4*>(xb + c);
        float y0 = v.x * ir * (1.0f + __bfloat162float(w[c + 0]));
        float y1 = v.y * ir * (1.0f + __bfloat162float(w[c + 1]));
        float y2 = v.z * ir * (1.0f + __bfloat162float(w[c + 2]));
        float y3 = v.w * ir * (1.0f + __bfloat162float(w[c + 3]));
        *reinterpret_cast<__half2*>(oh + c) = __floats2half2_rn(y0, y1);
        *reinterpret_cast<__half2*>(oh + c + 2) = __floats2half2_rn(y2, y3);
    }
}

__global__ void __launch_bounds__(1024)
q38_lm_head_stage2_sample_kernel(
    const float* __restrict__ scratch_val,
    const int32_t* __restrict__ scratch_idx,
    const float* __restrict__ out_logits,
    int32_t* __restrict__ out_tokens,
    const SampleConfig* __restrict__ sample_cfg,
    const int32_t* __restrict__ d_pos,
    int vocab_n) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..1023
    int lane = tid & 31;
    int warp = tid >> 5;

    // One entry per lm_head block. LM_HEAD_BLOCKS may exceed blockDim.x, so fold the tail in with
    // the same max-with-lowest-index rule used by the warp/shared reduction below; that rule is
    // associative and commutative, so the argmax is identical to a single linear scan.
    float v = scratch_val[(size_t)b * LM_HEAD_BLOCKS + tid];
    int32_t idx = scratch_idx[(size_t)b * LM_HEAD_BLOCKS + tid];
    for (int i = tid + blockDim.x; i < LM_HEAD_BLOCKS; i += blockDim.x) {
        float nv = scratch_val[(size_t)b * LM_HEAD_BLOCKS + i];
        int32_t ni = scratch_idx[(size_t)b * LM_HEAD_BLOCKS + i];
        if (nv > v || (nv == v && ni < idx)) { v = nv; idx = ni; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, v, off);
        int32_t oi = __shfl_xor_sync(0xffffffff, idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float sm_v[32];
    __shared__ int32_t sm_i[32];
    if (lane == 0) { sm_v[warp] = v; sm_i[warp] = idx; }
    __syncthreads();
    __shared__ float s_max;
    __shared__ int32_t s_argmax;
    if (warp == 0) {
        float bv = sm_v[lane];
        int32_t bi = sm_i[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_max = bv; s_argmax = bi; }
    }
    __syncthreads();

    float inv_temp = (sample_cfg != nullptr) ? sample_cfg->inv_temp : 0.0f;
    if (inv_temp <= 0.0f || out_logits == nullptr) {
        if (tid == 0) out_tokens[b] = s_argmax;
        return;
    }

    // Fast 2-pass 256-bin histogram Top-P / Top-K + Gumbel-max sampling (~8x faster than 16-pass binary search!)
    const float* lg = out_logits + (size_t)b * vocab_n;
    float max_l = s_max;
    float top_p = sample_cfg->top_p;
    int top_k = sample_cfg->top_k;
    int pos = (d_pos != nullptr) ? *d_pos : 0;

    constexpr float HIST_RANGE = 20.0f;
    constexpr float HIST_SCALE = 256.0f / HIST_RANGE;
    __shared__ unsigned long long hist_sum[256];
    __shared__ uint32_t hist_cnt[256];
    __shared__ float s_tau;

    if ((top_p > 0.0f && top_p < 0.9999f) || top_k > 0) {
        if (tid < 256) {
            hist_sum[tid] = 0ULL;
            hist_cnt[tid] = 0u;
        }
        __syncthreads();
        for (int i = tid; i < vocab_n; i += 1024) {
            float d = (max_l - lg[i]) * inv_temp;
            if (d < HIST_RANGE) {
                int bin = (int)(d * HIST_SCALE);
                if (bin < 0) bin = 0;
                else if (bin > 255) bin = 255;
                unsigned long long fp = (unsigned long long)(__expf(-d) * 16777216.0f + 0.5f);
                atomicAdd(&hist_sum[bin], fp);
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
                bool hit_p = (top_p > 0.0f && top_p < 0.9999f && cum_z >= target_z);
                bool hit_k = (top_k > 0 && cum_c >= (uint32_t)top_k);
                if (hit_p || hit_k) { cut_bin = k; break; }
            }
            s_tau = max_l - ((float)(cut_bin + 1) / HIST_SCALE) / inv_temp;
        }
        __syncthreads();
    } else {
        if (tid == 0) s_tau = max_l - HIST_RANGE / inv_temp;
        __syncthreads();
    }

    float tau = s_tau;
    float best_s = -1e30f;
    int32_t best_t = s_argmax;
    uint64_t base_seed = sample_cfg->seed ^ ((uint64_t)(uint32_t)(pos + b) * 0x9e3779b97f4a7c15ULL);
    for (int i = tid; i < vocab_n; i += 1024) {
        float lv = lg[i];
        if (lv >= tau) {
            uint64_t h = base_seed ^ ((uint64_t)(uint32_t)i * 0xbf58476d1ce4e5b9ULL);
            h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
            h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
            h ^= (h >> 31);
            float u = fmaxf((float)((h >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f), 1e-7f);
            float gumbel = -logf(-logf(u));
            float sc = (lv - max_l) * inv_temp + gumbel;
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

__global__ void q38_fill_scalar_f32_kernel(float* dst, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void q38_bf16_to_f32_kernel(const __nv_bfloat16* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void q38_add_pos_kernel(int32_t* d_pos, int32_t delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_pos += delta;
}

__global__ void q38_set_pos_kernel(int32_t* d_pos, int32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_pos = val;
}

// Device-side MTP draft token chaining (zero host syncs across all k draft steps!)
__global__ void q38_mtp_chain_token_kernel(
    const int32_t* __restrict__ d_out_tokens,
    int32_t* __restrict__ d_tokens,
    int32_t* __restrict__ d_draft_buf,
    int step_idx) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int32_t tok = d_out_tokens[0];
        d_draft_buf[step_idx] = tok;
        d_tokens[0] = tok;
    }
}

// Fused Multi-Layer GDN Rollback (supports Wide Copy-Decode B up to 32 via hist_stride_b!)
// Stage 1: restores conv_state from snap_conv and replays keep_count steps of Conv1d+SiLU in-place on hist_qkv
__global__ void __launch_bounds__(256)
q38_gdn_replay_conv1d_all48_kernel(
    float* __restrict__ hist_qkv,               // [48, hist_stride_b, 10240]
    const float* const* __restrict__ conv_w_ptrs, // [48] -> [10240, 4]
    const float* __restrict__ snap_conv_base,   // [48, conv_stride_f32]
    float* __restrict__ conv_base,              // [48, conv_stride_f32]
    size_t conv_stride_f32,
    int keep_count,
    int hist_stride_b) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int gi = blockIdx.y; // 0..47
    if (c >= GDN_CONV_DIM) return;

    const float* snap_st = snap_conv_base + (size_t)gi * conv_stride_f32 + (size_t)c * 3;
    float* dst_st = conv_base + (size_t)gi * conv_stride_f32 + (size_t)c * 3;
    float h0 = snap_st[0], h1 = snap_st[1], h2 = snap_st[2];

    if (keep_count > 0) {
        float4 w = *reinterpret_cast<const float4*>(conv_w_ptrs[gi] + (size_t)c * 4);
        float* qkv = hist_qkv + (size_t)gi * hist_stride_b * GDN_CONV_DIM;
        for (int b = 0; b < keep_count; ++b) {
            float x = qkv[(size_t)b * GDN_CONV_DIM + c];
            float acc = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x;
            h0 = h1;
            h1 = h2;
            h2 = x;
            qkv[(size_t)b * GDN_CONV_DIM + c] = silu_f32(acc);
        }
    }
    dst_st[0] = h0;
    dst_st[1] = h1;
    dst_st[2] = h2;
}

// Stage 2: 4-Warp K-Split GDN Replay across ALL 48 layers (32 floats/thread -> 4x higher occupancy!)
__global__ void __launch_bounds__(128)
q38_gdn_replay_rec_all48_kernel(
    const float* __restrict__ hist_qkv,           // [48, hist_stride_b, 10240] (already conv1d+silu'd!)
    const float* __restrict__ hist_a,             // [48, hist_stride_b, 48]
    const float* __restrict__ hist_b,             // [48, hist_stride_b, 48]
    const float* const* __restrict__ a_log_ptrs,  // [48]
    const float* const* __restrict__ dt_bias_ptrs,// [48]
    const float* __restrict__ snap_rec_base,      // [48, rec_stride_f32]
    float* __restrict__ rec_base,                 // [48, rec_stride_f32]
    size_t rec_stride_f32,
    int keep_count,
    int hist_stride_b) {
    int hv = blockIdx.x >> 2;
    int sub = blockIdx.x & 3;
    int gi = blockIdx.y; // 0..47
    int hk = hv / GDN_V_PER_K;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int vd = sub * 32 + lane;
    int k0 = warp * 32;

    const float* S_snap = snap_rec_base + (size_t)gi * rec_stride_f32 + (size_t)hv * (GDN_HEAD_DIM * GDN_HEAD_DIM) + (size_t)k0 * GDN_HEAD_DIM + vd;
    float* S_dst = rec_base + (size_t)gi * rec_stride_f32 + (size_t)hv * (GDN_HEAD_DIM * GDN_HEAD_DIM) + (size_t)k0 * GDN_HEAD_DIM + vd;
    float s_col[32];
    #pragma unroll 8
    for (int i = 0; i < 32; ++i) s_col[i] = S_snap[i * GDN_HEAD_DIM];

    if (keep_count > 0) {
        const float neg_exp_a = -expf(__ldg(a_log_ptrs[gi] + hv));
        const float dt_b = __ldg(dt_bias_ptrs[gi] + hv);
        const float* qkv = hist_qkv + (size_t)gi * hist_stride_b * GDN_CONV_DIM;
        const float* a_proj = hist_a + (size_t)gi * hist_stride_b * GDN_NUM_V_HEADS;
        const float* b_proj = hist_b + (size_t)gi * hist_stride_b * GDN_NUM_V_HEADS;

        __shared__ float sm_k[GDN_HEAD_DIM];
        __shared__ float sm_red_k[4];
        __shared__ float sm_kv[4][32];

        for (int t = 0; t < keep_count; ++t) {
            const float* row = qkv + (size_t)t * GDN_CONV_DIM;
            float kv = __ldg(row + GDN_KEY_DIM + hk * GDN_HEAD_DIM + tid);
            float ksq = warp_sum(kv * kv);
            if (lane == 0) sm_red_k[warp] = ksq;
            __syncthreads();
            float inv_k = rsqrtf(sm_red_k[0] + sm_red_k[1] + sm_red_k[2] + sm_red_k[3] + 1e-6f);
            sm_k[tid] = kv * inv_k;
            __syncthreads();

            float g = neg_exp_a * softplus_f32(__ldg(a_proj + (size_t)t * GDN_NUM_V_HEADS + hv) + dt_b);
            float decay = __expf(g);
            float beta = sigmoid_f32(__ldg(b_proj + (size_t)t * GDN_NUM_V_HEADS + hv));
            float vt = __ldg(row + 2 * GDN_KEY_DIM + hv * GDN_HEAD_DIM + vd);

            float kv_part = 0.0f;
            #pragma unroll 8
            for (int i = 0; i < 32; ++i) {
                float sv = s_col[i] * decay;
                s_col[i] = sv;
                kv_part = fmaf(sv, sm_k[k0 + i], kv_part);
            }
            sm_kv[warp][lane] = kv_part;
            __syncthreads();
            float kv_mem = sm_kv[0][lane] + sm_kv[1][lane] + sm_kv[2][lane] + sm_kv[3][lane];
            float delta = (vt - kv_mem) * beta;
            #pragma unroll 8
            for (int i = 0; i < 32; ++i) {
                s_col[i] = fmaf(sm_k[k0 + i], delta, s_col[i]);
            }
            __syncthreads();
        }
    }

    #pragma unroll 8
    for (int i = 0; i < 32; ++i) S_dst[i * GDN_HEAD_DIM] = s_col[i];
}

// Row-loop mapping of the tiny bf16 GEMV: one warp per row, up to TINY_GEMV_ROWLOOP_TOKENS tokens
// per warp so one weight fetch serves them all (8x less weight traffic than per-token warps).
// Used when the token-split mapping below would oversubscribe the device -- see the launcher.
__global__ void __launch_bounds__(128)
q38_bf16_linear_row_kernel(
    const __nv_bfloat16* __restrict__ w,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K, int B) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int b0 = blockIdx.y * TINY_GEMV_ROWLOOP_TOKENS;
    if (row >= N || b0 >= B) return;
    int n_tok = min(TINY_GEMV_ROWLOOP_TOKENS, B - b0);
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    float acc[TINY_GEMV_ROWLOOP_TOKENS] = {0, 0, 0, 0, 0, 0, 0, 0};
    int k_vec = K >> 3;
    for (int blk = lane; blk < k_vec; blk += 32) {
        uint4 w8 = __ldg(wr + blk);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
        float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
        int koff = blk << 3;
        #pragma unroll
        for (int t = 0; t < TINY_GEMV_ROWLOOP_TOKENS; ++t) {
            if (t >= n_tok) break;
            uint4 x8 = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)(b0 + t) * K + koff));
            const __half2* xb = reinterpret_cast<const __half2*>(&x8);
            float2 x0 = __half22float2(xb[0]), x1 = __half22float2(xb[1]);
            float2 x2 = __half22float2(xb[2]), x3 = __half22float2(xb[3]);
            acc[t] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                     fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[t]))))))));
        }
    }
    #pragma unroll
    for (int t = 0; t < TINY_GEMV_ROWLOOP_TOKENS; ++t) {
        if (t >= n_tok) break;
        float v = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)(b0 + t) * N + row] = v;
    }
}

// Vectorized Tiled BF16 GEMM on FP16 input (used for in_proj_a, in_proj_b [48, 5120])
//
// 48 rows x 32 tokens is M,N-small / K-large, so threadblocks -- not bandwidth -- were the limit:
// the previous mapping (one warp per row, 8-token inner loop, grid (N/4, B/8)) exposed only 192
// warps, so each GEMV ran at ~30 us for 0.5 MB of weights. CUTLASS's guidance for exactly this
// shape (Efficient GEMM in CUDA: "if both M and N are small while K is large ... fail to make full
// use of all multiprocessors") is to partition the reduction across more warps; partitioning the
// token axis keeps the per-dot reduction order untouched, so this mapping is bit-identical.
// One warp per (row, token): grid (N, ceil(B/4)) -> 1536 warps, and the 4 warps of a block share
// one weight row (L1). Lane-strided k and warp_sum are unchanged.
__global__ void __launch_bounds__(128)
q38_bf16_linear_h_kernel(
    const __nv_bfloat16* __restrict__ w,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K, int B) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x;
    int tok = blockIdx.y * 4 + warp;
    if (row >= N || tok >= B) return;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    const uint4* xr = reinterpret_cast<const uint4*>(x_h + (size_t)tok * K);
    float acc = 0.f;
    int k_vec = K >> 3;
    for (int blk = lane; blk < k_vec; blk += 32) {
        uint4 w8 = __ldg(wr + blk);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
        float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
        uint4 x8 = __ldg(xr + blk);
        const __half2* xb = reinterpret_cast<const __half2*>(&x8);
        float2 x0 = __half22float2(xb[0]), x1 = __half22float2(xb[1]);
        float2 x2 = __half22float2(xb[2]), x3 = __half22float2(xb[3]);
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
              fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc))))))));
    }
    float v = warp_sum(acc);
    if (lane == 0) y[(size_t)tok * N + row] = v;
}

__global__ void q38_mtp_prep_step_kernel(
    const int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_mtp_pos,
    const int32_t* __restrict__ d_tokens,
    int32_t* __restrict__ d_anchor) {
    *d_mtp_pos = (*d_pos) - 1;
    *d_anchor = d_tokens[0];
}

__global__ void q38_mtp_assemble_verify_kernel(
    const int32_t* __restrict__ d_anchor,
    const int32_t* __restrict__ d_drafts,
    int32_t* __restrict__ d_tokens,
    int32_t k) {
    int tid = threadIdx.x;
    if (tid == 0) d_tokens[0] = *d_anchor;
    if (tid < k) d_tokens[1 + tid] = d_drafts[tid];
}

} // namespace
} // namespace llm5090

// ============================================================================
// Extern "C" ABI Exports for Zig (qwen38_engine.zig / qwen38_weights.zig)
// ============================================================================
extern "C" {

void qwen38_bf16_linear_h(
    const void* w, const void* x_h, float* y, int32_t N, int32_t K, int32_t B, void* stream) {
    // One warp per (row, token) needs ~N*B warps. When that is far above what the device can hold,
    // the token split only buys redundant weight reads, so fall back to the row-loop mapping (which
    // fetches each weight once per 8-token group). Both mappings are bit-identical.
    // LE5090_TINY_GEMV=row|split forces one mapping for measurement.
    static const int forced = [] {
        const char* e = getenv("LE5090_TINY_GEMV");
        if (!e) return -1;
        if (e[0] == 'r') return 0;
        if (e[0] == 's') return 1;
        return -1;
    }();
    bool split = (forced >= 0)
                     ? (forced == 1)
                     : ((long long)N * B <= 2LL * llm5090::device_limits().resident_warps());
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (split) {
        dim3 grid(N, (B + 3) / 4);   // one warp per (row, token)
        llm5090::q38_bf16_linear_h_kernel<<<grid, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(w), static_cast<const __half*>(x_h), y, N, K, B);
    } else {
        dim3 grid((N + 3) / 4, (B + llm5090::TINY_GEMV_ROWLOOP_TOKENS - 1) / llm5090::TINY_GEMV_ROWLOOP_TOKENS);
        llm5090::q38_bf16_linear_row_kernel<<<grid, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(w), static_cast<const __half*>(x_h), y, N, K, B);
    }
}

void qwen38_mtp_prep_step(
    const int32_t* d_pos, int32_t* d_mtp_pos, const int32_t* d_tokens, int32_t* d_anchor, void* stream) {
    llm5090::q38_mtp_prep_step_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(d_pos, d_mtp_pos, d_tokens, d_anchor);
}

void qwen38_mtp_assemble_verify(
    const int32_t* d_anchor, const int32_t* d_drafts, int32_t* d_tokens, int32_t k, void* stream) {
    llm5090::q38_mtp_assemble_verify_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(d_anchor, d_drafts, d_tokens, k);
}

void qwen38_fill_f32(float* dst, float val, int32_t n) {
    llm5090::q38_fill_scalar_f32_kernel<<<(n + 255) / 256, 256>>>(dst, val, n);
}

void qwen38_bf16_to_f32(const void* src, float* dst, int32_t n) {
    llm5090::q38_bf16_to_f32_kernel<<<(n + 255) / 256, 256>>>(
        static_cast<const __nv_bfloat16*>(src), dst, n);
}

void qwen38_add_pos(int32_t* d_pos, int32_t delta, void* stream) {
    llm5090::q38_add_pos_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(d_pos, delta);
}

void qwen38_set_pos(int32_t* d_pos, int32_t val, void* stream) {
    llm5090::q38_set_pos_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(d_pos, val);
}

void qwen38_mtp_chain_token(
    const int32_t* d_out_tokens, int32_t* d_tokens, int32_t* d_draft_buf, int32_t step_idx, void* stream) {
    llm5090::q38_mtp_chain_token_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        d_out_tokens, d_tokens, d_draft_buf, step_idx);
}

void qwen38_gdn_replay_all48(
    float* hist_qkv, const float* hist_a, const float* hist_b,
    const float* const* conv_w_ptrs, const float* const* a_log_ptrs, const float* const* dt_bias_ptrs,
    const void* snap_conv_base, void* conv_base, size_t conv_stride_bytes,
    const void* snap_rec_base, void* rec_base, size_t rec_stride_bytes,
    int32_t keep_count, int32_t hist_stride_b, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    dim3 g_conv((llm5090::GDN_CONV_DIM + 255) / 256, llm5090::NUM_GDN_LAYERS);
    llm5090::q38_gdn_replay_conv1d_all48_kernel<<<g_conv, 256, 0, s>>>(
        hist_qkv, conv_w_ptrs,
        static_cast<const float*>(snap_conv_base), static_cast<float*>(conv_base),
        conv_stride_bytes / sizeof(float), keep_count, hist_stride_b);
    dim3 g_rec(llm5090::GDN_NUM_V_HEADS * 4, llm5090::NUM_GDN_LAYERS);
    llm5090::q38_gdn_replay_rec_all48_kernel<<<g_rec, 128, 0, s>>>(
        hist_qkv, hist_a, hist_b, a_log_ptrs, dt_bias_ptrs,
        static_cast<const float*>(snap_rec_base), static_cast<float*>(rec_base),
        rec_stride_bytes / sizeof(float), keep_count, hist_stride_b);
}

void qwen38_embed_lookup(
    const void* embed, const int32_t* tokens, float* out, int32_t B, void* stream) {
    dim3 grid((llm5090::HIDDEN + 255) / 256, B);
    llm5090::q38_embed_lookup_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(embed), tokens, out, B);
}

void qwen38_rmsnorm_f16(
    const float* x, const void* w, void* out_h, int32_t B, void* stream) {
    llm5090::q38_rmsnorm_zc_kernel<true, false><<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<const __nv_bfloat16*>(w), static_cast<__half*>(out_h), nullptr);
}

void qwen38_rmsnorm_f32_f16(
    const float* x, const void* w, void* out_h, float* out_f, int32_t B, void* stream) {
    llm5090::q38_rmsnorm_zc_kernel<true, true><<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<const __nv_bfloat16*>(w), static_cast<__half*>(out_h), out_f);
}

void qwen38_gdn_conv1d_silu(
    float* qkv, const float* conv_w, float* conv_state, int32_t B, void* stream) {
    int blocks = (llm5090::GDN_CONV_DIM + 255) / 256;
    llm5090::q38_gdn_conv1d_silu_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv, conv_w, conv_state, B);
}

void qwen38_gdn_recurrent(
    const float* qkv, const float* a_proj, const float* b_proj,
    const float* a_log, const float* dt_bias, float* state, float* out,
    int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B > 8) {
        // B > 8 is prefill-only (scratch buffers never reused for rollback): hoist Q/K norm & decay/beta!
        dim3 g_prep(llm5090::GDN_NUM_K_HEADS + 1, B);
        llm5090::q38_gdn_prefill_prep_kernel<<<g_prep, 128, 0, s>>>(
            const_cast<float*>(qkv), const_cast<float*>(a_proj), const_cast<float*>(b_proj), a_log, dt_bias);
        llm5090::q38_gdn_recurrent_prefill_384cta_kernel<<<llm5090::GDN_NUM_V_HEADS * 8, 128, 0, s>>>(
            qkv, a_proj, b_proj, state, out, B);
    } else {
        llm5090::q38_gdn_recurrent_192cta_kernel<<<llm5090::GDN_NUM_V_HEADS * 4, 128, 0, s>>>(
            qkv, a_proj, b_proj, a_log, dt_bias, state, out, B);
    }
}

void qwen38_mtp_prep_fc_f16(
    const float* emb_f32, const float* hid_f32,
    const void* w_emb, const void* w_hid, void* out_h,
    int32_t B, void* stream) {
    dim3 grid(2, B);
    llm5090::q38_mtp_prep_fc_f16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        emb_f32, hid_f32,
        static_cast<const __nv_bfloat16*>(w_emb),
        static_cast<const __nv_bfloat16*>(w_hid),
        static_cast<__half*>(out_h));
}

void qwen38_gdn_norm_gate_f16(
    const float* o, const float* z, const float* norm_w, void* out_h, int32_t B, void* stream) {
    dim3 grid(llm5090::GDN_NUM_V_HEADS, B);
    llm5090::q38_gdn_norm_gate_f16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        o, z, norm_w, static_cast<__half*>(out_h));
}

void qwen38_full_attn_prep_store(
    const float* qg, const float* k_in, const float* v_in,
    const void* q_norm_w, const void* k_norm_w,
    float* q_out, void* k_cache, void* v_cache,
    void* k_scale, void* v_scale, int32_t kv_fmt, int32_t kv_cap,
    int32_t B, const int32_t* d_pos, const int32_t* d_pos3, const int32_t* d_rope_delta, void* stream) {
    dim3 grid(llm5090::NUM_HEADS + llm5090::NUM_KV_HEADS, B);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (kv_fmt == 1) {
        llm5090::q38_full_attn_prep_store_kernel<1><<<grid, 256, 0, s>>>(
            qg, k_in, v_in, static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
            q_out, k_cache, v_cache, static_cast<__half*>(k_scale), static_cast<__half*>(v_scale), kv_cap, d_pos, d_pos3, d_rope_delta);
    } else if (kv_fmt == 2) {
        llm5090::q38_full_attn_prep_store_kernel<2><<<grid, 256, 0, s>>>(
            qg, k_in, v_in, static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
            q_out, k_cache, v_cache, static_cast<__half*>(k_scale), static_cast<__half*>(v_scale), kv_cap, d_pos, d_pos3, d_rope_delta);
    } else {
        llm5090::q38_full_attn_prep_store_kernel<0><<<grid, 256, 0, s>>>(
            qg, k_in, v_in, static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
            q_out, k_cache, v_cache, static_cast<__half*>(k_scale), static_cast<__half*>(v_scale), kv_cap, d_pos, d_pos3, d_rope_delta);
    }
}

void qwen38_full_attn_decode(
    const float* q_in, const float* qg,
    const void* k_cache, const void* v_cache,
    const void* k_scale, const void* v_scale,
    int32_t kv_fmt, float* split_buf, void* out_h,
    int32_t B, const int32_t* d_pos, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B >= 9 && B <= 32) {
        // Wide copy path: TC flash-decoding stage 1 (partials per KV split),
        // same split-buffer layout as the scalar stage 1 -> stage 2 unchanged.
        dim3 g1tc(llm5090::NUM_HEADS, (B + 15) / 16, llm5090::KV_SPLIT_K);
        if (kv_fmt == 1) {
            llm5090::q38_full_attn_decode_tc_kernel<1><<<g1tc, 128, 0, s>>>(
                q_in, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale), split_buf, B, d_pos);
        } else if (kv_fmt == 2) {
            llm5090::q38_full_attn_decode_tc_kernel<2><<<g1tc, 128, 0, s>>>(
                q_in, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale), split_buf, B, d_pos);
        } else {
            llm5090::q38_full_attn_decode_tc_kernel<0><<<g1tc, 128, 0, s>>>(
                q_in, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale), split_buf, B, d_pos);
        }
        dim3 g2tc(llm5090::NUM_HEADS, B);
        llm5090::q38_full_attn_decode_stage2_kernel<<<g2tc, 256, 0, s>>>(
            split_buf, qg, static_cast<__half*>(out_h));
        return;
    }
    dim3 g1(llm5090::NUM_KV_HEADS * llm5090::KV_SPLIT_K, B);
    if (kv_fmt == 1) {
        llm5090::q38_full_attn_decode_stage1_kernel<1><<<g1, 192, 0, s>>>(
            q_in, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale), split_buf, d_pos);
    } else if (kv_fmt == 2) {
        llm5090::q38_full_attn_decode_stage1_kernel<2><<<g1, 192, 0, s>>>(
            q_in, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale), split_buf, d_pos);
    } else {
        llm5090::q38_full_attn_decode_stage1_kernel<0><<<g1, 192, 0, s>>>(
            q_in, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale), split_buf, d_pos);
    }
    dim3 g2(llm5090::NUM_HEADS, B);
    llm5090::q38_full_attn_decode_stage2_kernel<<<g2, 256, 0, s>>>(
        split_buf, qg, static_cast<__half*>(out_h));
}

void qwen38_full_attn_prefill(
    const float* q_in, const float* qg,
    const void* k_cache, const void* v_cache,
    const void* k_scale, const void* v_scale,
    int32_t kv_fmt, void* out_h,
    int32_t B, const int32_t* d_pos, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B >= 32) {
        // TC flash-attention path: ~2.2-2.5x faster attention than the scalar
        // tiled kernel (measured 19.3K prefill 8.0s -> 4.6s end-to-end, 1.74x)
        dim3 grid_tc(llm5090::NUM_HEADS, (B + llm5090::PREFILL_TQ - 1) / llm5090::PREFILL_TQ);
        if (kv_fmt == 1) {
            llm5090::q38_full_attn_prefill_tc_kernel<1><<<grid_tc, 128, 0, s>>>(
                q_in, qg, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale),
                static_cast<__half*>(out_h), d_pos, B);
        } else if (kv_fmt == 2) {
            llm5090::q38_full_attn_prefill_tc_kernel<2><<<grid_tc, 128, 0, s>>>(
                q_in, qg, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale),
                static_cast<__half*>(out_h), d_pos, B);
        } else {
            llm5090::q38_full_attn_prefill_tc_kernel<0><<<grid_tc, 128, 0, s>>>(
                q_in, qg, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale),
                static_cast<__half*>(out_h), d_pos, B);
        }
        return;
    }
    dim3 grid(llm5090::NUM_KV_HEADS * 2, (B + 7) / 8);
    if (kv_fmt == 1) {
        llm5090::q38_full_attn_prefill_tiled_kernel<1><<<grid, 256, 0, s>>>(
            q_in, qg, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale),
            static_cast<__half*>(out_h), d_pos, B);
    } else if (kv_fmt == 2) {
        llm5090::q38_full_attn_prefill_tiled_kernel<2><<<grid, 256, 0, s>>>(
            q_in, qg, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale),
            static_cast<__half*>(out_h), d_pos, B);
    } else {
        llm5090::q38_full_attn_prefill_tiled_kernel<0><<<grid, 256, 0, s>>>(
            q_in, qg, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale),
            static_cast<__half*>(out_h), d_pos, B);
    }
}

void qwen38_swiglu_f16(
    const float* gate, const float* up, void* out_h, int32_t B, void* stream) {
    size_t n = (size_t)B * llm5090::INTERMEDIATE;
    int blocks = (int)(((n + 3) / 4 + 255) / 256);
    llm5090::q38_swiglu_f16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gate, up, static_cast<__half*>(out_h), n);
}

void qwen38_res_add_ablate(
    float* x, const float* y,
    const float* abl_r, const float* abl_d, const float* abl_p,
    float* dump_last, int32_t B, void* stream) {
    llm5090::q38_res_add_ablate_kernel<<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, y, abl_r, abl_d, abl_p, dump_last, B);
}

void qwen38_res_add_ablate_rmsnorm_f16(
    float* x, const float* y, const void* next_norm_w, void* out_h,
    const float* abl_r, const float* abl_d, const float* abl_p,
    int32_t B, void* stream) {
    llm5090::launch_pdl(
        llm5090::q38_res_add_ablate_rmsnorm_f16_kernel,
        dim3(B), 256, static_cast<cudaStream_t>(stream),
        x, y, static_cast<const __nv_bfloat16*>(next_norm_w), static_cast<__half*>(out_h),
        abl_r, abl_d, abl_p);
}

void qwen38_lm_head_sample(
    const llm5090::LinearWeight* unembed,
    const void* x_h,
    int32_t* out_tokens,
    float* out_logits,
    float* scratch_val,
    int32_t* scratch_idx,
    const llm5090::SampleConfig* sample_cfg,
    const int32_t* d_pos,
    int32_t B,
    void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    dim3 g1(llm5090::LM_HEAD_BLOCKS, B);
    if (unembed->kind == llm5090::WeightKind::NVFP4) {
        if (B >= 2 && B <= 8) {
            const uint8_t* wd = static_cast<const uint8_t*>(unembed->data);
            const __half* xh = static_cast<const __half*>(x_h);
            if (out_logits == nullptr) {
                switch (B) {
                    case 2: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<2, false>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, (float*)nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    case 3: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<3, false>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, (float*)nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    case 4: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<4, false>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, (float*)nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    case 5: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<5, false>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, (float*)nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    case 6: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<6, false>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, (float*)nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    case 7: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<7, false>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, (float*)nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    case 8: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<8, false>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, (float*)nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    default: break;
                }
            } else {
                switch (B) {
                    case 2: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<2, true>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    case 3: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<3, true>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    case 4: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<4, true>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    case 5: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<5, true>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    case 6: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<6, true>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    case 7: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<7, true>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    case 8: llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_batched_kernel<8, true>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    default: break;
                }
            }
        } else if (B > 8 && B <= 32) {
            const uint8_t* wd = static_cast<const uint8_t*>(unembed->data);
            const __half* xh = static_cast<const __half*>(x_h);
            if (out_logits == nullptr) {
                if (B <= llm5090::TC_WIDE_TILES2_MAX_B) {
                    llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_wide_kernel<2, false>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, (float*)nullptr, scratch_val, scratch_idx, unembed->rows, B);
                } else {
                    llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_wide_kernel<4, false>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, (float*)nullptr, scratch_val, scratch_idx, unembed->rows, B);
                }
            } else {
                if (B <= llm5090::TC_WIDE_TILES2_MAX_B) {
                    llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_wide_kernel<2, true>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows, B);
                } else {
                    llm5090::launch_pdl(llm5090::q38_lm_head_nvfp4_wide_kernel<4, true>, dim3(llm5090::LM_HEAD_BLOCKS), 128, s, wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows, B);
                }
            }
        } else {
            llm5090::launch_pdl(
                llm5090::q38_lm_head_stage1_kernel<2>, g1, 256, s,
                unembed->data, unembed->scales, (const float*)nullptr, unembed->global_scale,
                static_cast<const __half*>(x_h), out_logits, scratch_val, scratch_idx, sample_cfg, unembed->rows, B);
        }
    } else if (unembed->kind == llm5090::WeightKind::FP8) {
        llm5090::q38_lm_head_stage1_kernel<1><<<g1, 256, 0, s>>>(
            unembed->data, nullptr, unembed->row_scales, 1.0f,
            static_cast<const __half*>(x_h), out_logits, scratch_val, scratch_idx, sample_cfg, unembed->rows, B);
    } else {
        llm5090::q38_lm_head_stage1_kernel<0><<<g1, 256, 0, s>>>(
            unembed->data, nullptr, nullptr, 1.0f,
            static_cast<const __half*>(x_h), out_logits, scratch_val, scratch_idx, sample_cfg, unembed->rows, B);
    }
    llm5090::q38_lm_head_stage2_sample_kernel<<<B, 1024, 0, s>>>(
        scratch_val, scratch_idx, out_logits, out_tokens, sample_cfg, d_pos, unembed->rows);
}

} // extern "C"

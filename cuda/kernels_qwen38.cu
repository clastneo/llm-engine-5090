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
// 4. High-Occupancy 192-CTA Gated DeltaNet Recurrent Kernel (B >= 1: Decode + Verify + Prefill!)
//    4 CTAs per head x 32 threads (1 warp, ZERO __syncthreads()!) -> 192 CTAs saturating all 170 SMs!
// ============================================================================
__global__ void __launch_bounds__(32)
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
    int lane = threadIdx.x;            // 0..31
    int vd = sub * 32 + lane;

    float* S_base = state + (size_t)hv * (GDN_HEAD_DIM * GDN_HEAD_DIM) + vd;
    float s_col[GDN_HEAD_DIM];
    #pragma unroll 8
    for (int k = 0; k < GDN_HEAD_DIM; ++k) {
        s_col[k] = S_base[k * GDN_HEAD_DIM];
    }

    const float neg_exp_a = -expf(__ldg(a_log + hv));
    const float dt_b = __ldg(dt_bias + hv);

    __shared__ float sm_q[GDN_HEAD_DIM];
    __shared__ float sm_k[GDN_HEAD_DIM];

    for (int t = 0; t < B; ++t) {
        const float* row = qkv + (size_t)t * GDN_CONV_DIM;
        const float* qp = row + hk * GDN_HEAD_DIM;
        const float* kp = row + GDN_KEY_DIM + hk * GDN_HEAD_DIM;
        float q4[4], k4[4];
        float qsq = 0.0f, ksq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = i * 32 + lane;
            q4[i] = __ldg(qp + d);
            k4[i] = __ldg(kp + d);
            qsq = fmaf(q4[i], q4[i], qsq);
            ksq = fmaf(k4[i], k4[i], ksq);
        }
        float inv_q = rsqrtf(warp_sum(qsq) + 1e-6f) * GDN_INV_SQRT_K;
        float inv_k = rsqrtf(warp_sum(ksq) + 1e-6f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = i * 32 + lane;
            sm_q[d] = q4[i] * inv_q;
            sm_k[d] = k4[i] * inv_k;
        }
        __syncwarp();

        float g = neg_exp_a * softplus_f32(__ldg(a_proj + (size_t)t * GDN_NUM_V_HEADS + hv) + dt_b);
        float decay = expf(g);
        float beta = sigmoid_f32(__ldg(b_proj + (size_t)t * GDN_NUM_V_HEADS + hv));
        float vt = __ldg(row + 2 * GDN_KEY_DIM + hv * GDN_HEAD_DIM + vd);

        float kv_mem = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < GDN_HEAD_DIM; ++k) {
            float sv = s_col[k] * decay;
            s_col[k] = sv;
            kv_mem = fmaf(sv, sm_k[k], kv_mem);
        }
        float delta = (vt - kv_mem) * beta;
        float ov = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < GDN_HEAD_DIM; ++k) {
            float sv = fmaf(sm_k[k], delta, s_col[k]);
            s_col[k] = sv;
            ov = fmaf(sv, sm_q[k], ov);
        }
        out[(size_t)t * GDN_VAL_DIM + hv * GDN_HEAD_DIM + vd] = ov;
        __syncwarp();
    }

    #pragma unroll 8
    for (int k = 0; k < GDN_HEAD_DIM; ++k) {
        S_base[k * GDN_HEAD_DIM] = s_col[k];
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
        const __half* sp = scales + ((size_t)pos * NUM_KV_HEADS + kvh) * (KV_Q4_GROUPS_PER_HEAD * 2);
        int byte_in_grp = lane >> 1;
        int is_hi = lane & 1;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint8_t packed = __ldg(p + g * 16 + byte_in_grp);
            int q = is_hi ? (packed >> 4) : (packed & 0xF);
            float sc = __half2float(__ldg(sp + g * 2 + 0));
            float mn = __half2float(__ldg(sp + g * 2 + 1));
            out[g] = fmaf((float)q, sc, mn);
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
    bool write_logits = (out_logits != nullptr) &&
                        (sample_cfg == nullptr || sample_cfg->inv_temp != 0.0f);
    float* lg = write_logits ? (out_logits + (size_t)b * vocab_n) : nullptr;

    float best_v = -1e30f;
    int best_i = 0;

    for (int row = global_warp; row < vocab_n; row += stride) {
        float acc = 0.0f;
        if constexpr (KIND == 2) {
            const uint2* w_row = reinterpret_cast<const uint2*>(
                static_cast<const uint8_t*>(w_data) + (size_t)row * (HIDDEN / 2));
            const uint8_t* s_row = w_scales + (size_t)row * (HIDDEN / 16);
            // 5120 / 16 = 320 blocks -> 10 iterations per lane, low-reg max occupancy!
            __half2 wh0, wh1, wh2, wh3;
            for (int blk = lane; blk < HIDDEN / 16; blk += 32) {
                uint2 w8 = ld_stream_u2(w_row + blk);
                float sc = cvt_e4m3_to_float(ld_scale_u8(s_row + blk));
                const uint4* x4 = reinterpret_cast<const uint4*>(xb + (blk << 4));
                uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
                const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
                cvt_e2m1x8_to_half2x4(w8.x, wh0, wh1, wh2, wh3);
                __half2 p0 = __hmul2(wh0, xb0[0]), p1 = __hmul2(wh1, xb0[1]);
                p0 = __hfma2(wh2, xb0[2], p0); p1 = __hfma2(wh3, xb0[3], p1);
                cvt_e2m1x8_to_half2x4(w8.y, wh0, wh1, wh2, wh3);
                p0 = __hfma2(wh0, xb1[0], p0); p1 = __hfma2(wh1, xb1[1], p1);
                p0 = __hfma2(wh2, xb1[2], p0); p1 = __hfma2(wh3, xb1[3], p1);
                float2 pf = __half22float2(__hadd2(p0, p1));
                acc = fmaf(pf.x + pf.y, sc, acc);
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
}

// ============================================================================
// 11b. Batched NVFP4 LM Head Stage 1 (B = 2..8): reads 715 MB LM head ONLY ONCE!
// ============================================================================
template <int B_CONST, bool WRITE_LOGITS>
__global__ void __launch_bounds__(256)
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
    int warp = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int global_warp = bid * 8 + warp;
    int stride = gridDim.x * 8;

    float best_v[B_CONST];
    int best_i[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) { best_v[b] = -1e30f; best_i[b] = 0; }

    for (int row = global_warp; row < vocab_n; row += stride) {
        const uint2* w_row = reinterpret_cast<const uint2*>(
            static_cast<const uint8_t*>(w_data) + (size_t)row * (HIDDEN / 2));
        const uint8_t* s_row = w_scales + (size_t)row * (HIDDEN / 16);

        float acc[B_CONST];
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

        __half2 wh0, wh1, wh2, wh3;
        for (int blk = lane; blk < HIDDEN / 16; blk += 32) {
            uint2 w8 = ld_stream_u2(w_row + blk);
            float sc = cvt_e4m3_to_float(ld_scale_u8(s_row + blk));
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * HIDDEN + (blk << 4));
                uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
                const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
                const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
                cvt_e2m1x8_to_half2x4(w8.x, wh0, wh1, wh2, wh3);
                __half2 p0 = __hmul2(wh0, xb0[0]), p1 = __hmul2(wh1, xb0[1]);
                p0 = __hfma2(wh2, xb0[2], p0); p1 = __hfma2(wh3, xb0[3], p1);
                cvt_e2m1x8_to_half2x4(w8.y, wh0, wh1, wh2, wh3);
                p0 = __hfma2(wh0, xb1[0], p0); p1 = __hfma2(wh1, xb1[1], p1);
                p0 = __hfma2(wh2, xb1[2], p0); p1 = __hfma2(wh3, xb1[3], p1);
                float2 pf = __half22float2(__hadd2(p0, p1));
                acc[b] = fmaf(pf.x + pf.y, sc, acc[b]);
            }
        }
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float v = warp_sum(acc[b]) * global_scale;
            if (lane == 0) {
                if constexpr (WRITE_LOGITS) {
                    out_logits[(size_t)b * vocab_n + row] = v;
                }
                if (v > best_v[b]) { best_v[b] = v; best_i[b] = row; }
            }
        }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        if (lane == 0) { sm_v[warp] = best_v[b]; sm_i[warp] = best_i[b]; }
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
        __syncthreads();
    }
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

__device__ __forceinline__ float rng_u01(uint64_t seed, int pos, int b) {
    uint64_t z = seed ^ ((uint64_t)(uint32_t)(pos + b) * 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (float)((z >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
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

    float v = scratch_val[(size_t)b * LM_HEAD_BLOCKS + tid];
    int32_t idx = scratch_idx[(size_t)b * LM_HEAD_BLOCKS + tid];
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

    // Stochastic temperature + top-p / top-k sampling via Gumbel-max / nucleus threshold!
    const float* lg = out_logits + (size_t)b * vocab_n;
    float max_l = s_max;
    float top_p = sample_cfg->top_p;
    int top_k = sample_cfg->top_k;
    int pos = (d_pos != nullptr) ? *d_pos : 0;

    // 1. Compute softmax partition Z
    float sum_e = 0.0f;
    for (int i = tid; i < vocab_n; i += 1024) {
        float s = (lg[i] - max_l) * inv_temp;
        if (s > -20.0f) sum_e += expf(s);
    }
    sum_e = warp_sum(sum_e);
    if (lane == 0) sm_v[warp] = sum_e;
    __syncthreads();
    __shared__ float s_Z;
    if (warp == 0) {
        float tz = warp_sum(sm_v[lane]);
        if (lane == 0) s_Z = fmaxf(tz, 1e-12f);
    }
    __syncthreads();
    float inv_Z = 1.0f / s_Z;

    // 2. Binary search probability cutoff tau for top_p (and optional top_k) in 16 iterations
    float lo = 0.0f, hi = 1.0f;
    __shared__ float s_cut;
    if (top_p < 0.9999f || top_k > 0) {
        for (int it = 0; it < 16; ++it) {
            float mid = 0.5f * (lo + hi);
            float psum = 0.0f;
            int cnt = 0;
            for (int i = tid; i < vocab_n; i += 1024) {
                float s = (lg[i] - max_l) * inv_temp;
                if (s > -20.0f) {
                    float pr = expf(s) * inv_Z;
                    if (pr >= mid) { psum += pr; cnt += 1; }
                }
            }
            psum = warp_sum(psum);
            float fcnt = warp_sum((float)cnt);
            if (lane == 0) { sm_v[warp] = psum; sm_i[warp] = (int32_t)fcnt; }
            __syncthreads();
            if (warp == 0) {
                float tp = warp_sum(sm_v[lane]);
                float tc = warp_sum((float)sm_i[lane]);
                if (lane == 0) {
                    bool too_many_k = (top_k > 0 && tc > (float)top_k);
                    bool too_much_p = (top_p < 0.9999f && tp > top_p);
                    sm_v[0] = (too_many_k || too_much_p) ? 1.0f : 0.0f;
                }
            }
            __syncthreads();
            if (sm_v[0] > 0.5f) lo = mid;
            else hi = mid;
        }
        if (tid == 0) s_cut = lo;
    } else {
        if (tid == 0) s_cut = 0.0f;
    }
    __syncthreads();
    float cut = s_cut;

    // 3. Re-sum surviving probabilities and draw from cumulative distribution
    float kept_sum = 0.0f;
    for (int i = tid; i < vocab_n; i += 1024) {
        float s = (lg[i] - max_l) * inv_temp;
        if (s > -20.0f) {
            float pr = expf(s) * inv_Z;
            if (pr >= cut) kept_sum += pr;
        }
    }
    // Inclusive prefix sum across 1024 threads using sm_v[32]
    float w_sum = warp_sum(kept_sum);
    if (lane == 0) sm_v[warp] = w_sum;
    __syncthreads();
    __shared__ float s_target;
    __shared__ float sm_warp_off[32];
    if (warp == 0) {
        float val = sm_v[lane];
        float total = warp_sum(val);
        // Warp-level exclusive scan of 32 warp sums
        float scan = val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float n = __shfl_up_sync(0xffffffff, scan, off);
            if (lane >= off) scan += n;
        }
        sm_warp_off[lane] = scan - val;
        if (lane == 0) {
            s_target = rng_u01(sample_cfg->seed, pos, b) * total;
            sm_i[0] = s_argmax;
        }
    }
    __syncthreads();

    // Thread-level scan within warp
    float t_scan = kept_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float n = __shfl_up_sync(0xffffffff, t_scan, off);
        if (lane >= off) t_scan += n;
    }
    float my_start = sm_warp_off[warp] + (t_scan - kept_sum);
    float my_end = sm_warp_off[warp] + t_scan;
    float target = s_target;

    if (my_start <= target && target < my_end) {
        float run = my_start;
        for (int i = tid; i < vocab_n; i += 1024) {
            float s = (lg[i] - max_l) * inv_temp;
            if (s > -20.0f) {
                float pr = expf(s) * inv_Z;
                if (pr >= cut) {
                    run += pr;
                    if (run >= target) {
                        sm_i[0] = i;
                        break;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) out_tokens[b] = sm_i[0];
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

// Small BF16 GEMV on FP16 input (used for in_proj_a, in_proj_b [48, 5120])
__global__ void __launch_bounds__(128)
q38_bf16_linear_h_kernel(
    const __nv_bfloat16* __restrict__ w,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K, int B) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int b = blockIdx.y;
    if (row >= N || b >= B) return;
    const __nv_bfloat16* wr = w + (size_t)row * K;
    const __half* xb = x_h + (size_t)b * K;
    float acc = 0.0f;
    for (int k = lane * 4; k < K; k += 128) {
        float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(xb + k));
        float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(xb + k + 2));
        acc = fmaf(__bfloat162float(wr[k + 0]), x0.x, acc);
        acc = fmaf(__bfloat162float(wr[k + 1]), x0.y, acc);
        acc = fmaf(__bfloat162float(wr[k + 2]), x1.x, acc);
        acc = fmaf(__bfloat162float(wr[k + 3]), x1.y, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t)b * N + row] = acc;
}

} // namespace
} // namespace llm5090

// ============================================================================
// Extern "C" ABI Exports for Zig (qwen38_engine.zig / qwen38_weights.zig)
// ============================================================================
extern "C" {

void qwen38_bf16_linear_h(
    const void* w, const void* x_h, float* y, int32_t N, int32_t K, int32_t B, void* stream) {
    dim3 grid((N + 3) / 4, B);
    llm5090::q38_bf16_linear_h_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(w), static_cast<const __half*>(x_h), y, N, K, B);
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
    llm5090::q38_gdn_recurrent_192cta_kernel<<<llm5090::GDN_NUM_V_HEADS * 4, 32, 0, s>>>(
        qkv, a_proj, b_proj, a_log, dt_bias, state, out, B);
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
    dim3 grid(llm5090::NUM_HEADS, B);
    if (kv_fmt == 1) {
        llm5090::q38_full_attn_prefill_kernel<1><<<grid, 256, 0, s>>>(
            q_in, qg, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale),
            static_cast<__half*>(out_h), d_pos);
    } else if (kv_fmt == 2) {
        llm5090::q38_full_attn_prefill_kernel<2><<<grid, 256, 0, s>>>(
            q_in, qg, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale),
            static_cast<__half*>(out_h), d_pos);
    } else {
        llm5090::q38_full_attn_prefill_kernel<0><<<grid, 256, 0, s>>>(
            q_in, qg, k_cache, v_cache, static_cast<const __half*>(k_scale), static_cast<const __half*>(v_scale),
            static_cast<__half*>(out_h), d_pos);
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
                    case 2: llm5090::q38_lm_head_nvfp4_batched_kernel<2, false><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    case 3: llm5090::q38_lm_head_nvfp4_batched_kernel<3, false><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    case 4: llm5090::q38_lm_head_nvfp4_batched_kernel<4, false><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    case 5: llm5090::q38_lm_head_nvfp4_batched_kernel<5, false><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    case 6: llm5090::q38_lm_head_nvfp4_batched_kernel<6, false><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    case 7: llm5090::q38_lm_head_nvfp4_batched_kernel<7, false><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    case 8: llm5090::q38_lm_head_nvfp4_batched_kernel<8, false><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, nullptr, scratch_val, scratch_idx, unembed->rows); break;
                    default: break;
                }
            } else {
                switch (B) {
                    case 2: llm5090::q38_lm_head_nvfp4_batched_kernel<2, true><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    case 3: llm5090::q38_lm_head_nvfp4_batched_kernel<3, true><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    case 4: llm5090::q38_lm_head_nvfp4_batched_kernel<4, true><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    case 5: llm5090::q38_lm_head_nvfp4_batched_kernel<5, true><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    case 6: llm5090::q38_lm_head_nvfp4_batched_kernel<6, true><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    case 7: llm5090::q38_lm_head_nvfp4_batched_kernel<7, true><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    case 8: llm5090::q38_lm_head_nvfp4_batched_kernel<8, true><<<llm5090::LM_HEAD_BLOCKS, 256, 0, s>>>(wd, unembed->scales, unembed->global_scale, xh, out_logits, scratch_val, scratch_idx, unembed->rows); break;
                    default: break;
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

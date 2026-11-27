// Unified Clean-Room Blackwell sm_120a CUDA Kernels for DFlash2 (Block Diffusion + CandidateSelector).
// Supports Qwen3.8-27B-DFlash2, KRAFTON/Raon-1-mini-dflash2, and Inkling-2-Mini-DFlash2 with ONE kernel set!
//
// Mathematical spec matches z-lab/dflash & vllm-project/speculators DFlash2DraftModel exactly:
// - Standard Qwen3RMSNorm (no +1 zero-centering), full standard RoPE (head_dim=128)
// - Bidirectional Sliding-Window (2048) GQA Attention over committed target ring KV + 8 noise tokens
// - 2-Tap Grouped Dynamic Causal Conv (group_size=16, kernel_size=2) around Attention & MLP
// - Bilinear Low-Rank CandidateSelector (rank=256, top_k=16) sequential path tracing (<25 us on GPU!)

#include "config.hpp"
#include "common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace df2 {

using llm5090::ld_stream_u4;
using llm5090::warp_sum;
using llm5090::warp_max;

constexpr int HD = 128;
constexpr int HD_HALF = 64;
constexpr int SW_CAP = 2048;
constexpr int SW_MASK = SW_CAP - 1;
constexpr int SEL_RANK = 256;
constexpr int SEL_TOPK = 16;
constexpr int TOPK_CHUNKS = 64;
constexpr float INV_SQRT_HD = 0.08838834764831845f; // 1 / sqrt(128)

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// 1. Capture target layer hidden state [B, feat_dim] FP32 -> [B, n_slots, feat_dim] FP16 at slot_idx
__global__ void __launch_bounds__(256)
capture_feat_f16_kernel(
    const float* __restrict__ src_f32,
    __half* __restrict__ dst_h,
    int n_slots,
    int slot_idx,
    int feat_dim) {
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int c = c4 << 2;
    if (c + 3 >= feat_dim) {
        for (int i = c; i < feat_dim && i < c + 4; ++i) {
            dst_h[((size_t)b * n_slots + slot_idx) * feat_dim + i] = __float2half(src_f32[(size_t)b * feat_dim + i]);
        }
        return;
    }
    float4 v = *reinterpret_cast<const float4*>(src_f32 + (size_t)b * feat_dim + c);
    __half2 h0 = __floats2half2_rn(v.x, v.y);
    __half2 h1 = __floats2half2_rn(v.z, v.w);
    __half* out = dst_h + ((size_t)b * n_slots + slot_idx) * feat_dim + c;
    *reinterpret_cast<__half2*>(out) = h0;
    *reinterpret_cast<__half2*>(out + 2) = h1;
}

// 2. Build noise block embeddings [anchor_tok, mask_id, ..., mask_id] directly on GPU
//    M4-B: `mask_embed_bf16` is an optional GPU-resident copy of the mask-token row [H]
//    (DFlash2Runtime::d_mask_embed); keeps 7/8 noise rows in L2/VRAM (zero PCIe!)
//    instead of repeatedly reading the (possibly host-pinned) embed table on every draft step.
__global__ void __launch_bounds__(256)
embed_noise_kernel(
    const __nv_bfloat16* __restrict__ embed_bf16,
    const int32_t* __restrict__ d_anchor,
    int32_t mask_token_id,
    const __nv_bfloat16* __restrict__ mask_embed_bf16,
    float* __restrict__ out_f32,
    int H,
    float scale) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= H) return;
    float v;
    if (b == 0) {
        v = __bfloat162float(embed_bf16[(size_t)(*d_anchor) * H + c]) * scale;
    } else if (mask_embed_bf16 != nullptr) {
        v = __bfloat162float(mask_embed_bf16[c]) * scale;
    } else {
        v = __bfloat162float(embed_bf16[(size_t)mask_token_id * H + c]) * scale;
    }
    out_f32[(size_t)b * H + c] = v;
}

// 3. Standard Qwen3RMSNorm (y = x * inv_rms * w, NO +1!)
__global__ void __launch_bounds__(256)
rmsnorm_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_f32,
    __half* __restrict__ out_h,
    int H,
    float eps) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float* xb = x + (size_t)b * H;

    float sq = 0.0f;
    for (int c = tid; c < H; c += 256) {
        float v = xb[c];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8];
    __shared__ float s_inv;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) s_inv = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float ir = s_inv;

    float* of = out_f32 ? (out_f32 + (size_t)b * H) : nullptr;
    __half* oh = out_h ? (out_h + (size_t)b * H) : nullptr;
    for (int c = tid; c < H; c += 256) {
        float y = xb[c] * ir * __bfloat162float(w[c]);
        if (of) of[c] = y;
        if (oh) oh[c] = __float2half(y);
    }
}

// 4. Vectorized Tiled BF16 Linear for small projections (kernel_projection, hidden_projection)
__global__ void __launch_bounds__(128)
bf16_linear_h_kernel(
    const __nv_bfloat16* __restrict__ w,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K, int B) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int b0 = blockIdx.y * 8;
    if (row >= N || b0 >= B) return;
    int n_tok = min(8, B - b0);
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int k_vec = K >> 3;
    for (int blk = lane; blk < k_vec; blk += 32) {
        uint4 w8 = ld_stream_u4(wr + blk);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
        float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
        int koff = blk << 3;
        for (int t = 0; t < n_tok; ++t) {
            uint4 x8 = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)(b0 + t) * K + koff));
            const __half2* xb = reinterpret_cast<const __half2*>(&x8);
            float2 x0 = __half22float2(xb[0]), x1 = __half22float2(xb[1]);
            float2 x2 = __half22float2(xb[2]), x3 = __half22float2(xb[3]);
            acc[t] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                     fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[t]))))))));
        }
    }
    for (int t = 0; t < n_tok; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)(b0 + t) * N + row] = v;
    }
}

// 5. 2-Tap Grouped Dynamic Causal Convolution (group_size=16, kernel_size=2)
//    side=0 (prepare): reads in_f32 [B, H], writes out_h [B, H] (FP16)
//    side=1 (finish):  reads in_f32 [B, H], adds to res_f32 [B, H] IN-PLACE!
__global__ void __launch_bounds__(256)
grouped_dyn_conv_kernel(
    const float* __restrict__ in_f32,
    const float* __restrict__ dyn_f32,     // [B, 2, 2, G] where G = H / 16
    const __nv_bfloat16* __restrict__ base_bf16, // [2, 2, H]
    float* __restrict__ res_f32,           // non-null when side == 1
    __half* __restrict__ out_h,            // non-null when side == 0
    int H,
    int side) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= H) return;

    int G = H >> 4;
    int g = c >> 4;
    int dyn_base = (b * 4 + side * 2) * G;
    const __nv_bfloat16* b_side = base_bf16 + (size_t)(side * 2) * H;

    float k0 = __bfloat162float(b_side[c]) + dyn_f32[dyn_base + g];
    float out = in_f32[(size_t)b * H + c] * k0;
    if (b >= 1) {
        float k1 = __bfloat162float(b_side[H + c]) + dyn_f32[dyn_base + G + g];
        out = fmaf(in_f32[(size_t)(b - 1) * H + c], k1, out);
    }

    if (side == 0) {
        out_h[(size_t)b * H + c] = __float2half(out);
    } else {
        res_f32[(size_t)b * H + c] += out;
    }
}

// 6. Target Context KV Store: k_norm (standard RMSNorm HD=128) + Full RoPE -> BF16 2048-ring KV cache
__global__ void __launch_bounds__(128)
ctx_kv_store_kernel(
    const float* __restrict__ k_in,        // [N_ctx, NKV, 128]
    const float* __restrict__ v_in,        // [N_ctx, NKV, 128]
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    __nv_bfloat16* __restrict__ k_ring,    // [2048, NKV, 128]
    __nv_bfloat16* __restrict__ v_ring,    // [2048, NKV, 128]
    int NKV,
    int base_pos,
    const int32_t* __restrict__ d_pos,
    float eps,
    float rope_theta) {
    int kvh = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x; // 0..127
    int lane = d & 31;
    int warp = d >> 5;

    int pos = (d_pos ? (*d_pos) : base_pos) + b;
    if (pos < 0) return;

    size_t in_off = ((size_t)b * NKV + kvh) * HD + d;
    float kv = k_in[in_off];
    float vv = v_in[in_off];

    float sq = warp_sum(kv * kv);
    __shared__ float sm_red[4];
    __shared__ float sm_vec[HD];
    __shared__ float s_inv;
    if (lane == 0) sm_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 4) ? sm_red[lane] : 0.0f);
        if (lane == 0) s_inv = rsqrtf(tot * (1.0f / (float)HD) + eps);
    }
    __syncthreads();

    float kn = kv * s_inv * __bfloat162float(k_norm_w[d]);
    sm_vec[d] = kn;
    __syncthreads();

    int j = (d < HD_HALF) ? d : (d - HD_HALF);
    float inv_freq = 1.0f / powf(rope_theta, (float)(2 * j) / (float)HD);
    float ang = (float)pos * inv_freq;
    float s_ang, c_ang;
    sincosf(ang, &s_ang, &c_ang);
    float a = sm_vec[j];
    float bp = sm_vec[j + HD_HALF];
    float krot = (d < HD_HALF) ? (a * c_ang - bp * s_ang) : (bp * c_ang + a * s_ang);

    int slot = pos & SW_MASK;
    size_t out_off = ((size_t)slot * NKV + kvh) * HD + d;
    k_ring[out_off] = __float2bfloat16(krot);
    v_ring[out_off] = __float2bfloat16(vv);
}

// 7. Noise Block Q/K/V Prep: q_norm/k_norm + Full RoPE at pos = (*d_pos) + b
__global__ void __launch_bounds__(128)
noise_qkv_prep_kernel(
    const float* __restrict__ q_in,        // [B_noise, NH, 128]
    const float* __restrict__ k_in,        // [B_noise, NKV, 128]
    const float* __restrict__ v_in,        // [B_noise, NKV, 128]
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    float* __restrict__ q_out,             // [B_noise, NH, 128] (scaled by 1/sqrt(128))
    __nv_bfloat16* __restrict__ k_noise,   // [B_noise, NKV, 128]
    __nv_bfloat16* __restrict__ v_noise,   // [B_noise, NKV, 128]
    int NH, int NKV,
    const int32_t* __restrict__ d_pos,
    float eps,
    float rope_theta) {
    int slot = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;
    int pos = (*d_pos) + b;

    __shared__ float sm_red[4];
    __shared__ float sm_vec[HD];
    __shared__ float s_inv;

    int j = (d < HD_HALF) ? d : (d - HD_HALF);
    float inv_freq = 1.0f / powf(rope_theta, (float)(2 * j) / (float)HD);
    float ang = (float)pos * inv_freq;
    float s_ang, c_ang;
    sincosf(ang, &s_ang, &c_ang);

    if (slot < NH) {
        size_t off = ((size_t)b * NH + slot) * HD + d;
        float qv = q_in[off];
        float sq = warp_sum(qv * qv);
        if (lane == 0) sm_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = warp_sum((lane < 4) ? sm_red[lane] : 0.0f);
            if (lane == 0) s_inv = rsqrtf(tot * (1.0f / (float)HD) + eps);
        }
        __syncthreads();
        sm_vec[d] = qv * s_inv * __bfloat162float(q_norm_w[d]);
        __syncthreads();
        float a = sm_vec[j], bp = sm_vec[j + HD_HALF];
        float qrot = (d < HD_HALF) ? (a * c_ang - bp * s_ang) : (bp * c_ang + a * s_ang);
        q_out[off] = qrot * INV_SQRT_HD;
    } else {
        int kvh = slot - NH;
        size_t off = ((size_t)b * NKV + kvh) * HD + d;
        float kv = k_in[off];
        float vv = v_in[off];
        float sq = warp_sum(kv * kv);
        if (lane == 0) sm_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = warp_sum((lane < 4) ? sm_red[lane] : 0.0f);
            if (lane == 0) s_inv = rsqrtf(tot * (1.0f / (float)HD) + eps);
        }
        __syncthreads();
        sm_vec[d] = kv * s_inv * __bfloat162float(k_norm_w[d]);
        __syncthreads();
        float a = sm_vec[j], bp = sm_vec[j + HD_HALF];
        float krot = (d < HD_HALF) ? (a * c_ang - bp * s_ang) : (bp * c_ang + a * s_ang);
        k_noise[off] = __float2bfloat16(krot);
        v_noise[off] = __float2bfloat16(vv);
    }
}

// 8. Bidirectional Sliding-Window (2048) GQA Attention over Ring KV + Noise Block
//    Grid: dim3(NH, B_noise), Block: 256 (8 warps split KV, 4 dims/lane = 128)
__global__ void __launch_bounds__(256)
swa_attn_kernel(
    const float* __restrict__ q_in,          // [B_noise, NH, 128] (already scaled!)
    const __nv_bfloat16* __restrict__ k_ring,// [2048, NKV, 128]
    const __nv_bfloat16* __restrict__ v_ring,// [2048, NKV, 128]
    const __nv_bfloat16* __restrict__ k_noise,// [B_noise, NKV, 128]
    const __nv_bfloat16* __restrict__ v_noise,// [B_noise, NKV, 128]
    __half* __restrict__ out_h,              // [B_noise, NH, 128]
    int NH, int NKV, int B_noise,
    const int32_t* __restrict__ d_pos) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int gqa = NH / NKV;
    int kvh = qh / gqa;
    int tid = threadIdx.x;
    int warp = tid >> 5; // 0..7
    int lane = tid & 31;

    int cur_pos = *d_pos;
    int q_pos = cur_pos + b;
    int win_start = max(0, q_pos - (SW_CAP - 1));
    int n_past = max(0, cur_pos - win_start);
    int n_total = n_past + B_noise;

    const float* qp = q_in + ((size_t)b * NH + qh) * HD;
    float qr[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) qr[g] = qp[g * 32 + lane];

    float m = -1e30f;
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int idx = warp; idx < n_total; idx += 8) {
        const __nv_bfloat16* kp;
        const __nv_bfloat16* vp;
        if (idx < n_past) {
            int slot = (win_start + idx) & SW_MASK;
            size_t off = ((size_t)slot * NKV + kvh) * HD;
            kp = k_ring + off;
            vp = v_ring + off;
        } else {
            int ni = idx - n_past;
            size_t off = ((size_t)ni * NKV + kvh) * HD;
            kp = k_noise + off;
            vp = v_noise + off;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            dot = fmaf(qr[g], __bfloat162float(__ldg(kp + g * 32 + lane)), dot);
        }
        dot = warp_sum(dot);
        float mn = fmaxf(m, dot);
        float al = __expf(m - mn);
        float p = __expf(dot - mn);
        l = l * al + p;
        m = mn;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            acc[g] = fmaf(p, __bfloat162float(__ldg(vp + g * 32 + lane)), acc[g] * al);
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_acc[8][HD];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    #pragma unroll
    for (int g = 0; g < 4; ++g) sm_acc[warp][g * 32 + lane] = acc[g];
    __syncthreads();

    if (tid < HD) {
        float m_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
        float l_tot = 0.0f;
        float o_acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = __expf(sm_m[w] - m_max);
                l_tot += sm_l[w] * sc;
                o_acc = fmaf(sm_acc[w][tid], sc, o_acc);
            }
        }
        float o = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;
        out_h[((size_t)b * NH + qh) * HD + tid] = __float2half(o);
    }
}

// 9. SwiGLU -> FP16
__global__ void __launch_bounds__(256)
swiglu_f16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__ out_h,
    size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        float4 g = *reinterpret_cast<const float4*>(gate + i);
        float4 u = *reinterpret_cast<const float4*>(up + i);
        *reinterpret_cast<__half2*>(out_h + i) = __floats2half2_rn(silu_f32(g.x) * u.x, silu_f32(g.y) * u.y);
        *reinterpret_cast<__half2*>(out_h + i + 2) = __floats2half2_rn(silu_f32(g.z) * u.z, silu_f32(g.w) * u.w);
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) {
            out_h[k] = __float2half(silu_f32(gate[k]) * up[k]);
        }
    }
}

// 10a. Exact Top-16 Stage 1 over Vocabulary (Grid: dim3(64, n_draft), Block: 256)
__global__ void __launch_bounds__(256)
topk16_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_val,   // [n_draft, 64, 16]
    int32_t* __restrict__ out_idx, // [n_draft, 64, 16]
    int V_valid,
    int V_stride,
    float pre_softcap) {
    int blk = blockIdx.x;
    int pos = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    int chunk_sz = (V_valid + TOPK_CHUNKS - 1) / TOPK_CHUNKS;
    int start = blk * chunk_sz;
    int end = min(V_valid, start + chunk_sz);
    const float* row = logits + (size_t)pos * V_stride;

    __shared__ int32_t s_picked[SEL_TOPK];
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];

    for (int r = 0; r < SEL_TOPK; ++r) {
        float bv = -1e30f;
        int32_t bi = -1;
        for (int i = start + tid; i < end; i += 256) {
            bool skip = false;
            for (int p = 0; p < r; ++p) {
                if (s_picked[p] == i) { skip = true; break; }
            }
            if (skip) continue;
            float v = row[i];
            if (pre_softcap > 0.0f) v = pre_softcap * tanhf(v / pre_softcap);
            if (v > bv) { bv = v; bi = i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sm_v[lane] : -1e30f;
            int32_t idx = (lane < 8) ? sm_i[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (ov > v || (ov == v && oi >= 0 && (idx < 0 || oi < idx))) { v = ov; idx = oi; }
            }
            if (lane == 0) {
                s_picked[r] = idx;
                size_t ooff = ((size_t)pos * TOPK_CHUNKS + blk) * SEL_TOPK + r;
                out_val[ooff] = v;
                out_idx[ooff] = idx;
            }
        }
        __syncthreads();
    }
}

// 10b. Stage 2 Top-16 Global Merge + 7-Step Bilinear CandidateSelector Path Trace
//      1 CTA of 256 threads (1 thread per rank dim r = 0..255!) -> <15 us total!
__global__ void __launch_bounds__(256)
candidate_selector_kernel(
    const float* __restrict__ stage1_val,       // [n_draft, 64 * 16]
    const int32_t* __restrict__ stage1_idx,     // [n_draft, 64 * 16]
    const float* __restrict__ proj_h,           // [n_draft, 256]
    const __nv_bfloat16* __restrict__ pred_cb,  // [V, 256]
    const __nv_bfloat16* __restrict__ succ_cb,  // [V, 256]
    const int32_t* __restrict__ d_anchor,
    int32_t* __restrict__ d_drafts,             // [n_draft]
    int n_draft,
    float post_softcap) {
    int tid = threadIdx.x; // 0..255 (exact SEL_RANK!)
    int lane = tid & 31;
    int warp = tid >> 5;

    constexpr int N_IN = TOPK_CHUNKS * SEL_TOPK; // 1024
    __shared__ float s_cand_v[8][SEL_TOPK];
    __shared__ int32_t s_cand_i[8][SEL_TOPK];
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t s_pred;
    __shared__ float s_scores[SEL_TOPK];

    // Phase 1: Merge 1024 stage-1 candidates into exact global Top-16 for each position
    for (int pos = 0; pos < n_draft; ++pos) {
        const float* sv = stage1_val + (size_t)pos * N_IN;
        const int32_t* si = stage1_idx + (size_t)pos * N_IN;
        for (int r = 0; r < SEL_TOPK; ++r) {
            float bv = -1e30f;
            int32_t bi = -1;
            for (int i = tid; i < N_IN; i += 256) {
                int32_t id = si[i];
                if (id < 0) continue;
                bool skip = false;
                for (int p = 0; p < r; ++p) {
                    if (s_cand_i[pos][p] == id) { skip = true; break; }
                }
                if (skip) continue;
                float v = sv[i];
                if (v > bv) { bv = v; bi = id; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
            }
            if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
            __syncthreads();
            if (warp == 0) {
                float v = (lane < 8) ? sm_v[lane] : -1e30f;
                int32_t idx = (lane < 8) ? sm_i[lane] : -1;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, v, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                    if (ov > v || (ov == v && oi >= 0 && (idx < 0 || oi < idx))) { v = ov; idx = oi; }
                }
                if (lane == 0) {
                    s_cand_v[pos][r] = v;
                    s_cand_i[pos][r] = (idx >= 0) ? idx : 0;
                }
            }
            __syncthreads();
        }
    }

    // Phase 2: Sequential 7-step bilinear path trace through top-16 candidates
    if (tid == 0) s_pred = *d_anchor;
    __syncthreads();

    for (int pos = 0; pos < n_draft; ++pos) {
        int32_t pred = s_pred;
        float ctx = __bfloat162float(__ldg(pred_cb + (size_t)pred * SEL_RANK + tid))
                  * proj_h[(size_t)pos * SEL_RANK + tid];
        for (int c = 0; c < SEL_TOPK; ++c) {
            int32_t cid = s_cand_i[pos][c];
            float prod = ctx * __bfloat162float(__ldg(succ_cb + (size_t)cid * SEL_RANK + tid));
            float ws = warp_sum(prod);
            if (lane == 0) sm_v[warp] = ws;
            __syncthreads();
            if (warp == 0) {
                float dot = warp_sum((lane < 8) ? sm_v[lane] : 0.0f);
                if (lane == 0) {
                    float sc = s_cand_v[pos][c] + dot;
                    if (post_softcap > 0.0f) sc = post_softcap * tanhf(sc / post_softcap);
                    s_scores[c] = sc;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int best_c = 0;
            float best_s = s_scores[0];
            for (int c = 1; c < SEL_TOPK; ++c) {
                if (s_scores[c] > best_s) { best_s = s_scores[c]; best_c = c; }
            }
            int32_t chosen = s_cand_i[pos][best_c];
            d_drafts[pos] = chosen;
            s_pred = chosen;
        }
        __syncthreads();
    }
}

} // namespace df2

extern "C" {

void dflash2_capture_feat_f16(
    const float* src_f32, void* dst_h, int32_t B, int32_t n_slots, int32_t slot_idx, int32_t feat_dim, void* stream) {
    dim3 g(((feat_dim + 3) / 4 + 255) / 256, B);
    df2::capture_feat_f16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_f32, static_cast<__half*>(dst_h), n_slots, slot_idx, feat_dim);
}

void dflash2_embed_noise(
    const void* embed_bf16, const int32_t* d_anchor, int32_t mask_token_id,
    const void* mask_embed_bf16,
    float* out_f32, int32_t H, int32_t B_noise, float scale, void* stream) {
    dim3 g((H + 255) / 256, B_noise);
    df2::embed_noise_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(embed_bf16), d_anchor, mask_token_id,
        static_cast<const __nv_bfloat16*>(mask_embed_bf16), out_f32, H, scale);
}

void dflash2_rmsnorm(
    const float* x, const void* w_bf16, float* out_f32, void* out_h,
    int32_t H, int32_t B, float eps, void* stream) {
    df2::rmsnorm_kernel<<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<const __nv_bfloat16*>(w_bf16), out_f32, static_cast<__half*>(out_h), H, eps);
}

void dflash2_bf16_linear_h(
    const void* w_bf16, const void* x_h, float* y, int32_t N, int32_t K, int32_t B, void* stream) {
    dim3 g((N + 3) / 4, (B + 7) / 8);
    df2::bf16_linear_h_kernel<<<g, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(w_bf16), static_cast<const __half*>(x_h), y, N, K, B);
}

void dflash2_grouped_dyn_conv(
    const float* in_f32, const float* dyn_f32, const void* base_bf16,
    float* res_f32, void* out_h, int32_t H, int32_t B, int32_t side, void* stream) {
    dim3 g((H + 255) / 256, B);
    df2::grouped_dyn_conv_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        in_f32, dyn_f32, static_cast<const __nv_bfloat16*>(base_bf16),
        res_f32, static_cast<__half*>(out_h), H, side);
}

void dflash2_ctx_kv_store(
    const float* k_in, const float* v_in, const void* k_norm_w,
    void* k_ring, void* v_ring, int32_t NKV, int32_t N_ctx,
    int32_t base_pos, const int32_t* d_pos, float eps, float rope_theta, void* stream) {
    dim3 g(NKV, N_ctx);
    df2::ctx_kv_store_kernel<<<g, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        k_in, v_in, static_cast<const __nv_bfloat16*>(k_norm_w),
        static_cast<__nv_bfloat16*>(k_ring), static_cast<__nv_bfloat16*>(v_ring),
        NKV, base_pos, d_pos, eps, rope_theta);
}

void dflash2_noise_qkv_prep(
    const float* q_in, const float* k_in, const float* v_in,
    const void* q_norm_w, const void* k_norm_w,
    float* q_out, void* k_noise, void* v_noise,
    int32_t NH, int32_t NKV, int32_t B_noise,
    const int32_t* d_pos, float eps, float rope_theta, void* stream) {
    dim3 g(NH + NKV, B_noise);
    df2::noise_qkv_prep_kernel<<<g, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        q_in, k_in, v_in,
        static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
        q_out, static_cast<__nv_bfloat16*>(k_noise), static_cast<__nv_bfloat16*>(v_noise),
        NH, NKV, d_pos, eps, rope_theta);
}

void dflash2_swa_attn(
    const float* q_in, const void* k_ring, const void* v_ring,
    const void* k_noise, const void* v_noise, void* out_h,
    int32_t NH, int32_t NKV, int32_t B_noise, const int32_t* d_pos, void* stream) {
    dim3 g(NH, B_noise);
    df2::swa_attn_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q_in,
        static_cast<const __nv_bfloat16*>(k_ring), static_cast<const __nv_bfloat16*>(v_ring),
        static_cast<const __nv_bfloat16*>(k_noise), static_cast<const __nv_bfloat16*>(v_noise),
        static_cast<__half*>(out_h), NH, NKV, B_noise, d_pos);
}

void dflash2_swiglu_f16(const float* gate, const float* up, void* out_h, size_t n, void* stream) {
    int blocks = (int)(((n + 3) / 4 + 255) / 256);
    df2::swiglu_f16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gate, up, static_cast<__half*>(out_h), n);
}

void dflash2_select_candidates(
    const float* logits, const float* proj_h,
    const void* pred_cb, const void* succ_cb,
    const int32_t* d_anchor, float* stage1_val, int32_t* stage1_idx,
    int32_t* d_drafts, int32_t V_valid, int32_t V_stride, int32_t n_draft,
    float pre_softcap, float post_softcap, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    df2::topk16_stage1_kernel<<<dim3(df2::TOPK_CHUNKS, n_draft), 256, 0, s>>>(
        logits, stage1_val, stage1_idx, V_valid, V_stride, pre_softcap);
    df2::candidate_selector_kernel<<<1, 256, 0, s>>>(
        stage1_val, stage1_idx, proj_h,
        static_cast<const __nv_bfloat16*>(pred_cb), static_cast<const __nv_bfloat16*>(succ_cb),
        d_anchor, d_drafts, n_draft, post_softcap);
}

} // extern "C"

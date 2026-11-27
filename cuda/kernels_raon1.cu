// Clean-room Blackwell sm_120a CUDA Kernels for KRAFTON/Raon-1-mini (Raon1MiniForCausalLM).
// Architecture (28.8B total / 4.3B active, 25 layers, H=2560, vocab=259840, 256K ctx):
// - 4-stream Raon_mHC manifold-constrained hyper-connections (exact Helmert Q[4,3] chart)
// - 18 Raon Delta Attention (RDA) layers (40 heads x 128, k=4 causal conv, per-K decay, decoupled write/erase gate)
// - 7 NoPE Gated Absorbed MLA layers (40 heads, kv_lora_rank=512, k_pe=64 -> 8 KiB/tok BF16 latent KV cache!)
// - Layer 0 Dense SiTU-GLU MLP (12032) + Layers 1..24 128-Expert Top-6 Sigmoid MXFP8 MoE (1088) + 1 Shared Expert
// - Built-in reasoning_effort_steering (layers 12,14,16,18,20) + Runtime-Gated Fisher-LDA Ablation + Write Dump
// - Untied LM Head [259840, 2560] (FP8 Half-Warp B=1 / TC MMA B=2..8 / BF16 exact) + GPU Sampler + Presence Penalty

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
#include <cstdlib>

namespace raon1 {

using llm5090::LinearWeight;
using llm5090::WeightKind;
using llm5090::SampleConfig;
using llm5090::ld_stream_u4;
using llm5090::ld_scale_u8;
using llm5090::ld_scale_u16;
using llm5090::cvt_e2m1x8_to_half2x4;
using llm5090::cvt_e4m3x2_to_half2;
using llm5090::mma_m16n8k16_f32_f16;
using llm5090::pdl_wait;
using llm5090::pdl_trigger;
using llm5090::launch_pdl;
using llm5090::warp_sum;
using llm5090::half_warp_sum;
using llm5090::quarter_warp_sum;
using llm5090::warp_max;
__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float u64_to_u01(uint64_t x) {
    return (float)(x >> 40) * (1.0f / 16777216.0f);
}

constexpr int H = 2560;
constexpr int STREAMS = 4;
constexpr int STREAM_DIM = H * STREAMS; // 10240
constexpr int NUM_RDA_LAYERS = 18;
constexpr int VOCAB = 259840;

constexpr int NUM_HEADS = 40;
constexpr int HEAD_DIM = 128;
constexpr int PROJ_DIM = NUM_HEADS * HEAD_DIM; // 5120
constexpr int RDA_DECAY_RANK = 128;
constexpr float RDA_GATE_LB = -5.0f;
constexpr float RDA_Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

constexpr int Q_LORA_RANK = 576;
constexpr int KV_LORA_RANK = 512;
constexpr int QK_NOPE_DIM = 128;
constexpr int QK_PE_DIM = 64;
constexpr int Q_HEAD_DIM = QK_NOPE_DIM + QK_PE_DIM; // 192
constexpr int V_HEAD_DIM = 128;
constexpr int MLA_LAT_STRIDE = KV_LORA_RANK + QK_PE_DIM; // 576
constexpr float MLA_SCALE = 0.07216878364870323f; // 1 / sqrt(192)
constexpr int MLA_SPLIT_K = 32;

constexpr int NUM_EXPERTS = 128;
constexpr int TOP_K = 6;
constexpr int MOE_INTER = 1088;

constexpr float RMS_EPS = 1e-5f;
constexpr float MLA_LATENT_EPS = 1e-6f;
constexpr float MHC_EPS = 1e-5f;
constexpr float MHC_POST_FACTOR = 2.0f;
constexpr float SITU_GATE_BETA = 4.0f;
constexpr float SITU_VAL_BETA = 25.0f;
constexpr int LM_BLOCKS = 1024;

static cublasHandle_t g_raon_cublas = nullptr;
static cublasHandle_t get_cublas(cudaStream_t stream) {
    if (!g_raon_cublas) {
        cublasCreate(&g_raon_cublas);
        cublasSetMathMode(g_raon_cublas, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(g_raon_cublas, stream);
    return g_raon_cublas;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float logsigmoid_f32(float x) {
    if (x >= 0.0f) return -log1pf(expf(-x));
    return x - log1pf(expf(x));
}

__device__ __forceinline__ float situ_glu_f32(float g, float v) {
    float gt = SITU_GATE_BETA * tanhf(g * (1.0f / SITU_GATE_BETA)) * sigmoid_f32(g);
    float vt = SITU_VAL_BETA * tanhf(v * (1.0f / SITU_VAL_BETA));
    return gt * vt;
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t s) {
    if (s == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(s) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float dot_e4m3x8_f32(uint4 w16, const uint4* x4) {
    uint4 x0 = __ldg(x4), x1 = __ldg(x4 + 1);
    const __half2* xb0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* xb1 = reinterpret_cast<const __half2*>(&x1);
    float2 w0 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(w16.x & 0xFFFFu)));
    float2 w1 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(w16.x >> 16)));
    float2 w2 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(w16.y & 0xFFFFu)));
    float2 w3 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(w16.y >> 16)));
    float2 w4 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(w16.z & 0xFFFFu)));
    float2 w5 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(w16.z >> 16)));
    float2 w6 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(w16.w & 0xFFFFu)));
    float2 w7 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(w16.w >> 16)));
    float2 a0 = __half22float2(xb0[0]), a1 = __half22float2(xb0[1]);
    float2 a2 = __half22float2(xb0[2]), a3 = __half22float2(xb0[3]);
    float2 a4 = __half22float2(xb1[0]), a5 = __half22float2(xb1[1]);
    float2 a6 = __half22float2(xb1[2]), a7 = __half22float2(xb1[3]);
    float s = fmaf(w0.x, a0.x, w0.y * a0.y);
    s = fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, s));
    s = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, s));
    s = fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, s));
    s = fmaf(w4.x, a4.x, fmaf(w4.y, a4.y, s));
    s = fmaf(w5.x, a5.x, fmaf(w5.y, a5.y, s));
    s = fmaf(w6.x, a6.x, fmaf(w6.y, a6.y, s));
    s = fmaf(w7.x, a7.x, fmaf(w7.y, a7.y, s));
    return s;
}

__device__ __forceinline__ void decode_fp8_chunk16_f16(uint4 q, uint32_t (&o)[8]) {
    __half2 h0 = cvt_e4m3x2_to_half2((uint16_t)(q.x & 0xFFFFu));
    __half2 h1 = cvt_e4m3x2_to_half2((uint16_t)(q.x >> 16));
    __half2 h2 = cvt_e4m3x2_to_half2((uint16_t)(q.y & 0xFFFFu));
    __half2 h3 = cvt_e4m3x2_to_half2((uint16_t)(q.y >> 16));
    __half2 h4 = cvt_e4m3x2_to_half2((uint16_t)(q.z & 0xFFFFu));
    __half2 h5 = cvt_e4m3x2_to_half2((uint16_t)(q.z >> 16));
    __half2 h6 = cvt_e4m3x2_to_half2((uint16_t)(q.w & 0xFFFFu));
    __half2 h7 = cvt_e4m3x2_to_half2((uint16_t)(q.w >> 16));
    o[0] = *reinterpret_cast<uint32_t*>(&h0);
    o[1] = *reinterpret_cast<uint32_t*>(&h1);
    o[2] = *reinterpret_cast<uint32_t*>(&h2);
    o[3] = *reinterpret_cast<uint32_t*>(&h3);
    o[4] = *reinterpret_cast<uint32_t*>(&h4);
    o[5] = *reinterpret_cast<uint32_t*>(&h5);
    o[6] = *reinterpret_cast<uint32_t*>(&h6);
    o[7] = *reinterpret_cast<uint32_t*>(&h7);
}

__device__ __forceinline__ void mma_fp8_chunk16(
    float& d0, float& d1, float& d2, float& d3,
    uint4 raw0, uint4 raw1, uint4 xq0, uint4 xq1) {
    uint32_t a[8], b[8];
    decode_fp8_chunk16_f16(raw0, a);
    decode_fp8_chunk16_f16(raw1, b);
    mma_m16n8k16_f32_f16(d0, d1, d2, d3, a[0], b[0], a[1], b[1], xq0.x, xq0.y, d0, d1, d2, d3);
    mma_m16n8k16_f32_f16(d0, d1, d2, d3, a[2], b[2], a[3], b[3], xq0.z, xq0.w, d0, d1, d2, d3);
    mma_m16n8k16_f32_f16(d0, d1, d2, d3, a[4], b[4], a[5], b[5], xq1.x, xq1.y, d0, d1, d2, d3);
    mma_m16n8k16_f32_f16(d0, d1, d2, d3, a[6], b[6], a[7], b[7], xq1.z, xq1.w, d0, d1, d2, d3);
}

// ============================================================================
// 1. Embedding -> 4-Stream Expansion & Final 4-Stream Mean + RMSNorm -> FP16
// ============================================================================
__global__ void __launch_bounds__(256)
embed_init_streams_kernel(
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ tokens,
    float* __restrict__ stream,
    int B) {
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= H) return;
    int tok = tokens[b];
    if (tok < 0 || tok >= VOCAB) tok = 0;
    float v = __bfloat162float(embed[(size_t)tok * H + c]);
    float* sb = stream + (size_t)b * STREAM_DIM;
    sb[0 * H + c] = v;
    sb[1 * H + c] = v;
    sb[2 * H + c] = v;
    sb[3 * H + c] = v;
}

__global__ void __launch_bounds__(256)
final_mean_norm_f16_kernel(
    const float* __restrict__ stream,
    const __nv_bfloat16* __restrict__ norm_w,
    __half* __restrict__ out_h) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    pdl_wait();

    const float* sb = stream + (size_t)b * STREAM_DIM;
    float vals[10];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        int c = tid + i * 256;
        float m = 0.25f * (sb[0 * H + c] + sb[1 * H + c] + sb[2 * H + c] + sb[3 * H + c]);
        vals[i] = m;
        sq = fmaf(m, m, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8], s_ir;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) s_ir = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
    }
    __syncthreads();
    float ir = s_ir;
    __half* oh = out_h + (size_t)b * H;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        int c = tid + i * 256;
        oh[c] = __float2half(vals[i] * ir * __bfloat162float(norm_w[c]));
    }
    pdl_trigger();
}

// ============================================================================
// 2. Raon_mHC 4-Stream Manifold-Constrained Hyper-Connections (8-Way Split-K -> 144 CTAs!)
//    params[21]: [0]=alpha_pre, [1]=alpha_post, [2]=alpha_z, [3]=eta,
//                [4..7]=b_pre[4], [8..11]=b_post[4], [12..20]=b_z[9]
// ============================================================================
__global__ void __launch_bounds__(128)
mhc_proj_rms_kernel(
    const float* __restrict__ stream,        // [B, 10240]
    const __nv_bfloat16* __restrict__ phi,   // [17, 10240]
    float* __restrict__ out_z_inv) {         // [B, 18, 8] (8 Split-K partials per row!)
    int r = blockIdx.x;  // 0..17
    int sp = blockIdx.y; // 0..7 -> 18 * 8 = 144 CTAs (85% SM occupancy!)
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    pdl_wait();

    constexpr int CHUNK4 = (STREAM_DIM / 4) / 8; // 2560 / 8 = 320 float4s per split!
    int base4 = sp * CHUNK4;
    const float4* sf4 = reinterpret_cast<const float4*>(stream + (size_t)b * STREAM_DIM) + base4;
    float acc = 0.0f;
    if (r < 17) {
        const uint2* wp = reinterpret_cast<const uint2*>(phi + (size_t)r * STREAM_DIM) + base4;
        for (int i = tid; i < CHUNK4; i += 128) {
            float4 xv = sf4[i];
            uint2 w4 = __ldg(wp + i);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w4);
            float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
            acc = fmaf(xv.x, w0.x, fmaf(xv.y, w0.y, fmaf(xv.z, w1.x, fmaf(xv.w, w1.y, acc))));
        }
    } else {
        for (int i = tid; i < CHUNK4; i += 128) {
            float4 xv = sf4[i];
            acc = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, acc))));
        }
    }
    acc = warp_sum(acc);
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 4) ? sm[lane] : 0.0f);
        if (lane == 0) out_z_inv[((size_t)b * 18 + r) * 8 + sp] = tot;
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(256)
mhc_agg_norm_f16_kernel(
    const float* __restrict__ stream,
    const float* __restrict__ z_inv,        // [B, 18, 8]
    const float* __restrict__ params,       // [21]
    const __nv_bfloat16* __restrict__ norm_w,
    float* __restrict__ h_post_out,         // [B, 4]
    float* __restrict__ h_res_out,          // [B, 16]
    __half* __restrict__ branch_in_h) {     // [B, 2560]
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    pdl_wait();

    __shared__ float s_hpre[4];
    if (tid == 0) {
        const float* zp = z_inv + (size_t)b * 18 * 8;
        float zb[18];
        #pragma unroll
        for (int r = 0; r < 18; ++r) {
            const float* pr = zp + r * 8;
            zb[r] = (pr[0] + pr[1]) + (pr[2] + pr[3]) + (pr[4] + pr[5]) + (pr[6] + pr[7]);
        }
        float inv = rsqrtf(zb[17] * (1.0f / (float)STREAM_DIM) + MHC_EPS);
        float a_pre  = params[0];
        float a_post = params[1];
        float a_z    = params[2];
        float gamma  = sigmoid_f32(params[3]);

        float* hp_dst = h_post_out + (size_t)b * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_hpre[i] = sigmoid_f32(a_pre * (zb[i] * inv) + params[4 + i]);
            hp_dst[i] = MHC_POST_FACTOR * sigmoid_f32(a_post * (zb[4 + i] * inv) + params[8 + i]);
        }

        // Exact Helmert Q[4, 3]: col0=[1,-1,0,0]/sqrt(2), col1=[1,1,-2,0]/sqrt(6), col2=[1,1,1,-3]/sqrt(12)
        constexpr float Q0 = 0.7071067811865475f;
        constexpr float Q1 = 0.4082482904638630f;
        constexpr float Q2 = 0.2886751345948129f;
        const float Q[4][3] = {
            {  Q0,       Q1,        Q2 },
            { -Q0,       Q1,        Q2 },
            { 0.0f, -2.0f * Q1,     Q2 },
            { 0.0f,     0.0f,  -3.0f * Q2 }
        };
        float tz[3][3];
        #pragma unroll
        for (int m = 0; m < 3; ++m)
            #pragma unroll
            for (int k = 0; k < 3; ++k)
                tz[m][k] = a_z * (zb[8 + m * 3 + k] * inv) + params[12 + m * 3 + k];

        // tmp[i][k] = sum_m Q[i][m] * tz[m][k]
        float tmp[4][3];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int k = 0; k < 3; ++k)
                tmp[i][k] = Q[i][0] * tz[0][k] + Q[i][1] * tz[1][k] + Q[i][2] * tz[2][k];

        float E[4][4];
        float rho = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float eij = tmp[i][0] * Q[j][0] + tmp[i][1] * Q[j][1] + tmp[i][2] * Q[j][2];
                E[i][j] = eij;
                float bij = (i == j) ? 0.625f : 0.125f;
                rho = fmaxf(rho, -eij / bij);
            }
        }
        float inv_1_rho = 1.0f / (1.0f + rho);
        float* hr_dst = h_res_out + (size_t)b * 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float eye = (i == j) ? 1.0f : 0.0f;
                float bij = (i == j) ? 0.625f : 0.125f;
                float phi_ij = bij + E[i][j] * inv_1_rho;
                hr_dst[i * 4 + j] = (1.0f - gamma) * eye + gamma * phi_ij;
            }
        }
    }
    __syncthreads();

    float hp0 = s_hpre[0], hp1 = s_hpre[1], hp2 = s_hpre[2], hp3 = s_hpre[3];
    const float* sb = stream + (size_t)b * STREAM_DIM;
    float vals[10];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        int c = tid + i * 256;
        float a = hp0 * sb[0 * H + c] + hp1 * sb[1 * H + c] + hp2 * sb[2 * H + c] + hp3 * sb[3 * H + c];
        vals[i] = a;
        sq = fmaf(a, a, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8], s_ir;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) s_ir = rsqrtf(tot * (1.0f / (float)H) + RMS_EPS);
    }
    __syncthreads();
    float ir = s_ir;
    __half* dst = branch_in_h + (size_t)b * H;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        int c = tid + i * 256;
        dst[c] = __float2half(vals[i] * ir * __bfloat162float(norm_w[c]));
    }
    pdl_trigger();
}

// Fast 10-CTA/token parallel Raon_mHC Mix (when ablation is OFF: 2560 channels = 10 x 256, 10x SM parallelism!)
__global__ void __launch_bounds__(256)
mhc_mix_fast_kernel(
    float* __restrict__ stream,             // [B, 4, 2560] in-place
    const float* __restrict__ branch_out,   // [B, 2560]
    const float* __restrict__ h_post,       // [B, 4]
    const float* __restrict__ h_res,        // [B, 16]
    const float* __restrict__ steer_vec,    // optional [2560]
    const float* __restrict__ steer_alpha_ptr,
    float* __restrict__ dump_last,          // optional [2560]
    int B) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int b = blockIdx.y;
    pdl_wait();

    float y = branch_out[(size_t)b * H + c];
    float steer_alpha = (steer_vec != nullptr && steer_alpha_ptr != nullptr) ? __ldg(steer_alpha_ptr) : 0.0f;
    if (steer_alpha != 0.0f) {
        y = fmaf(steer_alpha, __ldg(steer_vec + c), y);
    }
    if (dump_last != nullptr && b == B - 1) dump_last[c] = y;

    const float* hp = h_post + (size_t)b * 4;
    const float* hr = h_res + (size_t)b * 16;
    float* sb = stream + (size_t)b * STREAM_DIM;
    float s0 = sb[0 * H + c];
    float s1 = sb[1 * H + c];
    float s2 = sb[2 * H + c];
    float s3 = sb[3 * H + c];
    sb[0 * H + c] = hr[0]  * s0 + hr[1]  * s1 + hr[2]  * s2 + hr[3]  * s3 + hp[0] * y;
    sb[1 * H + c] = hr[4]  * s0 + hr[5]  * s1 + hr[6]  * s2 + hr[7]  * s3 + hp[1] * y;
    sb[2 * H + c] = hr[8]  * s0 + hr[9]  * s1 + hr[10] * s2 + hr[11] * s3 + hp[2] * y;
    sb[3 * H + c] = hr[12] * s0 + hr[13] * s1 + hr[14] * s2 + hr[15] * s3 + hp[3] * y;
    pdl_trigger();
}

__global__ void __launch_bounds__(256)
mhc_mix_ablate_kernel(
    float* __restrict__ stream,             // [B, 4, 2560] in-place
    const float* __restrict__ branch_out,   // [B, 2560]
    const float* __restrict__ h_post,       // [B, 4]
    const float* __restrict__ h_res,        // [B, 16]
    const float* __restrict__ steer_vec,    // optional [2560]
    const float* __restrict__ steer_alpha_ptr,
    const float* __restrict__ abl_dir,      // optional [2560]
    const float* __restrict__ abl_det,      // optional [2560]
    float abl_w,
    float abl_off,
    float abl_thresh,
    float* __restrict__ dump_last,          // optional [2560] (writes last token pre-ablation!)
    int B) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    pdl_wait();

    float steer_alpha = (steer_vec != nullptr && steer_alpha_ptr != nullptr) ? __ldg(steer_alpha_ptr) : 0.0f;
    const float* yb = branch_out + (size_t)b * H;
    float yv[10];
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        int c = tid + i * 256;
        float v = yb[c];
        if (steer_alpha != 0.0f) {
            v = fmaf(steer_alpha, __ldg(steer_vec + c), v);
        }
        yv[i] = v;
        if (dump_last != nullptr && b == B - 1) dump_last[c] = v;
    }

    float k_abl = 0.0f;
    if (abl_dir != nullptr && abl_w != 0.0f) {
        float dr = 0.0f, dd = 0.0f;
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            int c = tid + i * 256;
            dr = fmaf(yv[i], __ldg(abl_dir + c), dr);
            if (abl_det != nullptr) dd = fmaf(yv[i], __ldg(abl_det + c), dd);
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
        k_abl = s_k;
    }

    const float* hp = h_post + (size_t)b * 4;
    const float* hr = h_res + (size_t)b * 16;
    float hp0 = hp[0], hp1 = hp[1], hp2 = hp[2], hp3 = hp[3];
    float r00 = hr[0],  r01 = hr[1],  r02 = hr[2],  r03 = hr[3];
    float r10 = hr[4],  r11 = hr[5],  r12 = hr[6],  r13 = hr[7];
    float r20 = hr[8],  r21 = hr[9],  r22 = hr[10], r23 = hr[11];
    float r30 = hr[12], r31 = hr[13], r32 = hr[14], r33 = hr[15];

    float* sb = stream + (size_t)b * STREAM_DIM;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        int c = tid + i * 256;
        float y = yv[i];
        if (k_abl != 0.0f) y -= k_abl * __ldg(abl_dir + c);
        float s0 = sb[0 * H + c];
        float s1 = sb[1 * H + c];
        float s2 = sb[2 * H + c];
        float s3 = sb[3 * H + c];
        sb[0 * H + c] = r00 * s0 + r01 * s1 + r02 * s2 + r03 * s3 + hp0 * y;
        sb[1 * H + c] = r10 * s0 + r11 * s1 + r12 * s2 + r13 * s3 + hp1 * y;
        sb[2 * H + c] = r20 * s0 + r21 * s1 + r22 * s2 + r23 * s3 + hp2 * y;
        sb[3 * H + c] = r30 * s0 + r31 * s1 + r32 * s2 + r33 * s3 + hp3 * y;
    }
    pdl_trigger();
}

// ============================================================================
// 3. Fast Blackwell FP8 / BF16 Linear GEMV (B=1..8) + cuBLAS Prefill (B > 8)
//    + Fused RDA Input Projection (q, k, v, g, f_a, b, rda_w in 1 launch!)
// ============================================================================
__global__ void __launch_bounds__(128)
fp8_linear_b1_k128_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N) {
    int qw = threadIdx.x >> 3;  // 0..15 (16 rows/CTA)
    int lane = threadIdx.x & 7; // 0..7 (8 * 16 = 128 EXACT!)
    int row = blockIdx.x * 16 + qw;
    if (row >= N) return;
    pdl_wait();
    const uint4* wr = reinterpret_cast<const uint4*>(w_data + (size_t)row * 128);
    uint4 w16 = ld_stream_u4(wr + lane);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (lane << 4));
    float v = quarter_warp_sum(dot_e4m3x8_f32(w16, x4)) * __ldg(row_scales + row);
    if (lane == 0) y[row] = v;
    pdl_trigger();
}

__global__ void __launch_bounds__(128)
fp8_linear_b1_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K) {
    int hw = threadIdx.x >> 4;   // 0..7 (8 rows/CTA)
    int lane = threadIdx.x & 15; // 0..15
    int row = blockIdx.x * 8 + hw;
    if (row >= N) return;
    pdl_wait();

    const uint4* wr = reinterpret_cast<const uint4*>(w_data + (size_t)row * K);
    float acc = 0.0f;
    for (int blk = lane; blk < (K >> 4); blk += 16) {
        uint4 w16 = ld_stream_u4(wr + blk);
        const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (blk << 4));
        acc += dot_e4m3x8_f32(w16, x4);
    }
    float v = half_warp_sum(acc) * __ldg(row_scales + row);
    if (lane == 0) y[row] = v;
    pdl_trigger();
}

template <int B_CONST>
__global__ void __launch_bounds__(128)
fp8_linear_tc_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K) {
    __shared__ float sm[4][16][8];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = blockIdx.x * 16;
    int r0 = row_base + g;
    int r1 = r0 + 8;
    bool v0 = (r0 < N), v1 = (r1 < N);
    pdl_wait();

    const uint4* wr0 = reinterpret_cast<const uint4*>(w_data + (size_t)(v0 ? r0 : 0) * K);
    const uint4* wr1 = reinterpret_cast<const uint4*>(w_data + (size_t)(v1 ? r1 : 0) * K);
    int n_chunks16 = K >> 4;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int base_c = warp * 4; base_c < n_chunks16; base_c += 16) {
        int c = base_c + t;
        if (c < n_chunks16) {
            uint4 raw0 = v0 ? ld_stream_u4(wr0 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw1 = v1 ? ld_stream_u4(wr1 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0;
            if (g < B_CONST) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)g * K + (c << 4));
                xq0 = __ldg(xp); xq1 = __ldg(xp + 1);
            }
            mma_fp8_chunk16(d0, d1, d2, d3, raw0, raw1, xq0, xq1);
        }
    }
    sm[warp][g][t * 2 + 0] = d0;
    sm[warp][g][t * 2 + 1] = d1;
    sm[warp][g + 8][t * 2 + 0] = d2;
    sm[warp][g + 8][t * 2 + 1] = d3;
    __syncthreads();

    int r_loc = tid >> 3;
    int b = tid & 7;
    int out_row = row_base + r_loc;
    if (b < B_CONST && out_row < N) {
        float s = (sm[0][r_loc][b] + sm[1][r_loc][b] + sm[2][r_loc][b] + sm[3][r_loc][b]) * __ldg(row_scales + out_row);
        y[(size_t)b * N + out_row] = s;
    }
    pdl_trigger();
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
    pdl_wait();

    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    for (int blk = lane; blk < (K >> 3); blk += 32) {
        uint4 w8 = ld_stream_u4(wr + blk);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
        float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
        int koff = blk << 3;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            uint4 x8 = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff));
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
        if (lane == 0) y[(size_t)b * N + row] = s;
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

__global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// Fused B=1 FP8 RDA Input Projections: q[5120], k[5120], v[5120], g[5120] (FP8) + f_a[128], b[40], rda_w[40] (BF16)
__global__ void __launch_bounds__(128)
fused_rda_in_projs_fp8_b1_kernel(
    const uint8_t* __restrict__ wq, const float* __restrict__ sq,
    const uint8_t* __restrict__ wk, const float* __restrict__ sk,
    const uint8_t* __restrict__ wv, const float* __restrict__ sv,
    const uint8_t* __restrict__ wg, const float* __restrict__ sg,
    const __nv_bfloat16* __restrict__ wfa,
    const __nv_bfloat16* __restrict__ wb,
    const __nv_bfloat16* __restrict__ wrw,
    const __half* __restrict__ x_h,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    float* __restrict__ out_g,
    __half* __restrict__ out_fa_h,
    float* __restrict__ out_b,
    float* __restrict__ out_rw) {
    int hw = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int gid = blockIdx.x * 8 + hw;

    constexpr int O0 = PROJ_DIM;              // 5120
    constexpr int O1 = O0 + PROJ_DIM;         // 10240
    constexpr int O2 = O1 + PROJ_DIM;         // 15360
    constexpr int O3 = O2 + PROJ_DIM;         // 20480
    constexpr int O4 = O3 + RDA_DECAY_RANK;   // 20608
    constexpr int O5 = O4 + NUM_HEADS;        // 20648
    constexpr int O6 = O5 + NUM_HEADS;        // 20688
    if (gid >= O6) return;
    pdl_wait();

    if (gid < O3) {
        const uint8_t* wp; const float* rsp; float* op; int row;
        if (gid < O0)      { wp = wq; rsp = sq; op = out_q; row = gid; }
        else if (gid < O1) { wp = wk; rsp = sk; op = out_k; row = gid - O0; }
        else if (gid < O2) { wp = wv; rsp = sv; op = out_v; row = gid - O1; }
        else               { wp = wg; rsp = sg; op = out_g; row = gid - O2; }
        const uint4* wr = reinterpret_cast<const uint4*>(wp + (size_t)row * H);
        float acc = 0.0f;
        #pragma unroll
        for (int blk = lane; blk < (H >> 4); blk += 16) {
            uint4 w16 = ld_stream_u4(wr + blk);
            const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (blk << 4));
            acc += dot_e4m3x8_f32(w16, x4);
        }
        float v = half_warp_sum(acc) * __ldg(rsp + row);
        if (lane == 0) op[row] = v;
    } else {
        const __nv_bfloat16* wp; int row; int kind;
        if (gid < O4)      { wp = wfa; row = gid - O3; kind = 0; }
        else if (gid < O5) { wp = wb;  row = gid - O4; kind = 1; }
        else               { wp = wrw; row = gid - O5; kind = 2; }
        const uint4* wr = reinterpret_cast<const uint4*>(wp + (size_t)row * H);
        float acc = 0.0f;
        for (int blk = lane; blk < (H >> 3); blk += 16) {
            uint4 w8 = ld_stream_u4(wr + blk);
            uint4 x8 = __ldg(reinterpret_cast<const uint4*>(x_h + (blk << 3)));
            const __nv_bfloat162* wbp = reinterpret_cast<const __nv_bfloat162*>(&w8);
            const __half2* xbp = reinterpret_cast<const __half2*>(&x8);
            float2 w0 = __bfloat1622float2(wbp[0]), x0 = __half22float2(xbp[0]);
            float2 w1 = __bfloat1622float2(wbp[1]), x1 = __half22float2(xbp[1]);
            float2 w2 = __bfloat1622float2(wbp[2]), x2 = __half22float2(xbp[2]);
            float2 w3 = __bfloat1622float2(wbp[3]), x3 = __half22float2(xbp[3]);
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                  fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc))))))));
        }
        float v = half_warp_sum(acc);
        if (lane == 0) {
            if (kind == 0) out_fa_h[row] = __float2half(v);
            else if (kind == 1) out_b[row] = v;
            else out_rw[row] = v;
        }
    }
    pdl_trigger();
}

// Fused B=1 MLA Input Projections: g_proj[5120] (FP8) + q_a_proj[576] (BF16) + kv_a_proj[576] (BF16) in 1 launch!
__global__ void __launch_bounds__(128)
fused_mla_in_projs_fp8_b1_kernel(
    const uint8_t* __restrict__ wg, const float* __restrict__ sg,
    const __nv_bfloat16* __restrict__ wqa,
    const __nv_bfloat16* __restrict__ wkva,
    const __half* __restrict__ x_h,
    float* __restrict__ out_g,
    float* __restrict__ out_qa,
    float* __restrict__ out_kva) {
    int hw = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int gid = blockIdx.x * 8 + hw;
    constexpr int O0 = PROJ_DIM;                // 5120
    constexpr int O1 = O0 + Q_LORA_RANK;        // 5696
    constexpr int O2 = O1 + MLA_LAT_STRIDE;     // 6272
    if (gid >= O2) return;
    pdl_wait();

    if (gid < O0) {
        const uint4* wr = reinterpret_cast<const uint4*>(wg + (size_t)gid * H);
        float acc = 0.0f;
        #pragma unroll
        for (int blk = lane; blk < (H >> 4); blk += 16) {
            uint4 w16 = ld_stream_u4(wr + blk);
            const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (blk << 4));
            acc += dot_e4m3x8_f32(w16, x4);
        }
        float v = half_warp_sum(acc) * __ldg(sg + gid);
        if (lane == 0) out_g[gid] = v;
    } else {
        bool is_qa = (gid < O1);
        int row = is_qa ? (gid - O0) : (gid - O1);
        const __nv_bfloat16* wp = is_qa ? wqa : wkva;
        float* op = is_qa ? out_qa : out_kva;
        const uint4* wr = reinterpret_cast<const uint4*>(wp + (size_t)row * H);
        float acc = 0.0f;
        for (int blk = lane; blk < (H >> 3); blk += 16) {
            uint4 w8 = ld_stream_u4(wr + blk);
            uint4 x8 = __ldg(reinterpret_cast<const uint4*>(x_h + (blk << 3)));
            const __nv_bfloat162* wbp = reinterpret_cast<const __nv_bfloat162*>(&w8);
            const __half2* xbp = reinterpret_cast<const __half2*>(&x8);
            float2 w0 = __bfloat1622float2(wbp[0]), x0 = __half22float2(xbp[0]);
            float2 w1 = __bfloat1622float2(wbp[1]), x1 = __half22float2(xbp[1]);
            float2 w2 = __bfloat1622float2(wbp[2]), x2 = __half22float2(xbp[2]);
            float2 w3 = __bfloat1622float2(wbp[3]), x3 = __half22float2(xbp[3]);
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                  fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc))))))));
        }
        float v = half_warp_sum(acc);
        if (lane == 0) op[row] = v;
    }
    pdl_trigger();
}

// Fused B=1 FP8 Gate + Up + SiTU-GLU -> FP16 (+ optional BF16 MoE router logits in the SAME launch!)
__global__ void __launch_bounds__(128)
fused_gate_up_situ_router_fp8_b1_kernel(
    const uint8_t* __restrict__ wg, const float* __restrict__ sg,
    const uint8_t* __restrict__ wu, const float* __restrict__ su,
    const __nv_bfloat16* __restrict__ w_router, // optional [128, 2560]
    const __half* __restrict__ x_h,
    __half* __restrict__ act_h,
    float* __restrict__ router_logits,          // optional [128]
    int N_inter) {
    int hw = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int gid = blockIdx.x * 8 + hw;
    int total = N_inter + (w_router ? NUM_EXPERTS : 0);
    if (gid >= total) return;
    pdl_wait();

    if (gid < N_inter) {
        const uint4* wgr = reinterpret_cast<const uint4*>(wg + (size_t)gid * H);
        const uint4* wur = reinterpret_cast<const uint4*>(wu + (size_t)gid * H);
        float ag = 0.0f, au = 0.0f;
        #pragma unroll
        for (int blk = lane; blk < (H >> 4); blk += 16) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (blk << 4));
            ag += dot_e4m3x8_f32(ld_stream_u4(wgr + blk), x4);
            au += dot_e4m3x8_f32(ld_stream_u4(wur + blk), x4);
        }
        float g = half_warp_sum(ag) * __ldg(sg + gid);
        float u = half_warp_sum(au) * __ldg(su + gid);
        if (lane == 0) act_h[gid] = __float2half(situ_glu_f32(g, u));
    } else {
        int e = gid - N_inter;
        const uint4* wr = reinterpret_cast<const uint4*>(w_router + (size_t)e * H);
        float acc = 0.0f;
        for (int blk = lane; blk < (H >> 3); blk += 16) {
            uint4 w8 = ld_stream_u4(wr + blk);
            uint4 x8 = __ldg(reinterpret_cast<const uint4*>(x_h + (blk << 3)));
            const __nv_bfloat162* wbp = reinterpret_cast<const __nv_bfloat162*>(&w8);
            const __half2* xbp = reinterpret_cast<const __half2*>(&x8);
            float2 w0 = __bfloat1622float2(wbp[0]), x0 = __half22float2(xbp[0]);
            float2 w1 = __bfloat1622float2(wbp[1]), x1 = __half22float2(xbp[1]);
            float2 w2 = __bfloat1622float2(wbp[2]), x2 = __half22float2(xbp[2]);
            float2 w3 = __bfloat1622float2(wbp[3]), x3 = __half22float2(xbp[3]);
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                  fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc))))))));
        }
        float v = half_warp_sum(acc);
        if (lane == 0) router_logits[e] = v;
    }
    pdl_trigger();
}

// ============================================================================
// 4. Raon Delta Attention (RDA): Conv1d+SiLU, 160-CTA Recurrent State, O-Norm+Gate
// ============================================================================
__global__ void __launch_bounds__(256)
rda_conv1d_silu_qkv_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    const float* __restrict__ qw,     // [5120, 4]
    const float* __restrict__ kw,     // [5120, 4]
    const float* __restrict__ vw,     // [5120, 4]
    float* __restrict__ conv_state,   // [3 * 5120, 3] (q, k, v)
    int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * PROJ_DIM) return;
    pdl_wait();

    int which = idx / PROJ_DIM;
    int c = idx - which * PROJ_DIM;
    float* x = (which == 0) ? q : ((which == 1) ? k : v);
    const float* cw = (which == 0) ? qw : ((which == 1) ? kw : vw);
    float4 w = *reinterpret_cast<const float4*>(cw + (size_t)c * 4);
    float* st = conv_state + (size_t)idx * 3;
    float h0 = st[0], h1 = st[1], h2 = st[2];

    for (int b = 0; b < B; ++b) {
        float cur = x[(size_t)b * PROJ_DIM + c];
        float acc = w.x * h0 + w.y * h1 + w.z * h2 + w.w * cur;
        h0 = h1; h1 = h2; h2 = cur;
        x[(size_t)b * PROJ_DIM + c] = silu_f32(acc);
    }
    st[0] = h0; st[1] = h1; st[2] = h2;
    pdl_trigger();
}

// 4-Warp K-Split 160-CTA RDA Recurrent Kernel (40 heads x 4 CTAs/head, 32 floats/thread in regs!)
// State layout: [40, V=128, K=128] FP32 (row-major [V, K] transposed as [K, V] in memory for coalesced vd!)
// Stored as [40, K=128, V=128] so thread `vd = sub*32 + lane` loads S[h, k, vd] coalesced!
__global__ void __launch_bounds__(128)
rda_recurrent_160cta_kernel(
    const float* __restrict__ q_in,      // [B, 5120]
    const float* __restrict__ k_in,      // [B, 5120]
    const float* __restrict__ v_in,      // [B, 5120]
    const float* __restrict__ decay_raw, // [B, 5120]
    const float* __restrict__ beta_raw,  // [B, 40]
    const float* __restrict__ rda_delta, // [B, 40]
    const float* __restrict__ a_log,     // [40]
    const float* __restrict__ dt_bias,   // [5120]
    float* __restrict__ state,           // [40, 128, 128] ([h, k, v])
    float* __restrict__ out,             // [B, 5120]
    int B) {
    int h = blockIdx.x >> 2;  // 0..39
    int sub = blockIdx.x & 3; // 0..3 -> 32 V columns per CTA
    int tid = threadIdx.x;    // 0..127
    int warp = tid >> 5;      // 0..3 -> k in [warp*32 .. warp*32+31]
    int lane = tid & 31;      // 0..31 -> vd offset
    int vd = sub * 32 + lane;
    int k0 = warp * 32;
    pdl_wait();

    float* S_base = state + (size_t)h * (HEAD_DIM * HEAD_DIM) + (size_t)k0 * HEAD_DIM + vd;
    float s_col[32];
    #pragma unroll 8
    for (int i = 0; i < 32; ++i) s_col[i] = S_base[i * HEAD_DIM];

    float exp_a = expf(a_log[h]);
    const float* dt_h = dt_bias + (size_t)h * HEAD_DIM;

    __shared__ float sq_s[HEAD_DIM];
    __shared__ float sk_s[HEAD_DIM];
    __shared__ float salpha_s[HEAD_DIM];
    __shared__ float sm_norm[4];
    __shared__ float s_partial[4][32];

    for (int b = 0; b < B; ++b) {
        const float* qb = q_in + (size_t)b * PROJ_DIM + (size_t)h * HEAD_DIM;
        const float* kb = k_in + (size_t)b * PROJ_DIM + (size_t)h * HEAD_DIM;
        const float* db = decay_raw + (size_t)b * PROJ_DIM + (size_t)h * HEAD_DIM;

        // L2-normalize q & k in FP32 (eps=1e-6), scale q by 1/sqrt(128)
        float qv = qb[tid];
        float kv = kb[tid];
        float qsq = warp_sum(qv * qv);
        if (lane == 0) sm_norm[warp] = qsq;
        __syncthreads();
        if (warp == 0) {
            float qt = warp_sum((lane < 4) ? sm_norm[lane] : 0.0f);
            if (lane == 0) sm_norm[0] = rsqrtf(fmaxf(qt, 1e-12f)) * RDA_Q_SCALE;
        }
        __syncthreads();
        sq_s[tid] = qv * sm_norm[0];

        float ksq = warp_sum(kv * kv);
        if (lane == 0) sm_norm[warp] = ksq;
        __syncthreads();
        if (warp == 0) {
            float kt = warp_sum((lane < 4) ? sm_norm[lane] : 0.0f);
            if (lane == 0) sm_norm[0] = rsqrtf(fmaxf(kt, 1e-12f));
        }
        __syncthreads();
        sk_s[tid] = kv * sm_norm[0];

        // Per-K-channel decay: exp(gate_lower_bound * sigmoid(exp(A_log[h]) * (decay_raw + dt_bias)))
        float scaled = exp_a * (db[tid] + dt_h[tid]);
        float log_alpha = RDA_GATE_LB * sigmoid_f32(scaled);
        salpha_s[tid] = expf(log_alpha);
        __syncthreads();

        // 1. Decay state & compute predicted[vd] = sum_k S[k, vd] * k[k]
        float pred_part = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) {
            float s_dec = s_col[i] * salpha_s[k0 + i];
            s_col[i] = s_dec;
            pred_part = fmaf(s_dec, sk_s[k0 + i], pred_part);
        }
        s_partial[warp][lane] = pred_part;
        __syncthreads();
        float pred = s_partial[0][lane] + s_partial[1][lane] + s_partial[2][lane] + s_partial[3][lane];

        // 2. Decoupled write/erase gate via value scale ratio = exp(logsigmoid(b+d) - logsigmoid(b))
        float br = beta_raw[(size_t)b * NUM_HEADS + h];
        float rd = rda_delta[(size_t)b * NUM_HEADS + h];
        float beta = sigmoid_f32(br);
        float ratio = expf(logsigmoid_f32(br + rd) - logsigmoid_f32(br));
        float vv = v_in[(size_t)b * PROJ_DIM + (size_t)h * HEAD_DIM + vd] * ratio;
        float upd = beta * (vv - pred);

        // 3. Delta update & query readout out[vd] = sum_k S_new[k, vd] * q[k]
        float out_part = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) {
            float sn = fmaf(upd, sk_s[k0 + i], s_col[i]);
            s_col[i] = sn;
            out_part = fmaf(sn, sq_s[k0 + i], out_part);
        }
        s_partial[warp][lane] = out_part;
        __syncthreads();
        if (warp == 0) {
            out[(size_t)b * PROJ_DIM + (size_t)h * HEAD_DIM + vd] =
                s_partial[0][lane] + s_partial[1][lane] + s_partial[2][lane] + s_partial[3][lane];
        }
        __syncthreads();
    }

    #pragma unroll 8
    for (int i = 0; i < 32; ++i) S_base[i * HEAD_DIM] = s_col[i];
    pdl_trigger();
}

__global__ void __launch_bounds__(128)
rda_o_norm_gate_f16_kernel(
    const float* __restrict__ o_in,          // [B, 5120]
    const float* __restrict__ g_in,          // [B, 5120]
    const __nv_bfloat16* __restrict__ norm_w,// [128]
    __half* __restrict__ out_h) {            // [B, 5120]
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int lane = tid & 31;
    int warp = tid >> 5;
    pdl_wait();

    size_t off = (size_t)b * PROJ_DIM + (size_t)h * HEAD_DIM + tid;
    float ov = o_in[off];
    float sq = warp_sum(ov * ov);
    __shared__ float sm[4], s_ir;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 4) ? sm[lane] : 0.0f);
        if (lane == 0) s_ir = rsqrtf(tot * (1.0f / (float)HEAD_DIM) + RMS_EPS);
    }
    __syncthreads();
    float normed = ov * s_ir * __bfloat162float(norm_w[tid]);
    float gated = normed * sigmoid_f32(g_in[off]);
    out_h[off] = __float2half(gated);
    pdl_trigger();
}

// Replay all 18 RDA layers from snapshot for exact speculative rollback!
__global__ void __launch_bounds__(128)
rda_replay_conv_all18_kernel(
    float* __restrict__ hist_qkv,         // [18, 3, hist_stride_b, 5120]
    const float* const* __restrict__ qw_ptrs,
    const float* const* __restrict__ kw_ptrs,
    const float* const* __restrict__ vw_ptrs,
    const float* __restrict__ snap_conv,  // [18, 3 * 5120 * 3]
    float* __restrict__ live_conv,
    size_t conv_stride_f32,
    int keep_count,
    int hist_stride_b) {
    int l = blockIdx.y; // 0..17
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * PROJ_DIM) return;
    int which = idx / PROJ_DIM;
    int c = idx - which * PROJ_DIM;
    const float* cw = (which == 0) ? qw_ptrs[l] : ((which == 1) ? kw_ptrs[l] : vw_ptrs[l]);
    float4 w = *reinterpret_cast<const float4*>(cw + (size_t)c * 4);
    const float* ss = snap_conv + (size_t)l * conv_stride_f32 + (size_t)idx * 3;
    float* ls = live_conv + (size_t)l * conv_stride_f32 + (size_t)idx * 3;
    float h0 = ss[0], h1 = ss[1], h2 = ss[2];
    float* hbuf = hist_qkv + ((size_t)l * 3 + which) * (size_t)hist_stride_b * PROJ_DIM;
    for (int b = 0; b < keep_count; ++b) {
        float cur = hbuf[(size_t)b * PROJ_DIM + c];
        float acc = w.x * h0 + w.y * h1 + w.z * h2 + w.w * cur;
        h0 = h1; h1 = h2; h2 = cur;
        hbuf[(size_t)b * PROJ_DIM + c] = silu_f32(acc);
    }
    ls[0] = h0; ls[1] = h1; ls[2] = h2;
}

__global__ void __launch_bounds__(128)
rda_replay_rec_all18_kernel(
    const float* __restrict__ hist_qkv,    // [18, 3, hist_stride_b, 5120]
    const float* __restrict__ hist_decay,  // [18, hist_stride_b, 5120]
    const float* __restrict__ hist_beta,   // [18, hist_stride_b, 40]
    const float* __restrict__ hist_delta,  // [18, hist_stride_b, 40]
    const float* const* __restrict__ alog_ptrs,
    const float* const* __restrict__ dt_ptrs,
    const float* __restrict__ snap_rec,
    float* __restrict__ live_rec,
    size_t rec_stride_f32,
    int keep_count,
    int hist_stride_b) {
    int l = blockIdx.y; // 0..17
    int h = blockIdx.x >> 2;
    int sub = blockIdx.x & 3;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int vd = sub * 32 + lane;
    int k0 = warp * 32;

    const float* S_src = snap_rec + (size_t)l * rec_stride_f32 + (size_t)h * (HEAD_DIM * HEAD_DIM) + (size_t)k0 * HEAD_DIM + vd;
    float* S_dst = live_rec + (size_t)l * rec_stride_f32 + (size_t)h * (HEAD_DIM * HEAD_DIM) + (size_t)k0 * HEAD_DIM + vd;
    float s_col[32];
    #pragma unroll 8
    for (int i = 0; i < 32; ++i) s_col[i] = S_src[i * HEAD_DIM];

    float exp_a = expf(alog_ptrs[l][h]);
    const float* dt_h = dt_ptrs[l] + (size_t)h * HEAD_DIM;
    const float* hk_base = hist_qkv + ((size_t)l * 3 + 1) * (size_t)hist_stride_b * PROJ_DIM;
    const float* hv_base = hist_qkv + ((size_t)l * 3 + 2) * (size_t)hist_stride_b * PROJ_DIM;
    const float* hd_base = hist_decay + (size_t)l * (size_t)hist_stride_b * PROJ_DIM;
    const float* hb_base = hist_beta + (size_t)l * (size_t)hist_stride_b * NUM_HEADS;
    const float* hr_base = hist_delta + (size_t)l * (size_t)hist_stride_b * NUM_HEADS;

    __shared__ float sk_s[HEAD_DIM], salpha_s[HEAD_DIM], sm_norm[4], s_partial[4][32];
    for (int b = 0; b < keep_count; ++b) {
        float kv = hk_base[(size_t)b * PROJ_DIM + (size_t)h * HEAD_DIM + tid];
        float ksq = warp_sum(kv * kv);
        if (lane == 0) sm_norm[warp] = ksq;
        __syncthreads();
        if (warp == 0) {
            float kt = warp_sum((lane < 4) ? sm_norm[lane] : 0.0f);
            if (lane == 0) sm_norm[0] = rsqrtf(fmaxf(kt, 1e-12f));
        }
        __syncthreads();
        sk_s[tid] = kv * sm_norm[0];
        float scaled = exp_a * (hd_base[(size_t)b * PROJ_DIM + (size_t)h * HEAD_DIM + tid] + dt_h[tid]);
        salpha_s[tid] = expf(RDA_GATE_LB * sigmoid_f32(scaled));
        __syncthreads();

        float pred_part = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) {
            float s_dec = s_col[i] * salpha_s[k0 + i];
            s_col[i] = s_dec;
            pred_part = fmaf(s_dec, sk_s[k0 + i], pred_part);
        }
        s_partial[warp][lane] = pred_part;
        __syncthreads();
        float pred = s_partial[0][lane] + s_partial[1][lane] + s_partial[2][lane] + s_partial[3][lane];

        float br = hb_base[(size_t)b * NUM_HEADS + h];
        float rd = hr_base[(size_t)b * NUM_HEADS + h];
        float beta = sigmoid_f32(br);
        float ratio = expf(logsigmoid_f32(br + rd) - logsigmoid_f32(br));
        float vv = hv_base[(size_t)b * PROJ_DIM + (size_t)h * HEAD_DIM + vd] * ratio;
        float upd = beta * (vv - pred);
        #pragma unroll 8
        for (int i = 0; i < 32; ++i) s_col[i] = fmaf(upd, sk_s[k0 + i], s_col[i]);
        __syncthreads();
    }
    #pragma unroll 8
    for (int i = 0; i < 32; ++i) S_dst[i * HEAD_DIM] = s_col[i];
}

// ============================================================================
// 5. Absorbed NoPE Gated MLA (7 layers): 576-dim Latent KV Cache (~8 KiB/tok BF16!)
// ============================================================================
__global__ void __launch_bounds__(256)
mla_q_norm_f16_kernel(
    const float* __restrict__ q_lat,          // [B, 576]
    const __nv_bfloat16* __restrict__ norm_w, // [576]
    __half* __restrict__ out_h) {             // [B, 576]
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    pdl_wait();

    const float* qb = q_lat + (size_t)b * Q_LORA_RANK;
    float sq = 0.0f;
    for (int i = tid; i < Q_LORA_RANK; i += 256) {
        float v = qb[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8], s_ir;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) s_ir = rsqrtf(tot * (1.0f / (float)Q_LORA_RANK) + MLA_LATENT_EPS);
    }
    __syncthreads();
    float ir = s_ir;
    __half* oh = out_h + (size_t)b * Q_LORA_RANK;
    for (int i = tid; i < Q_LORA_RANK; i += 256) {
        oh[i] = __float2half(qb[i] * ir * __bfloat162float(norm_w[i]));
    }
    pdl_trigger();
}

// RMSNorm(kv_lat[512], eps=1e-6) + Store (c_kv[512], k_pe[64]) into latent KV cache (BF16 or FP8)!
__global__ void __launch_bounds__(256)
mla_kv_norm_store_kernel(
    const float* __restrict__ kv_full,        // [B, 576] = [kv_lat(512), k_pe(64)]
    const __nv_bfloat16* __restrict__ norm_w, // [512]
    void* __restrict__ kv_cache,              // [cap, 576] BF16 or FP8
    float* __restrict__ kv_scale,             // [cap] FP32 (FP8 only)
    int kv_fmt,                               // 0=BF16, 1=FP8
    int kv_cap,
    const int32_t* __restrict__ d_pos) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int warp = tid >> 5;
    pdl_wait();

    int pos = *d_pos + b;
    if (pos < 0 || pos >= kv_cap) { pdl_trigger(); return; }

    const float* src = kv_full + (size_t)b * (KV_LORA_RANK + QK_PE_DIM);
    float v0 = src[tid];
    float v1 = src[tid + 256];
    float sq = warp_sum(v0 * v0 + v1 * v1);
    __shared__ float sm[8], s_ir, s_inv;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) s_ir = rsqrtf(tot * (1.0f / (float)KV_LORA_RANK) + MLA_LATENT_EPS);
    }
    __syncthreads();
    float ir = s_ir;
    float c0 = v0 * ir * __bfloat162float(norm_w[tid]);
    float c1 = v1 * ir * __bfloat162float(norm_w[tid + 256]);
    float pe = (tid < QK_PE_DIM) ? src[KV_LORA_RANK + tid] : 0.0f;

    constexpr int LAT_STRIDE = KV_LORA_RANK + QK_PE_DIM; // 576
    if (kv_fmt == 0) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(kv_cache) + (size_t)pos * LAT_STRIDE;
        dst[tid] = __float2bfloat16(c0);
        dst[tid + 256] = __float2bfloat16(c1);
        if (tid < QK_PE_DIM) dst[KV_LORA_RANK + tid] = __float2bfloat16(pe);
    } else {
        float mx = fmaxf(fabsf(c0), fabsf(c1));
        if (tid < QK_PE_DIM) mx = fmaxf(mx, fabsf(pe));
        mx = warp_max(mx);
        if (lane == 0) sm[warp] = mx;
        __syncthreads();
        if (warp == 0) {
            float gm = warp_max((lane < 8) ? sm[lane] : 0.0f);
            if (lane == 0) {
                float sc = fmaxf(gm / 448.0f, 1e-8f);
                kv_scale[pos] = sc;
                s_inv = 1.0f / sc;
            }
        }
        __syncthreads();
        float inv = s_inv;
        uint8_t* dst = reinterpret_cast<uint8_t*>(kv_cache) + (size_t)pos * LAT_STRIDE;
        dst[tid] = __nv_fp8_e4m3(c0 * inv).__x;
        dst[tid + 256] = __nv_fp8_e4m3(c1 * inv).__x;
        if (tid < QK_PE_DIM) dst[KV_LORA_RANK + tid] = __nv_fp8_e4m3(pe * inv).__x;
    }
    pdl_trigger();
}

// Q Absorption: q_abs[b, h, 512] = W_UK_T[h, 512, 128] @ q_nope[b, h, 128]
// Grid = (NUM_HEADS=40, 64, B), 128 threads -> 8 latent cols/CTA, 16 threads/col (128/16 = 8 exact!)
__global__ void __launch_bounds__(128)
mla_q_absorb_kernel(
    const float* __restrict__ q_full,        // [B, 40, 192]
    const __nv_bfloat16* __restrict__ w_uk_t,// [40, 512, 128]
    float* __restrict__ q_abs) {             // [B, 40, 512]
    int h = blockIdx.x;
    int hw = threadIdx.x >> 4;   // 0..7
    int lane = threadIdx.x & 15; // 0..15
    int col = blockIdx.y * 8 + hw;
    int b = blockIdx.z;
    pdl_wait();

    const float* qn = q_full + ((size_t)b * NUM_HEADS + h) * Q_HEAD_DIM;
    const __nv_bfloat16* wr = w_uk_t + ((size_t)h * KV_LORA_RANK + col) * QK_NOPE_DIM;

    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
    const float4* q4 = reinterpret_cast<const float4*>(qn);
    uint4 w8 = __ldg(w4 + lane);
    float4 q0 = q4[lane * 2 + 0];
    float4 q1 = q4[lane * 2 + 1];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
    float2 f0 = __bfloat1622float2(wb[0]), f1 = __bfloat1622float2(wb[1]);
    float2 f2 = __bfloat1622float2(wb[2]), f3 = __bfloat1622float2(wb[3]);
    float acc = fmaf(f0.x, q0.x, fmaf(f0.y, q0.y, fmaf(f1.x, q0.z, fmaf(f1.y, q0.w,
                fmaf(f2.x, q1.x, fmaf(f2.y, q1.y, fmaf(f3.x, q1.z, f3.y * q1.w)))))));
    float s = half_warp_sum(acc);
    if (lane == 0) q_abs[((size_t)b * NUM_HEADS + h) * KV_LORA_RANK + col] = s;
    pdl_trigger();
}

// Absorbed MLA Split-K Stage 1: grid = (MLA_SPLIT_K=32, NUM_HEADS/4=10, B), 128 threads (4 warps)
// Reads each 576-dim latent KV vector ONCE and scores 4 query heads in registers (4x less HBM!)
__global__ void __launch_bounds__(128)
mla_attn_splitk_kernel(
    const float* __restrict__ q_abs,    // [bs, 40, 512]
    const float* __restrict__ q_full,   // [bs, 40, 192] (last 64 = q_pe)
    const void* __restrict__ kv_cache,  // [cap, 576] BF16 or FP8
    const float* __restrict__ kv_scale, // [cap] FP32 (FP8 only)
    int kv_fmt,
    float* __restrict__ split_buf,      // [bs, 40, MLA_SPLIT_K, 516] (512 + m + l)
    const int32_t* __restrict__ d_pos,
    int b_base) {
    int sp = blockIdx.x;
    int hg = blockIdx.y; // 0..9 (4 heads per CTA!)
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    pdl_wait();

    int qpos = *d_pos + b_base + b;
    int seq_len = qpos + 1;
    int chunk = (seq_len + MLA_SPLIT_K - 1) / MLA_SPLIT_K;
    int t0 = sp * chunk;
    int t1 = min(seq_len, t0 + chunk);

    if (t0 >= t1) {
        if (tid < 4) {
            int h = hg * 4 + tid;
            float* out_sp = split_buf + (((size_t)b * NUM_HEADS + h) * MLA_SPLIT_K + sp) * (KV_LORA_RANK + 4);
            out_sp[KV_LORA_RANK] = -1e30f;
            out_sp[KV_LORA_RANK + 1] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // Each lane owns 16 dims of c_kv (4 float4s: lane*16..lane*16+15) and 2 dims of k_pe (lane*2..lane*2+1)!
    float4 qa[4][4];
    float2 qp[4];
    float m[4], l[4];
    float4 acc[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int h = hg * 4 + g;
        const float4* qap = reinterpret_cast<const float4*>(q_abs + ((size_t)b * NUM_HEADS + h) * KV_LORA_RANK + lane * 16);
        qa[g][0] = qap[0]; qa[g][1] = qap[1]; qa[g][2] = qap[2]; qa[g][3] = qap[3];
        qp[g] = *reinterpret_cast<const float2*>(q_full + ((size_t)b * NUM_HEADS + h) * Q_HEAD_DIM + QK_NOPE_DIM + lane * 2);
        m[g] = -1e30f;
        l[g] = 0.0f;
        acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    constexpr int LAT_STRIDE = KV_LORA_RANK + QK_PE_DIM; // 576
    for (int t = t0 + warp; t < t1; t += 4) {
        float4 ck[4];
        float2 kp;
        if (kv_fmt == 0) {
            const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(kv_cache) + (size_t)t * LAT_STRIDE;
            const uint4* c8 = reinterpret_cast<const uint4*>(row + lane * 16);
            uint4 r0 = __ldg(c8), r1 = __ldg(c8 + 1);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            float2 f0 = __bfloat1622float2(b0[0]), f1 = __bfloat1622float2(b0[1]);
            float2 f2 = __bfloat1622float2(b0[2]), f3 = __bfloat1622float2(b0[3]);
            float2 f4 = __bfloat1622float2(b1[0]), f5 = __bfloat1622float2(b1[1]);
            float2 f6 = __bfloat1622float2(b1[2]), f7 = __bfloat1622float2(b1[3]);
            ck[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
            ck[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            ck[2] = make_float4(f4.x, f4.y, f5.x, f5.y);
            ck[3] = make_float4(f6.x, f6.y, f7.x, f7.y);
            __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(row + KV_LORA_RANK + lane * 2);
            kp = __bfloat1622float2(p2);
        } else {
            const uint8_t* row = reinterpret_cast<const uint8_t*>(kv_cache) + (size_t)t * LAT_STRIDE;
            float sc = __ldg(kv_scale + t);
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(row + lane * 16));
            auto dec4 = [&](uint32_t w) -> float4 {
                float2 a = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(w & 0xFFFFu)));
                float2 b2 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(w >> 16)));
                return make_float4(a.x * sc, a.y * sc, b2.x * sc, b2.y * sc);
            };
            ck[0] = dec4(raw.x); ck[1] = dec4(raw.y); ck[2] = dec4(raw.z); ck[3] = dec4(raw.w);
            uint16_t p16 = *reinterpret_cast<const uint16_t*>(row + KV_LORA_RANK + lane * 2);
            float2 pf = __half22float2(cvt_e4m3x2_to_half2(p16));
            kp = make_float2(pf.x * sc, pf.y * sc);
        }

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float dot = fmaf(qp[g].x, kp.x, qp[g].y * kp.y);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                dot = fmaf(qa[g][u].x, ck[u].x, fmaf(qa[g][u].y, ck[u].y,
                      fmaf(qa[g][u].z, ck[u].z, fmaf(qa[g][u].w, ck[u].w, dot))));
            }
            float score = warp_sum(dot) * MLA_SCALE;
            float mn = fmaxf(m[g], score);
            float al = expf(m[g] - mn);
            float p = expf(score - mn);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc[g][u].x = fmaf(acc[g][u].x, al, p * ck[u].x);
                acc[g][u].y = fmaf(acc[g][u].y, al, p * ck[u].y);
                acc[g][u].z = fmaf(acc[g][u].z, al, p * ck[u].z);
                acc[g][u].w = fmaf(acc[g][u].w, al, p * ck[u].w);
            }
            l[g] = l[g] * al + p;
            m[g] = mn;
        }
    }

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][KV_LORA_RANK];
    for (int g = 0; g < 4; ++g) {
        if (lane == 0) { sm_m[warp] = m[g]; sm_l[warp] = l[g]; }
        float4* dst_s = reinterpret_cast<float4*>(&sm_o[warp][lane * 16]);
        dst_s[0] = acc[g][0]; dst_s[1] = acc[g][1]; dst_s[2] = acc[g][2]; dst_s[3] = acc[g][3];
        __syncthreads();
        if (warp == 0) {
            float gm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float gl = 0.0f;
            float4 go[4];
            go[0] = go[1] = go[2] = go[3] = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sm_l[w] > 0.0f) {
                    float sc = expf(sm_m[w] - gm);
                    gl += sm_l[w] * sc;
                    const float4* wo = reinterpret_cast<const float4*>(&sm_o[w][lane * 16]);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        go[u].x = fmaf(wo[u].x, sc, go[u].x);
                        go[u].y = fmaf(wo[u].y, sc, go[u].y);
                        go[u].z = fmaf(wo[u].z, sc, go[u].z);
                        go[u].w = fmaf(wo[u].w, sc, go[u].w);
                    }
                }
            }
            int h = hg * 4 + g;
            float* out_sp = split_buf + (((size_t)b * NUM_HEADS + h) * MLA_SPLIT_K + sp) * (KV_LORA_RANK + 4);
            float4* out4 = reinterpret_cast<float4*>(out_sp + lane * 16);
            out4[0] = go[0]; out4[1] = go[1]; out4[2] = go[2]; out4[3] = go[3];
            if (lane == 0) { out_sp[KV_LORA_RANK] = gm; out_sp[KV_LORA_RANK + 1] = gl; }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// Absorbed MLA Split-K Reduce: grid = (NUM_HEADS=40, B), 256 threads -> outputs o_lat[B, 40, 512]
__global__ void __launch_bounds__(256)
mla_attn_reduce_kernel(
    const float* __restrict__ split_buf, // [B, 40, MLA_SPLIT_K, 516]
    float* __restrict__ o_lat) {         // [B, 40, 512]
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    pdl_wait();

    const float* base = split_buf + ((size_t)b * NUM_HEADS + h) * MLA_SPLIT_K * (KV_LORA_RANK + 4);
    __shared__ float sm_m[MLA_SPLIT_K], sm_l[MLA_SPLIT_K], s_inv_l;
    if (tid < MLA_SPLIT_K) {
        sm_m[tid] = base[tid * (KV_LORA_RANK + 4) + KV_LORA_RANK];
        sm_l[tid] = base[tid * (KV_LORA_RANK + 4) + KV_LORA_RANK + 1];
    }
    __syncthreads();
    if (tid == 0) {
        float gm = -1e30f;
        for (int s = 0; s < MLA_SPLIT_K; ++s) gm = fmaxf(gm, sm_m[s]);
        float gl = 0.0f;
        for (int s = 0; s < MLA_SPLIT_K; ++s) {
            if (sm_l[s] > 0.0f) {
                float sc = expf(sm_m[s] - gm);
                gl += sm_l[s] * sc;
                sm_m[s] = sc;
            } else {
                sm_m[s] = 0.0f;
            }
        }
        s_inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < MLA_SPLIT_K; ++s) {
        float sc = sm_m[s];
        if (sc > 0.0f) {
            const float* sp = base + s * (KV_LORA_RANK + 4);
            a0 = fmaf(sp[tid], sc, a0);
            a1 = fmaf(sp[tid + 256], sc, a1);
        }
    }
    float inv = s_inv_l;
    float* dst = o_lat + ((size_t)b * NUM_HEADS + h) * KV_LORA_RANK;
    dst[tid] = a0 * inv;
    dst[tid + 256] = a1 * inv;
    pdl_trigger();
}

// Project o_lat[B, 40, 512] through W_UV[40, 128, 512] + fuse sigmoid(g) -> FP16 attn_out[B, 5120]!
// Grid = (NUM_HEADS=40, 32, B), 128 threads -> 4 rows/CTA (1 warp/row, 512/32 = 16 exact!)
__global__ void __launch_bounds__(128)
mla_v_proj_gate_f16_kernel(
    const float* __restrict__ o_lat,         // [B, 40, 512]
    const __nv_bfloat16* __restrict__ w_uv,  // [40, 128, 512]
    const float* __restrict__ gate_in,       // [B, 5120]
    __half* __restrict__ out_h) {            // [B, 5120]
    int h = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.y * 4 + warp; // 0..127
    int b = blockIdx.z;
    pdl_wait();

    const float4* op = reinterpret_cast<const float4*>(o_lat + ((size_t)b * NUM_HEADS + h) * KV_LORA_RANK);
    const uint4* wp = reinterpret_cast<const uint4*>(w_uv + ((size_t)h * V_HEAD_DIM + row) * KV_LORA_RANK);
    float acc = 0.0f;
    // 512 / 8 = 64 uint4s -> 2 iters per 32 lanes!
    #pragma unroll
    for (int blk = lane; blk < (KV_LORA_RANK >> 3); blk += 32) {
        uint4 w8 = __ldg(wp + blk);
        float4 o0 = op[blk * 2 + 0];
        float4 o1 = op[blk * 2 + 1];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 f0 = __bfloat1622float2(wb[0]), f1 = __bfloat1622float2(wb[1]);
        float2 f2 = __bfloat1622float2(wb[2]), f3 = __bfloat1622float2(wb[3]);
        acc = fmaf(f0.x, o0.x, fmaf(f0.y, o0.y, fmaf(f1.x, o0.z, fmaf(f1.y, o0.w,
              fmaf(f2.x, o1.x, fmaf(f2.y, o1.y, fmaf(f3.x, o1.z, fmaf(f3.y, o1.w, acc))))))));
    }
    float v = warp_sum(acc);
    if (lane == 0) {
        size_t off = (size_t)b * PROJ_DIM + (size_t)h * V_HEAD_DIM + row;
        float g = gate_in[off];
        out_h[off] = __float2half(v * sigmoid_f32(g));
    }
    pdl_trigger();
}

// ============================================================================
// 6. SiTU-GLU Activation & 128-Expert Top-6 Sigmoid MXFP8 MoE
// ============================================================================
__global__ void situ_glu_f16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__ out_h,
    size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out_h[i] = __float2half(situ_glu_f32(gate[i], up[i]));
}

__global__ void add_vec_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// Sigmoid Router Stage 1 (128 CTAs x 96 threads, 320/96 -> exact!) + Stage 2 Top-6 Renormalized!
template <int B_CONST>
__global__ void __launch_bounds__(128)
moe_router_proj_batched_kernel(
    const __half* __restrict__ x_h,
    const __nv_bfloat16* __restrict__ gate_w, // [128, 2560]
    float* __restrict__ router_logits) {      // [B_CONST, 128]
    int e = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    int lane = tid & 31;
    int warp = tid >> 5;
    pdl_wait();

    const uint4* wr = reinterpret_cast<const uint4*>(gate_w + (size_t)e * H);
    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    // 2560 / 8 = 320 uint4s
    for (int blk = tid; blk < (H >> 3); blk += 128) {
        uint4 w8 = ld_stream_u4(wr + blk);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
        float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
        int koff = blk << 3;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            uint4 x8 = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * H + koff));
            const __half2* xb = reinterpret_cast<const __half2*>(&x8);
            float2 x0 = __half22float2(xb[0]), x1 = __half22float2(xb[1]);
            float2 x2 = __half22float2(xb[2]), x3 = __half22float2(xb[3]);
            acc[b] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                     fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[b]))))))));
        }
    }
    __shared__ float sm[4][B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]);
        if (lane == 0) sm[warp][b] = s;
    }
    __syncthreads();
    if (tid < B_CONST) {
        router_logits[(size_t)tid * NUM_EXPERTS + e] = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(128)
moe_router_proj_general_kernel(
    const __half* __restrict__ x_h,
    const __nv_bfloat16* __restrict__ gate_w,
    float* __restrict__ router_logits) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 4 + warp;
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
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
              fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc))))))));
    }
    float s = warp_sum(acc);
    if (lane == 0) router_logits[(size_t)b * NUM_EXPERTS + e] = s;
}

__global__ void __launch_bounds__(128)
moe_router_top6_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ gate_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    pdl_wait();

    float logit = router_logits[(size_t)b * NUM_EXPERTS + tid];
    float sc = sigmoid_f32(logit);
    float biased = sc + __ldg(gate_bias + tid);

    __shared__ float s_cand_b[32], s_cand_sc[32];
    __shared__ int32_t s_cand_e[32];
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

    if (warp == 0) {
        bool valid = (lane < 4 * TOP_K); // 24 candidates!
        float cb = valid ? s_cand_b[lane] : -1e30f;
        float csc = valid ? s_cand_sc[lane] : 0.0f;
        int ce = valid ? s_cand_e[lane] : 0;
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
            float inv = 1.0f / (wsum + 1e-20f);
            #pragma unroll
            for (int k = 0; k < TOP_K; ++k) {
                topk_ids[b * TOP_K + k] = sel_e[k];
                topk_weights[b * TOP_K + k] = sel_sc[k] * inv;
            }
        }
    }
    pdl_trigger();
}

// Compact active-expert grouping for B >= 2
__global__ void __launch_bounds__(128)
moe_group_tokens_kernel(
    const int32_t* __restrict__ topk_ids,
    int total_pairs,
    int32_t* __restrict__ exp_offsets,  // [0..128]=offsets, [129]=num_active, [130..257]=active_experts
    int32_t* __restrict__ sorted_pairs,
    float* __restrict__ y_out,
    int total_y_elems,
    int do_zero_y) {
    pdl_wait();
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ int32_t s_ids[64], w_sum_cnt[4], w_sum_act[4];

    if (do_zero_y) {
        float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4* y4 = reinterpret_cast<float4*>(y_out);
        for (int i = tid; i < (total_y_elems >> 2); i += 128) y4[i] = z4;
    }

    int cnt = 0;
    if (total_pairs <= 64) {
        if (tid < total_pairs) s_ids[tid] = topk_ids[tid];
        __syncthreads();
        for (int i = 0; i < total_pairs; ++i) if (s_ids[i] == tid) cnt++;
    } else {
        for (int i = 0; i < total_pairs; ++i) if (topk_ids[i] == tid) cnt++;
    }

    int act = (cnt > 0) ? 1 : 0;
    int p_cnt = cnt, p_act = act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xffffffffu, p_cnt, off);
        int va = __shfl_up_sync(0xffffffffu, p_act, off);
        if (lane >= off) { p_cnt += vc; p_act += va; }
    }
    if (lane == 31) { w_sum_cnt[warp] = p_cnt; w_sum_act[warp] = p_act; }
    __syncthreads();
    int w_bc = 0, w_ba = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (w < warp) { w_bc += w_sum_cnt[w]; w_ba += w_sum_act[w]; }
    int excl_cnt = w_bc + p_cnt - cnt;
    int excl_act = w_ba + p_act - act;
    exp_offsets[tid] = excl_cnt;
    if (act) exp_offsets[130 + excl_act] = tid;
    if (tid == 127) {
        exp_offsets[NUM_EXPERTS] = w_bc + p_cnt;
        exp_offsets[129] = w_ba + p_act;
    }
    int wp = excl_cnt;
    if (total_pairs <= 64) {
        for (int i = 0; i < total_pairs; ++i) if (s_ids[i] == tid) sorted_pairs[wp++] = i;
    } else {
        for (int i = 0; i < total_pairs; ++i) if (topk_ids[i] == tid) sorted_pairs[wp++] = i;
    }
    pdl_trigger();
}

// Zero-Tail-Waste B=1 MXFP8 MoE w13: 8 threads/row, 16 rows/CTA, 80/8 = 10 EXACT iters, fused SiTU-GLU!
__global__ void __launch_bounds__(128)
moe_mxfp8_w13_b1_kernel(
    const uint8_t* __restrict__ w13_data,   // [128, 2176, 2560] interleaved (2*j=gate, 2*j+1=up)
    const uint8_t* __restrict__ w13_scales, // [128, 2176, 80]
    const __half* __restrict__ x_h,         // [2560]
    const int32_t* __restrict__ topk_ids,   // [6]
    __half* __restrict__ inter_h) {         // [6, 1088]
    int qw = threadIdx.x >> 3;  // 0..15
    int lane = threadIdx.x & 7; // 0..7 (80/8 = 10 exact!)
    int j = blockIdx.x * 16 + qw;
    int k = blockIdx.y; // 0..5
    if (j >= MOE_INTER) return;
    pdl_wait();

    int e = topk_ids[k];
    constexpr size_t EXP_D = (size_t)(2 * MOE_INTER) * H;
    constexpr size_t EXP_S = (size_t)(2 * MOE_INTER) * (H >> 5);
    const uint4* g_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_D + (size_t)(2 * j) * H);
    const uint8_t* gs = w13_scales + (size_t)e * EXP_S + (size_t)(2 * j) * (H >> 5);
    const uint4* u_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_D + (size_t)(2 * j + 1) * H);
    const uint8_t* us = w13_scales + (size_t)e * EXP_S + (size_t)(2 * j + 1) * (H >> 5);

    float ag = 0.0f, au = 0.0f;
    #pragma unroll
    for (int blk = lane; blk < (H >> 5); blk += 8) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (blk << 5));
        uint4 gw0 = ld_stream_u4(g_row + blk * 2), gw1 = ld_stream_u4(g_row + blk * 2 + 1);
        float gsc = ue8m0_to_float(ld_scale_u8(gs + blk));
        ag = fmaf(dot_e4m3x8_f32(gw0, x4) + dot_e4m3x8_f32(gw1, x4 + 2), gsc, ag);
        uint4 uw0 = ld_stream_u4(u_row + blk * 2), uw1 = ld_stream_u4(u_row + blk * 2 + 1);
        float usc = ue8m0_to_float(ld_scale_u8(us + blk));
        au = fmaf(dot_e4m3x8_f32(uw0, x4) + dot_e4m3x8_f32(uw1, x4 + 2), usc, au);
    }
    float g = quarter_warp_sum(ag);
    float u = quarter_warp_sum(au);
    if (lane == 0) inter_h[(size_t)k * MOE_INTER + j] = __float2half(situ_glu_f32(g, u));
    pdl_trigger();
}

// Expert-deduplicated MXFP8 w13 for B >= 2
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
    if (slot >= exp_offsets[129]) return;
    int qw = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int j = blockIdx.x * 16 + qw;
    if (j >= MOE_INTER) return;

    int e = exp_offsets[130 + slot];
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    constexpr size_t EXP_D = (size_t)(2 * MOE_INTER) * H;
    constexpr size_t EXP_S = (size_t)(2 * MOE_INTER) * (H >> 5);
    const uint4* g_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_D + (size_t)(2 * j) * H);
    const uint8_t* gs = w13_scales + (size_t)e * EXP_S + (size_t)(2 * j) * (H >> 5);
    const uint4* u_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_D + (size_t)(2 * j + 1) * H);
    const uint8_t* us = w13_scales + (size_t)e * EXP_S + (size_t)(2 * j + 1) * (H >> 5);

    constexpr int TILE = 8;
    for (int t0 = start; t0 < end; t0 += TILE) {
        int n = min(TILE, end - t0);
        int pairs[TILE], toks[TILE];
        float ag[TILE], au[TILE];
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            pairs[t] = (t < n) ? sorted_pairs[t0 + t] : 0;
            toks[t] = pairs[t] / TOP_K;
            ag[t] = 0.0f; au[t] = 0.0f;
        }
        for (int blk = lane; blk < (H >> 5); blk += 8) {
            uint4 gw0 = ld_stream_u4(g_row + blk * 2), gw1 = ld_stream_u4(g_row + blk * 2 + 1);
            float gsc = ue8m0_to_float(ld_scale_u8(gs + blk));
            uint4 uw0 = ld_stream_u4(u_row + blk * 2), uw1 = ld_stream_u4(u_row + blk * 2 + 1);
            float usc = ue8m0_to_float(ld_scale_u8(us + blk));
            for (int t = 0; t < n; ++t) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)toks[t] * H + (blk << 5));
                ag[t] = fmaf(dot_e4m3x8_f32(gw0, x4) + dot_e4m3x8_f32(gw1, x4 + 2), gsc, ag[t]);
                au[t] = fmaf(dot_e4m3x8_f32(uw0, x4) + dot_e4m3x8_f32(uw1, x4 + 2), usc, au[t]);
            }
        }
        for (int t = 0; t < n; ++t) {
            float g = quarter_warp_sum(ag[t]);
            float u = quarter_warp_sum(au[t]);
            if (lane == 0) inter_h[(size_t)pairs[t] * MOE_INTER + j] = __float2half(situ_glu_f32(g, u));
        }
    }
    pdl_trigger();
}

// Deterministic MXFP8 w2 + Fused Shared Expert Residual Add (B=1..8, ZERO atomics!)
// 16 threads/row (8 rows/CTA), loops k=0..5 (34 blocks of 32); CACHE_L2=true uses grid=(B, H/8) + __ldg!
template <bool CACHE_L2>
__global__ void __launch_bounds__(128)
moe_mxfp8_w2_sum_add_shared_kernel(
    const uint8_t* __restrict__ w2_data,   // [128, 2560, 1088]
    const uint8_t* __restrict__ w2_scales, // [128, 2560, 34]
    const __half* __restrict__ inter_h,    // [B, 6, 1088]
    const int32_t* __restrict__ topk_ids,  // [B, 6]
    const float* __restrict__ topk_weights,// [B, 6]
    const float* __restrict__ shared_out,  // [B, 2560]
    float* __restrict__ y_out) {           // [B, 2560]
    int hw = threadIdx.x >> 4;   // 0..7 (8 rows/CTA)
    int lane = threadIdx.x & 15; // 0..15
    int row = (CACHE_L2 ? blockIdx.y : blockIdx.x) * 8 + hw;
    int b   = CACHE_L2 ? blockIdx.x : blockIdx.y;
    if (row >= H) return;
    pdl_wait();

    constexpr size_t EXP_D = (size_t)H * MOE_INTER;
    constexpr size_t EXP_S = (size_t)H * (MOE_INTER >> 5);
    constexpr int N_BLK = MOE_INTER >> 5; // 34

    float tot = 0.0f;
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        int pair = b * TOP_K + k;
        int e = topk_ids[pair];
        float rw = topk_weights[pair];
        const __half* ih = inter_h + (size_t)pair * MOE_INTER;
        const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_D + (size_t)row * MOE_INTER);
        const uint8_t* s_row = w2_scales + (size_t)e * EXP_S + (size_t)row * N_BLK;
        float acc = 0.0f;
        for (int blk = lane; blk < N_BLK; blk += 16) {
            uint4 w0 = CACHE_L2 ? __ldg(w_row + blk * 2) : ld_stream_u4(w_row + blk * 2);
            uint4 w1 = CACHE_L2 ? __ldg(w_row + blk * 2 + 1) : ld_stream_u4(w_row + blk * 2 + 1);
            float sc = ue8m0_to_float(CACHE_L2 ? __ldg(s_row + blk) : ld_scale_u8(s_row + blk));
            const uint4* x4 = reinterpret_cast<const uint4*>(ih + (blk << 5));
            acc = fmaf(dot_e4m3x8_f32(w0, x4) + dot_e4m3x8_f32(w1, x4 + 2), sc, acc);
        }
        tot = fmaf(half_warp_sum(acc), rw, tot);
    }
    if (lane == 0) {
        y_out[(size_t)b * H + row] = tot + shared_out[(size_t)b * H + row];
    }
    pdl_trigger();
}

// B=1 Flattened 7-Expert (6 Routed MXFP8 + 1 Shared FP8) w2 in ONE launch!
// 7 * 34 = 238 blocks of 32 -> 238/16 = 14.875 iters (99.2% warp efficiency vs 70.8%!) + 1 single half_warp_sum!
__global__ void __launch_bounds__(128)
moe_mxfp8_w2_fused_shared_b1_kernel(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scales,
    const __half* __restrict__ inter_h,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ sh_down_data,
    const float* __restrict__ sh_down_scales,
    const __half* __restrict__ sh_act_h,
    float* __restrict__ y_out) {
    int hw = threadIdx.x >> 4;   // 0..7
    int lane = threadIdx.x & 15; // 0..15
    int row = blockIdx.x * 8 + hw;
    if (row >= H) return;
    pdl_wait();

    __shared__ int32_t s_ids[TOP_K];
    __shared__ float s_w[TOP_K];
    if (threadIdx.x < TOP_K) {
        s_ids[threadIdx.x] = topk_ids[threadIdx.x];
        s_w[threadIdx.x] = topk_weights[threadIdx.x];
    }
    __syncthreads();

    constexpr size_t EXP_D = (size_t)H * MOE_INTER;
    constexpr size_t EXP_S = (size_t)H * (MOE_INTER >> 5);
    constexpr int N_BLK = MOE_INTER >> 5;       // 34
    constexpr int TOT_BLK = (TOP_K + 1) * N_BLK; // 238

    const uint4* sh_row = reinterpret_cast<const uint4*>(sh_down_data + (size_t)row * MOE_INTER);
    float sh_rsc = __ldg(sh_down_scales + row);

    float tot = 0.0f;
    for (int idx = lane; idx < TOT_BLK; idx += 16) {
        int slot = idx / N_BLK;
        int blk = idx - slot * N_BLK;
        if (slot < TOP_K) {
            int e = s_ids[slot];
            float rw = s_w[slot];
            const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_D + (size_t)row * MOE_INTER);
            const uint8_t* s_row = w2_scales + (size_t)e * EXP_S + (size_t)row * N_BLK;
            uint4 w0 = ld_stream_u4(w_row + blk * 2);
            uint4 w1 = ld_stream_u4(w_row + blk * 2 + 1);
            float sc = ue8m0_to_float(ld_scale_u8(s_row + blk)) * rw;
            const uint4* x4 = reinterpret_cast<const uint4*>(inter_h + (size_t)slot * MOE_INTER + (blk << 5));
            tot = fmaf(dot_e4m3x8_f32(w0, x4) + dot_e4m3x8_f32(w1, x4 + 2), sc, tot);
        } else {
            uint4 w0 = ld_stream_u4(sh_row + blk * 2);
            uint4 w1 = ld_stream_u4(sh_row + blk * 2 + 1);
            const uint4* x4 = reinterpret_cast<const uint4*>(sh_act_h + (blk << 5));
            tot = fmaf(dot_e4m3x8_f32(w0, x4) + dot_e4m3x8_f32(w1, x4 + 2), sh_rsc, tot);
        }
    }
    float res = half_warp_sum(tot);
    if (lane == 0) y_out[row] = res;
    pdl_trigger();
}

// Grouped MXFP8 w2 for prefill (B > 8)
__global__ void __launch_bounds__(128)
moe_mxfp8_w2_grouped_kernel(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scales,
    const __half* __restrict__ inter_h,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    float* __restrict__ y_out) {
    int slot = blockIdx.y;
    if (slot >= exp_offsets[129]) return;
    int hw = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int row = blockIdx.x * 8 + hw;
    if (row >= H) return;

    int e = exp_offsets[130 + slot];
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    constexpr size_t EXP_D = (size_t)H * MOE_INTER;
    constexpr size_t EXP_S = (size_t)H * (MOE_INTER >> 5);
    constexpr int N_BLK = MOE_INTER >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_D + (size_t)row * MOE_INTER);
    const uint8_t* s_row = w2_scales + (size_t)e * EXP_S + (size_t)row * N_BLK;

    constexpr int TILE = 8;
    for (int t0 = start; t0 < end; t0 += TILE) {
        int n = min(TILE, end - t0);
        int pairs[TILE]; float acc[TILE];
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            pairs[t] = (t < n) ? sorted_pairs[t0 + t] : 0;
            acc[t] = 0.0f;
        }
        for (int blk = lane; blk < N_BLK; blk += 16) {
            uint4 w0 = ld_stream_u4(w_row + blk * 2), w1 = ld_stream_u4(w_row + blk * 2 + 1);
            float sc = ue8m0_to_float(ld_scale_u8(s_row + blk));
            for (int t = 0; t < n; ++t) {
                const uint4* x4 = reinterpret_cast<const uint4*>(inter_h + (size_t)pairs[t] * MOE_INTER + (blk << 5));
                acc[t] = fmaf(dot_e4m3x8_f32(w0, x4) + dot_e4m3x8_f32(w1, x4 + 2), sc, acc[t]);
            }
        }
        for (int t = 0; t < n; ++t) {
            float v = half_warp_sum(acc[t]) * topk_weights[pairs[t]];
            if (lane == 0) atomicAdd(&y_out[(size_t)(pairs[t] / TOP_K) * H + row], v);
        }
    }
}

// ============================================================================
// 6b. Official ModelOpt NVFP4 128-Expert Top-6 MoE Kernels (B=1, B=2..8, B>8 TC!)
//     Interleaved w13 [128, 2176, H/2], scales [128, 2176, H/16], gscales [256] (2*e=gate, 2*e+1=up)
//     w2 [128, H, MOE_INTER/2], scales [128, H, MOE_INTER/16], gscales [128]
// ============================================================================
__device__ __forceinline__ float dot16_h2(const __half2 wh[8], const uint4* x4) {
    uint4 a = x4[0];
    uint4 b = x4[1];
    __half2 s = __hmul2(wh[0], *reinterpret_cast<const __half2*>(&a.x));
    s = __hfma2(wh[1], *reinterpret_cast<const __half2*>(&a.y), s);
    s = __hfma2(wh[2], *reinterpret_cast<const __half2*>(&a.z), s);
    s = __hfma2(wh[3], *reinterpret_cast<const __half2*>(&a.w), s);
    s = __hfma2(wh[4], *reinterpret_cast<const __half2*>(&b.x), s);
    s = __hfma2(wh[5], *reinterpret_cast<const __half2*>(&b.y), s);
    s = __hfma2(wh[6], *reinterpret_cast<const __half2*>(&b.z), s);
    s = __hfma2(wh[7], *reinterpret_cast<const __half2*>(&b.w), s);
    float2 f = __half22float2(s);
    return f.x + f.y;
}

__device__ __forceinline__ float dot_nvfp4_chunk32(uint4 w16, uint16_t sc16, const uint4* x4) {
    float2 scf = __half22float2(cvt_e4m3x2_to_half2(sc16));
    __half2 wh[8];
    cvt_e2m1x8_to_half2x4(w16.x, wh[0], wh[1], wh[2], wh[3]);
    cvt_e2m1x8_to_half2x4(w16.y, wh[4], wh[5], wh[6], wh[7]);
    float s = dot16_h2(wh, x4) * scf.x;
    cvt_e2m1x8_to_half2x4(w16.z, wh[0], wh[1], wh[2], wh[3]);
    cvt_e2m1x8_to_half2x4(w16.w, wh[4], wh[5], wh[6], wh[7]);
    return fmaf(dot16_h2(wh, x4 + 2), scf.y, s);
}

__device__ __forceinline__ void raon_mma_nvfp4_chunk32_2x(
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
    step8(raw0.x, raw1.x, s0_lo, s1_lo, xa0, xb0);
    step8(raw0.y, raw1.y, s0_lo, s1_lo, xa1, xb1);
    step8(raw0.z, raw1.z, s0_hi, s1_hi, xa2, xb2);
    step8(raw0.w, raw1.w, s0_hi, s1_hi, xa3, xb3);
}

// B=1 NVFP4 MoE w13: 8 threads/row, 16 rows/CTA, 80/8 = 10 EXACT iters, fused SiTU-GLU!
__global__ void __launch_bounds__(128)
moe_nvfp4_w13_b1_kernel(
    const uint8_t* __restrict__ w13_data,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_gscales,
    const __half* __restrict__ x_h,
    const int32_t* __restrict__ topk_ids,
    __half* __restrict__ inter_h) {
    int qw = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int j = blockIdx.x * 16 + qw;
    int k = blockIdx.y;
    if (j >= MOE_INTER) return;
    pdl_wait();

    int e = topk_ids[k];
    constexpr size_t EXP_D = (size_t)(2 * MOE_INTER) * (H >> 1);
    constexpr size_t EXP_S = (size_t)(2 * MOE_INTER) * (H >> 4);
    const uint4* g_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_D + (size_t)(2 * j) * (H >> 1));
    const uint16_t* gs = reinterpret_cast<const uint16_t*>(w13_scales + (size_t)e * EXP_S + (size_t)(2 * j) * (H >> 4));
    const uint4* u_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_D + (size_t)(2 * j + 1) * (H >> 1));
    const uint16_t* us = reinterpret_cast<const uint16_t*>(w13_scales + (size_t)e * EXP_S + (size_t)(2 * j + 1) * (H >> 4));
    float g_gs = __ldg(w13_gscales + 2 * e);
    float u_gs = __ldg(w13_gscales + 2 * e + 1);

    float ag = 0.0f, au = 0.0f;
    #pragma unroll
    for (int blk = lane; blk < (H >> 5); blk += 8) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (blk << 5));
        ag += dot_nvfp4_chunk32(ld_stream_u4(g_row + blk), ld_scale_u16(gs + blk), x4);
        au += dot_nvfp4_chunk32(ld_stream_u4(u_row + blk), ld_scale_u16(us + blk), x4);
    }
    float g = quarter_warp_sum(ag) * g_gs;
    float u = quarter_warp_sum(au) * u_gs;
    if (lane == 0) inter_h[(size_t)k * MOE_INTER + j] = __float2half(situ_glu_f32(g, u));
    pdl_trigger();
}

// B=2..8 Compact Active-Expert NVFP4 w13 (reads each active expert ONCE!)
__global__ void __launch_bounds__(128)
moe_nvfp4_w13_grouped_kernel(
    const uint8_t* __restrict__ w13_data,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_gscales,
    const __half* __restrict__ x_h,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    __half* __restrict__ inter_h) {
    pdl_wait();
    int slot = blockIdx.y;
    if (slot >= exp_offsets[129]) return;
    int qw = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int j = blockIdx.x * 16 + qw;
    if (j >= MOE_INTER) return;

    int e = exp_offsets[130 + slot];
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    constexpr size_t EXP_D = (size_t)(2 * MOE_INTER) * (H >> 1);
    constexpr size_t EXP_S = (size_t)(2 * MOE_INTER) * (H >> 4);
    const uint4* g_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_D + (size_t)(2 * j) * (H >> 1));
    const uint16_t* gs = reinterpret_cast<const uint16_t*>(w13_scales + (size_t)e * EXP_S + (size_t)(2 * j) * (H >> 4));
    const uint4* u_row = reinterpret_cast<const uint4*>(w13_data + (size_t)e * EXP_D + (size_t)(2 * j + 1) * (H >> 1));
    const uint16_t* us = reinterpret_cast<const uint16_t*>(w13_scales + (size_t)e * EXP_S + (size_t)(2 * j + 1) * (H >> 4));
    float g_gs = __ldg(w13_gscales + 2 * e);
    float u_gs = __ldg(w13_gscales + 2 * e + 1);

    constexpr int TILE = 8;
    for (int t0 = start; t0 < end; t0 += TILE) {
        int n = min(TILE, end - t0);
        int pairs[TILE], toks[TILE];
        float ag[TILE], au[TILE];
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            pairs[t] = (t < n) ? sorted_pairs[t0 + t] : 0;
            toks[t] = pairs[t] / TOP_K;
            ag[t] = 0.0f; au[t] = 0.0f;
        }
        for (int blk = lane; blk < (H >> 5); blk += 8) {
            uint4 gw = ld_stream_u4(g_row + blk);
            float2 gsc = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(gs + blk)));
            uint4 uw = ld_stream_u4(u_row + blk);
            float2 usc = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(us + blk)));
            __half2 g0[8], g1[8], u0[8], u1[8];
            cvt_e2m1x8_to_half2x4(gw.x, g0[0], g0[1], g0[2], g0[3]);
            cvt_e2m1x8_to_half2x4(gw.y, g0[4], g0[5], g0[6], g0[7]);
            cvt_e2m1x8_to_half2x4(gw.z, g1[0], g1[1], g1[2], g1[3]);
            cvt_e2m1x8_to_half2x4(gw.w, g1[4], g1[5], g1[6], g1[7]);
            cvt_e2m1x8_to_half2x4(uw.x, u0[0], u0[1], u0[2], u0[3]);
            cvt_e2m1x8_to_half2x4(uw.y, u0[4], u0[5], u0[6], u0[7]);
            cvt_e2m1x8_to_half2x4(uw.z, u1[0], u1[1], u1[2], u1[3]);
            cvt_e2m1x8_to_half2x4(uw.w, u1[4], u1[5], u1[6], u1[7]);
            for (int t = 0; t < n; ++t) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)toks[t] * H + (blk << 5));
                ag[t] = fmaf(dot16_h2(g0, x4), gsc.x, fmaf(dot16_h2(g1, x4 + 2), gsc.y, ag[t]));
                au[t] = fmaf(dot16_h2(u0, x4), usc.x, fmaf(dot16_h2(u1, x4 + 2), usc.y, au[t]));
            }
        }
        for (int t = 0; t < n; ++t) {
            float g = quarter_warp_sum(ag[t]) * g_gs;
            float u = quarter_warp_sum(au[t]) * u_gs;
            if (lane == 0) inter_h[(size_t)pairs[t] * MOE_INTER + j] = __float2half(situ_glu_f32(g, u));
        }
    }
    pdl_trigger();
}

// Deterministic NVFP4 w2 + Fused Shared Expert Residual Add (B=1..8, ZERO atomics!)
template <bool CACHE_L2>
__global__ void __launch_bounds__(128)
moe_nvfp4_w2_sum_add_shared_kernel(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_gscales,
    const __half* __restrict__ inter_h,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ shared_out,
    float* __restrict__ y_out) {
    int hw = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int row = (CACHE_L2 ? blockIdx.y : blockIdx.x) * 8 + hw;
    int b   = CACHE_L2 ? blockIdx.x : blockIdx.y;
    if (row >= H) return;
    pdl_wait();

    constexpr size_t EXP_D = (size_t)H * (MOE_INTER >> 1);
    constexpr size_t EXP_S = (size_t)H * (MOE_INTER >> 4);
    constexpr int N_BLK = MOE_INTER >> 5; // 34

    float tot = 0.0f;
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        int pair = b * TOP_K + k;
        int e = topk_ids[pair];
        float rw = topk_weights[pair] * __ldg(w2_gscales + e);
        const __half* ih = inter_h + (size_t)pair * MOE_INTER;
        const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_D + (size_t)row * (MOE_INTER >> 1));
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(w2_scales + (size_t)e * EXP_S + (size_t)row * (MOE_INTER >> 4));
        float acc = 0.0f;
        for (int blk = lane; blk < N_BLK; blk += 16) {
            uint4 w16 = CACHE_L2 ? __ldg(w_row + blk) : ld_stream_u4(w_row + blk);
            uint16_t sc16 = CACHE_L2 ? __ldg(s_row + blk) : ld_scale_u16(s_row + blk);
            const uint4* x4 = reinterpret_cast<const uint4*>(ih + (blk << 5));
            acc += dot_nvfp4_chunk32(w16, sc16, x4);
        }
        tot = fmaf(half_warp_sum(acc), rw, tot);
    }
    if (lane == 0) {
        y_out[(size_t)b * H + row] = tot + shared_out[(size_t)b * H + row];
    }
    pdl_trigger();
}

// Active-Expert Grouped NVFP4 w2 (B=2..8, mirrors moe_mxfp8_w2_grouped_kernel): reads each active
// expert's w2 ONCE per CTA, dequantizes w16 ONCE per (row, blk), atomically accumulates into y_out
// (pre-initialized with shared_out via D2D memcpy by the launcher).
__global__ void __launch_bounds__(128)
moe_nvfp4_w2_grouped_kernel(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_gscales,
    const __half* __restrict__ inter_h,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    float* __restrict__ y_out) {
  int slot = blockIdx.y;
  if (slot >= exp_offsets[129]) return;
  int hw = threadIdx.x >> 4;
  int lane = threadIdx.x & 15;
  int row = blockIdx.x * 8 + hw;
  if (row >= H) return;

  int e = exp_offsets[130 + slot];
  int start = exp_offsets[e];
  int end = exp_offsets[e + 1];
  constexpr size_t EXP_D = (size_t)H * (MOE_INTER >> 1);
  constexpr size_t EXP_S = (size_t)H * (MOE_INTER >> 4);
  constexpr int N_BLK = MOE_INTER >> 5; // 34
  const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_D + (size_t)row * (MOE_INTER >> 1));
  const uint16_t* s_row = reinterpret_cast<const uint16_t*>(w2_scales + (size_t)e * EXP_S + (size_t)row * (MOE_INTER >> 4));
  float e_gs = __ldg(w2_gscales + e);

  constexpr int TILE = 8;
  for (int t0 = start; t0 < end; t0 += TILE) {
    int n = min(TILE, end - t0);
    int pairs[TILE]; float acc[TILE];
    #pragma unroll
    for (int t = 0; t < TILE; ++t) {
      pairs[t] = (t < n) ? sorted_pairs[t0 + t] : 0;
      acc[t] = 0.0f;
    }
    for (int blk = lane; blk < N_BLK; blk += 16) {
      uint4 gw = ld_stream_u4(w_row + blk);
      float2 scf = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(s_row + blk)));
      __half2 wh[8], wh2[8];
      cvt_e2m1x8_to_half2x4(gw.x, wh[0], wh[1], wh[2], wh[3]);
      cvt_e2m1x8_to_half2x4(gw.y, wh[4], wh[5], wh[6], wh[7]);
      cvt_e2m1x8_to_half2x4(gw.z, wh2[0], wh2[1], wh2[2], wh2[3]);
      cvt_e2m1x8_to_half2x4(gw.w, wh2[4], wh2[5], wh2[6], wh2[7]);
      for (int t = 0; t < n; ++t) {
        const uint4* x4 = reinterpret_cast<const uint4*>(inter_h + (size_t)pairs[t] * MOE_INTER + (blk << 5));
        acc[t] = fmaf(dot16_h2(wh, x4), scf.x, fmaf(dot16_h2(wh2, x4 + 2), scf.y, acc[t]));
      }
    }
    for (int t = 0; t < n; ++t) {
      float v = half_warp_sum(acc[t]) * topk_weights[pairs[t]] * e_gs;
      if (lane == 0) atomicAdd(&y_out[(size_t)(pairs[t] / TOP_K) * H + row], v);
    }
  }
}

// B=1 Flattened 7-Expert (6 Routed NVFP4 + 1 Shared NVFP4) w2 in ONE launch!
// 7 * 34 = 238 blocks of 32 -> 238/16 = 14.875 iters (99.2% warp efficiency vs 70.8%!) + 1 single half_warp_sum!
__global__ void __launch_bounds__(128)
moe_nvfp4_w2_fused_shared_b1_kernel(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_gscales,
    const __half* __restrict__ inter_h,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ sh_down_data,
    const uint8_t* __restrict__ sh_down_scales,
    float sh_down_gscale,
    const __half* __restrict__ sh_act_h,
    float* __restrict__ y_out) {
  int hw = threadIdx.x >> 4;   // 0..7
  int lane = threadIdx.x & 15; // 0..15
  int row = blockIdx.x * 8 + hw;
  if (row >= H) return;
  pdl_wait();

  __shared__ int32_t s_ids[TOP_K];
  __shared__ float s_w[TOP_K];
  if (threadIdx.x < TOP_K) {
    s_ids[threadIdx.x] = topk_ids[threadIdx.x];
    s_w[threadIdx.x] = topk_weights[threadIdx.x];
  }
  __syncthreads();

  constexpr size_t EXP_D = (size_t)H * (MOE_INTER >> 1);
  constexpr size_t EXP_S = (size_t)H * (MOE_INTER >> 4);
  constexpr int N_BLK = MOE_INTER >> 5;        // 34
  constexpr int TOT_BLK = (TOP_K + 1) * N_BLK; // 238

  const uint4* sh_row = reinterpret_cast<const uint4*>(sh_down_data + (size_t)row * (MOE_INTER >> 1));
  const uint16_t* sh_scales = reinterpret_cast<const uint16_t*>(sh_down_scales + (size_t)row * (MOE_INTER >> 4));

  float tot = 0.0f;
  for (int idx = lane; idx < TOT_BLK; idx += 16) {
    int slot = idx / N_BLK;
    int blk = idx - slot * N_BLK;
    if (slot < TOP_K) {
      int e = s_ids[slot];
      float rw = s_w[slot] * __ldg(w2_gscales + e);
      const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_D + (size_t)row * (MOE_INTER >> 1));
      const uint16_t* s_row = reinterpret_cast<const uint16_t*>(w2_scales + (size_t)e * EXP_S + (size_t)row * (MOE_INTER >> 4));
      const uint4* x4 = reinterpret_cast<const uint4*>(inter_h + (size_t)slot * MOE_INTER + (blk << 5));
      tot = fmaf(dot_nvfp4_chunk32(ld_stream_u4(w_row + blk), ld_scale_u16(s_row + blk), x4), rw, tot);
    } else {
      const uint4* x4 = reinterpret_cast<const uint4*>(sh_act_h + (blk << 5));
      tot = fmaf(dot_nvfp4_chunk32(ld_stream_u4(sh_row + blk), ld_scale_u16(sh_scales + blk), x4), sh_down_gscale, tot);
    }
  }
  float res = half_warp_sum(tot);
  if (lane == 0) y_out[row] = res;
  pdl_trigger();
}

// Fused B=1 NVFP4 Gate + Up + SiTU-GLU -> FP16 (+ optional BF16 MoE router logits in the SAME launch!)
__global__ void __launch_bounds__(128)
fused_gate_up_situ_router_nvfp4_b1_kernel(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ sg, float g_gs,
    const uint8_t* __restrict__ wu, const uint8_t* __restrict__ su, float u_gs,
    const __nv_bfloat16* __restrict__ w_router, // optional [128, 2560]
    const __half* __restrict__ x_h,
    __half* __restrict__ act_h,
    float* __restrict__ router_logits,          // optional [128]
    int N_inter) {
  int hw = threadIdx.x >> 4;
  int lane = threadIdx.x & 15;
  int gid = blockIdx.x * 8 + hw;
  int total = N_inter + (w_router ? NUM_EXPERTS : 0);
  if (gid >= total) return;
  pdl_wait();

  if (gid < N_inter) {
    const uint4* wgr = reinterpret_cast<const uint4*>(wg + (size_t)gid * (H >> 1));
    const uint16_t* sgp = reinterpret_cast<const uint16_t*>(sg + (size_t)gid * (H >> 4));
    const uint4* wur = reinterpret_cast<const uint4*>(wu + (size_t)gid * (H >> 1));
    const uint16_t* sup = reinterpret_cast<const uint16_t*>(su + (size_t)gid * (H >> 4));
    float ag = 0.0f, au = 0.0f;
    #pragma unroll
    for (int blk = lane; blk < (H >> 5); blk += 16) {
      const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (blk << 5));
      ag += dot_nvfp4_chunk32(ld_stream_u4(wgr + blk), ld_scale_u16(sgp + blk), x4);
      au += dot_nvfp4_chunk32(ld_stream_u4(wur + blk), ld_scale_u16(sup + blk), x4);
    }
    float g = half_warp_sum(ag) * g_gs;
    float u = half_warp_sum(au) * u_gs;
    if (lane == 0) act_h[gid] = __float2half(situ_glu_f32(g, u));
  } else {
    int e = gid - N_inter;
    const uint4* wr = reinterpret_cast<const uint4*>(w_router + (size_t)e * H);
    float acc = 0.0f;
    for (int blk = lane; blk < (H >> 3); blk += 16) {
      uint4 w8 = ld_stream_u4(wr + blk);
      uint4 x8 = __ldg(reinterpret_cast<const uint4*>(x_h + (blk << 3)));
      const __nv_bfloat162* wbp = reinterpret_cast<const __nv_bfloat162*>(&w8);
      const __half2* xbp = reinterpret_cast<const __half2*>(&x8);
      float2 w0 = __bfloat1622float2(wbp[0]), x0 = __half22float2(xbp[0]);
      float2 w1 = __bfloat1622float2(wbp[1]), x1 = __half22float2(xbp[1]);
      float2 w2 = __bfloat1622float2(wbp[2]), x2 = __half22float2(xbp[2]);
      float2 w3 = __bfloat1622float2(wbp[3]), x3 = __half22float2(xbp[3]);
      acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
            fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc))))))));
    }
    float v = half_warp_sum(acc);
    if (lane == 0) router_logits[e] = v;
  }
  pdl_trigger();
}

// Blackwell Tensor Core (mma.m16n8k16) Grouped NVFP4 MoE w13 (B > 8, 4 warps = 128 threads, 80/16 = 5 EXACT iters!)
__global__ void __launch_bounds__(128)
moe_nvfp4_w13_grouped_tc_kernel(
    const uint8_t* __restrict__ w13_data,
    const uint8_t* __restrict__ w13_scales,
    const float* __restrict__ w13_gscales,
    const __half* __restrict__ x_h,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    __half* __restrict__ inter_h) {
    int slot = blockIdx.y;
    if (slot >= exp_offsets[129]) return;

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

    constexpr size_t EXP_D = (size_t)(2 * MOE_INTER) * (H >> 1);
    constexpr size_t EXP_S = (size_t)(2 * MOE_INTER) * (H >> 4);
    const uint8_t* e_data = w13_data + (size_t)e * EXP_D;
    const uint8_t* e_scale = w13_scales + (size_t)e * EXP_S;

    const uint4* wg0 = reinterpret_cast<const uint4*>(e_data + (size_t)(2 * j0) * (H >> 1));
    const uint4* wg1 = reinterpret_cast<const uint4*>(e_data + (size_t)(2 * j1) * (H >> 1));
    const uint16_t* sg0 = reinterpret_cast<const uint16_t*>(e_scale + (size_t)(2 * j0) * (H >> 4));
    const uint16_t* sg1 = reinterpret_cast<const uint16_t*>(e_scale + (size_t)(2 * j1) * (H >> 4));
    const uint4* wu0 = reinterpret_cast<const uint4*>(e_data + (size_t)(2 * j0 + 1) * (H >> 1));
    const uint4* wu1 = reinterpret_cast<const uint4*>(e_data + (size_t)(2 * j1 + 1) * (H >> 1));
    const uint16_t* su0 = reinterpret_cast<const uint16_t*>(e_scale + (size_t)(2 * j0 + 1) * (H >> 4));
    const uint16_t* su1 = reinterpret_cast<const uint16_t*>(e_scale + (size_t)(2 * j1 + 1) * (H >> 4));
    float g_gs = __ldg(w13_gscales + 2 * e);
    float u_gs = __ldg(w13_gscales + 2 * e + 1);

    __shared__ int32_t s_pairs[16], s_toks[16];
    __shared__ float sm_g[4][16][17], sm_u[4][16][17];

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
        for (int base_c = warp * 4; base_c < (H >> 5); base_c += 16) {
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
                uint4 r0 = ld_stream_u4(wg0 + c), r1 = ld_stream_u4(wg1 + c);
                __half2 hs0 = cvt_e4m3x2_to_half2(ld_scale_u16(sg0 + c));
                __half2 hs1 = cvt_e4m3x2_to_half2(ld_scale_u16(sg1 + c));
                raon_mma_nvfp4_chunk32_2x(dga0, dga1, dga2, dga3, dgb0, dgb1, dgb2, dgb3,
                    r0, r1, __low2half2(hs0), __high2half2(hs0), __low2half2(hs1), __high2half2(hs1),
                    xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, has_B);
            }
            {
                uint4 r0 = ld_stream_u4(wu0 + c), r1 = ld_stream_u4(wu1 + c);
                __half2 hs0 = cvt_e4m3x2_to_half2(ld_scale_u16(su0 + c));
                __half2 hs1 = cvt_e4m3x2_to_half2(ld_scale_u16(su1 + c));
                raon_mma_nvfp4_chunk32_2x(dua0, dua1, dua2, dua3, dub0, dub1, dub2, dub3,
                    r0, r1, __low2half2(hs0), __high2half2(hs0), __low2half2(hs1), __high2half2(hs1),
                    xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, has_B);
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
        for (int idx = tid; idx < total; idx += 128) {
            int t_loc = idx >> 4;
            int r_loc = idx & 15;
            float gv = (sm_g[0][r_loc][t_loc] + sm_g[1][r_loc][t_loc] + sm_g[2][r_loc][t_loc] + sm_g[3][r_loc][t_loc]) * g_gs;
            float uv = (sm_u[0][r_loc][t_loc] + sm_u[1][r_loc][t_loc] + sm_u[2][r_loc][t_loc] + sm_u[3][r_loc][t_loc]) * u_gs;
            inter_h[(size_t)s_pairs[t_loc] * MOE_INTER + (row_base + r_loc)] = __float2half(situ_glu_f32(gv, uv));
        }
        __syncthreads();
    }
}

// Blackwell Tensor Core (mma.m16n8k16) Grouped NVFP4 MoE w2 (B > 8, 4 warps = 128 threads)
__global__ void __launch_bounds__(128)
moe_nvfp4_w2_grouped_tc_kernel(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scales,
    const float* __restrict__ w2_gscales,
    const __half* __restrict__ inter_h,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    float* __restrict__ y_out) {
    int slot = blockIdx.y;
    if (slot >= exp_offsets[129]) return;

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

    constexpr size_t EXP_D = (size_t)H * (MOE_INTER >> 1);
    constexpr size_t EXP_S = (size_t)H * (MOE_INTER >> 4);
    constexpr int N_BLK = MOE_INTER >> 5; // 34
    const uint4* w0 = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_D + (size_t)r0 * (MOE_INTER >> 1));
    const uint4* w1 = reinterpret_cast<const uint4*>(w2_data + (size_t)e * EXP_D + (size_t)r1 * (MOE_INTER >> 1));
    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(w2_scales + (size_t)e * EXP_S + (size_t)r0 * (MOE_INTER >> 4));
    const uint16_t* s1 = reinterpret_cast<const uint16_t*>(w2_scales + (size_t)e * EXP_S + (size_t)r1 * (MOE_INTER >> 4));
    float gs = __ldg(w2_gscales + e);

    __shared__ int32_t s_pairs[16], s_toks[16];
    __shared__ float s_rw[16];
    __shared__ float sm[4][16][17];

    for (int t0 = start; t0 < end; t0 += 16) {
        int n = min(16, end - t0);
        if (tid < n) {
            int p = sorted_pairs[t0 + tid];
            s_pairs[tid] = p;
            s_toks[tid] = p / TOP_K;
            s_rw[tid] = topk_weights[p] * gs;
        }
        __syncthreads();

        bool has_B = (n > 8);
        int pairA = (g < n) ? s_pairs[g] : -1;
        int pairB = (g + 8 < n) ? s_pairs[g + 8] : -1;

        float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
        float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;

        #pragma unroll 1
        for (int base_c = warp * 4; base_c < N_BLK; base_c += 16) {
            int c = base_c + t;
            bool vc = (c < N_BLK);
            uint4 xa0 = make_uint4(0u, 0u, 0u, 0u), xa1 = xa0, xa2 = xa0, xa3 = xa0;
            uint4 xb0 = xa0, xb1 = xa0, xb2 = xa0, xb3 = xa0;
            if (pairA >= 0 && vc) {
                const uint4* xp = reinterpret_cast<const uint4*>(inter_h + (size_t)pairA * MOE_INTER + (c << 5));
                xa0 = __ldg(xp + 0); xa1 = __ldg(xp + 1); xa2 = __ldg(xp + 2); xa3 = __ldg(xp + 3);
            }
            if (pairB >= 0 && vc) {
                const uint4* xp = reinterpret_cast<const uint4*>(inter_h + (size_t)pairB * MOE_INTER + (c << 5));
                xb0 = __ldg(xp + 0); xb1 = __ldg(xp + 1); xb2 = __ldg(xp + 2); xb3 = __ldg(xp + 3);
            }
            uint4 rw0 = vc ? ld_stream_u4(w0 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 rw1 = vc ? ld_stream_u4(w1 + c) : make_uint4(0u, 0u, 0u, 0u);
            __half2 hs0 = vc ? cvt_e4m3x2_to_half2(ld_scale_u16(s0 + c)) : __float2half2_rn(0.0f);
            __half2 hs1 = vc ? cvt_e4m3x2_to_half2(ld_scale_u16(s1 + c)) : __float2half2_rn(0.0f);
            raon_mma_nvfp4_chunk32_2x(da0, da1, da2, da3, db0, db1, db2, db3,
                rw0, rw1, __low2half2(hs0), __high2half2(hs0), __low2half2(hs1), __high2half2(hs1),
                xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, has_B);
        }

        sm[warp][g][t * 2 + 0] = da0; sm[warp][g][t * 2 + 1] = da1;
        sm[warp][g + 8][t * 2 + 0] = da2; sm[warp][g + 8][t * 2 + 1] = da3;
        if (has_B) {
            sm[warp][g][8 + t * 2 + 0] = db0; sm[warp][g][8 + t * 2 + 1] = db1;
            sm[warp][g + 8][8 + t * 2 + 0] = db2; sm[warp][g + 8][8 + t * 2 + 1] = db3;
        }
        __syncthreads();

        int total = n * 16;
        for (int idx = tid; idx < total; idx += 128) {
            int t_loc = idx >> 4;
            int r_loc = idx & 15;
            float v = (sm[0][r_loc][t_loc] + sm[1][r_loc][t_loc] + sm[2][r_loc][t_loc] + sm[3][r_loc][t_loc]) * s_rw[t_loc];
            atomicAdd(&y_out[(size_t)s_toks[t_loc] * H + (row_base + r_loc)], v);
        }
        __syncthreads();
    }
}

// Native MXFP8 (UE8M0 block-32) LM Head for Raon-1-mini-nvfp4 (B=1 & B=2..8 TC!)
template <bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
lm_head_mxfp8_b1_kernel(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales, // [VOCAB, 80] UE8M0
    const __half* __restrict__ x_h,
    const uint8_t* __restrict__ seen_mask,
    const float* __restrict__ pres_pen_ptr,
    float* __restrict__ out_logits,
    float* __restrict__ blk_val,
    int32_t* __restrict__ blk_idx) {
    int bid = blockIdx.x;
    int hw = threadIdx.x >> 4;
    int lane = threadIdx.x & 15; // 80 / 16 = 5 EXACT iters!
    pdl_wait();

    float presence_penalty = (seen_mask != nullptr && pres_pen_ptr != nullptr) ? __ldg(pres_pen_ptr) : 0.0f;
    float bv = -1e30f;
    int32_t bi = 0;
    int stride = LM_BLOCKS * 8;
    for (int row = bid * 8 + hw; row < VOCAB; row += stride) {
        const uint4* wr = reinterpret_cast<const uint4*>(w_data + (size_t)row * H);
        const uint8_t* sr = w_scales + (size_t)row * (H >> 5);
        float acc = 0.0f;
        #pragma unroll
        for (int blk = lane; blk < (H >> 5); blk += 16) {
            uint4 w0 = ld_stream_u4(wr + blk * 2);
            uint4 w1 = ld_stream_u4(wr + blk * 2 + 1);
            float sc = ue8m0_to_float(ld_scale_u8(sr + blk));
            const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (blk << 5));
            acc = fmaf(dot_e4m3x8_f32(w0, x4) + dot_e4m3x8_f32(w1, x4 + 2), sc, acc);
        }
        float v = half_warp_sum(acc);
        if (lane == 0) {
            if (presence_penalty != 0.0f && seen_mask[row]) v -= presence_penalty;
            if constexpr (WRITE_LOGITS) out_logits[row] = v;
            if (v > bv || (v == bv && row < bi)) { bv = v; bi = row; }
        }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) { sm_v[hw] = bv; sm_i[hw] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        bv = sm_v[0]; bi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) { bv = sm_v[w]; bi = sm_i[w]; }
        blk_val[bid] = bv; blk_idx[bid] = bi;
    }
    pdl_trigger();
}

template <int B_CONST, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
lm_head_mxfp8_tc_kernel(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales, // [VOCAB, 80] UE8M0
    const __half* __restrict__ x_h,
    const uint8_t* __restrict__ seen_mask,
    const float* __restrict__ pres_pen_ptr,
    float* __restrict__ out_logits,
    float* __restrict__ blk_val,
    int32_t* __restrict__ blk_idx) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int n_tiles = (VOCAB + 15) >> 4;
    int r_loc = tid >> 3;
    int b_loc = tid & 7;
    pdl_wait();

    float presence_penalty = (seen_mask != nullptr && pres_pen_ptr != nullptr) ? __ldg(pres_pen_ptr) : 0.0f;
    __shared__ float sm[4][16][8], sm_bv[16][8];
    __shared__ int32_t sm_bi[16][8];
    float my_bv = -1e30f;
    int32_t my_bi = 0;

    for (int tile = bid; tile < n_tiles; tile += LM_BLOCKS) {
        int row_base = tile << 4;
        int r0 = row_base + g, r1 = r0 + 8;
        bool v0 = (r0 < VOCAB), v1 = (r1 < VOCAB);
        const uint4* wr0 = reinterpret_cast<const uint4*>(w_data + (size_t)(v0 ? r0 : 0) * H);
        const uint4* wr1 = reinterpret_cast<const uint4*>(w_data + (size_t)(v1 ? r1 : 0) * H);
        const uint8_t* sr0 = w_scales + (size_t)(v0 ? r0 : 0) * (H >> 5);
        const uint8_t* sr1 = w_scales + (size_t)(v1 ? r1 : 0) * (H >> 5);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int base_c = warp * 4; base_c < (H >> 5); base_c += 16) {
            int c = base_c + t;
            uint4 r0a = v0 ? ld_stream_u4(wr0 + c * 2) : make_uint4(0u, 0u, 0u, 0u);
            uint4 r0b = v0 ? ld_stream_u4(wr0 + c * 2 + 1) : make_uint4(0u, 0u, 0u, 0u);
            uint4 r1a = v1 ? ld_stream_u4(wr1 + c * 2) : make_uint4(0u, 0u, 0u, 0u);
            uint4 r1b = v1 ? ld_stream_u4(wr1 + c * 2 + 1) : make_uint4(0u, 0u, 0u, 0u);
            __half2 sc0 = v0 ? __float2half2_rn(ue8m0_to_float(ld_scale_u8(sr0 + c))) : __float2half2_rn(0.0f);
            __half2 sc1 = v1 ? __float2half2_rn(ue8m0_to_float(ld_scale_u8(sr1 + c))) : __float2half2_rn(0.0f);
            uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0, xq2 = xq0, xq3 = xq0;
            if (g < B_CONST) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)g * H + (c << 5));
                xq0 = __ldg(xp + 0); xq1 = __ldg(xp + 1); xq2 = __ldg(xp + 2); xq3 = __ldg(xp + 3);
            }
            auto step8_mx = [&](uint32_t w0_a, uint32_t w0_b, uint32_t w1_a, uint32_t w1_b, uint4 xq) {
                __half2 a0 = __hmul2(cvt_e4m3x2_to_half2((uint16_t)(w0_a & 0xFFFFu)), sc0);
                __half2 a1 = __hmul2(cvt_e4m3x2_to_half2((uint16_t)(w0_a >> 16)), sc0);
                __half2 a2 = __hmul2(cvt_e4m3x2_to_half2((uint16_t)(w0_b & 0xFFFFu)), sc0);
                __half2 a3 = __hmul2(cvt_e4m3x2_to_half2((uint16_t)(w0_b >> 16)), sc0);
                __half2 b0 = __hmul2(cvt_e4m3x2_to_half2((uint16_t)(w1_a & 0xFFFFu)), sc1);
                __half2 b1 = __hmul2(cvt_e4m3x2_to_half2((uint16_t)(w1_a >> 16)), sc1);
                __half2 b2 = __hmul2(cvt_e4m3x2_to_half2((uint16_t)(w1_b & 0xFFFFu)), sc1);
                __half2 b3 = __hmul2(cvt_e4m3x2_to_half2((uint16_t)(w1_b >> 16)), sc1);
                uint32_t ua0 = *reinterpret_cast<uint32_t*>(&a0), ub0 = *reinterpret_cast<uint32_t*>(&b0);
                uint32_t ua1 = *reinterpret_cast<uint32_t*>(&a1), ub1 = *reinterpret_cast<uint32_t*>(&b1);
                uint32_t ua2 = *reinterpret_cast<uint32_t*>(&a2), ub2 = *reinterpret_cast<uint32_t*>(&b2);
                uint32_t ua3 = *reinterpret_cast<uint32_t*>(&a3), ub3 = *reinterpret_cast<uint32_t*>(&b3);
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, ua0, ub0, ua1, ub1, xq.x, xq.y, d0, d1, d2, d3);
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, ua2, ub2, ua3, ub3, xq.z, xq.w, d0, d1, d2, d3);
            };
            step8_mx(r0a.x, r0a.y, r1a.x, r1a.y, xq0);
            step8_mx(r0a.z, r0a.w, r1a.z, r1a.w, xq1);
            step8_mx(r0b.x, r0b.y, r1b.x, r1b.y, xq2);
            step8_mx(r0b.z, r0b.w, r1b.z, r1b.w, xq3);
        }
        sm[warp][g][t * 2 + 0] = d0;
        sm[warp][g][t * 2 + 1] = d1;
        sm[warp][g + 8][t * 2 + 0] = d2;
        sm[warp][g + 8][t * 2 + 1] = d3;
        __syncthreads();

        int out_row = row_base + r_loc;
        if (b_loc < B_CONST && out_row < VOCAB) {
            float v = sm[0][r_loc][b_loc] + sm[1][r_loc][b_loc] + sm[2][r_loc][b_loc] + sm[3][r_loc][b_loc];
            if (presence_penalty != 0.0f && seen_mask[out_row]) v -= presence_penalty;
            if constexpr (WRITE_LOGITS) out_logits[(size_t)b_loc * VOCAB + out_row] = v;
            if (v > my_bv || (v == my_bv && out_row < my_bi)) { my_bv = v; my_bi = out_row; }
        }
        __syncthreads();
    }
    sm_bv[r_loc][b_loc] = my_bv;
    sm_bi[r_loc][b_loc] = my_bi;
    __syncthreads();
    if (tid < B_CONST) {
        int b = tid;
        float bv = sm_bv[0][b]; int32_t bi = sm_bi[0][b];
        #pragma unroll
        for (int r = 1; r < 16; ++r) if (sm_bv[r][b] > bv || (sm_bv[r][b] == bv && sm_bi[r][b] < bi)) { bv = sm_bv[r][b]; bi = sm_bi[r][b]; }
        blk_val[(size_t)b * LM_BLOCKS + bid] = bv;
        blk_idx[(size_t)b * LM_BLOCKS + bid] = bi;
    }
    pdl_trigger();
}

// ============================================================================
// 7. Untied LM Head [259840, 2560] (NO softcap!) + Presence Penalty + Sampler
// ============================================================================
template <bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
lm_head_fp8_b1_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    const uint8_t* __restrict__ seen_mask, // optional [VOCAB]
    const float* __restrict__ pres_pen_ptr,
    float* __restrict__ out_logits,
    float* __restrict__ blk_val,
    int32_t* __restrict__ blk_idx) {
    int bid = blockIdx.x;
    int hw = threadIdx.x >> 4;
    int lane = threadIdx.x & 15; // 160/16 = 10 EXACT iters!
    pdl_wait();

    float presence_penalty = (seen_mask != nullptr && pres_pen_ptr != nullptr) ? __ldg(pres_pen_ptr) : 0.0f;
    float bv = -1e30f;
    int32_t bi = 0;
    int stride = LM_BLOCKS * 8;
    for (int row = bid * 8 + hw; row < VOCAB; row += stride) {
        const uint4* wr = reinterpret_cast<const uint4*>(w_data + (size_t)row * H);
        float acc = 0.0f;
        #pragma unroll
        for (int blk = lane; blk < (H >> 4); blk += 16) {
            uint4 w16 = ld_stream_u4(wr + blk);
            const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (blk << 4));
            acc += dot_e4m3x8_f32(w16, x4);
        }
        float v = half_warp_sum(acc) * __ldg(row_scales + row);
        if (lane == 0) {
            if (presence_penalty != 0.0f && seen_mask[row]) v -= presence_penalty;
            if constexpr (WRITE_LOGITS) out_logits[row] = v;
            if (v > bv || (v == bv && row < bi)) { bv = v; bi = row; }
        }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) { sm_v[hw] = bv; sm_i[hw] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        bv = sm_v[0]; bi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) { bv = sm_v[w]; bi = sm_i[w]; }
        blk_val[bid] = bv; blk_idx[bid] = bi;
    }
    pdl_trigger();
}

template <int B_CONST, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
lm_head_fp8_tc_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    const uint8_t* __restrict__ seen_mask,
    const float* __restrict__ pres_pen_ptr,
    float* __restrict__ out_logits,
    float* __restrict__ blk_val,
    int32_t* __restrict__ blk_idx) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int n_tiles = (VOCAB + 15) >> 4;
    int r_loc = tid >> 3;
    int b_loc = tid & 7;
    pdl_wait();

    float presence_penalty = (seen_mask != nullptr && pres_pen_ptr != nullptr) ? __ldg(pres_pen_ptr) : 0.0f;
    __shared__ float sm[4][16][8], sm_bv[16][8];
    __shared__ int32_t sm_bi[16][8];
    float my_bv = -1e30f;
    int32_t my_bi = 0;

    for (int tile = bid; tile < n_tiles; tile += LM_BLOCKS) {
        int row_base = tile << 4;
        int r0 = row_base + g, r1 = r0 + 8;
        bool v0 = (r0 < VOCAB), v1 = (r1 < VOCAB);
        const uint4* wr0 = reinterpret_cast<const uint4*>(w_data + (size_t)(v0 ? r0 : 0) * H);
        const uint4* wr1 = reinterpret_cast<const uint4*>(w_data + (size_t)(v1 ? r1 : 0) * H);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int base_c = warp * 4; base_c < (H >> 4); base_c += 16) {
            int c = base_c + t;
            uint4 raw0 = v0 ? ld_stream_u4(wr0 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw1 = v1 ? ld_stream_u4(wr1 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0;
            if (g < B_CONST) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)g * H + (c << 4));
                xq0 = __ldg(xp); xq1 = __ldg(xp + 1);
            }
            mma_fp8_chunk16(d0, d1, d2, d3, raw0, raw1, xq0, xq1);
        }
        sm[warp][g][t * 2 + 0] = d0;
        sm[warp][g][t * 2 + 1] = d1;
        sm[warp][g + 8][t * 2 + 0] = d2;
        sm[warp][g + 8][t * 2 + 1] = d3;
        __syncthreads();

        int out_row = row_base + r_loc;
        if (b_loc < B_CONST && out_row < VOCAB) {
            float v = (sm[0][r_loc][b_loc] + sm[1][r_loc][b_loc] + sm[2][r_loc][b_loc] + sm[3][r_loc][b_loc]) * __ldg(row_scales + out_row);
            if (presence_penalty != 0.0f && seen_mask[out_row]) v -= presence_penalty;
            if constexpr (WRITE_LOGITS) out_logits[(size_t)b_loc * VOCAB + out_row] = v;
            if (v > my_bv || (v == my_bv && out_row < my_bi)) { my_bv = v; my_bi = out_row; }
        }
        __syncthreads();
    }
    sm_bv[r_loc][b_loc] = my_bv;
    sm_bi[r_loc][b_loc] = my_bi;
    __syncthreads();
    if (tid < B_CONST) {
        int b = tid;
        float bv = sm_bv[0][b]; int32_t bi = sm_bi[0][b];
        #pragma unroll
        for (int r = 1; r < 16; ++r) if (sm_bv[r][b] > bv || (sm_bv[r][b] == bv && sm_bi[r][b] < bi)) { bv = sm_bv[r][b]; bi = sm_bi[r][b]; }
        blk_val[(size_t)b * LM_BLOCKS + bid] = bv;
        blk_idx[(size_t)b * LM_BLOCKS + bid] = bi;
    }
    pdl_trigger();
}

template <int B_CONST, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
lm_head_bf16_kernel(
    const __nv_bfloat16* __restrict__ w_data,
    const __half* __restrict__ x_h,
    const uint8_t* __restrict__ seen_mask,
    const float* __restrict__ pres_pen_ptr,
    float* __restrict__ out_logits,
    float* __restrict__ blk_val,
    int32_t* __restrict__ blk_idx) {
    int bid = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    pdl_wait();

    float presence_penalty = (seen_mask != nullptr && pres_pen_ptr != nullptr) ? __ldg(pres_pen_ptr) : 0.0f;
    float bv[B_CONST]; int32_t bi[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) { bv[b] = -1e30f; bi[b] = 0; }
    int stride = LM_BLOCKS * 4;
    for (int row = bid * 4 + warp; row < VOCAB; row += stride) {
        float acc[B_CONST];
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;
        const uint4* wr = reinterpret_cast<const uint4*>(w_data + (size_t)row * H);
        for (int blk = lane; blk < (H >> 3); blk += 32) {
            uint4 w8 = ld_stream_u4(wr + blk);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
            float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
            float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
            int koff = blk << 3;
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                uint4 x8 = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * H + koff));
                const __half2* xb = reinterpret_cast<const __half2*>(&x8);
                float2 x0 = __half22float2(xb[0]), x1 = __half22float2(xb[1]);
                float2 x2 = __half22float2(xb[2]), x3 = __half22float2(xb[3]);
                acc[b] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                         fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[b]))))))));
            }
        }
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float v = warp_sum(acc[b]);
            if (lane == 0) {
                if (presence_penalty != 0.0f && seen_mask[row]) v -= presence_penalty;
                if constexpr (WRITE_LOGITS) out_logits[(size_t)b * VOCAB + row] = v;
                if (v > bv[b] || (v == bv[b] && row < bi[b])) { bv[b] = v; bi[b] = row; }
            }
        }
    }
    __shared__ float sm_v[4]; __shared__ int32_t sm_i[4];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        if (lane == 0) { sm_v[warp] = bv[b]; sm_i[warp] = bi[b]; }
        __syncthreads();
        if (warp == 0 && lane == 0) {
            float mv = sm_v[0]; int32_t mi = sm_i[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) if (sm_v[w] > mv || (sm_v[w] == mv && sm_i[w] < mi)) { mv = sm_v[w]; mi = sm_i[w]; }
            blk_val[(size_t)b * LM_BLOCKS + bid] = mv;
            blk_idx[(size_t)b * LM_BLOCKS + bid] = mi;
        }
        __syncthreads();
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(1024)
argmax_or_stoch_kernel(
    const float* __restrict__ bv,
    const int32_t* __restrict__ bi,
    const float* __restrict__ logits,
    const SampleConfig* __restrict__ cfg,
    const int32_t* __restrict__ d_pos,
    uint8_t* __restrict__ seen_mask,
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
    __shared__ float sm_v[32], s_max_l, s_tau;
    __shared__ int32_t sm_i[32], s_argmax;
    __shared__ unsigned long long hist_sum[256];
    __shared__ uint32_t hist_cnt[256];

    if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_i; }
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

    if (cfg == nullptr || logits == nullptr || cfg->inv_temp <= 0.0f || cfg->top_k == 1) {
        if (tid == 0) {
            out_tokens[b] = s_argmax;
            if (seen_mask != nullptr && gridDim.x == 1 && s_argmax >= 0 && s_argmax < VOCAB) seen_mask[s_argmax] = 1;
        }
        return;
    }

    const float* lb = logits + (size_t)b * VOCAB;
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
        for (int i = tid; i < VOCAB; i += 1024) {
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
            double cum_z = 0.0; uint32_t cum_c = 0u; int cut_bin = 255;
            double target_z = (top_p > 0.0f && top_p < 1.0f) ? ((double)top_p * total_z) : total_z;
            for (int k = 0; k < 256; ++k) {
                cum_z += (double)hist_sum[k]; cum_c += hist_cnt[k];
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
    for (int i = tid; i < VOCAB; i += 1024) {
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
        float bs = sm_v[lane]; int32_t bt = sm_i[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_xor_sync(0xffffffffu, bs, off);
            int32_t ot = __shfl_xor_sync(0xffffffffu, bt, off);
            if (os > bs || (os == bs && ot < bt)) { bs = os; bt = ot; }
        }
        if (lane == 0) {
            out_tokens[b] = bt;
            if (seen_mask != nullptr && gridDim.x == 1 && bt >= 0 && bt < VOCAB) seen_mask[bt] = 1;
        }
    }
}

__global__ void mark_seen_tokens_kernel(uint8_t* __restrict__ seen_mask, const int32_t* __restrict__ toks, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int t = toks[i];
        if (t >= 0 && t < VOCAB) seen_mask[t] = 1;
    }
}

} // namespace raon1

// ============================================================================
// C-ABI Exports for Zig Engine
// ============================================================================
extern "C" {

void raon1_embed_init_streams(const void* embed, const int32_t* tokens, float* stream_buf, int32_t B, void* stream) {
    dim3 g((raon1::H + 255) / 256, B);
    raon1::embed_init_streams_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(embed), tokens, stream_buf, B);
}

void raon1_final_mean_norm_f16(const float* stream_buf, const void* norm_w, void* out_h, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B <= 8) {
        llm5090::launch_pdl(raon1::final_mean_norm_f16_kernel, dim3(B), 256, s,
            stream_buf, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h));
    } else {
        raon1::final_mean_norm_f16_kernel<<<B, 256, 0, s>>>(
            stream_buf, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h));
    }
}

void raon1_mhc_route_agg_norm_f16(
    const float* stream_buf, const void* phi_cat, const float* params, const void* norm_w,
    float* scratch_z_inv, float* h_post_out, float* h_res_out, void* branch_in_h,
    int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* phi = static_cast<const __nv_bfloat16*>(phi_cat);
    const __nv_bfloat16* nw = static_cast<const __nv_bfloat16*>(norm_w);
    __half* bh = static_cast<__half*>(branch_in_h);
    if (B <= 8) {
        llm5090::launch_pdl(raon1::mhc_proj_rms_kernel, dim3(18, 8, B), 128, s, stream_buf, phi, scratch_z_inv);
        llm5090::launch_pdl(raon1::mhc_agg_norm_f16_kernel, dim3(B), 256, s, stream_buf, scratch_z_inv, params, nw, h_post_out, h_res_out, bh);
    } else {
        raon1::mhc_proj_rms_kernel<<<dim3(18, 8, B), 128, 0, s>>>(stream_buf, phi, scratch_z_inv);
        raon1::mhc_agg_norm_f16_kernel<<<B, 256, 0, s>>>(stream_buf, scratch_z_inv, params, nw, h_post_out, h_res_out, bh);
    }
}

void raon1_mhc_mix_ablate(
    float* stream_buf, const float* branch_out, const float* h_post, const float* h_res,
    const float* steer_vec, const float* steer_alpha_ptr,
    const float* abl_dir, const float* abl_det, float abl_w, float abl_off, float abl_thresh,
    float* dump_last, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (abl_dir == nullptr || abl_w == 0.0f) {
        if (B <= 8) {
            llm5090::launch_pdl(raon1::mhc_mix_fast_kernel, dim3(raon1::H / 256, B), 256, s,
                stream_buf, branch_out, h_post, h_res, steer_vec, steer_alpha_ptr, dump_last, B);
        } else {
            raon1::mhc_mix_fast_kernel<<<dim3(raon1::H / 256, B), 256, 0, s>>>(
                stream_buf, branch_out, h_post, h_res, steer_vec, steer_alpha_ptr, dump_last, B);
        }
        return;
    }
    if (B <= 8) {
        llm5090::launch_pdl(raon1::mhc_mix_ablate_kernel, dim3(B), 256, s,
            stream_buf, branch_out, h_post, h_res, steer_vec, steer_alpha_ptr,
            abl_dir, abl_det, abl_w, abl_off, abl_thresh, dump_last, B);
    } else {
        raon1::mhc_mix_ablate_kernel<<<B, 256, 0, s>>>(
            stream_buf, branch_out, h_post, h_res, steer_vec, steer_alpha_ptr,
            abl_dir, abl_det, abl_w, abl_off, abl_thresh, dump_last, B);
    }
}

extern "C" void le5090_launch_linear_h(const llm5090::LinearWeight* w, const void* x_h, float* y, int32_t B, void* stream);
extern "C" void le5090_launch_prefill_gemm_h(const llm5090::LinearWeight* w, const void* x_h, float* y, void* w_f16_scratch, int32_t B, void* stream);

void raon1_linear_h(
    const llm5090::LinearWeight* w, const void* x_h, float* y,
    void* bf16_scratch, void* w_bf16_scratch, int32_t B, void* stream) {
    if (w->kind == llm5090::WeightKind::NVFP4) {
        if (B <= 32) {
            le5090_launch_linear_h(w, x_h, y, B, stream);
        } else {
            le5090_launch_prefill_gemm_h(w, x_h, y, w_bf16_scratch, B, stream);
        }
        return;
    }
    if (w->kind == llm5090::WeightKind::FP8 && B >= 32 && w_bf16_scratch != nullptr) {
        le5090_launch_prefill_gemm_h(w, x_h, y, w_bf16_scratch, B, stream);
        return;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* xh = static_cast<const __half*>(x_h);
    int N = w->rows, K = w->cols;
    if (B <= 8) {
        if (w->kind == llm5090::WeightKind::FP8) {
            const uint8_t* wd = static_cast<const uint8_t*>(w->data);
            const float* rs = w->row_scales;
            if (B == 1) {
                if (K == 128) {
                    llm5090::launch_pdl(raon1::fp8_linear_b1_k128_kernel, dim3((N + 15) / 16), 128, s, wd, rs, xh, y, N);
                } else {
                    llm5090::launch_pdl(raon1::fp8_linear_b1_kernel, dim3((N + 7) / 8), 128, s, wd, rs, xh, y, N, K);
                }
                return;
            }
            int mg = (N + 15) / 16;
            switch (B) {
                case 2: llm5090::launch_pdl(raon1::fp8_linear_tc_kernel<2>, dim3(mg), 128, s, wd, rs, xh, y, N, K); return;
                case 3: llm5090::launch_pdl(raon1::fp8_linear_tc_kernel<3>, dim3(mg), 128, s, wd, rs, xh, y, N, K); return;
                case 4: llm5090::launch_pdl(raon1::fp8_linear_tc_kernel<4>, dim3(mg), 128, s, wd, rs, xh, y, N, K); return;
                case 5: llm5090::launch_pdl(raon1::fp8_linear_tc_kernel<5>, dim3(mg), 128, s, wd, rs, xh, y, N, K); return;
                case 6: llm5090::launch_pdl(raon1::fp8_linear_tc_kernel<6>, dim3(mg), 128, s, wd, rs, xh, y, N, K); return;
                case 7: llm5090::launch_pdl(raon1::fp8_linear_tc_kernel<7>, dim3(mg), 128, s, wd, rs, xh, y, N, K); return;
                case 8: llm5090::launch_pdl(raon1::fp8_linear_tc_kernel<8>, dim3(mg), 128, s, wd, rs, xh, y, N, K); return;
            }
        }
        const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w->data);
        int g = (N + 3) / 4;
        switch (B) {
            case 1: llm5090::launch_pdl(raon1::bf16_linear_h_kernel<1>, dim3(g), 128, s, wb, xh, y, N, K); break;
            case 2: llm5090::launch_pdl(raon1::bf16_linear_h_kernel<2>, dim3(g), 128, s, wb, xh, y, N, K); break;
            case 3: llm5090::launch_pdl(raon1::bf16_linear_h_kernel<3>, dim3(g), 128, s, wb, xh, y, N, K); break;
            case 4: llm5090::launch_pdl(raon1::bf16_linear_h_kernel<4>, dim3(g), 128, s, wb, xh, y, N, K); break;
            case 5: llm5090::launch_pdl(raon1::bf16_linear_h_kernel<5>, dim3(g), 128, s, wb, xh, y, N, K); break;
            case 6: llm5090::launch_pdl(raon1::bf16_linear_h_kernel<6>, dim3(g), 128, s, wb, xh, y, N, K); break;
            case 7: llm5090::launch_pdl(raon1::bf16_linear_h_kernel<7>, dim3(g), 128, s, wb, xh, y, N, K); break;
            case 8: llm5090::launch_pdl(raon1::bf16_linear_h_kernel<8>, dim3(g), 128, s, wb, xh, y, N, K); break;
        }
        return;
    }

    const void* w_bf16 = w->data;
    if (w->kind == llm5090::WeightKind::FP8) {
        size_t tv = ((size_t)N * K) >> 1;
        raon1::fp8_dequant_to_bf16_kernel<<<(int)((tv + 255) / 256), 256, 0, s>>>(
            static_cast<const uint8_t*>(w->data), w->row_scales,
            static_cast<__nv_bfloat16*>(w_bf16_scratch), N, K);
        w_bf16 = w_bf16_scratch;
    }
    size_t xe = (size_t)B * K;
    __nv_bfloat16* x_bf16 = static_cast<__nv_bfloat16*>(bf16_scratch);
    raon1::f16_to_bf16_vec_kernel<<<(int)((((xe + 3) / 4) + 255) / 256), 256, 0, s>>>(xh, x_bf16, xe);
    cublasHandle_t h = raon1::get_cublas(s);
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, B, K, &alpha, w_bf16, CUDA_R_16BF, K,
        x_bf16, CUDA_R_16BF, K, &beta, y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[raon1] cublasGemmEx failed: %d\n", (int)st);
        std::exit(1);
    }
}

void raon1_bf16_linear_h(
    const void* w, const void* x_h, float* y, void* bf16_scratch,
    int32_t N, int32_t K, int32_t B, void* stream) {
    llm5090::LinearWeight lw{};
    lw.kind = llm5090::WeightKind::BF16;
    lw.rows = N; lw.cols = K; lw.data = const_cast<void*>(w);
    raon1_linear_h(&lw, x_h, y, bf16_scratch, nullptr, B, stream);
}

void raon1_f32_to_f16(const float* src, void* dst_h, size_t n, void* stream) {
    raon1::f32_to_f16_kernel<<<(int)((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, static_cast<__half*>(dst_h), n);
}

void raon1_rda_in_projs_fp8_b1(
    const llm5090::LinearWeight* wq, const llm5090::LinearWeight* wk,
    const llm5090::LinearWeight* wv, const llm5090::LinearWeight* wg,
    const void* wfa, const void* wb, const void* wrw,
    const void* x_h,
    float* out_q, float* out_k, float* out_v, float* out_g,
    void* out_fa_h, float* out_b, float* out_rw, void* stream) {
    int grid = (4 * raon1::PROJ_DIM + raon1::RDA_DECAY_RANK + 2 * raon1::NUM_HEADS + 7) / 8;
    llm5090::launch_pdl(raon1::fused_rda_in_projs_fp8_b1_kernel, dim3(grid), 128, static_cast<cudaStream_t>(stream),
        static_cast<const uint8_t*>(wq->data), wq->row_scales,
        static_cast<const uint8_t*>(wk->data), wk->row_scales,
        static_cast<const uint8_t*>(wv->data), wv->row_scales,
        static_cast<const uint8_t*>(wg->data), wg->row_scales,
        static_cast<const __nv_bfloat16*>(wfa),
        static_cast<const __nv_bfloat16*>(wb),
        static_cast<const __nv_bfloat16*>(wrw),
        static_cast<const __half*>(x_h),
        out_q, out_k, out_v, out_g, static_cast<__half*>(out_fa_h), out_b, out_rw);
}

void raon1_mla_in_projs_fp8_b1(
    const llm5090::LinearWeight* wg,
    const void* wqa, const void* wkva,
    const void* x_h,
    float* out_g, float* out_qa, float* out_kva, void* stream) {
    int grid = (raon1::PROJ_DIM + raon1::Q_LORA_RANK + raon1::MLA_LAT_STRIDE + 7) / 8;
    llm5090::launch_pdl(raon1::fused_mla_in_projs_fp8_b1_kernel, dim3(grid), 128, static_cast<cudaStream_t>(stream),
        static_cast<const uint8_t*>(wg->data), wg->row_scales,
        static_cast<const __nv_bfloat16*>(wqa),
        static_cast<const __nv_bfloat16*>(wkva),
        static_cast<const __half*>(x_h),
        out_g, out_qa, out_kva);
}

void raon1_fused_gate_up_situ_router_fp8_b1(
    const llm5090::LinearWeight* wg, const llm5090::LinearWeight* wu,
    const void* w_router, const float* gate_bias,
    const void* x_h, void* act_h,
    float* router_logits, int32_t* topk_ids, float* topk_weights,
    void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    int total = wg->rows + (w_router ? raon1::NUM_EXPERTS : 0);
    llm5090::launch_pdl(raon1::fused_gate_up_situ_router_fp8_b1_kernel, dim3((total + 7) / 8), 128, s,
        static_cast<const uint8_t*>(wg->data), wg->row_scales,
        static_cast<const uint8_t*>(wu->data), wu->row_scales,
        static_cast<const __nv_bfloat16*>(w_router),
        static_cast<const __half*>(x_h), static_cast<__half*>(act_h),
        router_logits, wg->rows);
    if (w_router) {
        llm5090::launch_pdl(raon1::moe_router_top6_kernel, dim3(1), 128, s, router_logits, gate_bias, topk_ids, topk_weights);
    }
}

void raon1_moe_mxfp8_b1_fused_shared(
    const void* w13_data, const uint8_t* w13_scales,
    const void* w2_data, const uint8_t* w2_scales,
    const llm5090::LinearWeight* sh_down, const void* sh_act_h,
    const void* x_h, const int32_t* topk_ids, const float* topk_weights,
    void* inter_h, float* y_out, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    dim3 g1((raon1::MOE_INTER + 15) / 16, raon1::TOP_K);
    dim3 g2((raon1::H + 7) / 8, 1);
    llm5090::launch_pdl(raon1::moe_mxfp8_w13_b1_kernel, g1, 128, s,
        static_cast<const uint8_t*>(w13_data), w13_scales, static_cast<const __half*>(x_h), topk_ids, static_cast<__half*>(inter_h));
    llm5090::launch_pdl(raon1::moe_mxfp8_w2_fused_shared_b1_kernel, g2, 128, s,
        static_cast<const uint8_t*>(w2_data), w2_scales, static_cast<const __half*>(inter_h), topk_ids, topk_weights,
        static_cast<const uint8_t*>(sh_down->data), sh_down->row_scales, static_cast<const __half*>(sh_act_h), y_out);
}

void raon1_fused_gate_up_situ_router_nvfp4_b1(
    const llm5090::LinearWeight* wg, const llm5090::LinearWeight* wu,
    const void* w_router, const float* gate_bias,
    const void* x_h, void* act_h,
    float* router_logits, int32_t* topk_ids, float* topk_weights,
    void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  int total = wg->rows + (w_router ? raon1::NUM_EXPERTS : 0);
  llm5090::launch_pdl(raon1::fused_gate_up_situ_router_nvfp4_b1_kernel, dim3((total + 7) / 8), 128, s,
      static_cast<const uint8_t*>(wg->data), static_cast<const uint8_t*>(wg->scales), wg->global_scale,
      static_cast<const uint8_t*>(wu->data), static_cast<const uint8_t*>(wu->scales), wu->global_scale,
      static_cast<const __nv_bfloat16*>(w_router),
      static_cast<const __half*>(x_h), static_cast<__half*>(act_h),
      router_logits, wg->rows);
  if (w_router) {
    llm5090::launch_pdl(raon1::moe_router_top6_kernel, dim3(1), 128, s, router_logits, gate_bias, topk_ids, topk_weights);
  }
}

void raon1_moe_nvfp4_b1_fused_shared(
    const void* w13_data, const uint8_t* w13_scales, const float* w13_gscales,
    const void* w2_data, const uint8_t* w2_scales, const float* w2_gscales,
    const llm5090::LinearWeight* sh_down, const void* sh_act_h,
    const void* x_h, const int32_t* topk_ids, const float* topk_weights,
    void* inter_h, float* y_out, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  dim3 g1((raon1::MOE_INTER + 15) / 16, raon1::TOP_K);
  dim3 g2((raon1::H + 7) / 8, 1);
  llm5090::launch_pdl(raon1::moe_nvfp4_w13_b1_kernel, g1, 128, s,
      static_cast<const uint8_t*>(w13_data), w13_scales, w13_gscales, static_cast<const __half*>(x_h), topk_ids, static_cast<__half*>(inter_h));
  llm5090::launch_pdl(raon1::moe_nvfp4_w2_fused_shared_b1_kernel, g2, 128, s,
      static_cast<const uint8_t*>(w2_data), w2_scales, w2_gscales, static_cast<const __half*>(inter_h), topk_ids, topk_weights,
      static_cast<const uint8_t*>(sh_down->data), static_cast<const uint8_t*>(sh_down->scales), sh_down->global_scale,
      static_cast<const __half*>(sh_act_h), y_out);
}

void raon1_rda_conv1d_silu(
    float* q, float* k, float* v,
    const float* qw, const float* kw, const float* vw,
    float* conv_state, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    int grid = (3 * raon1::PROJ_DIM + 255) / 256;
    if (B <= 8) {
        llm5090::launch_pdl(raon1::rda_conv1d_silu_qkv_kernel, dim3(grid), 256, s, q, k, v, qw, kw, vw, conv_state, B);
    } else {
        raon1::rda_conv1d_silu_qkv_kernel<<<grid, 256, 0, s>>>(q, k, v, qw, kw, vw, conv_state, B);
    }
}

void raon1_rda_recurrent(
    const float* q, const float* k, const float* v,
    const float* decay_raw, const float* beta_raw, const float* rda_delta,
    const float* a_log, const float* dt_bias,
    float* state, float* out, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    dim3 g(raon1::NUM_HEADS * 4); // 160 CTAs!
    if (B <= 8) {
        llm5090::launch_pdl(raon1::rda_recurrent_160cta_kernel, g, 128, s,
            q, k, v, decay_raw, beta_raw, rda_delta, a_log, dt_bias, state, out, B);
    } else {
        raon1::rda_recurrent_160cta_kernel<<<g, 128, 0, s>>>(
            q, k, v, decay_raw, beta_raw, rda_delta, a_log, dt_bias, state, out, B);
    }
}

void raon1_rda_o_norm_gate_f16(
    const float* o_in, const float* g_in, const void* norm_w, void* out_h, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B <= 8) {
        llm5090::launch_pdl(raon1::rda_o_norm_gate_f16_kernel, dim3(raon1::NUM_HEADS, B), 128, s,
            o_in, g_in, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h));
    } else {
        raon1::rda_o_norm_gate_f16_kernel<<<dim3(raon1::NUM_HEADS, B), 128, 0, s>>>(
            o_in, g_in, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h));
    }
}

void raon1_rda_replay_all18(
    float* hist_qkv, const float* hist_decay, const float* hist_beta, const float* hist_delta,
    const void* qw_ptrs, const void* kw_ptrs, const void* vw_ptrs,
    const void* alog_ptrs, const void* dt_ptrs,
    const float* snap_conv, float* live_conv, size_t conv_stride_f32,
    const float* snap_rec, float* live_rec, size_t rec_stride_f32,
    int32_t keep_count, int32_t hist_stride_b, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    int g_conv = (3 * raon1::PROJ_DIM + 127) / 128;
    raon1::rda_replay_conv_all18_kernel<<<dim3(g_conv, raon1::NUM_RDA_LAYERS), 128, 0, s>>>(
        hist_qkv,
        static_cast<const float* const*>(qw_ptrs),
        static_cast<const float* const*>(kw_ptrs),
        static_cast<const float* const*>(vw_ptrs),
        snap_conv, live_conv, conv_stride_f32, keep_count, hist_stride_b);
    raon1::rda_replay_rec_all18_kernel<<<dim3(raon1::NUM_HEADS * 4, raon1::NUM_RDA_LAYERS), 128, 0, s>>>(
        hist_qkv, hist_decay, hist_beta, hist_delta,
        static_cast<const float* const*>(alog_ptrs),
        static_cast<const float* const*>(dt_ptrs),
        snap_rec, live_rec, rec_stride_f32, keep_count, hist_stride_b);
}

void raon1_mla_q_norm_f16(const float* q_lat, const void* norm_w, void* out_h, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B <= 8) {
        llm5090::launch_pdl(raon1::mla_q_norm_f16_kernel, dim3(B), 256, s,
            q_lat, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h));
    } else {
        raon1::mla_q_norm_f16_kernel<<<B, 256, 0, s>>>(
            q_lat, static_cast<const __nv_bfloat16*>(norm_w), static_cast<__half*>(out_h));
    }
}

void raon1_mla_kv_norm_store(
    const float* kv_full, const void* norm_w, void* kv_cache, float* kv_scale,
    int32_t kv_fmt, int32_t kv_cap, int32_t B, const int32_t* d_pos, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (B <= 8) {
        llm5090::launch_pdl(raon1::mla_kv_norm_store_kernel, dim3(B), 256, s,
            kv_full, static_cast<const __nv_bfloat16*>(norm_w), kv_cache, kv_scale, kv_fmt, kv_cap, d_pos);
    } else {
        raon1::mla_kv_norm_store_kernel<<<B, 256, 0, s>>>(
            kv_full, static_cast<const __nv_bfloat16*>(norm_w), kv_cache, kv_scale, kv_fmt, kv_cap, d_pos);
    }
}

void raon1_mla_absorbed_attn_gate_f16(
    const float* q_full, const void* w_uk_t, const void* w_uv, const float* gate_in,
    const void* kv_cache, const float* kv_scale, int32_t kv_fmt,
    float* q_abs_buf, float* split_buf, float* o_lat_buf, void* out_h,
    int32_t B, const int32_t* d_pos, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* wuk = static_cast<const __nv_bfloat16*>(w_uk_t);
    const __nv_bfloat16* wuv = static_cast<const __nv_bfloat16*>(w_uv);
    __half* oh = static_cast<__half*>(out_h);
    dim3 g_abs(raon1::NUM_HEADS, raon1::KV_LORA_RANK / 8, B);
    dim3 g_spk(raon1::MLA_SPLIT_K, raon1::NUM_HEADS / 4, B);
    dim3 g_red(raon1::NUM_HEADS, B);
    dim3 g_vp(raon1::NUM_HEADS, raon1::V_HEAD_DIM / 4, B);
    if (B <= 8) {
        llm5090::launch_pdl(raon1::mla_q_absorb_kernel, g_abs, 128, s, q_full, wuk, q_abs_buf);
        llm5090::launch_pdl(raon1::mla_attn_splitk_kernel, g_spk, 128, s, q_abs_buf, q_full, kv_cache, kv_scale, kv_fmt, split_buf, d_pos, 0);
        llm5090::launch_pdl(raon1::mla_attn_reduce_kernel, g_red, 256, s, split_buf, o_lat_buf);
        llm5090::launch_pdl(raon1::mla_v_proj_gate_f16_kernel, g_vp, 128, s, o_lat_buf, wuv, gate_in, oh);
    } else {
        raon1::mla_q_absorb_kernel<<<g_abs, 128, 0, s>>>(q_full, wuk, q_abs_buf);
        constexpr int MLA_SPLIT_BATCH = 16;
        for (int b_off = 0; b_off < B; b_off += MLA_SPLIT_BATCH) {
            int bs = (B - b_off < MLA_SPLIT_BATCH) ? (B - b_off) : MLA_SPLIT_BATCH;
            const float* qa_sub = q_abs_buf + (size_t)b_off * raon1::NUM_HEADS * raon1::KV_LORA_RANK;
            const float* qf_sub = q_full + (size_t)b_off * raon1::NUM_HEADS * raon1::Q_HEAD_DIM;
            float* ol_sub = o_lat_buf + (size_t)b_off * raon1::NUM_HEADS * raon1::KV_LORA_RANK;
            dim3 g_spk_s(raon1::MLA_SPLIT_K, raon1::NUM_HEADS / 4, bs);
            dim3 g_red_s(raon1::NUM_HEADS, bs);
            raon1::mla_attn_splitk_kernel<<<g_spk_s, 128, 0, s>>>(qa_sub, qf_sub, kv_cache, kv_scale, kv_fmt, split_buf, d_pos, b_off);
            raon1::mla_attn_reduce_kernel<<<g_red_s, 256, 0, s>>>(split_buf, ol_sub);
        }
        raon1::mla_v_proj_gate_f16_kernel<<<g_vp, 128, 0, s>>>(o_lat_buf, wuv, gate_in, oh);
    }
}

void raon1_situ_glu_f16(const float* gate, const float* up, void* out_h, size_t n, void* stream) {
    raon1::situ_glu_f16_kernel<<<(int)((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gate, up, static_cast<__half*>(out_h), n);
}

void raon1_moe_router(
    const void* x_h, const void* gate_w, const float* gate_bias,
    float* router_logits, int32_t* topk_ids, float* topk_weights, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* xh = static_cast<const __half*>(x_h);
    const __nv_bfloat16* gw = static_cast<const __nv_bfloat16*>(gate_w);
    if (B <= 8) {
        switch (B) {
            case 1: llm5090::launch_pdl(raon1::moe_router_proj_batched_kernel<1>, dim3(raon1::NUM_EXPERTS), 128, s, xh, gw, router_logits); break;
            case 2: llm5090::launch_pdl(raon1::moe_router_proj_batched_kernel<2>, dim3(raon1::NUM_EXPERTS), 128, s, xh, gw, router_logits); break;
            case 3: llm5090::launch_pdl(raon1::moe_router_proj_batched_kernel<3>, dim3(raon1::NUM_EXPERTS), 128, s, xh, gw, router_logits); break;
            case 4: llm5090::launch_pdl(raon1::moe_router_proj_batched_kernel<4>, dim3(raon1::NUM_EXPERTS), 128, s, xh, gw, router_logits); break;
            case 5: llm5090::launch_pdl(raon1::moe_router_proj_batched_kernel<5>, dim3(raon1::NUM_EXPERTS), 128, s, xh, gw, router_logits); break;
            case 6: llm5090::launch_pdl(raon1::moe_router_proj_batched_kernel<6>, dim3(raon1::NUM_EXPERTS), 128, s, xh, gw, router_logits); break;
            case 7: llm5090::launch_pdl(raon1::moe_router_proj_batched_kernel<7>, dim3(raon1::NUM_EXPERTS), 128, s, xh, gw, router_logits); break;
            case 8: llm5090::launch_pdl(raon1::moe_router_proj_batched_kernel<8>, dim3(raon1::NUM_EXPERTS), 128, s, xh, gw, router_logits); break;
        }
        llm5090::launch_pdl(raon1::moe_router_top6_kernel, dim3(B), 128, s, router_logits, gate_bias, topk_ids, topk_weights);
    } else {
        raon1::moe_router_proj_general_kernel<<<dim3(raon1::NUM_EXPERTS / 4, B), 128, 0, s>>>(xh, gw, router_logits);
        raon1::moe_router_top6_kernel<<<B, 128, 0, s>>>(router_logits, gate_bias, topk_ids, topk_weights);
    }
}

void raon1_moe_mxfp8(
    const void* w13_data, const uint8_t* w13_scales,
    const void* w2_data, const uint8_t* w2_scales,
    const void* x_h, const int32_t* topk_ids, const float* topk_weights,
    void* inter_h, int32_t* exp_offsets, int32_t* sorted_pairs,
    const float* shared_out, float* y_out, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint8_t* d13 = static_cast<const uint8_t*>(w13_data);
    const uint8_t* d2 = static_cast<const uint8_t*>(w2_data);
    const __half* xh = static_cast<const __half*>(x_h);
    __half* ih = static_cast<__half*>(inter_h);

    if (B == 1) {
        dim3 g1((raon1::MOE_INTER + 15) / 16, raon1::TOP_K);
        dim3 g2((raon1::H + 7) / 8, 1);
        llm5090::launch_pdl(raon1::moe_mxfp8_w13_b1_kernel, g1, 128, s, d13, w13_scales, xh, topk_ids, ih);
        llm5090::launch_pdl(raon1::moe_mxfp8_w2_sum_add_shared_kernel<false>, g2, 128, s,
            d2, w2_scales, ih, topk_ids, topk_weights, shared_out, y_out);
    } else if (B <= 8) {
        int max_act = (B * raon1::TOP_K < raon1::NUM_EXPERTS) ? (B * raon1::TOP_K) : raon1::NUM_EXPERTS;
        llm5090::launch_pdl(raon1::moe_group_tokens_kernel, dim3(1), 128, s,
            topk_ids, B * raon1::TOP_K, exp_offsets, sorted_pairs, y_out, B * raon1::H, 0);
        dim3 g1((raon1::MOE_INTER + 15) / 16, max_act);
        llm5090::launch_pdl(raon1::moe_mxfp8_w13_grouped_kernel, g1, 128, s,
            d13, w13_scales, xh, exp_offsets, sorted_pairs, ih);
        dim3 g2(B, (raon1::H + 7) / 8);
        llm5090::launch_pdl(raon1::moe_mxfp8_w2_sum_add_shared_kernel<true>, g2, 128, s,
            d2, w2_scales, ih, topk_ids, topk_weights, shared_out, y_out);
    } else {
        raon1::moe_group_tokens_kernel<<<1, 128, 0, s>>>(topk_ids, B * raon1::TOP_K, exp_offsets, sorted_pairs, y_out, B * raon1::H, 1);
        dim3 g1((raon1::MOE_INTER + 15) / 16, raon1::NUM_EXPERTS);
        raon1::moe_mxfp8_w13_grouped_kernel<<<g1, 128, 0, s>>>(d13, w13_scales, xh, exp_offsets, sorted_pairs, ih);
        dim3 g2((raon1::H + 7) / 8, raon1::NUM_EXPERTS);
        raon1::moe_mxfp8_w2_grouped_kernel<<<g2, 128, 0, s>>>(d2, w2_scales, ih, topk_weights, exp_offsets, sorted_pairs, y_out);
        size_t total = (size_t)B * raon1::H;
        raon1::add_vec_f32_kernel<<<(int)((total + 255) / 256), 256, 0, s>>>(y_out, shared_out, total);
    }
}

void raon1_moe_nvfp4(
    const void* w13_data, const uint8_t* w13_scales, const float* w13_gscales,
    const void* w2_data, const uint8_t* w2_scales, const float* w2_gscales,
    const void* x_h, const int32_t* topk_ids, const float* topk_weights,
    void* inter_h, int32_t* exp_offsets, int32_t* sorted_pairs,
    const float* shared_out, float* y_out, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint8_t* d13 = static_cast<const uint8_t*>(w13_data);
    const uint8_t* d2 = static_cast<const uint8_t*>(w2_data);
    const __half* xh = static_cast<const __half*>(x_h);
    __half* ih = static_cast<__half*>(inter_h);

    if (B == 1) {
        dim3 g1((raon1::MOE_INTER + 15) / 16, raon1::TOP_K);
        dim3 g2((raon1::H + 7) / 8, 1);
        llm5090::launch_pdl(raon1::moe_nvfp4_w13_b1_kernel, g1, 128, s, d13, w13_scales, w13_gscales, xh, topk_ids, ih);
        llm5090::launch_pdl(raon1::moe_nvfp4_w2_sum_add_shared_kernel<false>, g2, 128, s,
            d2, w2_scales, w2_gscales, ih, topk_ids, topk_weights, shared_out, y_out);
    } else if (B <= 8) {
        int max_act = (B * raon1::TOP_K < raon1::NUM_EXPERTS) ? (B * raon1::TOP_K) : raon1::NUM_EXPERTS;
        llm5090::launch_pdl(raon1::moe_group_tokens_kernel, dim3(1), 128, s,
            topk_ids, B * raon1::TOP_K, exp_offsets, sorted_pairs, y_out, B * raon1::H, 0);
        // Init y_out from shared_out (1 fast D2D copy, e.g. 80 KB for B=8), then the grouped w2 kernel atomicAdds the routed contributions.
        cudaMemcpyAsync(y_out, shared_out, (size_t)B * raon1::H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        dim3 g1((raon1::MOE_INTER + 15) / 16, max_act);
        llm5090::launch_pdl(raon1::moe_nvfp4_w13_grouped_kernel, g1, 128, s,
            d13, w13_scales, w13_gscales, xh, exp_offsets, sorted_pairs, ih);
        dim3 g2((raon1::H + 7) / 8, max_act);
        llm5090::launch_pdl(raon1::moe_nvfp4_w2_grouped_kernel, g2, 128, s,
            d2, w2_scales, w2_gscales, ih, topk_weights, exp_offsets, sorted_pairs, y_out);
    } else {
        raon1::moe_group_tokens_kernel<<<1, 128, 0, s>>>(topk_ids, B * raon1::TOP_K, exp_offsets, sorted_pairs, y_out, B * raon1::H, 1);
        dim3 g1(raon1::MOE_INTER / 16, raon1::NUM_EXPERTS);
        raon1::moe_nvfp4_w13_grouped_tc_kernel<<<g1, 128, 0, s>>>(d13, w13_scales, w13_gscales, xh, exp_offsets, sorted_pairs, ih);
        dim3 g2(raon1::H / 16, raon1::NUM_EXPERTS);
        raon1::moe_nvfp4_w2_grouped_tc_kernel<<<g2, 128, 0, s>>>(d2, w2_scales, w2_gscales, ih, topk_weights, exp_offsets, sorted_pairs, y_out);
        size_t total = (size_t)B * raon1::H;
        raon1::add_vec_f32_kernel<<<(int)((total + 255) / 256), 256, 0, s>>>(y_out, shared_out, total);
    }
}

void raon1_mark_seen_tokens(uint8_t* seen_mask, const int32_t* toks, int32_t count, void* stream) {
    if (count <= 0) return;
    raon1::mark_seen_tokens_kernel<<<(count + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(seen_mask, toks, count);
}

void raon1_lm_head_sample(
    const llm5090::LinearWeight* unembed, const void* x_h,
    uint8_t* seen_mask, const float* pres_pen_ptr,
    int32_t* out_tokens, float* out_logits,
    float* scratch_val, int32_t* scratch_idx,
    const llm5090::SampleConfig* sample_cfg, const int32_t* d_pos,
    int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* xh = static_cast<const __half*>(x_h);
    bool is_mxfp8 = (unembed->kind == llm5090::WeightKind::MXFP8);
    bool is_fp8 = (unembed->kind == llm5090::WeightKind::FP8);
    bool wr = (out_logits != nullptr);
    if (is_mxfp8) {
        const uint8_t* wd = static_cast<const uint8_t*>(unembed->data);
        const uint8_t* ws = unembed->scales;
        if (wr) {
            switch (B) {
                case 1: llm5090::launch_pdl(raon1::lm_head_mxfp8_b1_kernel<true>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 2: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<2, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 3: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<3, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 4: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<4, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 5: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<5, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 6: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<6, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 7: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<7, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 8: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<8, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
            }
        } else {
            switch (B) {
                case 1: llm5090::launch_pdl(raon1::lm_head_mxfp8_b1_kernel<false>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 2: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<2, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 3: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<3, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 4: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<4, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 5: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<5, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 6: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<6, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 7: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<7, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 8: llm5090::launch_pdl(raon1::lm_head_mxfp8_tc_kernel<8, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, ws, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
            }
        }
    } else if (is_fp8) {
        const uint8_t* wd = static_cast<const uint8_t*>(unembed->data);
        const float* rs = unembed->row_scales;
        if (wr) {
            switch (B) {
                case 1: llm5090::launch_pdl(raon1::lm_head_fp8_b1_kernel<true>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 2: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<2, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 3: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<3, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 4: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<4, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 5: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<5, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 6: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<6, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 7: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<7, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 8: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<8, true>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
            }
        } else {
            switch (B) {
                case 1: llm5090::launch_pdl(raon1::lm_head_fp8_b1_kernel<false>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 2: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<2, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 3: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<3, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 4: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<4, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 5: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<5, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 6: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<6, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 7: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<7, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 8: llm5090::launch_pdl(raon1::lm_head_fp8_tc_kernel<8, false>, dim3(raon1::LM_BLOCKS), 128, s, wd, rs, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
            }
        }
    } else {
        const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(unembed->data);
        if (wr) {
            switch (B) {
                case 1: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<1, true>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 2: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<2, true>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 3: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<3, true>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 4: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<4, true>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 5: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<5, true>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 6: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<6, true>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 7: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<7, true>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
                case 8: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<8, true>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, out_logits, scratch_val, scratch_idx); break;
            }
        } else {
            switch (B) {
                case 1: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<1, false>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 2: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<2, false>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 3: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<3, false>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 4: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<4, false>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 5: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<5, false>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 6: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<6, false>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 7: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<7, false>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
                case 8: llm5090::launch_pdl(raon1::lm_head_bf16_kernel<8, false>, dim3(raon1::LM_BLOCKS), 128, s, wb, xh, seen_mask, pres_pen_ptr, (float*)nullptr, scratch_val, scratch_idx); break;
            }
        }
    }
    raon1::argmax_or_stoch_kernel<<<B, 1024, 0, s>>>(
        scratch_val, scratch_idx, out_logits, sample_cfg, d_pos, seen_mask, out_tokens);
}

} // extern "C"

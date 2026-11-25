// Dedicated Blackwell sm_120a Linear GEMV / Prefill GEMM + CUDA Runtime C-ABI for llm5090.
// Supports NVFP4 (block-16 E4M3 + FP32 global scale), FP8 E4M3 (per-row FP32 scale), and BF16.

#include "config.hpp"
#include "common.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace llm5090 {
namespace {

static cublasHandle_t g_cublas = nullptr;

static cublasHandle_t get_cublas(cudaStream_t stream) {
    if (!g_cublas) {
        cublasStatus_t st = cublasCreate(&g_cublas);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "cublasCreate failed: %d\n", (int)st);
            std::exit(1);
        }
        cublasSetMathMode(g_cublas, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(g_cublas, stream);
    return g_cublas;
}

// Fast zero-SMEM L1-cached NVFP4 GEMV (B=1..8, compact 16-weight streaming loads -> 48 warps/SM max occupancy!)
template <int B_CONST>
__global__ void __launch_bounds__(128)
linear_nvfp4_h_kernel(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float global_scale,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint2* w_row = reinterpret_cast<const uint2*>(w_data + (size_t)row * (K >> 1));
    const uint8_t* s_row = w_scales + (size_t)row * (K >> 4);
    int n_blocks16 = K >> 4;

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    for (int blk = lane; blk < n_blocks16; blk += 32) {
        uint2 w8 = ld_stream_u2(w_row + blk);
        float sc = cvt_e4m3_to_float(ld_scale_u8(s_row + blk));
        __half2 wh0, wh1, wh2, wh3;
        int koff = blk << 4;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff);
            uint4 xv0 = __ldg(x4);
            uint4 xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            cvt_e2m1x8_to_half2x4(w8.x, wh0, wh1, wh2, wh3);
            __half2 p0 = __hmul2(wh0, xb0[0]);
            __half2 p1 = __hmul2(wh1, xb0[1]);
            p0 = __hfma2(wh2, xb0[2], p0);
            p1 = __hfma2(wh3, xb0[3], p1);
            cvt_e2m1x8_to_half2x4(w8.y, wh0, wh1, wh2, wh3);
            p0 = __hfma2(wh0, xb1[0], p0);
            p1 = __hfma2(wh1, xb1[1], p1);
            p0 = __hfma2(wh2, xb1[2], p0);
            p1 = __hfma2(wh3, xb1[3], p1);
            float2 pf = __half22float2(__hadd2(p0, p1));
            acc[b] = fmaf(pf.x + pf.y, sc, acc[b]);
        }
    }

    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]) * global_scale;
        if (lane == 0) y[(size_t)b * N + row] = s;
    }
}

// Fast zero-SMEM L1-cached FP8 E4M3 GEMV (B=1..8, 2x128-bit streaming loads = 32 weights/iter!)
template <int B_CONST>
__global__ void __launch_bounds__(128)
linear_fp8_h_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(w_data + (size_t)row * K);
    int n_blocks16 = K >> 4;

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    for (int blk = lane; blk < n_blocks16; blk += 32) {
        uint4 w16 = ld_stream_u4(w_row + blk);
        const uint32_t ws[4] = {w16.x, w16.y, w16.z, w16.w};

        int koff = blk << 4;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff);
            uint4 xv0 = __ldg(x4);
            uint4 xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 p0 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(ws[0] & 0xFFFFu)), xb0[0]);
            __half2 p1 = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(ws[0] >> 16)), xb0[1]);
            p0 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(ws[1] & 0xFFFFu)), xb0[2], p0);
            p1 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(ws[1] >> 16)), xb0[3], p1);
            p0 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(ws[2] & 0xFFFFu)), xb1[0], p0);
            p1 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(ws[2] >> 16)), xb1[1], p1);
            p0 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(ws[3] & 0xFFFFu)), xb1[2], p0);
            p1 = __hfma2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(ws[3] >> 16)), xb1[3], p1);
            float2 pf = __half22float2(__hadd2(p0, p1));
            acc[b] += pf.x + pf.y;
        }
    }

    float rsc = __ldg(row_scales + row);
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]) * rsc;
        if (lane == 0) y[(size_t)b * N + row] = s;
    }
}

// ============================================================================
// Low-Register-Pressure Fused B=1..8 NVFP4 Gate+Up+SwiGLU -> FP16 (48 warps/SM!)
// ============================================================================
template <int B_CONST>
__global__ void __launch_bounds__(128)
fused_nvfp4_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ wg_data,
    const uint8_t* __restrict__ wg_scales,
    float wg_gscale,
    const uint8_t* __restrict__ wu_data,
    const uint8_t* __restrict__ wu_scales,
    float wu_gscale,
    const __half* __restrict__ x_h,
    __half* __restrict__ out_h,
    int N, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint2* g_row = reinterpret_cast<const uint2*>(wg_data + (size_t)row * (K >> 1));
    const uint8_t* gs_row = wg_scales + (size_t)row * (K >> 4);
    const uint2* u_row = reinterpret_cast<const uint2*>(wu_data + (size_t)row * (K >> 1));
    const uint8_t* us_row = wu_scales + (size_t)row * (K >> 4);
    int n_blocks16 = K >> 4;

    float acc_g[B_CONST];
    float acc_u[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) { acc_g[b] = 0.0f; acc_u[b] = 0.0f; }

    for (int blk = lane; blk < n_blocks16; blk += 32) {
        uint2 gw8 = ld_stream_u2(g_row + blk);
        float gsc = cvt_e4m3_to_float(ld_scale_u8(gs_row + blk));
        uint2 uw8 = ld_stream_u2(u_row + blk);
        float usc = cvt_e4m3_to_float(ld_scale_u8(us_row + blk));
        __half2 wh0, wh1, wh2, wh3;

        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + (blk << 4));
            uint4 xv0 = __ldg(x4);
            uint4 xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);

            cvt_e2m1x8_to_half2x4(gw8.x, wh0, wh1, wh2, wh3);
            __half2 p0 = __hmul2(wh0, xb0[0]), p1 = __hmul2(wh1, xb0[1]);
            p0 = __hfma2(wh2, xb0[2], p0); p1 = __hfma2(wh3, xb0[3], p1);
            cvt_e2m1x8_to_half2x4(gw8.y, wh0, wh1, wh2, wh3);
            p0 = __hfma2(wh0, xb1[0], p0); p1 = __hfma2(wh1, xb1[1], p1);
            p0 = __hfma2(wh2, xb1[2], p0); p1 = __hfma2(wh3, xb1[3], p1);
            float2 pf = __half22float2(__hadd2(p0, p1));
            acc_g[b] = fmaf(pf.x + pf.y, gsc, acc_g[b]);

            cvt_e2m1x8_to_half2x4(uw8.x, wh0, wh1, wh2, wh3);
            __half2 q0 = __hmul2(wh0, xb0[0]), q1 = __hmul2(wh1, xb0[1]);
            q0 = __hfma2(wh2, xb0[2], q0); q1 = __hfma2(wh3, xb0[3], q1);
            cvt_e2m1x8_to_half2x4(uw8.y, wh0, wh1, wh2, wh3);
            q0 = __hfma2(wh0, xb1[0], q0); q1 = __hfma2(wh1, xb1[1], q1);
            q0 = __hfma2(wh2, xb1[2], q0); q1 = __hfma2(wh3, xb1[3], q1);
            float2 qf = __half22float2(__hadd2(q0, q1));
            acc_u[b] = fmaf(qf.x + qf.y, usc, acc_u[b]);
        }
    }

    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float g = warp_sum(acc_g[b]) * wg_gscale;
        float u = warp_sum(acc_u[b]) * wu_gscale;
        if (lane == 0) {
            float sg = g / (1.0f + expf(-g));
            out_h[(size_t)b * N + row] = __float2half(sg * u);
        }
    }
}

// Per-row BF16 -> FP8 E4M3 weight quantizer (used at load time for MTP head: 2x smaller & 2x faster!)
__global__ void __launch_bounds__(256)
bf16_to_fp8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ row_scales,
    int rows,
    int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const __nv_bfloat16* sr = src + (size_t)r * cols;
    uint8_t* dr = dst_fp8 + (size_t)r * cols;

    float mx = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        mx = fmaxf(mx, fabsf(__bfloat162float(sr[c])));
    }
    mx = warp_max(mx);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    __shared__ float s_inv;
    if (warp == 0) {
        float m = warp_max((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) {
            float sc = fmaxf(m / 448.0f, 1e-8f);
            row_scales[r] = sc;
            s_inv = 1.0f / sc;
        }
    }
    __syncthreads();
    float inv = s_inv;
    for (int c = tid; c < cols; c += 256) {
        __nv_fp8_e4m3 q(__bfloat162float(sr[c]) * inv);
        dr[c] = q.__x;
    }
}

// ============================================================================
// Fused B=1 GDN Input Projections (in_proj_qkv + in_proj_z + in_proj_a + in_proj_b)
// ============================================================================
__global__ void __launch_bounds__(128)
fused_gdn_in_proj_b1_kernel(
    const uint8_t* __restrict__ w_qkv, const float* __restrict__ s_qkv,
    const uint8_t* __restrict__ w_z,   const float* __restrict__ s_z,
    const __nv_bfloat16* __restrict__ w_a,
    const __nv_bfloat16* __restrict__ w_b,
    const __half* __restrict__ x_h,
    float* __restrict__ out_qkv,
    float* __restrict__ out_z,
    float* __restrict__ out_a,
    float* __restrict__ out_b) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = blockIdx.x * 4 + warp;
    constexpr int N_QKV = GDN_CONV_DIM; // 10240
    constexpr int N_Z   = GDN_VAL_DIM;  // 6144
    constexpr int N_AB  = GDN_NUM_V_HEADS; // 48
    constexpr int K = HIDDEN; // 5120

    if (gid < N_QKV + N_Z) {
        bool is_z = (gid >= N_QKV);
        int row = is_z ? (gid - N_QKV) : gid;
        const uint4* wr = reinterpret_cast<const uint4*>((is_z ? w_z : w_qkv) + (size_t)row * K);
        float rsc = __ldg((is_z ? s_z : s_qkv) + row);
        float acc = 0.0f;
        for (int blk = lane; blk < (K >> 4); blk += 32) {
            uint4 w16 = ld_stream_u4(wr + blk);
            const uint32_t ws[4] = {w16.x, w16.y, w16.z, w16.w};
            const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (blk << 4));
            uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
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
        float s = warp_sum(acc) * rsc;
        if (lane == 0) {
            if (is_z) out_z[row] = s;
            else out_qkv[row] = s;
        }
    } else if (gid < N_QKV + N_Z + 2 * N_AB) {
        int rem = gid - (N_QKV + N_Z);
        bool is_b = (rem >= N_AB);
        int row = is_b ? (rem - N_AB) : rem;
        const __nv_bfloat16* wr = (is_b ? w_b : w_a) + (size_t)row * K;
        float acc = 0.0f;
        for (int k = lane * 4; k < K; k += 128) {
            float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(x_h + k));
            float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(x_h + k + 2));
            acc = fmaf(__bfloat162float(wr[k + 0]), x0.x, acc);
            acc = fmaf(__bfloat162float(wr[k + 1]), x0.y, acc);
            acc = fmaf(__bfloat162float(wr[k + 2]), x1.x, acc);
            acc = fmaf(__bfloat162float(wr[k + 3]), x1.y, acc);
        }
        float s = warp_sum(acc);
        if (lane == 0) {
            if (is_b) out_b[row] = s;
            else out_a[row] = s;
        }
    }
}

// ============================================================================
// Fused B=1 Full Attention QKV Projection (q_proj + k_proj + v_proj in 1 launch!)
// ============================================================================
__global__ void __launch_bounds__(128)
fused_full_qkv_b1_kernel(
    const uint8_t* __restrict__ wq, const float* __restrict__ sq,
    const uint8_t* __restrict__ wk, const float* __restrict__ sk,
    const uint8_t* __restrict__ wv, const float* __restrict__ sv,
    const __half* __restrict__ x_h,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = blockIdx.x * 4 + warp;
    constexpr int NQ = QG_DIM; // 12288
    constexpr int NK = KV_DIM; // 1024
    constexpr int K = HIDDEN;  // 5120
    if (gid >= NQ + 2 * NK) return;

    const uint8_t* wp;
    const float* sp;
    float* op;
    int row;
    if (gid < NQ) { wp = wq; sp = sq; op = out_q; row = gid; }
    else if (gid < NQ + NK) { wp = wk; sp = sk; op = out_k; row = gid - NQ; }
    else { wp = wv; sp = sv; op = out_v; row = gid - NQ - NK; }

    const uint4* wr = reinterpret_cast<const uint4*>(wp + (size_t)row * K);
    float acc = 0.0f;
    for (int blk = lane; blk < (K >> 4); blk += 32) {
        uint4 w16 = ld_stream_u4(wr + blk);
        const uint32_t ws[4] = {w16.x, w16.y, w16.z, w16.w};
        const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (blk << 4));
        uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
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
    float s = warp_sum(acc) * __ldg(sp + row);
    if (lane == 0) op[row] = s;
}

__global__ void dequant_nvfp4_to_f16_kernel(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    __half* __restrict__ out_f16,
    size_t total_blocks) {
    size_t bidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bidx >= total_blocks) return;
    uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w_data) + bidx);
    __half2 hsc = __float2half2_rn(cvt_e4m3_to_float(__ldg(w_scales + bidx)));
    __half2 h[8];
    cvt_e2m1x8_to_half2x4(w8.x, h[0], h[1], h[2], h[3]);
    cvt_e2m1x8_to_half2x4(w8.y, h[4], h[5], h[6], h[7]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = __hmul2(h[i], hsc);
    uint4* dst4 = reinterpret_cast<uint4*>(out_f16 + bidx * 16);
    dst4[0] = *reinterpret_cast<const uint4*>(&h[0]);
    dst4[1] = *reinterpret_cast<const uint4*>(&h[4]);
}

__global__ void dequant_fp8_to_f16_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    __half* __restrict__ out_f16,
    int N, int K) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * (K >> 1);
    if (idx >= total) return;
    int row = (int)(idx / (K >> 1));
    float sc = __ldg(row_scales + row);
    uint16_t raw2 = __ldg(reinterpret_cast<const uint16_t*>(w_data) + idx);
    float2 f = __half22float2(cvt_e4m3x2_to_half2(raw2));
    reinterpret_cast<__half2*>(out_f16)[idx] = __floats2half2_rn(f.x * sc, f.y * sc);
}

__global__ void f16_to_bf16_kernel(
    const __half* __restrict__ src_f16,
    __nv_bfloat16* __restrict__ dst_bf16,
    size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        uint2 h4 = *reinterpret_cast<const uint2*>(src_f16 + i);
        const __half2* hp = reinterpret_cast<const __half2*>(&h4);
        float2 f0 = __half22float2(hp[0]);
        float2 f1 = __half22float2(hp[1]);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
        uint2 out;
        out.x = *reinterpret_cast<uint32_t*>(&b0);
        out.y = *reinterpret_cast<uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(dst_bf16 + i) = out;
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) {
            dst_bf16[k] = __float2bfloat16(__half2float(src_f16[k]));
        }
    }
}

template <int B_CONST>
void dispatch_linear_h_b(const LinearWeight& w, const __half* x_h, float* y, cudaStream_t s) {
    int grid = (w.rows + 3) / 4;
    if (w.kind == WeightKind::NVFP4) {
        if constexpr (B_CONST == 1) {
            launch_pdl(linear_nvfp4_h_kernel<1>, dim3(grid), 128, s,
                static_cast<const uint8_t*>(w.data), w.scales, w.global_scale, x_h, y, w.rows, w.cols);
        } else {
            linear_nvfp4_h_kernel<B_CONST><<<grid, 128, 0, s>>>(
                static_cast<const uint8_t*>(w.data), w.scales, w.global_scale, x_h, y, w.rows, w.cols);
        }
    } else if (w.kind == WeightKind::FP8) {
        if constexpr (B_CONST == 1) {
            launch_pdl(linear_fp8_h_kernel<1>, dim3(grid), 128, s,
                static_cast<const uint8_t*>(w.data), w.row_scales, x_h, y, w.rows, w.cols);
        } else {
            linear_fp8_h_kernel<B_CONST><<<grid, 128, 0, s>>>(
                static_cast<const uint8_t*>(w.data), w.row_scales, x_h, y, w.rows, w.cols);
        }
    }
}

} // namespace
} // namespace llm5090

extern "C" {

// --- Minimal CUDA Runtime C-ABI ---
int32_t le5090_cuda_malloc(void** ptr, size_t bytes) { return (int32_t)cudaMalloc(ptr, bytes); }
int32_t le5090_cuda_free(void* ptr) { return (int32_t)cudaFree(ptr); }
int32_t le5090_cuda_malloc_host_pinned(void** ptr, size_t bytes, uint8_t mapped) {
    unsigned int flags = mapped ? cudaHostAllocMapped : cudaHostAllocDefault;
    return (int32_t)cudaHostAlloc(ptr, bytes, flags);
}
int32_t le5090_cuda_free_host(void* ptr) { return (int32_t)cudaFreeHost(ptr); }
int32_t le5090_cuda_host_get_device_pointer(void** dev_ptr, void* host_ptr) {
    return (int32_t)cudaHostGetDevicePointer(dev_ptr, host_ptr, 0);
}
int32_t le5090_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    return (int32_t)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}
int32_t le5090_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return (int32_t)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}
int32_t le5090_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int32_t)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream));
}
int32_t le5090_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int32_t)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream));
}
int32_t le5090_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int32_t)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream));
}
void qwen38_bf16_to_fp8_rowwise(const void* src_bf16, void* dst_fp8, float* row_scales, int32_t rows, int32_t cols) {
    llm5090::bf16_to_fp8_rowwise_kernel<<<rows, 256>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), static_cast<uint8_t*>(dst_fp8), row_scales, rows, cols);
}
int32_t le5090_cuda_memset_async(void* dst, int32_t val, size_t bytes, void* stream) {
    return (int32_t)cudaMemsetAsync(dst, val, bytes, static_cast<cudaStream_t>(stream));
}
int32_t le5090_cuda_device_sync() { return (int32_t)cudaDeviceSynchronize(); }
int32_t le5090_cuda_stream_create(void** out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    *out_stream = static_cast<void*>(s);
    return (int32_t)err;
}
int32_t le5090_cuda_stream_destroy(void* stream) {
    return (int32_t)cudaStreamDestroy(static_cast<cudaStream_t>(stream));
}
int32_t le5090_cuda_stream_sync(void* stream) {
    return (int32_t)cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
}
int32_t le5090_cuda_graph_begin(void* stream) {
    return (int32_t)cudaStreamBeginCapture(static_cast<cudaStream_t>(stream), cudaStreamCaptureModeRelaxed);
}
int32_t le5090_cuda_graph_end_instantiate(void* stream, void** out_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph);
    if (err != cudaSuccess) return (int32_t)err;
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    *out_exec = static_cast<void*>(exec);
    return (int32_t)err;
}
int32_t le5090_cuda_graph_launch(void* exec, void* stream) {
    return (int32_t)cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(stream));
}
int32_t le5090_cuda_graph_destroy(void* exec) {
    return (int32_t)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec));
}

// --- Linear GEMV (B <= 8) & cuBLAS Tensor Core Prefill GEMM (B > 8) ---
void le5090_launch_linear_h(
    const llm5090::LinearWeight* w, const void* x_h, float* y, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* xh = static_cast<const __half*>(x_h);
    switch (B) {
        case 1: llm5090::dispatch_linear_h_b<1>(*w, xh, y, s); break;
        case 2: llm5090::dispatch_linear_h_b<2>(*w, xh, y, s); break;
        case 3: llm5090::dispatch_linear_h_b<3>(*w, xh, y, s); break;
        case 4: llm5090::dispatch_linear_h_b<4>(*w, xh, y, s); break;
        case 5: llm5090::dispatch_linear_h_b<5>(*w, xh, y, s); break;
        case 6: llm5090::dispatch_linear_h_b<6>(*w, xh, y, s); break;
        case 7: llm5090::dispatch_linear_h_b<7>(*w, xh, y, s); break;
        case 8: llm5090::dispatch_linear_h_b<8>(*w, xh, y, s); break;
        default: break;
    }
}

void le5090_launch_prefill_gemm_h(
    const llm5090::LinearWeight* w, const void* x_h, float* y, void* w_f16_scratch, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    cublasHandle_t h = llm5090::get_cublas(s);
    float beta = 0.0f;
    if (w->kind == llm5090::WeightKind::BF16) {
        size_t x_elems = (size_t)B * w->cols;
        __nv_bfloat16* x_bf16 = static_cast<__nv_bfloat16*>(w_f16_scratch);
        int blocks = (int)((((x_elems + 3) / 4) + 255) / 256);
        llm5090::f16_to_bf16_kernel<<<blocks, 256, 0, s>>>(static_cast<const __half*>(x_h), x_bf16, x_elems);
        float alpha = 1.0f;
        cublasStatus_t st = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            w->rows, B, w->cols,
            &alpha, w->data, CUDA_R_16BF, w->cols,
            x_bf16, CUDA_R_16BF, w->cols,
            &beta, y, CUDA_R_32F, w->rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "cublasGemmEx(BF16) failed: %d\n", (int)st);
            std::exit(1);
        }
        return;
    }

    __half* wf16 = static_cast<__half*>(w_f16_scratch);
    if (w->kind == llm5090::WeightKind::NVFP4) {
        size_t total_blocks = (size_t)w->rows * (w->cols >> 4);
        llm5090::dequant_nvfp4_to_f16_kernel<<<(int)((total_blocks + 255) / 256), 256, 0, s>>>(
            static_cast<const uint8_t*>(w->data), w->scales, wf16, total_blocks);
    } else {
        size_t total_pairs = (size_t)w->rows * (w->cols >> 1);
        llm5090::dequant_fp8_to_f16_kernel<<<(int)((total_pairs + 255) / 256), 256, 0, s>>>(
            static_cast<const uint8_t*>(w->data), w->row_scales, wf16, w->rows, w->cols);
    }
    float alpha = (w->kind == llm5090::WeightKind::NVFP4) ? w->global_scale : 1.0f;
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        w->rows, B, w->cols,
        &alpha, wf16, CUDA_R_16F, w->cols,
        static_cast<const __half*>(x_h), CUDA_R_16F, w->cols,
        &beta, y, CUDA_R_32F, w->rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasGemmEx failed: %d\n", (int)st);
        std::exit(1);
    }
}

void le5090_launch_fused_gate_up_swiglu_b1(
    const llm5090::LinearWeight* w_gate,
    const llm5090::LinearWeight* w_up,
    const void* x_h,
    void* out_h,
    void* stream) {
    int grid = (w_gate->rows + 3) / 4;
    llm5090::launch_pdl(
        llm5090::fused_nvfp4_gate_up_swiglu_kernel<1>,
        dim3(grid), 128, static_cast<cudaStream_t>(stream),
        static_cast<const uint8_t*>(w_gate->data), w_gate->scales, w_gate->global_scale,
        static_cast<const uint8_t*>(w_up->data), w_up->scales, w_up->global_scale,
        static_cast<const __half*>(x_h), static_cast<__half*>(out_h), w_gate->rows, w_gate->cols);
}

void le5090_launch_fused_gate_up_swiglu(
    const llm5090::LinearWeight* w_gate,
    const llm5090::LinearWeight* w_up,
    const void* x_h,
    void* out_h,
    int32_t B,
    void* stream) {
    int grid = (w_gate->rows + 3) / 4;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint8_t* gd = static_cast<const uint8_t*>(w_gate->data);
    const uint8_t* ud = static_cast<const uint8_t*>(w_up->data);
    const __half* xh = static_cast<const __half*>(x_h);
    __half* oh = static_cast<__half*>(out_h);
    switch (B) {
        case 1: llm5090::launch_pdl(llm5090::fused_nvfp4_gate_up_swiglu_kernel<1>, dim3(grid), 128, s, gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 2: llm5090::fused_nvfp4_gate_up_swiglu_kernel<2><<<grid, 128, 0, s>>>(gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 3: llm5090::fused_nvfp4_gate_up_swiglu_kernel<3><<<grid, 128, 0, s>>>(gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 4: llm5090::fused_nvfp4_gate_up_swiglu_kernel<4><<<grid, 128, 0, s>>>(gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 5: llm5090::fused_nvfp4_gate_up_swiglu_kernel<5><<<grid, 128, 0, s>>>(gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 6: llm5090::fused_nvfp4_gate_up_swiglu_kernel<6><<<grid, 128, 0, s>>>(gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 7: llm5090::fused_nvfp4_gate_up_swiglu_kernel<7><<<grid, 128, 0, s>>>(gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 8: llm5090::fused_nvfp4_gate_up_swiglu_kernel<8><<<grid, 128, 0, s>>>(gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        default: break;
    }
}

void le5090_launch_fused_gdn_in_proj_b1(
    const llm5090::LinearWeight* w_qkv,
    const llm5090::LinearWeight* w_z,
    const void* w_a,
    const void* w_b,
    const void* x_h,
    float* out_qkv,
    float* out_z,
    float* out_a,
    float* out_b,
    void* stream) {
    constexpr int TOTAL = llm5090::GDN_CONV_DIM + llm5090::GDN_VAL_DIM + 2 * llm5090::GDN_NUM_V_HEADS;
    int grid = (TOTAL + 3) / 4;
    llm5090::launch_pdl(
        llm5090::fused_gdn_in_proj_b1_kernel,
        dim3(grid), 128, static_cast<cudaStream_t>(stream),
        static_cast<const uint8_t*>(w_qkv->data), w_qkv->row_scales,
        static_cast<const uint8_t*>(w_z->data), w_z->row_scales,
        static_cast<const __nv_bfloat16*>(w_a), static_cast<const __nv_bfloat16*>(w_b),
        static_cast<const __half*>(x_h), out_qkv, out_z, out_a, out_b);
}

void le5090_launch_fused_full_qkv_b1(
    const llm5090::LinearWeight* w_q,
    const llm5090::LinearWeight* w_k,
    const llm5090::LinearWeight* w_v,
    const void* x_h,
    float* out_q,
    float* out_k,
    float* out_v,
    void* stream) {
    constexpr int TOTAL = llm5090::QG_DIM + 2 * llm5090::KV_DIM;
    int grid = (TOTAL + 3) / 4;
    llm5090::launch_pdl(
        llm5090::fused_full_qkv_b1_kernel,
        dim3(grid), 128, static_cast<cudaStream_t>(stream),
        static_cast<const uint8_t*>(w_q->data), w_q->row_scales,
        static_cast<const uint8_t*>(w_k->data), w_k->row_scales,
        static_cast<const uint8_t*>(w_v->data), w_v->row_scales,
        static_cast<const __half*>(x_h), out_q, out_k, out_v);
}

} // extern "C"

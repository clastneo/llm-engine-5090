// Dedicated Blackwell sm_120a Linear GEMV / Prefill GEMM + CUDA Runtime C-ABI for llm5090.
// Supports NVFP4 (block-16 E4M3 + FP32 global scale), FP8 E4M3 (per-row FP32 scale), and BF16.
// Optimized with:
// - 128-bit streaming loads (uint4 = 32 NVFP4 weights + uint16_t = 2 scales)
// - Hoisted weight dequantization OUTSIDE the B=1..8 batch loop (5-8x fewer PTX cvt ops!)
// - Fused B=1..8 GDN Input Projections (qkv + z + a + b) & Full Attention QKV
// - Fused B=1..8 NVFP4 Gate+Up+SwiGLU
// - Load-time BF16 -> FP8 & BF16 -> NVFP4 quantizers (for fast lossless MTP/DSpark heads)

#include "config.hpp"
#include "common.cuh"

#include <cublasLt.h>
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

// Helper: dot product of 16 pre-dequantized weights (8 half2) with 16 FP16 activations
__device__ __forceinline__ float dot16_h2(const __half2 (&wh)[8], const uint4* x4) {
    uint4 xv0 = __ldg(x4);
    uint4 xv1 = __ldg(x4 + 1);
    const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
    const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
    __half2 p0 = __hmul2(wh[0], xb0[0]);
    __half2 p1 = __hmul2(wh[1], xb0[1]);
    p0 = __hfma2(wh[2], xb0[2], p0);
    p1 = __hfma2(wh[3], xb0[3], p1);
    p0 = __hfma2(wh[4], xb1[0], p0);
    p1 = __hfma2(wh[5], xb1[1], p1);
    p0 = __hfma2(wh[6], xb1[2], p0);
    p1 = __hfma2(wh[7], xb1[3], p1);
    float2 pf = __half22float2(__hadd2(p0, p1));
    return pf.x + pf.y;
}

// Fast zero-SMEM L1-cached NVFP4 GEMV (B=1..8, 128-bit 32-weight streaming loads, hoisted dequant!)
template <int B_CONST>
__global__ void __launch_bounds__(128)
linear_nvfp4_h_kernel(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float global_scale,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K) {
    pdl_wait();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(w_data + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(w_scales + (size_t)row * (K >> 4));
    int n_pairs32 = K >> 5;

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    for (int pair = lane; pair < n_pairs32; pair += 32) {
        uint4 w16 = ld_stream_u4(w_row + pair);
        uint16_t sc2 = ld_scale_u16(s_row + pair);
        float2 scf = __half22float2(cvt_e4m3x2_to_half2(sc2));
        int koff = pair << 5;

        if constexpr (B_CONST <= 6) {
            // First block of 16 weights: dequantize ONCE, reuse across all B tokens!
            __half2 wh[8];
            cvt_e2m1x8_to_half2x4(w16.x, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(w16.y, wh[4], wh[5], wh[6], wh[7]);
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff);
                acc[b] = fmaf(dot16_h2(wh, x4), scf.x, acc[b]);
            }

            // Second block of 16 weights: dequantize ONCE, reuse across all B tokens!
            cvt_e2m1x8_to_half2x4(w16.z, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(w16.w, wh[4], wh[5], wh[6], wh[7]);
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff + 16);
                acc[b] = fmaf(dot16_h2(wh, x4), scf.y, acc[b]);
            }
        } else {
            // Low-register 8-weight sub-blocks for B=7..8 (eliminates local stack spills!)
            __half2 wh[4];
            auto accum8 = [&](uint32_t packed8, int k_sub, float sc) {
                cvt_e2m1x8_to_half2x4(packed8, wh[0], wh[1], wh[2], wh[3]);
                #pragma unroll
                for (int b = 0; b < B_CONST; ++b) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * K + k_sub));
                    const __half2* xb = reinterpret_cast<const __half2*>(&xv);
                    __half2 s0 = __hmul2(wh[0], xb[0]);
                    __half2 s1 = __hmul2(wh[1], xb[1]);
                    s0 = __hfma2(wh[2], xb[2], s0);
                    s1 = __hfma2(wh[3], xb[3], s1);
                    __half2 s = __hadd2(s0, s1);
                    float2 f = __half22float2(s);
                    acc[b] = fmaf(f.x + f.y, sc, acc[b]);
                }
            };
            accum8(w16.x, koff + 0,  scf.x);
            accum8(w16.y, koff + 8,  scf.x);
            accum8(w16.z, koff + 16, scf.y);
            accum8(w16.w, koff + 24, scf.y);
        }
    }

    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]) * global_scale;
        if (lane == 0) y[(size_t)b * N + row] = s;
    }
    pdl_trigger();
}

// Fast zero-SMEM L1-cached FP8 E4M3 GEMV (B=1..8, hoisted dequant outside B loop!)
template <int B_CONST>
__global__ void __launch_bounds__(128)
linear_fp8_h_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K) {
    pdl_wait();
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
        __half2 wh[8];
        wh[0] = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.x & 0xFFFFu));
        wh[1] = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.x >> 16));
        wh[2] = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.y & 0xFFFFu));
        wh[3] = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.y >> 16));
        wh[4] = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.z & 0xFFFFu));
        wh[5] = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.z >> 16));
        wh[6] = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.w & 0xFFFFu));
        wh[7] = cvt_e4m3x2_to_half2(static_cast<uint16_t>(w16.w >> 16));

        int koff = blk << 4;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff);
            acc[b] += dot16_h2(wh, x4);
        }
    }

    float rsc = __ldg(row_scales + row);
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]) * rsc;
        if (lane == 0) y[(size_t)b * N + row] = s;
    }
    pdl_trigger();
}

// ============================================================================
// Low-Register-Pressure Fused B=1..8 NVFP4 Gate+Up+SwiGLU -> FP16
// Uses 128-bit streaming loads + hoisted dequant outside B loop!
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
    pdl_wait();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* g_row = reinterpret_cast<const uint4*>(wg_data + (size_t)row * (K >> 1));
    const uint16_t* gs_row = reinterpret_cast<const uint16_t*>(wg_scales + (size_t)row * (K >> 4));
    int n_pairs32 = K >> 5;

    // Pass 1: Gate projection only (keeps register footprint compact -> 0 spills, high SM occupancy!)
    // x_h (10..80 KiB for B=1..8) stays 100% L1/L2 hot across Pass 1 -> Pass 2!
    float acc_g[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc_g[b] = 0.0f;

    for (int pair = lane; pair < n_pairs32; pair += 32) {
        uint4 gw16 = ld_stream_u4(g_row + pair);
        float2 gsc = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(gs_row + pair)));
        int koff = pair << 5;
        if constexpr (B_CONST <= 4) {
            __half2 wh[8];
            cvt_e2m1x8_to_half2x4(gw16.x, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(gw16.y, wh[4], wh[5], wh[6], wh[7]);
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff);
                acc_g[b] = fmaf(dot16_h2(wh, x4), gsc.x, acc_g[b]);
            }
            cvt_e2m1x8_to_half2x4(gw16.z, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(gw16.w, wh[4], wh[5], wh[6], wh[7]);
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff + 16);
                acc_g[b] = fmaf(dot16_h2(wh, x4), gsc.y, acc_g[b]);
            }
        } else {
            __half2 wh[4];
            auto accum8_g = [&](uint32_t packed8, int k_sub, float sc) {
                cvt_e2m1x8_to_half2x4(packed8, wh[0], wh[1], wh[2], wh[3]);
                #pragma unroll
                for (int b = 0; b < B_CONST; ++b) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * K + k_sub));
                    const __half2* xb = reinterpret_cast<const __half2*>(&xv);
                    __half2 s0 = __hmul2(wh[0], xb[0]);
                    __half2 s1 = __hmul2(wh[1], xb[1]);
                    s0 = __hfma2(wh[2], xb[2], s0);
                    s1 = __hfma2(wh[3], xb[3], s1);
                    float2 f = __half22float2(__hadd2(s0, s1));
                    acc_g[b] = fmaf(f.x + f.y, sc, acc_g[b]);
                }
            };
            accum8_g(gw16.x, koff + 0,  gsc.x);
            accum8_g(gw16.y, koff + 8,  gsc.x);
            accum8_g(gw16.z, koff + 16, gsc.y);
            accum8_g(gw16.w, koff + 24, gsc.y);
        }
    }

    // Reduce gate and store silu(g) into shared memory (only 4 warps * 8 = 128B smem!)
    // so acc_g[B] registers are 100% freed BEFORE Pass 2 begins!
    __shared__ float sm_sg[4][B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float g = warp_sum(acc_g[b]) * wg_gscale;
        if (lane == 0) sm_sg[warp][b] = g * fast_sigmoid(g);
    }

    // Pass 2: Up projection only (reuses the exact same registers -> ~40-48 regs total even at B=8!)
    const uint4* u_row = reinterpret_cast<const uint4*>(wu_data + (size_t)row * (K >> 1));
    const uint16_t* us_row = reinterpret_cast<const uint16_t*>(wu_scales + (size_t)row * (K >> 4));
    float acc_u[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc_u[b] = 0.0f;

    for (int pair = lane; pair < n_pairs32; pair += 32) {
        uint4 uw16 = ld_stream_u4(u_row + pair);
        float2 usc = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(us_row + pair)));
        int koff = pair << 5;
        if constexpr (B_CONST <= 4) {
            __half2 wh[8];
            cvt_e2m1x8_to_half2x4(uw16.x, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(uw16.y, wh[4], wh[5], wh[6], wh[7]);
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff);
                acc_u[b] = fmaf(dot16_h2(wh, x4), usc.x, acc_u[b]);
            }
            cvt_e2m1x8_to_half2x4(uw16.z, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(uw16.w, wh[4], wh[5], wh[6], wh[7]);
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff + 16);
                acc_u[b] = fmaf(dot16_h2(wh, x4), usc.y, acc_u[b]);
            }
        } else {
            __half2 wh[4];
            auto accum8_u = [&](uint32_t packed8, int k_sub, float sc) {
                cvt_e2m1x8_to_half2x4(packed8, wh[0], wh[1], wh[2], wh[3]);
                #pragma unroll
                for (int b = 0; b < B_CONST; ++b) {
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * K + k_sub));
                    const __half2* xb = reinterpret_cast<const __half2*>(&xv);
                    __half2 s0 = __hmul2(wh[0], xb[0]);
                    __half2 s1 = __hmul2(wh[1], xb[1]);
                    s0 = __hfma2(wh[2], xb[2], s0);
                    s1 = __hfma2(wh[3], xb[3], s1);
                    float2 f = __half22float2(__hadd2(s0, s1));
                    acc_u[b] = fmaf(f.x + f.y, sc, acc_u[b]);
                }
            };
            accum8_u(uw16.x, koff + 0,  usc.x);
            accum8_u(uw16.y, koff + 8,  usc.x);
            accum8_u(uw16.z, koff + 16, usc.y);
            accum8_u(uw16.w, koff + 24, usc.y);
        }
    }

    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float u = warp_sum(acc_u[b]) * wu_gscale;
        if (lane == 0) {
            out_h[(size_t)b * N + row] = __float2half(sm_sg[warp][b] * u);
        }
    }
    pdl_trigger();
}

// ============================================================================
// Zero-Shuffle 64B-Coalesced Blackwell Tensor Core Helpers (mma.m16n8k16)
// Every warp loads 64 contiguous bytes/row (4 threads x 16B ld_stream_u4 = 100% HBM sector util!)
// Because A (weights) & B (activations) share identical K-slice assignment across t=0..3,
// mma.m16n8k16 computes the exact FP32-accumulated dot product with ZERO __shfl_sync!
// ============================================================================
__device__ __forceinline__ void mma_nvfp4_chunk32(
    float& d0, float& d1, float& d2, float& d3,
    uint4 raw0, uint4 raw1,
    __half2 s0_lo, __half2 s0_hi, __half2 s1_lo, __half2 s1_hi,
    uint4 xq0, uint4 xq1, uint4 xq2, uint4 xq3) {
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

__device__ __forceinline__ void mma_fp8_chunk16(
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

// Blackwell Tensor Core mma.sync.aligned.m16n8k16 NVFP4 GEMV (B = 2..8, 64B coalesced, 0 shuffles!)
template <int B_CONST>
__global__ void __launch_bounds__(128)
linear_nvfp4_tc_kernel(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float global_scale,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K) {
    pdl_wait();
    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..3 (split-K across 4 warps)
    int lane = tid & 31;
    int g = lane >> 2;     // 0..7
    int t = lane & 3;      // 0..3

    int row_base = blockIdx.x * 16;
    int r0 = row_base + g;
    int r1 = r0 + 8;
    bool v0 = (r0 < N);
    bool v1 = (r1 < N);

    const uint4* wr0 = reinterpret_cast<const uint4*>(w_data + (size_t)(v0 ? r0 : 0) * (K >> 1));
    const uint4* wr1 = reinterpret_cast<const uint4*>(w_data + (size_t)(v1 ? r1 : 0) * (K >> 1));
    const uint16_t* sr0 = reinterpret_cast<const uint16_t*>(w_scales + (size_t)(v0 ? r0 : 0) * (K >> 4));
    const uint16_t* sr1 = reinterpret_cast<const uint16_t*>(w_scales + (size_t)(v1 ? r1 : 0) * (K >> 4));

    int n_chunks32 = K >> 5;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int base_c = warp * 4; base_c < n_chunks32; base_c += 16) {
        int c = base_c + t;
        bool vc = (c < n_chunks32);
        uint4 raw0 = (v0 && vc) ? ld_stream_u4(wr0 + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 raw1 = (v1 && vc) ? ld_stream_u4(wr1 + c) : make_uint4(0u, 0u, 0u, 0u);
        __half2 hsc0 = (v0 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(sr0 + c)) : __float2half2_rn(0.0f);
        __half2 hsc1 = (v1 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(sr1 + c)) : __float2half2_rn(0.0f);

        uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0, xq2 = xq0, xq3 = xq0;
        if (g < B_CONST && vc) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)g * K + (c << 5));
            xq0 = __ldg(xp + 0); xq1 = __ldg(xp + 1);
            xq2 = __ldg(xp + 2); xq3 = __ldg(xp + 3);
        }
        mma_nvfp4_chunk32(d0, d1, d2, d3, raw0, raw1,
            __low2half2(hsc0), __high2half2(hsc0), __low2half2(hsc1), __high2half2(hsc1),
            xq0, xq1, xq2, xq3);
    }

    __shared__ float sm[4][16][8];
    sm[warp][g][t * 2 + 0] = d0;
    sm[warp][g][t * 2 + 1] = d1;
    sm[warp][g + 8][t * 2 + 0] = d2;
    sm[warp][g + 8][t * 2 + 1] = d3;
    __syncthreads();

    int r_loc = tid >> 3; // 0..15
    int b = tid & 7;      // 0..7
    int out_row = row_base + r_loc;
    if (b < B_CONST && out_row < N) {
        float s = (sm[0][r_loc][b] + sm[1][r_loc][b] + sm[2][r_loc][b] + sm[3][r_loc][b]) * global_scale;
        y[(size_t)b * N + out_row] = s;
    }
    pdl_trigger();
}

// Blackwell Tensor Core mma.sync.aligned.m16n8k16 FP8 GEMV (B = 2..8, 64B coalesced, 0 shuffles!)
template <int B_CONST>
__global__ void __launch_bounds__(128)
linear_fp8_tc_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K) {
    pdl_wait();
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int row_base = blockIdx.x * 16;
    int r0 = row_base + g;
    int r1 = r0 + 8;
    bool v0 = (r0 < N);
    bool v1 = (r1 < N);

    const uint4* wr0 = reinterpret_cast<const uint4*>(w_data + (size_t)(v0 ? r0 : 0) * K);
    const uint4* wr1 = reinterpret_cast<const uint4*>(w_data + (size_t)(v1 ? r1 : 0) * K);

    int n_chunks16 = K >> 4;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int base_c = warp * 4; base_c < n_chunks16; base_c += 16) {
        int c = base_c + t;
        bool vc = (c < n_chunks16);
        uint4 raw0 = (v0 && vc) ? ld_stream_u4(wr0 + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 raw1 = (v1 && vc) ? ld_stream_u4(wr1 + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0;
        if (g < B_CONST && vc) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)g * K + (c << 4));
            xq0 = __ldg(xp + 0); xq1 = __ldg(xp + 1);
        }
        mma_fp8_chunk16(d0, d1, d2, d3, raw0, raw1, xq0, xq1);
    }

    __shared__ float sm[4][16][8];
    sm[warp][g][t * 2 + 0] = d0;
    sm[warp][g][t * 2 + 1] = d1;
    sm[warp][g + 8][t * 2 + 0] = d2;
    sm[warp][g + 8][t * 2 + 1] = d3;
    __syncthreads();

    int r_loc = tid >> 3;
    int b = tid & 7;
    int out_row = row_base + r_loc;
    if (b < B_CONST && out_row < N) {
        float rsc = __ldg(row_scales + out_row);
        float s = (sm[0][r_loc][b] + sm[1][r_loc][b] + sm[2][r_loc][b] + sm[3][r_loc][b]) * rsc;
        y[(size_t)b * N + out_row] = s;
    }
    pdl_trigger();
}

// ============================================================================
// Blackwell Tensor Core Fused B=2..8 NVFP4 Gate+Up+SwiGLU -> FP16
// Zero-Shuffle 64B coalesced ld_stream_u4! Reuses xq0..3 across BOTH gate & up!
// ============================================================================
template <int B_CONST>
__global__ void __launch_bounds__(128)
fused_nvfp4_gate_up_swiglu_tc_kernel(
    const uint8_t* __restrict__ wg_data,
    const uint8_t* __restrict__ wg_scales,
    float wg_gscale,
    const uint8_t* __restrict__ wu_data,
    const uint8_t* __restrict__ wu_scales,
    float wu_gscale,
    const __half* __restrict__ x_h,
    __half* __restrict__ out_h,
    int N, int K) {
    pdl_wait();
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int row_base = blockIdx.x * 16;
    int r0 = row_base + g;
    int r1 = r0 + 8;
    bool v0 = (r0 < N);
    bool v1 = (r1 < N);

    const uint4* gr0 = reinterpret_cast<const uint4*>(wg_data + (size_t)(v0 ? r0 : 0) * (K >> 1));
    const uint4* gr1 = reinterpret_cast<const uint4*>(wg_data + (size_t)(v1 ? r1 : 0) * (K >> 1));
    const uint16_t* gsr0 = reinterpret_cast<const uint16_t*>(wg_scales + (size_t)(v0 ? r0 : 0) * (K >> 4));
    const uint16_t* gsr1 = reinterpret_cast<const uint16_t*>(wg_scales + (size_t)(v1 ? r1 : 0) * (K >> 4));

    const uint4* ur0 = reinterpret_cast<const uint4*>(wu_data + (size_t)(v0 ? r0 : 0) * (K >> 1));
    const uint4* ur1 = reinterpret_cast<const uint4*>(wu_data + (size_t)(v1 ? r1 : 0) * (K >> 1));
    const uint16_t* usr0 = reinterpret_cast<const uint16_t*>(wu_scales + (size_t)(v0 ? r0 : 0) * (K >> 4));
    const uint16_t* usr1 = reinterpret_cast<const uint16_t*>(wu_scales + (size_t)(v1 ? r1 : 0) * (K >> 4));

    int n_chunks32 = K >> 5;
    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

    for (int base_c = warp * 4; base_c < n_chunks32; base_c += 16) {
        int c = base_c + t;
        bool vc = (c < n_chunks32);

        uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0, xq2 = xq0, xq3 = xq0;
        if (g < B_CONST && vc) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)g * K + (c << 5));
            xq0 = __ldg(xp + 0); xq1 = __ldg(xp + 1);
            xq2 = __ldg(xp + 2); xq3 = __ldg(xp + 3);
        }

        // Gate 32 weights
        {
            uint4 raw0 = (v0 && vc) ? ld_stream_u4(gr0 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw1 = (v1 && vc) ? ld_stream_u4(gr1 + c) : make_uint4(0u, 0u, 0u, 0u);
            __half2 hsc0 = (v0 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(gsr0 + c)) : __float2half2_rn(0.0f);
            __half2 hsc1 = (v1 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(gsr1 + c)) : __float2half2_rn(0.0f);
            mma_nvfp4_chunk32(dg0, dg1, dg2, dg3, raw0, raw1,
                __low2half2(hsc0), __high2half2(hsc0), __low2half2(hsc1), __high2half2(hsc1),
                xq0, xq1, xq2, xq3);
        }
        // Up 32 weights (reuses xq0..3 in registers!)
        {
            uint4 raw0 = (v0 && vc) ? ld_stream_u4(ur0 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw1 = (v1 && vc) ? ld_stream_u4(ur1 + c) : make_uint4(0u, 0u, 0u, 0u);
            __half2 hsc0 = (v0 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(usr0 + c)) : __float2half2_rn(0.0f);
            __half2 hsc1 = (v1 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(usr1 + c)) : __float2half2_rn(0.0f);
            mma_nvfp4_chunk32(du0, du1, du2, du3, raw0, raw1,
                __low2half2(hsc0), __high2half2(hsc0), __low2half2(hsc1), __high2half2(hsc1),
                xq0, xq1, xq2, xq3);
        }
    }

    __shared__ float sm_g[4][16][8];
    __shared__ float sm_u[4][16][8];
    sm_g[warp][g][t * 2 + 0] = dg0;
    sm_g[warp][g][t * 2 + 1] = dg1;
    sm_g[warp][g + 8][t * 2 + 0] = dg2;
    sm_g[warp][g + 8][t * 2 + 1] = dg3;
    sm_u[warp][g][t * 2 + 0] = du0;
    sm_u[warp][g][t * 2 + 1] = du1;
    sm_u[warp][g + 8][t * 2 + 0] = du2;
    sm_u[warp][g + 8][t * 2 + 1] = du3;
    __syncthreads();

    int r_loc = tid >> 3;
    int b = tid & 7;
    int out_row = row_base + r_loc;
    if (b < B_CONST && out_row < N) {
        float gv = (sm_g[0][r_loc][b] + sm_g[1][r_loc][b] + sm_g[2][r_loc][b] + sm_g[3][r_loc][b]) * wg_gscale;
        float uv = (sm_u[0][r_loc][b] + sm_u[1][r_loc][b] + sm_u[2][r_loc][b] + sm_u[3][r_loc][b]) * wu_gscale;
        out_h[(size_t)b * N + out_row] = __float2half(gv * fast_sigmoid(gv) * uv);
    }
    pdl_trigger();
}

// Blackwell Tensor Core mma.sync.aligned.m16n8k16 Fused B=2..8 FP8 Gate+Up+SwiGLU -> FP16 (reads x_h ONCE!)
template <int B_CONST>
__global__ void __launch_bounds__(128)
fused_fp8_gate_up_swiglu_tc_kernel(
    const uint8_t* __restrict__ wg_data,
    const float* __restrict__ wg_scales,
    const uint8_t* __restrict__ wu_data,
    const float* __restrict__ wu_scales,
    const __half* __restrict__ x_h,
    __half* __restrict__ out_h,
    int N, int K) {
    pdl_wait();
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int row_base = blockIdx.x * 16;
    int r0 = row_base + g;
    int r1 = r0 + 8;
    bool v0 = (r0 < N);
    bool v1 = (r1 < N);

    const uint4* gr0 = reinterpret_cast<const uint4*>(wg_data + (size_t)(v0 ? r0 : 0) * K);
    const uint4* gr1 = reinterpret_cast<const uint4*>(wg_data + (size_t)(v1 ? r1 : 0) * K);
    const uint4* ur0 = reinterpret_cast<const uint4*>(wu_data + (size_t)(v0 ? r0 : 0) * K);
    const uint4* ur1 = reinterpret_cast<const uint4*>(wu_data + (size_t)(v1 ? r1 : 0) * K);

    int n_chunks16 = K >> 4;
    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

    for (int base_c = warp * 4; base_c < n_chunks16; base_c += 16) {
        int c = base_c + t;
        bool vc = (c < n_chunks16);

        uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0;
        if (g < B_CONST && vc) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)g * K + (c << 4));
            xq0 = __ldg(xp + 0); xq1 = __ldg(xp + 1);
        }

        uint4 g0 = (v0 && vc) ? ld_stream_u4(gr0 + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 g1 = (v1 && vc) ? ld_stream_u4(gr1 + c) : make_uint4(0u, 0u, 0u, 0u);
        mma_fp8_chunk16(dg0, dg1, dg2, dg3, g0, g1, xq0, xq1);

        uint4 u0 = (v0 && vc) ? ld_stream_u4(ur0 + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 u1 = (v1 && vc) ? ld_stream_u4(ur1 + c) : make_uint4(0u, 0u, 0u, 0u);
        mma_fp8_chunk16(du0, du1, du2, du3, u0, u1, xq0, xq1);
    }

    __shared__ float sm_g[4][16][8];
    __shared__ float sm_u[4][16][8];
    sm_g[warp][g][t * 2 + 0] = dg0;
    sm_g[warp][g][t * 2 + 1] = dg1;
    sm_g[warp][g + 8][t * 2 + 0] = dg2;
    sm_g[warp][g + 8][t * 2 + 1] = dg3;
    sm_u[warp][g][t * 2 + 0] = du0;
    sm_u[warp][g][t * 2 + 1] = du1;
    sm_u[warp][g + 8][t * 2 + 0] = du2;
    sm_u[warp][g + 8][t * 2 + 1] = du3;
    __syncthreads();

    int r_loc = tid >> 3;
    int b = tid & 7;
    int out_row = row_base + r_loc;
    if (b < B_CONST && out_row < N) {
        float sg = __ldg(wg_scales + out_row);
        float su = __ldg(wu_scales + out_row);
        float gv = (sm_g[0][r_loc][b] + sm_g[1][r_loc][b] + sm_g[2][r_loc][b] + sm_g[3][r_loc][b]) * sg;
        float uv = (sm_u[0][r_loc][b] + sm_u[1][r_loc][b] + sm_u[2][r_loc][b] + sm_u[3][r_loc][b]) * su;
        out_h[(size_t)b * N + out_row] = __float2half(gv * fast_sigmoid(gv) * uv);
    }
    pdl_trigger();
}

// Blackwell Tensor Core mma.sync.aligned.m16n8k16 Wide NVFP4 GEMV (B = 9..32, reads weights ONCE!)
//
// 32 output rows per block, two row groups per warp. Each warp keeps the original k partition
// (base_c = warp * 4, stride 16), so every dot product accumulates in exactly the same order as
// the 16-row version and the results stay bit-identical. What changes is the m16n8k16 activation
// fragment: it is now reused by a second row group instead of being reloaded per 16 rows, which
// halves both the load instructions and the L1/L2 sectors spent re-reading x. That re-read, not
// the NVFP4 dequant, is what bounds this kernel (dequant-only runs ~2x faster than the full loop).
template <int TILES_B>
__global__ void __launch_bounds__(128)
linear_nvfp4_tc_wide_kernel(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float global_scale,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K, int B) {
    pdl_wait();
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int row_base = blockIdx.x * 32;
    int r0 = row_base + g;
    int r1 = r0 + 8;
    int r2 = r0 + 16;
    int r3 = r0 + 24;
    bool v0 = (r0 < N);
    bool v1 = (r1 < N);
    bool v2 = (r2 < N);
    bool v3 = (r3 < N);

    const uint4* wr0 = reinterpret_cast<const uint4*>(w_data + (size_t)(v0 ? r0 : 0) * (K >> 1));
    const uint4* wr1 = reinterpret_cast<const uint4*>(w_data + (size_t)(v1 ? r1 : 0) * (K >> 1));
    const uint4* wr2 = reinterpret_cast<const uint4*>(w_data + (size_t)(v2 ? r2 : 0) * (K >> 1));
    const uint4* wr3 = reinterpret_cast<const uint4*>(w_data + (size_t)(v3 ? r3 : 0) * (K >> 1));
    const uint16_t* sr0 = reinterpret_cast<const uint16_t*>(w_scales + (size_t)(v0 ? r0 : 0) * (K >> 4));
    const uint16_t* sr1 = reinterpret_cast<const uint16_t*>(w_scales + (size_t)(v1 ? r1 : 0) * (K >> 4));
    const uint16_t* sr2 = reinterpret_cast<const uint16_t*>(w_scales + (size_t)(v2 ? r2 : 0) * (K >> 4));
    const uint16_t* sr3 = reinterpret_cast<const uint16_t*>(w_scales + (size_t)(v3 ? r3 : 0) * (K >> 4));

    int n_chunks32 = K >> 5;
    float d0[TILES_B], d1[TILES_B], d2[TILES_B], d3[TILES_B];
    float e0[TILES_B], e1[TILES_B], e2[TILES_B], e3[TILES_B];
    #pragma unroll
    for (int tb = 0; tb < TILES_B; ++tb) {
        d0[tb] = 0.0f; d1[tb] = 0.0f; d2[tb] = 0.0f; d3[tb] = 0.0f;
        e0[tb] = 0.0f; e1[tb] = 0.0f; e2[tb] = 0.0f; e3[tb] = 0.0f;
    }

    for (int base_c = warp * 4; base_c < n_chunks32; base_c += 16) {
        int c = base_c + t;
        bool vc = (c < n_chunks32);
        uint4 raw0 = (v0 && vc) ? ld_stream_u4(wr0 + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 raw1 = (v1 && vc) ? ld_stream_u4(wr1 + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 raw2 = (v2 && vc) ? ld_stream_u4(wr2 + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 raw3 = (v3 && vc) ? ld_stream_u4(wr3 + c) : make_uint4(0u, 0u, 0u, 0u);
        __half2 h0 = (v0 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(sr0 + c)) : __float2half2_rn(0.0f);
        __half2 h1 = (v1 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(sr1 + c)) : __float2half2_rn(0.0f);
        __half2 h2 = (v2 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(sr2 + c)) : __float2half2_rn(0.0f);
        __half2 h3 = (v3 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(sr3 + c)) : __float2half2_rn(0.0f);
        __half2 l0 = __low2half2(h0), l1 = __low2half2(h1), l2 = __low2half2(h2), l3 = __low2half2(h3);
        __half2 u0 = __high2half2(h0), u1 = __high2half2(h1), u2 = __high2half2(h2), u3 = __high2half2(h3);

        Packed8 fa0 = nvfp4_pack8(raw0.x, raw1.x, l0, l1);
        Packed8 fa1 = nvfp4_pack8(raw0.y, raw1.y, l0, l1);
        Packed8 fa2 = nvfp4_pack8(raw0.z, raw1.z, u0, u1);
        Packed8 fa3 = nvfp4_pack8(raw0.w, raw1.w, u0, u1);
        Packed8 fb0 = nvfp4_pack8(raw2.x, raw3.x, l2, l3);
        Packed8 fb1 = nvfp4_pack8(raw2.y, raw3.y, l2, l3);
        Packed8 fb2 = nvfp4_pack8(raw2.z, raw3.z, u2, u3);
        Packed8 fb3 = nvfp4_pack8(raw2.w, raw3.w, u2, u3);

        int koff = c << 5;
        #pragma unroll
        for (int tb = 0; tb < TILES_B; ++tb) {
            int bg = tb * 8 + g;
            bool vx = (bg < B && vc);
            const __half* xp = x_h + (size_t)bg * K + koff;
            uint4 xa = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 0)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xb = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 8)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xc = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 16)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xd = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 24)) : make_uint4(0u, 0u, 0u, 0u);
            mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa0, xa);
            mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb0, xa);
            mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa1, xb);
            mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb1, xb);
            mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa2, xc);
            mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb2, xc);
            mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa3, xd);
            mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb3, xd);
        }
    }

    __shared__ float sm[4][32][8];
    int r_loc = tid >> 3;
    int b_loc = tid & 7;
    #pragma unroll
    for (int tb = 0; tb < TILES_B; ++tb) {
        sm[warp][g][t * 2 + 0] = d0[tb];
        sm[warp][g][t * 2 + 1] = d1[tb];
        sm[warp][g + 8][t * 2 + 0] = d2[tb];
        sm[warp][g + 8][t * 2 + 1] = d3[tb];
        sm[warp][g + 16][t * 2 + 0] = e0[tb];
        sm[warp][g + 16][t * 2 + 1] = e1[tb];
        sm[warp][g + 24][t * 2 + 0] = e2[tb];
        sm[warp][g + 24][t * 2 + 1] = e3[tb];
        __syncthreads();
        int bg = tb * 8 + b_loc;
        if (bg < B) {
            #pragma unroll
            for (int half_rows = 0; half_rows < 2; ++half_rows) {
                int rl = r_loc + half_rows * 16;
                int out_row = row_base + rl;
                if (out_row < N) {
                    float s = (sm[0][rl][b_loc] + sm[1][rl][b_loc] + sm[2][rl][b_loc] + sm[3][rl][b_loc]) * global_scale;
                    y[(size_t)bg * N + out_row] = s;
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// Blackwell Tensor Core mma.sync.aligned.m16n8k16 Wide FP8 GEMV (B = 9..32, reads weights ONCE!)
// Same 32-row / two-row-group structure as the NVFP4 wide kernel above (bit-identical results).
template <int TILES_B>
__global__ void __launch_bounds__(128)
linear_fp8_tc_wide_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K, int B) {
    pdl_wait();
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int row_base = blockIdx.x * 32;
    int r0 = row_base + g;
    int r1 = r0 + 8;
    int r2 = r0 + 16;
    int r3 = r0 + 24;
    bool v0 = (r0 < N);
    bool v1 = (r1 < N);
    bool v2 = (r2 < N);
    bool v3 = (r3 < N);

    const uint4* wr0 = reinterpret_cast<const uint4*>(w_data + (size_t)(v0 ? r0 : 0) * K);
    const uint4* wr1 = reinterpret_cast<const uint4*>(w_data + (size_t)(v1 ? r1 : 0) * K);
    const uint4* wr2 = reinterpret_cast<const uint4*>(w_data + (size_t)(v2 ? r2 : 0) * K);
    const uint4* wr3 = reinterpret_cast<const uint4*>(w_data + (size_t)(v3 ? r3 : 0) * K);

    int n_chunks16 = K >> 4;
    float d0[TILES_B], d1[TILES_B], d2[TILES_B], d3[TILES_B];
    float e0[TILES_B], e1[TILES_B], e2[TILES_B], e3[TILES_B];
    #pragma unroll
    for (int tb = 0; tb < TILES_B; ++tb) {
        d0[tb] = 0.0f; d1[tb] = 0.0f; d2[tb] = 0.0f; d3[tb] = 0.0f;
        e0[tb] = 0.0f; e1[tb] = 0.0f; e2[tb] = 0.0f; e3[tb] = 0.0f;
    }

    for (int base_c = warp * 4; base_c < n_chunks16; base_c += 16) {
        int c = base_c + t;
        bool vc = (c < n_chunks16);
        uint4 raw0 = (v0 && vc) ? ld_stream_u4(wr0 + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 raw1 = (v1 && vc) ? ld_stream_u4(wr1 + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 raw2 = (v2 && vc) ? ld_stream_u4(wr2 + c) : make_uint4(0u, 0u, 0u, 0u);
        uint4 raw3 = (v3 && vc) ? ld_stream_u4(wr3 + c) : make_uint4(0u, 0u, 0u, 0u);
        Packed8 fa_lo = fp8_pack8(raw0.x, raw0.y, raw1.x, raw1.y);
        Packed8 fa_hi = fp8_pack8(raw0.z, raw0.w, raw1.z, raw1.w);
        Packed8 fb_lo = fp8_pack8(raw2.x, raw2.y, raw3.x, raw3.y);
        Packed8 fb_hi = fp8_pack8(raw2.z, raw2.w, raw3.z, raw3.w);

        int koff = c << 4;
        #pragma unroll
        for (int tb = 0; tb < TILES_B; ++tb) {
            int bg = tb * 8 + g;
            bool vx = (bg < B && vc);
            const __half* xp = x_h + (size_t)bg * K + koff;
            uint4 xa = vx ? __ldg(reinterpret_cast<const uint4*>(xp)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xb = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 8)) : make_uint4(0u, 0u, 0u, 0u);
            mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa_lo, xa);
            mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb_lo, xa);
            mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa_hi, xb);
            mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb_hi, xb);
        }
    }

    __shared__ float sm[4][32][8];
    int r_loc = tid >> 3;
    int b_loc = tid & 7;
    float rsc[2];
    int orow[2];
    #pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        orow[hr] = row_base + r_loc + hr * 16;
        rsc[hr] = (orow[hr] < N) ? __ldg(row_scales + orow[hr]) : 0.0f;
    }
    #pragma unroll
    for (int tb = 0; tb < TILES_B; ++tb) {
        sm[warp][g][t * 2 + 0] = d0[tb];
        sm[warp][g][t * 2 + 1] = d1[tb];
        sm[warp][g + 8][t * 2 + 0] = d2[tb];
        sm[warp][g + 8][t * 2 + 1] = d3[tb];
        sm[warp][g + 16][t * 2 + 0] = e0[tb];
        sm[warp][g + 16][t * 2 + 1] = e1[tb];
        sm[warp][g + 24][t * 2 + 0] = e2[tb];
        sm[warp][g + 24][t * 2 + 1] = e3[tb];
        __syncthreads();
        int bg = tb * 8 + b_loc;
        if (bg < B) {
            #pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                int rl = r_loc + hr * 16;
                if (orow[hr] < N) {
                    float s = (sm[0][rl][b_loc] + sm[1][rl][b_loc] + sm[2][rl][b_loc] + sm[3][rl][b_loc]) * rsc[hr];
                    y[(size_t)bg * N + orow[hr]] = s;
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// Blackwell Tensor Core Wide Fused B=9..32 NVFP4 Gate+Up+SwiGLU -> FP16 (2-pass low-reg, reads weights ONCE!)
//
// 32 output rows per block: both the gate pass and the up pass reuse one 8-batch activation
// fragment across two row groups (same reasoning as the wide GEMV above - the fragment reload,
// not the dequant, is the bound). k partition per warp is unchanged, so results are bit-identical.
template <int TILES_B>
__global__ void __launch_bounds__(128)
fused_nvfp4_gate_up_swiglu_tc_wide_kernel(
    const uint8_t* __restrict__ wg_data,
    const uint8_t* __restrict__ wg_scales,
    float wg_gscale,
    const uint8_t* __restrict__ wu_data,
    const uint8_t* __restrict__ wu_scales,
    float wu_gscale,
    const __half* __restrict__ x_h,
    __half* __restrict__ out_h,
    int N, int K, int B) {
    pdl_wait();
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int row_base = blockIdx.x * 32;
    int r0 = row_base + g;
    int r1 = r0 + 8;
    int r2 = r0 + 16;
    int r3 = r0 + 24;
    bool v0 = (r0 < N);
    bool v1 = (r1 < N);
    bool v2 = (r2 < N);
    bool v3 = (r3 < N);
    int n_chunks32 = K >> 5;
    int r_loc = tid >> 3;
    int b_loc = tid & 7;

    __shared__ float sm[4][32][8];
    __shared__ float sm_sg[32][TILES_B * 8];
    int rowo[2];
    #pragma unroll
    for (int hr = 0; hr < 2; ++hr) rowo[hr] = row_base + r_loc + hr * 16;

    // Pass 1: Gate -> silu(g) stored in sm_sg (frees all gate accumulators before Up pass -> 0 spills!)
    {
        const uint4* gr0 = reinterpret_cast<const uint4*>(wg_data + (size_t)(v0 ? r0 : 0) * (K >> 1));
        const uint4* gr1 = reinterpret_cast<const uint4*>(wg_data + (size_t)(v1 ? r1 : 0) * (K >> 1));
        const uint4* gr2 = reinterpret_cast<const uint4*>(wg_data + (size_t)(v2 ? r2 : 0) * (K >> 1));
        const uint4* gr3 = reinterpret_cast<const uint4*>(wg_data + (size_t)(v3 ? r3 : 0) * (K >> 1));
        const uint16_t* gsr0 = reinterpret_cast<const uint16_t*>(wg_scales + (size_t)(v0 ? r0 : 0) * (K >> 4));
        const uint16_t* gsr1 = reinterpret_cast<const uint16_t*>(wg_scales + (size_t)(v1 ? r1 : 0) * (K >> 4));
        const uint16_t* gsr2 = reinterpret_cast<const uint16_t*>(wg_scales + (size_t)(v2 ? r2 : 0) * (K >> 4));
        const uint16_t* gsr3 = reinterpret_cast<const uint16_t*>(wg_scales + (size_t)(v3 ? r3 : 0) * (K >> 4));

        float d0[TILES_B], d1[TILES_B], d2[TILES_B], d3[TILES_B];
        float e0[TILES_B], e1[TILES_B], e2[TILES_B], e3[TILES_B];
        #pragma unroll
        for (int tb = 0; tb < TILES_B; ++tb) {
            d0[tb] = 0.0f; d1[tb] = 0.0f; d2[tb] = 0.0f; d3[tb] = 0.0f;
            e0[tb] = 0.0f; e1[tb] = 0.0f; e2[tb] = 0.0f; e3[tb] = 0.0f;
        }

        for (int base_c = warp * 4; base_c < n_chunks32; base_c += 16) {
            int c = base_c + t;
            bool vc = (c < n_chunks32);
            uint4 raw0 = (v0 && vc) ? ld_stream_u4(gr0 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw1 = (v1 && vc) ? ld_stream_u4(gr1 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw2 = (v2 && vc) ? ld_stream_u4(gr2 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw3 = (v3 && vc) ? ld_stream_u4(gr3 + c) : make_uint4(0u, 0u, 0u, 0u);
            __half2 h0 = (v0 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(gsr0 + c)) : __float2half2_rn(0.0f);
            __half2 h1 = (v1 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(gsr1 + c)) : __float2half2_rn(0.0f);
            __half2 h2 = (v2 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(gsr2 + c)) : __float2half2_rn(0.0f);
            __half2 h3 = (v3 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(gsr3 + c)) : __float2half2_rn(0.0f);
            __half2 l0 = __low2half2(h0), l1 = __low2half2(h1), l2 = __low2half2(h2), l3 = __low2half2(h3);
            __half2 u0 = __high2half2(h0), u1 = __high2half2(h1), u2 = __high2half2(h2), u3 = __high2half2(h3);

            Packed8 fa0 = nvfp4_pack8(raw0.x, raw1.x, l0, l1);
            Packed8 fa1 = nvfp4_pack8(raw0.y, raw1.y, l0, l1);
            Packed8 fa2 = nvfp4_pack8(raw0.z, raw1.z, u0, u1);
            Packed8 fa3 = nvfp4_pack8(raw0.w, raw1.w, u0, u1);
            Packed8 fb0 = nvfp4_pack8(raw2.x, raw3.x, l2, l3);
            Packed8 fb1 = nvfp4_pack8(raw2.y, raw3.y, l2, l3);
            Packed8 fb2 = nvfp4_pack8(raw2.z, raw3.z, u2, u3);
            Packed8 fb3 = nvfp4_pack8(raw2.w, raw3.w, u2, u3);

            int koff = c << 5;
            #pragma unroll
            for (int tb = 0; tb < TILES_B; ++tb) {
                int bg = tb * 8 + g;
                bool vx = (bg < B && vc);
                const __half* xp = x_h + (size_t)bg * K + koff;
                uint4 xa = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 0)) : make_uint4(0u, 0u, 0u, 0u);
                uint4 xb = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 8)) : make_uint4(0u, 0u, 0u, 0u);
                uint4 xc = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 16)) : make_uint4(0u, 0u, 0u, 0u);
                uint4 xd = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 24)) : make_uint4(0u, 0u, 0u, 0u);
                mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa0, xa);
                mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb0, xa);
                mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa1, xb);
                mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb1, xb);
                mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa2, xc);
                mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb2, xc);
                mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa3, xd);
                mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb3, xd);
            }
        }
        #pragma unroll
        for (int tb = 0; tb < TILES_B; ++tb) {
            sm[warp][g][t * 2 + 0] = d0[tb];
            sm[warp][g][t * 2 + 1] = d1[tb];
            sm[warp][g + 8][t * 2 + 0] = d2[tb];
            sm[warp][g + 8][t * 2 + 1] = d3[tb];
            sm[warp][g + 16][t * 2 + 0] = e0[tb];
            sm[warp][g + 16][t * 2 + 1] = e1[tb];
            sm[warp][g + 24][t * 2 + 0] = e2[tb];
            sm[warp][g + 24][t * 2 + 1] = e3[tb];
            __syncthreads();
            int bg = tb * 8 + b_loc;
            if (bg < B) {
                #pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    int rl = r_loc + hr * 16;
                    if (rowo[hr] < N) {
                        float gv = (sm[0][rl][b_loc] + sm[1][rl][b_loc] + sm[2][rl][b_loc] + sm[3][rl][b_loc]) * wg_gscale;
                        sm_sg[rl][bg] = gv * fast_sigmoid(gv);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Pass 2: Up -> silu(g) * u -> out_h
    {
        const uint4* ur0 = reinterpret_cast<const uint4*>(wu_data + (size_t)(v0 ? r0 : 0) * (K >> 1));
        const uint4* ur1 = reinterpret_cast<const uint4*>(wu_data + (size_t)(v1 ? r1 : 0) * (K >> 1));
        const uint4* ur2 = reinterpret_cast<const uint4*>(wu_data + (size_t)(v2 ? r2 : 0) * (K >> 1));
        const uint4* ur3 = reinterpret_cast<const uint4*>(wu_data + (size_t)(v3 ? r3 : 0) * (K >> 1));
        const uint16_t* usr0 = reinterpret_cast<const uint16_t*>(wu_scales + (size_t)(v0 ? r0 : 0) * (K >> 4));
        const uint16_t* usr1 = reinterpret_cast<const uint16_t*>(wu_scales + (size_t)(v1 ? r1 : 0) * (K >> 4));
        const uint16_t* usr2 = reinterpret_cast<const uint16_t*>(wu_scales + (size_t)(v2 ? r2 : 0) * (K >> 4));
        const uint16_t* usr3 = reinterpret_cast<const uint16_t*>(wu_scales + (size_t)(v3 ? r3 : 0) * (K >> 4));

        float d0[TILES_B], d1[TILES_B], d2[TILES_B], d3[TILES_B];
        float e0[TILES_B], e1[TILES_B], e2[TILES_B], e3[TILES_B];
        #pragma unroll
        for (int tb = 0; tb < TILES_B; ++tb) {
            d0[tb] = 0.0f; d1[tb] = 0.0f; d2[tb] = 0.0f; d3[tb] = 0.0f;
            e0[tb] = 0.0f; e1[tb] = 0.0f; e2[tb] = 0.0f; e3[tb] = 0.0f;
        }

        for (int base_c = warp * 4; base_c < n_chunks32; base_c += 16) {
            int c = base_c + t;
            bool vc = (c < n_chunks32);
            uint4 raw0 = (v0 && vc) ? ld_stream_u4(ur0 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw1 = (v1 && vc) ? ld_stream_u4(ur1 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw2 = (v2 && vc) ? ld_stream_u4(ur2 + c) : make_uint4(0u, 0u, 0u, 0u);
            uint4 raw3 = (v3 && vc) ? ld_stream_u4(ur3 + c) : make_uint4(0u, 0u, 0u, 0u);
            __half2 h0 = (v0 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(usr0 + c)) : __float2half2_rn(0.0f);
            __half2 h1 = (v1 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(usr1 + c)) : __float2half2_rn(0.0f);
            __half2 h2 = (v2 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(usr2 + c)) : __float2half2_rn(0.0f);
            __half2 h3 = (v3 && vc) ? cvt_e4m3x2_to_half2(ld_scale_u16(usr3 + c)) : __float2half2_rn(0.0f);
            __half2 l0 = __low2half2(h0), l1 = __low2half2(h1), l2 = __low2half2(h2), l3 = __low2half2(h3);
            __half2 u0 = __high2half2(h0), u1 = __high2half2(h1), u2 = __high2half2(h2), u3 = __high2half2(h3);

            Packed8 fa0 = nvfp4_pack8(raw0.x, raw1.x, l0, l1);
            Packed8 fa1 = nvfp4_pack8(raw0.y, raw1.y, l0, l1);
            Packed8 fa2 = nvfp4_pack8(raw0.z, raw1.z, u0, u1);
            Packed8 fa3 = nvfp4_pack8(raw0.w, raw1.w, u0, u1);
            Packed8 fb0 = nvfp4_pack8(raw2.x, raw3.x, l2, l3);
            Packed8 fb1 = nvfp4_pack8(raw2.y, raw3.y, l2, l3);
            Packed8 fb2 = nvfp4_pack8(raw2.z, raw3.z, u2, u3);
            Packed8 fb3 = nvfp4_pack8(raw2.w, raw3.w, u2, u3);

            int koff = c << 5;
            #pragma unroll
            for (int tb = 0; tb < TILES_B; ++tb) {
                int bg = tb * 8 + g;
                bool vx = (bg < B && vc);
                const __half* xp = x_h + (size_t)bg * K + koff;
                uint4 xa = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 0)) : make_uint4(0u, 0u, 0u, 0u);
                uint4 xb = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 8)) : make_uint4(0u, 0u, 0u, 0u);
                uint4 xc = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 16)) : make_uint4(0u, 0u, 0u, 0u);
                uint4 xd = vx ? __ldg(reinterpret_cast<const uint4*>(xp + 24)) : make_uint4(0u, 0u, 0u, 0u);
                mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa0, xa);
                mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb0, xa);
                mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa1, xb);
                mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb1, xb);
                mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa2, xc);
                mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb2, xc);
                mma_pack8(d0[tb], d1[tb], d2[tb], d3[tb], fa3, xd);
                mma_pack8(e0[tb], e1[tb], e2[tb], e3[tb], fb3, xd);
            }
        }
        #pragma unroll
        for (int tb = 0; tb < TILES_B; ++tb) {
            sm[warp][g][t * 2 + 0] = d0[tb];
            sm[warp][g][t * 2 + 1] = d1[tb];
            sm[warp][g + 8][t * 2 + 0] = d2[tb];
            sm[warp][g + 8][t * 2 + 1] = d3[tb];
            sm[warp][g + 16][t * 2 + 0] = e0[tb];
            sm[warp][g + 16][t * 2 + 1] = e1[tb];
            sm[warp][g + 24][t * 2 + 0] = e2[tb];
            sm[warp][g + 24][t * 2 + 1] = e3[tb];
            __syncthreads();
            int bg = tb * 8 + b_loc;
            if (bg < B) {
                #pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    int rl = r_loc + hr * 16;
                    if (rowo[hr] < N) {
                        float uv = (sm[0][rl][b_loc] + sm[1][rl][b_loc] + sm[2][rl][b_loc] + sm[3][rl][b_loc]) * wu_gscale;
                        out_h[(size_t)bg * N + rowo[hr]] = __float2half(sm_sg[rl][bg] * uv);
                    }
                }
            }
            __syncthreads();
        }
    }
    pdl_trigger();
}

// ============================================================================
// Load-time Quantizers: BF16 -> Per-Row FP8 E4M3 & BF16 -> Block-16 NVFP4 E2M1
// ============================================================================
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
        dr[c] = float_to_e4m3(__bfloat162float(sr[c]) * inv);
    }
}

__device__ __forceinline__ uint8_t quant_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t mag;
    if (a < 0.25f)      mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.5f)  mag = 4u;
    else if (a < 3.5f)  mag = 5u;
    else if (a < 5.0f)  mag = 6u;
    else                mag = 7u;
    return sign | mag;
}

__global__ void __launch_bounds__(256)
bf16_tensor_amax_kernel(const __nv_bfloat16* __restrict__ src, size_t n, float* __restrict__ out_amax) {
    float mx = 0.0f;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        mx = fmaxf(mx, fabsf(__bfloat162float(src[i])));
    }
    mx = warp_max(mx);
    __shared__ float sm[8];
    int tid = threadIdx.x;
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float m = warp_max((tid < 8) ? sm[tid] : 0.0f);
        if (tid == 0 && m > 0.0f) {
            atomicMax(reinterpret_cast<int*>(out_amax), __float_as_int(m));
        }
    }
}

__global__ void __launch_bounds__(256)
bf16_to_nvfp4_pack_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_data,
    uint8_t* __restrict__ dst_scales,
    float inv_gscale,
    size_t total_blocks16) {
    size_t bidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bidx >= total_blocks16) return;
    const __nv_bfloat16* sp = src + bidx * 16;
    float v[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = __bfloat162float(sp[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    float sc_raw = fminf((amax / 6.0f) * inv_gscale, 448.0f);
    uint8_t sc_u8 = float_to_e4m3(sc_raw);
    dst_scales[bidx] = sc_u8;
    float sc_val = cvt_e4m3_to_float(sc_u8);
    float inv_blk = (sc_val > 1e-12f) ? (inv_gscale / sc_val) : 0.0f;
    uint8_t* dp = dst_data + bidx * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t q0 = quant_e2m1(v[2 * i + 0] * inv_blk);
        uint8_t q1 = quant_e2m1(v[2 * i + 1] * inv_blk);
        dp[i] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
}

// ============================================================================
// Fused B=1..8 GDN Input Projections (in_proj_qkv + in_proj_z + in_proj_a + in_proj_b)
// ============================================================================
template <int B_CONST>
__global__ void __launch_bounds__(128)
fused_gdn_in_proj_kernel(
    const uint8_t* __restrict__ w_qkv, const float* __restrict__ s_qkv,
    const uint8_t* __restrict__ w_z,   const float* __restrict__ s_z,
    const __nv_bfloat16* __restrict__ w_a,
    const __nv_bfloat16* __restrict__ w_b,
    const __half* __restrict__ x_h,
    float* __restrict__ out_qkv,
    float* __restrict__ out_z,
    float* __restrict__ out_a,
    float* __restrict__ out_b) {
    pdl_wait();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = blockIdx.x * 4 + warp;
    constexpr int N_QKV = GDN_CONV_DIM;    // 10240
    constexpr int N_Z   = GDN_VAL_DIM;     // 6144
    constexpr int N_AB  = GDN_NUM_V_HEADS; // 48
    constexpr int K = HIDDEN;              // 5120

    if (gid < N_QKV + N_Z) {
        bool is_z = (gid >= N_QKV);
        int row = is_z ? (gid - N_QKV) : gid;
        int stride_out = is_z ? N_Z : N_QKV;
        float* op = is_z ? out_z : out_qkv;
        const uint4* wr = reinterpret_cast<const uint4*>((is_z ? w_z : w_qkv) + (size_t)row * K);
        float rsc = __ldg((is_z ? s_z : s_qkv) + row);

        float acc[B_CONST];
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

        for (int blk = lane; blk < (K >> 4); blk += 32) {
            uint4 w16 = ld_stream_u4(wr + blk);
            __half2 wh[8];
            wh[0] = cvt_e4m3x2_to_half2((uint16_t)(w16.x & 0xFFFFu));
            wh[1] = cvt_e4m3x2_to_half2((uint16_t)(w16.x >> 16));
            wh[2] = cvt_e4m3x2_to_half2((uint16_t)(w16.y & 0xFFFFu));
            wh[3] = cvt_e4m3x2_to_half2((uint16_t)(w16.y >> 16));
            wh[4] = cvt_e4m3x2_to_half2((uint16_t)(w16.z & 0xFFFFu));
            wh[5] = cvt_e4m3x2_to_half2((uint16_t)(w16.z >> 16));
            wh[6] = cvt_e4m3x2_to_half2((uint16_t)(w16.w & 0xFFFFu));
            wh[7] = cvt_e4m3x2_to_half2((uint16_t)(w16.w >> 16));
            int koff = blk << 4;
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff);
                acc[b] += dot16_h2(wh, x4);
            }
        }
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float s = warp_sum(acc[b]) * rsc;
            if (lane == 0) op[(size_t)b * stride_out + row] = s;
        }
    } else if (gid < N_QKV + N_Z + 2 * N_AB) {
        int rem = gid - (N_QKV + N_Z);
        bool is_b = (rem >= N_AB);
        int row = is_b ? (rem - N_AB) : rem;
        float* op = is_b ? out_b : out_a;
        const uint4* wr4 = reinterpret_cast<const uint4*>((is_b ? w_b : w_a) + (size_t)row * K);

        float acc[B_CONST];
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

        for (int blk = lane; blk < (K >> 3); blk += 32) {
            uint4 w8 = ld_stream_u4(wr4 + blk);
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
                acc[b] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y,
                         fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                         fmaf(w2.x, x2.x, fmaf(w2.y, x2.y,
                         fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[b]))))))));
            }
        }
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float s = warp_sum(acc[b]);
            if (lane == 0) op[(size_t)b * N_AB + row] = s;
        }
    }
    pdl_trigger();
}

// ============================================================================
// Fused B=1..8 Full Attention QKV Projection (q_proj + k_proj + v_proj in 1 launch!)
// Supports both FP8 (main model) and NVFP4 (MTP head)!
// ============================================================================
template <int B_CONST, int IS_NVFP4>
__global__ void __launch_bounds__(128)
fused_full_qkv_kernel(
    const uint8_t* __restrict__ wq, const void* __restrict__ sq, float gsq,
    const uint8_t* __restrict__ wk, const void* __restrict__ sk, float gsk,
    const uint8_t* __restrict__ wv, const void* __restrict__ sv, float gsv,
    const __half* __restrict__ x_h,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v) {
    pdl_wait();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = blockIdx.x * 4 + warp;
    constexpr int NQ = QG_DIM; // 12288
    constexpr int NK = KV_DIM; // 1024
    constexpr int K = HIDDEN;  // 5120
    if (gid >= NQ + 2 * NK) return;

    const uint8_t* wp;
    const void* sp;
    float* op;
    float gs;
    int row, stride_out;
    if (gid < NQ) { wp = wq; sp = sq; gs = gsq; op = out_q; row = gid; stride_out = NQ; }
    else if (gid < NQ + NK) { wp = wk; sp = sk; gs = gsk; op = out_k; row = gid - NQ; stride_out = NK; }
    else { wp = wv; sp = sv; gs = gsv; op = out_v; row = gid - NQ - NK; stride_out = NK; }

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    if constexpr (IS_NVFP4 == 1) {
        const uint4* wr = reinterpret_cast<const uint4*>(wp + (size_t)row * (K >> 1));
        const uint16_t* sr = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(sp) + (size_t)row * (K >> 4));
        for (int pair = lane; pair < (K >> 5); pair += 32) {
            uint4 w16 = ld_stream_u4(wr + pair);
            float2 scf = __half22float2(cvt_e4m3x2_to_half2(ld_scale_u16(sr + pair)));
            int koff = pair << 5;
            __half2 wh[8];
            cvt_e2m1x8_to_half2x4(w16.x, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(w16.y, wh[4], wh[5], wh[6], wh[7]);
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff);
                acc[b] = fmaf(dot16_h2(wh, x4), scf.x, acc[b]);
            }
            cvt_e2m1x8_to_half2x4(w16.z, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(w16.w, wh[4], wh[5], wh[6], wh[7]);
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff + 16);
                acc[b] = fmaf(dot16_h2(wh, x4), scf.y, acc[b]);
            }
        }
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float s = warp_sum(acc[b]) * gs;
            if (lane == 0) op[(size_t)b * stride_out + row] = s;
        }
    } else {
        const uint4* wr = reinterpret_cast<const uint4*>(wp + (size_t)row * K);
        for (int blk = lane; blk < (K >> 4); blk += 32) {
            uint4 w16 = ld_stream_u4(wr + blk);
            int koff = blk << 4;
            if constexpr (B_CONST <= 6) {
                __half2 wh[8];
                wh[0] = cvt_e4m3x2_to_half2((uint16_t)(w16.x & 0xFFFFu));
                wh[1] = cvt_e4m3x2_to_half2((uint16_t)(w16.x >> 16));
                wh[2] = cvt_e4m3x2_to_half2((uint16_t)(w16.y & 0xFFFFu));
                wh[3] = cvt_e4m3x2_to_half2((uint16_t)(w16.y >> 16));
                wh[4] = cvt_e4m3x2_to_half2((uint16_t)(w16.z & 0xFFFFu));
                wh[5] = cvt_e4m3x2_to_half2((uint16_t)(w16.z >> 16));
                wh[6] = cvt_e4m3x2_to_half2((uint16_t)(w16.w & 0xFFFFu));
                wh[7] = cvt_e4m3x2_to_half2((uint16_t)(w16.w >> 16));
                #pragma unroll
                for (int b = 0; b < B_CONST; ++b) {
                    const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff);
                    acc[b] += dot16_h2(wh, x4);
                }
            } else {
                __half2 wh[4];
                auto accum8_fp8 = [&](uint32_t p0, uint32_t p1, int k_sub) {
                    wh[0] = cvt_e4m3x2_to_half2((uint16_t)(p0 & 0xFFFFu));
                    wh[1] = cvt_e4m3x2_to_half2((uint16_t)(p0 >> 16));
                    wh[2] = cvt_e4m3x2_to_half2((uint16_t)(p1 & 0xFFFFu));
                    wh[3] = cvt_e4m3x2_to_half2((uint16_t)(p1 >> 16));
                    #pragma unroll
                    for (int b = 0; b < B_CONST; ++b) {
                        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * K + k_sub));
                        const __half2* xb = reinterpret_cast<const __half2*>(&xv);
                        __half2 s0 = __hmul2(wh[0], xb[0]);
                        __half2 s1 = __hmul2(wh[1], xb[1]);
                        s0 = __hfma2(wh[2], xb[2], s0);
                        s1 = __hfma2(wh[3], xb[3], s1);
                        float2 f = __half22float2(__hadd2(s0, s1));
                        acc[b] += f.x + f.y;
                    }
                };
                accum8_fp8(w16.x, w16.y, koff);
                accum8_fp8(w16.z, w16.w, koff + 8);
            }
        }
        float rsc = __ldg(static_cast<const float*>(sp) + row);
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float s = warp_sum(acc[b]) * rsc;
            if (lane == 0) op[(size_t)b * stride_out + row] = s;
        }
    }
    pdl_trigger();
}

__global__ void dequant_nvfp4_to_f16_kernel(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    __half* __restrict__ out_f16,
    size_t total_pairs) {
    size_t pidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pidx >= total_pairs) return;
    uint4 w16 = ld_stream_u4(reinterpret_cast<const uint4*>(w_data) + pidx);
    __half2 sc2 = cvt_e4m3x2_to_half2(ld_scale_u16(reinterpret_cast<const uint16_t*>(w_scales) + pidx));
    __half2 hsc0 = __low2half2(sc2);
    __half2 hsc1 = __high2half2(sc2);
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
    uint4* dst4 = reinterpret_cast<uint4*>(out_f16 + (pidx << 5));

    cvt_e2m1x8_to_half2x4(w16.x, h0, h1, h2, h3);
    cvt_e2m1x8_to_half2x4(w16.y, h4, h5, h6, h7);
    h0 = __hmul2(h0, hsc0); h1 = __hmul2(h1, hsc0); h2 = __hmul2(h2, hsc0); h3 = __hmul2(h3, hsc0);
    h4 = __hmul2(h4, hsc0); h5 = __hmul2(h5, hsc0); h6 = __hmul2(h6, hsc0); h7 = __hmul2(h7, hsc0);
    dst4[0] = make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                         *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
    dst4[1] = make_uint4(*reinterpret_cast<uint32_t*>(&h4), *reinterpret_cast<uint32_t*>(&h5),
                         *reinterpret_cast<uint32_t*>(&h6), *reinterpret_cast<uint32_t*>(&h7));

    cvt_e2m1x8_to_half2x4(w16.z, h0, h1, h2, h3);
    cvt_e2m1x8_to_half2x4(w16.w, h4, h5, h6, h7);
    h0 = __hmul2(h0, hsc1); h1 = __hmul2(h1, hsc1); h2 = __hmul2(h2, hsc1); h3 = __hmul2(h3, hsc1);
    h4 = __hmul2(h4, hsc1); h5 = __hmul2(h5, hsc1); h6 = __hmul2(h6, hsc1); h7 = __hmul2(h7, hsc1);
    dst4[2] = make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                         *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
    dst4[3] = make_uint4(*reinterpret_cast<uint32_t*>(&h4), *reinterpret_cast<uint32_t*>(&h5),
                         *reinterpret_cast<uint32_t*>(&h6), *reinterpret_cast<uint32_t*>(&h7));
}

__global__ void dequant_fp8_to_f16_kernel(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    __half* __restrict__ out_f16,
    int N, int K) {
    int row = blockIdx.x;
    int k16 = blockIdx.y * blockDim.x + threadIdx.x;
    int n_vec16 = K >> 4;
    if (row >= N || k16 >= n_vec16) return;
    float sc = __ldg(row_scales + row);
    uint4 w16 = ld_stream_u4(reinterpret_cast<const uint4*>(w_data + (size_t)row * K) + k16);
    auto conv2 = [&](uint16_t raw2) -> uint32_t {
        float2 f = __half22float2(cvt_e4m3x2_to_half2(raw2));
        __half2 h = __floats2half2_rn(f.x * sc, f.y * sc);
        return *reinterpret_cast<uint32_t*>(&h);
    };
    uint4* dst4 = reinterpret_cast<uint4*>(out_f16 + (size_t)row * K + (k16 << 4));
    dst4[0] = make_uint4(
        conv2(static_cast<uint16_t>(w16.x & 0xFFFFu)),
        conv2(static_cast<uint16_t>(w16.x >> 16)),
        conv2(static_cast<uint16_t>(w16.y & 0xFFFFu)),
        conv2(static_cast<uint16_t>(w16.y >> 16)));
    dst4[1] = make_uint4(
        conv2(static_cast<uint16_t>(w16.z & 0xFFFFu)),
        conv2(static_cast<uint16_t>(w16.z >> 16)),
        conv2(static_cast<uint16_t>(w16.w & 0xFFFFu)),
        conv2(static_cast<uint16_t>(w16.w >> 16)));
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

__device__ __forceinline__ void mma_bf16_chunk8(
    float& d0, float& d1, float& d2, float& d3,
    uint4 w0, uint4 w1, uint4 x_f16) {
    // Convert 8 FP16 activations -> 8 BF16 in registers (preserves 100% BF16 weight dynamic range!)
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

// Blackwell Tensor Core Fused B=2..8 GDN Input Projections (Zero-Shuffle 64B FP8 TC + BF16 TC a/b!)
template <int B_CONST>
__global__ void __launch_bounds__(128)
fused_gdn_in_proj_tc_kernel(
    const uint8_t* __restrict__ w_qkv, const float* __restrict__ s_qkv,
    const uint8_t* __restrict__ w_z,   const float* __restrict__ s_z,
    const __nv_bfloat16* __restrict__ w_a,
    const __nv_bfloat16* __restrict__ w_b,
    const __half* __restrict__ x_h,
    float* __restrict__ out_qkv,
    float* __restrict__ out_z,
    float* __restrict__ out_a,
    float* __restrict__ out_b) {
    pdl_wait();
    constexpr int N_QKV = GDN_CONV_DIM;    // 10240 (640 x 16)
    constexpr int N_Z   = GDN_VAL_DIM;     // 6144  (384 x 16)
    constexpr int N_AB  = GDN_NUM_V_HEADS; // 48    (3 x 16)
    constexpr int K = HIDDEN;              // 5120  (320 x 16)

    __shared__ float sm[4][16][8];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = blockIdx.x * 16;

    if (row_base < N_QKV + N_Z) {
        bool is_z = (row_base >= N_QKV);
        int local_base = is_z ? (row_base - N_QKV) : row_base;
        int stride_out = is_z ? N_Z : N_QKV;
        const uint8_t* wp = is_z ? w_z : w_qkv;
        const float* sp = is_z ? s_z : s_qkv;
        float* op = is_z ? out_z : out_qkv;

        int r0 = local_base + g;
        int r1 = r0 + 8;

        const uint4* wr0 = reinterpret_cast<const uint4*>(wp + (size_t)r0 * K);
        const uint4* wr1 = reinterpret_cast<const uint4*>(wp + (size_t)r1 * K);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int base_c = warp * 4; base_c < (K >> 4); base_c += 16) {
            int c = base_c + t;
            uint4 raw0 = ld_stream_u4(wr0 + c);
            uint4 raw1 = ld_stream_u4(wr1 + c);
            uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0;
            if (g < B_CONST) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)g * K + (c << 4));
                xq0 = __ldg(xp + 0); xq1 = __ldg(xp + 1);
            }
            mma_fp8_chunk16(d0, d1, d2, d3, raw0, raw1, xq0, xq1);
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
            float rsc = __ldg(sp + out_row);
            float s = (sm[0][r_loc][b] + sm[1][r_loc][b] + sm[2][r_loc][b] + sm[3][r_loc][b]) * rsc;
            op[(size_t)b * stride_out + out_row] = s;
        }
    } else if (row_base < N_QKV + N_Z + 2 * N_AB) {
        // 4-Warp Split-K BF16 Tensor Core for a[48] & b[48] (0 straggler latency!)
        int rem_base = row_base - (N_QKV + N_Z);
        bool is_b = (rem_base >= N_AB);
        int local_base = is_b ? (rem_base - N_AB) : rem_base;
        const __nv_bfloat16* wp = is_b ? w_b : w_a;
        float* op = is_b ? out_b : out_a;

        int r0 = local_base + g;
        int r1 = r0 + 8;
        const uint4* wr0 = reinterpret_cast<const uint4*>(wp + (size_t)r0 * K);
        const uint4* wr1 = reinterpret_cast<const uint4*>(wp + (size_t)r1 * K);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int base_c = warp * 4; base_c < (K >> 3); base_c += 16) {
            int c = base_c + t;
            uint4 w0 = ld_stream_u4(wr0 + c);
            uint4 w1 = ld_stream_u4(wr1 + c);
            uint4 xq = make_uint4(0u, 0u, 0u, 0u);
            if (g < B_CONST) {
                xq = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)g * K + (c << 3)));
            }
            mma_bf16_chunk8(d0, d1, d2, d3, w0, w1, xq);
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
            float s = sm[0][r_loc][b] + sm[1][r_loc][b] + sm[2][r_loc][b] + sm[3][r_loc][b];
            op[(size_t)b * N_AB + out_row] = s;
        }
    }
    pdl_trigger();
}

// Blackwell Tensor Core Fused B=2..8 Full Attention QKV Projection (FP8, Zero-Shuffle 64B!)
template <int B_CONST>
__global__ void __launch_bounds__(128)
fused_full_qkv_tc_kernel(
    const uint8_t* __restrict__ wq, const float* __restrict__ sq,
    const uint8_t* __restrict__ wk, const float* __restrict__ sk,
    const uint8_t* __restrict__ wv, const float* __restrict__ sv,
    const __half* __restrict__ x_h,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v) {
    pdl_wait();
    constexpr int NQ = QG_DIM; // 12288 (768 x 16)
    constexpr int NK = KV_DIM; // 1024  (64 x 16)
    constexpr int K = HIDDEN;  // 5120  (320 x 16)

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = blockIdx.x * 16;
    if (row_base >= NQ + 2 * NK) return;

    const uint8_t* wp;
    const float* sp;
    float* op;
    int local_base, stride_out;
    if (row_base < NQ) { wp = wq; sp = sq; op = out_q; local_base = row_base; stride_out = NQ; }
    else if (row_base < NQ + NK) { wp = wk; sp = sk; op = out_k; local_base = row_base - NQ; stride_out = NK; }
    else { wp = wv; sp = sv; op = out_v; local_base = row_base - NQ - NK; stride_out = NK; }

    int r0 = local_base + g;
    int r1 = r0 + 8;
    const uint4* wr0 = reinterpret_cast<const uint4*>(wp + (size_t)r0 * K);
    const uint4* wr1 = reinterpret_cast<const uint4*>(wp + (size_t)r1 * K);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int base_c = warp * 4; base_c < (K >> 4); base_c += 16) {
        int c = base_c + t;
        uint4 raw0 = ld_stream_u4(wr0 + c);
        uint4 raw1 = ld_stream_u4(wr1 + c);
        uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0;
        if (g < B_CONST) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)g * K + (c << 4));
            xq0 = __ldg(xp + 0); xq1 = __ldg(xp + 1);
        }
        mma_fp8_chunk16(d0, d1, d2, d3, raw0, raw1, xq0, xq1);
    }

    __shared__ float sm[4][16][8];
    sm[warp][g][t * 2 + 0] = d0;
    sm[warp][g][t * 2 + 1] = d1;
    sm[warp][g + 8][t * 2 + 0] = d2;
    sm[warp][g + 8][t * 2 + 1] = d3;
    __syncthreads();

    int r_loc = tid >> 3;
    int b = tid & 7;
    if (b < B_CONST) {
        int out_row = local_base + r_loc;
        float rsc = __ldg(sp + out_row);
        float s = (sm[0][r_loc][b] + sm[1][r_loc][b] + sm[2][r_loc][b] + sm[3][r_loc][b]) * rsc;
        op[(size_t)b * stride_out + out_row] = s;
    }
    pdl_trigger();
}

// Generic Blackwell TC Fused B=2..8 FP8 QKV Projection (any NQ, NK, K multiple of 16 -> reads x_h ONCE!)
template <int B_CONST>
__global__ void __launch_bounds__(128)
fused_fp8_qkv_generic_tc_kernel(
    const uint8_t* __restrict__ wq, const float* __restrict__ sq, int NQ,
    const uint8_t* __restrict__ wk, const float* __restrict__ sk, int NK,
    const uint8_t* __restrict__ wv, const float* __restrict__ sv,
    const __half* __restrict__ x_h,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    int K) {
    pdl_wait();
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = blockIdx.x * 16;
    if (row_base >= NQ + 2 * NK) return;

    const uint8_t* wp;
    const float* sp;
    float* op;
    int local_base, stride_out;
    if (row_base < NQ) { wp = wq; sp = sq; op = out_q; local_base = row_base; stride_out = NQ; }
    else if (row_base < NQ + NK) { wp = wk; sp = sk; op = out_k; local_base = row_base - NQ; stride_out = NK; }
    else { wp = wv; sp = sv; op = out_v; local_base = row_base - NQ - NK; stride_out = NK; }

    int r0 = local_base + g;
    int r1 = r0 + 8;
    const uint4* wr0 = reinterpret_cast<const uint4*>(wp + (size_t)r0 * K);
    const uint4* wr1 = reinterpret_cast<const uint4*>(wp + (size_t)r1 * K);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int base_c = warp * 4; base_c < (K >> 4); base_c += 16) {
        int c = base_c + t;
        uint4 raw0 = ld_stream_u4(wr0 + c);
        uint4 raw1 = ld_stream_u4(wr1 + c);
        uint4 xq0 = make_uint4(0u, 0u, 0u, 0u), xq1 = xq0;
        if (g < B_CONST) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_h + (size_t)g * K + (c << 4));
            xq0 = __ldg(xp + 0); xq1 = __ldg(xp + 1);
        }
        mma_fp8_chunk16(d0, d1, d2, d3, raw0, raw1, xq0, xq1);
    }

    __shared__ float sm[4][16][8];
    sm[warp][g][t * 2 + 0] = d0;
    sm[warp][g][t * 2 + 1] = d1;
    sm[warp][g + 8][t * 2 + 0] = d2;
    sm[warp][g + 8][t * 2 + 1] = d3;
    __syncthreads();

    int r_loc = tid >> 3;
    int b = tid & 7;
    if (b < B_CONST) {
        int out_row = local_base + r_loc;
        float rsc = __ldg(sp + out_row);
        float s = (sm[0][r_loc][b] + sm[1][r_loc][b] + sm[2][r_loc][b] + sm[3][r_loc][b]) * rsc;
        op[(size_t)b * stride_out + out_row] = s;
    }
    pdl_trigger();
}

template <int B_CONST>
void dispatch_linear_h_b(const LinearWeight& w, const __half* x_h, float* y, cudaStream_t s) {
    if (w.kind == WeightKind::NVFP4) {
        if constexpr (B_CONST >= 2) {
            int grid_tc = (w.rows + 15) / 16;
            launch_pdl(linear_nvfp4_tc_kernel<B_CONST>, dim3(grid_tc), 128, s,
                static_cast<const uint8_t*>(w.data), w.scales, w.global_scale, x_h, y, w.rows, w.cols);
        } else {
            int grid = (w.rows + 3) / 4;
            launch_pdl(linear_nvfp4_h_kernel<B_CONST>, dim3(grid), 128, s,
                static_cast<const uint8_t*>(w.data), w.scales, w.global_scale, x_h, y, w.rows, w.cols);
        }
    } else if (w.kind == WeightKind::FP8) {
        if constexpr (B_CONST >= 2) {
            int grid_tc = (w.rows + 15) / 16;
            launch_pdl(linear_fp8_tc_kernel<B_CONST>, dim3(grid_tc), 128, s,
                static_cast<const uint8_t*>(w.data), w.row_scales, x_h, y, w.rows, w.cols);
        } else {
            int grid = (w.rows + 3) / 4;
            launch_pdl(linear_fp8_h_kernel<B_CONST>, dim3(grid), 128, s,
                static_cast<const uint8_t*>(w.data), w.row_scales, x_h, y, w.rows, w.cols);
        }
    }
}

template <int B_CONST>
void dispatch_fused_gdn_b(
    const LinearWeight& w_qkv, const LinearWeight& w_z,
    const __nv_bfloat16* w_a, const __nv_bfloat16* w_b,
    const __half* x_h, float* out_qkv, float* out_z, float* out_a, float* out_b, cudaStream_t s) {
    constexpr int TOTAL = GDN_CONV_DIM + GDN_VAL_DIM + 2 * GDN_NUM_V_HEADS;
    if constexpr (B_CONST >= 2) {
        int grid_tc = (TOTAL + 15) / 16;
        launch_pdl(fused_gdn_in_proj_tc_kernel<B_CONST>, dim3(grid_tc), 128, s,
            static_cast<const uint8_t*>(w_qkv.data), w_qkv.row_scales,
            static_cast<const uint8_t*>(w_z.data), w_z.row_scales,
            w_a, w_b, x_h, out_qkv, out_z, out_a, out_b);
    } else {
        int grid = (TOTAL + 3) / 4;
        launch_pdl(fused_gdn_in_proj_kernel<B_CONST>, dim3(grid), 128, s,
            static_cast<const uint8_t*>(w_qkv.data), w_qkv.row_scales,
            static_cast<const uint8_t*>(w_z.data), w_z.row_scales,
            w_a, w_b, x_h, out_qkv, out_z, out_a, out_b);
    }
}

template <int B_CONST>
void dispatch_fused_full_qkv_b(
    const LinearWeight& w_q, const LinearWeight& w_k, const LinearWeight& w_v,
    const __half* x_h, float* out_q, float* out_k, float* out_v, cudaStream_t s) {
    constexpr int TOTAL = QG_DIM + 2 * KV_DIM;
    if (w_q.kind == WeightKind::NVFP4) {
        int grid = (TOTAL + 3) / 4;
        launch_pdl(fused_full_qkv_kernel<B_CONST, 1>, dim3(grid), 128, s,
            static_cast<const uint8_t*>(w_q.data), static_cast<const void*>(w_q.scales), w_q.global_scale,
            static_cast<const uint8_t*>(w_k.data), static_cast<const void*>(w_k.scales), w_k.global_scale,
            static_cast<const uint8_t*>(w_v.data), static_cast<const void*>(w_v.scales), w_v.global_scale,
            x_h, out_q, out_k, out_v);
    } else if constexpr (B_CONST >= 2) {
        int grid_tc = (TOTAL + 15) / 16;
        launch_pdl(fused_full_qkv_tc_kernel<B_CONST>, dim3(grid_tc), 128, s,
            static_cast<const uint8_t*>(w_q.data), w_q.row_scales,
            static_cast<const uint8_t*>(w_k.data), w_k.row_scales,
            static_cast<const uint8_t*>(w_v.data), w_v.row_scales,
            x_h, out_q, out_k, out_v);
    } else {
        int grid = (TOTAL + 3) / 4;
        launch_pdl(fused_full_qkv_kernel<B_CONST, 0>, dim3(grid), 128, s,
            static_cast<const uint8_t*>(w_q.data), static_cast<const void*>(w_q.row_scales), 1.0f,
            static_cast<const uint8_t*>(w_k.data), static_cast<const void*>(w_k.row_scales), 1.0f,
            static_cast<const uint8_t*>(w_v.data), static_cast<const void*>(w_v.row_scales), 1.0f,
            x_h, out_q, out_k, out_v);
    }
}

// ============================================================================
// Wave 13 (M3): Native CUDA 13.3 cublasLt block-scaled prefill GEMM (sm_120a)
// Empirically verified on RTX 5090:
//  - FP4 (VEC16_UE4M3): any M (mult of 16), any N = B (even non-16), any K (mult of 32)
//    -> ~1278 TFLOPS (5.68x vs FP16 cublasGemmEx), direct to CUDA_R_32F
//  - FP8 (SCALAR_32F): any M (mult of 16), any K (mult of 16)
//    -> ~589 TFLOPS (2.6x vs FP16 cublasGemmEx), zero weight dequant
// ============================================================================
__device__ __forceinline__ size_t swizzle_128x4(int row, int k_blk, int k_blks_padded) {
    int n_k_tiles = k_blks_padded >> 2;
    int rt = row >> 7;
    int kt = k_blk >> 2;
    int r128 = row & 127;
    return ((size_t)(rt * n_k_tiles + kt) * 512) + (size_t)(r128 & 31) * 16 + (size_t)(r128 >> 5) * 4 + (size_t)(k_blk & 3);
}

__global__ void swizzle_scales_128x4_kernel(
    const uint8_t* __restrict__ src_scales,
    uint8_t* __restrict__ dst_swz,
    int rows, int rows_pad, int k_blk, int k_blk_pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows_pad * k_blk_pad;
    if (idx >= total) return;
    int row = idx / k_blk_pad;
    int kb = idx - row * k_blk_pad;
    uint8_t v = (row < rows && kb < k_blk) ? src_scales[row * k_blk + kb] : (uint8_t)0;
    dst_swz[swizzle_128x4(row, kb, k_blk_pad)] = v;
}

__global__ void quant_f16_to_nvfp4_swz_kernel(
    const __half* __restrict__ x_h,
    uint8_t* __restrict__ x_fp4,
    uint8_t* __restrict__ x_scales_swz,
    int N, int N_pad, int K, int k_blk_pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N_pad * k_blk_pad;
    if (idx >= total) return;
    int n = idx / k_blk_pad;
    int kb = idx - n * k_blk_pad;
    if (n >= N || kb >= (K >> 4)) {
        x_scales_swz[swizzle_128x4(n, kb, k_blk_pad)] = 0;
        return;
    }
    const __half* src = x_h + (size_t)n * K + (size_t)kb * 16;
    float v[16];
    float blk_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = __half2float(src[i]);
        blk_amax = fmaxf(blk_amax, fabsf(v[i]));
    }
    float sc_raw = fminf(blk_amax / 6.0f, 448.0f);
    uint8_t sc_u8 = float_to_e4m3(sc_raw);
    x_scales_swz[swizzle_128x4(n, kb, k_blk_pad)] = sc_u8;
    float sc_val = cvt_e4m3_to_float(sc_u8);
    float inv = (sc_val > 1e-12f) ? (1.0f / sc_val) : 0.0f;
    uint8_t* dp = x_fp4 + (size_t)n * (K >> 1) + (size_t)kb * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t q0 = quant_e2m1(v[2 * i + 0] * inv);
        uint8_t q1 = quant_e2m1(v[2 * i + 1] * inv);
        dp[i] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
}

__global__ void quant_f16_to_fp8_pertoken_kernel(
    const __half* __restrict__ x_h,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    int B, int K) {
    int b = blockIdx.x;
    if (b >= B) return;
    const __half* src = x_h + (size_t)b * K;
    uint8_t* dst = x_fp8 + (size_t)b * K;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float mx = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        mx = fmaxf(mx, fabsf(__half2float(src[k])));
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
            x_scales[b] = sc;
            s_inv = 1.0f / sc;
        }
    }
    __syncthreads();
    float inv = s_inv;
    for (int k = tid; k < K; k += blockDim.x) {
        dst[k] = float_to_e4m3(__half2float(src[k]) * inv);
    }
}

__global__ void scale_y_outer_kernel(
    float* __restrict__ y,
    const float* __restrict__ row_scales,
    const float* __restrict__ col_scales,
    int M, int B) {
    int total = M * B;
    if ((M & 3) == 0) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int n4 = total >> 2;
        if (idx >= n4) return;
        int base = idx * 4;
        int b = base / M;
        int m = base - b * M;
        float cs = __ldg(col_scales + b);
        float4 v = *reinterpret_cast<float4*>(y + base);
        v.x *= __ldg(row_scales + m + 0) * cs;
        v.y *= __ldg(row_scales + m + 1) * cs;
        v.z *= __ldg(row_scales + m + 2) * cs;
        v.w *= __ldg(row_scales + m + 3) * cs;
        *reinterpret_cast<float4*>(y + base) = v;
    } else {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        int b = idx / M;
        int m = idx - b * M;
        y[idx] *= __ldg(row_scales + m) * __ldg(col_scales + b);
    }
}

// ── cublasLt context + heuristic cache ─────────────────────────────────────
enum class LtKind : uint8_t { FP4 = 0, FP8 = 1 };

struct LtCtx {
    cublasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 32ull * 1024ull * 1024ull;
    float* d_one = nullptr;
    struct CacheEntry {
        uint8_t valid = 0;
        uint8_t kind = 0;
        int32_t M = 0, N = 0, K = 0;
        cublasLtMatmulAlgo_t algo = {};
    };
    CacheEntry cache[128] = {};
};

static LtCtx& get_lt_ctx() {
    static LtCtx ctx;
    if (!ctx.handle) {
        cublasStatus_t st = cublasLtCreate(&ctx.handle);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "cublasLtCreate failed: %d\n", (int)st);
            std::exit(1);
        }
        if (cudaMalloc(&ctx.workspace, ctx.workspace_bytes) != cudaSuccess ||
            cudaMalloc(&ctx.d_one, sizeof(float)) != cudaSuccess) {
            fprintf(stderr, "cublasLt workspace alloc failed\n");
            std::exit(1);
        }
        float one = 1.0f;
        cudaMemcpy(ctx.d_one, &one, sizeof(float), cudaMemcpyHostToDevice);
    }
    return ctx;
}

static int lt_cache_index(LtKind kind, int M, int N, int K) {
    uint32_t h = (uint32_t)kind * 374761393u
               ^ (uint32_t)M * 2654435761u
               ^ (uint32_t)N * 2246822519u
               ^ (uint32_t)K * 3266489917u;
    h ^= h >> 16;
    h *= 0x7feb352dU;
    h ^= h >> 15;
    return (int)(h & 127u);
}

static bool lt_get_algo(
    LtCtx& ctx, LtKind kind, int M, int N, int K,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
    cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
    cublasLtMatmulAlgo_t* out_algo) {
    int idx = lt_cache_index(kind, M, N, K);
    LtCtx::CacheEntry& e = ctx.cache[idx];
    if (e.valid && e.kind == (uint8_t)kind && e.M == M && e.N == N && e.K == K) {
        *out_algo = e.algo;
        return true;
    }
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &ctx.workspace_bytes, sizeof(ctx.workspace_bytes));
    cublasLtMatmulHeuristicResult_t hr;
    int nhr = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        ctx.handle, desc, Adesc, Bdesc, Cdesc, Ddesc, pref, 1, &hr, &nhr);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || nhr < 1 || hr.state != CUBLAS_STATUS_SUCCESS) return false;
    if (hr.workspaceSize > ctx.workspace_bytes) return false;
    e.valid = 1; e.kind = (uint8_t)kind; e.M = M; e.N = N; e.K = K;
    e.algo = hr.algo;
    *out_algo = hr.algo;
    return true;
}

static bool lt_fp4_gemm(
    const llm5090::LinearWeight* w, const void* x_h, float* y,
    void* w_f16_scratch, int32_t B, cudaStream_t stream) {
    int M = w->rows, K = w->cols;
    int N = (int)B;
    int M_pad = (M + 127) & ~127;
    int N_pad = (N + 127) & ~127;
    int k_blk = K >> 4;
    int k_blk_pad = (k_blk + 3) & ~3;

    size_t sA_bytes = (size_t)M_pad * k_blk_pad;
    size_t x_fp4_bytes = (size_t)N * (K >> 1);
    size_t off_sA = 0;
    size_t off_x = (off_sA + sA_bytes + 255) & ~(size_t)255;
    size_t off_sB = (off_x + x_fp4_bytes + 255) & ~(size_t)255;
    uint8_t* scratch = static_cast<uint8_t*>(w_f16_scratch);
    uint8_t* sA = scratch + off_sA;
    uint8_t* x_fp4 = scratch + off_x;
    uint8_t* sB = scratch + off_sB;

    int sA_total = M_pad * k_blk_pad;
    swizzle_scales_128x4_kernel<<<(sA_total + 255) / 256, 256, 0, stream>>>(
        w->scales, sA, M, M_pad, k_blk, k_blk_pad);
    int sB_total = N_pad * k_blk_pad;
    quant_f16_to_nvfp4_swz_kernel<<<(sB_total + 255) / 256, 256, 0, stream>>>(
        static_cast<const __half*>(x_h), x_fp4, sB, N, N_pad, K, k_blk_pad);

    LtCtx& ctx = get_lt_ctx();

    cublasLtMatmulDesc_t desc = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    int32_t trA = CUBLAS_OP_T, trB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trA, sizeof(trA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &trB, sizeof(trB));
    int32_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    const void* aScale = sA;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &aScale, sizeof(aScale));
    const void* bScale = sB;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &bScale, sizeof(bScale));

    cublasLtMatrixLayout_t Adesc = nullptr, Bdesc = nullptr, Cdesc = nullptr, Ddesc = nullptr;
    bool layouts_ok =
        cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_4F_E2M1, (uint64_t)K, (uint64_t)M, (int64_t)K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_4F_E2M1, (uint64_t)K, (uint64_t)N, (int64_t)K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_32F, (uint64_t)M, (uint64_t)N, (int64_t)M) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&Ddesc, CUDA_R_32F, (uint64_t)M, (uint64_t)N, (int64_t)M) == CUBLAS_STATUS_SUCCESS;
    if (!layouts_ok) {
        if (Adesc) cublasLtMatrixLayoutDestroy(Adesc);
        if (Bdesc) cublasLtMatrixLayoutDestroy(Bdesc);
        if (Cdesc) cublasLtMatrixLayoutDestroy(Cdesc);
        if (Ddesc) cublasLtMatrixLayoutDestroy(Ddesc);
        cublasLtMatmulDescDestroy(desc);
        return false;
    }

    cublasLtMatmulAlgo_t algo;
    bool got = lt_get_algo(ctx, LtKind::FP4, M, N, K, desc, Adesc, Bdesc, Cdesc, Ddesc, &algo);
    if (!got) {
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Cdesc);
        cublasLtMatrixLayoutDestroy(Ddesc);
        cublasLtMatmulDescDestroy(desc);
        return false;
    }

    float alpha = w->global_scale;
    float beta = 0.0f;
    const void* alphaPtr = &alpha;
    const void* betaPtr = &beta;
    cublasStatus_t st = cublasLtMatmul(
        ctx.handle, desc, alphaPtr,
        w->data, Adesc,
        x_fp4, Bdesc,
        betaPtr,
        y, Cdesc,
        y, Ddesc,
        &algo,
        ctx.workspace, ctx.workspace_bytes, stream);
    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Cdesc);
    cublasLtMatrixLayoutDestroy(Ddesc);
    cublasLtMatmulDescDestroy(desc);
    return st == CUBLAS_STATUS_SUCCESS;
}

static bool lt_fp8_gemm(
    const llm5090::LinearWeight* w, const void* x_h, float* y,
    void* w_f16_scratch, int32_t B, cudaStream_t stream) {
    int M = w->rows, K = w->cols;
    int N = (int)B;
    size_t x_fp8_bytes = (size_t)N * (size_t)K;
    uint8_t* scratch = static_cast<uint8_t*>(w_f16_scratch);
    uint8_t* x_fp8 = scratch;
    float* x_scales = reinterpret_cast<float*>(scratch + ((x_fp8_bytes + 255) & ~(size_t)255));

    quant_f16_to_fp8_pertoken_kernel<<<N, 256, 0, stream>>>(
        static_cast<const __half*>(x_h), x_fp8, x_scales, N, K);

    LtCtx& ctx = get_lt_ctx();

    cublasLtMatmulDesc_t desc = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    int32_t trA = CUBLAS_OP_T, trB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trA, sizeof(trA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &trB, sizeof(trB));
    int32_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    const void* aScale = ctx.d_one;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &aScale, sizeof(aScale));
    const void* bScale = ctx.d_one;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &bScale, sizeof(bScale));

    cublasLtMatrixLayout_t Adesc = nullptr, Bdesc = nullptr, Cdesc = nullptr, Ddesc = nullptr;
    bool layouts_ok =
        cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)M, (int64_t)K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)N, (int64_t)K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_32F, (uint64_t)M, (uint64_t)N, (int64_t)M) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&Ddesc, CUDA_R_32F, (uint64_t)M, (uint64_t)N, (int64_t)M) == CUBLAS_STATUS_SUCCESS;
    if (!layouts_ok) {
        if (Adesc) cublasLtMatrixLayoutDestroy(Adesc);
        if (Bdesc) cublasLtMatrixLayoutDestroy(Bdesc);
        if (Cdesc) cublasLtMatrixLayoutDestroy(Cdesc);
        if (Ddesc) cublasLtMatrixLayoutDestroy(Ddesc);
        cublasLtMatmulDescDestroy(desc);
        return false;
    }

    cublasLtMatmulAlgo_t algo;
    bool got = lt_get_algo(ctx, LtKind::FP8, M, N, K, desc, Adesc, Bdesc, Cdesc, Ddesc, &algo);
    if (!got) {
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Cdesc);
        cublasLtMatrixLayoutDestroy(Ddesc);
        cublasLtMatmulDescDestroy(desc);
        return false;
    }

    float alpha = 1.0f;
    float beta = 0.0f;
    const void* alphaPtr = &alpha;
    const void* betaPtr = &beta;
    cublasStatus_t st = cublasLtMatmul(
        ctx.handle, desc, alphaPtr,
        w->data, Adesc,
        x_fp8, Bdesc,
        betaPtr,
        y, Cdesc,
        y, Ddesc,
        &algo,
        ctx.workspace, ctx.workspace_bytes, stream);
    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Cdesc);
    cublasLtMatrixLayoutDestroy(Ddesc);
    cublasLtMatmulDescDestroy(desc);
    if (st != CUBLAS_STATUS_SUCCESS) return false;

    int total = M * N;
    int threads = ((M & 3) == 0) ? (total >> 2) : total;
    scale_y_outer_kernel<<<(threads + 255) / 256, 256, 0, stream>>>(
        y, w->row_scales, x_scales, M, N);
    return true;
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
float le5090_pack_bf16_to_nvfp4(
    const void* src_bf16, void* dst_data, uint8_t* dst_scales, float* d_amax, int32_t rows, int32_t cols) {
    size_t n = (size_t)rows * cols;
    CUDA_CHECK(cudaMemset(d_amax, 0, sizeof(float)));
    int ablocks = (int)min((n + 255) / 256, (size_t)1024);
    llm5090::bf16_tensor_amax_kernel<<<ablocks, 256>>>(static_cast<const __nv_bfloat16*>(src_bf16), n, d_amax);
    float amax = 0.0f;
    CUDA_CHECK(cudaMemcpy(&amax, d_amax, sizeof(float), cudaMemcpyDeviceToHost));
    float gscale = fmaxf(amax / (6.0f * 448.0f), 1e-12f);
    float inv_gscale = 1.0f / gscale;
    size_t total_blocks16 = (size_t)rows * (cols >> 4);
    llm5090::bf16_to_nvfp4_pack_kernel<<<(int)((total_blocks16 + 255) / 256), 256>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<uint8_t*>(dst_data), dst_scales, inv_gscale, total_blocks16);
    return gscale;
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
int32_t le5090_cuda_event_create(void** out_event) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    *out_event = static_cast<void*>(ev);
    return (int32_t)err;
}
int32_t le5090_cuda_event_destroy(void* event) {
    return (int32_t)cudaEventDestroy(static_cast<cudaEvent_t>(event));
}
int32_t le5090_cuda_event_record(void* event, void* stream) {
    return (int32_t)cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream));
}
int32_t le5090_cuda_stream_wait_event(void* stream, void* event) {
    return (int32_t)cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(event), 0);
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

// LE5090_SHAPE_LOG=1 prints every distinct (kind, rows, cols, batch) wide-GEMM launch once. That is
// the input to the per-shape bandwidth accounting in BENCHMARKS 1.20 -- CUPTI gives the time per
// launch shape, this gives the weight bytes for it.
static void log_wide_shape(const char* who, int kind, int rows, int cols, int B) {
    static const bool enabled = getenv("LE5090_SHAPE_LOG") != nullptr;
    if (!enabled) return;
    static int seen_n = 0;
    static int seen[96][3];
    for (int i = 0; i < seen_n; ++i) {
        if (seen[i][0] == kind && seen[i][1] == rows && seen[i][2] == cols) return;
    }
    if (seen_n < 96) {
        seen[seen_n][0] = kind;
        seen[seen_n][1] = rows;
        seen[seen_n][2] = cols;
        ++seen_n;
    }
    fprintf(stderr, "[shape] %s kind=%d rows=%d cols=%d B=%d\n", who, kind, rows, cols, B);
}

// Lower bound of the wide (32-row/block, weights-read-once) GEMV dispatch. The shipped value is 9:
// B <= 8 uses the per-batch-size specialised TC kernels, B = 9..32 the wide ones. Setting
// LE5090_WIDE_MINB=2 pushes the wide kernels down onto small batches, which is how "is the wide
// kernel actually faster at B=8?" gets measured at engine level (bit-identity is checked by diffing
// the generated token stream, since both families claim the same accumulation order).
static int wide_min_b() {
    static const int v = [] {
        const char* e = getenv("LE5090_WIDE_MINB");
        const int n = e ? atoi(e) : 9;
        return (n >= 2 && n <= 32) ? n : 9;
    }();
    return v;
}

// --- Linear GEMV (B <= 32 Zero-Shuffle TC!) & cuBLAS Tensor Core Prefill GEMM (B > 32) ---
void le5090_launch_linear_h(
    const llm5090::LinearWeight* w, const void* x_h, float* y, int32_t B, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* xh = static_cast<const __half*>(x_h);
    if (B >= wide_min_b() && B <= 32) {
        log_wide_shape("linear", static_cast<int>(w->kind), w->rows, w->cols, B);
        int grid_tc = (w->rows + 31) / 32;   // wide kernels cover 32 output rows per block
        if (w->kind == llm5090::WeightKind::NVFP4) {
            if (B <= llm5090::TC_WIDE_TILES2_MAX_B) {
                llm5090::launch_pdl(llm5090::linear_nvfp4_tc_wide_kernel<2>, dim3(grid_tc), 128, s,
                    static_cast<const uint8_t*>(w->data), w->scales, w->global_scale, xh, y, w->rows, w->cols, B);
            } else {
                llm5090::launch_pdl(llm5090::linear_nvfp4_tc_wide_kernel<4>, dim3(grid_tc), 128, s,
                    static_cast<const uint8_t*>(w->data), w->scales, w->global_scale, xh, y, w->rows, w->cols, B);
            }
            return;
        } else if (w->kind == llm5090::WeightKind::FP8) {
            if (B <= llm5090::TC_WIDE_TILES2_MAX_B) {
                llm5090::launch_pdl(llm5090::linear_fp8_tc_wide_kernel<2>, dim3(grid_tc), 128, s,
                    static_cast<const uint8_t*>(w->data), w->row_scales, xh, y, w->rows, w->cols, B);
            } else {
                llm5090::launch_pdl(llm5090::linear_fp8_tc_wide_kernel<4>, dim3(grid_tc), 128, s,
                    static_cast<const uint8_t*>(w->data), w->row_scales, xh, y, w->rows, w->cols, B);
            }
            return;
        }
    }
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
    if (w->kind == llm5090::WeightKind::NVFP4 && B >= 32 &&
        (w->rows % 16 == 0) && (w->cols % 32 == 0) && w_f16_scratch != nullptr &&
        llm5090::lt_fp4_gemm(w, x_h, y, w_f16_scratch, B, s)) {
        return;
    }
    if (w->kind == llm5090::WeightKind::FP8 && B >= 32 &&
        (w->rows % 16 == 0) && (w->cols % 16 == 0) && w_f16_scratch != nullptr &&
        llm5090::lt_fp8_gemm(w, x_h, y, w_f16_scratch, B, s)) {
        return;
    }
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

    // Quantized weights that miss the native cublasLt block-scaled path (unaligned rows/cols, or a
    // null f16 scratch) are dequantised to a 2-byte scratch before the GEMM -- 4-8x the traffic.
    // That used to be silent, which makes a new model look like a mystery slowdown, so warn once.
    if (w->kind == llm5090::WeightKind::NVFP4 || w->kind == llm5090::WeightKind::FP8) {
        static bool warned_fallback = false;
        if (!warned_fallback) {
            warned_fallback = true;
            fprintf(stderr,
                    "[linear] prefill GEMM fallback to dequant+f16 cublas (%s, rows=%d cols=%d B=%d, "
                    "scratch=%s): check rows%%16 cols%%32 alignment\n",
                    w->kind == llm5090::WeightKind::NVFP4 ? "NVFP4" : "FP8",
                    w->rows, w->cols, B, w_f16_scratch ? "ok" : "null");
        }
    }

    __half* wf16 = static_cast<__half*>(w_f16_scratch);
    if (w->kind == llm5090::WeightKind::NVFP4) {
        size_t total_pairs = (size_t)w->rows * (w->cols >> 5);
        llm5090::dequant_nvfp4_to_f16_kernel<<<(int)((total_pairs + 255) / 256), 256, 0, s>>>(
            static_cast<const uint8_t*>(w->data), w->scales, wf16, total_pairs);
    } else {
        dim3 g_fp8(w->rows, ((w->cols >> 4) + 255) / 256);
        llm5090::dequant_fp8_to_f16_kernel<<<g_fp8, 256, 0, s>>>(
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
    int grid_tc = (w_gate->rows + 15) / 16;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint8_t* gd = static_cast<const uint8_t*>(w_gate->data);
    const uint8_t* ud = static_cast<const uint8_t*>(w_up->data);
    const __half* xh = static_cast<const __half*>(x_h);
    __half* oh = static_cast<__half*>(out_h);
    if (w_gate->kind == llm5090::WeightKind::FP8) {
        switch (B) {
            case 2: llm5090::launch_pdl(llm5090::fused_fp8_gate_up_swiglu_tc_kernel<2>, dim3(grid_tc), 128, s, gd, w_gate->row_scales, ud, w_up->row_scales, xh, oh, w_gate->rows, w_gate->cols); break;
            case 3: llm5090::launch_pdl(llm5090::fused_fp8_gate_up_swiglu_tc_kernel<3>, dim3(grid_tc), 128, s, gd, w_gate->row_scales, ud, w_up->row_scales, xh, oh, w_gate->rows, w_gate->cols); break;
            case 4: llm5090::launch_pdl(llm5090::fused_fp8_gate_up_swiglu_tc_kernel<4>, dim3(grid_tc), 128, s, gd, w_gate->row_scales, ud, w_up->row_scales, xh, oh, w_gate->rows, w_gate->cols); break;
            case 5: llm5090::launch_pdl(llm5090::fused_fp8_gate_up_swiglu_tc_kernel<5>, dim3(grid_tc), 128, s, gd, w_gate->row_scales, ud, w_up->row_scales, xh, oh, w_gate->rows, w_gate->cols); break;
            case 6: llm5090::launch_pdl(llm5090::fused_fp8_gate_up_swiglu_tc_kernel<6>, dim3(grid_tc), 128, s, gd, w_gate->row_scales, ud, w_up->row_scales, xh, oh, w_gate->rows, w_gate->cols); break;
            case 7: llm5090::launch_pdl(llm5090::fused_fp8_gate_up_swiglu_tc_kernel<7>, dim3(grid_tc), 128, s, gd, w_gate->row_scales, ud, w_up->row_scales, xh, oh, w_gate->rows, w_gate->cols); break;
            case 8: llm5090::launch_pdl(llm5090::fused_fp8_gate_up_swiglu_tc_kernel<8>, dim3(grid_tc), 128, s, gd, w_gate->row_scales, ud, w_up->row_scales, xh, oh, w_gate->rows, w_gate->cols); break;
            default: break;
        }
        return;
    }
    if (B >= wide_min_b() && B <= 32) {
        int grid_wide = (w_gate->rows + 31) / 32;   // wide gate/up kernel: 32 rows per block
        log_wide_shape("gate_up", static_cast<int>(w_gate->kind), w_gate->rows, w_gate->cols, B);
        if (B <= llm5090::TC_WIDE_TILES2_MAX_B) {
            llm5090::launch_pdl(llm5090::fused_nvfp4_gate_up_swiglu_tc_wide_kernel<2>, dim3(grid_wide), 128, s,
                gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols, B);
        } else {
            llm5090::launch_pdl(llm5090::fused_nvfp4_gate_up_swiglu_tc_wide_kernel<4>, dim3(grid_wide), 128, s,
                gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols, B);
        }
        return;
    }
    switch (B) {
        case 1: llm5090::launch_pdl(llm5090::fused_nvfp4_gate_up_swiglu_kernel<1>, dim3(grid), 128, s, gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 2: llm5090::launch_pdl(llm5090::fused_nvfp4_gate_up_swiglu_tc_kernel<2>, dim3(grid_tc), 128, s, gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 3: llm5090::launch_pdl(llm5090::fused_nvfp4_gate_up_swiglu_tc_kernel<3>, dim3(grid_tc), 128, s, gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 4: llm5090::launch_pdl(llm5090::fused_nvfp4_gate_up_swiglu_tc_kernel<4>, dim3(grid_tc), 128, s, gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 5: llm5090::launch_pdl(llm5090::fused_nvfp4_gate_up_swiglu_tc_kernel<5>, dim3(grid_tc), 128, s, gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 6: llm5090::launch_pdl(llm5090::fused_nvfp4_gate_up_swiglu_tc_kernel<6>, dim3(grid_tc), 128, s, gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 7: llm5090::launch_pdl(llm5090::fused_nvfp4_gate_up_swiglu_tc_kernel<7>, dim3(grid_tc), 128, s, gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        case 8: llm5090::launch_pdl(llm5090::fused_nvfp4_gate_up_swiglu_tc_kernel<8>, dim3(grid_tc), 128, s, gd, w_gate->scales, w_gate->global_scale, ud, w_up->scales, w_up->global_scale, xh, oh, w_gate->rows, w_gate->cols); break;
        default: break;
    }
}

void le5090_launch_fused_gdn_in_proj(
    const llm5090::LinearWeight* w_qkv,
    const llm5090::LinearWeight* w_z,
    const void* w_a,
    const void* w_b,
    const void* x_h,
    float* out_qkv,
    float* out_z,
    float* out_a,
    float* out_b,
    int32_t B,
    void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* wa = static_cast<const __nv_bfloat16*>(w_a);
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w_b);
    const __half* xh = static_cast<const __half*>(x_h);
    switch (B) {
        case 1: llm5090::dispatch_fused_gdn_b<1>(*w_qkv, *w_z, wa, wb, xh, out_qkv, out_z, out_a, out_b, s); break;
        case 2: llm5090::dispatch_fused_gdn_b<2>(*w_qkv, *w_z, wa, wb, xh, out_qkv, out_z, out_a, out_b, s); break;
        case 3: llm5090::dispatch_fused_gdn_b<3>(*w_qkv, *w_z, wa, wb, xh, out_qkv, out_z, out_a, out_b, s); break;
        case 4: llm5090::dispatch_fused_gdn_b<4>(*w_qkv, *w_z, wa, wb, xh, out_qkv, out_z, out_a, out_b, s); break;
        case 5: llm5090::dispatch_fused_gdn_b<5>(*w_qkv, *w_z, wa, wb, xh, out_qkv, out_z, out_a, out_b, s); break;
        case 6: llm5090::dispatch_fused_gdn_b<6>(*w_qkv, *w_z, wa, wb, xh, out_qkv, out_z, out_a, out_b, s); break;
        case 7: llm5090::dispatch_fused_gdn_b<7>(*w_qkv, *w_z, wa, wb, xh, out_qkv, out_z, out_a, out_b, s); break;
        case 8: llm5090::dispatch_fused_gdn_b<8>(*w_qkv, *w_z, wa, wb, xh, out_qkv, out_z, out_a, out_b, s); break;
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
    le5090_launch_fused_gdn_in_proj(w_qkv, w_z, w_a, w_b, x_h, out_qkv, out_z, out_a, out_b, 1, stream);
}

void le5090_launch_fused_full_qkv(
    const llm5090::LinearWeight* w_q,
    const llm5090::LinearWeight* w_k,
    const llm5090::LinearWeight* w_v,
    const void* x_h,
    float* out_q,
    float* out_k,
    float* out_v,
    int32_t B,
    void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* xh = static_cast<const __half*>(x_h);
    switch (B) {
        case 1: llm5090::dispatch_fused_full_qkv_b<1>(*w_q, *w_k, *w_v, xh, out_q, out_k, out_v, s); break;
        case 2: llm5090::dispatch_fused_full_qkv_b<2>(*w_q, *w_k, *w_v, xh, out_q, out_k, out_v, s); break;
        case 3: llm5090::dispatch_fused_full_qkv_b<3>(*w_q, *w_k, *w_v, xh, out_q, out_k, out_v, s); break;
        case 4: llm5090::dispatch_fused_full_qkv_b<4>(*w_q, *w_k, *w_v, xh, out_q, out_k, out_v, s); break;
        case 5: llm5090::dispatch_fused_full_qkv_b<5>(*w_q, *w_k, *w_v, xh, out_q, out_k, out_v, s); break;
        case 6: llm5090::dispatch_fused_full_qkv_b<6>(*w_q, *w_k, *w_v, xh, out_q, out_k, out_v, s); break;
        case 7: llm5090::dispatch_fused_full_qkv_b<7>(*w_q, *w_k, *w_v, xh, out_q, out_k, out_v, s); break;
        case 8: llm5090::dispatch_fused_full_qkv_b<8>(*w_q, *w_k, *w_v, xh, out_q, out_k, out_v, s); break;
        default: break;
    }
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
    le5090_launch_fused_full_qkv(w_q, w_k, w_v, x_h, out_q, out_k, out_v, 1, stream);
}

void le5090_launch_fused_fp8_qkv(
    const llm5090::LinearWeight* w_q,
    const llm5090::LinearWeight* w_k,
    const llm5090::LinearWeight* w_v,
    const void* x_h,
    float* out_q,
    float* out_k,
    float* out_v,
    int32_t B,
    void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* xh = static_cast<const __half*>(x_h);
    int grid = (w_q->rows + 2 * w_k->rows + 15) / 16;
    const uint8_t* dq = static_cast<const uint8_t*>(w_q->data);
    const uint8_t* dk = static_cast<const uint8_t*>(w_k->data);
    const uint8_t* dv = static_cast<const uint8_t*>(w_v->data);
    switch (B) {
        case 2: llm5090::launch_pdl(llm5090::fused_fp8_qkv_generic_tc_kernel<2>, dim3(grid), 128, s, dq, w_q->row_scales, w_q->rows, dk, w_k->row_scales, w_k->rows, dv, w_v->row_scales, xh, out_q, out_k, out_v, w_q->cols); break;
        case 3: llm5090::launch_pdl(llm5090::fused_fp8_qkv_generic_tc_kernel<3>, dim3(grid), 128, s, dq, w_q->row_scales, w_q->rows, dk, w_k->row_scales, w_k->rows, dv, w_v->row_scales, xh, out_q, out_k, out_v, w_q->cols); break;
        case 4: llm5090::launch_pdl(llm5090::fused_fp8_qkv_generic_tc_kernel<4>, dim3(grid), 128, s, dq, w_q->row_scales, w_q->rows, dk, w_k->row_scales, w_k->rows, dv, w_v->row_scales, xh, out_q, out_k, out_v, w_q->cols); break;
        case 5: llm5090::launch_pdl(llm5090::fused_fp8_qkv_generic_tc_kernel<5>, dim3(grid), 128, s, dq, w_q->row_scales, w_q->rows, dk, w_k->row_scales, w_k->rows, dv, w_v->row_scales, xh, out_q, out_k, out_v, w_q->cols); break;
        case 6: llm5090::launch_pdl(llm5090::fused_fp8_qkv_generic_tc_kernel<6>, dim3(grid), 128, s, dq, w_q->row_scales, w_q->rows, dk, w_k->row_scales, w_k->rows, dv, w_v->row_scales, xh, out_q, out_k, out_v, w_q->cols); break;
        case 7: llm5090::launch_pdl(llm5090::fused_fp8_qkv_generic_tc_kernel<7>, dim3(grid), 128, s, dq, w_q->row_scales, w_q->rows, dk, w_k->row_scales, w_k->rows, dv, w_v->row_scales, xh, out_q, out_k, out_v, w_q->cols); break;
        case 8: llm5090::launch_pdl(llm5090::fused_fp8_qkv_generic_tc_kernel<8>, dim3(grid), 128, s, dq, w_q->row_scales, w_q->rows, dk, w_k->row_scales, w_k->rows, dv, w_v->row_scales, xh, out_q, out_k, out_v, w_q->cols); break;
        default: break;
    }
}

int le5090_cuda_mem_get_info(size_t* free_bytes, size_t* total_bytes) {
    return (int)cudaMemGetInfo(free_bytes, total_bytes);
}

int le5090_cuda_set_device_yield() {
    cudaError_t err = cudaSetDeviceFlags(cudaDeviceScheduleYield);
    if (err == cudaErrorSetOnActiveProcess) {
        (void)cudaGetLastError();
        return 0;
    }
    return (int)err;
}

} // extern "C"

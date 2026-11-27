#pragma once

#include "config.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace llm5090 {

// ============================================================================
// Blackwell (sm_120a) PDL, Streaming Load, PTX Dequant, and Tensor Core MMA
// ============================================================================

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// 128-bit non-allocating L1 / 256B-L2 streaming load for weight matrices (keeps activations hot in L1!)
__device__ __forceinline__ uint4 ld_stream_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_stream_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_stream_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint8_t ld_scale_u8(const void* p) {
    uint16_t v;
    asm volatile("ld.global.nc.u8 %0, [%1];" : "=h"(v) : "l"(p));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ uint16_t ld_scale_u16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

// Coherent, non-hoistable loads for values produced by a PDL predecessor
__device__ __forceinline__ float ld_dep_f32(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

// Blackwell Programmatic Dependent Launch (PDL) overlap helper
template <class... KArgs, class... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, int block, cudaStream_t stream, Args&&... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(block);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...));
}

// Hardware FP16 Tensor Core MMA: D[16,8] = A[16,16] * B[16,8] + C[16,8] (FP32 accumulate)
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Hardware BF16 Tensor Core MMA: D[16,8] = A[16,16] * B[16,8] + C[16,8] (FP32 accumulate)
__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Blackwell sm_120 hardware PTX FP4 (e2m1x2) -> half2 conversion
__device__ __forceinline__ __half2 cvt_e2m1x2_to_half2(uint32_t byte_val) {
    uint32_t out;
#if __CUDA_ARCH__ >= 1000
    uint16_t tmp = static_cast<uint16_t>(byte_val);
    asm("{ .reg .b8 b0, b1;\n"
        "  mov.b16 {b0, b1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
        : "=r"(out) : "h"(tmp));
#else
    static constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    __half2 h = __floats2half2_rn(lut[byte_val & 0xFu], lut[(byte_val >> 4) & 0xFu]);
    out = *reinterpret_cast<uint32_t*>(&h);
#endif
    return *reinterpret_cast<__half2*>(&out);
}

__device__ __forceinline__ void cvt_e2m1x8_to_half2x4(
    uint32_t w, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
#if __CUDA_ARCH__ >= 1000
    uint32_t r0, r1, r2, r3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(w));
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
    h2 = *reinterpret_cast<__half2*>(&r2);
    h3 = *reinterpret_cast<__half2*>(&r3);
#else
    h0 = cvt_e2m1x2_to_half2(w & 0xFFu);
    h1 = cvt_e2m1x2_to_half2((w >> 8) & 0xFFu);
    h2 = cvt_e2m1x2_to_half2((w >> 16) & 0xFFu);
    h3 = cvt_e2m1x2_to_half2((w >> 24) & 0xFFu);
#endif
}

__device__ __forceinline__ __half2 cvt_e4m3x2_to_half2(uint16_t packed) {
    uint32_t out;
#if __CUDA_ARCH__ >= 890
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(packed));
#else
    __nv_fp8x2_e4m3 v;
    v.__x = packed;
    __half2 h = static_cast<__half2>(v);
    out = *reinterpret_cast<uint32_t*>(&h);
#endif
    return *reinterpret_cast<__half2*>(&out);
}

__device__ __forceinline__ float cvt_e4m3_to_float(uint8_t code) {
    __nv_fp8_e4m3 v;
    v.__x = code;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t float_to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v) {
    uint32_t mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

__device__ __forceinline__ float quarter_warp_sum(float v) {
    uint32_t mask = 0xffu << (threadIdx.x & 24);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

__device__ __forceinline__ float sub4_sum(float v) {
    uint32_t mask = 0xfu << (threadIdx.x & 28);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_min(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

} // namespace llm5090

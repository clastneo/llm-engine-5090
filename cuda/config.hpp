#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

namespace llm5090 {

// Pinned Qwen3.8-27B (Qwen3_5ForConditionalGeneration) geometry constants
constexpr int HIDDEN = 5120;
constexpr int INTERMEDIATE = 17408;
constexpr int NUM_LAYERS = 64;
constexpr int FULL_ATTN_INTERVAL = 4;
constexpr int NUM_FULL_LAYERS = 16; // layers 3, 7, 11, ..., 63
constexpr int NUM_GDN_LAYERS = 48;  // all other layers

constexpr int VOCAB_SIZE = 248320;
constexpr float RMS_EPS = 1e-6f;

// Full Gated Attention (16 layers)
constexpr int NUM_HEADS = 24;
constexpr int NUM_KV_HEADS = 4;
constexpr int GQA_RATIO = NUM_HEADS / NUM_KV_HEADS; // 6
constexpr int HEAD_DIM = 256;
constexpr int Q_DIM = NUM_HEADS * HEAD_DIM;      // 6144
constexpr int QG_DIM = Q_DIM * 2;                // 12288 (interleaved [Q_h(256), G_h(256)] per head)
constexpr int KV_DIM = NUM_KV_HEADS * HEAD_DIM;  // 1024
constexpr int ROPE_DIM = 64;                     // partial_rotary_factor = 0.25
constexpr int ROPE_HALF = ROPE_DIM / 2;          // 32
constexpr float ROPE_THETA = 10000000.0f;
constexpr float INV_SQRT_HEAD_DIM = 0.0625f;     // 1 / sqrt(256)

// Q4 Group-32 Asymmetric KV cache constants (8 groups per 256-dim head)
constexpr int KV_Q4_GROUP = 32;
constexpr int KV_Q4_GROUPS_PER_HEAD = HEAD_DIM / KV_Q4_GROUP; // 8
constexpr int KV_Q4_SCALES_PER_TOK = NUM_KV_HEADS * KV_Q4_GROUPS_PER_HEAD * 2; // 64 halfs
constexpr int KV_SPLIT_K = 64;

// Gated DeltaNet (48 layers)
constexpr int GDN_NUM_K_HEADS = 16;
constexpr int GDN_NUM_V_HEADS = 48;
constexpr int GDN_V_PER_K = GDN_NUM_V_HEADS / GDN_NUM_K_HEADS; // 3
constexpr int GDN_HEAD_DIM = 128;
constexpr int GDN_KEY_DIM = GDN_NUM_K_HEADS * GDN_HEAD_DIM;     // 2048
constexpr int GDN_VAL_DIM = GDN_NUM_V_HEADS * GDN_HEAD_DIM;     // 6144
constexpr int GDN_CONV_DIM = GDN_KEY_DIM * 2 + GDN_VAL_DIM;     // 10240
constexpr int GDN_CONV_K = 4;
constexpr float GDN_INV_SQRT_K = 0.08838834764831845f;          // 1 / sqrt(128)

constexpr int LM_HEAD_BLOCKS = 1024;

enum class WeightKind : uint8_t {
    BF16 = 0,
    FP8  = 1,
    NVFP4 = 2
};

enum class KVFormat : uint8_t {
    BF16 = 0,
    FP8  = 1,
    Q4   = 2
};

struct LinearWeight {
    WeightKind kind = WeightKind::BF16;
    int32_t rows = 0;
    int32_t cols = 0;
    void* data = nullptr;
    uint8_t* scales = nullptr;
    float* row_scales = nullptr;
    float global_scale = 1.0f;
};

struct SampleConfig {
    float inv_temp;
    float top_p;
    int32_t top_k;
    uint32_t pad;
    uint64_t seed;
};

constexpr bool is_full_attn_layer(int layer_idx) {
    return (layer_idx % FULL_ATTN_INTERVAL) == (FULL_ATTN_INTERVAL - 1);
}

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err__ = (call);                                                       \
        if (err__ != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,              \
                    cudaGetErrorString(err__));                                           \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

} // namespace llm5090

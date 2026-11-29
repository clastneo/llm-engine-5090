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

// Wide (B = 9..32) tensor-core GEMV dispatch: number of 8-row batch tiles per block.
// B <= TC_WIDE_TILES2_MAX_B -> 2 tiles, above -> 4 (register pressure vs occupancy, measured).
constexpr int TC_WIDE_TILES2_MAX_B = 16;

// Full-attention prefill query tile (rows per block). The KV tile is re-read once per query tile,
// and attention prefill is bound by that traffic (§1.26), so TQ directly divides it: 16 -> 32 halves
// the KV reads. TQ/16 16-row mma groups are processed per block.
constexpr int PREFILL_TQ = 32;

// Tiny-N bf16 GEMV (GDN in_proj_a/b): the row-loop mapping processes up to this many tokens per
// warp so one weight fetch serves them all (see q38_bf16_linear_row_kernel).
constexpr int TINY_GEMV_ROWLOOP_TOKENS = 8;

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
    NVFP4 = 2,
    MXFP8 = 3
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

struct Ink2DsparkLayerWeights {
    int32_t is_local = 0;
    void* input_norm = nullptr;   // BF16 [2304]
    void* post_norm = nullptr;    // BF16 [2304]
    void* dflare_norm = nullptr;  // BF16 [2304]
    void* q_norm = nullptr;       // BF16 [128]
    void* k_norm = nullptr;       // BF16 [128]
    void* k_norm_ctx = nullptr;   // BF16 [128]
    LinearWeight w_qkv{};         // NVFP4 [5120, 2304]
    LinearWeight w_o{};           // NVFP4 [2304, 3072]
    LinearWeight w_gu{};          // NVFP4 [18432, 2304]
    LinearWeight w_down{};        // NVFP4 [2304, 9216]
    LinearWeight w_kv_ctx{};      // NVFP4 [2048, 2304]
};

struct Ink2DsparkWeights {
    int32_t loaded = 0;
    int32_t draft_vocab_size = 0;
    float* fuse_alpha = nullptr;        // F32 [16]
    void* mask_embed = nullptr;         // BF16 [2304]
    void* norm_w = nullptr;             // BF16 [2304]
    void* markov_dflare_norm = nullptr; // BF16 [2304]
    void* markov_w1 = nullptr;          // BF16 [201024, 256]
    void* rnn_bias = nullptr;           // BF16 [768]
    void* rnn_w_sp = nullptr;           // BF16 [768, 512]
    void* rnn_w_h = nullptr;            // BF16 [768, 2304]
    void* rnn_w_f = nullptr;            // BF16 [768, 2304]
    void* hidden_out_w = nullptr;       // BF16 [2304, 256]
    void* hidden_out_b = nullptr;       // BF16 [2304]
    LinearWeight unembed_draft{};       // NVFP4 [Vd, 2304]
    LinearWeight fold_w{};              // NVFP4 [Vd, 256]
    float* fold_b = nullptr;            // F32 [Vd]
    int32_t* draft_vocab_ids = nullptr; // optional [Vd] -> real vocab ID
    int32_t* inv_draft_vocab_ids = nullptr; // optional [200058] -> draft idx or -1
    Ink2DsparkLayerWeights layers[3]{};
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

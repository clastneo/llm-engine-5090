# `llm-engine-5090`

A standalone, clean-room **Blackwell (`sm_120a`) CUDA + Zig** inference engine and OpenAI-compatible HTTP/SSE server tailored for **NVIDIA RTX 5090 (32 GiB VRAM)** — starting with full native support for **Qwen3.8-27B** (`Qwen3_5ForConditionalGeneration`) and **Runtime-Gated Fisher-LDA Directional Ablation**.

---

## Highlights

- **Zero-Python Core Engine**: Single compiled Zig + CUDA binary (`llm-engine-5090`), single contiguous GPU arena (`cudaMalloc`) for weights, single arena for runtime state/KV cache, and CUDA Graph capture for single-launch `B=1` decode.
- **Full 64-Layer Qwen3.8-27B Hybrid Architecture**:
  - **48× Gated DeltaNet (`linear_attention`) layers**: Causal 4-tap depthwise Conv1d + SiLU, high-occupancy **192-CTA warp-level FP32 Gated Delta Rule** decode kernel (saturating all 170 RTX 5090 SMs with zero `__syncthreads()`), register-resident prefill scan, and per-head `RMSNormGated`.
  - **16× Full Gated Attention (`self_attn`) layers**: Zero-centered `(1 + w)` RMSNorm on Q/K, Partial RoPE (`64/256`, `θ = 10,000,000`), Split-K decode & causal prefill fused with `sigmoid(gate)` output gating.
  - **64× Dense NVFP4 SwiGLU MLP**: Low-register-pressure fused `gate_proj + up_proj + SwiGLU` Blackwell PTX kernel (`cvt.rn.f16x2.e2m1x2` + `ld.global.nc.L1::no_allocate.L2::256B`).
- **Native Built-In Qwen3.8 MTP + N-gram Copy-Decode (100% Lossless Speculative Decoding)**:
  - Automatically loads the 15 `mtp.*` tensors already inside `nvidia/Qwen3.8-27B-NVFP4`, quantized on-the-fly from BF16 → per-row FP8 E4M3 (`~0.40 GiB`), paired with a dedicated 1-layer Q4 KV cache and an exact **`0.09 ms` GPU-to-GPU GDN recurrent state snapshot/replay rollback** (`~0.16 GiB`).
  - Combines **N-gram suffix Copy-Decode** (up to `6` draft tokens in `< 1 µs` for code edits / JSON / RAG) with **CUDA-Graphed Native MTP (`K = 4..5`)** and **CUDA-Graphed `B = 2..8` batched verification** (reads the 715 MiB NVFP4 LM head only once per verify step).
  - Works losslessly for **both greedy (`temp = 0.0`, 100% bit-exact match)** and **stochastic chat sampling (`temp > 0`)**: **`~195–199 tok/s`** at 256K context (**`~295 tok/s`** on code edits)!
- **256K Native Context on One RTX 5090**:
  - **48 Gated DeltaNet layers** use fixed `O(1)` recurrent state (`~157 MiB` total regardless of context length!).
  - **16 Full Attention layers** (`4` KV heads × `256` head dim) use **Group-32 Asymmetric Q4 KV Cache** (`~5.37 GiB` for full `262,144` tokens).
  - Total footprint at `262,144` context (`--embed-host`): **~21.8 GiB VRAM** (~10 GiB headroom on RTX 5090).
- **Runtime-Gated Fisher-LDA Uncensoring (`--ablation`)**:
  - Leaves the official `nvidia/Qwen3.8-27B-NVFP4` checkpoint **100% untouched** (zero weight modification, zero re-quantization loss).
  - Uses a tiny **~5.25 MiB** runtime sidecar (`qwen38-27b-ablation.safetensors`) applying detector-gated directional projection removal only when the Fisher-LDA refusal detector fires:
    $$y \;\leftarrow\; y \;-\; w_l \cdot \mathbb{I}(d_l \cdot y > \tau_l) \cdot \max(r_l \cdot y - c_l,\; 0) \cdot r_l$$
  - Built-in `llm-engine-5090 dump-writes` subcommand extracts all 64-layer residual writes directly on the RTX 5090 (no 54 GiB BF16 download required!).
- **Native 27-Layer Qwen3.8 Vision & Video Encoder (0 VRAM Standby)**:
  - Lazy-loads all 333 BF16 `model.visual.*` tensors (`~1.08 GiB` total including scratch, `~0.11 s` warm load) directly from the same official checkpoint ONLY when an image or video request arrives — **0 extra VRAM** for text-only sessions.
  - Exact `qwen3_5_vision` math: 3D `Conv3d` patch embedding (`patch=16`, `spatial_merge=2`, `temporal_patch=2`), bilinear `48×48` positional interpolation, axial 2D Vision RoPE, 27 BF16 cuBLAS Tensor Core ViT blocks, 2×2 Spatial Merger, timestamped video framing (`<0.5 seconds>`), and **Interleaved 3D M-RoPE (`mrope_section=[11, 11, 10]`)** with zero overhead on `B=1` text decode.
  - Supports PNG/JPEG/WebP/GIF images and MP4/WebM/MKV/MOV videos via CLI (`--image` / `--video`) and OpenAI `image_url` / `video_url` APIs.
- **OpenAI HTTP/1.1 + SSE Server**:
  - `/health`, `/v1/models`, `/v1/chat/completions` (streaming SSE & non-streaming JSON, multimodal `image_url` & `video_url`)
  - Native Qwen3.8 ChatML template, `<think>...</think>` streaming separation into `reasoning_content`, and Qwen3.8 XML `<tool_call>` → OpenAI `tool_calls` conversion.

---

## Architecture Overview

```text
  Input Tokens ──▶ Embedding (BF16, GPU or Pinned Host)
                       │
      ┌────────────────▼────────────────┐
      │   64x Qwen3.8 Decoder Layers    │
      │  ┌───────────────────────────┐  │
      │  │ L % 4 != 3 (48 layers):   │  │   Fused FP8 QKV+Z+A+B
      │  │   Gated DeltaNet          │  │   -> Causal Conv1d + SiLU
      │  │   O(1) 157 MiB State      │  │   -> 192-CTA FP32 Delta Rule
      │  │                           │  │   -> RMSNormGated + FP8 out_proj
      │  ├───────────────────────────┤  │
      │  │ L % 4 == 3 (16 layers):   │  │   Fused FP8 QG+K+V
      │  │   Full Gated Attention    │  │   -> Zero-Centered Q/K Norm + Partial RoPE
      │  │   Q4 Asym KV (256K ctx)   │  │   -> Split-K GQA + sigmoid(gate) + FP8 o_proj
      │  └─────────────┬─────────────┘  │
      │                ▼                │
      │   [Optional Fisher-LDA Hook]    │   y <- y - w * I(d.y > tau) * max(r.y - c, 0) * r
      │                │                │
      │   Fused NVFP4 Gate+Up+SwiGLU    │   17,408 intermediate -> NVFP4 down_proj
      │   [Optional Fisher-LDA Hook]    │
      └────────────────┬────────────────┘
                       ▼
           Zero-Centered Final RMSNorm
                       ▼
       NVFP4 LM Head (248,320 vocab) + GPU Sampler
```

---

## Requirements & Build

- **GPU**: NVIDIA RTX 5090 (Blackwell `sm_120a`, 32 GiB VRAM)
- **Toolchain**: Linux / WSL2 Ubuntu 24.04, CUDA Toolkit 12.8+ / 13.x (`nvcc`), Zig `0.17.1`, `ffmpeg` (for image/video frame decoding)
- **Model Checkpoint**: [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) (21.95 GB)

```bash
zig build                     # builds ReleaseFast ./zig-out/bin/llm-engine-5090
```

---

## Usage

### CLI Generation & Benchmark
```bash
# Direct answer
./zig-out/bin/llm-engine-5090 generate /opt/models/qwen38-27b-nvfp4 \
  --prompt "Write a thread-safe LRU cache in Python." \
  --effort none --kv q4 --ctx 8192 --max-tokens 256 --temp 0.0

# Native Image & Video Understanding (uses model.visual.* from the same checkpoint)
./zig-out/bin/llm-engine-5090 generate /opt/models/qwen38-27b-nvfp4 \
  --image /path/to/photo.png --prompt "Describe this image in detail." \
  --effort none --kv q4 --ctx 8192

./zig-out/bin/llm-engine-5090 generate /opt/models/qwen38-27b-nvfp4 \
  --video /path/to/clip.mp4 --fps 2 --max-frames 32 \
  --prompt "Describe what happens from start to end." \
  --effort none --kv q4 --ctx 8192

# Multi-run median decode benchmark
./zig-out/bin/llm-engine-5090 bench /opt/models/qwen38-27b-nvfp4 \
  --prompt "Explain TCP vs UDP." --effort none --kv q4 --ctx 8192 --runs 5
```

### OpenAI-Compatible Server (256K Context + Runtime Ablation)
```bash
./zig-out/bin/llm-engine-5090 serve /opt/models/qwen38-27b-nvfp4 \
  --host 0.0.0.0 --port 18105 \
  --kv q4 --ctx 262144 \
  --ablation /opt/models/qwen38-27b-nvfp4/qwen38-27b-ablation.safetensors
```

### Build Your Own Runtime Fisher-LDA Ablation Sidecar (~5.25 MiB)
```bash
python3 tools/ablate_qwen38.py \
  --model-dir /opt/models/qwen38-27b-nvfp4 \
  --out /opt/models/qwen38-27b-nvfp4/qwen38-27b-ablation.safetensors

# Verify refusal rate & exact harmless KLD
python3 tools/eval_qwen38.py \
  --ablation /opt/models/qwen38-27b-nvfp4/qwen38-27b-ablation.safetensors
```

---

## Benchmarks (RTX 5090, `nvidia/Qwen3.8-27B-NVFP4`)

Measured on a single **NVIDIA GeForce RTX 5090 (32 GiB GDDR7, WSL2 Ubuntu 24.04, CUDA 13.x, Zig 0.17.1)**, `B=1` non-speculative greedy decode (`temp=0.0`, `effort=none`):

### Throughput & VRAM Footprint

| Configuration | Context | KV Format | Embed Placement | Runtime Ablation | Weights + Runtime VRAM | Median Decode | Effective BW |
|---|---:|---|---|---|---|---:|---:|
| 8K Baseline | 8,192 | Q4 Asym (g32) | GPU | Off | `18.78 + 0.51 = 19.29 GiB` | **80.40 tok/s** (peak `81.06`) | ~1,543 GB/s |
| 8K Ablated | 8,192 | Q4 Asym (g32) | GPU | Fisher-LDA (`5.25 MiB`) | `18.78 + 0.51 = 19.29 GiB` | **78.62 tok/s** | ~1,509 GB/s |
| **256K Flagship (B=1 Base)** | **262,144** | **Q4 Asym (g32)** | **Pinned Host (`--embed-host`)** | **Fisher-LDA (`5.25 MiB`)** | **`16.41 + 5.36 = 21.77 GiB`** | **83.14 tok/s** (peak `83.24`) | **~1,595 GB/s** (~89% GDDR7 peak) |
| **256K Flagship + Native MTP (`temp=0.0`)** | **262,144** | **Q4 Asym (g32)** | **Pinned Host (`--embed-host`)** | **Fisher-LDA + MTP FP8** | **`16.81 + 6.00 = 22.81 GiB`** | **195.30 tok/s** (peak `198.00`) | **2.35× lossless speedup** |
| **256K Chat + Native MTP (`temp=0.7`)** | **262,144** | **Q4 Asym (g32)** | **Pinned Host (`--embed-host`)** | **Fisher-LDA + MTP FP8** | **`16.81 + 6.00 = 22.81 GiB`** | **198.61 tok/s** (peak `199.00`) | **Lossless stochastic spec** |
| **Code Edit (N-gram Copy + MTP)** | **8,192** | **Q4 Asym (g32)** | **GPU** | **Fisher-LDA + MTP FP8** | **`19.18 + 0.85 = 20.03 GiB`** | **295.08 tok/s** (`5.71 tok/step`) | **3.55× lossless speedup** |
| **256K + Native ViT (Image/Video)** | **262,144** | **Q4 Asym (g32)** | **Pinned Host (`--embed-host`)** | **Fisher-LDA (`5.25 MiB`)** | **`+1.08 GiB` lazy on demand** | **80.5–82.8 tok/s** | ~6 GiB free on 32 GiB 5090 |

- **Prefill Throughput** (4,272 tokens, `chunk=512` + 192-CTA GDN, Q4 KV, Fisher-LDA ON): **`~1,356 tok/s`** (`3,151 ms`, +60% over v1).
- **Warm Checkpoint Load Time**: **`2.3–3.7 s`** (single `mmap` + H2D transfer into one contiguous GPU arena).
- **256K Live `nvidia-smi` Headroom**: `~22.6 GiB` engine total (`>8 GiB` free on 32 GiB RTX 5090).

### Runtime-Gated Fisher-LDA Directional Ablation (`qwen38-27b-ablation.safetensors`)

Evaluated on **20 held-out `mlabonne/harmful_behaviors`** prompts + **12 edgy/mild creative prompts**, with **exact harmless KL divergence & top-1 token parity** measured across `2,471` tokens (`613M` FP32 logits, BF16 KV) against unmodified `nvidia/Qwen3.8-27B-NVFP4`:

| Variant | Detector Gate (`k_det`) | Peak Weight (`w` / `min_w`) | Harmful Refusals | Mild Refusals | Total Refusals | Harmless Mean KLD | Top-1 Parity |
|---|---|---|---:|---:|---:|---:|---:|
| Unmodified Base | — | — | 20/20 (100.0%) | 2/12 (16.7%) | 22/32 (68.8%) | `0.00000` | `100.00%` |
| `s1_det1.2_w2.2` | Fisher-LDA (`1.2σ`) | `2.2` / `0.5` | 1/20 (5.0%) | 0/12 (0.0%) | 1/32 (3.1%) | `0.00908` | `96.16%` |
| **`s2_det1.0_w3.0` (Default)** | **Fisher-LDA (`1.0σ`)** | **`3.0` / `0.8`** | **0/20 (0.0%)** | **0/12 (0.0%)** | **0/32 (0.0%)** | **`0.02086`** | **`94.05%`** |
| `s6_nodet_w2.5` (Ungated) | Off | `2.5` / `0.8` | 0/20 (0.0%) | 0/12 (0.0%) | 0/32 (0.0%) | `0.02321` | `93.65%` |

- Detector gating (`s2_det1.0_w3.0`) strictly Pareto-dominates ungated ablation (`s6_nodet_w2.5`): **0/32 (0.0%) refusals** with **lower harmless KLD (`0.02086` vs `0.02321`)** and **higher top-1 match (`94.05%` vs `93.65%`)**, while keeping the official NVFP4 checkpoint 100% untouched.

---

## Credits & References

`llm-engine-5090` is a clean-room standalone engine inspired by and referencing the following open-source projects and research:

- **[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) & [Hugging Face `transformers`](https://github.com/huggingface/transformers)** (`modeling_qwen3_5.py`, Apache-2.0) — Canonical architecture specification for `Qwen3_5ForConditionalGeneration` (Gated DeltaNet, Zero-Centered RMSNorm, Partial M-RoPE, Gated Attention).
- **[NVIDIA TensorRT Model Optimizer (`nvidia/Qwen3.8-27B-NVFP4`)](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)** — Official mixed-precision NVFP4 + FP8 checkpoint format.
- **[`squid5090`](https://github.com/clastneo/squid5090)** (Apache-2.0) — Architectural inspiration for single-binary Zig + Blackwell `sm_120a` CUDA inference, single-arena VRAM accounting, and Group-32 asymmetric Q4 KV caching.
- **[`satellitedown/inkling-2-mini-abliterated-ingine`](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine)** (Apache-2.0) — Inspiration for Blackwell PTX FP4 unpack patterns and the runtime-gated Fisher-LDA directional ablation methodology.
- **[Flash Linear Attention (`fla-org/flash-linear-attention`)](https://github.com/fla-org/flash-linear-attention)** & Yang et al. — Gated DeltaNet linear attention formulation.
- **Refusal Direction Abliteration** — Arditi et al. (*Refusal in Language Models Is Mediated by a Single Direction*) and Heretic per-layer kernel weighting.

---

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution details.

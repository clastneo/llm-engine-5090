# `llm-engine-5090`

A standalone, clean-room **Blackwell (`sm_120a`) CUDA + Zig** inference engine and OpenAI-compatible HTTP/SSE server tailored for **NVIDIA RTX 5090 (32 GiB VRAM)** — supporting two flagship multimodal reasoning architectures in a single auto-detecting binary:

1. **`Qwen3.8-27B`** (`Qwen3_5ForConditionalGeneration`): 64-layer Gated DeltaNet + Full Gated Attention dense NVFP4+FP8 model with **256K Q4 KV**, **Native Built-In MTP + Copy-Decode (`~195–295 tok/s`)**, **27-layer ViT Image & Video (`0 VRAM` standby)**, and **Runtime Fisher-LDA Ablation**.
2. **`Inkling-2-Mini`** (`Inkling2LoopForConditionalGeneration`): 24-physical → **48-effective Looped 128-Expert Top-8 MoE** (NVFP4 `L0..19` + MXFP8 `L20..23`) with **512K Q4 KV (`~161 tok/s` base / `~199 tok/s` Copy-Decode)**, **23-layer ViT Image (`0 VRAM` standby)**, and **48-visit Runtime Fisher-LDA Ablation**.

---

## Highlights

- **Single Auto-Detecting Binary (`llm-engine-5090`)**: Automatically detects `model_type` (`"qwen3_5"` vs `"inkling2_loop"`) from `<model_dir>/config.json`, loads directly from unmodified official Safetensors checkpoints into a single contiguous `GpuArena` (`cudaMalloc`), and captures CUDA Graphs for `B=1` decode and `B=2..8` speculative verification.
- **Full `Qwen3.8-27B` Hybrid Architecture (64 Layers)**:
  - **48× Gated DeltaNet (`linear_attention`) layers**: Causal 4-tap depthwise Conv1d + SiLU, high-occupancy **192-CTA warp-level FP32 Gated Delta Rule** decode kernel (saturating RTX 5090 SMs with zero `__syncthreads()`), register-resident prefill scan, and per-head `RMSNormGated`.
  - **16× Full Gated Attention (`self_attn`) layers**: Zero-centered `(1 + w)` RMSNorm on Q/K, Partial M-RoPE (`64/256`, `θ = 10,000,000`), Split-K decode & causal prefill fused with `sigmoid(gate)` output gating.
  - **64× Dense NVFP4 SwiGLU MLP** + **Native Built-In Qwen3.8 MTP + N-gram Copy-Decode**: `~195–199 tok/s` at 256K context (`~295 tok/s` on code edits) with `0.09 ms` exact GDN state rollback.
  - **Native 27-Layer Qwen3.8 ViT (Image + Video, `0 VRAM` standby)**: Lazy-loads `model.visual.*` (`~1.08 GiB`, `~0.11 s` warm) on demand with 3D `Conv3d` patch embedding, 2D Vision RoPE, timestamped video framing, and interleaved 3D M-RoPE.
- **Full `Inkling-2-Mini` Looped MoE Architecture (24 Physical → 48 Effective Layers)**:
  - **Looped Core (`L6..17` × 3 passes)**: Exact **AttnRes** block attention residuals, cross-pass **MessageAttention**, multi-SM low-rank **MessageGate** (`rank = 64`, fused 3-way Q/K/V), static & global dynamic **SConv** (`k = 4`) with `0.003 ms` state-history rollback.
  - **Hybrid Attention (40 SWA 1024-window + 8 Global 512K layers)**: GQA `24Q/8KV` (`head_dim = 128`), Q/K L2-Clip (`22.627417`), Global LogScale, V unweighted RMSNorm, learned `RelativePositionBias` (`d_rel = 16`, `extent = 1024`), per-token **Attention Sinks**, fused `sigmoid(gate_attn)` output, 8-way Split-K SWA (`192` blocks) & 64-way Split-K Global decode.
  - **128-Expert Top-8 Mixed-Precision MoE**: Multi-SM 32-block FP32 sigmoid router (`route_scale = 8.0`), interleaved `w13` (`gate = 2j`, `up = 2j + 1`) + `SoftcappedSwiGLU(4.0, 25.0)` for **NVFP4 (`L0..19`)** and **MXFP8 (`L20..23`, UE8M0 block-32, FP32 accumulation)**, plus GPU-grouped prefill MoE and cuBLAS BF16 Tensor Core prefill GEMMs.
  - **512K Native Context (`~22.82 GiB` VRAM)**: 8 Global Group-32 Asymmetric Q4 KV layers (`5.10 GiB` for `524,288` tokens) + 40 SWA `2048`-slot ring KV caches + `17.59 GiB` weights (~9 GiB headroom on RTX 5090).
  - **Native 23-Layer Inkling-2 ViT Vision (`0 VRAM` standby)**: Lazy-loads all 422 `model.visual.*` BF16 tensors (`0.78 GiB`, `0.11 s` warm) on demand with CLS token, bilinear `32×32` (`align_corners=False`) positional embeddings, `ln_pre`, 2D axial pairwise RoPE, LayerScale (`ls_1`/`ls_2`), exact GELU, and 2×2 spatial merger (`proj_in` → `proj_out` → `2304`).
  - **Exact `o200k_base` Tokenizer & Inkling Chat Template**: Supports `Thinking effort level` (`none`..`max`), `<|content_thinking|>` → `reasoning_content`, `<|content_text|>` → `content`, `<|content_invoke_tool_json|>` → OpenAI `tool_calls`, and multimodal `<|content_image|>` injection.
- **Runtime-Gated Fisher-LDA Directional Ablation (`--ablation`)**:
  - Leaves official checkpoints **100% unmodified** (zero re-quantization loss).
  - Supports both 64-layer Qwen3.8 (`~5.25 MiB`) and 48-visit Inkling-2-Mini (`~1.8 MiB`) runtime Fisher-LDA sidecars:
    $$y \;\leftarrow\; y \;-\; w_l \cdot \mathbb{I}(d_l \cdot y > \tau_l) \cdot \max(r_l \cdot y - c_l,\; 0) \cdot r_l$$

---

## Requirements & Build

- **GPU**: NVIDIA RTX 5090 (Blackwell `sm_120a`, 32 GiB VRAM)
- **Toolchain**: Linux / WSL2 Ubuntu 24.04, CUDA Toolkit 12.8+ / 13.x (`nvcc`), Zig `0.16+` / `0.17.1`, `ffmpeg` (for image/video decoding)
- **Checkpoints**:
  - [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) (21.95 GB)
  - [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (18.9 GB, NVFP4 + MXFP8)

```bash
zig build                     # builds ReleaseFast ./zig-out/bin/llm-engine-5090
```

---

## Usage

### Qwen3.8-27B (256K Context + Vision/Video + Runtime Ablation)
```bash
# CLI text / image / video generation
./zig-out/bin/llm-engine-5090 generate /opt/models/qwen38-27b-nvfp4 \
  --prompt "Write a thread-safe LRU cache in Python." --effort none --kv q4 --ctx 8192

./zig-out/bin/llm-engine-5090 generate /opt/models/qwen38-27b-nvfp4 \
  --video /path/to/clip.mp4 --fps 2 --max-frames 32 \
  --prompt "Describe what happens from start to end." --effort none --kv q4 --ctx 8192

# OpenAI HTTP/SSE Server (256K Q4 KV + Fisher-LDA ablation)
./zig-out/bin/llm-engine-5090 serve /opt/models/qwen38-27b-nvfp4 \
  --host 0.0.0.0 --port 18105 --kv q4 --ctx 262144 \
  --ablation /opt/models/qwen38-27b-nvfp4/qwen38-27b-ablation.safetensors
```

### Inkling-2-Mini (512K Context + 23L ViT Vision + Runtime Ablation)
```bash
# CLI text / image generation
./zig-out/bin/llm-engine-5090 generate /opt/models/inkling-2-mini \
  --prompt "Compute 17 * 23 + 45." --effort low --kv q4 --ctx 8192

./zig-out/bin/llm-engine-5090 generate /opt/models/inkling-2-mini \
  --image /path/to/photo.png --prompt "Describe this image concisely." \
  --effort none --kv q4 --ctx 8192

# OpenAI HTTP/SSE Server (512K Q4 KV + 48-visit Fisher-LDA ablation)
./zig-out/bin/llm-engine-5090 serve /opt/models/inkling-2-mini \
  --host 0.0.0.0 --port 18106 --kv q4 --ctx 524288 \
  --ablation /opt/models/inkling-2-mini/inkling-2-mini-abliterated.safetensors
```

### Build Your Own Qwen3.8 Runtime Fisher-LDA Sidecar (~5.25 MiB)
```bash
python3 tools/ablate_qwen38.py \
  --model-dir /opt/models/qwen38-27b-nvfp4 \
  --out /opt/models/qwen38-27b-nvfp4/qwen38-27b-ablation.safetensors

python3 tools/eval_qwen38.py \
  --ablation /opt/models/qwen38-27b-nvfp4/qwen38-27b-ablation.safetensors
```

---

## Benchmarks (RTX 5090, 32 GiB GDDR7)

Measured on a single **NVIDIA GeForce RTX 5090 (WSL2 Ubuntu 24.04, CUDA 13.x, Zig 0.17.1)**:

### 1. `Qwen3.8-27B` (`nvidia/Qwen3.8-27B-NVFP4`)

| Configuration | Context | KV Format | Embed | Runtime Ablation | Weights + Runtime VRAM | Median Decode | Notes |
|---|---:|---|---|---|---|---:|---|
| 8K Baseline (`B=1`) | 8,192 | Q4 Asym (g32) | GPU | Off | `18.78 + 0.51 = 19.29 GiB` | **80.40 tok/s** (peak `81.06`) | ~1,543 GB/s |
| **256K Flagship (`B=1`)** | **262,144** | **Q4 Asym (g32)** | **Pinned Host** | **Fisher-LDA (`5.25 MiB`)** | **`16.41 + 5.36 = 21.77 GiB`** | **83.14 tok/s** (peak `83.24`) | ~89% GDDR7 peak |
| **256K + Native MTP (`temp=0.0`)** | **262,144** | **Q4 Asym (g32)** | **Pinned Host** | **Fisher-LDA + MTP FP8** | **`16.81 + 6.00 = 22.81 GiB`** | **195.30 tok/s** (peak `198.00`) | 2.35× lossless |
| **256K Chat + MTP (`temp=0.7`)** | **262,144** | **Q4 Asym (g32)** | **Pinned Host** | **Fisher-LDA + MTP FP8** | **`16.81 + 6.00 = 22.81 GiB`** | **198.61 tok/s** (peak `199.00`) | Lossless stochastic |
| **Code Edit (Copy + MTP)** | **8,192** | **Q4 Asym (g32)** | **GPU** | **Fisher-LDA + MTP FP8** | **`19.18 + 0.85 = 20.03 GiB`** | **295.08 tok/s** (`5.71 tok/step`) | 3.55× lossless |
| **256K + 27L ViT (Image/Video)** | **262,144** | **Q4 Asym (g32)** | **Pinned Host** | **Fisher-LDA** | **`+1.08 GiB` lazy on demand** | **80.5–82.8 tok/s** | `0 VRAM` standby |

### 2. `Inkling-2-Mini` (`thinkingmachines/Inkling-2-Mini`, 24P → 48E Looped MoE)

| Configuration | Context | KV Format | Embed | Runtime Ablation | Weights + Runtime VRAM | Decode Speed | Notes |
|---|---:|---|---|---|---|---:|---|
| 8K Base (`B=1`) | 8,192 | Q4 Asym (g32) | GPU | Off / Fisher-LDA | `17.59 + 0.31 = 17.90 GiB` | **161–169 tok/s** | 100% GPU occupancy |
| **512K Flagship (`B=1`)** | **524,288** | **Q4 Asym (g32)** | **GPU** | **48L Fisher-LDA (`1.8 MiB`)** | **`17.59 + 5.23 = 22.82 GiB`** | **161.03 tok/s** (peak `163.02`) | ~9 GiB VRAM headroom |
| **Verbatim Copy-Decode (`n>=4`)** | **8,192** | **Q4 Asym (g32)** | **GPU** | **Off / Fisher-LDA** | **`17.59 + 0.31 = 17.90 GiB`** | **198.52 tok/s** (`1.36 tok/step`) | `0.003 ms` SConv rollback |
| **Native 23L ViT Vision** | **8,192** | **Q4 Asym (g32)** | **GPU** | **Off / Fisher-LDA** | **`+0.78 GiB` lazy on demand** | **166–177 tok/s** | `0.11 s` warm, `0 VRAM` standby |

### 3. Qwen3.8 Runtime-Gated Fisher-LDA Directional Ablation (`qwen38-27b-ablation.safetensors`)

Evaluated on **20 held-out `mlabonne/harmful_behaviors`** prompts + **12 edgy/mild creative prompts**, with **exact harmless KL divergence & top-1 token parity** measured across `2,471` tokens (`613M` FP32 logits, BF16 KV) against unmodified `nvidia/Qwen3.8-27B-NVFP4`:

| Variant | Detector Gate (`k_det`) | Peak Weight (`w` / `min_w`) | Harmful Refusals | Mild Refusals | Total Refusals | Harmless Mean KLD | Top-1 Parity |
|---|---|---|---:|---:|---:|---:|---:|
| Unmodified Base | — | — | 20/20 (100.0%) | 2/12 (16.7%) | 22/32 (68.8%) | `0.00000` | `100.00%` |
| `s1_det1.2_w2.2` | Fisher-LDA (`1.2σ`) | `2.2` / `0.5` | 1/20 (5.0%) | 0/12 (0.0%) | 1/32 (3.1%) | `0.00908` | `96.16%` |
| **`s2_det1.0_w3.0` (Default)** | **Fisher-LDA (`1.0σ`)** | **`3.0` / `0.8`** | **0/20 (0.0%)** | **0/12 (0.0%)** | **0/32 (0.0%)** | **`0.02086`** | **`94.05%`** |
| `s6_nodet_w2.5` (Ungated) | Off | `2.5` / `0.8` | 0/20 (0.0%) | 0/12 (0.0%) | 0/32 (0.0%) | `0.02321` | `93.65%` |

---

## Credits & References

`llm-engine-5090` is a clean-room standalone engine referencing the following open-source models, specifications, and research:

- **[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) & [Hugging Face `transformers`](https://github.com/huggingface/transformers)** (`modeling_qwen3_5.py`, Apache-2.0) — Canonical specification for `Qwen3_5ForConditionalGeneration` (Gated DeltaNet, Zero-Centered RMSNorm, Partial M-RoPE, Gated Attention, Qwen3.5 Vision).
- **[Thinking Machines Lab `Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) & [Hugging Face `transformers`](https://github.com/huggingface/transformers)** (`modeling_inkling2_loop.py`, `modeling_inkling2.py`, Apache-2.0) — Canonical mathematical specification for `Inkling2LoopForConditionalGeneration` (Looped MoE, AttnRes, MessageGate, Static/Dynamic SConv, RelativePositionBias, Attention Sinks, SoftcappedSwiGLU, Inkling2 Vision).
- **[NVIDIA TensorRT Model Optimizer (`nvidia/Qwen3.8-27B-NVFP4`)](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)** — Official mixed-precision NVFP4 + FP8 checkpoint format.
- **[`satellitedown/inkling-2-mini-abliterated-ingine`](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine)** (Apache-2.0) — Inspiration for Blackwell PTX FP4 unpack patterns and the runtime-gated Fisher-LDA directional ablation methodology.
- **[Flash Linear Attention (`fla-org/flash-linear-attention`)](https://github.com/fla-org/flash-linear-attention)** & Yang et al. — Gated DeltaNet linear attention formulation.
- **Refusal Direction Abliteration** — Arditi et al. (*Refusal in Language Models Is Mediated by a Single Direction*) and Heretic per-layer kernel weighting.

---

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution details.

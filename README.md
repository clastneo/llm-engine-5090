# `llm-engine-5090`

A standalone, clean-room **Blackwell (`sm_120a`) CUDA + Zig** inference engine, multi-model internal router, and Windows desktop control center tailored for **NVIDIA RTX 5090 (32 GiB VRAM)** — supporting **three flagship reasoning architectures (4 model routes)** in a single auto-detecting binary:

1. **`Raon-1-Mini NVFP4` & `MXFP8`** (`Raon1MiniForCausalLM`, KRAFTON): 25-layer 4-stream `Raon_mHC` + 18L Raon Delta Attention + 7L NoPE Gated Absorbed MLA + 128-Expert Top-6 MoE. Official **NVFP4 (`256K` full native context, `20.5 GiB` VRAM / `11.4 GiB` free)** with **Adaptive 1-Graph Fused 5-Layer Blackwell DFlash2** hits **`320.7 tok/s` Natural**, **`584.2 tok/s` HTTP Code (Wave 15, +11.3% vs Wave 12)**, and **`38.8 ms`** 6K Turn-2 Prefix Cache recall (`5,896` cached).
2. **`Inkling-2-Mini`** (`Inkling2LoopForConditionalGeneration`, Thinking Machines): 24-physical → **48-effective Looped 128-Expert Top-8 MoE** (NVFP4 `L0..19` + MXFP8 TC `L20..23`) with **512K Hybrid SWA-BF16 / Global-Q4 KV**, **DSpark 3L NVFP4 Drafter + Exact Leviathan/Chen Rejection Sampling + SuffixDecoding (`462.0 tok/s` Code / `~310 tok/s` Natural)**, **cublasLt FP8 Prefill (`1,493 ms` 4K equiv, Wave 13)**, **12-Slot Swarm Host-RAM Prefix Cache (`160.6 ms` Turn-2)**, **23-layer ViT Vision (`0 VRAM` standby)**, and **48-visit Runtime Fisher-LDA Ablation**.
3. **`Qwen3.8-27B`** (`Qwen3_5ForConditionalGeneration`, NVIDIA/Qwen): 64-layer hybrid 48L Gated DeltaNet + 16L Full Gated Attention dense NVFP4+FP8 model with **256K Q4/FP8/BF16 KV**, **5L Blackwell DFlash2 (GPU `d_mask_embed`) + cuBLAS TC Commit + Native MTP (`391.8 tok/s` Code / `173.1 tok/s` Natural HTTP, Wave 16)**, **CUDA 13.3 cublasLt FP4 Prefill (`1,031 ms` 4K equiv, Wave 13, `2.02×` vs Wave 12) + 384-CTA 2-Sync GDN**, **8-Slot Host-RAM LRU Prefix Cache (interleaved Turn-2 `242.0 ms` / `4,040` cached, Wave 16)**, **27-layer ViT Image & Video (`0 VRAM` standby)**, and **Runtime Fisher-LDA Ablation**.

> Full Wave 1–18 benchmark tables, ablation metrics, and kernel-by-kernel optimization logs live in **[BENCHMARKS.md](BENCHMARKS.md)**.

---

## Highlights

- **Single Auto-Detecting Binary (`llm-engine-5090`)**: Automatically detects `qwen3_5`, `inkling2_loop`, and `raon1_mini` (both MXFP8 and ModelOpt NVFP4 via `model.safetensors.index.json`, up to 64 shards), allocates into a single contiguous `GpuArena` (`cudaMalloc`), and captures CUDA Graphs for `B=1` decode, `B=2..8` speculative verify, and 1-Graph Fused DFlash2/DSpark steps.
- **Built-In 2-Plane Multi-Model Router + Dynamic `@<quant>-<ctx>` Profiles + Web UI (`/ui`)**:
  - **Non-Blocking Control Plane (`<1ms` under 100% GPU load)**: `/ui`, `/health`, `/v1/models`, `/v1/router/status`, `/v1/router/metrics`.
  - **Dynamic Per-Request Quantization & Context Profiles**: Request `<model>@<opt>-...` (e.g., `inkling-2-mini@exact-fp8-128k`, `qwen3.8-27b@bf16-64k`, `raon-1-mini-nvfp4@bf16-256k`) to switch KV quantization (`q4`/`fp8`/`bf16`), dense mode (`exact`/`fp8w`), and context length (`64k`..`512k`) on demand without extra slot overhead.
  - **Exclusive Max-Speed Hot-Swap OR Dual-Model Co-Residency (`--co-resident`)**: Run full-speed exclusive hot-swap or keep `Inkling-2-Mini` + `Qwen3.8-27B` resident simultaneously via async PCIe double-buffered layer offload (`--offload-layers`).
  - **Swarm-Ready Scheduling & Zero RAM Bloat**: Model-affinity scheduling with anti-starvation aging, disconnected-client pruning, pre-flight VRAM guard, idle auto-unload, and `POSIX_FADV_DONTNEED` page-cache reclamation.
- **Unified 5-Layer Blackwell DFlash2 Speculative Engine (`cuda/kernels_dflash2.cu`, `src/dflash2.zig`)**:
  - Shared clean-room FP8 block-diffusion drafter (`0.61 GiB` VRAM) powering both `Qwen3.8-27B` and `Raon-1-Mini NVFP4`: Fused FP8 Gate/Up SwiGLU TC, Fused FP8 QKV TC, 0-VRAM mapped host codebooks for the bilinear rank-256 `CandidateSelector` (`<25 µs`), cuBLAS TC prefill commit, CUDA-graphed commit, and Adaptive 1-Graph Fused Draft+Verify (`B=8`) with automatic `B=1` cooldown on low-acceptance prose. **GPU-resident `d_mask_embed` (Wave 16, `10 KB`)** serves the 7 mask-token noise rows from L2/VRAM — zero repeated PCIe host-pinned `mask_token_id` reads per draft step (works with GPU or host-pinned embeds).
- **Native Windows 11 Desktop Control Center (`deploy/windows/LLMEngine5090.cs`)**:
  - Self-contained `LLMEngine5090.exe` + `LLMEngine5090-Setup.exe` with Per-Monitor V2 High-DPI rendering, Windows 11 dark title bar, ClearType typography, live VRAM bar, 4-model quick switch, system tray, and OpenCode/T3 Code preset ([deploy/opencode-clastneo.jsonc](deploy/opencode-clastneo.jsonc)).
- **Runtime-Gated Fisher-LDA Directional Ablation (`--ablation`)**:
  - Leaves official checkpoints **100% unmodified** (zero re-quantization loss), supporting 64L Qwen3.8 (`~5.25 MiB`, `0/32` refusals at `0.021` harmless KLD) and 48-visit Inkling-2-Mini (`~1.8 MiB`) sidecars:
    $$y \;\leftarrow\; y \;-\; w_l \cdot \mathbb{I}(d_l \cdot y > \tau_l) \cdot \max(r_l \cdot y - c_l,\; 0) \cdot r_l$$

---

## Requirements & Build

- **GPU**: NVIDIA RTX 5090 (Blackwell `sm_120a`, 32 GiB VRAM)
- **Toolchain**: Linux / WSL2 Ubuntu 24.04, CUDA Toolkit 12.8+ / 13.3 (`nvcc`), Zig `0.16+` / `0.17.1`, `ffmpeg` (optional, for image/video decoding)
- **Supported Checkpoints**:
  - [`KRAFTON/Raon-1-mini-nvfp4`](https://huggingface.co/KRAFTON/Raon-1-mini-nvfp4) (17.54 GB, NVFP4 + MXFP8 `lm_head`) + [`KRAFTON/Raon-1-mini-dflash2`](https://huggingface.co/KRAFTON/Raon-1-mini-dflash2)
  - [`KRAFTON/Raon-1-mini`](https://huggingface.co/KRAFTON/Raon-1-mini) (28.8 GB, MXFP8)
  - [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (18.9 GB, NVFP4 + MXFP8 + DSpark)
  - [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) (21.95 GB, NVFP4 + FP8) + DFlash2

```bash
# Build Blackwell sm_120a ReleaseFast binary
zig build -Doptimize=ReleaseFast

# (Optional, Windows) Build native High-DPI tray/control app + installer
powershell -File deploy/windows/build-installer.ps1 -InstallNow -AutoStart -Launch
```

---

## Usage

### 1. Built-In Multi-Model Router + Web UI (`/ui`)
Auto-discovers all installed models under `/opt/models/` (`inkling-2-mini`, `qwen3.8-27b`, `raon-1-mini`, `raon-1-mini-nvfp4`) and serves a single OpenAI-compatible endpoint:

```bash
./zig-out/bin/llm-engine-5090 router \
  --host 0.0.0.0 --port 8765 --idle-unload 1800 --preload inkling-2-mini
```

- **OpenAI API**: `http://127.0.0.1:8765/v1`
- **Web Control Center**: `http://127.0.0.1:8765/ui`
- **Dynamic Profile Examples**:
  - `inkling-2-mini@fp8w-q4-512k` / `inkling-2-mini@fp8w-fp8-256k` / `inkling-2-mini@exact-fp8-128k`
  - `qwen3.8-27b@q4-256k` / `qwen3.8-27b@fp8-128k` / `qwen3.8-27b@bf16-64k`
  - `raon-1-mini-nvfp4@fp8-256k` / `raon-1-mini-nvfp4@bf16-256k` / `raon-1-mini-nvfp4@bf16-128k`
  - `raon-1-mini@fp8-128k`
- **OpenCode / T3 Code Preset**: Ready-to-use `clastneo` provider config in [deploy/opencode-clastneo.jsonc](deploy/opencode-clastneo.jsonc).

### 2. Standalone CLI Generation & Benchmarking
```bash
# Raon-1-Mini NVFP4 (256K full native ctx + Adaptive 1-Graph Fused 5L DFlash2)
./zig-out/bin/llm-engine-5090 bench /opt/models/raon-1-mini-nvfp4 \
  --ctx 262144 --kv fp8 --max-tokens 128 --temp 0 \
  --prompt "Write a clean Python function to check if a number is prime."

# Inkling-2-Mini (512K Q4 KV + FP8 TC + DSpark + 23L ViT Vision)
./zig-out/bin/llm-engine-5090 generate /opt/models/inkling-2-mini \
  --mode fp8 --kv q4 --ctx 8192 --effort high --image /path/to/photo.png \
  --prompt "Describe this image concisely."

# Qwen3.8-27B (256K Q4 KV + 27L ViT Video + Runtime Fisher-LDA Ablation)
./zig-out/bin/llm-engine-5090 generate /opt/models/qwen38-27b-nvfp4 \
  --video /path/to/clip.mp4 --fps 2 --max-frames 32 --kv q4 --ctx 8192 --effort medium \
  --prompt "Describe what happens from start to end."
```

---

## Snapshot Benchmarks (RTX 5090, 32 GiB GDDR7)

| Model Route | Ctx / KV | Live VRAM | Natural (`T=0`) | Code (`T=0`) | Stoch (`T=0.7`) | Prefill | Turn-2 Cache |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`raon-1-mini-nvfp4`** *(NVFP4 + 5L DFlash2)* | **256K** `FP8` | `20.5 GiB` (**11.4G free**, W15) | **320.7 t/s** | **584.2 t/s** *(W15, +11.3%)* | **319.8 t/s** *(W15)* | `1,638 ms` *(5.9K · W13)* | **`38.8 ms`** *(5,896 cached · W15)* |
| **`inkling-2-mini`** *(NVFP4+MXFP8 + DSpark)* | **512K** `Q4`/`BF16` | `23.4 GiB` (`8.4G free`) | **~310 t/s** | **462.0 t/s** *(443.1 E2E)* | **~295 t/s** | `1,493 ms` *(4K equiv · W13)* | **`160.6 ms`** |
| **`qwen3.8-27b`** *(NVFP4 + 5L DFlash2 + `d_mask_embed`)* | **256K** `Q4` | `21.9 GiB` (`9.9G free`) | **173.1 t/s** *(W16)* | **391.8 t/s** *(W16)* | **~198 t/s** | `1,031 ms` *(4K equiv · W13)* | **`242.0–290.2 ms`** *(8-slot LRU · W16)* |
| **`raon-1-mini`** *(MXFP8 Reference)* | **128K** `FP8` | `30.5 GiB` (`1.3G free`) | `188.0 t/s` | `245.0 t/s` | `167.0 t/s` | `~2,100 ms` | 8-slot Host |

See **[BENCHMARKS.md](BENCHMARKS.md)** for full A/B progressions across Waves 1–18, ablation KLD tables, and the Wave 13–18 verification results.

---

## Credits & References

- **[KRAFTON `Raon-1-mini` / `Raon-1-mini-nvfp4` / `Raon-1-mini-dflash2`](https://huggingface.co/KRAFTON/Raon-1-mini-nvfp4)** — 4-stream `Raon_mHC`, Raon Delta Attention, NoPE Gated Absorbed MLA, reasoning effort steering, and 5L DFlash2 drafter.
- **[Thinking Machines Lab `Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** — 24P→48E Looped MoE, AttnRes, MessageGate, SConv, DSpark, and Inkling2 ViT specification.
- **[Qwen `Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) & [NVIDIA `Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)** — Gated DeltaNet, Partial M-RoPE, Gated Attention, Qwen3.5 ViT, and ModelOpt NVFP4 format.
- **[z-lab / vLLM `DFlash2`](https://github.com/vllm-project/speculators)** — Block-diffusion drafter & bilinear CandidateSelector formulation.
- **[Flash Linear Attention](https://github.com/fla-org/flash-linear-attention)**, **SuffixDecoding (NeurIPS 2025)**, and **Fisher-LDA Directional Ablation** (Arditi et al.).

---

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution details.

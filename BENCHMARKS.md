# `llm-engine-5090` — RTX 5090 Benchmarks & Optimization Log (Wave 1–18)

> **Testbed**: Single **NVIDIA GeForce RTX 5090 (32 GiB GDDR7, `1,792 GB/s`, Blackwell `sm_120a`)** · WSL2 Ubuntu 24.04 · CUDA `13.3` · Driver `621.24` · Zig `0.17.1` (`-Doptimize=ReleaseFast`) · Live 2-Plane Router (`http://127.0.0.1:8765/v1`).

---

## 1. Current Production Benchmark Matrix (Wave 13–18 · Latest `57e7e72` + `dc1f9cf`)

### 1.1 Summary Across All 4 Model Routes

| Model Route | Arch / Quant | Max Ctx | VRAM Used (Free) | Default Effort | Natural (`T=0`) | Code (`T=0`) | Stoch (`T=0.7`) | Prefill (4K–6.2K) | Turn-2 Prefix Hit | Needle Recall |
| :--- | :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`raon-1-mini-nvfp4`** *(Flagship Fast)* | 25L 128E Top-6 MoE · **NVFP4 + 5L DFlash2** | **256K** (`FP8`/`BF16` KV) | `20.5 / 31.8 GiB` (**`11.4 GiB` free**, W15) | `high` (`α=0.05`) | **320.7 t/s** *(309.3 E2E, W12)* | **584.2 t/s** *(W15 · +11.3% vs W12 `524.8`)* | **319.8 t/s** *(W15 · Think · +11.6% vs W12 `286.7`)* | `1,638 ms` *(5,897 tok · `3,601 tok/s`, W13)* | **`38.8 ms`** *(5,896 cached, W15)* | **2/2** (`9073`/`9098`) |
| **`inkling-2-mini`** *(Flagship Coding/Vision)* | 24P→48E Looped 128E Top-8 MoE · **NVFP4 + MXFP8 + FP8 TC + DSpark** | **512K** (`Q4` Glob / `BF16` SWA) | `23.4 / 31.8 GiB` (`8.4 GiB` free) | `high` (`0.9`) | **~310 t/s** *(DSpark + Lookup)* | **462.0 t/s** *(443.1 E2E)* | **~295 t/s** *(Exact Rejection)* | `1,493 ms` *(4K equiv · W13 cublasLt FP8, ~1.4× faster)* | **`160.6 ms`** *(12-slot Swarm)* | **2/2** |
| **`qwen3.8-27b`** *(Dense Multimodal/Video)* | 64L (48 GDN + 16 Full Attn) · **NVFP4 + FP8 + 5L DFlash2** *(+ GPU `d_mask_embed`, W16)* | **256K** (`Q4`/`FP8`/`BF16` KV) | `21.9 / 31.8 GiB` (`9.9 GiB` free) | `medium` | **173.1 t/s** *(HTTP DF2, W16 · +11.7%)* | **391.8 t/s** *(HTTP DF2, W16 · +19.5%)* | **~198 t/s** | `1,031 ms` *(4K equiv · W13 cublasLt FP4, **2.02×** vs W12)* | **`242.0–290.2 ms`** *(8-slot LRU interleaved, W16)* | **2/2** |
| **`raon-1-mini`** *(Reference MXFP8)* | 25L 128E Top-6 MoE · **MXFP8** (Host Embed) | **128K** (`FP8` KV) | `30.5 / 31.8 GiB` (`1.3 GiB` free) | `medium` (`α=0.10`) | `188.0 t/s` | `245.0 t/s` | `167.0 t/s` | `~2,100 ms` | 8-slot Host Cache | **2/2** |

---

### 1.2 `Raon-1-Mini`: MXFP8 (`128K`) vs Official NVFP4 + 1-Graph Fused 5L DFlash2 (`256K`)

| Workload / Metric | MXFP8 (`raon-1-mini`) | NVFP4 B=1 (DFlash2 OFF) | **NVFP4 + Adaptive 1-Graph Fused DFlash2** | Improvement vs MXFP8 |
| :--- | ---: | ---: | ---: | :---: |
| **CLI Python Code (`T=0`, 128 tok)** | `~188 t/s` | `291.6 t/s` | **`659.1 t/s` median (`680.5` peak, `5.52 tok/step`)** | **+251% (3.5×)** |
| **HTTP Code Refactor (`T=0`, 320 tok)** | `245.0 t/s` | `~292 t/s` | **`524.8 t/s` decode (`486.9 t/s` E2E)** | **+114% (2.1×)** |
| **HTTP Natural English (`T=0`, 256 tok)** | `188.0 t/s` | `312.7 t/s` | **`320.7 t/s` decode (`309.3 t/s` E2E)** | **+71%** |
| **HTTP Korean (`T=0`, 226 tok)** | `~165 t/s` | `~245 t/s` | **`268.2 t/s` decode (`250.1 t/s` E2E)** | **+63%** |
| **HTTP Stochastic (`T=0.7`, 181 tok)** | `167.0 t/s` | `~260 t/s` | **`286.7 t/s` decode (`268.4 t/s` E2E)** | **+72%** |
| **6.2K Prefill + Needle 1 (`9073`)** | — | — | **`1,732.8 ms`** (`pt=6194`, exact `'9073'`) | Native 256K unlocked |
| **Turn-2 Prefix Cache + Needle 2 (`9098`)** | — | — | **`117.4 ms`** (`6193/6228` cached, exact `'9098'`) | **14.8× faster Turn-2** |
| **Total Live VRAM (32 GiB RTX 5090)** | `30.5 GiB` (`1.3 GiB` free, WDDM paging risk) | `16.6 GiB` (Host Embed) | **`20.3 GiB` (`11.5 GiB` free, GPU Embed + 256K + DFlash2)** | **-10.2 GiB VRAM** |

---

### 1.3 `Qwen3.8-27B`: Wave Progression (`B=1` → MTP → 5L DFlash2 → Wave 11 cuBLAS TC + 1-Graph Fusion)

| Stage | Natural (`T=0`) | Code E2E (`T=0`) | 4K Prefill | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Initial `B=1` Baseline (256K Q4 KV) | `83.1 t/s` | `83.1 t/s` | `~3,600 ms` | ~89% GDDR7 peak (`1,543 GB/s`) |
| + Native Graphed MTP + Copy-Decode | `195.3 t/s` | `295.1 t/s` | `~2,750 ms` | 2-launch GDN rollback (`<0.35 ms`) |
| Wave 8/9: 24× Tiled Flash Prefill + 384-CTA 2-Sync GDN + Vectorized Dequant | `~198 t/s` | `286.2 t/s` | `2,172 ms` | `+26%` 4K prefill speedup |
| **Wave 10C/11: 5L Blackwell DFlash2 + cuBLAS TC Commit + Fused FP8 QKV + 1-Graph Fused Step** | **`~155–198 t/s`** | **`328.1 t/s`** | **`2,083 ms`** | **`+41.9 t/s` Code E2E**, `0 VRAM` Host Codebooks |

---

### 1.4 `Inkling-2-Mini`: Wave Progression (`B=1` → FP8 TC + DSpark → Wave 11 MXFP8 TC MoE)

| Stage | Natural (`T=0`) | Code (`T=0`) | Turn-2 Prefix Hit | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Initial `B=1` Exact (512K Q4 KV) | `161.0 t/s` | `198.5 t/s` | — | 48-effective looped MoE |
| Wave 4B/5: FP8 TC Dense/Unembed (`<0.01 KLD`) + DSpark + PDL + L2 MoE | `~271–296 t/s` | `~380 t/s` | `~210 ms` | Exact Leviathan/Chen stochastic verify |
| Wave 7/8/9: 24× Tiled Flash Prefill + TC NVFP4 MoE (`2.06×` 4K prefill) + Delta SWA Cache | `~305 t/s` | `419.6 t/s` | `~170 ms` | 12-slot Swarm Prefix Cache (`6 GiB` Host RAM) |
| **Wave 11: `L20..23` MXFP8 TC MoE + `min_match=8` SuffixDecoding** | **`~310 t/s`** | **`462.0 t/s` (`443.1` E2E)** | **`160.6 ms`** | **`+42.4 t/s` Code speedup** |

---

### 1.5 `Qwen3.8-27B` Runtime-Gated Fisher-LDA Directional Ablation (`qwen38-27b-ablation.safetensors`)

Evaluated on 20 held-out `mlabonne/harmful_behaviors` + 12 mild/edgy prompts, with exact FP32 KL divergence measured across `2,471` tokens (`613M` logits, BF16 KV):

| Variant | Detector Gate (`k_det`) | Peak Weight (`w` / `min_w`) | Harmful Refusals | Mild Refusals | Harmless Mean KLD | Top-1 Parity |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| Unmodified Base | — | — | `20/20 (100%)` | `2/12 (16.7%)` | `0.00000` | `100.00%` |
| `s1_det1.2_w2.2` | Fisher-LDA (`1.2σ`) | `2.2 / 0.5` | `1/20 (5.0%)` | `0/12 (0.0%)` | `0.00908` | `96.16%` |
| **`s2_det1.0_w3.0` (Default)** | **Fisher-LDA (`1.0σ`)** | **`3.0 / 0.8`** | **`0/20 (0.0%)`** | **`0/12 (0.0%)`** | **`0.02086`** | **`94.05%`** |

### 1.6 Wave 13 (M3) — CUDA 13.3 Native `cublasLt` Blackwell FP4/FP8 Prefill GEMM (`c7d9bc1`)

Native `cublasLt` block-scaled prefill GEMMs at **FP4 `1,278 TFLOPS`** + **FP8 `589 TFLOPS`**:

| Model | Prefill Workload | Time | Throughput | Needle Recall |
| :--- | :--- | ---: | ---: | :---: |
| **`Qwen3.8-27B NVFP4`** | `5,192` tok | **`1,306.7 ms`** | **`3,973 tok/s`** | **2/2** (`9073`/`9098`) |
| **`Raon-1-Mini NVFP4`** | `5,897` tok | **`1,637.8 ms`** | **`3,601 tok/s`** | **2/2** |
| **`Inkling-2-Mini FP8`** | `9,100` tok | **`3,318.2 ms`** | **`2,742 tok/s`** | **2/2** |

Qwen3.8 4K-equivalent prefill: **`1,031 ms` vs `2,083 ms` (Wave 12) → `2.02×` faster** · Inkling-2 4K-equivalent: **`1,493 ms` (~1.4× faster)**.

---

### 1.7 Wave 15 (M2-A) — Raon-1 NVFP4 `B=1` Fused Shared+Routed MoE & `B=2..8` Active-Expert Grouped `w2` (`9b21cba`)

| Workload | Wave 15 (M2-A) | Wave 12 | Improvement |
| :--- | ---: | ---: | :---: |
| Code Refactor (`T=0`, HTTP) | **`584.2 tok/s`** | `524.8 tok/s` | **+11.3%** |
| Stochastic (`T=0.7`, Think) | **`319.8 tok/s`** | `286.7 tok/s` | **+11.6%** |
| Pure `B=1` (no DFlash2) | **`295.8 tok/s`** | — | — |

6K Needle (`9073`/`9098`): **2/2 PASS** · Turn-2 Prefix Cache: **`38.8 ms`** (`5,896` cached) · VRAM `20.5 GiB` (`11.4 GiB` free).

*(Note: Draft-only NVFP4 `lm_head` (M2-B) was empirically benchmarked at **−2.6%** — a slight draft-acceptance drop — and was **reverted** to preserve the exact MXFP8 `lm_head` peak.)*

---

### 1.8 Wave 16 (M4-A & M4-B) — Qwen3.8 8-Slot Host-RAM LRU Prefix Cache + GPU `d_mask_embed` (`d29b7b9`)

Interleaved multi-session `Session A ↔ Session B` on `Qwen3.8-27B` (`0` extra VRAM):

| Session | Turn-2 | Cached | Time | Needle |
| :--- | :--- | ---: | ---: | :---: |
| Session A (after Session B) | **PASS** | **`4,040`** | **`242.0 ms`** | **`9098` PASS** |
| Session B (after Session A) | **PASS** | **`5,086`** | **`290.2 ms`** | **`4199` PASS** |

M4-B (`b8f2e62`) additionally adds a **GPU-resident `d_mask_embed` (`10 KB`)** for the DFlash2 draft noise embedding across all DFlash2 models: the 7 mask-token noise rows are read from L2/VRAM instead of repeated PCIe host-pinned `mask_token_id` reads on every draft step (most impactful on `Qwen3.8-27B` with `embed_on_host=true`; `5 KB` Raon-1). Live RTX 5090 HTTP verification on `Qwen3.8-27B`: **Code Refactor `391.8 t/s`** (`+19.5%` vs Wave 12 `328.1 t/s`) and **Natural `173.1 t/s`** (`+11.7%` vs `155 t/s`).

---

### 1.9 Wave 18-3 (M1) — Weight-Keep Fast KV/Ctx Profile Re-Init (`57e7e72`)

Switching `@<quant>-<ctx>` profiles keeps the resident weights alive and re-inits only KV/context buffers:

| Profile Switch | Time | vs Cold Reload | Speedup |
| :--- | ---: | ---: | :---: |
| `Inkling-2-Mini @q4-512k ↔ @fp8-256k` | **`163–238 ms`** | `18.9 s` | **80–116×** |
| `Raon-1-Mini NVFP4 @fp8-256k ↔ @bf16-128k/256k` | **`1,155–1,383 ms`** | `25.4 s` | **18–22×** |

Zero VRAM leak across repeated switches.

---

### 1.10 3-Model Official Chat Template Parity (`57e7e72`, `dc1f9cf`)

Verified across **`Inkling-2-Mini`**, **`Qwen3.8-27B`**, and **`Raon-1-Mini`** — **`3/3` multi-turn recall PASS**:
- Preserved multi-turn `reasoning_content` across all three models.
- Fixed Qwen3.8 XML `tool_calls` re-serialization; per-line `<tools>` + `<IMPORTANT>` blocks; consecutive `tool` response grouping.
- Multimodal parity; Raon-1 `16 MiB` `scratch` buffer fix; official `temperature=1.0` defaults.

### 1.11 Wave 19 (M5) — Tensor-Core Flash-Attention Prefill for the 16 Qwen3.8 Full-Attention Layers

`nsys` kernel profiling of a 19.3K-token prefill showed `q38_full_attn_prefill_tiled_kernel` consuming **`5.6 s` of the `8.0 s` prefill (72%)**: it computed QK^T / softmax / P@V in **scalar FP32, one KV token at a time** (`warp_sum` dot + two `expf` per score), reaching only ~5–10% of Tensor Core throughput. GDN linear-attention prefill (`473 ms`) and the NVFP4/FP8 prefill GEMMs (~`1.1 s`, ~80% of peak) were healthy — the loss was concentrated in the 16 full-attention layers and grew with context², which is why short prompts looked fine and 10K+ prompts did not.

Fix — new `q38_full_attn_prefill_tc_kernel<KV_FMT>` in [kernels_qwen38.cu](cuda/kernels_qwen38.cu):
- Blackwell `mma.m16n8k16` (FP16 inputs, FP32 accumulate) with **tile-level online softmax** (`TILE_KV=16`, one `expf` per score per tile).
- `grid = (24 heads, ceil(B/16))`, block = 128 (4 warps); each warp owns a 64-dim slice, QK^T partials combined through smem before softmax.
- K tile staged in padded smem (`Q4/FP8/BF16` dequant → FP16), V tile transposed for the PV `B`-fragment; causal masking at tile granularity.
- The old scalar kernel remains as the small-chunk fallback (`B < 32`).

| Workload (live `:8765` HTTP, warm clocks, `effort=medium`, ablation ON) | Before | **After** | Δ |
| :--- | ---: | ---: | ---: |
| Prefill `5,213` tok | `1,307 ms` (`3,973 tok/s`, W13) | **`950 ms` (`5,489 tok/s`)** | **+38%** |
| Prefill `19,284` tok | `8,035 ms` (`2,402 tok/s`) | **`4,617 ms` (`4,177 tok/s`)** | **+74% (`1.74×`)** |
| Needle recall (19.3K, `7391`) | 2/2 | **2/2 PASS** (`7391` answered verbatim) | — |
| Decode / T=0 / Stoch | — | unchanged (decode kernels untouched) | — |

CLI `generate` sweep (same warm-clock protocol): 3.5K `959 ms`, 6.7K `1,643 ms` (−31%), 11.6K `2,847 ms` (−30%), 19.3K `5,464 ms` (−38%).

Note: the RTX 5090 parks at `~645 MHz` SM after a few idle minutes under WSL2; the first prefill after idle runs ~5× slower at those clocks. All numbers above are warm (second rep) measurements.

### 1.12 Cross-Engine Check — YASAKANI's Published Edit Benchmarks on This Engine

YASAKANI (Apache-2.0, Windows-native, [yasakani-dev/yasakani](https://github.com/yasakani-dev/yasakani)) publishes its benchmark
prompts (`bench/20261103/prompts/cases.json`). Both edit tasks were replayed here through the live `:8765` router with the same
conditions (greedy, thinking off / `effort=none`, one request at a time, streaming) so the numbers are directly comparable:

| Task (prompt → output tokens) | YASAKANI quality model (published) | **This engine (qwen3.8-27b NVFP4 + DFlash2)** | Answer vs. the case's `expected` text |
| :--- | ---: | ---: | :--- |
| `edit_code` (4,769 → 4,708) rename `margin`→`common_margin` in `textwrap.dedent` | `1,926–2,008 tok/s` | **`630–650 tok/s`** (`28.7 tok/step`) | **byte-exact match** |
| `edit_jsonl` (2,927 → 2,854) change one record of 60 lines | `2,008–2,074 tok/s` | **`745–758 tok/s`** (`28.7 tok/step`) | **byte-exact match** |
| Prompt reading (prefill), 4.8K | `~5,153 tok/s` @8K | **`4,657 tok/s`** | — |

The answer column compares the engine's final text with the `expected` string stored in YASAKANI's benchmark case file — the same
field their own client (`custom_bench.py`, `exact`/`similarity`) scores against. It is **not** a token-id or runtime-output diff
against YASAKANI itself: tokenizers and numerics differ between the engines, so only the produced text is comparable.

Diagnosis (measured, `nsys` + per-pass timing): the copy pass accepts `28.7 tok/step`, but one pass costs **~45 ms** instead of the
~11 ms weight-traffic floor. At `B ≤ 32` the linear layers use the small-batch GEMV/wide kernels, which re-read the NVFP4 weights
every 4–8 rows (≈4–8× the 16.8 GB/token traffic). Raising the copy width to 64 (`spec_max_batch = 65`) routes the verify through the
`cublasLt` prefill GEMMs, but that path costs **~79 ms/pass** and changes the greedy token stream (different attention/GEMM numerics),
so it measured **614 tok/s with a diverging answer** — reverted (working tree back at `f7eae3e`).

To reach YASAKANI-level edit throughput the copy verify needs a *wide GEMM that reads the weights once while keeping the decode-path
numerics* (extend the fused TC kernels to 16/32/64 rows per weight tile, or a graphed `cublasLt` block-scaled verify for 33–65 rows),
plus their pattern-edit copy (learned repeated replacement) for rename-style edits.

### 1.13 Wave 20 — TC Flash-Decoding for Wide Copy Passes (B = 9..32)

Measured with `nsys` (graphs off): a copy pass at `B = 32` spent **12.3 ms of ~38 ms (33%)** in
`q38_full_attn_decode_stage1_kernel` — `0.72 ms/layer`, **29× the `B = 8` cost** for only 4× the rows (scalar per-token dots over the
full context, one row per block).

New `q38_full_attn_decode_tc_kernel<KV_FMT>`: flash-decoding stage 1 on `mma.m16n8k16` with the KV range split across `blockIdx.z`
(`KV_SPLIT_K = 64`), tile-level online softmax, causal + range masking, and the FA partials `(acc, m, l)` written in the existing
`[B, 24, KV_SPLIT_K, 258]` layout so the stage-2 reduce kernel is unchanged. `B ≤ 8` (normal decode) keeps the old scalar stage 1, so
everyday decoding numerics are untouched.

| Task (5 runs each, live `:8765`, greedy, thinking off) | Before | **After (mean / min–max)** | Answer |
| :--- | ---: | ---: | :--- |
| `edit_code` (YASAKANI bench, 4,769 → 4,708 tok) | `673.7 tok/s` | **`981.6 tok/s` (`958.8–994.5`)** | **exact 5/5** |
| `edit_jsonl` (2,927 → 2,854 tok) | `790.1 tok/s` | **`1,006.4 tok/s` (`981.7–1,016.6`)** | **exact 5/5** |
| Natural `T=0`, 256 tok (B≤8 path) | `~155 tok/s` | `166.5–169.7 tok/s` (unchanged kernel) | — |
| 19.3K prefill (unchanged kernel) | `4,617 ms` | `4,961 ms` (warm-clock variance) | — |




---

### 1.14 Wave 21 — Wide GEMV: Kill the Per-Row-Group Activation Reload (B = 9..32)

The `B = 9..32` GEMV path (`linear_nvfp4_tc_wide_kernel`, `linear_fp8_tc_wide_kernel`,
`fused_nvfp4_gate_up_swiglu_tc_wide_kernel`) was previously assumed to be bound by the NVFP4
dequant (weight bytes per instruction). Isolated microbenchmarks against a >L2 working set
(`/opt/bench5090/gemm_probe*.cu`, 1.07 GiB of weights, `B = 32`) show that is **not** the bound:

| Variant (same access pattern, `N=436,864 K=5,120`) | Time | Bandwidth |
| :--- | ---: | ---: |
| streaming only (loads, no math) | `0.74 ms` | `1,711 GB/s` |
| streaming + full dequant (`cvt` + block scale) | `0.88 ms` | `1,435 GB/s` |
| **shipped wide kernel** | **`2.60 ms`** | **`455 GB/s`** |
| shipped wide kernel with the `x` fragment synthesized in registers (no `x` traffic) | `0.86 ms` | `1,469 GB/s` |

Dequant is nearly free; the cost is the **m16n8k16 activation fragment**. Each warp load of
`x[8 batch][8 k]` touches 8 separate 32 B sectors and is issued once per 16 output rows, so the
kernel re-reads the whole activation matrix once per 16 rows — ~4× the weight bytes of L2 traffic
(and it is a *sector-throughput* limit, which is why register prefetch, `cp.async` and split-K all
measured ±0 % earlier).

Fix: **32 output rows per block, two row groups per warp**. The per-warp k partition
(`base_c = warp * 4`, stride 16) is untouched, so each dot product accumulates in exactly the same
order and results are **bit-identical** to the shipped kernels (verified by byte-comparing 16 MB of
dumped outputs across 11 shape/batch combinations against `HEAD`).

| | Before | After | |
| :--- | ---: | ---: | ---: |
| wide GEMV, 1.07 GiB of weights, `B=32` | `2.60 ms` (`455 GB/s`) | **`0.97 ms` (`1,240 GB/s`)** | **`2.69×`** |

End-to-end (5 runs each, live `:8765`, greedy, thinking off, same protocol as §1.13). The model under
test is the resident **Qwen3.8-27B NVFP4 (Q4)** route; the `edit_*` workload is the YASAKANI public
edit **case set** (prompt + `expected` text), not a different model or runtime.

| Task | Before | **After (mean / min–max)** | Answer |
| :--- | ---: | ---: | :--- |
| `edit_code` | `981.6 tok/s` | **`1,048.0 tok/s` (`1,040.1–1,056.8`)** | **exact 5/5** |
| `edit_jsonl` | `1,006.4 tok/s` | **`1,086.2 tok/s` (`1,064.0–1,104.1`)** | **exact 5/5** |
| Needle `7391` (19.3K, `--effort medium`) | PASS | PASS (3 hits) | — |
| 19.3K prefill (untouched kernels) | `4,617 ms` | `5,311 ms` (cold-clock run) | — |

Per-pass composition after the change (`nsys`, graphs off, `edit_code`, `B = 32`): gate/up wide
`4.8 ms` (~`1,190 GB/s`), NVFP4 wide `3.5 ms` (~`1,160 GB/s`), FP8 wide `5.6 ms` — now the largest
GEMM item, because its small-`N` calls (`N = 1,024` → 32 blocks) run at `265 GB/s` and its
`N = 5,120` calls only fill one block per SM (`800 GB/s`); the LM head wide kernel
(`q38_lm_head_nvfp4_wide_kernel`, `1.1 ms/pass`) still re-reads `x` once per 16 rows and is the
same fix waiting to be applied.

**Rejected on numerics** (measured, not implemented): the native FP4 block-scaled
`mma.m16n8k64.kind::mxf4nvf4` path requires **both** operands in E2M1, i.e. `W4A4`. It would remove
the dequant entirely, but quantizing activations to FP4 changes the greedy argmax over a
500-token edit, so it cannot keep the `exact` gate that this path is held to — and per the table
above the dequant is not the bottleneck anyway.

---

### 1.15 Long-Run Health & Benchmark Battery (post-Wave 21)

Measured on the live `:8765` router with `qwen3.8-27b` (NVFP4, KV q4, DFlash2 + MTP), greedy.
Scripts: `/opt/bench5090/health_battery{,2..6}.py`, `idle_unload_probe.sh`, `show_metrics.py`.

**Throughput** — all rows are the resident **Qwen3.8-27B NVFP4 (Q4)** route
(`/opt/models/qwen38-27b-nvfp4`, 4-bit NVFP4 group-16 MLP + `lm_head`, FP8 attention projections
per the checkpoint's own `hf_quant_config.json`, 16.81 GiB VRAM arena, KV q4). The `edit_*` rows use
the YASAKANI public edit **cases** as their prompt/expected-text workload; no YASAKANI model or
runtime is involved (`model` echoed by the API: `qwen3.8-27b-nvfp4`).

| Workload | Measurement |
| :--- | :--- |
| `edit_code` / `edit_jsonl` (Q4, 5 runs × 2 sessions + 3-run re-check) | `1,039.0–1,049.5` / `1,062.9–1,086.2 tok/s`, exact 5/5 and 3/3 |
| Natural `T=0` 256 tok, `effort=medium` | `164.0–165.8 tok/s` (pre-Wave-21 `166.5–169.7`, same kernels) |
| Natural `T=0` 256 tok, `effort=none` | `79.5–109.6 tok/s` — free-form prose lowers MTP draft acceptance |
| Long generation, 1,500 tok | `185.9 tok/s` (no tail degradation) |
| 3 concurrent clients | serialized (`0.39 → 0.78 → 1.18 s`), throughput unchanged, `0` errors |

**Prefill / context scaling** (HTTP, `effort=none`, cache cleared)

| Prompt | Prefill | Effective |
| ---: | ---: | ---: |
| 830 tok | `200 ms` | `4,150 tok/s` |
| 5,245 tok | `1,437 ms` | `3,650 tok/s` |
| 19,286 tok | `4,722–4,854 ms` | `4,070–4,087 tok/s` |
| 38,561 tok | `14,104–14,184 ms` | `2,719–2,734 tok/s` |

Decode at context: `10.3K` `86.0 tok/s`, `19.3K` `93.4–95.0`, `38.6K` `82.6–83.1`. Control plane
(`/health`) stays at `0.4 ms` median / `0.7 ms` max during a 19K generation.

**Long-run findings**

- **No leak**: VRAM held `28.3–29.0 GiB` across 57 requests, 10 hot swaps, 38K contexts and a
  30-request prefix-cache soak; `errors_total=0`, `dropped_disconnects=0`, router log has no
  warning/error lines. Host RAM `3.4 → 7.6 GiB` then flat.
- **Prefix cache is bounded**: 8/8 slots saturate at `~3.5 GiB` host (`prefix_cache_host_mb`
  then falls back to `2.9 GiB` by LRU). Reuse works: turn-2 prefill `4,759 ms → 290 ms`.
- **Idle unload works** (`--idle-unload 60` probe): 76 s idle releases `25.4 GiB`
  (`28,153 → 2,747 MB`), next request reloads in `27.2 s` and answers correctly. At the production
  `1800 s` policy, the cost of a 30-minute break is one ~27 s reload.
- **Cold-clock warning did not reproduce**: after 180 s idle (600 MHz) the first 19.3K prefill ran
  `4,730 ms` vs `4,722–4,738 ms` warm — clocks ramp inside the kernel, so only reload-scale work
  is actually penalised.
- **Model swap blocks the queue**: a swap takes `20–31 s` and the single GPU worker serves it
  inline, so any request arriving during a swap waits behind it (measured: one soak request at
  `50.3 s` because a concurrent `self_eval` had swapped to `inkling-2-mini`). Run swaps while idle.
- **VRAM headroom is thin for the FP8 routes**: `raon-1-mini` peaks at `31.0 GiB` (`1.5 GiB` free)
  vs `28.3 GiB` for `qwen3.8-27b` (`2.8–3.3 GiB` free).
- `tools/self_eval_suite.py --check-router` → **8/8 PASS** when run alone; it reports 2/8 failures
  if it competes with load, so do not run it concurrently with benchmarking.

---

### 1.16 Wave 22 — Tiny bf16 GEMV (`in_proj_a/b`): Give the Reduction More Warps

`q38_bf16_linear_h_kernel` computes the two GDN input projections (`[48, 5120]`, bf16) once per
layer, i.e. 96 launches per copy pass. It carried **0.26 % of the pass's weight bytes but 10 % of its
time**: CUPTI showed `30.7 µs` per call (`2.84 ms/pass`) at ~16 GB/s effective bandwidth.

The cause is the launch geometry, not the arithmetic: `48 × 5120 × 32` is M,N-small / K-large, so the
old mapping (one warp per row, 8-token inner loop, grid `(N/4, B/8)`) exposed only **192 warps** for
the whole GPU — 1.1 per SM. This is the textbook case CUTLASS documents for exactly these shapes
("if both M and N are small while K is large ... fail to make full use of all multiprocessors",
[Efficient GEMM in CUDA](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)),
and the same conclusion as NVIDIA's analysis guidance (a memory-bound kernel needs ~100
independent line requests per SM; with too few threads the fix is *more parallelism*,
[GTC: GPU Performance Analysis and Optimization](https://developer.download.nvidia.com/GTC/PDF/GTC2012/PresentationPDF/S0514-GTC2012-GPU-Performance-Analysis.pdf)).
Modular's GEMV kernel documents the same failure mode for row-per-warp layouts and notes that a
variant which preserves the lane/vector layout and reduction order stays **bit-identical**
([gemv.mojo](https://github.com/modular/modular/blob/main/max/kernels/src/linalg/gemv.mojo)).

Partitioning the **token** axis (instead of K) raises the warp count without touching any dot
product: one warp per `(row, token)`, grid `(N, ceil(B/4))` → **1,536 warps**, with the same
lane-strided `k` loop and the same `warp_sum`. The four warps of a block share one weight row via L1.

| | Before | After |
| :--- | ---: | ---: |
| warps per launch | `192` | `1,536` |
| kernel time per call | `30.7 µs` | **`7.45 µs`** |
| CUPTI per pass | `2.84 ms` | **`0.48 ms`** |
| bit-identical? | — | **yes** (`bitdiff 0/1536` over 1,536 outputs, 48 layers × 32 tokens) |

Live HTTP (5 runs each, greedy, thinking off, resident Qwen3.8-27B NVFP4 / Q4):

| Task | Wave 21 | **Wave 22** | vs `7d5affa` |
| :--- | ---: | ---: | ---: |
| `edit_code` | `1,048.0 tok/s` | **`1,163.3` (`1,121.3–1,205.0`)** | `+18.5 %` |
| `edit_jsonl` | `1,086.2 tok/s` | **`1,215.7` (`1,155.5–1,255.8`)** | `+20.8 %` |
| Natural `T=0` 256 tok `effort=medium` (B≤8 path) | `164.0–165.8` | `173.0–173.3 tok/s` | `+5 %` |
| Answer | `exact 5/5` | **`exact 5/5`** | — |

Note on attribution: the wall-clock gain (`~+11 %`) exceeds the CUPTI kernel delta (`−2.36 ms`,
`−8.4 %`) because this kernel issues no `griddepcontrol.wait/trigger`, so each of its 96 launches is
a hard serialization point in the copy pass — its *wall* cost was larger than its measured duration.
Per-item accounting for kernels without PDL therefore has to come from end-to-end A/B, not CUPTI
alone.

---

### 1.17 Rejected — Per-Shape Row Tiling for the Wide GEMV Kernels

Hypothesis from §1.14/§1.15: narrow layers produce few blocks (`rows/32`), so the device is
under-filled, and 16 rows/block (twice the blocks) should win there. Implemented as
`linear_nvfp4_tc_wide_kernel<TILES_B, ROWG>` / `linear_fp8_tc_wide_kernel<TILES_B, ROWG>` with
`ROWG ∈ {1,2}` and a per-shape dispatch, `LE5090_WIDE_ROWS=16|32` to force either tiling.

Both tilings are **bit-identical** (byte comparison over 8 shapes × 2 quantisations,
`bitdiff 0/…`, FP8 NaN patterns included), so this was a pure performance question. Engine A/B
(CUPTI, per shape, same binary, `--no-graph`):

| family | N | 16-row | 32-row | 16/32 |
| :--- | ---: | ---: | ---: | ---: |
| fp8 | 1,024 | `24.8 µs` | `24.9 µs` | `1.00` |
| fp8 | 5,120 | `39.0 µs` | `37.7 µs` | `1.03` |
| fp8 | 6,144 | `32.6 µs` | `30.8 µs` | `1.06` |
| fp8 | 10,240 | `42.1 µs` | `39.3 µs` | `1.07` |
| fp8 | 12,288 | `49.9 µs` | `49.9 µs` | `1.00` |
| nvfp4 | 5,120 | `61.2 µs` | `65.1 µs` | `0.94` |
| **total wide-GEMM** | | **`332.5 ms`** | **`331.1 ms`** | **`1.00`** |

End-to-end (CLI, graphs on, 2 runs each): 16 rows `1,183 / 1,220 tok/s`, 32 rows `1,218 / 1,174`,
auto `1,197 / 1,170` — all inside run-to-run noise.

**Verdict: rejected and reverted.** Two things were wrong with the hypothesis:

1. Block count is not the limiter. `N = 1,024` (32 blocks) is completely unchanged by doubling the
   block count, and the eight fp8 shapes get 3–7 % *slower* with 16 rows (twice the activation
   re-reads for no occupancy gain).
2. The absolute bandwidth figures that motivated it came from an isolated probe whose timings
   disagreed with the engine by ~1.5× on the same shape. In-engine CUPTI A/B is the only
   trustworthy comparator for these kernels.

What the data does say: the narrow shapes run at `~210 GB/s` while `N = 10,240` reaches
`~1,330 GB/s`, and the gap does not move with tiling — so it is a per-launch/per-block fixed cost.
Splitting it from the streaming part needs a K-controlled measurement (the engine's shapes differ
in K, so two points are not enough to fit `t = c + bytes/BW`). If it is confirmed, the lever is
**fusing launches** (e.g. the four GDN in-proj calls per layer), not retiling.

---

### 1.18 Portability Pass — Device-Derived Dispatch, Guarded Fallbacks (no measurable cost)

Everything below is behaviour-preserving on this GPU; the point is that the thresholds now come
from the device/shape instead of literals, and the two silent cliffs have predicates and a warning.

| Change | Before | After |
| :--- | :--- | :--- |
| Device limits | nothing queried; thresholds baked in | `device_limits()` — cached `sm_count` / `threads_per_sm` → `resident_warps()`, no SM literal anywhere |
| Tiny bf16 GEMV mapping | token-split for every shape (32× redundant weight reads if `N` is large) | split when `N × B ≤ 2 × resident_warps`, else the row-loop mapping (`TINY_GEMV_ROWLOOP_TOKENS`); `LE5090_TINY_GEMV=row|split` forces either |
| Wide-GEMM batch tiles | `B <= 16` literal in three files (5 sites) | `TC_WIDE_TILES2_MAX_B` in `config.hpp` |
| Prefill GEMM fallback | silent dequant → f16 → cublas (4–8× traffic) when `rows%16`/`cols%32` misalign | one warning per process naming the shape and the cause |

Verification:

- **Both tiny-GEMV mappings are bit-identical**: byte comparison over `B = 1,2,4,8,9,16,24,32` at
  `N=48`, plus `N=96` and `N=1024` — `bitdiff 0/…` in every case
  (`/opt/bench5090/verify_tiny.cu`).
- **The predicate picks the right branch**: `N=48` → split (1,536 of 8,160 resident warps);
  `N=1024, B=32` → row loop (32,768 warps).
- **Forcing the row loop end-to-end** still answers exactly (`exact 3/3` on both edit cases) and
  measures `1,050.3 / 1,091.2 tok/s` vs the split's `1,152.7 / 1,205.0` — i.e. the guard costs
  ~10 % when it is wrong, so it matters.
- **Performance neutral on the shipped configuration** (5 runs each, same session):

| Task | before this pass | after | Δ |
| :--- | ---: | ---: | ---: |
| `edit_code` | `1,153.4` | `1,152.7` | `−0.06 %` |
| `edit_jsonl` | `1,187.1` | `1,205.0` | `+1.5 %` |
| Natural `T=0` 256 tok `effort=medium` | `173.0–173.3` | `171.6–172.4` | `−0.5 %` (noise) |
| Answer | `exact 5/5` | `exact 5/5` | — |

- No fallback warnings in normal operation (`grep -c` on the router log: `0`).

---

### 1.19 Code-Work Health Pass (post-`66fcdfc`)

Ran at the current HEAD to answer "is this safe for day-to-day coding work?". Scripts:
`/opt/bench5090/code_health.py`, `code_verdict.py`, `code_diag.py`.

| Check | Result |
| :--- | :--- |
| Generated Python: `ast.parse` + `py_compile` | **9/9** (merge intervals, LRU cache, CSV script, asyncio refactor, bug fix, pytest suite, config loader, traceback fix, token-bucket module) |
| Generated Python: executes clean | 2/4 — one genuine model bug (a `_Node` nested-class scoping error in its own usage example), one environment gap (`pytest` not installed here) |
| Long single shot (3–4 k tokens) | completes with `finish_reason=stop`, **no degeneration** (max identical-line run `1`, max repeated 20-gram `1`), 349-line module in `260 tok/s` |
| Determinism `T=0`, same prompt twice | **3/3 byte-identical** |
| Structured output | **4/4** valid JSON with the requested shape |
| Multi-turn edit (prefix cache) | symbols preserved including `__all__`, prefill `57 ms → 140 ms` on turn 2 |
| Long-context code reading | 17,406-token prompt, prefill `4.3 s`, answer grounded in the real kernel names/layout |
| `tools/self_eval_suite.py` | **8/8 PASS** (alone; it fails when run concurrently with load) |
| Stability | VRAM `28.7–29.1 GiB`, host `4.0–4.6 GiB`, `errors=0`, `dropped=0`, cache slots `1/8` |

Realistic coding throughput: free-form code generation runs at **240–470 tok/s** (median ~`300`),
while the `1.1 k tok/s` figures in §1.14/§1.16 are the 32-wide speculative copy pass that code
*editing* hits. Same binary, three sessions today: `edit_code 1,119.9–1,152.7`,
`edit_jsonl 1,159.9–1,205.0` (`±3 %` session drift, clocks `2,955–2,985 MHz`).

**New finding (the fallback warning paid for itself):** one warning in the router log —

```
[linear] prefill GEMM fallback to dequant+f16 cublas (FP8, rows=5120 cols=25600 B=28, scratch=ok)
```

That is the **DFlash2 draft `fc` layer** (`[5120, 25600]` in `qwen38-27b-dflash2`, converted to FP8 at
load) committed with a short context: `dflash2.zig:370` calls `le5090_launch_prefill_gemm_h` for
`n_ctx > 16`, but the native cublasLt path is gated at `B >= 32`, so `17..31` tokens dequantise
131 MB of weights to a 262 MB f16 scratch (~`0.5 ms`, ~5× the traffic). Frequency is **per context
commit, not per pass** — two `--no-graph` profiles covering 29 passes each show **zero** dequant
kernels, because normal prompts commit long contexts. Options: lower the gate to `B >= 17`
(needs an A/B: cublasLt with N=28 may pick a poor kernel) or route those calls to the wide FP8 GEMV
kernel that already exists for `B = 9..32`.

---

### 1.20 Where the Wide-GEMM Bandwidth Goes (per-shape accounting)

`LE5090_SHAPE_LOG=1` now prints every distinct wide-GEMM launch (kind, rows, cols, batch) — added
because CUPTI gives time per launch shape but not the weight bytes behind it. Combined with the
CUPTI duration clusters of one `--no-graph` run, the engine's real decode shapes are:

| kernel | shape (rows × cols) | weight MB | x MB / pass | x/w | µs / call | weight GB/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| FP8 | `12288 × 5120` | 62.9 | 125.8 | 2.0 | `45.5` | **1,380** |
| FP8 | `10240 × 5120` | 52.4 | 104.9 | 2.0 | `37.5` | **1,400** |
| FP8 | `6144 × 5120` | 31.5 | 62.9 | 2.0 | `~29` | `~1,080` |
| FP8 | `5120 × 6144` | 31.5 | 62.9 | 2.0 | `~26` | `~1,210` |
| FP8 | `1024 × 5120` | 5.2 | 10.5 | 2.0 | `17.5` | **297** |
| NVFP4 | `5120 × 17408` (down) | 44.6 | **178.3** | **4.0** | `61.5` | **725** |
| NVFP4 | gate+up `17408 × 5120` | 89.2 | **356.6** (2 passes) | 4.0 | `89.5` | **997** |

Attribution note: clusters are matched to shapes by size ordering; call counts corroborate
(e.g. the `12288` shape runs `15/pass` = the 16 full-attention layers, the `10240` shape `45/pass`
= the 48 GDN layers).

**Reading it.** The activation matrix is re-read once per 32-row block, so per pass it costs
`blocks × 32 × cols × 2 B` — for the low-bit weights that is 2–4× the weight bytes, and it is served
from L2 (the whole `x` is 0.3–1.1 MB). The shapes that sit at the DRAM ceiling are exactly the ones
where that traffic overlaps the weight stream; the shapes that fall to 725–997 GB/s are the ones
where it does not:

- **`5120 × 17408` NVFP4 (down_proj) — 725 GB/s**: `178 MB` of x per pass against `44.6 MB` of
  weights (x/w = 4). A two-term model (`w/1,400 + x/L2`) fits `61.5 µs` with an effective L2 rate
  around `2.9 TB/s`; the same model reproduces the `37.5 µs` of the FP8 `10240` shape only if the
  two streams overlap there. In other words this kernel is activation-traffic bound, not DRAM bound.
- **gate/up — 997 GB/s**: the two-pass structure (gate, then up; it exists to keep gate
  accumulators out of the register file) reads `x` **twice**, i.e. `356 MB` of activation traffic
  per pass — the single largest non-weight stream in the decode path.
- **`1024 × 5120` FP8 — 297 GB/s**: `5.2 MB` per call over a 32-block grid; launch/ramp bound, not
  bandwidth bound. Retiling does not help this one (§1.17); only fewer/bigger launches would.

**Consequence for the next step** (not yet implemented): keep the per-warp k slice and put **two
row groups of four warps in one block (64 rows)**. That halves the activation traffic without
changing any accumulation order (bit-exact), and register use per thread is unchanged. Predicted
from the table: `5120×17408` `61.5 → ~40 µs` and gate/up `89.5 → ~75 µs`, i.e. roughly
`1.9 ms/pass ≈ +7 %`, with the FP8 shapes unaffected because they are already DRAM bound.

---

### 1.21 Fixed — DFlash2 Draft Context Commit Dequantised Every Weight for 17..31 Tokens

The §1.18 warning fired once, with `FP8, rows=5120 cols=25600 B=28`. That is the DFlash2 draft
`fc` layer (`[5120, 25600]`), and the cause was a branch that never reached the fast path:
`commit_context_ex` used `n_ctx > 16` for its one-shot prefill GEMM, but
`le5090_launch_prefill_gemm_h` only reaches the native cublasLt block-scaled path from `B >= 32`.
So every commit with 17–31 tokens dequantised all eleven draft matrices (the 131 MB `fc` plus
`k_proj`/`v_proj` of the five layers) to an f16 scratch, then ran the GEMMs.

The engine already had the right branch — the GEMV dispatch used for `n_ctx <= 32` — it was just
unreachable. The condition is now `n_ctx > 32`:

| | before | after |
| :--- | ---: | ---: |
| `dequant_fp8_to_f16` calls per short-prompt request | `11` (`320 µs` GPU) | **`0`** |
| wide FP8 GEMV calls (same run) | `208` | `219` (the same 11 linears) |
| cold first request, 27-token prompt | `395 ms` prefill | **`26.9 ms`** |
| output | — | **identical token IDs and text** |

Most of that 395 ms was not GPU work: the kernel-time delta is only `~0.4 ms`. A timeline gap
analysis shows a **304 ms gap between the last `dequant_fp8_to_f16_kernel` and the first `nvjet`
GEMM** — the lazy `cublasCreate` that only this fallback path triggered. Removing the fallback
therefore also removes a ~0.3 s first-request penalty on a freshly started router.

`n_ctx >= 33` is unchanged and still takes the native cublasLt path. Live check after the fix:
warning count `0`, short-prompt prefill `21–27 ms`, edit bench `1,165.0 / 1,208.7 tok/s`,
`exact 5/5`.

---

### 1.22 Rejected — 64 Rows per Block for the NVFP4 Wide GEMV

§1.20 predicted that activation traffic bounds the `5120 × 17408` NVFP4 shape (x = 178 MB against
44.6 MB of weights per pass) and that halving it — two row groups of four warps per block, 256
threads, 64 rows — would cut `61.5 µs` to about `40 µs`. Implemented and measured in-engine
(`LE5090_WIDE_ROWS=64`, results bit-identical to the 32-row kernel over 8 shapes including an odd
`N = 5124`):

| | 32 rows/block (shipped) | 64 rows/block |
| :--- | ---: | ---: |
| NVFP4 wide, CUPTI per call | `61.4–64.5 µs` (160 blocks) | **`87.4–90.7 µs`** (80 blocks) |
| CLI decode, 3 runs each | `1,200.8 / 1,250.3 / 1,254.7 tok/s` | `1,163.2 / 1,122.9 / 1,164.9` |

**Verdict: +40 % slower per call, reverted.** The prediction was wrong, and the reason falsifies the
hypothesis it rested on:

- Halving the block count halves the number of SMs doing work (`N/64 = 80` blocks on a 170-SM
  device), and that costs far more than the saved activation traffic. So x traffic is *not* the
  binding term for this shape.
- But the opposite direction does not help either: 16 rows/block (320 blocks, 2× the blocks and 2×
  the x traffic) measured **neutral** (§1.17). Together the two experiments bracket the shipped
  32-row point as the local optimum and rule out both "fewer blocks, less x" and "more blocks,
  more x" as levers.

What remains unexplained is why `5120 × 17408` sits at `725 GB/s` while the FP8 shapes with a
similar block count reach `1,380–1,400 GB/s`. The remaining candidates are DRAM page behaviour
(row stride `8704 B` at `K = 17408`, i.e. each warp's eight rows land in eight different pages,
versus `2560 B` at `K = 5120`) and the 4-bit weight stream's own access granularity. Separating
those needs a controlled microbenchmark that varies only the row stride (padding) at a fixed byte
count — not another kernel variant. No further blind retiling until that is measured.

---

### 1.23 The `5120 × 17408` Bandwidth Question — Isolated, With Two Causes Separated

§1.22 left one question: why does that NVFP4 shape run at `725 GB/s` when FP8 shapes with a similar
block count reach `1,380–1,400 GB/s`? Two candidate causes were tested in isolation with a copy of
the shipped kernel in which only one thing changes at a time
(`/opt/bench5090/stride_probe.cu`, `scale_probe.cu`, best-of-3, ≥6 rotating buffers).

**Cause 1 — DRAM row stride: falsified.** Sweeping the weight row pitch at fixed grid (160 blocks),
fixed logical work and fixed `K` moved the time between `83 µs` and `111 µs` with no monotonic
trend, and the same configuration measured `119.7 µs` and `92.5 µs` in two runs of the same binary —
i.e. the sweep is inside the harness noise while a real page-thrash effect would have to be much
larger to explain a 2× gap. The `K = 17408` row stride is **not** the cause.

**Cause 2 — the per-16-block NVFP4 scale loads: real, and large for the 45 MB shapes.**

| shape (weights) | scales applied | scales removed | delta |
| :--- | ---: | ---: | ---: |
| `5120 × 17408` (45 MB) | `71.3 µs` / `625 GB/s` | `53.7 µs` / `829 GB/s` | **−25 %** |
| `17408 × 5120` (45 MB) | `65.2 µs` / `683 GB/s` | `48.0 µs` / `929 GB/s` | **−26 %** |
| `10240 × 5120` (26 MB) | `29.0 µs` / `903 GB/s` | `28.2 µs` / `931 GB/s` | −3 % |
| `5120 × 5120` (13 MB) | `23.7 µs` / `554 GB/s` | `22.9 µs` / `574 GB/s` | −3 % |

Mechanism: each warp reads **8 B** of the 32 B scale sector per iteration (`c = base_c + t`, 4 lanes
× 2 B), and the four warps of a block read the four different 8 B quarters as *four separate
requests*. The bytes are right (K/16 per row is exactly sector-aligned) but the request count is 4×.
The cost only shows up on the shapes that are large enough to be DRAM-bound; the small ones are
dominated by per-block ramp/tail and do not care.

**Second limit, also visible in the table:** even with scales removed the isolated kernel tops out at
`829–931 GB/s`, so scale traffic is not the whole story. For the same output rows an NVFP4 call moves
half the bytes of an FP8 call, which leaves the fixed per-block cost (ramp/tail) twice as visible —
that is the most likely origin of the remaining NVFP4-vs-FP8 gap, and it is a property of 4-bit
weights, not of the row stride.

**Next experiment this points at** (not implemented): stage the block's scale sector in shared memory
once per iteration — one 32 B global request instead of four 8 B ones. The per-warp k partition does
not change, so results stay bit-identical. Upper bound on the gain from the table: `~25 %` on the two
45 MB shapes and `~0` on the rest, i.e. roughly `0.6–0.9 ms/pass ≈ +3 %`.

> **Update — implemented and rejected; see §1.24(e).** Measured at engine level the staging is worth
> ~0.5 % (inside noise), because the inline scale loads use `ld.global.nc` (L1-allocating) and the
> four warps' 8 B requests at one sector share that L1 line instead of each pulling DRAM. The probe
> number did not transfer. Do not retry this one.

---

### 1.24 Where the 1:1 decode pass actually goes — per-kernel CUPTI, and the bandwidth floor

Two things had to be fixed before any further kernel work could be judged.

**a) The decode pass was being measured on the wrong workload.** A 400-byte refactor prompt
(`spec_split.py case=code_free`) drafts only `7.27` tokens per verify pass at `48 %` acceptance
(`4.50 tok/step`, `240 tok/s`), because a short prompt gives the suffix/lookup copy decoder no
4-gram to match. A realistic task — three modules (~8.4 K prompt tokens) with "return the complete
modified files" — runs the copy path at full width: **`29.71` drafts/pass, `95.1 %` acceptance,
`29.24 tok/step`, `1,254 tok/s`**. So the number that matters for code work is the copy regime, and
small-prompt numbers overstate the difficulty by 5x. Both are tabulated because they exercise
different kernels:

| workload (median of 2, warm clocks) | drafts/pass | acceptance | tok/pass | pass | tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `edit_code`, 32-wide copy pass | 29.10 | 0.952 | 28.71 | 24.7 ms | 1,160 |
| code edit, 8.4 K-token context | 29.71 | 0.951 | 29.24 | 23.3 ms | 1,254 |
| open-ended, 400-byte prompt | 7.27 | 0.482 | 4.50 | 19.2 ms | 234 |
| prose, 400-byte prompt | 7.00 | 0.160 | 2.12 | 18.2 ms | 116 |

The pass cost is nearly independent of width (`~17.3 ms + 0.18 ms × B`): the pass re-reads every
weight once no matter how many tokens are verified. Throughput is therefore
`tok/pass ÷ pass` and the only useful knob is tokens per pass, not pass time.

**b) Per-kernel accounting for the copy regime** (`nsys --cuda-graph-trace=node`, decode window
delimited by the first `full_attn_decode_stage1`, passes = `gen / mtp_avg` = 23, B≈27):

| ms/pass | kernel | notes |
| ---: | :--- | :--- |
| 6.05 | `linear_fp8_tc_wide_kernel<4>` | ~1,380 GB/s — at the achievable DRAM ceiling |
| 5.18 | `fused_nvfp4_gate_up_swiglu_tc_wide_kernel<4>` | 997 GB/s |
| 3.50 | `linear_nvfp4_tc_wide_kernel<4>` | 725 GB/s (§1.23) |
| 2.91 | `q38_full_attn_decode_tc_kernel` | +0.95 stage1, +0.14 stage2 |
| 1.13 | `q38_lm_head_nvfp4_wide_kernel<4>` | 577 GB/s |
| 2.05 | B=8 draft path (`gate_up<8>`, `nvfp4_tc<8>`, `fp8_tc<8>`, bf16, GDN in-proj) | DFlash2 drafting |
| 1.53 | GDN recurrent/conv/norm/in-proj | |
| 0.32 | rmsnorm | |
| **24.05** | **busy** (+3.07 ms launch/idle = 27.12 ms wall) | 89 % busy |

The three large GEMM groups alone are 14.7 ms and move ~19 GB, i.e. ~1,290 GB/s aggregate —
**~90 % of what this card sustains**. That is the decisive conclusion for this axis: **there is no
large win left in the decode pass.** The remaining headroom is the two NVFP4 shapes plus `lm_head`,
which is exactly the `+2–4 %` §1.23 predicted, and every one of those needs a paired measurement to
certify because it sits at the noise floor.

**c) Rejected: pushing the wide GEMV down to B=8.** `le5090_launch_linear_h` gates the 32-row
weights-read-once kernels at `B > 8`, so free-form drafting (B=8) runs the per-batch-size
`dispatch_linear_h_b<8>` family. Hypothesis: since the pass is bandwidth-bound, the wide kernel
should serve B=8 at the same cost and the gate is an accident of history. Measured with the paired
harness (3 alternating pairs, same binary, `LE5090_WIDE_MINB=2` vs default, **clock gated**): wide is
**~3 % slower** at B=8 — paired pass ratios `1.093 / 1.031 / 1.022`, median `1.031`. Both arms emit
the identical text hash `ee4dc72936ea6c06`, so the streams are bit-identical (matching tok/step counts
do *not* prove that — the hash does). The shipped gate is correct; the per-B templates win because
the wide kernel wastes half its MMA work when B < TILES_B*8. Knob kept as `LE5090_WIDE_MINB`
(default 9) so the question stays answerable without a second build.

An earlier run of this same comparison, made before the harness had a clock gate, read `12 %` slower
(`1.121 / 1.128 / 1.084`). Same binary, same arms — the ratio itself depends on clock state, which is
why the gate belongs in every harness and not only in the absolute-number ones.

**a2) The ablation is part of the shipped model — a bare `--route` silently benchmarks a different
one.** The built-in `qwen3.8-27b` route auto-applies `qwen38-27b-ablation.safetensors` (a Fisher-LDA
weight edit, logged as `ablation=FISHER_LDA`) whenever the file exists. A `--route` spec that does not
carry `ablation=<path>` produces a route with an empty ablation path, i.e. ablation OFF, which changes
the greedy stream just enough to fail the `exact` gate (`sim 0.999798`, `exact 0/5`) while costing
almost nothing in speed. Symptom to recognise: `edit_code` hash `e938ba660ee3` instead of
`a4ac54f14c9f`. `restart_router_ctx.sh` now forwards the path explicitly.

**b) Reproducibility, corrected.** `nvidia-smi -lgc` is rejected on this GeForce + WSL
("Unknown Error"), so the GPU idles at ~550 MHz and the first work after idle runs 4–5x slow — a
clock gate (warm up until SM clock `>= 2700 MHz`, flag rows measured below `2400 MHz`) is mandatory in
any absolute-number run. Outside GPU clients are the other half: with ComfyUI and Wallpaper Engine
active the same case measured `22.8 → 59.2 ms/pass` (2.6x) on the same binary. With those two idle,
**three back-to-back repeats of one case reproduce to `±1 %`**, but a longer alternating run
(`bench5.py`, 10 requests, two cases) still spreads over ~17 % from drift inside the run. So:
short repeated bursts can judge a `>= 2 %` effect from 3 runs; anything finer, and any single-run A/B,
still needs the alternating form (`ab_wide.py`).

Headline numbers with the ablation ON and the clock gate in place (both cases `exact 5/5`, one
distinct output hash across all runs):

| config | case | mean | median | min–max | prefill | exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| ctx=65,536 | `edit_code` | 1,163.9 | 1,165.8 | 1,140–1,178 | 786 ms | 5/5 |
| ctx=65,536 | `edit_jsonl` | 1,188.3 | 1,187.6 | 1,184–1,195 | 508 ms | 5/5 |
| ctx=262,144 | `edit_code` | 1,158.7 | 1,159.5 | 1,148–1,171 | 880 ms | 5/5 |
| ctx=262,144 | `edit_jsonl` | 1,202.9 | 1,200.9 | 1,179–1,224 | 548 ms | 5/5 |

The two ctx settings are indistinguishable here (as they must be — same stream, same bytes), and the
spread inside each row is now 1–3 % instead of the 17 % the same table showed before `bench5.py`
sampled the clock per run. Those older figures are superseded.

Harness contracts (`bench/`, versioned — each one carries its own guards in its docstring):

| script | measures | guards |
| :--- | :--- | :--- |
| `bench5.py` | the headline `edit_code` / `edit_jsonl` tok/s, 5 alternating runs | clock gate + per-run clock, `TRUNC` at max_tokens, `sha_ok` vs `expected_sha`, retry |
| `spec_split.py` | draft length / acceptance / pass time per workload | same gate, `TRUNC`, per-run output hash |
| `ab_wide.py` | paired A/B of two arms differing only by env | alternating restarts, per-pair ratios keyed by pair index, clock gate, and a stream-hash Equality check |
| `case_sha.py` | one case's text hash, for attributing a stream change | strip-normalised so `sim` cannot contradict `exact` |
| `prof_sum.py` | per-kernel ms/pass from an nsys sqlite | needs `--cuda-graph-trace=node`, passes from `gen/mtp_avg` |

Two fixture facts these scripts surface rather than hide: `expected` carries a trailing newline that
no EOS-stopped generation emits, so the comparator must strip (a raw compare can never pass); and
`edit_code`'s `expected_sha` (`2b186838b625ca18`) matches its recorded text under no natural
encoding while `edit_jsonl`'s matches `sha256(text)[:16]`. It is therefore reported as `sha_ok 0/5`
and deliberately **not** gated on — rewriting it to match observed output would turn an independent
check into a tautology.

Both ctx settings produce the identical token stream (`a4ac54f14c9f`, `exact` true), so the
4 GiB of KV reclaimed below is free: the two configurations are not separable inside this spread.
Draft-length / acceptance / pass-time decomposition (shipped route, ablation ON, clock gated):

| workload | drafts/pass | acceptance | tok/pass | pass | tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `edit_code`, 32-wide copy | 29.10 | 0.952 | 28.71 | 24.9 ms | 1,151 |
| large-context code edit (truncation-bound, see note) | 29.30 | 0.923 | 28.05 | 26.4 ms | 1,064 |
| open-ended, 400-byte prompt | 7.27 | 0.482 | 4.50 | 19.1 ms | 236 |
| prose, 400-byte prompt | 7.00 | 0.160 | 2.12 | 19.3 ms | 110 |

`code_ctx` asks for three complete modules back (~8 K output tokens) and is capped at 4,096, so it is
always `TRUNC`; the pass decomposition is valid but the task never completes. That cap is deliberate —
raising it would triple the run time for a number the copy regime already establishes.

The per-kernel budget in (a)/(b) above was taken from a CLI run, which does not load the ablation
(`ablation=OFF`), so its absolute tok/s is a little below the table here; the kernel *shapes* and
therefore the bandwidth conclusions are unaffected.

`spec_steps / spec_drafted / spec_accepted / mtp_avg` are now returned in the HTTP `timings` object,
which is what makes the draft-length / acceptance / pass-time split observable at all.

**d) Where the resident VRAM goes (and why the desktop glitches).** `kv_layer_data_bytes(max_seq)` /
`kv_layer_scale_bytes(max_seq)` size the KV cache for the **full** `--ctx`, up front, never for the
context actually used: 16 full-attention layers x K+V x 4 KV heads x (`head_dim/2` for q4) plus
scales = **~20 KiB per token of max_seq**. Measured `runtime_vram` at load:

| ctx | KV + runtime | resident total (fresh restart) | free of 32.6 GB |
| ---: | ---: | ---: | ---: |
| 32,768 | 1.53 GiB | — | — |
| 65,536 | 2.19 GiB | 24.0 GiB | 8.4 GiB |
| 131,072 | 3.58 GiB | — | — |
| 262,144 | 6.18 GiB | 28.1 GiB | 4.4 GiB |

The delta reproduces as ~4.1 GiB (24.0 vs 28.1 GiB on a clean restart; 24.5 vs 29.2 GiB later the
same day with more outside VRAM in use), and per (b) it is free — both settings emit the identical
token stream and are not separable by throughput. It is *not* the recommended production setting: see
the 256 K note below.

Resident total = weights arena 16.81 GiB + DFlash2 1.82 GiB + KV/runtime + ~2.6 GiB of CUDA context
and workspaces. It does **not** grow with use: 16 heavy iterations added 296 MiB, a 20K-token prefill
*reduced* it by 240 MiB. WSL2 puts no per-process VRAM cap on the GPU and `nvidia-smi` reports
`used_memory [N/A]` for WSL clients, so a full-context reservation plus any outside GPU client
(ComfyUI, Wallpaper Engine, browser) leaves the desktop compositor under ~1 GiB, at which point the
driver pages VRAM back over PCIe and the whole desktop stalls. At `ctx=262144` the query above also
forces `embed_on_host` (router.zig: `r.embed_on_host or r.ctx > 131072`), which is why the arena
shows 16.81 GiB there but 19.17 GiB in a CLI run with a small ctx — dropping ctx without also
pinning `embed_host=1` gives back 2.4 GiB of that saving.

`LE5090_QWEN38_CTX=<n>` tunes the built-in qwen3.8 route's ctx (clamped to `4096..524288`), so the KV
reservation can be traded against desktop headroom without touching the rest of the route. **The
default stays 262144 on purpose: 256 K context is a product requirement.** At 262144 the 6.18 GiB KV
reservation is therefore a *fixed* cost, and headroom has to come from unloading the model idle or not
co-running GPU clients — not from lowering ctx. The knob exists for measurement runs and for anyone who
can genuinely trade context for VRAM.

Do **not** reach for a hand-written `--route` to change ctx: it replaces the built-in
route table entirely, which drops the ablation (see (a2)) and every other model — the router comes up
with `routes: 1` instead of 4. `/v1/router/config {"ctx":N}` is accepted while a slot is live but
answers `reloaded:false`; the slot has to be re-loaded for the new reservation to take effect.

**e) Rejected: staging the NVFP4 scale sector in shared memory.** §1.23 predicted `+3 %` from
replacing the four 8 B requests per 32 B scale sector with one staged pass. Implemented in the shipped
32-row kernel: `SCALE_TILE = 8` iterations staged per barrier into a double-buffered
`uint16_t[2][32][128]` (16 KiB), so the pipeline costs `ceil(n_iter/8) + 1` barriers instead of one per
iteration, with the per-warp k partition and the mma order untouched.

* **Bit-identical**: `edit_code` `a4ac54f14c9f11ed`, `edit_jsonl` `53389e0aa10d55ed`, `exact 5/5`.
* **Paired A/B** (3 pairs, separate binaries, clock-gated, 2 runs per arm): median pass ratio
  `0.995` (`1.000 / 0.995 / 0.977`) — about `0.5 %`, i.e. inside the noise band, not the predicted `3 %`.
* **CUPTI before/after**: `linear_nvfp4_tc_wide` `3.50 → 3.60 ms/pass`, but `linear_fp8_tc_wide`
  `6.05 → 6.18` and `gate_up` `5.18 → 5.52` moved too although **neither kernel changed**, so the
  profiler comparison carries `±5 %` and no kernel-level change is detectable.

Why the isolated probe disagreed: the inline scale loads are `ld.global.nc`, which *allocates* in L1, so
the four warps' 8 B requests at one 32 B sector hit the same L1 line rather than each pulling DRAM.
Removing the inflation therefore saves issue slots, not bandwidth — and this kernel has issue slots to
spare. This is rule ① from §3 again: a probe's `25 %` is not a transferable engine-level win.

Reverted. The remaining NVFP4 gap (`725` vs the `~1,300 GB/s` the FP8 shapes reach) is **not** the
scale request count, so the next place to look is what §1.23 already ruled in: the fixed per-block
ramp/tail cost, which 4-bit weights make twice as visible as FP8 because they move half the bytes.

**f) Three further attempts on the same 725 GB/s gap, all rejected.** After (e), three cheap
explanations were measured on the same paired harness; every one is bit-identical and every one is
neutral or worse:

| change | paired pass ratio (3 pairs, clock gated) | verdict |
| :--- | :--- | :--- |
| `LM_HEAD_BLOCKS` 1024 → 3072 (more blocks, ~16/SM instead of ~6) | `1.008` (`1.053 / 0.982 / 1.008`) | occupancy is not the limit |
| lm_head tile order: block-contiguous sweep instead of grid-stride | `1.023` (`1.023 / 1.001 / 1.025`) | interleaved streams are *better* |
| NVFP4 scale smem staging (e) | `0.995` | issue slots, not bandwidth |

Raising `LM_HEAD_BLOCKS` does require the stage-2 reduction to fold `LM_HEAD_BLOCKS / blockDim.x`
entries per thread; that guard is now in `q38_lm_head_stage2_sample_kernel` (a no-op at the shipped
1024, so a future bump cannot silently truncate the argmax).

Taken together with §1.17 (16-row tiling, neutral), §1.22 (64-row, 40 % slower) and §1.23 (row stride
falsified), the decode pass now has five separate falsifications pointing the same way: **it is at the
memory system's limit and the usual levers do not move it.** Note also that re-quantizing the FP8
weights to NVFP4 would *not* rescue this: halving the bytes of the 6.05 ms FP8 group only pays off
against the 1,380 GB/s those shapes reach, and a 4-bit version would run at the 725 GB/s ceiling —
`8.3 GB / 1380 = 6.0 ms` becomes `4.15 GB / 725 = 5.7 ms`, a 5 % win for a model-quality change.

---

### 1.25 Prefill: where the 4.4 s goes, and the query-tile fix

Decode had been the whole story until §1.24 closed it. Prefill had not been looked at since Wave 19.
`bench/prefill_sum.py` on a 19,287-token prompt (window from the first full-attention prefill kernel to
the first decode launch; `bench/profile_run.sh` captures the trace):

| ms | % | kernel |
| ---: | ---: | :--- |
| 2,066.9 | 46.9 | `q38_full_attn_prefill_tc_kernel` |
| 781 | 17.7 | cublasLt prefill GEMMs (cutlass sm120 + nvjet) |
| 454.3 | 10.3 | `q38_gdn_recurrent_prefill_384cta_kernel` |
| 293 | 6.7 | activation quantise + weight-scale swizzle (4 kernels) |
| 223.5 | 5.1 | `sm89_xmma_gemm_e4m3…` — an SM89 cuBLAS kernel running on a 5090 |
| 213 | 4.8 | swiglu / rmsnorm / conv1d / norm-gate |

Window `4,409 ms`, busy `4,068 ms` (92 %), `4,374 tok/s`.

**Attention was bound by KV re-reads, not FLOPs.** The kernel runs
`grid = (NUM_HEADS, ceil(B/TQ))` with `TQ = 16` queries per block and one *query* head per block,
while `GQA_RATIO = 6` query heads share each KV head. So the KV tile is re-read once per query tile
(`B/TQ` times) **and** 6 times over for the group. Total ≈ `(24/16) · (B²/2) · 512 B · 16 layers`
≈ `2.3 TB` at B = 19,287 for q4 KV, which at ~1.4 TB/s is `1.63 s` — 79 % of the measured `2.07 s`.
`TQ` therefore divides the dominant term directly.

`PREFILL_TQ` 16 → 32 (two 16-row mma groups per block, per-row softmax and mma order untouched):

| | TQ=16 | TQ=32 | Δ |
| :--- | ---: | ---: | ---: |
| attention | 2,066.9 ms | **1,388.7 ms** | **−33 %** |
| prefill window | 4,409 ms | **3,861 ms** | −12.4 % |
| prefill busy | 4,068 ms | 3,421 ms | −16 % |
| throughput | 4,374 tok/s | **4,995 tok/s** | +14 % |
| engine `prefill_ms` (same prompt) | 4,484.7 | 4,083.1 | −9.0 % |

Those `prefill_ms` figures come from nsys-profiled CLI runs, which carry profiler overhead and do not
load the ablation; they are valid as a like-for-like A/B but about 10 % pessimistic in absolute terms.
Router-level truth for the same 19,287-token prompt with the ablation loaded: **3,724 ms
(5,179 tok/s)**; an 8,389-token prompt gives 1,346 ms (6,232 tok/s).

Paired A/B on the 8.4 K-token prompt (3 pairs, separate binaries, clock gated): prefill ratio `0.929`
(`0.911 / 0.929 / 0.958`), i.e. **7.1 % faster**, with identical output hashes
(`07a7fb8435f240ca`) — the per-row math is unchanged, only which block owns a row. Decode `pass_ms`
is unaffected, as expected: the decode attention kernel is a different one.

Only 33 % of attention was recovered from halving the traffic, so the rest is not traffic: doubling
TQ doubles the per-thread accumulator (`acc[2][8][4]`) and Q fragments (`qa[2][4][4]`), which lowers
occupancy. That is the wall for the next step.

**Rejected: TQ = 64 with 8 warps.** Measured, not assumed:

* Splitting the extra warps by **dim** (8 x 32-dim slices) does halve the traffic, but it changes the
  QK^T partial summation from 4 terms to 8, so the tokens change (`edit_code` becomes
  `e938ba660ee3a60b`, `exact 0/5`, `sim 0.999823`). Not acceptable for a kernel that is supposed to be
  arithmetic-neutral.
* Splitting by **row** instead (2 row halves x the same 4 dim slices, so the accumulation order is
  untouched) is bit-identical — `a4ac54f14c9f11ed`, `tok/step` 28.713, i.e. exactly the TQ = 32 values
  — but it is **35 % slower on attention**: 1,389.7 → 1,874.1 ms, prefill window 3,861 → 4,527 ms.
  Each block then carries twice the serial work at ~2.5 blocks/SM (25 % occupancy: 256 threads x
  ~100 regs exceeds the 64K register file), and the lost latency hiding costs more than the halved
  traffic saves.

So TQ = 32 is the local optimum: it halves KV traffic without doubling the per-block state.
Reverted. What is left in attention is structural rather than parametric — sharing one KV head across
its 6 query heads means staging the KV tile once per block and running 6 QK/PV pipelines against it.

**Rejected: prefill chunk 512 → 1024.** `prefill_chunk_max` (engine.zig) looked like a free parameter —
the arena sizes all derive from it and no `512` literal is tied to the Qwen prefill in the kernels —
so doubling it should buy larger GEMM M and half the chunk count (38 → 19), i.e. fewer launches and
fewer activation-quantise rounds. It does not:

* the greedy stream changed materially (`tok/step` 28.713 → **21.4**, `edit_code` `e938ba660ee3a60b`,
  `exact 0/5`), so the prefill's hidden states were already wrong;
* the next request died with `thread panic: CUDA call failed` inside `run_spec_decode_loop`.

The arena did grow as expected (`runtime_vram` 2.19 → 2.39 GiB), so the Zig-side sizing followed the
constant; the fault is in a kernel that assumes at most 512 tokens per prefill launch. Reverted, and
the chunk size is therefore **not** a tuning knob until every prefill kernel is audited for that
assumption — which is a different (and larger) job than the experiment implied.

* **`sm89_xmma_gemm` at 223 ms (5.1 %)** — resolved, and it is not a fallback. Its launch geometry
  (grid `(2, 80)`, 256 threads) inverts to `N = ceil(N/256) = 512` (= the prefill chunk) and
  `M = 80 × 128 = 10,240` = `gdn_conv_dim`, and its call count `1,773 / 48 GDN layers = 37` matches
  `19,287 / 512 = 37.7` chunks: it is the GDN `in_proj_qkv` FP8 GEMM. `2 · 10240 · 508 · 5120` at
  126 µs/call is **423 TFLOPS ≈ 50 % of the card's FP8 dense peak**, which is normal for a
  K=5120 / N≈508 skinny GEMM. Pushing it to 70 % would be worth 1.5 % of prefill. `sm89_xmma` is
  simply the name of NVIDIA's architecture-portable FP8 kernel family; nothing is mis-selected.
  Closed with no worthwhile headroom.

---

### 1.26 Cross-engine comparison: llm-engine-5090 vs YASAKANI (same model, thinking on/off)

YASAKANI (Windows-native, `C:\Users\clast\Documents\YASAKANI`, `.yskn` container) serves the same
Qwen3.8-27B and shares this repo's case set, so the two are directly comparable. Protocol: same
`yasakani_cases.json` prompts, greedy, the case's own `max_tokens`, **end-to-end wall-clock tok/s**
(engine-independent `e2e.py`), 3 runs, median. Each server needs a different no-think switch and
getting it wrong invalidates the comparison:

* llm-engine-5090 — `reasoning_effort: "none"` / `"medium"`; reasoning comes back in a separate
  `reasoning_content` field and is counted in `completion_tokens`.
* YASAKANI — `chat_template_kwargs: {"enable_thinking": false}`. It **answers HTTP 400 to
  `reasoning_effort`** and **thinks by default**; with thinking left on its `completion_tokens`
  nearly doubles (hidden reasoning stripped from `content`), which is what made a first naive pass
  read 5,977 tokens for a 2,854-token answer.

| engine | case | thinking OFF | thinking ON | exact (OFF) |
| :--- | :--- | ---: | ---: | ---: |
| llm-engine-5090 | `edit_jsonl` | 1,194.7 tok/s | 1,075.2 | 3/3 |
| llm-engine-5090 | `edit_code` | 1,127.7 tok/s | 655.1 | 3/3 |
| YASAKANI | `edit_jsonl` | **2,159.3 tok/s** | 1,211.2 | 3/3 |
| YASAKANI | `edit_code` | **2,014.3 tok/s** | 880.7 (truncated) | 0/3, `sim 0.9998` |

Three caveats decide how much the table means:

1. **Different precision.** YASAKANI's quality model is an 11.52 GB `.yskn` (~3.4 bpw over 27 B) while
   this engine ships ~19 GB (NVFP4 MLP + lm_head, FP8 attention). Nearly 1.7x less weight traffic per
   pass explains most of the gap, and that is a quality decision rather than a kernel one.
2. **Thinking budgets are not equal.** At "on" YASAKANI's default reasoning is far more verbose —
   `reasoning_tokens` 3,121 for `edit_jsonl` against this engine's ~191 at `medium` — so the ON column
   compares "thinking enabled at each engine's default", not equal effort.
3. **`edit_code` with thinking on is not a speed comparison for YASAKANI**: 6,713 reasoning tokens plus
   a 4.7 K-token answer overflow `max_tokens`, so all three runs truncate (`sim 0.4603`).

With thinking **off** this engine reproduces the expected text exactly on both cases; YASAKANI matches
`edit_jsonl` exactly and is one token off on `edit_code` (`sim 0.9998`). With thinking **on**, this
engine's own `edit_code` answer shifts by one token too, so the `exact` gate only means something on
the no-think path.

**Cross-checked against YASAKANI's own harness** (`yasakani bench --edit [--think] --json`, in-process,
so 3-5 % above the HTTP figures above):

| mode | `edit_code` | `edit_jsonl` | `edit_jsonl_long` |
| :--- | ---: | ---: | ---: |
| `bench --edit` (no think) | 2,078.1 | 2,267.3 | 2,092.1 |
| `bench --edit --think` | 904.5 | 1,765.1 | 1,102.4 |

**The number that matters is `tokens_per_pass: 49.56`** (131 passes, 98 wide, 6,493 tokens in
3.103 s → 23.7 ms/pass). This engine runs **28.7 tokens/pass at 23.9 ms/pass**. The pass times are
identical; the throughput gap is almost entirely *tokens per pass*, not pass efficiency:

* ours: 28.7 tok / 23.9 ms = 1,195 tok/s, moving ~19 GB of weights per pass (~795 GB/s)
* theirs: 49.6 tok / 23.7 ms = 2,092 tok/s, moving 11.5 GB per pass (~485 GB/s)

So YASAKANI is *less* byte-efficient here and still 1.7x faster, because it retires ~1.7x more tokens
per weight pass. **If this engine could emit 50 tokens per pass at its current 24 ms, it would land at
~2,060 tok/s** — the gap closes without touching a single GEMM.

That is blocked by a deliberate cap: `spec_max_batch = 32` and the comment at
[engine.zig:1823](../src/engine.zig#L1823) — "B = k + 1 must stay <= 32 so the verify uses the wide GEMV
path instead of the B>32 prefill GEMM path (measured 2x+ slower per pass, and it also changes the
greedy token stream)". The wide kernels cover 32 batch rows as `TILES_B=4` x 8, so B > 32 falls off a
cliff by construction.

**But the naive version of this was already tried and failed (§1.12).** Raising `spec_max_batch = 65`
merely *re-routes* the verify through the `cublasLt` prefill GEMMs: ~79 ms/pass, a diverging token
stream (different GEMM numerics) and 614 tok/s — reverted. So "raise the cap" on its own is a known
dead end; §1.12 closed with exactly the prescription this section reaches: a wide verify that reads the
weights once *while keeping the decode-path numerics* — i.e. extend the fused TC kernels to 64 batch
rows per weight tile rather than switching path. **That variant has not been tried.**

Two things keep the expectation honest:

* The stream divergence in §1.12 came from the `cublasLt` fallback, not from batch width. Per-token dot
  products are ordered by the per-warp k partition, and this session showed that widening the row tile
  leaves them bit-identical (prefill `TQ` 16 → 32 reproduced `a4ac54f14c9f11ed`), so a TILES_B extension
  has a plausible bit-exact path.
* The same session also showed the risk: `TQ = 64` with 8 warps lost 35 % to register pressure and
  occupancy. Doubling `TILES_B` in the wide GEMV doubles the per-thread accumulator, so this may hit the
  same wall.

Net: worth attempting, upside ~+70 % on the copy regime, but treat it as an untested hypothesis with a
known occupancy failure mode next door — not a measured win. §1.12's own numbers are also partly stale:
it recorded ~45 ms/pass at 630–650 tok/s, and Waves 20–22 have since halved the pass to ~24 ms at
1,195 tok/s.

**Probed before committing to it** (`tb8_probe.cu` includes the real `kernels_linear.cu`, so it times
the shipped kernel source; best of 30, one GEMV of the pass, 50 MB / 63 MB weight shapes):

| shape | shipped (`TILES_B=4`, B=32) | `TILES_B=8`, B=64 | gain in tok/s-of-pass |
| :--- | ---: | ---: | ---: |
| gate/up 17408x5120 (f4) | 0.054 ms, 924 GB/s | 0.080 ms, 626 GB/s | **1.36x** |
| down 5120x17408 (f4) | 0.063 ms, 799 GB/s | 0.098 ms, 512 GB/s | **1.28x** |
| q_proj 12288x5120 (fp8) | 0.045 ms, 1,407 GB/s | 0.069 ms, 912 GB/s | **1.30x** |
| o_proj 5120x6144 (fp8) | 0.029 ms, 1,075 GB/s | 0.052 ms, 609 GB/s | **1.13x** |

So the honest kernel-level expectation is **+13 to +36 % (median 1.29x), not 2x**: at B=64 the block
already loses ~35 % of its bandwidth (924 -> 626 GB/s), and the win comes only from amortising that
over twice the tokens. It also confirms these kernels are only partly weight-bound at B=32 — at B=16
the same shape runs 1,140 GB/s.

End-to-end that projects to somewhere between **+20 % and +70 %**, because only the weight traffic is
fixed: the three GEMM groups (~14.7 ms of the 23.9 ms pass) inflate ~1.29x to 19 ms, while the
B-dependent remainder (attention 4.0, GDN 1.5, launch/idle 3.1) may or may not scale. Pinning that
down requires the implementation, plus matching `TILES_B=8` attention/GDN kernels, graph tables for
B ≤ 64 and a bit-exactness pass — half a day to a day of work for a lever worth roughly +20–40 %.

**Implemented and rejected — the pass is not weight-bound.** Built it: `TILES_B=8` variants for the
NVFP4 and FP8 wide GEMV, the NVFP4 gate/up fusion and the lm_head, `TC_WIDE_MAX_B = 64`, the decode
attention launcher widened to 64, and `spec_max_batch = 64`. It works and the arithmetic holds up
(`edit_code`/`edit_jsonl` stay byte-exact, `a4ac54f14c9f11ed` / `53389e0aa10d55ed`), but:

| | shipped (B≤32) | wide (B≤64) | Δ |
| :--- | ---: | ---: | ---: |
| `edit_code` drafts/pass | 29.10 | 53.26 | +83 % |
| `edit_code` acceptance | 0.952 | **0.857** | −10 pt |
| `edit_code` tokens/pass | 28.71 | **46.62** | +62 % |
| `edit_code` pass | 23.9 ms | **39.0 ms** | **+63 %** |
| `edit_code` tok/s | 1,200 | 1,196 | **0 %** |
| `edit_jsonl` tok/s | 1,274 | 1,309 | +3 % |
| `code_ctx` tok/s | 1,139 | 1,056 | −7 % |

The pass time tracks the token count almost exactly, so the extra tokens buy nothing: the decode pass
is **not** weight-traffic-bound at B≈29, and the B-proportional work (GDN's sequential recurrence over
the batch, attention over more queries, the mma work, x traffic) fills in whatever the weight
amortisation saves. Acceptance also falls because the longer n-gram drafts are less often right, and
`natural`/`code_ctx` end up with a different stream. Reverted.

So the honest end state: the "leave B=32" cap is not the reason this engine is 1.75x slower per emitted
token than YASAKANI — widening it changes nothing. What differs is cost *per pass at the same token
count* (0.84 ms/token here vs 0.48 ms/token there), which points at the B-proportional work and at
YASAKANI's 11.5 GB of weights, not at the verify width.

**Does re-quantising the FP8 group to 4-bit buy the bytes back?** Measured per shape with
`fmt_probe.cu` (same shape both arms, shipped kernels, B=32):

| shape | FP8 | NVFP4 | time |
| :--- | ---: | ---: | ---: |
| q_proj 12288x5120 | 0.045 ms, 1,393 GB/s | 0.036 ms, 989 GB/s | **−21 %** |
| qkv 10240x5120 | 0.039 ms, 1,362 GB/s | 0.028 ms, 1,044 GB/s | **−27 %** |
| z_proj 6144x5120 | 0.027 ms, 1,163 GB/s | 0.029 ms, 614 GB/s | +7 % |
| o_proj 5120x6144 | 0.028 ms, 1,124 GB/s | 0.024 ms, 730 GB/s | −13 % |
| k/v 1024x5120 | 0.018 ms, 284 GB/s | 0.019 ms, 157 GB/s | +2 % |

Halving the bytes does **not** halve the time: a 4-bit run keeps only ~70 % of the FP8 bandwidth on
these shapes, and the two smallest ones regress because their ramp/tail is fixed. Summed over a layer
(full-attn: q+2kv+o = −10 %, GDN: qkv+z+out = −14 %), the 6.05 ms FP8 group would fall to ~5.3 ms —
**−3.5 % of the pass**, not the ~25 % the byte count suggests.

**So where is the remaining headroom?** The pass moves ~19 GB and takes 23.9 ms; at the 1,300 GB/s the
GEMMs individually reach, that traffic alone would be 14.6 ms. The other **9.3 ms is the entire
remaining ceiling (+64 % if it vanished)**, and it is spread thin: attention 4.0, GDN 1.5, the B=8
small-batch path 2.05, norm 0.3, launch/idle 3.07. That is why every single-lever attempt lands in the
1-3 % band — there is no concentrated inefficiency left, only a long tail.

Two of those tail items turned out to be misreadings, and both are now closed:

* **The B=8 small-batch path is not waste.** Shape logging plus a per-pass timeline
  (`bench/pass_timeline.py`) shows no small-batch GEMMs at all inside a copy pass — the `<8>`
  templates seen in an earlier profile belong to the **DFlash2 drafter**, which runs one 8-row forward
  (7 drafts + 1) only when the n-gram copy path does *not* fire. Legitimate work on the draft path,
  absent from the copy path.
* **The 38 % idle was a single pass.** A first read of the last delimited pass showed one 14.38 ms gap
  between `q38_set_pos` and `q38_embed_lookup`, which looked like a per-pass host stall. Measured per
  pass instead: every other pass has 0.5–1.5 ms of idle (2–3 %), and the 14.38 ms belongs to the final
  pass only (end-of-generation), i.e. a one-off, not a cost. Across a whole copy-path decode window the
  engine is 66–73 % busy, so there *is* inter-pass host work (sync, acceptance, draft, H2D) of order
  0.4 ms/token, but it is not 38 % of anything.

With those closed, the honest state is: **the pass is ~95 % kernel time inside a pass, there is no
concentrated waste, and the per-token cost is the kernels themselves** — 19 GB of weights plus
attention/GDN that scale with the batch.

---

### 1.27 Cross-engine round 2: vLLM 0.30 on the same NVFP4 checkpoint (corrected)

> **Correction, same day.** The first version of this section reported vLLM at 128 tok/s (MTP ×3)
> and 265 tok/s (n-gram ×8), and concluded a 9x decode gap. Both numbers were **my configuration,
> not vLLM's ceiling**: MTP ×3 caps a pass at 4 tokens, and an 8-token n-gram draft makes a 9-token
> pass, which falls outside vLLM's FP4 autotune buckets (1, 2, 4, 8, 16, 32, …) and logs
> `No tuned config covers fp4_gemm input_shapes=((9, …))`. Re-run at the bucket-aligned widths 16
> and 32, vLLM reaches 447 and 707–824 tok/s. **The 9x claim is withdrawn.** At comparable pass
> width the gap is 1.3–1.5x.

Same model file as this engine (`/opt/models/qwen38-27b-nvfp4`, modelopt `MIXED_PRECISION`: FP8
attention + NVFP4 MLP, 20.42 GiB), served by vLLM 0.30.0 from Unsloth Studio's engine venv (WSL
distro `Unsloth-Engines-91005ee7`). Protocol unchanged: `bench/e2e.py`, `yasakani_cases.json`,
greedy, each engine's own no-think switch, median of the warm runs. GPU clocks were sampled during
every arm: vLLM 2,992–3,007 MHz at 70–86 % util / 292–330 W; this engine 2,962–2,977 MHz at 99 % /
507–538 W.

| engine / spec | weights | ctx | `edit_code` | `edit_jsonl` | exact |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **llm-engine-5090** (copy path) | 19 GB | 256K Q4 | **1,146–1,250** | **1,184** | 3/3 |
| YASAKANI | 11.5 GB | 256K int8 | **1,957 / 2,048** | **2,187** | 0/3 (`sim .9998`) / 3/3 |
| vLLM · MTP ×3 | 20.4 GB | 16K | 128 / 140 | — | 3/3 |
| vLLM · n-gram ×8 | 20.4 GB | 16K | 265 | — | 0/2 (`sim .9993`) |
| vLLM · n-gram ×16 | 20.4 GB | 16K | **447** (401–493) | — | 0/2 (`sim .9981`) |
| vLLM · n-gram ×32 | 20.4 GB | 16K (`util .93`) | **707** (590–824) | — | 0/2 (`sim .9981`) |

This engine's own gated `bench5.py -n 5` on the same afternoon: `edit_code` **1,183.9** median
(mean 1,206, range 1,180–1,291), `edit_jsonl` **1,227.2** (mean 1,243), prefill 769 / 482 ms,
exact 5/5, cold 0. The e2e rows above are the same engine through HTTP: 1,146 in the first
session, 1,250 in the re-check. The ±9 % spread is why e2e numbers are quoted as ranges and the
gated bench5 figure is the headline.

**The pass decomposition, now at matched widths:**

| engine | tokens/pass | pass time | decode tok/s | note |
| :--- | ---: | ---: | ---: | :--- |
| YASAKANI | 49.56 | 23.7 ms | 2,092 | 11.5 GB weights |
| llm-engine-5090 | 28.71 | 23.6 ms | 1,216 | 19 GB weights; 164 steps, 4,545/4,772 accepted |
| vLLM · n-gram ×32 | 24.87 | 30.2 ms | 824 | 32-wide is the KV ceiling here |
| vLLM · n-gram ×16 | 14.19 | 29.5–31.7 ms | 447 | |
| vLLM · n-gram ×8 | 8.10–8.86 | ~30 ms | 265 | 9-token pass, outside autotune buckets |
| vLLM · MTP ×3 | 4.00 | 30.8 ms | 130 | acceptance 100 %, but 4 tokens per pass |

Two things follow, and the first one is the correction:

1. **vLLM's width is a config choice, and it scales almost linearly.** The same ~30 ms pass retires
   4, 9, 14, 25 tokens depending on the spec setting; throughput follows 130 → 265 → 447 → 824.
   Nothing in vLLM's kernels prevents a wide pass.
2. **At matched width, the remaining gap is pass cost, not width.** 24.9 tokens / 30.2 ms (vLLM)
   versus 28.7 / 23.6 ms (ours): 1.28x more time per pass and 1.15x fewer tokens, i.e. **~1.47x**.
   vLLM also runs at 70–86 % util where this engine runs at 99 %, so most of its extra pass time is
   inter-step scheduling/bookkeeping, not a slow kernel. That is the same shape of finding as
   §1.26, but the magnitude is 1.3–1.5x, not 9x.

**What the 9x mistake was.** MTP ×3 is vLLM's default *for this model*, and it is the single worst
configuration on a copy workload: acceptance is perfect (mean acceptance length 4.00) yet the pass
carries only 3 speculative tokens, and vLLM's own warning applies — `num_speculative_tokens > 1`
runs the MTP layer several times sequentially. The 8-token n-gram arm then landed on a 9-token
shape that misses every autotune bucket, adding a further penalty. Neither is a fair proxy for the
engine.

**Quality is not neutral at the wide settings.** n-gram ×16 and ×32 both change the greedy stream
(`gen 4,691` versus the expected `4,708`, `sim .9981`, exact 0/2). That is the same effect §1.12
recorded for our own B>32 path: widening the verify batch changes GEMM numerics. So the 824 tok/s
row is a *speed* ceiling, not a drop-in configuration.

**Prefill is still vLLM's win.** Cold-prefix TTFT for the 4,769-token `edit_code` prompt: vLLM
**0.562 s** (unique prefix, nonce system message) versus ours **0.77–0.82 s** warmed (bench5
prefill; 1.20 s if the card is still at idle clocks). Warm-prefix TTFT is not comparable (ours
0.103 s, vLLM 0.213 s). vLLM's first request after start also pays a one-time Triton JIT (~10 s).

**32 is the KV ceiling at this card and context.** vLLM's hybrid Mamba/attention cache costs
~0.2 GiB per speculative slot at 16K (`--mamba-cache-mode align` is forced by prefix caching), so
32-wide needs 6.74 GiB and fits only at `--gpu-memory-utilization 0.93`; 64-wide would need roughly
13 GiB and does not fit. This engine holds 256K in 6.18 GiB because its KV is Q4.

**Strata has no same-model row.** Its Qwen path supports **Qwen3.8-Flash-Next** (MoE) and
**Qwen3.6-35B-A3B**, not this `Qwen3_5ForConditionalGeneration` 27B hybrid. `strata models import
--plan` on the local `Qwen3.8-27B-UD-Q4_K_XL.gguf` answers, verbatim:

> `this model type is not supported by the Strata engine (add it as a Custom model API with
> llama-server instead); this is not a model size Strata knows.`

A Strata row would be a different model: its smallest Qwen3.8-Flash-Next pack is IQ2_XS at 68 GB
(39.2 GB RAM+VRAM, ~74 GB including drafter and vision). Comparing that to Qwen3.8-27B at 19 GB
would measure the model, not the engine.

**Reproduction notes (vLLM 0.30 on this box).** The venv needs four fixes, each of which failed
once:

1. `MAX_JOBS=1` — the FlashInfer JIT launched 10 parallel `nvcc` jobs and WSL's 30 GB OOM-killed
   them (`exit 137`).
2. `LIBRARY_PATH=/usr/lib/wsl/lib` — `libcuda.so` exists only there, and the venv's CUDA has no
   `lib64/stubs`; add `libcublas.so` → `libcublas.so.13` and `libcublasLt.so` → `libcublasLt.so.13`
   symlinks under `cuda/lib64`.
3. `--gpu-memory-utilization 0.91 --max-model-len 16384 --max-num-seqs 1` — at 256 `max_num_seqs`
   the Mamba cache (58 blocks) cannot cover graph capture; at 32K the KV cache does not fit.
4. `--compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32,64]}'` — the default 51 sizes
   cost 12 min of capture and ~2 GiB; 7 sizes capture in 5 s.

Command used for the widest arm (the 16-wide arm differs only in the spec JSON):

```
MAX_JOBS=1 LIBRARY_PATH=/usr/lib/wsl/lib \
vllm serve /opt/models/qwen38-27b-nvfp4 --served-model-name qwen3.8-27b \
  --max-model-len 16384 --gpu-memory-utilization 0.93 --max-num-seqs 1 \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32,64]}' \
  --speculative-config '{"method":"ngram","num_speculative_tokens":31,"prompt_lookup_max":32,"prompt_lookup_min":2}'
```

---

### 1.28 llama.cpp 0.9.0 on the same 27B: n-gram speculation gives 567/737 tok/s, the wide verify pass does not

Same model family, its usual container: Unsloth's `Qwen3.8-27B-UD-Q4_K_XL.gguf` (16.45 GB, Q4_K_M)
on Unsloth's Windows llama.cpp **0.9.0-dev (build 12347, `c2cf5f983`)**, CUDA `ggml-cuda.dll`,
`-c 16384 -ngl 99 -fa auto -np 1`, chat template `enable_thinking:false`. Live VRAM 19.5 GiB,
prefill 3,660–3,906 tok/s. Timings below are the server's own `slot print_timing` lines plus the
same `e2e.py` end-to-end probe, greedy, 2–3 runs.

| arm | `edit_code` | `edit_jsonl` | draft acceptance | mean len | exact |
| :--- | ---: | ---: | ---: | ---: | :--- |
| no speculation | **72** | **73** | — | — | 0/3 (`sim .9998`) |
| `--spec-type ngram-simple` | **567** (526–608) | **737** (662–812) | 0.897 / 0.929 | 44.08 / 45.60 | 0/2 (`sim .9998`) / 2/2 |
| `--spec-type ngram-map-k` | 564 | **88** | 0.897 / 0.365–0.399 | 44.81 / 12.14 | 0/2 / 2/2 |

Without speculation llama.cpp is a clean weight-bound decode: **13.7–14.0 ms/token** for 16.45 GB,
i.e. ~1.2 TB/s of effective weight traffic. With `ngram-simple` it retires **~47 tokens per pass**
(4,437 accepted over 44.08 mean len on `edit_code`; 2,765 over 45.60 on `edit_jsonl`), which is the
same width class as YASAKANI's 49.6. The problem is the pass: 7,712 ms for ~101 passes is **~77 ms**
on `edit_code` and 3,441 ms for ~61 passes is **~57 ms** on `edit_jsonl`, against **23.6 ms** for
this engine at 28.7 tokens and 23.7 ms for YASAKANI at 49.6.

So llama.cpp proves the width half of the thesis and disproves the "width is all of it" reading:
it has YASAKANI's width and less than half its throughput, because a 47-token verify pass moves
16.45 GB in 57–77 ms (214–289 GB/s effective) — the wide pass is **not** weight-bound. That is the
same wall §1.12/§1.24 hit from the other side: at B≈47 our own pass also inflates (39 ms), just
less than llama.cpp's does.

Two secondary findings:

* **The n-gram implementation is workload-specific.** `ngram-map-k` matches `edit_code` at 564 tok/s
  but collapses on `edit_jsonl` (88 tok/s, mean len 12.1, acceptance 0.37) where `ngram-simple`
  gets 737. llama.cpp's own `--spec-type` choice is as consequential as vLLM's width choice.
* **The fast arms are not exact.** `edit_code` at 567/564 tok/s is one token off (`sim .9998`,
  exact 0/2), the same batch-numerics effect recorded for vLLM's wide n-gram and our own B>32.
  `edit_jsonl` stays exact 2/2.

Cross-engine standings after this round (e2e, thinking off, warm runs; contexts and quants differ
and are listed):

| engine | weights | ctx | `edit_code` | `edit_jsonl` | exact (code / jsonl) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| llm-engine-5090 | 19 GB NVFP4/FP8 | 256K Q4 | **1,146–1,250** | **1,184** | 3/3 / 3/3 |
| YASAKANI | 11.5 GB `.yskn` | 256K int8 | **1,957–2,048** | **2,187** | 0/3 (`sim .9998`) / 3/3 |
| vLLM 0.30, n-gram ×32 | 20.4 GB (same file) | 16K | 707–824 | — | 0/2 (`sim .9981`) |
| llama.cpp 0.9, n-gram-simple | 16.45 GB Q4_K_M | 16K | 567 | 737 | 0/2 (`sim .9998`) / 2/2 |
| llama.cpp 0.9, no spec | 16.45 GB Q4_K_M | 16K | 72 | 73 | 0/3 (`sim .9998`) |
| vLLM 0.30, MTP ×3 | 20.4 GB | 16K | 128 | 140 | 3/3 / 3/3 |

Reproduction (the only llama.cpp-specific gotcha is that the model's MTP tensors are unused and
ignored by this build):

```
llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf -c 16384 -ngl 99 -fa auto \
  --alias qwen3.8-27b --chat-template-kwargs '{"enable_thinking":false}' \
  --spec-type ngram-simple --host 127.0.0.1 --port 38930 -np 1
```

---

### 1.29 External harness cross-check: `vllm bench serve` on random tokens, and what the headline means

The §1.27/§1.28 comparisons use this repo's `e2e.py` on copy tasks. To check that the numbers are
not an artifact of that harness, the same three servers were measured with **vLLM's own
`vllm bench serve`** (vLLM 0.30.0, the standard OpenAI-compatible load client) on a workload the
copy path cannot exploit: random token IDs, 1,024 input / 256 output, `--num-prompts 4
--request-rate 1 --max-concurrency 1 --num-warmups 2`, `--tokenizer /opt/models/qwen38-27b-nvfp4`
(without a local tokenizer the client tries to fetch `qwen3.8-27b` from HF and 401s). GPU clocks
2.94–3.0 GHz during all arms.

| server | mean TTFT | mean TPOT | output tok/s | note |
| :--- | ---: | ---: | ---: | :--- |
| llm-engine-5090 | 175–206 ms | **9.9 ms** | **86–101** | random tokens: n-gram/MTP copy path never fires |
| llama.cpp 0.9 (no spec) | 272–337 ms | **14.1 ms** | 63–71 | matches its own 13.7–14.0 ms/token |
| vLLM 0.30 (MTP ×3) | 119–166 ms | **8.9–16.5 ms** | 61–97 | MTP acceptance collapses to 1.5–3.7 on random |

**This is the context the headline needs.** On generic decode all three engines sit at **60–100
tok/s**; the 1,146–1,250 tok/s in §1.27 is the **copy/edit path** (n-gram exact-match takeover),
not generic generation. The engine's own workload table agrees: `natural` 120–132 tok/s,
`code_free` 236–259, `edit_code/jsonl` ~1,200. Any cross-engine claim has to name the workload, or
it is comparing three different things.

It also explains the speculative results from the other direction: vLLM's MTP (4 tokens/pass) and
llama.cpp's n-gram-simple (47 tokens/pass) both collapse here because there is nothing to match,
while the copy cases are exactly where their width pays.

A burst test shows the other end: 16 concurrent random requests to this engine (the default
`--request-rate inf`) give 115.8 output tok/s aggregate and 11.6 s mean TTFT — one request is
decoded at a time, so the queue, not the kernel, dominates. That is expected for a single-stream
engine and is not what the copy numbers measure.

**External harnesses, and what they are for** (status as of the Nov 2026 comparison):

| tool | scope | use it for |
| :--- | :--- | :--- |
| `vllm bench serve` (installed here) | any OpenAI-compatible server | TTFT/TPOT/ITL percentiles, goodput, datasets, request-rate/ concurrency sweeps |
| `vllm bench throughput` / `latency` | vLLM offline | engine-internal batch throughput and single-batch latency |
| SGLang `python -m sglang.benchmark.serving` | SGLang, vLLM, TRT-LLM, OpenAI routes | head-to-head with one client, goodput per SLO |
| GuideLLM (vLLM project) | any OpenAI server | SLO-driven saturation sweeps, HTML/CSV reports |
| AIPerf (NVIDIA, GenAI-Perf successor) | Dynamo/Triton, traces | agentic/multi-turn trace replay, dashboards |
| `inference-benchmarker` (Hugging Face) | Kubernetes/Slurm | Rust binary, preset workloads |
| `llama-bench` / `llama-batched-bench` (installed) | llama.cpp only | model-internal pp/tg curves, not a server |
| MLPerf Inference LoadGen | official | compliance-grade, heavy setup |

GenAI-Perf is being phased out in favour of AIPerf and LLMPerf is archived; old dashboards built
on either should be re-baselined on the same workload before comparing.

Commands used (base URLs differ per host: Ubuntu distro IP for this engine, Windows host IP for
llama.cpp, loopback for vLLM):

```
vllm bench serve --backend openai --base-url <url> --model qwen3.8-27b \
  --tokenizer /opt/models/qwen38-27b-nvfp4 \
  --dataset-name random --random-input-len 1024 --random-output-len 256 \
  --num-prompts 4 --num-warmups 2 --request-rate 1 --max-concurrency 1 \
  --metric-percentiles 50,99 --endpoint /v1/completions
```

Caveats: 4 prompts, one run per engine, random tokens (a decode-only stress, not a capacity
test); vLLM's MTP acceptance varies run to run on random data, hence the 61–97 tok/s range.

---

### 1.30 Clean-state audit: prefix cache inflated every e2e number; the ranking is unchanged

> Supersedes the e2e columns of §1.27/§1.28 (and the warm YASAKANI rows): those runs reused a
> prefix cache, so their TTFT was a cache hit, not a prefill. Decode-only numbers are unaffected.

Method: every request carries a unique nonce in the system message, so the server's prefix cache
cannot match. Same cases, same 4.7 K output, greedy, thinking off, clocks 2,962–2,977 MHz. Each
engine was measured cold (unique nonce), then warm (same nonce again), on the same process.

| engine | cold TTFT | warm TTFT | cold e2e | warm e2e | cache inflation |
| :--- | ---: | ---: | ---: | ---: | ---: |
| llm-engine-5090 | 910–935 ms | 72 ms | **985–999** | 1,214 | +23 % |
| YASAKANI | 1,021 ms | 86 ms | **1,477** | 2,099 | +42 % |
| vLLM 0.30 · n-gram ×32 | 508–1,381 ms | 92 ms | **654–770** | 839 | +9–28 % |
| llama.cpp 0.9 · n-gram-simple | 1,281 ms | 95 ms | **543** | 636 | +17 % |

(vLLM's first cold request paid a one-time Triton JIT: 1,381 ms; the second cold request 508 ms.)

**Clean copy ranking (4.8 K prompt → 4.7 K output):** YASAKANI 1,477 > this engine 985–999 >
vLLM 770 > llama.cpp 543. The order does not change, but the absolute numbers drop 9–42 % and the
gaps narrow: this engine is 1.3x vLLM (was 1.5x) and 1.8x llama.cpp (was 1.9x).

Decode itself is cache-independent, as it should be: this engine read 1,225–1,237 tok/s on the
nonce runs, matching its gated `bench5` 1,184–1,227 and the per-pass accounting (28.7 tokens /
23.6 ms). The cache moves TTFT only — 910 ms of prefill at 4.8 K, 72 ms on a hit.

**Long-context, unique prefix, 256 output (generic, so no copy path):**

| prompt tokens | this engine | llama.cpp | vLLM n-gram ×32 |
| :--- | ---: | ---: | ---: |
| 3.5 K | **115.8** tok/s, TTFT 804 ms | 74.7, TTFT 906 ms | 35.1, TTFT 397 ms |
| 12 K | **93.1**, TTFT 2,135 ms | 72.2, TTFT 2,977 ms | 35.9, TTFT 883 ms |
| 26 K | **65.6**, TTFT 6,053 ms | — (16 K ctx) | — (16 K ctx) |

So the answer to "what happens with more than a few KB" is two-sided:

* **Prefill** stays comfortable: 4.3–5.6 K tok/s on this engine out to 26 K (6.1 s for a 25.8 K
  prompt), and vLLM is fastest (8.8–11.7 K tok/s).
* **Generic decode degrades with context** on this engine: 116 → 93 → 66 tok/s from 3.5 K to 26 K,
  because attention/GDN work grows per pass. llama.cpp is flat (75 → 72) but starts lower; vLLM's
  wide n-gram collapses to 35 because it verifies 32 mostly-rejected drafts on every pass.
* The **copy path at 26 K is not measured here**. Its advantage is tokens per pass, and the
  per-pass attention cost at 26 K is the open question for a 256 K product claim.

Practical reading: the first turn of an agent session pays 0.9 s of prefill at 4.8 K; later turns
that share a prefix pay ~0.07 s. Both are worth reporting, but a "clean state" comparison must use
the cold column, and this section is that column.

---

### 1.31 Same-context test: 256K is not available to every engine on this card, and the long-copy lead changes hands

All four serve the **same Qwen3.8-27B** (`qwen3_5`): this engine and vLLM read the identical NVFP4/FP8
safetensors, llama.cpp a Q4_K_M GGUF, YASAKANI its `.yskn`. What is *not* identical on a 32 GB card
is how much context each can hold:

| engine | max ctx here | KV cost | evidence |
| :--- | ---: | :--- | :--- |
| llm-engine-5090 | **262,144** | 6.18 GiB Q4 | running config |
| YASAKANI | **262,144** | 5.5 GiB int8 | running config |
| llama.cpp 0.9 | **262,144** (q8_0 KV) | 27.6 GB total VRAM | `-c 262144 --cache-type-k q8_0 --cache-type-v q8_0` loaded |
| vLLM 0.30 | **~210,112** no spec / **~35,872** with 32-wide n-gram | fp8 KV | 256K fails: 8.33 GiB needed vs 6.73 available; at 210K with 32-wide: 12.16 GiB needed |

So "give everyone 256K" is not possible: vLLM stops at ~210K without speculation and ~36K with the
wide n-gram that made it competitive; llama.cpp reaches 256K only by quantising its KV cache. This
engine and YASAKANI hold 256K as shipped.

**Common 32K context, one ~22.3K-token prompt, 256 output, unique prefix (cold):**

| engine | max ctx | TTFT | decode |
| :--- | ---: | ---: | ---: |
| YASAKANI | 256K | 4,478 ms | **234.3 tok/s** |
| llm-engine-5090 | 256K | 5,308 ms | 69.5 |
| llama.cpp 0.9 | 256K (q8 KV) | 5,808 ms | 68.4 |
| vLLM 0.30 · n-gram ×32 | 32K (fp8) | 4,016 ms | **8.1** |

**Same ~15K-token synthetic copy task (300 JSONL lines, 256 output, cold):**

| engine | TTFT | decode |
| :--- | ---: | ---: |
| YASAKANI | 2,858 ms | **1,099.7** |
| vLLM 0.30 · n-gram ×32 | 1,570 ms | **1,065.5** |
| llm-engine-5090 | 2,813 ms | 567.7 |
| llama.cpp 0.9 · n-gram-simple | 3,821 ms | 480.9 |

Two conclusions, both uncomfortable for the earlier narrative:

1. **At long context the generic ranking changes.** YASAKANI (234 tok/s) is 3.4x this engine at 22K,
   because its drafter still fires on free text while the n-gram copy path does not. This engine and
   llama.cpp are level (~68–70), and vLLM's 32-wide n-gram collapses to 8 tok/s verifying drafts it
   almost never accepts at this context.
2. **The copy lead at 15K goes to YASAKANI and vLLM**, not to this engine: 1,100 / 1,066 vs 568.
   The 4.8K edit case still favours this engine (clean e2e 985–999 vs 770 / 543), but that lead is
   **not established at 15K or 26K**. The synthetic task also differs from `edit_code`; a real long
   edit case is still the missing measurement.

vLLM's 8.1 tok/s row is a spec-config artefact (`ngram ×32` on text with no matches), not vLLM's
kernel ceiling — its MTP ×3 arm read 61–97 tok/s on random text at 16K.

Caveats: one run per cell, cold prefix, 22–26K prompts; vLLM at fp8 KV vs the others' Q4/int8/q8;
the copy row uses a synthetic JSONL source, not the repo's `edit_code` case.

---

### 1.32 The 256K operating point: capacity is not speed

Capacity was established in §1.31 (ours/YASAKANI 262,144; llama 262,144 with q8 KV; vLLM ~210K
without speculation). This section asks what happens when the model actually has to use it.

**One ~154K-token prompt (153,965 tokens), 256 output, unique prefix, cold:**

| engine | ctx | TTFT | prefill tok/s | decode | total |
| :--- | ---: | ---: | ---: | ---: | ---: |
| YASAKANI | 256K | 52.6 s | 2.93 K | **172.3** | 54.1 s |
| vLLM 0.30 (no spec) | 210K | **45.4 s** | **3.39 K** | 48.1 | 50.7 s |
| llama.cpp 0.9 (q8 KV) | 256K | 87.5 s | 1.76 K | 47.9 | 93.0 s |
| llm-engine-5090 | 256K | 111.0 s | 1.39 K | **14.7** | 127.8 s |

**The copy path is what keeps this engine usable at length.** The same 154K context with a ~159K
verbatim-copy prompt (3,000 JSONL lines) reads:

| engine | TTFT | prefill tok/s | decode |
| :--- | ---: | ---: | ---: |
| llm-engine-5090 (copy path) | 112.2 s | 1.41 K | **195.5** |
| YASAKANI (copy prompt) | 54.9 s | 2.89 K | n/a — generated 12 tokens and stopped |

So the engine's generic decode at 154K is **13x slower than its own copy path** (14.7 vs 195.5) and
3–12x slower than the other engines' generic decode. Its prefill is the slowest of the four at this
length (1.39 K tok/s vs 1.76–3.39 K).

**At the actual 248K operating point** (248,053 tokens, 128 output, cold):

| engine | TTFT | prefill tok/s | decode | total |
| :--- | ---: | ---: | ---: | ---: |
| YASAKANI | 112.4 s | 2.21 K | **148.2** | 113.3 s |
| llama.cpp 0.9 (q8 KV) | 199.0 s | 1.25 K | 38.2 | 202.3 s |
| llm-engine-5090 | 260.1 s | 0.95 K | **10.5** | 272.2 s |
| vLLM | — | — | — | cannot serve 248K (210K ceiling) |

The shape is consistent: prefill falls 4–6 K (26K) → 1.39 K (154K) → 0.95 K tok/s (248K), and
decode falls 65.6 → 14.7 → 10.5 tok/s. This engine is last on both axes at the length the 256K
window is for.


Three things follow:

1. **"256K" is a capacity claim, not a speed claim.** At the length that uses the window, this
   engine is last on generic generation and prefill, and only the copy path is competitive.
2. **The long-context cost is in attention/prefill, not in weights.** A 154K prefill at 1.39 K tok/s
   versus 4–6 K tok/s at 4–26 K is superlinear in context, which is the classic attention/KV shape.
   Decode at 14.7 tok/s is ~68 ms per pass, i.e. one token per pass with attention dominating.
3. **The drafter does not fire on free text at length.** YASAKANI sustains 172 tok/s on the same
   prompt because its drafter still proposes; the n-gram copy path has nothing to copy. This is the
   same split §1.30 measured at 3.5–26K, amplified by context.

Caveats: one run per cell, cold, synthetic filler for the generic rows; YASAKANI's copy row is
invalid (12 tokens); vLLM at 210K is its ceiling, not 256K; vLLM here runs without speculation
because wide n-gram does not fit at this length.

---

### 1.11 Wave 19 (M5) — Tensor-Core Flash-Attention Prefill for Qwen3.8 Full-Attention Layers

`nsys` kernel profiling of a 19.3K-token prefill identified the long-context bottleneck:
`q38_full_attn_prefill_tiled_kernel` (the 16 full-attention layers) ran **5.6 s of the 8.0 s
prefill (72%)** — QK^T softmax and P·V were computed in **scalar FP32 per KV token**
(`warp_sum` dot + per-token `expf`) at ~5–10% of Tensor Core throughput. GDN linear-attention
prefill (`473 ms`) and the NVFP4/FP8 prefill GEMMs (`~1.1 s`, ~80% of the FP4 peak) were healthy.

New `q38_full_attn_prefill_tc_kernel` ([kernels_qwen38.cu](cuda/kernels_qwen38.cu)) — Blackwell
`mma.m16n8k16` FP16-in/FP32-accumulate flash attention with tile-level online softmax:

- grid `(24 heads, ceil(B/16))`, block 128 (4 warps); each warp owns a 64-dim slice and the
  four QK^T partials are combined through smem before softmax
- K tile staged in smem (Q4/FP8/BF16 dequant → FP16), V tile stored transposed for the PV B-fragment
- causal masking at tile granularity, one `expf` per score per 16-token tile (was one per token)
- the scalar tiled kernel is kept as the small-chunk fallback (`B < 32`)

| Workload (live `:8765` HTTP, warm clocks) | Wave 18 (`b8f2e62`) | **Wave 19** | Δ |
| :--- | ---: | ---: | ---: |
| Prefill `5,213` tok | `1,306.7 ms` (`3,973 tok/s`, W13) | **`950 ms` (`5,489 tok/s`)** | **+38%** |
| Prefill `19,284` tok | `8,422 ms` (`2,290 tok/s`) | **`4,617 ms` (`4,177 tok/s`)** | **−45% (`1.82×`)** |
| Needle recall (19.3K, code `7391`) | 2/2 | **2/2 PASS** | — |
| Decode (Natural/Code/Stoch) | — | unchanged (decode kernels untouched) | — |

Standalone `generate` A/B (same warm-clock protocol): `3,454`→`959 ms`, `6,774`→`1,643 ms`
(`2,398 → 1,643`, −31%), `11,598`→`2,847 ms` (`4,039 → 2,847`, −30%), `19,285`→`5,464 ms`
(`8,873 → 5,464`, −38%).

**Measurement note**: the RTX 5090 drops to ~645 MHz SM after a few idle minutes under WSL2;
the first prefill after idle runs ~4–5× slower (cold `19.3K` ≈ `28 s`). All A/B numbers above
use warm clocks (2nd rep / post-warmup); lock clocks with `nvidia-smi -lgc` when re-measuring.

---

## 2. Wave-by-Wave Performance Engineering Changelog (What We Built)

Every major optimization committed to `main`, with its exact engineering mechanism and commit hash:

### Foundation & Multimodal (`3773f83` → `6214197`)
- **Clean-Room Blackwell `sm_120a` CUDA + Zig Core**: Zero external framework overhead (no PyTorch/vLLM/Python in the hot path); single contiguous `GpuArena` (`cudaMalloc`), `ld.global.nc.L1::no_allocate.L2::256B` 128-bit streaming weight loads, Blackwell PTX `cvt.rn.f16x2.e2m1x2` / `cvt.rn.f16x2.e4m3x2` hardware dequantization, and CUDA Graph capture for `B=1` decode & `B=2..8` speculative verify.
- **Native Zero-Standby Vision/Video (`3773f83`, `6214197`)**: 27-layer Qwen3.8 ViT (image + timestamped video with interleaved 3D M-RoPE) and 23-layer Inkling-2 ViT lazy-load on demand (`~0.11s` warm) and release back to `0 VRAM` standby.
- **Lossless Native MTP + SuffixDecoding (`9163a61`)**: O(1) 4-gram hash-chain longest-suffix matcher (NeurIPS 2025 SuffixDecoding) + graphed NVFP4 MTP + 2-launch 48-layer GDN state snapshot/replay rollback (`<0.35 ms`).

### Wave 4–5: Multi-Model Router, Blackwell Tensor Core Decode & PDL (`8e30a5a`, `cafd609`, `c9b7834`)
- **2-Plane Built-In Multi-Model Router + `/ui` (`8e30a5a`)**: Lock-free `<1 ms` control plane + dedicated single GPU worker thread, model-affinity scheduling with anti-starvation aging, pre-flight VRAM guard, `POSIX_FADV_DONTNEED` page-cache reclamation (eliminates 19 GiB WSL2 RAM bloat), and Simultaneous Dual-Model Co-Residency with async PCIe double-buffered layer offload (`~53 tok/s` Qwen3.8 at 28L offload).
- **Blackwell TC (`mma.m16n8k16`) & PDL Overlap (`c9b7834`)**: Zero-shuffle 64B TC decode for `B=2..32`, Blackwell Programmatic Dependent Launch (`griddepcontrol.wait` / `launch_dependents`), `B=1` FP8 unembed, Inkling-2 L2-cached compact active-expert MoE, and confidence-cutoff DSpark (`th=0.45`).

### Wave 6: `KRAFTON/Raon-1-mini` Blackwell Engine (`10af4ab`, `86475ba`)
- **Clean-Room 25L Raon-1-Mini Engine**: 4-stream `Raon_mHC` (exact Helmert `Q[4,3]` manifold chart), 18-layer Raon Delta Attention (RDA, 160-CTA recurrent kernel + all-18-layer GPU rollback), 7-layer NoPE Gated Absorbed MLA (`576 B/tok` latent KV cache!), Layer 0 dense SiTU-GLU + 24L 128-Expert Top-6 MoE + Shared Expert.
- **Dynamic CUDA-Graph Parameters (`86475ba`)**: Built-in `reasoning_effort_steering` (`layers 12,14,16,18,20`) and GPU `presence_penalty` injected via device config pointer (`d_dyn_cfg`) so CUDA Graphs never re-capture when effort/penalty changes.

### Wave 7–9: Prefill & Prefix Cache Breakthroughs (`16ac2f7`, `568e398`, `607540b`)
- **Wave 7/7.5 (`16ac2f7`)**: `512`-token `TILE=8` GPU-grouped MoE prefill, prompt-end prefix checkpoints (hitting both repeated prompts AND multi-turn follow-ups), GPU-resident KV reuse (`0 ms` D2H/H2D on same slot), and delta checkpoints.
- **Wave 8 (`568e398`)**: **24× Tiled Flash Attention Prefill** for both Inkling-2-Mini and Qwen3.8-27B, Inkling-2 SWA ring delta cache, and 1-Graph fused MTP.
- **Wave 9 (`607540b`)**: **Tensor Core NVFP4 MoE** (`2.06×` faster 4K prefill on Inkling-2-Mini), **384-CTA 2-Sync GDN Prefill** (hoisting Q/K L2-norm + decay/beta out of the recurrent loop and halving per-token `__syncthreads()` from 4 → 2), and vectorized FP8/NVFP4 dequant (`+26%` Qwen3.8 4K prefill).

### Wave 10C–11: Unified 5-Layer Blackwell DFlash2 & Kernel Fusions (`6cecb92`, `a08e067`)
- **Unified 5L Block-Diffusion DFlash2 (`6cecb92`)**: Single clean-room CUDA+Zig runtime ([kernels_dflash2.cu](cuda/kernels_dflash2.cu), [dflash2.zig](src/dflash2.zig)) supporting Qwen3.8 & Raon-1 DFlash2 checkpoints: row-wise FP8 weights (`0.61 GiB` VRAM), Fused FP8 Gate/Up SwiGLU TC, 2-tap grouped dynamic causal conv, bidirectional 2048-ring SWA attention, and **0-VRAM Mapped Host Codebooks** for the bilinear rank-256 `CandidateSelector` (`<25 µs` on GPU).
- **Wave 11 (`a08e067`)**:
  - **cuBLAS Tensor Core DFlash2 Prefill Commit** (`64×` less HBM traffic during prefill → Qwen3.8 Code E2E `286.2 → 328.1 tok/s`, 4K prefill `2,172 → 2,083 ms`)
  - **Fused FP8 QKV TC**, **Adaptive 1-Graph Fused DFlash2+Verify (`B=8`)**, and **CUDA-Graphed DFlash2 Commit**
  - **Inkling-2 `L20..23` MXFP8 Tensor Core MoE** + `min_match=8` SuffixDecoding (`Code 419.6 → 462.0 tok/s`, Turn-2 `160.6 ms`)

### Wave 12: Official `Raon-1-mini-nvfp4` 256K + Dynamic Profiles + Windows High-DPI App (`da84576` → `4d2636f`)
- **Official ModelOpt NVFP4 128E MoE + Native MXFP8 `lm_head` (`da84576`)**:
  - Added `model.safetensors.index.json` multi-shard loader (`max_shards = 64`) in [safetensors.zig](src/safetensors.zig)
  - Blackwell `sm_120a` NVFP4 MoE kernels (`B=1`, `B=2..8` compact active-expert, `B>8` TC MMA) + native UE8M0 MXFP8 `lm_head`
  - **Adaptive 1-Graph Fused 5L DFlash2 + Verify (`B=8`) + Graphed Commit + Cooldown** (`ema < 2.25` switches seamlessly to `3.48 ms` `B=1` while keeping DFlash2 KV ring synced) → **256K full native context** in **`20.3 GiB` VRAM (`11.5 GiB` free)** at **`320.7 tok/s` Natural / `524.8 tok/s` HTTP Code (`680.5 tok/s` CLI)**!
- **Dynamic `@<quant>-<ctx>` Profile Routing (`97c32b4`)**: Single router exposes all `(Model × WeightQuant × Context × KVQuant)` profiles via `<base>@<opt>-...` (e.g. `raon-1-mini-nvfp4@bf16-256k`, `qwen3.8-27b@fp8-128k`, `inkling-2-mini@exact-fp8-128k`) with zero extra slot bloat.
- **Qwen3.8 ChatML Official `reasoning_effort` Fix & Tuned Defaults (`9a754a9`, `837cc87`)**: Emits Qwen3.8's exact `low`/`xhigh` official system instructions over HTTP and aligns default efforts (`inkling-2-mini=high`, `qwen3.8-27b=medium`, `raon-1-mini-nvfp4=high`, `raon-1-mini=medium`).
- **Windows Native Control Center (`5dfe70b`, `140652e`)**: Self-contained `LLMEngine5090.exe` with Per-Monitor V2 High-DPI scaling, Windows 11 dark title bar, ClearType `Pretendard`/`Malgun Gothic` typography, rounded VRAM telemetry, and 4-model quick switching.

### Wave 13–18: Native `cublasLt` Prefill, Fused NVFP4 MoE, LRU Prefix Cache & Fast Profile Re-Init (`c7d9bc1`, `9b21cba`, `d29b7b9`, `57e7e72`, `dc1f9cf`)
- **Wave 13 (M3) (`c7d9bc1`)**: CUDA 13.3 native `cublasLt` Blackwell block-scaled prefill GEMM at FP4 `1,278 TFLOPS` + FP8 `589 TFLOPS` → Qwen3.8-27B 4K prefill **`2,083 → 1,031 ms` (`2.02×`)**, Raon-1-Mini NVFP4 `5,897` tok @ **`3,601 tok/s`**, Inkling-2-Mini FP8 `9,100` tok @ **`2,742 tok/s`**; all Needle **2/2 PASS** (see §1.6).
- **Wave 15 (M2-A) (`9b21cba`)**: Raon-1 NVFP4 `B=1` fused shared+routed MoE + `B=2..8` active-expert grouped `w2` → Code **`524.8 → 584.2 tok/s` (+11.3%)**, Stoch **`286.7 → 319.8 tok/s` (+11.6%)**, Turn-2 **`38.8 ms`** (`5,896` cached); draft-only NVFP4 `lm_head` (M2-B) measured **−2.6%** and reverted to keep the exact MXFP8 `lm_head` (see §1.7).
- **Wave 16 (M4-A & M4-B) (`d29b7b9`)**: Qwen3.8 8-slot Host-RAM LRU prefix KV+GDN+DFlash2 cache — interleaved multi-session Turn-2 **`242.0 ms` / `4,040` cached** and **`290.2 ms` / `5,086` cached** (`0` extra VRAM) — plus GPU-resident `d_mask_embed` (`10 KB`) so every DFlash2 draft step reads the 7 mask noise rows from L2/VRAM instead of PCIe host-pinned `mask_token_id` (see §1.8).
- **Wave 18-3 (M1) (`57e7e72`)**: Weight-keep fast KV/ctx profile re-init → `Inkling-2 @q4-512k ↔ @fp8-256k` in **`163–238 ms`** (vs `18.9 s` cold reload, **80–116×**), `Raon-1 NVFP4 @fp8-256k ↔ @bf16-128k/256k` in **`1,155–1,383 ms`** (vs `25.4 s`, **18–22×**), `0` VRAM leak (see §1.9).
- **3-Model Official Chat Template Parity (`57e7e72`, `dc1f9cf`)**: multi-turn `reasoning_content` preserved on `Inkling-2-Mini` / `Qwen3.8-27B` / `Raon-1-Mini`; Qwen3.8 XML `tool_calls` re-serialization fix, per-line `<tools>` + `<IMPORTANT>`, consecutive `tool` response grouping; multimodal parity; Raon-1 `16 MiB` `scratch` buffer; official `temperature=1.0` defaults — **`3/3` multi-turn recall PASS** (see §1.10).
- **Wave 19 (M5)**: Qwen3.8 full-attention prefill rewritten as Blackwell `mma.m16n8k16` flash attention (`q38_full_attn_prefill_tc_kernel`) — the 16 full-attention layers alone had accounted for `5.6 s` of an `8.0 s` 19.3K prefill at scalar FP32 rates. Live HTTP: `19,284` tok prefill **`8,035 → 4,617 ms` (`2,402 → 4,177 tok/s`, `1.74×`)** and `5,213` tok **`1,307 → 950 ms` (`+38%`)**, needle `7391` **2/2 PASS**, decode unchanged (see §1.11).
- **Wave 19 (M5)**: `q38_full_attn_prefill_tc_kernel` — Blackwell `mma.m16n8k16` FP16/FP32-accumulate flash-attention prefill for Qwen3.8's 16 full-attention layers (tile-level online softmax, 4-warp 64-dim slices, smem K/V staging) replacing the scalar-FP32 per-token kernel that was 72% of a 19.3K prefill → **19.3K prefill `8,422 → 4,617 ms` (`2,290 → 4,177 tok/s`, −45%)** and **5.2K `1,306.7 → 950 ms` (`3,973 → 5,489 tok/s`)**, Needle 2/2 (see §1.11).
- **Wave 21**: wide `B=9..32` GEMV kernels (`linear_nvfp4_tc_wide`, `linear_fp8_tc_wide`, `fused_nvfp4_gate_up_swiglu_tc_wide`) rebuilt as **32 rows/block with two row groups per warp**, so one `x` fragment serves 32 rows instead of 16 — the same kernel was at `455 GB/s` against a `1,711 GB/s` streaming ceiling purely from re-reading activations (bit-identical results, verified byte-for-byte) → wide GEMV **`2.60 → 0.97 ms` (`2.69×`)**, live `edit_code` **`981.6 → 1,048.0 tok/s` (+6.8%)**, `edit_jsonl` **`1,006.4 → 1,086.2 tok/s` (+7.9%)**, exact **5/5** (see §1.14).
- **Wave 22**: the GDN `in_proj_a/b` bf16 GEMV (`[48, 5120]`, 96 launches/pass) exposed only 192 warps, so it ran at `~16 GB/s` — 0.26% of the pass's bytes taking 10% of its time. Partitioning the **token** axis (one warp per `(row, token)`, grid `(N, ceil(B/4))`, same lane-strided k and `warp_sum`) gives 1,536 warps with **bit-identical** results → `30.7 → 7.45 µs/call`, `2.84 → 0.48 ms/pass`, live `edit_code` **`1,048.0 → 1,163.3 tok/s` (+11.0%)**, `edit_jsonl` **`1,086.2 → 1,215.7 (+11.9%)`**, natural `B≤8` **`165 → 173 tok/s`**, exact **5/5** (see §1.16).

---

## 3. Optimization Roadmap Status

**Completed & verified (Waves 13–18)** — measured results in §1.6–1.10:

| Wave | Delivered | Verified Gain |
| :--- | :--- | :--- |
| **Wave 13 (M3)** `c7d9bc1` | CUDA 13.3 Native `cublasLt` FP4 (`1,278 TFLOPS`) / FP8 (`589 TFLOPS`) Prefill GEMM | Qwen3.8 4K prefill **`2.02×` faster** (`2,083 → 1,031 ms`) |
| **Wave 15 (M2-A)** `9b21cba` | Raon-1 NVFP4 `B=1` Fused Shared+Routed MoE + `B=2..8` Grouped `w2` (M2-B draft NVFP4 `lm_head` reverted) | Code **+11.3%** (`524.8 → 584.2 t/s`), Stoch **+11.6%** |
| **Wave 16 (M4)** `d29b7b9` / `b8f2e62` | Qwen3.8 8-Slot Host-RAM LRU Prefix Cache + GPU `d_mask_embed` | Interleaved Turn-2 **`242.0 ms`** (`0` extra VRAM) · Qwen3.8 Code **`391.8 t/s` (+19.5%)** / Natural **`173.1 t/s` (+11.7%)** |
| **Wave 18-3 (M1)** `57e7e72` | Weight-Keep Fast KV/Ctx Profile Re-Init | `@quant-ctx` switch **`18.9 s → 163–238 ms`** (Inkling-2) / **`25.4 s → 1.15–1.38 s`** (Raon-1) |
| **Parity** `57e7e72`/`dc1f9cf` | 3-Model Official Chat Template Parity | **`3/3`** multi-turn recall PASS |

**Next (active)**:

| Wave | Target Optimization | Expected Gain |
| :--- | :--- | :--- |
| **Wave 14** | Chunkwise Parallel WY Tensor Core Recurrence (GDN 48L + RDA 18L) | 8K–64K Prefill **additional 2×** |
| **Wave 17** | Inkling-2 CUDA 13.3 Conditional Graph Zero-Sync DSpark + `mxf4nvf4` MoE | Decode **`+15–20%`** (`~540 t/s` Code) |

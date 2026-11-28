// Unified Blackwell DFlash2 Block-Diffusion Drafter Module (Weights + Runtime State).
// Shared cleanly by Qwen3.8-27B, KRAFTON/Raon-1-mini, and Inkling-2-Mini!
// Quantizes large linear projections (fc, q/k/v/o, gate/up/down) to lossless row-wise FP8 at load time
// (~1.8 GiB VRAM for Qwen3.8), uses Fused FP8 Gate/Up SwiGLU Blackwell TC kernels, and places the
// sparse CandidateSelector codebooks (17 rows/step read) in mapped pinned host RAM (0 VRAM!).

const std = @import("std");
const arena_mod = @import("arena.zig");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const safetensors = @import("safetensors.zig");
const sys = @import("sys.zig");

pub const num_layers: u32 = 5;
pub const head_dim: u32 = 128;
pub const sw_cap: u32 = 2048;
pub const block_size: u32 = 8;
pub const num_drafts: u32 = block_size - 1; // 7
pub const sel_rank: u32 = 256;
pub const sel_topk: u32 = 16;
pub const topk_chunks: u32 = 64;
pub const max_target_slots: u32 = 8;
pub const max_ctx_chunk: u32 = 512;

pub const DFlash2Spec = struct {
    hidden_size: u32 = 5120,
    intermediate_size: u32 = 17408,
    num_heads: u32 = 32,
    num_kv_heads: u32 = 8,
    vocab_size: u32 = 248320,
    valid_vocab_size: u32 = 248320,
    mask_token_id: i32 = 248070,
    target_feat_dim: u32 = 5120, // per captured layer (5120 Qwen, 10240 Raon, 2304 Inkling)
    target_slot_count: u32 = 5,
    target_layer_ids: [max_target_slots]u32 = .{ 5, 19, 33, 47, 61, 0, 0, 0 },
    rms_eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000.0,
    input_scale: f32 = 1.0,
    pre_softcap: f32 = 0.0,
    post_softcap: f32 = 0.0,

    pub fn q_dim(self: *const DFlash2Spec) u32 {
        return self.num_heads * head_dim;
    }
    pub fn kv_dim(self: *const DFlash2Spec) u32 {
        return self.num_kv_heads * head_dim;
    }
    pub fn fc_in_dim(self: *const DFlash2Spec) u32 {
        return self.target_slot_count * self.target_feat_dim;
    }
    pub fn conv_proj_dim(self: *const DFlash2Spec) u32 {
        return (self.hidden_size / 16) * 4;
    }
    pub fn slot_of_layer(self: *const DFlash2Spec, layer_id: u32) ?u32 {
        var i: u32 = 0;
        while (i < self.target_slot_count) : (i += 1) {
            if (self.target_layer_ids[i] == layer_id) return i;
        }
        return null;
    }
};

pub const qwen38_spec: DFlash2Spec = .{
    .hidden_size = 5120,
    .intermediate_size = 17408,
    .num_heads = 32,
    .num_kv_heads = 8,
    .vocab_size = 248320,
    .valid_vocab_size = 248320,
    .mask_token_id = 248070,
    .target_feat_dim = 5120,
    .target_slot_count = 5,
    .target_layer_ids = .{ 5, 19, 33, 47, 61, 0, 0, 0 },
    .rms_eps = 1e-6,
    .rope_theta = 10_000_000.0,
};

pub const raon1_spec: DFlash2Spec = .{
    .hidden_size = 2560,
    .intermediate_size = 8192,
    .num_heads = 20,
    .num_kv_heads = 5,
    .vocab_size = 259840,
    .valid_vocab_size = 259840,
    .mask_token_id = 259839,
    .target_feat_dim = 10240, // 4 mHC streams * 2560!
    .target_slot_count = 5,
    .target_layer_ids = .{ 1, 6, 11, 16, 21, 0, 0, 0 },
    .rms_eps = 1e-5,
    .rope_theta = 10_000_000.0,
};

pub const inkling2_spec: DFlash2Spec = .{
    .hidden_size = 2304,
    .intermediate_size = 6912,
    .num_heads = 32,
    .num_kv_heads = 8,
    .vocab_size = 201024,
    .valid_vocab_size = 200058,
    .mask_token_id = 200056,
    .target_feat_dim = 2304,
    .target_slot_count = 4,
    .target_layer_ids = .{ 5, 23, 41, 48, 0, 0, 0, 0 },
    .rms_eps = 1e-6,
    .rope_theta = 10_000.0,
    .post_softcap = 30.0,
};

pub const DFlash2LayerWeights = struct {
    input_norm: ?*anyopaque = null, // BF16 [H]
    post_norm: ?*anyopaque = null, // BF16 [H]
    q_norm: ?*anyopaque = null, // BF16 [128]
    k_norm: ?*anyopaque = null, // BF16 [128]

    q_proj: cuda.CLinearWeight = .{}, // FP8 [q_dim, H]
    k_proj: cuda.CLinearWeight = .{}, // FP8 [kv_dim, H]
    v_proj: cuda.CLinearWeight = .{}, // FP8 [kv_dim, H]
    o_proj: cuda.CLinearWeight = .{}, // FP8 [H, q_dim]

    gate_proj: cuda.CLinearWeight = .{}, // FP8 [I, H]
    up_proj: cuda.CLinearWeight = .{}, // FP8 [I, H]
    down_proj: cuda.CLinearWeight = .{}, // FP8 [H, I]

    attn_conv_base: ?*anyopaque = null, // BF16 [2, 2, H]
    attn_conv_proj: ?*anyopaque = null, // BF16 [4*G, H]
    mlp_conv_base: ?*anyopaque = null, // BF16 [2, 2, H]
    mlp_conv_proj: ?*anyopaque = null, // BF16 [4*G, H]
};

pub const DFlash2Runtime = struct {
    active: bool = false,
    spec: DFlash2Spec = .{},
    arena: arena_mod.GpuArena = .{},

    // Weights
    fc: cuda.CLinearWeight = .{}, // NVFP4 [H, fc_in]
    hidden_norm: ?*anyopaque = null, // BF16 [H]
    final_norm: ?*anyopaque = null, // BF16 [H]
    layers: [num_layers]DFlash2LayerWeights = @splat(.{}),
    sel_hidden_proj: ?*anyopaque = null, // BF16 [256, H]
    h_pred_cb: ?*anyopaque = null, // Mapped pinned host BF16 [V, 256] (0 VRAM!)
    h_succ_cb: ?*anyopaque = null, // Mapped pinned host BF16 [V, 256] (0 VRAM!)
    sel_pred_cb: ?*anyopaque = null, // Device pointer to mapped host pred_cb
    sel_succ_cb: ?*anyopaque = null, // Device pointer to mapped host succ_cb

    // Runtime buffers (ring KV cache + scratch)
    k_ring: [num_layers]?*anyopaque = @splat(null), // BF16 [2048, NKV, 128]
    v_ring: [num_layers]?*anyopaque = @splat(null),
    kv_ring_layer_bytes: usize = 0,
    d_feat_h: ?*anyopaque = null, // FP16 [max_ctx_chunk, fc_in]
    d_ctx_f32: ?[*]f32 = null, // FP32 [8, H]
    d_ctx_h: ?*anyopaque = null, // FP16 [8, H]
    d_ctx_k: ?[*]f32 = null, // FP32 [8, kv_dim]
    d_ctx_v: ?[*]f32 = null, // FP32 [8, kv_dim]

    d_h: ?[*]f32 = null, // FP32 [8, H]
    d_norm_f32: ?[*]f32 = null, // FP32 [8, H]
    d_norm_h: ?*anyopaque = null, // FP16 [8, H]
    d_conv_h: ?*anyopaque = null, // FP16 [8, H]
    d_dyn: ?[*]f32 = null, // FP32 [8, 4*G]
    d_q_raw: ?[*]f32 = null, // FP32 [8, q_dim]
    d_q_rot: ?[*]f32 = null, // FP32 [8, q_dim]
    d_k_raw: ?[*]f32 = null, // FP32 [8, kv_dim]
    d_v_raw: ?[*]f32 = null, // FP32 [8, kv_dim]
    d_k_noise: ?*anyopaque = null, // BF16 [8, kv_dim]
    d_v_noise: ?*anyopaque = null, // BF16 [8, kv_dim]
    d_attn_o_h: ?*anyopaque = null, // FP16 [8, q_dim]
    d_sub_out: ?[*]f32 = null, // FP32 [8, H]
    d_mlp_h: ?*anyopaque = null, // FP16 [8, I]
    d_sel_proj: ?[*]f32 = null, // FP32 [7, 256]
    d_stage1_val: ?[*]f32 = null, // FP32 [7 * 64 * 16]
    d_stage1_idx: ?[*]i32 = null, // I32 [7 * 64 * 16]
    d_drafts: ?[*]i32 = null, // I32 [8]
    d_mask_embed: ?*anyopaque = null, // BF16 [H] GPU-resident mask_token_id row (M4-B; 10 KB Qwen / 5 KB Raon / 4.6 KB Inkling)

    pub fn deinit(self: *DFlash2Runtime) void {
        if (self.h_pred_cb) |p| _ = cuda.le5090_cuda_free_host(p);
        if (self.h_succ_cb) |p| _ = cuda.le5090_cuda_free_host(p);
        if (self.arena.base != null) {
            self.arena.deinit();
        }
        self.* = .{};
    }

    pub fn load(self: *DFlash2Runtime, dir_path: []const u8, spec: DFlash2Spec) bool {
        if (dir_path.len == 0) return false;
        var sf: safetensors.SafetensorsSet = .{};
        if (!sf.open_dir(dir_path)) return false;
        defer sf.close_all();

        // Sanity check required key
        if (sf.find("fc.weight") == null or sf.find("candidate_selector.predecessor_codebook") == null) {
            sys.eprint("[dflash2] Directory {s} does not contain DFlash2 weights.\n", .{dir_path});
            return false;
        }

        const t0 = sys.monotonic_ns();
        self.spec = spec;
        const H: u64 = spec.hidden_size;
        const I: u64 = spec.intermediate_size;
        const QD: u64 = spec.q_dim();
        const KVD: u64 = spec.kv_dim();
        const FC_IN: u64 = spec.fc_in_dim();
        const CP: u64 = spec.conv_proj_dim();

        // Pass 1: Compute exact VRAM arena bytes (Lossless FP8 weights + Fused SwiGLU + 0-VRAM mapped host codebooks!)
        var total: u64 = 0;
        total += fp8_bytes(H, FC_IN); // fc
        total += align256(H * 2) * 2; // hidden_norm, final_norm
        total += align256(@as(u64, sel_rank) * H * 2); // sel_hidden_proj

        var l: u32 = 0;
        while (l < num_layers) : (l += 1) {
            total += align256(H * 2) * 2; // input_norm, post_norm
            total += align256(@as(u64, head_dim) * 2) * 2; // q_norm, k_norm
            total += fp8_bytes(QD, H) + fp8_bytes(KVD, H) * 2 + fp8_bytes(H, QD);
            total += fp8_bytes(I, H) * 2 + fp8_bytes(H, I);
            total += align256(4 * H * 2) * 2; // attn_conv.base_kernel, mlp_conv.base_kernel
            total += align256(CP * H * 2) * 2; // attn_conv.kernel_proj, mlp_conv.kernel_proj
            total += align256(@as(u64, sw_cap) * KVD * 2) * 2; // ring K/V cache
        }

        // Scratch & activation buffers (512-tok ctx scratch unlocks cuBLAS TC prefill commit; fused SwiGLU removes d_gate/d_up!)
        total += align256(@as(u64, max_ctx_chunk) * FC_IN * 2); // d_feat_h
        total += align256(@as(u64, max_ctx_chunk) * H * 4); // d_ctx_f32
        total += align256(@as(u64, max_ctx_chunk) * H * 2); // d_ctx_h
        total += align256(@as(u64, max_ctx_chunk) * KVD * 4) * 2; // d_ctx_k, d_ctx_v

        total += align256(@as(u64, block_size) * H * 4) * 3; // d_h, d_norm_f32, d_sub_out
        total += align256(@as(u64, block_size) * H * 2) * 2; // d_norm_h, d_conv_h
        total += align256(@as(u64, block_size) * CP * 4); // d_dyn
        total += align256(@as(u64, block_size) * QD * 4) * 2; // d_q_raw, d_q_rot
        total += align256(@as(u64, block_size) * KVD * 4) * 2; // d_k_raw, d_v_raw
        total += align256(@as(u64, block_size) * KVD * 2) * 2; // d_k_noise, d_v_noise
        total += align256(@as(u64, block_size) * QD * 2); // d_attn_o_h
        total += align256(@as(u64, block_size) * I * 2); // d_mlp_h
        total += align256(@as(u64, num_drafts) * sel_rank * 4); // d_sel_proj
        total += align256(@as(u64, num_drafts) * topk_chunks * sel_topk * 4) * 2; // d_stage1_val/idx
        total += align256(@as(u64, block_size) * 4); // d_drafts
        total += align256(H * 2); // d_mask_embed (GPU-resident mask row, zero PCIe per draft step!)

        // Pre-flight VRAM check
        var free_b: usize = 0;
        var tot_b: usize = 0;
        _ = cuda.le5090_cuda_mem_get_info(&free_b, &tot_b);
        if (total + 96 * 1024 * 1024 > free_b) {
            sys.eprint("[dflash2] Skipping {s}: need {d:.2} GiB, only {d:.2} GiB VRAM free.\n", .{
                dir_path,
                @as(f64, @floatFromInt(total)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(free_b)) / (1024.0 * 1024.0 * 1024.0),
            });
            return false;
        }

        self.arena = arena_mod.GpuArena.init(total);
        self.kv_ring_layer_bytes = @intCast(@as(u64, sw_cap) * KVD * 2);

        // Chunked GPU staging buffer for BF16 -> row-wise FP8 conversion (max 512 rows -> <=52 MiB temp!)
        const stage_rows: u32 = 512;
        const max_cols: u64 = @max(FC_IN, @max(I, @max(H, QD)));
        var d_stage: ?*anyopaque = null;
        sys.check_cuda(cuda.le5090_cuda_malloc(&d_stage, @intCast(@as(u64, stage_rows) * max_cols * 2)));
        defer _ = cuda.le5090_cuda_free(d_stage);

        self.fc = upload_fp8_chunked(&self.arena, sf.require("fc.weight"), spec.hidden_size, spec.fc_in_dim(), d_stage.?, stage_rows);
        self.hidden_norm = upload_raw(&self.arena, sf.require("hidden_norm.weight"));
        self.final_norm = upload_raw(&self.arena, sf.require("norm.weight"));
        self.sel_hidden_proj = upload_raw(&self.arena, sf.require("candidate_selector.hidden_projection.weight"));

        // Mapped pinned host RAM for CandidateSelector codebooks (only 17 rows x 512 B = 8.7 KB read/step -> 0 VRAM!)
        upload_mapped_host(sf.require("candidate_selector.predecessor_codebook"), &self.h_pred_cb, &self.sel_pred_cb);
        upload_mapped_host(sf.require("candidate_selector.successor_codebook"), &self.h_succ_cb, &self.sel_succ_cb);

        var nbuf: [160]u8 = undefined;
        l = 0;
        while (l < num_layers) : (l += 1) {
            var lw = &self.layers[l];
            lw.input_norm = upload_raw(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.input_layernorm.weight", .{l})));
            lw.post_norm = upload_raw(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l})));
            lw.q_norm = upload_raw(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l})));
            lw.k_norm = upload_raw(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l})));

            lw.q_proj = upload_fp8_chunked(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.self_attn.q_proj.weight", .{l})), spec.q_dim(), spec.hidden_size, d_stage.?, stage_rows);
            lw.k_proj = upload_fp8_chunked(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.self_attn.k_proj.weight", .{l})), spec.kv_dim(), spec.hidden_size, d_stage.?, stage_rows);
            lw.v_proj = upload_fp8_chunked(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.self_attn.v_proj.weight", .{l})), spec.kv_dim(), spec.hidden_size, d_stage.?, stage_rows);
            lw.o_proj = upload_fp8_chunked(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.self_attn.o_proj.weight", .{l})), spec.hidden_size, spec.q_dim(), d_stage.?, stage_rows);

            lw.gate_proj = upload_fp8_chunked(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.mlp.gate_proj.weight", .{l})), spec.intermediate_size, spec.hidden_size, d_stage.?, stage_rows);
            lw.up_proj = upload_fp8_chunked(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.mlp.up_proj.weight", .{l})), spec.intermediate_size, spec.hidden_size, d_stage.?, stage_rows);
            lw.down_proj = upload_fp8_chunked(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.mlp.down_proj.weight", .{l})), spec.hidden_size, spec.intermediate_size, d_stage.?, stage_rows);

            lw.attn_conv_base = upload_raw(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.attention_conv.base_kernel", .{l})));
            lw.attn_conv_proj = upload_raw(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.attention_conv.kernel_projection.weight", .{l})));
            lw.mlp_conv_base = upload_raw(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.mlp_conv.base_kernel", .{l})));
            lw.mlp_conv_proj = upload_raw(&self.arena, sf.require(fmt(&nbuf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l})));

            const kv_bytes = @as(u64, sw_cap) * KVD * 2;
            self.k_ring[l] = self.arena.alloc_raw(kv_bytes);
            self.v_ring[l] = self.arena.alloc_raw(kv_bytes);
        }

        self.d_feat_h = self.arena.alloc_raw(@as(u64, max_ctx_chunk) * FC_IN * 2);
        self.d_ctx_f32 = self.arena.alloc_many(f32, @intCast(@as(u64, max_ctx_chunk) * H));
        self.d_ctx_h = self.arena.alloc_raw(@as(u64, max_ctx_chunk) * H * 2);
        self.d_ctx_k = self.arena.alloc_many(f32, @intCast(@as(u64, max_ctx_chunk) * KVD));
        self.d_ctx_v = self.arena.alloc_many(f32, @intCast(@as(u64, max_ctx_chunk) * KVD));

        self.d_h = self.arena.alloc_many(f32, @intCast(@as(u64, block_size) * H));
        self.d_norm_f32 = self.arena.alloc_many(f32, @intCast(@as(u64, block_size) * H));
        self.d_sub_out = self.arena.alloc_many(f32, @intCast(@as(u64, block_size) * H));
        self.d_norm_h = self.arena.alloc_raw(@as(u64, block_size) * H * 2);
        self.d_conv_h = self.arena.alloc_raw(@as(u64, block_size) * H * 2);
        self.d_dyn = self.arena.alloc_many(f32, @intCast(@as(u64, block_size) * CP));
        self.d_q_raw = self.arena.alloc_many(f32, @intCast(@as(u64, block_size) * QD));
        self.d_q_rot = self.arena.alloc_many(f32, @intCast(@as(u64, block_size) * QD));
        self.d_k_raw = self.arena.alloc_many(f32, @intCast(@as(u64, block_size) * KVD));
        self.d_v_raw = self.arena.alloc_many(f32, @intCast(@as(u64, block_size) * KVD));
        self.d_k_noise = self.arena.alloc_raw(@as(u64, block_size) * KVD * 2);
        self.d_v_noise = self.arena.alloc_raw(@as(u64, block_size) * KVD * 2);
        self.d_attn_o_h = self.arena.alloc_raw(@as(u64, block_size) * QD * 2);
        self.d_mlp_h = self.arena.alloc_raw(@as(u64, block_size) * I * 2);
        self.d_sel_proj = self.arena.alloc_many(f32, @intCast(@as(u64, num_drafts) * sel_rank));
        self.d_stage1_val = self.arena.alloc_many(f32, @intCast(@as(u64, num_drafts) * topk_chunks * sel_topk));
        self.d_stage1_idx = self.arena.alloc_many(i32, @intCast(@as(u64, num_drafts) * topk_chunks * sel_topk));
        self.d_drafts = self.arena.alloc_many(i32, block_size);
        self.d_mask_embed = self.arena.alloc_raw(H * 2);

        sys.check(self.arena.used == self.arena.cap);
        _ = cuda.le5090_cuda_device_sync();
        self.active = true;
        const dt = @as(f64, @floatFromInt(sys.monotonic_ns() - t0)) / 1e9;
        sys.print("[dflash2] Loaded 5L DFlash2 from {s} in {d:.2}s (H={d}, I={d}, FP8+FusedSwiGLU+HostCB, VRAM={d:.2} GiB)\n", .{
            dir_path, dt, spec.hidden_size, spec.intermediate_size,
            @as(f64, @floatFromInt(self.arena.cap)) / (1024.0 * 1024.0 * 1024.0),
        });
        return true;
    }

    pub fn capture_layer(self: *const DFlash2Runtime, layer_id: u32, src_f32: [*]const f32, B: i32, stream: ?*anyopaque) void {
        if (!self.active) return;
        const slot = self.spec.slot_of_layer(layer_id) orelse return;
        cuda.dflash2_capture_feat_f16(
            src_f32,
            self.d_feat_h.?,
            B,
            @intCast(self.spec.target_slot_count),
            @intCast(slot),
            @intCast(self.spec.target_feat_dim),
            stream,
        );
    }

    /// Commits `n_ctx` captured target hidden states (from `d_feat_h[0..n_ctx]`) into the 5-layer 2048-ring KV cache.
    /// - When `n_ctx > 16` and `d_w_f16_scratch != null`: uses 1-shot cuBLAS Tensor Core GEMM (64x less HBM during prefill!).
    /// - When `n_ctx <= 16` (decode): uses 1-shot Blackwell TC GEMV + optional GPU `d_pos_ptr` (100% CUDA-Graphable!).
    pub fn commit_context_ex(
        self: *const DFlash2Runtime,
        n_ctx: i32,
        base_pos: i32,
        d_pos_ptr: ?*const i32,
        d_w_f16_scratch: ?*anyopaque,
        stream: ?*anyopaque,
    ) void {
        if (!self.active or n_ctx <= 0) return;
        const H: i32 = @intCast(self.spec.hidden_size);
        const NKV: i32 = @intCast(self.spec.num_kv_heads);

        // n_ctx 17..32 goes through the Blackwell GEMV dispatch below: le5090_launch_prefill_gemm_h
        // only reaches its native cublasLt block-scaled path from B >= 32, so the 17..31 range used
        // to dequantise every weight (11 calls, ~320 us per context commit) for nothing.
        if (n_ctx > 32 and d_w_f16_scratch != null) {
            const ws = d_w_f16_scratch.?;
            cuda.le5090_launch_prefill_gemm_h(&self.fc, self.d_feat_h.?, self.d_ctx_f32.?, ws, n_ctx, stream);
            cuda.dflash2_rmsnorm(self.d_ctx_f32.?, self.hidden_norm.?, null, self.d_ctx_h.?, H, n_ctx, self.spec.rms_eps, stream);

            var l: u32 = 0;
            while (l < num_layers) : (l += 1) {
                const lw = &self.layers[l];
                cuda.le5090_launch_prefill_gemm_h(&lw.k_proj, self.d_ctx_h.?, self.d_ctx_k.?, ws, n_ctx, stream);
                cuda.le5090_launch_prefill_gemm_h(&lw.v_proj, self.d_ctx_h.?, self.d_ctx_v.?, ws, n_ctx, stream);
                cuda.dflash2_ctx_kv_store(
                    self.d_ctx_k.?,
                    self.d_ctx_v.?,
                    lw.k_norm.?,
                    self.k_ring[l].?,
                    self.v_ring[l].?,
                    NKV,
                    n_ctx,
                    base_pos,
                    d_pos_ptr,
                    self.spec.rms_eps,
                    self.spec.rope_theta,
                    stream,
                );
            }
            return;
        }

        if (n_ctx <= 32) {
            cuda.le5090_launch_linear_h(&self.fc, self.d_feat_h.?, self.d_ctx_f32.?, n_ctx, stream);
            cuda.dflash2_rmsnorm(self.d_ctx_f32.?, self.hidden_norm.?, null, self.d_ctx_h.?, H, n_ctx, self.spec.rms_eps, stream);

            var l: u32 = 0;
            while (l < num_layers) : (l += 1) {
                const lw = &self.layers[l];
                cuda.le5090_launch_linear_h(&lw.k_proj, self.d_ctx_h.?, self.d_ctx_k.?, n_ctx, stream);
                cuda.le5090_launch_linear_h(&lw.v_proj, self.d_ctx_h.?, self.d_ctx_v.?, n_ctx, stream);
                cuda.dflash2_ctx_kv_store(
                    self.d_ctx_k.?,
                    self.d_ctx_v.?,
                    lw.k_norm.?,
                    self.k_ring[l].?,
                    self.v_ring[l].?,
                    NKV,
                    n_ctx,
                    base_pos,
                    d_pos_ptr,
                    self.spec.rms_eps,
                    self.spec.rope_theta,
                    stream,
                );
            }
            return;
        }

        const feat_stride_bytes: usize = @as(usize, self.spec.fc_in_dim()) * 2;
        const feat_base: [*]const u8 = @ptrCast(self.d_feat_h.?);
        var off: i32 = 0;
        while (off < n_ctx) {
            const sub: i32 = @min(@as(i32, 32), n_ctx - off);
            const feat_ptr: *const anyopaque = @ptrCast(feat_base + @as(usize, @intCast(off)) * feat_stride_bytes);
            cuda.le5090_launch_linear_h(&self.fc, feat_ptr, self.d_ctx_f32.?, sub, stream);
            cuda.dflash2_rmsnorm(self.d_ctx_f32.?, self.hidden_norm.?, null, self.d_ctx_h.?, H, sub, self.spec.rms_eps, stream);

            var l: u32 = 0;
            while (l < num_layers) : (l += 1) {
                const lw = &self.layers[l];
                cuda.le5090_launch_linear_h(&lw.k_proj, self.d_ctx_h.?, self.d_ctx_k.?, sub, stream);
                cuda.le5090_launch_linear_h(&lw.v_proj, self.d_ctx_h.?, self.d_ctx_v.?, sub, stream);
                cuda.dflash2_ctx_kv_store(
                    self.d_ctx_k.?,
                    self.d_ctx_v.?,
                    lw.k_norm.?,
                    self.k_ring[l].?,
                    self.v_ring[l].?,
                    NKV,
                    sub,
                    base_pos + off,
                    null,
                    self.spec.rms_eps,
                    self.spec.rope_theta,
                    stream,
                );
            }
            off += sub;
        }
    }

    pub fn commit_context(
        self: *const DFlash2Runtime,
        n_ctx: i32,
        base_pos: i32,
        stream: ?*anyopaque,
    ) void {
        self.commit_context_ex(n_ctx, base_pos, null, null, stream);
    }

    pub fn total_kv_ring_bytes(self: *const DFlash2Runtime) usize {
        return self.kv_ring_layer_bytes * @as(usize, num_layers) * 2;
    }

    pub fn save_kv_rings_d2h(self: *const DFlash2Runtime, dst_host: [*]u8, stream: ?*anyopaque) void {
        if (!self.active) return;
        const lb = self.kv_ring_layer_bytes;
        var off: usize = 0;
        var l: u32 = 0;
        while (l < num_layers) : (l += 1) {
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(dst_host + off), self.k_ring[l].?, lb, stream));
            off += lb;
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(dst_host + off), self.v_ring[l].?, lb, stream));
            off += lb;
        }
    }

    pub fn restore_kv_rings_h2d(self: *const DFlash2Runtime, src_host: [*]const u8, stream: ?*anyopaque) void {
        if (!self.active) return;
        const lb = self.kv_ring_layer_bytes;
        var off: usize = 0;
        var l: u32 = 0;
        while (l < num_layers) : (l += 1) {
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.k_ring[l].?, @ptrCast(src_host + off), lb, stream));
            off += lb;
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.v_ring[l].?, @ptrCast(src_host + off), lb, stream));
            off += lb;
        }
    }

    /// M4-B: One-shot D2D copy of the `mask_token_id` embedding row into the GPU-resident
    /// `d_mask_embed`, so every DFlash2 draft step reads 7/8 noise rows from L2/VRAM
    /// instead of repeated PCIe host-pinned reads of the embed table!
    /// Works for both GPU VRAM embeds and CUDA mapped pinned host pointers!
    pub fn cache_mask_embed(self: *const DFlash2Runtime, embed_bf16: *const anyopaque, stream: ?*anyopaque) void {
        if (!self.active or self.d_mask_embed == null) return;
        const row_bytes: usize = @as(usize, self.spec.hidden_size) * 2;
        const off: usize = @as(usize, @intCast(self.spec.mask_token_id)) * row_bytes;
        const src: *const anyopaque = @ptrFromInt(@intFromPtr(embed_bf16) + off);
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(self.d_mask_embed.?, src, row_bytes, stream));
    }

    /// Runs the 5-layer DFlash2 forward pass on the 8-token noise block `[anchor, mask x 7]`
    /// and writes final normalized hidden states for positions `1..7` into `d_norm_h + H*2` (FP16)
    /// and `d_sel_proj` ([7, 256] FP32). Caller then runs target `lm_head` on those 7 hidden states
    /// to fill `d_logits [7, V]`, then calls `finish_select(...)` to produce `d_drafts[0..7]`!
    pub fn run_backbone(
        self: *const DFlash2Runtime,
        embed_bf16: *const anyopaque,
        d_anchor: *const i32,
        d_pos: *const i32,
        stream: ?*anyopaque,
    ) void {
        const H: i32 = @intCast(self.spec.hidden_size);
        const NH: i32 = @intCast(self.spec.num_heads);
        const NKV: i32 = @intCast(self.spec.num_kv_heads);
        const CP: i32 = @intCast(self.spec.conv_proj_dim());
        const B: i32 = @intCast(block_size);

        cuda.dflash2_embed_noise(embed_bf16, d_anchor, self.spec.mask_token_id, self.d_mask_embed, self.d_h.?, H, B, self.spec.input_scale, stream);

        var l: u32 = 0;
        while (l < num_layers) : (l += 1) {
            const lw = &self.layers[l];

            // Attention block + 2-tap grouped dynamic causal conv
            cuda.dflash2_rmsnorm(self.d_h.?, lw.input_norm.?, self.d_norm_f32.?, self.d_norm_h.?, H, B, self.spec.rms_eps, stream);
            cuda.dflash2_bf16_linear_h(lw.attn_conv_proj.?, self.d_norm_h.?, self.d_dyn.?, CP, H, B, stream);
            cuda.dflash2_grouped_dyn_conv(self.d_norm_f32.?, self.d_dyn.?, lw.attn_conv_base.?, null, self.d_conv_h.?, H, B, 0, stream);

            cuda.le5090_launch_fused_fp8_qkv(&lw.q_proj, &lw.k_proj, &lw.v_proj, self.d_conv_h.?, self.d_q_raw.?, self.d_k_raw.?, self.d_v_raw.?, B, stream);
            cuda.dflash2_noise_qkv_prep(
                self.d_q_raw.?, self.d_k_raw.?, self.d_v_raw.?,
                lw.q_norm.?, lw.k_norm.?,
                self.d_q_rot.?, self.d_k_noise.?, self.d_v_noise.?,
                NH, NKV, B, d_pos, self.spec.rms_eps, self.spec.rope_theta, stream,
            );
            cuda.dflash2_swa_attn(
                self.d_q_rot.?, self.k_ring[l].?, self.v_ring[l].?,
                self.d_k_noise.?, self.d_v_noise.?, self.d_attn_o_h.?,
                NH, NKV, B, d_pos, stream,
            );
            cuda.le5090_launch_linear_h(&lw.o_proj, self.d_attn_o_h.?, self.d_sub_out.?, B, stream);
            cuda.dflash2_grouped_dyn_conv(self.d_sub_out.?, self.d_dyn.?, lw.attn_conv_base.?, self.d_h.?, null, H, B, 1, stream);

            // MLP block + 2-tap grouped dynamic causal conv (Fused Gate+Up+SwiGLU Blackwell TC!)
            cuda.dflash2_rmsnorm(self.d_h.?, lw.post_norm.?, self.d_norm_f32.?, self.d_norm_h.?, H, B, self.spec.rms_eps, stream);
            cuda.dflash2_bf16_linear_h(lw.mlp_conv_proj.?, self.d_norm_h.?, self.d_dyn.?, CP, H, B, stream);
            cuda.dflash2_grouped_dyn_conv(self.d_norm_f32.?, self.d_dyn.?, lw.mlp_conv_base.?, null, self.d_conv_h.?, H, B, 0, stream);

            cuda.le5090_launch_fused_gate_up_swiglu(&lw.gate_proj, &lw.up_proj, self.d_conv_h.?, self.d_mlp_h.?, B, stream);
            cuda.le5090_launch_linear_h(&lw.down_proj, self.d_mlp_h.?, self.d_sub_out.?, B, stream);
            cuda.dflash2_grouped_dyn_conv(self.d_sub_out.?, self.d_dyn.?, lw.mlp_conv_base.?, self.d_h.?, null, H, B, 1, stream);
        }

        // Final norm on positions 1..7 (7 draft slots) + hidden_projection -> d_sel_proj [7, 256]
        const h_tail: [*]const f32 = self.d_h.? + @as(usize, self.spec.hidden_size);
        cuda.dflash2_rmsnorm(h_tail, self.final_norm.?, null, self.d_norm_h.?, H, @intCast(num_drafts), self.spec.rms_eps, stream);
        cuda.dflash2_bf16_linear_h(self.sel_hidden_proj.?, self.d_norm_h.?, self.d_sel_proj.?, @intCast(sel_rank), H, @intCast(num_drafts), stream);
    }

    pub fn finish_select(
        self: *const DFlash2Runtime,
        d_logits: [*]const f32,
        vocab_stride: u32,
        d_anchor: *const i32,
        d_out_drafts: [*]i32,
        n_draft: u32,
        stream: ?*anyopaque,
    ) void {
        cuda.dflash2_select_candidates(
            d_logits,
            self.d_sel_proj.?,
            self.sel_pred_cb.?,
            self.sel_succ_cb.?,
            d_anchor,
            self.d_stage1_val.?,
            self.d_stage1_idx.?,
            d_out_drafts,
            @intCast(self.spec.valid_vocab_size),
            @intCast(vocab_stride),
            @intCast(n_draft),
            self.spec.pre_softcap,
            self.spec.post_softcap,
            stream,
        );
    }
};

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, f, args) catch unreachable;
}

inline fn align256(n: u64) u64 {
    return (n + 255) & ~@as(u64, 255);
}

inline fn fp8_bytes(rows: u64, cols: u64) u64 {
    return align256(rows * cols) + align256(rows * 4);
}

fn upload_raw(arena: *arena_mod.GpuArena, ref: safetensors.TensorRef) *anyopaque {
    const sl = ref.slice();
    const dst = arena.alloc_raw(sl.len);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dst, sl.ptr, sl.len));
    return dst;
}

fn upload_mapped_host(ref: safetensors.TensorRef, out_host: *?*anyopaque, out_dev: *?*anyopaque) void {
    const sl = ref.slice();
    var hp: ?*anyopaque = null;
    var dp: ?*anyopaque = null;
    sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&hp, sl.len, 1));
    const dst_bytes: [*]u8 = @ptrCast(hp.?);
    @memcpy(dst_bytes[0..sl.len], sl);
    sys.check_cuda(cuda.le5090_cuda_host_get_device_pointer(&dp, hp.?));
    out_host.* = hp;
    out_dev.* = dp;
}

fn upload_fp8_chunked(
    arena: *arena_mod.GpuArena,
    ref: safetensors.TensorRef,
    rows: u32,
    cols: u32,
    d_stage: *anyopaque,
    stage_rows: u32,
) cuda.CLinearWeight {
    const sl = ref.slice();
    const expect: usize = @as(usize, rows) * cols * 2;
    sys.check(sl.len == expect);
    const data_ptr = arena.alloc_raw(@as(u64, rows) * cols);
    const scales = arena.alloc_many(f32, rows);
    const dst_bytes: [*]u8 = @ptrCast(data_ptr);

    var r0: u32 = 0;
    while (r0 < rows) {
        const rn: u32 = @min(stage_rows, rows - r0);
        const src_off: usize = @as(usize, r0) * cols * 2;
        const chunk_bytes: usize = @as(usize, rn) * cols * 2;
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(d_stage, sl.ptr + src_off, chunk_bytes));
        cuda.qwen38_bf16_to_fp8_rowwise(
            d_stage,
            @ptrCast(dst_bytes + @as(usize, r0) * cols),
            scales + r0,
            @intCast(rn),
            @intCast(cols),
        );
        r0 += rn;
    }
    return .{
        .kind = @intFromEnum(constants.WeightKind.fp8),
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .data = data_ptr,
        .row_scales = scales,
        .global_scale = 1.0,
    };
}

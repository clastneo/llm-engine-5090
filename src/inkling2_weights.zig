// Clean-room Two-Pass VRAM Weights Loader for Inkling-2-Mini (Inkling2LoopForConditionalGeneration).
// Supports:
// - --mode exact (BF16 dense/unembed, 0.0000 KLD) & --mode fp8 (row-wise FP8 dense/unembed, <0.01 KLD, ~1.8x faster)
// - 100% official MoE experts (L0..19 NVFP4 + L20..23 MXFP8, never re-quantized)
// - Optional official DSpark 3-Layer Block Drafter (mtp.safetensors + draft_vocab_49k.bin / 32k.bin -> NVFP4)
// - Optional 48-visit Fisher-LDA Runtime Ablation sidecar (~1.77 MB)
// Everything is packed into ONE contiguous GpuArena with exact Pass-1 == Pass-2 byte accounting.

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const safetensors = @import("safetensors.zig");
const sys = @import("sys.zig");
const arena_mod = @import("arena.zig");

pub const hidden_dim: u32 = 2304;
pub const physical_layers: u32 = 24;
pub const effective_layers: u32 = 48;
pub const loop_start: u32 = 6;
pub const loop_end: u32 = 18;
pub const loop_layer_count: u32 = loop_end - loop_start; // 12
pub const loop_passes: u32 = 3;
pub const attn_res_block_size: u32 = 6;
pub const gate_rank: u32 = 64;

pub const vocab_size: u32 = 201024;
pub const unpadded_vocab_size: u32 = 200058;

pub const num_heads: u32 = 24;
pub const num_kv_heads: u32 = 8;
pub const head_dim: u32 = 128;
pub const q_dim: u32 = num_heads * head_dim; // 3072
pub const kv_dim: u32 = num_kv_heads * head_dim; // 1024
pub const d_rel: u32 = 16;
pub const rel_dim: u32 = num_heads * d_rel; // 384
pub const rel_extent: u32 = 1024;
pub const swa_window: u32 = 1024;
pub const swa_ring_cap: u32 = 2048;
pub const sconv_k: u32 = 4;

pub const num_experts: u32 = 128;
pub const top_k: u32 = 8;
pub const intermediate_dim: u32 = 1152;
pub const mxfp8_layer_start: u32 = 20; // L0..19 NVFP4, L20..23 MXFP8

pub const global_effective_count: u32 = 8; // L5, L11x3, L17x3, L23
pub const swa_effective_count: u32 = 40;
pub const kv_q4_groups_per_head: u32 = head_dim / 32; // 4
pub const kv_q4_scales_per_tok: u32 = num_kv_heads * kv_q4_groups_per_head * 2; // 64 halfs
pub const split_k: u32 = 64;
pub const lm_head_blocks: u32 = 1024;

// Official DSpark 3-layer drafter geometry
pub const mtp_layer_count: u32 = 3;
pub const mtp_intermediate_dim: u32 = 9216;
pub const mtp_markov_rank: u32 = 256;
pub const dspark_qkv_out_dim: u32 = q_dim + 2 * kv_dim; // 5120
pub const dspark_local_ring_cap: u32 = swa_window + 8; // 1032

pub inline fn is_global_physical(l: u32) bool {
    return l == 5 or l == 11 or l == 17 or l == 23;
}

pub inline fn is_loop_physical(l: u32) bool {
    return l >= loop_start and l < loop_end;
}

pub inline fn is_block_boundary(l: u32) bool {
    return (l % attn_res_block_size) == 0;
}

pub inline fn is_dspark_local_layer(l: u32) bool {
    return l != 1; // L0 and L2 are SWA local; L1 is global
}

pub const MessageGateWeights = struct {
    down: ?*anyopaque = null, // BF16 [64, 4608]
    forget: ?*anyopaque = null, // BF16 [2304, 64]
    gain: ?*anyopaque = null, // BF16 [2304, 64]
};

pub const Inkling2LayerWeights = struct {
    is_global: bool = false,
    is_loop: bool = false,
    is_mxfp8: bool = false,
    is_boundary: bool = false,

    // AttnRes queries (FP32)
    attn_query: ?[*]f32 = null, // null for L0; [2304] for local; [3*2304] for global
    mlp_query: ?[*]f32 = null, // [2304]

    // Norms (BF16 [2304])
    attn_norm: ?*anyopaque = null, // local only
    q_input_norm: ?*anyopaque = null, // global only
    k_input_norm: ?*anyopaque = null, // global only
    v_input_norm: ?*anyopaque = null, // global only
    mlp_norm: ?*anyopaque = null,

    // Attention projections (BF16 in exact mode, row-wise FP8 in fp8 mode)
    wq: cuda.CLinearWeight = .{}, // [3072, 2304]
    wk: cuda.CLinearWeight = .{}, // [1024, 2304]
    wv: cuda.CLinearWeight = .{}, // [1024, 2304]
    wr: cuda.CLinearWeight = .{}, // [384, 2304]
    gate_attn: cuda.CLinearWeight = .{}, // [3072, 2304]
    wo: cuda.CLinearWeight = .{}, // [2304, 3072]
    attn_sink: ?*anyopaque = null, // BF16 [24, 2304]
    q_clip_scale: ?*anyopaque = null, // BF16 [24, 128]
    rel_clip_scale: ?*anyopaque = null, // BF16 [24, 16]
    rel_proj: ?*anyopaque = null, // BF16 [16, 1024]

    // SConv weights (BF16)
    k_sconv_w: ?*anyopaque = null, // local: [1024, 4]; global: static_w [4, 1024]
    k_sconv_dyn: ?*anyopaque = null, // global only: weight_proj [32, 2304]
    v_sconv_w: ?*anyopaque = null, // local: [1024, 4]; global: static_w [4, 1024]
    v_sconv_dyn: ?*anyopaque = null, // global only: weight_proj [32, 2304]
    attn_sconv_w: ?*anyopaque = null, // [2304, 4]
    mlp_sconv_w: ?*anyopaque = null, // [2304, 4]

    // Loop controllers (L6..17 only)
    ctrl_attn: MessageGateWeights = .{},
    ctrl_k: MessageGateWeights = .{},
    ctrl_v: MessageGateWeights = .{},
    ctrl_mlp: MessageGateWeights = .{},

    // 128-Expert MoE (100% official NVFP4 L0..19 & MXFP8 L20..23)
    router_w: ?*anyopaque = null, // BF16 [128, 2304]
    router_bias: ?[*]f32 = null, // F32 [128]
    w13_data: ?*anyopaque = null, // NVFP4: U8 [128,2304,1152]; MXFP8: F8 [128,2304,2304]
    w13_scale: ?[*]u8 = null, // NVFP4: F8 [128,2304,144]; MXFP8: U8 [128,2304,72]
    w13_factors: ?[*]f32 = null, // NVFP4 only: F32 [128] = amax / outer_scale_denominator
    w2_data: ?*anyopaque = null, // NVFP4: U8 [128,2304,576]; MXFP8: F8 [128,2304,1152]
    w2_scale: ?[*]u8 = null, // NVFP4: F8 [128,2304,72]; MXFP8: U8 [128,2304,36]
    w2_factors: ?[*]f32 = null, // NVFP4 only: F32 [128]
};

pub const Inkling2AblationWeights = struct {
    active: bool = false,
    has_detectors: bool = false,
    attn_dirs: ?[*]f32 = null, // [48 * 2304]
    mlp_dirs: ?[*]f32 = null, // [48 * 2304]
    attn_det: ?[*]f32 = null, // [48 * 2304]
    mlp_det: ?[*]f32 = null, // [48 * 2304]
    attn_weight: [effective_layers]f32 = @splat(0.0),
    attn_offset: [effective_layers]f32 = @splat(0.0),
    attn_threshold: [effective_layers]f32 = @splat(0.0),
    mlp_weight: [effective_layers]f32 = @splat(0.0),
    mlp_offset: [effective_layers]f32 = @splat(0.0),
    mlp_threshold: [effective_layers]f32 = @splat(0.0),
};

pub const Inkling2Weights = struct {
    pub const max_host_allocs: usize = 128;

    arena: arena_mod.GpuArena = .{},
    pinned_host_embed: ?*anyopaque = null,
    pinned_host_allocs: [max_host_allocs]?*anyopaque = @splat(null),
    pinned_host_count: usize = 0,
    host_offload_bytes: u64 = 0,
    offload_moe_layers: u32 = 0,
    mode: constants.QuantMode = .exact,

    embed: ?*anyopaque = null, // BF16 [201024, 2304]
    embed_norm: ?*anyopaque = null, // BF16 [2304]
    final_output_query: ?[*]f32 = null, // F32 [2304]
    final_norm: ?*anyopaque = null, // BF16 [2304]
    unembed: cuda.CLinearWeight = .{}, // BF16 or row-wise FP8 [200058, 2304]

    // Merged cross-pass message queries: [12, 4, 2304] F32 (order: q, k, v, mlp)
    msg_queries: ?[*]f32 = null,

    layers: [physical_layers]Inkling2LayerWeights = @splat(.{}),
    dspark: cuda.CInk2DsparkWeights = .{},
    ablation: Inkling2AblationWeights = .{},

    pub fn deinit(self: *Inkling2Weights) void {
        _ = cuda.le5090_cuda_device_sync();
        self.arena.deinit();
        if (self.pinned_host_embed) |hp| {
            _ = cuda.le5090_cuda_free_host(hp);
            self.pinned_host_embed = null;
        }
        var i: usize = 0;
        while (i < self.pinned_host_count) : (i += 1) {
            if (self.pinned_host_allocs[i]) |hp| {
                _ = cuda.le5090_cuda_free_host(hp);
                self.pinned_host_allocs[i] = null;
            }
        }
        self.* = .{};
    }

    pub fn estimate_vram_bytes(embed_on_host: bool, mode: constants.QuantMode, offload_moe_layers: u32) u64 {
        const dk: constants.WeightKind = switch (mode) {
            .exact => .bf16,
            .fp8 => .fp8,
        };
        return compute_total_vram(embed_on_host, dk, true, true, 49152, true, true, offload_moe_layers);
    }

    pub fn load(
        self: *Inkling2Weights,
        model_directory: []const u8,
        embed_on_host: bool,
        ablation_path: []const u8,
        mode: constants.QuantMode,
    ) bool {
        return self.load_with_offload(model_directory, embed_on_host, ablation_path, mode, 0);
    }

    pub fn load_with_offload(
        self: *Inkling2Weights,
        model_directory: []const u8,
        embed_on_host: bool,
        ablation_path: []const u8,
        mode: constants.QuantMode,
        offload_moe_layers_in: u32,
    ) bool {
        sys.check(model_directory.len > 0);
        sys.check(self.arena.base == null);
        const offload_moe_layers: u32 = @min(offload_moe_layers_in, physical_layers);
        const offload_start: u32 = physical_layers - offload_moe_layers;
        self.offload_moe_layers = offload_moe_layers;

        self.mode = mode;
        const dense_kind: constants.WeightKind = switch (mode) {
            .exact => .bf16,
            .fp8 => .fp8,
        };

        const t0 = sys.monotonic_ns();
        var sf: safetensors.SafetensorsSet = .{};
        if (!sf.open_dir(model_directory)) {
            sys.eprint("[inkling2-weights] Failed to open safetensors in {s}\n", .{model_directory});
            return false;
        }
        defer sf.close_all();

        // Optional DSpark MTP drafter (mtp.safetensors + draft_vocab_49k.bin / draft_vocab_32k.bin)
        var mtp_pbuf: [1024]u8 = undefined;
        var sf_mtp: safetensors.SafetensorsFile = .{};
        var has_mtp: bool = false;
        {
            const pz = sys.join_path_z(&mtp_pbuf, model_directory, "/mtp.safetensors");
            if (sf_mtp.open_path(pz)) {
                has_mtp = true;
            }
        }
        defer if (has_mtp) sf_mtp.close();

        var draft_vocab_host: []i32 = &.{};
        var has_pruned_draft_vocab: bool = false;
        var draft_vocab_count: u32 = unpadded_vocab_size;
        if (has_mtp) {
            const candidates = [_][]const u8{ "/draft_vocab_49k.bin", "/draft_vocab_32k.bin" };
            for (candidates) |cand| {
                if (load_draft_vocab_file(model_directory, cand)) |loaded_ids| {
                    draft_vocab_host = loaded_ids;
                    draft_vocab_count = @intCast(loaded_ids.len);
                    has_pruned_draft_vocab = true;
                    break;
                }
            }
        }
        defer if (draft_vocab_host.len > 0) sys.free_slice(i32, draft_vocab_host);

        // Optional 48-visit Fisher-LDA ablation sidecar
        var abl_pbuf: [1024]u8 = undefined;
        var sf_abl: safetensors.SafetensorsFile = .{};
        var has_abl: bool = false;
        var has_abl_det: bool = false;
        if (ablation_path.len > 0) {
            sys.check(ablation_path.len < abl_pbuf.len);
            @memcpy(abl_pbuf[0..ablation_path.len], ablation_path);
            abl_pbuf[ablation_path.len] = 0;
            if (!sf_abl.open_path(@ptrCast(abl_pbuf[0..ablation_path.len :0]))) {
                sys.eprint("[inkling2-weights] Failed to open ablation file: {s}\n", .{ablation_path});
                return false;
            }
            has_abl = true;
            has_abl_det = sf_abl.find("attn_det") != null;
        }
        defer if (has_abl) sf_abl.close();

        // PASS 1: Exact VRAM accounting
        const total_vram = compute_total_vram(
            embed_on_host,
            dense_kind,
            has_mtp,
            has_pruned_draft_vocab,
            draft_vocab_count,
            has_abl,
            has_abl_det,
            offload_moe_layers,
        );
        self.arena = arena_mod.GpuArena.init(total_vram);

        // Temporary GPU staging buffer (freed before returning!)
        const min_stage: u64 = @as(u64, 2 * mtp_intermediate_dim) * hidden_dim * 2; // 84.9 MiB
        const mtp_unemb_stage: u64 = if (has_mtp) @as(u64, draft_vocab_count) * hidden_dim * 2 else 0;
        const stage_bytes: u64 = @max(min_stage, mtp_unemb_stage);
        var d_stage_opt: ?*anyopaque = null;
        var d_amax_opt: ?*anyopaque = null;
        if (dense_kind == .fp8 or has_mtp) {
            sys.check_cuda(cuda.le5090_cuda_malloc(&d_stage_opt, @intCast(stage_bytes)));
            sys.check_cuda(cuda.le5090_cuda_malloc(&d_amax_opt, 16));
        }
        defer {
            if (d_stage_opt) |p| _ = cuda.le5090_cuda_free(p);
            if (d_amax_opt) |p| _ = cuda.le5090_cuda_free(p);
        }

        // PASS 2: Upload all tensors
        const emb_ref = sf.require("model.llm.embed.weight");
        const emb_bytes: u64 = @as(u64, vocab_size) * hidden_dim * 2;
        sys.check(emb_ref.meta.byte_length == emb_bytes);
        if (embed_on_host) {
            var hp: ?*anyopaque = null;
            sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&hp, @intCast(emb_bytes), 1));
            self.pinned_host_embed = hp.?;
            @memcpy(@as([*]u8, @ptrCast(hp.?))[0..@intCast(emb_bytes)], emb_ref.slice());
            var dp: ?*anyopaque = null;
            sys.check_cuda(cuda.le5090_cuda_host_get_device_pointer(&dp, hp.?));
            self.embed = dp.?;
        } else {
            self.embed = alloc_upload_raw(&self.arena, emb_ref, emb_bytes);
        }

        self.embed_norm = alloc_upload_raw(&self.arena, sf.require("model.llm.embed_norm.weight"), hidden_dim * 2);
        self.final_norm = alloc_upload_raw(&self.arena, sf.require("model.llm.norm.weight"), hidden_dim * 2);
        self.final_output_query = alloc_upload_f32(&self.arena, sf.require("model.llm.attn_res.output_query"), hidden_dim);

        // Unembed: upload only the first unpadded_vocab_size (200058) rows!
        {
            const unemb_ref = sf.require("model.llm.unembed.weight");
            const unemb_bf16_bytes: u64 = @as(u64, unpadded_vocab_size) * hidden_dim * 2;
            sys.check(unemb_ref.meta.byte_length >= unemb_bf16_bytes);
            if (dense_kind == .fp8) {
                self.unembed = .{
                    .kind = @intFromEnum(constants.WeightKind.fp8),
                    .rows = @intCast(unpadded_vocab_size),
                    .cols = @intCast(hidden_dim),
                    .data = self.arena.alloc_raw(@as(u64, unpadded_vocab_size) * hidden_dim),
                    .row_scales = self.arena.alloc_many(f32, unpadded_vocab_size),
                    .global_scale = 1.0,
                };
                const chunk_rows: u32 = @intCast(@min(@as(u64, unpadded_vocab_size), stage_bytes / (@as(u64, hidden_dim) * 2)));
                const src_bytes = unemb_ref.slice();
                const dst_fp8: [*]u8 = @ptrCast(self.unembed.data.?);
                const dst_rs = self.unembed.row_scales.?;
                var row_off: u32 = 0;
                while (row_off < unpadded_vocab_size) {
                    const cnt: u32 = @min(chunk_rows, unpadded_vocab_size - row_off);
                    const c_bytes: usize = @as(usize, cnt) * hidden_dim * 2;
                    const src_off: usize = @as(usize, row_off) * hidden_dim * 2;
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(d_stage_opt.?, @ptrCast(src_bytes[src_off..].ptr), c_bytes));
                    cuda.qwen38_bf16_to_fp8_rowwise(
                        d_stage_opt.?,
                        @ptrCast(dst_fp8 + @as(usize, row_off) * hidden_dim),
                        dst_rs + row_off,
                        @intCast(cnt),
                        @intCast(hidden_dim),
                    );
                    row_off += cnt;
                }
            } else {
                const dst = self.arena.alloc_raw(unemb_bf16_bytes);
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dst, unemb_ref.ptr(), @intCast(unemb_bf16_bytes)));
                self.unembed = .{
                    .kind = @intFromEnum(constants.WeightKind.bf16),
                    .rows = @intCast(unpadded_vocab_size),
                    .cols = @intCast(hidden_dim),
                    .data = dst,
                    .global_scale = 1.0,
                };
            }
        }

        // Merge cross-pass message queries into [12, 4, 2304] (order per loop layer: q, k, v, mlp)
        {
            const mq_ref = sf.require("model.llm.middle_cycle_cross_pass_queries"); // [24, 2304]
            const mkv_ref = sf.require("model.llm.middle_cycle_cross_pass_kv_queries"); // [24, 2304]
            const row_bytes: usize = @as(usize, hidden_dim) * 4;
            sys.check(mq_ref.meta.byte_length == 24 * row_bytes);
            sys.check(mkv_ref.meta.byte_length == 24 * row_bytes);

            const merged_len: usize = @as(usize, loop_layer_count) * 4 * hidden_dim;
            const host_merged = sys.alloc_zeroed(u8, merged_len * 4);
            defer sys.free_slice(u8, host_merged);

            const mq_s = mq_ref.slice();
            const mkv_s = mkv_ref.slice();
            var idx: usize = 0;
            while (idx < loop_layer_count) : (idx += 1) {
                const dst_base = idx * 4 * row_bytes;
                @memcpy(host_merged[dst_base + 0 * row_bytes ..][0..row_bytes], mq_s[(2 * idx + 0) * row_bytes ..][0..row_bytes]);
                @memcpy(host_merged[dst_base + 1 * row_bytes ..][0..row_bytes], mkv_s[(2 * idx + 0) * row_bytes ..][0..row_bytes]);
                @memcpy(host_merged[dst_base + 2 * row_bytes ..][0..row_bytes], mkv_s[(2 * idx + 1) * row_bytes ..][0..row_bytes]);
                @memcpy(host_merged[dst_base + 3 * row_bytes ..][0..row_bytes], mq_s[(2 * idx + 1) * row_bytes ..][0..row_bytes]);
            }
            self.msg_queries = self.arena.alloc_many(f32, @intCast(merged_len));
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(self.msg_queries.?), @ptrCast(host_merged.ptr), merged_len * 4));
        }

        // Load all 24 physical layers
        var kbuf: [192]u8 = undefined;
        var l: u32 = 0;
        while (l < physical_layers) : (l += 1) {
            var lw = &self.layers[l];
            lw.is_global = is_global_physical(l);
            lw.is_loop = is_loop_physical(l);
            lw.is_mxfp8 = (l >= mxfp8_layer_start);
            lw.is_boundary = is_block_boundary(l);

            if (l > 0) {
                const aq_k = std.fmt.bufPrint(&kbuf, "model.llm.attn_res.attn_queries.{d}", .{l - 1}) catch unreachable;
                const aq_elems: u32 = if (lw.is_global) 3 * hidden_dim else hidden_dim;
                lw.attn_query = alloc_upload_f32(&self.arena, sf.require(aq_k), aq_elems);
            }
            const mq_k = std.fmt.bufPrint(&kbuf, "model.llm.attn_res.mlp_queries.{d}", .{l}) catch unreachable;
            lw.mlp_query = alloc_upload_f32(&self.arena, sf.require(mq_k), hidden_dim);

            if (lw.is_global) {
                lw.q_input_norm = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.q_input_norm.weight", .{l}) catch unreachable), hidden_dim * 2);
                lw.k_input_norm = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.k_input_norm.weight", .{l}) catch unreachable), hidden_dim * 2);
                lw.v_input_norm = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.v_input_norm.weight", .{l}) catch unreachable), hidden_dim * 2);
            } else {
                lw.attn_norm = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn_norm.weight", .{l}) catch unreachable), hidden_dim * 2);
            }
            lw.mlp_norm = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp_norm.weight", .{l}) catch unreachable), hidden_dim * 2);

            // Attention linear weights (BF16 in exact mode, row-wise FP8 in fp8 mode)
            lw.wq = alloc_upload_linear(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wq_du.weight", .{l}) catch unreachable), q_dim, hidden_dim, dense_kind, d_stage_opt);
            lw.wk = alloc_upload_linear(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wk_dv.weight", .{l}) catch unreachable), kv_dim, hidden_dim, dense_kind, d_stage_opt);
            lw.wv = alloc_upload_linear(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wv_dv.weight", .{l}) catch unreachable), kv_dim, hidden_dim, dense_kind, d_stage_opt);
            lw.wr = alloc_upload_linear(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wr_du.weight", .{l}) catch unreachable), rel_dim, hidden_dim, dense_kind, d_stage_opt);
            lw.gate_attn = alloc_upload_linear(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.gate_attn.weight", .{l}) catch unreachable), q_dim, hidden_dim, dense_kind, d_stage_opt);
            lw.wo = alloc_upload_linear(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wo_ud.weight", .{l}) catch unreachable), hidden_dim, q_dim, dense_kind, d_stage_opt);

            lw.attn_sink = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{l}) catch unreachable), @as(u64, num_heads) * hidden_dim * 2);
            lw.q_clip_scale = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{l}) catch unreachable), @as(u64, q_dim) * 2);
            lw.rel_clip_scale = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{l}) catch unreachable), @as(u64, rel_dim) * 2);
            lw.rel_proj = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{l}) catch unreachable), @as(u64, d_rel) * rel_extent * 2);

            if (lw.is_global) {
                lw.k_sconv_w = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.k_sconv.static_w", .{l}) catch unreachable), @as(u64, sconv_k) * kv_dim * 2);
                lw.k_sconv_dyn = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{l}) catch unreachable), @as(u64, num_kv_heads) * sconv_k * hidden_dim * 2);
                lw.v_sconv_w = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.v_sconv.static_w", .{l}) catch unreachable), @as(u64, sconv_k) * kv_dim * 2);
                lw.v_sconv_dyn = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{l}) catch unreachable), @as(u64, num_kv_heads) * sconv_k * hidden_dim * 2);
            } else {
                lw.k_sconv_w = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.k_sconv.weight", .{l}) catch unreachable), @as(u64, kv_dim) * sconv_k * 2);
                lw.v_sconv_w = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.v_sconv.weight", .{l}) catch unreachable), @as(u64, kv_dim) * sconv_k * 2);
            }
            lw.attn_sconv_w = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn_sconv.weight", .{l}) catch unreachable), @as(u64, hidden_dim) * sconv_k * 2);
            lw.mlp_sconv_w = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp_sconv.weight", .{l}) catch unreachable), @as(u64, hidden_dim) * sconv_k * 2);

            if (lw.is_loop) {
                lw.ctrl_attn = load_msg_gate(&self.arena, &sf, l, "attn");
                lw.ctrl_k = load_msg_gate(&self.arena, &sf, l, "k");
                lw.ctrl_v = load_msg_gate(&self.arena, &sf, l, "v");
                lw.ctrl_mlp = load_msg_gate(&self.arena, &sf, l, "mlp");
            }

            // MoE Router
            lw.router_w = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.gate.weight", .{l}) catch unreachable), @as(u64, num_experts) * hidden_dim * 2);
            lw.router_bias = alloc_upload_f32(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.gate.bias", .{l}) catch unreachable), num_experts);

            // MoE Experts (100% official! Last `offload_moe_layers` physical layers can live in mapped pinned host RAM;
            // L20..23 are 4 x 1.02 GiB post-loop MXFP8 layers visited once/token with only 8/128 experts active!)
            const offload_moe = (l >= offload_start);
            if (!lw.is_mxfp8) {
                const w13_d_ref = sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w13_weight", .{l}) catch unreachable);
                const w13_s_ref = sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w13_weight_scale", .{l}) catch unreachable);
                const w2_d_ref = sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w2_weight", .{l}) catch unreachable);
                const w2_s_ref = sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w2_weight_scale", .{l}) catch unreachable);
                lw.w13_data = if (offload_moe)
                    alloc_upload_host_mapped(self, w13_d_ref, @as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 2))
                else
                    alloc_upload_raw(&self.arena, w13_d_ref, @as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 2));
                lw.w13_scale = @ptrCast(if (offload_moe)
                    alloc_upload_host_mapped(self, w13_s_ref, @as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 16))
                else
                    alloc_upload_raw(&self.arena, w13_s_ref, @as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 16)));
                lw.w13_factors = load_expert_factors(&self.arena, &sf, l, "w13");

                lw.w2_data = if (offload_moe)
                    alloc_upload_host_mapped(self, w2_d_ref, @as(u64, num_experts) * hidden_dim * (intermediate_dim / 2))
                else
                    alloc_upload_raw(&self.arena, w2_d_ref, @as(u64, num_experts) * hidden_dim * (intermediate_dim / 2));
                lw.w2_scale = @ptrCast(if (offload_moe)
                    alloc_upload_host_mapped(self, w2_s_ref, @as(u64, num_experts) * hidden_dim * (intermediate_dim / 16))
                else
                    alloc_upload_raw(&self.arena, w2_s_ref, @as(u64, num_experts) * hidden_dim * (intermediate_dim / 16)));
                lw.w2_factors = load_expert_factors(&self.arena, &sf, l, "w2");
            } else {
                const w13_d_ref = sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w13_weight", .{l}) catch unreachable);
                const w13_s_ref = sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w13_weight_scale", .{l}) catch unreachable);
                const w2_d_ref = sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w2_weight", .{l}) catch unreachable);
                const w2_s_ref = sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w2_weight_scale", .{l}) catch unreachable);
                lw.w13_data = if (offload_moe)
                    alloc_upload_host_mapped(self, w13_d_ref, @as(u64, num_experts) * (2 * intermediate_dim) * hidden_dim)
                else
                    alloc_upload_raw(&self.arena, w13_d_ref, @as(u64, num_experts) * (2 * intermediate_dim) * hidden_dim);
                lw.w13_scale = @ptrCast(if (offload_moe)
                    alloc_upload_host_mapped(self, w13_s_ref, @as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 32))
                else
                    alloc_upload_raw(&self.arena, w13_s_ref, @as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 32)));
                lw.w2_data = if (offload_moe)
                    alloc_upload_host_mapped(self, w2_d_ref, @as(u64, num_experts) * hidden_dim * intermediate_dim)
                else
                    alloc_upload_raw(&self.arena, w2_d_ref, @as(u64, num_experts) * hidden_dim * intermediate_dim);
                lw.w2_scale = @ptrCast(if (offload_moe)
                    alloc_upload_host_mapped(self, w2_s_ref, @as(u64, num_experts) * hidden_dim * (intermediate_dim / 32))
                else
                    alloc_upload_raw(&self.arena, w2_s_ref, @as(u64, num_experts) * hidden_dim * (intermediate_dim / 32)));
            }
        }

        // Load official DSpark 3-layer NVFP4 drafter if mtp.safetensors is present
        if (has_mtp) {
            load_dspark(
                &self.arena,
                &sf,
                &sf_mtp,
                d_stage_opt.?,
                @ptrCast(@alignCast(d_amax_opt.?)),
                has_pruned_draft_vocab,
                draft_vocab_host,
                draft_vocab_count,
                &self.dspark,
            );
        }

        if (has_abl) {
            load_ablation(&self.arena, &sf_abl, has_abl_det, &self.ablation);
        }

        sys.check_cuda(cuda.le5090_cuda_device_sync());
        sys.check(self.arena.used == self.arena.cap);

        const elapsed_s: f64 = @as(f64, @floatFromInt(sys.monotonic_ns() - t0)) / 1e9;
        sys.print(
            "[inkling2-weights] Loaded 24P->48E Inkling-2-Mini in {d:.2}s (mode={s}, VRAM={d:.2} GiB, offload={d}L/{d:.2} GiB, embed={s}, dspark={s}(Vd={d}), ablation={s})\n",
            .{
                elapsed_s,
                mode.name(),
                @as(f64, @floatFromInt(self.arena.cap)) / (1024.0 * 1024.0 * 1024.0),
                offload_moe_layers,
                @as(f64, @floatFromInt(self.host_offload_bytes)) / (1024.0 * 1024.0 * 1024.0),
                if (embed_on_host) "HOST_PINNED" else "GPU",
                if (self.dspark.loaded != 0) "NVFP4" else "OFF",
                self.dspark.draft_vocab_size,
                if (self.ablation.active) (if (self.ablation.has_detectors) "FISHER_LDA_48L" else "DIR_48L") else "OFF",
            },
        );
        return true;
    }
};

fn linear_vram_bytes(rows: u32, cols: u32, kind: constants.WeightKind) u64 {
    return switch (kind) {
        .bf16 => align256(@as(u64, rows) * cols * 2),
        .fp8 => align256(@as(u64, rows) * cols) + align256(@as(u64, rows) * 4),
        .nvfp4 => align256(@as(u64, rows) * (cols / 2)) + align256(@as(u64, rows) * (cols / 16)),
        .mxfp8 => align256(@as(u64, rows) * cols) + align256(@as(u64, rows) * (cols / 32)),
    };
}

fn compute_total_vram(
    embed_on_host: bool,
    dense_kind: constants.WeightKind,
    has_mtp: bool,
    has_pruned_draft_vocab: bool,
    draft_vocab_count: u32,
    has_abl: bool,
    has_abl_det: bool,
    offload_moe_layers_in: u32,
) u64 {
    const offload_moe_layers: u32 = @min(offload_moe_layers_in, physical_layers);
    const offload_start: u32 = physical_layers - offload_moe_layers;
    var total: u64 = 0;
    if (!embed_on_host) total += align256(@as(u64, vocab_size) * hidden_dim * 2);
    total += align256(@as(u64, hidden_dim) * 2); // embed_norm
    total += align256(@as(u64, hidden_dim) * 2); // final_norm
    total += align256(@as(u64, hidden_dim) * 4); // final_output_query
    total += linear_vram_bytes(unpadded_vocab_size, hidden_dim, dense_kind); // unembed
    total += align256(@as(u64, loop_layer_count) * 4 * hidden_dim * 4); // msg_queries

    var l: u32 = 0;
    while (l < physical_layers) : (l += 1) {
        const is_g = is_global_physical(l);
        const is_lp = is_loop_physical(l);
        const is_mx = (l >= mxfp8_layer_start);

        if (l > 0) total += align256(@as(u64, if (is_g) 3 * hidden_dim else hidden_dim) * 4);
        total += align256(@as(u64, hidden_dim) * 4); // mlp_query

        if (is_g) {
            total += align256(@as(u64, hidden_dim) * 2) * 3;
        } else {
            total += align256(@as(u64, hidden_dim) * 2);
        }
        total += align256(@as(u64, hidden_dim) * 2); // mlp_norm

        total += linear_vram_bytes(q_dim, hidden_dim, dense_kind); // wq
        total += linear_vram_bytes(kv_dim, hidden_dim, dense_kind) * 2; // wk, wv
        total += linear_vram_bytes(rel_dim, hidden_dim, dense_kind); // wr
        total += linear_vram_bytes(q_dim, hidden_dim, dense_kind); // gate_attn
        total += linear_vram_bytes(hidden_dim, q_dim, dense_kind); // wo
        total += align256(@as(u64, num_heads) * hidden_dim * 2); // attn_sink
        total += align256(@as(u64, q_dim) * 2); // q_clip_scale
        total += align256(@as(u64, rel_dim) * 2); // rel_clip_scale
        total += align256(@as(u64, d_rel) * rel_extent * 2); // rel_proj

        if (is_g) {
            total += align256(@as(u64, sconv_k) * kv_dim * 2) * 2;
            total += align256(@as(u64, num_kv_heads) * sconv_k * hidden_dim * 2) * 2;
        } else {
            total += align256(@as(u64, kv_dim) * sconv_k * 2) * 2;
        }
        total += align256(@as(u64, hidden_dim) * sconv_k * 2) * 2;

        if (is_lp) {
            const per_ctrl = align256(@as(u64, gate_rank) * (2 * hidden_dim) * 2) +
                align256(@as(u64, hidden_dim) * gate_rank * 2) * 2;
            total += per_ctrl * 4;
        }

        total += align256(@as(u64, num_experts) * hidden_dim * 2); // router_w
        total += align256(@as(u64, num_experts) * 4); // router_bias

        const offload_moe = (l >= offload_start);
        if (!is_mx) {
            if (!offload_moe) {
                total += align256(@as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 2));
                total += align256(@as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 16));
            }
            total += align256(@as(u64, num_experts) * 4);
            if (!offload_moe) {
                total += align256(@as(u64, num_experts) * hidden_dim * (intermediate_dim / 2));
                total += align256(@as(u64, num_experts) * hidden_dim * (intermediate_dim / 16));
            }
            total += align256(@as(u64, num_experts) * 4);
        } else {
            if (!offload_moe) {
                total += align256(@as(u64, num_experts) * (2 * intermediate_dim) * hidden_dim);
                total += align256(@as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 32));
                total += align256(@as(u64, num_experts) * hidden_dim * intermediate_dim);
                total += align256(@as(u64, num_experts) * hidden_dim * (intermediate_dim / 32));
            }
        }
    }

    if (has_mtp) {
        total += align256(16 * 4); // fuse_alpha
        total += align256(@as(u64, hidden_dim) * 2) * 3; // mask_embed, norm_w, markov_dflare_norm
        total += align256(@as(u64, vocab_size) * mtp_markov_rank * 2); // markov_w1
        total += align256(3 * mtp_markov_rank * 2); // rnn_bias
        total += align256(@as(u64, hidden_dim) * mtp_markov_rank * 2); // hidden_out_w
        total += align256(@as(u64, hidden_dim) * 2); // hidden_out_b
        total += align256(768 * 512 * 2); // rnn_w_sp
        total += align256(768 * @as(u64, hidden_dim) * 2) * 2; // rnn_w_h, rnn_w_f
        if (has_pruned_draft_vocab) {
            total += align256(@as(u64, draft_vocab_count) * 4); // draft_vocab_ids
            total += align256(@as(u64, unpadded_vocab_size) * 4); // inv_draft_vocab_ids
        }
        total += linear_vram_bytes(draft_vocab_count, hidden_dim, .nvfp4); // unembed_draft (always NVFP4)
        total += align256(@as(u64, draft_vocab_count) * 4); // fold_b
        total += linear_vram_bytes(draft_vocab_count, mtp_markov_rank, .nvfp4); // fold_w (NVFP4)

        var dl: u32 = 0;
        while (dl < mtp_layer_count) : (dl += 1) {
            total += align256(@as(u64, hidden_dim) * 2) * 3; // input_norm, post_norm, dflare_norm
            total += align256(@as(u64, head_dim) * 2) * 3; // q_norm, k_norm, k_norm_ctx
            total += linear_vram_bytes(dspark_qkv_out_dim, hidden_dim, .nvfp4); // w_qkv
            total += linear_vram_bytes(hidden_dim, q_dim, .nvfp4); // w_o
            total += linear_vram_bytes(2 * mtp_intermediate_dim, hidden_dim, .nvfp4); // w_gu
            total += linear_vram_bytes(hidden_dim, mtp_intermediate_dim, .nvfp4); // w_down
            total += linear_vram_bytes(2 * kv_dim, hidden_dim, .nvfp4); // w_kv_ctx
        }
    }

    if (has_abl) {
        const dir_bytes = align256(@as(u64, effective_layers) * hidden_dim * 4);
        total += dir_bytes * 2;
        if (has_abl_det) total += dir_bytes * 2;
    }
    return total;
}

inline fn align256(bytes: u64) u64 {
    return (bytes + 255) & ~@as(u64, 255);
}

fn alloc_upload_host_mapped(self: *Inkling2Weights, ref: safetensors.TensorRef, expected: u64) *anyopaque {
    sys.check(ref.meta.byte_length == expected);
    sys.check(self.pinned_host_count < Inkling2Weights.max_host_allocs);
    var hp: ?*anyopaque = null;
    sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&hp, @intCast(expected), 1));
    self.pinned_host_allocs[self.pinned_host_count] = hp.?;
    self.pinned_host_count += 1;
    self.host_offload_bytes += expected;
    @memcpy(@as([*]u8, @ptrCast(hp.?))[0..@intCast(expected)], ref.slice());
    var dp: ?*anyopaque = null;
    sys.check_cuda(cuda.le5090_cuda_host_get_device_pointer(&dp, hp.?));
    return dp.?;
}

fn alloc_upload_raw(arena: *arena_mod.GpuArena, ref: safetensors.TensorRef, expected: u64) *anyopaque {
    sys.check(ref.meta.byte_length == expected);
    const dst = arena.alloc_raw(expected);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dst, ref.ptr(), @intCast(expected)));
    return dst;
}

fn alloc_upload_file_bf16(arena: *arena_mod.GpuArena, sf: *const safetensors.SafetensorsFile, name: []const u8, elems: u64) *anyopaque {
    const m = sf.require(name);
    const bytes = elems * 2;
    sys.check(m.byte_length == bytes);
    const dst = arena.alloc_raw(bytes);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dst, sf.ptr_of(m), @intCast(bytes)));
    return dst;
}

fn alloc_upload_f32(arena: *arena_mod.GpuArena, ref: safetensors.TensorRef, n_elems: u32) [*]f32 {
    const bytes: u64 = @as(u64, n_elems) * 4;
    sys.check(ref.meta.byte_length == bytes);
    const dst = arena.alloc_many(f32, n_elems);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(dst), ref.ptr(), @intCast(bytes)));
    return dst;
}

fn alloc_upload_linear(
    arena: *arena_mod.GpuArena,
    ref: safetensors.TensorRef,
    rows: u32,
    cols: u32,
    kind: constants.WeightKind,
    d_stage_opt: ?*anyopaque,
) cuda.CLinearWeight {
    const bf16_bytes: u64 = @as(u64, rows) * cols * 2;
    sys.check(ref.meta.byte_length == bf16_bytes);
    if (kind == .fp8) {
        const d_stage = d_stage_opt.?;
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(d_stage, ref.ptr(), @intCast(bf16_bytes)));
        const data = arena.alloc_raw(@as(u64, rows) * cols);
        const rs = arena.alloc_many(f32, rows);
        cuda.qwen38_bf16_to_fp8_rowwise(d_stage, data, rs, @intCast(rows), @intCast(cols));
        return .{
            .kind = @intFromEnum(constants.WeightKind.fp8),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .data = data,
            .row_scales = rs,
            .global_scale = 1.0,
        };
    }
    const dst = arena.alloc_raw(bf16_bytes);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dst, ref.ptr(), @intCast(bf16_bytes)));
    return .{
        .kind = @intFromEnum(constants.WeightKind.bf16),
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .data = dst,
        .global_scale = 1.0,
    };
}

fn pack_dev_bf16_to_nvfp4(
    arena: *arena_mod.GpuArena,
    src_bf16_dev: *const anyopaque,
    rows: u32,
    cols: u32,
    d_amax: *f32,
) cuda.CLinearWeight {
    sys.check(rows > 0 and cols > 0 and (cols % 16) == 0);
    const data = arena.alloc_raw(@as(u64, rows) * (cols / 2));
    const scales = arena.alloc_many(u8, @as(u64, rows) * (cols / 16));
    const gs = cuda.le5090_pack_bf16_to_nvfp4(src_bf16_dev, data, scales, d_amax, @intCast(rows), @intCast(cols));
    return .{
        .kind = @intFromEnum(constants.WeightKind.nvfp4),
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .data = data,
        .scales = scales,
        .global_scale = gs,
    };
}

fn load_draft_vocab_file(model_directory: []const u8, suffix: []const u8) ?[]i32 {
    var pbuf: [1024]u8 = undefined;
    const pz = sys.join_path_z(&pbuf, model_directory, suffix);
    const fd = sys.open(pz, sys.O_RDONLY);
    if (fd < 0) return null;
    defer _ = sys.close(fd);
    const size = sys.lseek(fd, 0, sys.SEEK_END);
    if (size <= 0 or @mod(size, 4) != 0) return null;
    const n: usize = @intCast(@divExact(size, 4));
    if (n < 1024 or n > unpadded_vocab_size) return null;
    _ = sys.lseek(fd, 0, sys.SEEK_SET);
    const ids = sys.alloc_zeroed(i32, n);
    const raw: [*]u8 = @ptrCast(ids.ptr);
    var got: usize = 0;
    while (got < n * 4) {
        const r = sys.read(fd, raw + got, n * 4 - got);
        if (r <= 0) {
            sys.free_slice(i32, ids);
            return null;
        }
        got += @intCast(r);
    }
    return ids;
}

fn load_dspark(
    arena: *arena_mod.GpuArena,
    sf_main: *const safetensors.SafetensorsSet,
    sf_mtp: *const safetensors.SafetensorsFile,
    d_stage: *anyopaque,
    d_amax: *f32,
    has_pruned_draft_vocab: bool,
    draft_vocab_host: []const i32,
    draft_vocab_count: u32,
    out: *cuda.CInk2DsparkWeights,
) void {
    // 1. fuse_weight [4, 4] BF16 -> row-wise softmax F32 [16]
    {
        const fm = sf_mtp.require("fuse_weight");
        sys.check(fm.byte_length == 16 * 2);
        const fws = sf_mtp.slice(fm);
        var alpha: [16]f32 = undefined;
        var row: u32 = 0;
        while (row < 4) : (row += 1) {
            var vals: [4]f64 = undefined;
            var mx: f64 = -1e30;
            var col: u32 = 0;
            while (col < 4) : (col += 1) {
                const bits: u16 = std.mem.readInt(u16, fws[(row * 4 + col) * 2 ..][0..2], .little);
                const f: f32 = @bitCast(@as(u32, bits) << 16);
                vals[col] = @floatCast(f);
                if (vals[col] > mx) mx = vals[col];
            }
            var sum_e: f64 = 0.0;
            col = 0;
            while (col < 4) : (col += 1) {
                vals[col] = @exp(vals[col] - mx);
                sum_e += vals[col];
            }
            col = 0;
            while (col < 4) : (col += 1) {
                alpha[row * 4 + col] = @floatCast(vals[col] / sum_e);
            }
        }
        out.fuse_alpha = arena.alloc_many(f32, 16);
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.fuse_alpha.?), @ptrCast(&alpha), 16 * 4));
    }

    out.mask_embed = alloc_upload_file_bf16(arena, sf_mtp, "mask_embed", hidden_dim);
    out.norm_w = alloc_upload_file_bf16(arena, sf_mtp, "norm.weight", hidden_dim);
    out.markov_dflare_norm = alloc_upload_file_bf16(arena, sf_mtp, "markov_head.dflare_norm.weight", hidden_dim);
    out.markov_w1 = alloc_upload_file_bf16(arena, sf_mtp, "markov_head.markov_w1.weight", @as(u64, vocab_size) * mtp_markov_rank);
    out.rnn_bias = alloc_upload_file_bf16(arena, sf_mtp, "markov_head.rnn_proj.bias", 3 * mtp_markov_rank);
    out.hidden_out_w = alloc_upload_file_bf16(arena, sf_mtp, "markov_head.hidden_out.weight", @as(u64, hidden_dim) * mtp_markov_rank);
    out.hidden_out_b = alloc_upload_file_bf16(arena, sf_mtp, "markov_head.hidden_out.bias", hidden_dim);

    // 2. Split markov_head.rnn_proj.weight [768, 5120] -> w_sp [768, 512], w_h [768, 2304], w_f [768, 2304]
    {
        const rm = sf_mtp.require("markov_head.rnn_proj.weight");
        const rnn_bytes: u64 = (3 * mtp_markov_rank) * (2 * mtp_markov_rank + 2 * hidden_dim) * 2;
        sys.check(rm.byte_length == rnn_bytes);
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(d_stage, sf_mtp.ptr_of(rm), @intCast(rnn_bytes)));
        out.rnn_w_sp = arena.alloc_raw(768 * 512 * 2);
        out.rnn_w_h = arena.alloc_raw(768 * @as(u64, hidden_dim) * 2);
        out.rnn_w_f = arena.alloc_raw(768 * @as(u64, hidden_dim) * 2);
        cuda.ink2_split_dspark_rnn(d_stage, out.rnn_w_sp.?, out.rnn_w_h.?, out.rnn_w_f.?);
    }

    // 3. Draft vocab + NVFP4 unembed_draft + folded Markov head (fold_b, fold_w NVFP4)
    {
        const unemb_ref = sf_main.require("model.llm.unembed.weight");
        const h_unembed = unemb_ref.slice();
        const row_bytes: usize = @as(usize, hidden_dim) * 2;
        out.draft_vocab_size = @intCast(draft_vocab_count);

        if (has_pruned_draft_vocab) {
            out.draft_vocab_ids = arena.alloc_many(i32, draft_vocab_count);
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.draft_vocab_ids.?), @ptrCast(draft_vocab_host.ptr), draft_vocab_host.len * 4));

            out.inv_draft_vocab_ids = arena.alloc_many(i32, unpadded_vocab_size);
            const h_inv = sys.alloc_zeroed(i32, unpadded_vocab_size);
            defer sys.free_slice(i32, h_inv);
            @memset(h_inv, -1);
            for (draft_vocab_host, 0..) |tok_id, idx| {
                sys.check(tok_id >= 0 and tok_id < unpadded_vocab_size);
                h_inv[@intCast(tok_id)] = @intCast(idx);
            }
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.inv_draft_vocab_ids.?), @ptrCast(h_inv.ptr), h_inv.len * 4));

            const h_sub = sys.alloc_zeroed(u8, @as(usize, draft_vocab_count) * row_bytes);
            defer sys.free_slice(u8, h_sub);
            for (draft_vocab_host, 0..) |tok_id, idx| {
                const src_off: usize = @as(usize, @intCast(tok_id)) * row_bytes;
                @memcpy(h_sub[idx * row_bytes ..][0..row_bytes], h_unembed[src_off..][0..row_bytes]);
            }
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(d_stage, @ptrCast(h_sub.ptr), h_sub.len));
        } else {
            out.draft_vocab_ids = null;
            out.inv_draft_vocab_ids = null;
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(d_stage, @ptrCast(h_unembed.ptr), @as(usize, unpadded_vocab_size) * row_bytes));
        }

        out.unembed_draft = pack_dev_bf16_to_nvfp4(arena, d_stage, draft_vocab_count, hidden_dim, d_amax);
        out.fold_b = arena.alloc_many(f32, draft_vocab_count);

        var d_fold_opt: ?*anyopaque = null;
        const fold_bf16_bytes: u64 = @as(u64, draft_vocab_count) * mtp_markov_rank * 2;
        sys.check_cuda(cuda.le5090_cuda_malloc(&d_fold_opt, @intCast(fold_bf16_bytes)));
        defer _ = cuda.le5090_cuda_free(d_fold_opt);

        cuda.ink2_compute_dspark_fold(
            d_stage,
            out.hidden_out_w.?,
            out.hidden_out_b.?,
            out.fold_b.?,
            d_fold_opt.?,
            @intCast(draft_vocab_count),
        );
        out.fold_w = pack_dev_bf16_to_nvfp4(arena, d_fold_opt.?, draft_vocab_count, mtp_markov_rank, d_amax);
    }

    // 4. 3 DSpark NVFP4 layers
    var kbuf: [128]u8 = undefined;
    const stage_bytes_ptr: [*]u8 = @ptrCast(d_stage);
    var l: u32 = 0;
    while (l < mtp_layer_count) : (l += 1) {
        const dl = &out.layers[l];
        dl.is_local = if (is_dspark_local_layer(l)) 1 else 0;

        dl.input_norm = alloc_upload_file_bf16(arena, sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.input_layernorm.weight", .{l}) catch unreachable, hidden_dim);
        dl.post_norm = alloc_upload_file_bf16(arena, sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.post_attention_layernorm.weight", .{l}) catch unreachable, hidden_dim);
        dl.dflare_norm = alloc_upload_file_bf16(arena, sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.dflare_norm.weight", .{l}) catch unreachable, hidden_dim);
        dl.q_norm = alloc_upload_file_bf16(arena, sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable, head_dim);
        dl.k_norm = alloc_upload_file_bf16(arena, sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable, head_dim);
        dl.k_norm_ctx = alloc_upload_file_bf16(arena, sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.k_norm_ctx.weight", .{l}) catch unreachable, head_dim);

        const qb: usize = @as(usize, q_dim) * hidden_dim * 2;
        const kb: usize = @as(usize, kv_dim) * hidden_dim * 2;
        upload_file_to_dev(sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.q_proj.weight", .{l}) catch unreachable, @ptrCast(stage_bytes_ptr), qb);
        upload_file_to_dev(sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.k_proj.weight", .{l}) catch unreachable, @ptrCast(stage_bytes_ptr + qb), kb);
        upload_file_to_dev(sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.v_proj.weight", .{l}) catch unreachable, @ptrCast(stage_bytes_ptr + qb + kb), kb);
        dl.w_qkv = pack_dev_bf16_to_nvfp4(arena, d_stage, dspark_qkv_out_dim, hidden_dim, d_amax);

        upload_file_to_dev(sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.o_proj.weight", .{l}) catch unreachable, d_stage, @as(usize, hidden_dim) * q_dim * 2);
        dl.w_o = pack_dev_bf16_to_nvfp4(arena, d_stage, hidden_dim, q_dim, d_amax);

        const gb: usize = @as(usize, mtp_intermediate_dim) * hidden_dim * 2;
        upload_file_to_dev(sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.mlp.gate_proj.weight", .{l}) catch unreachable, @ptrCast(stage_bytes_ptr), gb);
        upload_file_to_dev(sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.mlp.up_proj.weight", .{l}) catch unreachable, @ptrCast(stage_bytes_ptr + gb), gb);
        dl.w_gu = pack_dev_bf16_to_nvfp4(arena, d_stage, 2 * mtp_intermediate_dim, hidden_dim, d_amax);

        upload_file_to_dev(sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.mlp.down_proj.weight", .{l}) catch unreachable, d_stage, @as(usize, hidden_dim) * mtp_intermediate_dim * 2);
        dl.w_down = pack_dev_bf16_to_nvfp4(arena, d_stage, hidden_dim, mtp_intermediate_dim, d_amax);

        upload_file_to_dev(sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.k_proj_ctx.weight", .{l}) catch unreachable, @ptrCast(stage_bytes_ptr), kb);
        upload_file_to_dev(sf_mtp, std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.v_proj_ctx.weight", .{l}) catch unreachable, @ptrCast(stage_bytes_ptr + kb), kb);
        dl.w_kv_ctx = pack_dev_bf16_to_nvfp4(arena, d_stage, 2 * kv_dim, hidden_dim, d_amax);
    }
    out.loaded = 1;
}

fn upload_file_to_dev(sf: *const safetensors.SafetensorsFile, name: []const u8, dst: *anyopaque, expected: usize) void {
    const m = sf.require(name);
    sys.check(m.byte_length == expected);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dst, sf.ptr_of(m), expected));
}

fn load_msg_gate(arena: *arena_mod.GpuArena, sf: *const safetensors.SafetensorsSet, l: u32, name: []const u8) MessageGateWeights {
    var kbuf: [192]u8 = undefined;
    return .{
        .down = alloc_upload_raw(arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.controllers.{s}.down_weight", .{ l, name }) catch unreachable), @as(u64, gate_rank) * (2 * hidden_dim) * 2),
        .forget = alloc_upload_raw(arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.controllers.{s}.forget_weight", .{ l, name }) catch unreachable), @as(u64, hidden_dim) * gate_rank * 2),
        .gain = alloc_upload_raw(arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.controllers.{s}.gain_weight", .{ l, name }) catch unreachable), @as(u64, hidden_dim) * gate_rank * 2),
    };
}

fn load_expert_factors(arena: *arena_mod.GpuArena, sf: *const safetensors.SafetensorsSet, l: u32, tag: []const u8) [*]f32 {
    var kbuf: [192]u8 = undefined;
    const amax_ref = sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.{s}_weight_amax", .{ l, tag }) catch unreachable);
    const den_ref = sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.{s}_weight_outer_scale_denominator", .{ l, tag }) catch unreachable);
    sys.check(amax_ref.meta.byte_length == num_experts * 4);
    sys.check(den_ref.meta.byte_length == 4);

    const den_s = den_ref.slice();
    const denom: f32 = @bitCast(std.mem.readInt(u32, den_s[0..4], .little));
    const amax_s = amax_ref.slice();

    var host_fac: [num_experts]f32 = undefined;
    var e: usize = 0;
    while (e < num_experts) : (e += 1) {
        const av: f32 = @bitCast(std.mem.readInt(u32, amax_s[e * 4 ..][0..4], .little));
        host_fac[e] = av / denom;
    }
    const dst = arena.alloc_many(f32, num_experts);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(dst), @ptrCast(&host_fac), num_experts * 4));
    return dst;
}

fn load_ablation(
    arena: *arena_mod.GpuArena,
    sf_abl: *const safetensors.SafetensorsFile,
    has_det: bool,
    out: *Inkling2AblationWeights,
) void {
    const dir_elems: u64 = @as(u64, effective_layers) * hidden_dim;
    const dir_bytes: u64 = dir_elems * 4;

    const ad = sf_abl.require("attn_dirs");
    const md = sf_abl.require("mlp_dirs");
    sys.check(ad.byte_length == dir_bytes);
    sys.check(md.byte_length == dir_bytes);

    out.attn_dirs = arena.alloc_many(f32, @intCast(dir_elems));
    out.mlp_dirs = arena.alloc_many(f32, @intCast(dir_elems));
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.attn_dirs.?), sf_abl.ptr_of(ad), @intCast(dir_bytes)));
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.mlp_dirs.?), sf_abl.ptr_of(md), @intCast(dir_bytes)));

    if (has_det) {
        const adet = sf_abl.require("attn_det");
        const mdet = sf_abl.require("mlp_det");
        sys.check(adet.byte_length == dir_bytes);
        sys.check(mdet.byte_length == dir_bytes);
        out.attn_det = arena.alloc_many(f32, @intCast(dir_elems));
        out.mlp_det = arena.alloc_many(f32, @intCast(dir_elems));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.attn_det.?), sf_abl.ptr_of(adet), @intCast(dir_bytes)));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.mlp_det.?), sf_abl.ptr_of(mdet), @intCast(dir_bytes)));
    }

    read_f32_arr(sf_abl, "attn_weight", &out.attn_weight);
    read_f32_arr(sf_abl, "attn_offset", &out.attn_offset);
    read_f32_arr(sf_abl, "attn_threshold", &out.attn_threshold);
    read_f32_arr(sf_abl, "mlp_weight", &out.mlp_weight);
    read_f32_arr(sf_abl, "mlp_offset", &out.mlp_offset);
    read_f32_arr(sf_abl, "mlp_threshold", &out.mlp_threshold);

    out.has_detectors = has_det;
    out.active = true;
}

fn read_f32_arr(sf: *const safetensors.SafetensorsFile, key: []const u8, dst: *[effective_layers]f32) void {
    const m = sf.find(key) orelse return;
    sys.check(m.byte_length == effective_layers * 4);
    const s = sf.slice(m);
    var i: usize = 0;
    while (i < effective_layers) : (i += 1) {
        dst[i] = @bitCast(std.mem.readInt(u32, s[i * 4 ..][0..4], .little));
    }
}

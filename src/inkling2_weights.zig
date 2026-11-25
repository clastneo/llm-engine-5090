// Clean-room Two-Pass VRAM Weights Loader for Inkling-2-Mini (Inkling2LoopForConditionalGeneration).
// Loads all 24 physical layers (20 NVFP4 MoE + 4 MXFP8 MoE + 24 BF16 Attention/SConv/Controllers),
// AttnRes queries, merged Cross-Pass Message queries, BF16 Embed & Unpadded Unembed (200058),
// and optional 48-visit Fisher-LDA Runtime Ablation sidecar (~1.77 MB) into ONE contiguous GpuArena.

const std = @import("std");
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

pub inline fn is_global_physical(l: u32) bool {
    return l == 5 or l == 11 or l == 17 or l == 23;
}

pub inline fn is_loop_physical(l: u32) bool {
    return l >= loop_start and l < loop_end;
}

pub inline fn is_block_boundary(l: u32) bool {
    return (l % attn_res_block_size) == 0;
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

    // Attention projections (BF16)
    wq: ?*anyopaque = null, // [3072, 2304]
    wk: ?*anyopaque = null, // [1024, 2304]
    wv: ?*anyopaque = null, // [1024, 2304]
    wr: ?*anyopaque = null, // [384, 2304]
    gate_attn: ?*anyopaque = null, // [3072, 2304]
    wo: ?*anyopaque = null, // [2304, 3072]
    attn_sink: ?*anyopaque = null, // [24, 2304]
    q_clip_scale: ?*anyopaque = null, // [24, 128]
    rel_clip_scale: ?*anyopaque = null, // [24, 16]
    rel_proj: ?*anyopaque = null, // [16, 1024]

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

    // 128-Expert MoE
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
    arena: arena_mod.GpuArena = .{},
    pinned_host_embed: ?*anyopaque = null,

    embed: ?*anyopaque = null, // BF16 [201024, 2304]
    embed_norm: ?*anyopaque = null, // BF16 [2304]
    final_output_query: ?[*]f32 = null, // F32 [2304]
    final_norm: ?*anyopaque = null, // BF16 [2304]
    unembed: ?*anyopaque = null, // BF16 [200058, 2304] (unpadded!)

    // Merged cross-pass message queries: [12, 4, 2304] F32 (order: q, k, v, mlp)
    msg_queries: ?[*]f32 = null,

    layers: [physical_layers]Inkling2LayerWeights = @splat(.{}),
    ablation: Inkling2AblationWeights = .{},

    pub fn deinit(self: *Inkling2Weights) void {
        self.arena.deinit();
        if (self.pinned_host_embed) |hp| {
            sys.check_cuda(cuda.le5090_cuda_free_host(hp));
            self.pinned_host_embed = null;
        }
        self.* = .{};
    }

    pub fn load(
        self: *Inkling2Weights,
        model_directory: []const u8,
        embed_on_host: bool,
        ablation_path: []const u8,
    ) bool {
        sys.check(model_directory.len > 0);
        sys.check(self.arena.base == null);

        const t0 = sys.monotonic_ns();
        var sf: safetensors.SafetensorsSet = .{};
        if (!sf.open_dir(model_directory)) {
            sys.eprint("[inkling2-weights] Failed to open safetensors in {s}\n", .{model_directory});
            return false;
        }
        defer sf.close_all();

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
        const total_vram = compute_total_vram(embed_on_host, has_abl, has_abl_det);
        self.arena = arena_mod.GpuArena.init(total_vram);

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
        const unemb_ref = sf.require("model.llm.unembed.weight");
        const unemb_bytes: u64 = @as(u64, unpadded_vocab_size) * hidden_dim * 2;
        sys.check(unemb_ref.meta.byte_length >= unemb_bytes);
        self.unembed = self.arena.alloc_raw(unemb_bytes);
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(self.unembed.?, unemb_ref.ptr(), @intCast(unemb_bytes)));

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
                // q = mq[2*idx + 0], k = mkv[2*idx + 0], v = mkv[2*idx + 1], mlp = mq[2*idx + 1]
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

            // Attention weights
            lw.wq = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wq_du.weight", .{l}) catch unreachable), @as(u64, q_dim) * hidden_dim * 2);
            lw.wk = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wk_dv.weight", .{l}) catch unreachable), @as(u64, kv_dim) * hidden_dim * 2);
            lw.wv = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wv_dv.weight", .{l}) catch unreachable), @as(u64, kv_dim) * hidden_dim * 2);
            lw.wr = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wr_du.weight", .{l}) catch unreachable), @as(u64, rel_dim) * hidden_dim * 2);
            lw.gate_attn = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.gate_attn.weight", .{l}) catch unreachable), @as(u64, q_dim) * hidden_dim * 2);
            lw.wo = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wo_ud.weight", .{l}) catch unreachable), @as(u64, hidden_dim) * q_dim * 2);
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

            // MoE Experts
            if (!lw.is_mxfp8) {
                // NVFP4 (L0..19)
                lw.w13_data = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w13_weight", .{l}) catch unreachable), @as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 2));
                lw.w13_scale = @ptrCast(alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w13_weight_scale", .{l}) catch unreachable), @as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 16)));
                lw.w13_factors = load_expert_factors(&self.arena, &sf, l, "w13");

                lw.w2_data = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w2_weight", .{l}) catch unreachable), @as(u64, num_experts) * hidden_dim * (intermediate_dim / 2));
                lw.w2_scale = @ptrCast(alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w2_weight_scale", .{l}) catch unreachable), @as(u64, num_experts) * hidden_dim * (intermediate_dim / 16)));
                lw.w2_factors = load_expert_factors(&self.arena, &sf, l, "w2");
            } else {
                // MXFP8 (L20..23)
                lw.w13_data = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w13_weight", .{l}) catch unreachable), @as(u64, num_experts) * (2 * intermediate_dim) * hidden_dim);
                lw.w13_scale = @ptrCast(alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w13_weight_scale", .{l}) catch unreachable), @as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 32)));
                lw.w2_data = alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w2_weight", .{l}) catch unreachable), @as(u64, num_experts) * hidden_dim * intermediate_dim);
                lw.w2_scale = @ptrCast(alloc_upload_raw(&self.arena, sf.require(std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.experts.w2_weight_scale", .{l}) catch unreachable), @as(u64, num_experts) * hidden_dim * (intermediate_dim / 32)));
            }
        }

        if (has_abl) {
            load_ablation(&self.arena, &sf_abl, has_abl_det, &self.ablation);
        }

        sys.check_cuda(cuda.le5090_cuda_device_sync());
        sys.check(self.arena.used == self.arena.cap);

        const elapsed_s: f64 = @as(f64, @floatFromInt(sys.monotonic_ns() - t0)) / 1e9;
        sys.print(
            "[inkling2-weights] Loaded 24P->48E Inkling-2-Mini in {d:.2}s (VRAM arena={d:.2} GiB, embed={s}, ablation={s})\n",
            .{
                elapsed_s,
                @as(f64, @floatFromInt(self.arena.cap)) / (1024.0 * 1024.0 * 1024.0),
                if (embed_on_host) "HOST_PINNED" else "GPU",
                if (self.ablation.active) (if (self.ablation.has_detectors) "FISHER_LDA_48L" else "DIR_48L") else "OFF",
            },
        );
        return true;
    }
};

fn compute_total_vram(embed_on_host: bool, has_abl: bool, has_abl_det: bool) u64 {
    var total: u64 = 0;
    if (!embed_on_host) total += align256(@as(u64, vocab_size) * hidden_dim * 2);
    total += align256(@as(u64, hidden_dim) * 2); // embed_norm
    total += align256(@as(u64, hidden_dim) * 2); // final_norm
    total += align256(@as(u64, hidden_dim) * 4); // final_output_query
    total += align256(@as(u64, unpadded_vocab_size) * hidden_dim * 2); // unembed
    total += align256(@as(u64, loop_layer_count) * 4 * hidden_dim * 4); // msg_queries

    var l: u32 = 0;
    while (l < physical_layers) : (l += 1) {
        const is_g = is_global_physical(l);
        const is_lp = is_loop_physical(l);
        const is_mx = (l >= mxfp8_layer_start);

        if (l > 0) total += align256(@as(u64, if (is_g) 3 * hidden_dim else hidden_dim) * 4);
        total += align256(@as(u64, hidden_dim) * 4); // mlp_query

        if (is_g) {
            total += align256(@as(u64, hidden_dim) * 2) * 3; // q/k/v input_norm
        } else {
            total += align256(@as(u64, hidden_dim) * 2); // attn_norm
        }
        total += align256(@as(u64, hidden_dim) * 2); // mlp_norm

        total += align256(@as(u64, q_dim) * hidden_dim * 2); // wq
        total += align256(@as(u64, kv_dim) * hidden_dim * 2) * 2; // wk, wv
        total += align256(@as(u64, rel_dim) * hidden_dim * 2); // wr
        total += align256(@as(u64, q_dim) * hidden_dim * 2); // gate_attn
        total += align256(@as(u64, hidden_dim) * q_dim * 2); // wo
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
        total += align256(@as(u64, hidden_dim) * sconv_k * 2) * 2; // attn_sconv, mlp_sconv

        if (is_lp) {
            const per_ctrl = align256(@as(u64, gate_rank) * (2 * hidden_dim) * 2) +
                align256(@as(u64, hidden_dim) * gate_rank * 2) * 2;
            total += per_ctrl * 4;
        }

        total += align256(@as(u64, num_experts) * hidden_dim * 2); // router_w
        total += align256(@as(u64, num_experts) * 4); // router_bias

        if (!is_mx) {
            total += align256(@as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 2));
            total += align256(@as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 16));
            total += align256(@as(u64, num_experts) * 4);
            total += align256(@as(u64, num_experts) * hidden_dim * (intermediate_dim / 2));
            total += align256(@as(u64, num_experts) * hidden_dim * (intermediate_dim / 16));
            total += align256(@as(u64, num_experts) * 4);
        } else {
            total += align256(@as(u64, num_experts) * (2 * intermediate_dim) * hidden_dim);
            total += align256(@as(u64, num_experts) * (2 * intermediate_dim) * (hidden_dim / 32));
            total += align256(@as(u64, num_experts) * hidden_dim * intermediate_dim);
            total += align256(@as(u64, num_experts) * hidden_dim * (intermediate_dim / 32));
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

fn alloc_upload_raw(arena: *arena_mod.GpuArena, ref: safetensors.TensorRef, expected: u64) *anyopaque {
    sys.check(ref.meta.byte_length == expected);
    const dst = arena.alloc_raw(expected);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dst, ref.ptr(), @intCast(expected)));
    return dst;
}

fn alloc_upload_f32(arena: *arena_mod.GpuArena, ref: safetensors.TensorRef, n_elems: u32) [*]f32 {
    const bytes: u64 = @as(u64, n_elems) * 4;
    sys.check(ref.meta.byte_length == bytes);
    const dst = arena.alloc_many(f32, n_elems);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(dst), ref.ptr(), @intCast(bytes)));
    return dst;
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

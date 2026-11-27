// Clean-room 48-Effective-Layer Inference Engine for Inkling-2-Mini (Inkling2LoopForConditionalGeneration).
// Features:
// - Full 24 physical -> 48 effective looped MoE architecture (3 passes over core L6..17)
// - BF16 (exact) & Blackwell TC FP8 (fp8) dense/unembed projections with 100% official NVFP4/MXFP8 MoE
// - 8 Global KV caches (up to 512K Group-32 Asym Q4 / FP8 / BF16) + 40 SWA 2048-ring KV caches (GQA=3 grouped!)
// - Official DSpark 3-Layer NVFP4 Block Drafter + Folded Markov RNN Head + CUDA-graphed B=2..8 Verify
// - Exact Leviathan/Chen Stochastic Rejection Sampling (100% lossless at T > 0!)
// - O(1) Prompt-Lookup Speculative Drafting (both T = 0 and T > 0) + Adaptive Draft Width
// - Host-RAM 12-Checkpoint Swarm Prefix KV + SConv + DSpark Cache + In-Place Session Upgrade & 4K Shield (0 extra VRAM!)
// - Optional 48-visit Runtime Fisher-LDA Ablation + 23L ViT Vision Embeddings

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const iv = @import("inkling2_vision.zig");
const iw = @import("inkling2_weights.zig");
const qe = @import("engine.zig");
const sys = @import("sys.zig");
const arena_mod = @import("arena.zig");

pub const prefill_chunk_max: u32 = 512;
pub const spec_max_batch: u32 = 8;
const max_attn_res_blocks: u32 = 4;
pub const prefix_checkpoints_max: usize = 12;
const prefix_shield_max_slots: usize = 10;
const prefix_shield_tokens: usize = 4096;
const prefix_cache_max_bytes: usize = 6 * 1024 * 1024 * 1024; // 6 GiB host-RAM ceiling for swarm prefix cache

const PromptLookupIndex = struct {
    const table_size: usize = 65536;
    const table_mask: usize = table_size - 1;
    const empty_slot: u32 = 0xFFFFFFFF;

    buckets: []u32 = &.{},
    next_link: []u32 = &.{},
    indexed_len: usize = 0,

    fn init(max_seq: u32) PromptLookupIndex {
        const b = sys.alloc_zeroed(u32, table_size);
        @memset(b, empty_slot);
        const nl = sys.alloc_zeroed(u32, max_seq);
        @memset(nl, empty_slot);
        return .{ .buckets = b, .next_link = nl, .indexed_len = 0 };
    }

    fn deinit(self: *PromptLookupIndex) void {
        if (self.buckets.len > 0) sys.free_slice(u32, self.buckets);
        if (self.next_link.len > 0) sys.free_slice(u32, self.next_link);
        self.* = .{};
    }

    fn reset(self: *PromptLookupIndex) void {
        if (self.buckets.len > 0) @memset(self.buckets, empty_slot);
        self.indexed_len = 0;
    }

    inline fn hash4(a: i32, b: i32, c: i32, d: i32) usize {
        var h: u64 = @as(u64, @bitCast(@as(i64, a))) *% 0x9e3779b97f4a7c15;
        h ^= @as(u64, @bitCast(@as(i64, b))) *% 0xbf58476d1ce4e5b9;
        h ^= @as(u64, @bitCast(@as(i64, c))) *% 0x94d049bb133111eb;
        h ^= @as(u64, @bitCast(@as(i64, d))) *% 0xd6e8feb86659fd93;
        h ^= h >> 33;
        return @intCast(h & table_mask);
    }

    fn index_upto(self: *PromptLookupIndex, history: []const i32, len: usize) void {
        if (self.buckets.len == 0 or len < 4) return;
        const limit = @min(len, self.next_link.len);
        var p: usize = if (self.indexed_len >= 4) self.indexed_len else 3;
        while (p < limit) : (p += 1) {
            const h = hash4(history[p - 3], history[p - 2], history[p - 1], history[p]);
            self.next_link[p] = self.buckets[h];
            self.buckets[h] = @intCast(p);
        }
        self.indexed_len = limit;
    }

    fn lookup(
        self: *const PromptLookupIndex,
        history: []const i32,
        hist_len: usize,
        min_match_len: usize,
        max_k: usize,
        out_draft: []i32,
    ) usize {
        // SuffixDecoding (NeurIPS 2025) variable-length longest-match suffix lookup:
        // Scans hash chain for the LONGEST suffix match (>= min_match_len, up to 24 tokens),
        // preferring longer matches first and more recent matches on ties!
        if (self.buckets.len == 0 or hist_len < @max(min_match_len, 4) or max_k == 0) return 0;
        const tip = hist_len - 1;
        const h = hash4(history[tip - 3], history[tip - 2], history[tip - 1], history[tip]);
        var cand = self.buckets[h];
        var probes: u32 = 0;
        var best_len: usize = 0;
        var best_start: usize = 0;
        const max_check: usize = @min(24, hist_len);
        while (cand != empty_slot and probes < 48) : (probes += 1) {
            const cpos: usize = cand;
            cand = self.next_link[cpos];
            if (cpos >= tip or cpos + 1 < min_match_len) continue;
            var mlen: usize = 0;
            const lim = @min(max_check, cpos + 1);
            while (mlen < lim and history[cpos - mlen] == history[tip - mlen]) : (mlen += 1) {}
            if (mlen >= min_match_len and mlen > best_len) {
                const start = cpos + 1;
                if (start < hist_len) {
                    best_len = mlen;
                    best_start = start;
                    if (best_len >= max_check) break;
                }
            }
        }
        if (best_len >= min_match_len) {
            const avail = @min(max_k, hist_len - best_start);
            if (avail > 0) {
                @memcpy(out_draft[0..avail], history[best_start .. best_start + avail]);
                return avail;
            }
        }
        return 0;
    }
};

const PrefixCheckpoint = struct {
    valid: bool = false,
    len: usize = 0,
    last_used_seq: u64 = 0,
    shielded: bool = false,
    host_bytes: usize = 0,
    tokens: []i32 = &.{},
    conv_buf: []u8 = &.{},
    swa_k: [iw.swa_effective_count][]u8 = @splat(&.{}),
    swa_v: [iw.swa_effective_count][]u8 = @splat(&.{}),
    swa_ks: [iw.swa_effective_count][]u8 = @splat(&.{}),
    swa_vs: [iw.swa_effective_count][]u8 = @splat(&.{}),
    global_k: [iw.global_effective_count][]u8 = @splat(&.{}),
    global_v: [iw.global_effective_count][]u8 = @splat(&.{}),
    global_ks: [iw.global_effective_count][]u8 = @splat(&.{}),
    global_vs: [iw.global_effective_count][]u8 = @splat(&.{}),
    ds_k: [iw.mtp_layer_count][]u8 = @splat(&.{}),
    ds_v: [iw.mtp_layer_count][]u8 = @splat(&.{}),
    ds_ks: [iw.mtp_layer_count][]u8 = @splat(&.{}),
    ds_vs: [iw.mtp_layer_count][]u8 = @splat(&.{}),
    ds_f_ring: []u8 = &.{},

    fn deinit(self: *PrefixCheckpoint) void {
        if (self.tokens.len > 0) sys.free_slice(i32, self.tokens);
        if (self.conv_buf.len > 0) sys.free_slice(u8, self.conv_buf);
        for (&self.swa_k) |s| if (s.len > 0) sys.free_slice(u8, s);
        for (&self.swa_v) |s| if (s.len > 0) sys.free_slice(u8, s);
        for (&self.swa_ks) |s| if (s.len > 0) sys.free_slice(u8, s);
        for (&self.swa_vs) |s| if (s.len > 0) sys.free_slice(u8, s);
        for (&self.global_k) |s| if (s.len > 0) sys.free_slice(u8, s);
        for (&self.global_v) |s| if (s.len > 0) sys.free_slice(u8, s);
        for (&self.global_ks) |s| if (s.len > 0) sys.free_slice(u8, s);
        for (&self.global_vs) |s| if (s.len > 0) sys.free_slice(u8, s);
        for (&self.ds_k) |s| if (s.len > 0) sys.free_slice(u8, s);
        for (&self.ds_v) |s| if (s.len > 0) sys.free_slice(u8, s);
        for (&self.ds_ks) |s| if (s.len > 0) sys.free_slice(u8, s);
        for (&self.ds_vs) |s| if (s.len > 0) sys.free_slice(u8, s);
        if (self.ds_f_ring.len > 0) sys.free_slice(u8, self.ds_f_ring);
        self.* = .{};
    }
};

pub const Inkling2Engine = struct {
    weights: *const iw.Inkling2Weights = undefined,
    kv_format: constants.KVFormat = .q4,
    swa_kv_format: constants.KVFormat = .bf16,
    max_seq: u32 = 8192,
    use_graphs: bool = true,
    use_mtp: bool = true,
    mtp_k: u32 = 7,
    spec_threshold: f32 = 0.45, // Cumulative DSpark confidence cutoff (<=0 disables early cutoff)
    cur_pos: u32 = 0,
    has_dspark: bool = false,

    sample_params: qe.SampleParams = .{},

    stream: ?*anyopaque = null,
    arena: arena_mod.GpuArena = .{},
    decode_graph_greedy: ?*anyopaque = null,
    decode_graph_stoch: ?*anyopaque = null,
    verify_graphs_greedy: [spec_max_batch + 1]?*anyopaque = @splat(null),
    verify_graphs_stoch: [spec_max_batch + 1]?*anyopaque = @splat(null),
    dspark_draft_graphs_greedy: [spec_max_batch]?*anyopaque = @splat(null),
    dspark_draft_graphs_stoch: [spec_max_batch]?*anyopaque = @splat(null),
    dspark_step_graphs_greedy: [spec_max_batch]?*anyopaque = @splat(null),
    dspark_step_graphs_stoch: [spec_max_batch]?*anyopaque = @splat(null),

    // Device control scalars
    d_pos: *i32 = undefined,
    d_tokens: [*]i32 = undefined, // [prefill_chunk_max]
    d_out_tokens: [*]i32 = undefined, // [8]
    d_anchor: *i32 = undefined,
    d_drafts: [*]i32 = undefined, // [8]
    d_accepted: [*]i32 = undefined, // [8]
    d_num_acc: *i32 = undefined,
    d_draft_is_delta: *i32 = undefined,
    d_sample_cfg: *cuda.CSampleConfig = undefined,

    // 48 effective layers x 4 conv states (contiguous block for 1-call memset reset + 0.003ms rollback!)
    conv_base: *anyopaque = undefined,
    conv_hist_base: [*]u8 = undefined, // [8 * conv_total_bytes] for exact B=2..8 rollback
    conv_total_bytes: u64 = 0,
    k_conv_states: [iw.effective_layers][*]f32 = undefined, // [3 * 1024]
    v_conv_states: [iw.effective_layers][*]f32 = undefined, // [3 * 1024]
    attn_conv_states: [iw.effective_layers][*]f32 = undefined, // [3 * 2304]
    mlp_conv_states: [iw.effective_layers][*]f32 = undefined, // [3 * 2304]

    // KV caches: 8 global (max_seq) + 40 SWA (2048 ring)
    eff_is_global: [iw.effective_layers]bool = @splat(false),
    eff_kv_idx: [iw.effective_layers]u32 = @splat(0),
    global_k: [iw.global_effective_count]*anyopaque = undefined,
    global_v: [iw.global_effective_count]*anyopaque = undefined,
    global_ks: [iw.global_effective_count]?*anyopaque = @splat(null),
    global_vs: [iw.global_effective_count]?*anyopaque = @splat(null),
    swa_k: [iw.swa_effective_count]*anyopaque = undefined,
    swa_v: [iw.swa_effective_count]*anyopaque = undefined,
    swa_ks: [iw.swa_effective_count]?*anyopaque = @splat(null),
    swa_vs: [iw.swa_effective_count]?*anyopaque = @splat(null),

    // DSpark 3-layer drafter caches & scratch (allocated when weights.dspark.loaded != 0)
    ds_k: [iw.mtp_layer_count]?*anyopaque = @splat(null),
    ds_v: [iw.mtp_layer_count]?*anyopaque = @splat(null),
    ds_ks: [iw.mtp_layer_count]?*anyopaque = @splat(null),
    ds_vs: [iw.mtp_layer_count]?*anyopaque = @splat(null),
    ds_cap: [iw.mtp_layer_count]i32 = @splat(0),
    d_ds_taps: ?[*]f32 = null, // [4, prefill_chunk_max, H]
    d_ds_mix_h: ?*anyopaque = null, // [3, prefill_chunk_max, H] FP16
    d_ds_kv_tmp: ?[*]f32 = null, // [8, 2 * kv_dim]
    d_ds_f_ring: ?[*]f32 = null, // [16, H]
    d_ds_ws: ?[*]f32 = null, // [320000 + 7 * Vd]
    d_ds_draft_probs: ?[*]f32 = null, // [7 * Vd]
    d_ds_draft_q_sel: ?[*]f32 = null, // [7]
    d_ds_conf: ?[*]f32 = null, // [7]

    // Activations & scratch (sized for prefill_chunk_max = 256)
    d_x: [*]f32 = undefined, // [B, 2304]
    d_block_states: [*]f32 = undefined, // [4, B, 2304]
    d_pre_loop_h: [*]f32 = undefined, // [B, 2304]
    d_prev_loop_b2: [*]f32 = undefined, // [B, 2304]
    d_prev_loop_h: [*]f32 = undefined, // [B, 2304]
    d_msgs: [*]f32 = undefined, // [4, B, 2304]
    d_att_in: [*]f32 = undefined, // [3, B, 2304]
    d_mlp_in: [*]f32 = undefined, // [B, 2304]
    d_q_in_h: *anyopaque = undefined, // [B, 2304] FP16
    d_k_in_h: *anyopaque = undefined, // [B, 2304] FP16
    d_v_in_h: *anyopaque = undefined, // [B, 2304] FP16
    d_mlp_in_h: *anyopaque = undefined, // [B, 2304] FP16

    d_q: [*]f32 = undefined, // [B, 3072]
    d_k: [*]f32 = undefined, // [B, 1024]
    d_v: [*]f32 = undefined, // [B, 1024]
    d_r: [*]f32 = undefined, // [B, 384]
    d_gate: [*]f32 = undefined, // [B, 3072]
    d_sink: [*]f32 = undefined, // [B, 24]
    d_k_dyn: [*]f32 = undefined, // [B, 32]
    d_v_dyn: [*]f32 = undefined, // [B, 32]
    d_rel_bias: [*]f32 = undefined, // [B, 24, 1024]
    d_attn_o_h: *anyopaque = undefined, // [B, 3072] FP16
    d_y: [*]f32 = undefined, // [B, 2304]
    d_split_buf: [*]f32 = undefined, // [8 * 24 * 64 * 132]
    d_bf16_scratch: *anyopaque = undefined, // [3 * B * 2 * H] BF16
    d_w_bf16_scratch: *anyopaque = undefined, // [3072 * 2304] BF16 (14.16 MiB for FP8 prefill dequant)
    d_mg_z: [*]f32 = undefined, // [3 * B * 64]
    d_mg_out: [*]f32 = undefined, // [3 * B * H]
    d_router_logits: [*]f32 = undefined, // [B * 128]

    // MoE scratch
    d_topk_ids: [*]i32 = undefined, // [B * 8]
    d_topk_weights: [*]f32 = undefined, // [B * 8]
    d_inter_h: *anyopaque = undefined, // [B * 8 * 1152] FP16
    d_exp_offsets: [*]i32 = undefined, // [129]
    d_sorted_pairs: [*]i32 = undefined, // [B * 8]

    // LM Head / Sampler scratch
    d_logits: [*]f32 = undefined, // [8 * 200058] for batched stochastic verify!
    d_lm_val: [*]f32 = undefined, // [8 * 1024]
    d_lm_idx: [*]i32 = undefined, // [8 * 1024]

    // Pinned host staging & O(1) prompt lookup
    h_tok_in: [*]i32 = undefined,
    h_tok_out: [*]i32 = undefined, // [16]: [0..7] tokens, [8] num_acc
    h_ds_conf: [*]f32 = undefined, // [8]: DSpark per-step top-1 confidence for dynamic cutoff
    h_history: []i32 = &.{},
    lookup_idx: PromptLookupIndex = .{},

    // Host-RAM 12-Checkpoint Swarm Prefix KV + SConv + DSpark Cache
    prefix_cache_enabled: bool = false,
    prefix_seq: u64 = 0,
    prefix_cached_tokens_last: usize = 0,
    prefix_cache_hits: u64 = 0,
    prefix_cache_misses: u64 = 0,
    prefix_cached_tokens_total: u64 = 0,
    gpu_kv_resident_slot: ?usize = null,
    checkpoints: [prefix_checkpoints_max]PrefixCheckpoint = @splat(.{}),

    pub fn prefix_cache_used_slots(self: *const Inkling2Engine) usize {
        var used: usize = 0;
        for (&self.checkpoints) |*cp| {
            if (cp.valid) used += 1;
        }
        return used;
    }

    pub fn prefix_cache_host_bytes(self: *const Inkling2Engine) usize {
        var total: usize = 0;
        for (&self.checkpoints) |*cp| {
            if (cp.valid) total += cp.host_bytes;
        }
        return total;
    }

    pub fn clear_prefix_cache(self: *Inkling2Engine) void {
        self.gpu_kv_resident_slot = null;
        for (&self.checkpoints) |*cp| cp.deinit();
    }

    pub fn init(
        self: *Inkling2Engine,
        weights: *const iw.Inkling2Weights,
        max_seq: u32,
        use_graphs: bool,
        kv_format: constants.KVFormat,
        swa_kv_format: constants.KVFormat,
    ) void {
        const has_ds = (weights.dspark.loaded != 0);
        self.* = .{
            .weights = weights,
            .kv_format = kv_format,
            .swa_kv_format = swa_kv_format,
            .max_seq = max_seq,
            .use_graphs = use_graphs,
            .has_dspark = has_ds,
        };
        sys.check_cuda(cuda.le5090_cuda_stream_create(&self.stream));

        var g_i: u32 = 0;
        var s_i: u32 = 0;
        var eff: u32 = 0;
        while (eff < iw.effective_layers) : (eff += 1) {
            const phys = effective_to_physical(eff);
            if (iw.is_global_physical(phys)) {
                self.eff_is_global[eff] = true;
                self.eff_kv_idx[eff] = g_i;
                g_i += 1;
            } else {
                self.eff_is_global[eff] = false;
                self.eff_kv_idx[eff] = s_i;
                s_i += 1;
            }
        }
        sys.check(g_i == iw.global_effective_count);
        sys.check(s_i == iw.swa_effective_count);

        const g_data_bytes = kv_data_bytes(max_seq, kv_format);
        const g_scale_bytes = kv_scale_bytes(max_seq, kv_format);
        const swa_data_bytes = kv_data_bytes(iw.swa_ring_cap, swa_kv_format);
        const swa_scale_bytes = kv_scale_bytes(iw.swa_ring_cap, swa_kv_format);

        const ds_local_bytes = kv_data_bytes(iw.dspark_local_ring_cap, .bf16);
        const ds_global_cap: u32 = max_seq;
        const ds_global_data_bytes = kv_data_bytes(ds_global_cap, kv_format);
        const ds_global_scale_bytes = kv_scale_bytes(ds_global_cap, kv_format);
        const ds_vd: u64 = if (has_ds) @intCast(weights.dspark.draft_vocab_size) else 0;
        const ds_ws_floats: u64 = 320_000 + 7 * ds_vd;

        const kv_conv_each = align256(@as(u64, iw.kv_dim) * 3 * 4);
        const h_conv_each = align256(@as(u64, iw.hidden_dim) * 3 * 4);
        const conv_tot = @as(u64, iw.effective_layers) * (kv_conv_each * 2 + h_conv_each * 2);
        self.conv_total_bytes = conv_tot;

        const B: u64 = prefill_chunk_max;
        const H: u64 = iw.hidden_dim;

        var total: u64 = 0;
        total += align256(4); // d_pos
        total += align256(B * 4); // d_tokens
        total += align256(8 * 4); // d_out_tokens
        total += align256(4); // d_anchor
        total += align256(8 * 4); // d_drafts
        total += align256(8 * 4); // d_accepted
        total += align256(4); // d_num_acc
        total += align256(4); // d_draft_is_delta
        total += align256(@sizeOf(cuda.CSampleConfig));
        total += conv_tot;
        total += align256(spec_max_batch * conv_tot);

        total += @as(u64, iw.global_effective_count) * (align256(g_data_bytes) * 2 + align256(g_scale_bytes) * 2);
        total += @as(u64, iw.swa_effective_count) * (align256(swa_data_bytes) * 2 + align256(swa_scale_bytes) * 2);

        if (has_ds) {
            total += align256(ds_local_bytes) * 4; // L0 & L2 local BF16 K+V
            total += align256(ds_global_data_bytes) * 2 + align256(ds_global_scale_bytes) * 2; // L1 global K+V
            total += align256(4 * B * H * 4); // d_ds_taps
            total += align256(3 * B * H * 2); // d_ds_mix_h
            total += align256(8 * 2 * iw.kv_dim * 4); // d_ds_kv_tmp
            total += align256(16 * H * 4); // d_ds_f_ring
            total += align256(ds_ws_floats * 4); // d_ds_ws
            total += align256(7 * ds_vd * 4); // d_ds_draft_probs
            total += align256(7 * 4); // d_ds_draft_q_sel
            total += align256(7 * 4); // d_ds_conf
        }

        total += align256(B * H * 4); // d_x
        total += align256(max_attn_res_blocks * B * H * 4); // d_block_states
        total += align256(B * H * 4) * 3; // pre_loop_h, prev_loop_b2, prev_loop_h
        total += align256(4 * B * H * 4); // d_msgs
        total += align256(3 * B * H * 4); // d_att_in
        total += align256(B * H * 4); // d_mlp_in
        total += align256(B * H * 2) * 4; // q/k/v/mlp_in_h
        total += align256(B * iw.q_dim * 4) * 2; // d_q, d_gate
        total += align256(B * iw.kv_dim * 4) * 2; // d_k, d_v
        total += align256(B * iw.rel_dim * 4); // d_r
        total += align256(B * iw.num_heads * 4); // d_sink
        total += align256(B * 32 * 4) * 2; // d_k_dyn, d_v_dyn
        total += align256(B * iw.num_heads * iw.rel_extent * 4); // d_rel_bias
        total += align256(B * iw.q_dim * 2); // d_attn_o_h
        total += align256(B * H * 4); // d_y
        total += align256(8 * iw.num_heads * iw.split_k * (iw.head_dim + 4) * 4); // d_split_buf
        total += align256(3 * B * (2 * H) * 2); // d_bf16_scratch
        total += align256(@as(u64, iw.q_dim) * H * 2); // d_w_bf16_scratch (14.16 MiB)
        total += align256(3 * B * iw.gate_rank * 4); // d_mg_z
        total += align256(3 * B * H * 4); // d_mg_out
        total += align256(B * iw.num_experts * 4); // d_router_logits

        total += align256(B * iw.top_k * 4) * 2; // d_topk_ids, d_topk_weights
        total += align256(B * iw.top_k * iw.intermediate_dim * 2); // d_inter_h
        total += align256(260 * 4); // d_exp_offsets[129] + num_active[1] + active_experts[128]
        total += align256(B * iw.top_k * 4); // d_sorted_pairs

        total += align256(@as(u64, spec_max_batch) * iw.unpadded_vocab_size * 4); // d_logits [8, 200058]
        total += align256(8 * iw.lm_head_blocks * 4) * 2; // d_lm_val, d_lm_idx

        self.arena = arena_mod.GpuArena.init(total);

        self.d_pos = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_tokens = self.arena.alloc_many(i32, prefill_chunk_max);
        self.d_out_tokens = self.arena.alloc_many(i32, 8);
        self.d_anchor = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_drafts = self.arena.alloc_many(i32, 8);
        self.d_accepted = self.arena.alloc_many(i32, 8);
        self.d_num_acc = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_draft_is_delta = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_sample_cfg = @ptrCast(@alignCast(self.arena.alloc_raw(@sizeOf(cuda.CSampleConfig))));

        const conv_start = self.arena.used;
        self.conv_base = @ptrCast(self.arena.base.? + conv_start);
        var e: u32 = 0;
        while (e < iw.effective_layers) : (e += 1) {
            self.k_conv_states[e] = self.arena.alloc_many(f32, iw.kv_dim * 3);
            self.v_conv_states[e] = self.arena.alloc_many(f32, iw.kv_dim * 3);
            self.attn_conv_states[e] = self.arena.alloc_many(f32, iw.hidden_dim * 3);
            self.mlp_conv_states[e] = self.arena.alloc_many(f32, iw.hidden_dim * 3);
        }
        sys.check(self.arena.used - conv_start == conv_tot);
        self.conv_hist_base = @ptrCast(self.arena.alloc_raw(spec_max_batch * conv_tot));

        var gi: u32 = 0;
        while (gi < iw.global_effective_count) : (gi += 1) {
            self.global_k[gi] = self.arena.alloc_raw(g_data_bytes);
            self.global_v[gi] = self.arena.alloc_raw(g_data_bytes);
            if (g_scale_bytes > 0) {
                self.global_ks[gi] = self.arena.alloc_raw(g_scale_bytes);
                self.global_vs[gi] = self.arena.alloc_raw(g_scale_bytes);
            }
        }
        var si: u32 = 0;
        while (si < iw.swa_effective_count) : (si += 1) {
            self.swa_k[si] = self.arena.alloc_raw(swa_data_bytes);
            self.swa_v[si] = self.arena.alloc_raw(swa_data_bytes);
            if (swa_scale_bytes > 0) {
                self.swa_ks[si] = self.arena.alloc_raw(swa_scale_bytes);
                self.swa_vs[si] = self.arena.alloc_raw(swa_scale_bytes);
            }
        }

        if (has_ds) {
            var dl: u32 = 0;
            while (dl < iw.mtp_layer_count) : (dl += 1) {
                if (iw.is_dspark_local_layer(dl)) {
                    self.ds_cap[dl] = @intCast(iw.dspark_local_ring_cap);
                    self.ds_k[dl] = self.arena.alloc_raw(ds_local_bytes);
                    self.ds_v[dl] = self.arena.alloc_raw(ds_local_bytes);
                } else {
                    self.ds_cap[dl] = @intCast(ds_global_cap);
                    self.ds_k[dl] = self.arena.alloc_raw(ds_global_data_bytes);
                    self.ds_v[dl] = self.arena.alloc_raw(ds_global_data_bytes);
                    if (ds_global_scale_bytes > 0) {
                        self.ds_ks[dl] = self.arena.alloc_raw(ds_global_scale_bytes);
                        self.ds_vs[dl] = self.arena.alloc_raw(ds_global_scale_bytes);
                    }
                }
            }
            self.d_ds_taps = self.arena.alloc_many(f32, 4 * prefill_chunk_max * iw.hidden_dim);
            self.d_ds_mix_h = self.arena.alloc_raw(3 * B * H * 2);
            self.d_ds_kv_tmp = self.arena.alloc_many(f32, 8 * 2 * iw.kv_dim);
            self.d_ds_f_ring = self.arena.alloc_many(f32, 16 * iw.hidden_dim);
            self.d_ds_ws = self.arena.alloc_many(f32, @intCast(ds_ws_floats));
            self.d_ds_draft_probs = self.arena.alloc_many(f32, @intCast(7 * ds_vd));
            self.d_ds_draft_q_sel = self.arena.alloc_many(f32, 7);
            self.d_ds_conf = self.arena.alloc_many(f32, 7);
        }

        self.d_x = self.arena.alloc_many(f32, prefill_chunk_max * iw.hidden_dim);
        self.d_block_states = self.arena.alloc_many(f32, max_attn_res_blocks * prefill_chunk_max * iw.hidden_dim);
        self.d_pre_loop_h = self.arena.alloc_many(f32, prefill_chunk_max * iw.hidden_dim);
        self.d_prev_loop_b2 = self.arena.alloc_many(f32, prefill_chunk_max * iw.hidden_dim);
        self.d_prev_loop_h = self.arena.alloc_many(f32, prefill_chunk_max * iw.hidden_dim);
        self.d_msgs = self.arena.alloc_many(f32, 4 * prefill_chunk_max * iw.hidden_dim);
        self.d_att_in = self.arena.alloc_many(f32, 3 * prefill_chunk_max * iw.hidden_dim);
        self.d_mlp_in = self.arena.alloc_many(f32, prefill_chunk_max * iw.hidden_dim);
        self.d_q_in_h = self.arena.alloc_raw(B * H * 2);
        self.d_k_in_h = self.arena.alloc_raw(B * H * 2);
        self.d_v_in_h = self.arena.alloc_raw(B * H * 2);
        self.d_mlp_in_h = self.arena.alloc_raw(B * H * 2);

        self.d_q = self.arena.alloc_many(f32, prefill_chunk_max * iw.q_dim);
        self.d_gate = self.arena.alloc_many(f32, prefill_chunk_max * iw.q_dim);
        self.d_k = self.arena.alloc_many(f32, prefill_chunk_max * iw.kv_dim);
        self.d_v = self.arena.alloc_many(f32, prefill_chunk_max * iw.kv_dim);
        self.d_r = self.arena.alloc_many(f32, prefill_chunk_max * iw.rel_dim);
        self.d_sink = self.arena.alloc_many(f32, prefill_chunk_max * iw.num_heads);
        self.d_k_dyn = self.arena.alloc_many(f32, prefill_chunk_max * 32);
        self.d_v_dyn = self.arena.alloc_many(f32, prefill_chunk_max * 32);
        self.d_rel_bias = self.arena.alloc_many(f32, prefill_chunk_max * iw.num_heads * iw.rel_extent);
        self.d_attn_o_h = self.arena.alloc_raw(B * iw.q_dim * 2);
        self.d_y = self.arena.alloc_many(f32, prefill_chunk_max * iw.hidden_dim);
        self.d_split_buf = self.arena.alloc_many(f32, 8 * iw.num_heads * iw.split_k * (iw.head_dim + 4));
        self.d_bf16_scratch = self.arena.alloc_raw(3 * B * (2 * H) * 2);
        self.d_w_bf16_scratch = self.arena.alloc_raw(@as(u64, iw.q_dim) * H * 2);
        self.d_mg_z = self.arena.alloc_many(f32, 3 * prefill_chunk_max * iw.gate_rank);
        self.d_mg_out = self.arena.alloc_many(f32, 3 * prefill_chunk_max * iw.hidden_dim);
        self.d_router_logits = self.arena.alloc_many(f32, prefill_chunk_max * iw.num_experts);

        self.d_topk_ids = self.arena.alloc_many(i32, prefill_chunk_max * iw.top_k);
        self.d_topk_weights = self.arena.alloc_many(f32, prefill_chunk_max * iw.top_k);
        self.d_inter_h = self.arena.alloc_raw(B * iw.top_k * iw.intermediate_dim * 2);
        self.d_exp_offsets = self.arena.alloc_many(i32, 260);
        self.d_sorted_pairs = self.arena.alloc_many(i32, prefill_chunk_max * iw.top_k);

        self.d_logits = self.arena.alloc_many(f32, spec_max_batch * iw.unpadded_vocab_size);
        self.d_lm_val = self.arena.alloc_many(f32, 8 * iw.lm_head_blocks);
        self.d_lm_idx = self.arena.alloc_many(i32, 8 * iw.lm_head_blocks);

        sys.check(self.arena.used == self.arena.cap);

        var hp_in: ?*anyopaque = null;
        var hp_out: ?*anyopaque = null;
        var hp_conf: ?*anyopaque = null;
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&hp_in, 16 * 4, 0));
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&hp_out, 16 * 4, 0));
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&hp_conf, 8 * 4, 0));
        self.h_tok_in = @ptrCast(@alignCast(hp_in.?));
        self.h_tok_out = @ptrCast(@alignCast(hp_out.?));
        self.h_ds_conf = @ptrCast(@alignCast(hp_conf.?));
        self.h_history = sys.alloc_zeroed(i32, max_seq);
        self.lookup_idx = PromptLookupIndex.init(max_seq);

        const kv_gib = @as(f64, @floatFromInt(@as(u64, iw.global_effective_count) * (g_data_bytes + g_scale_bytes) * 2 +
            @as(u64, iw.swa_effective_count) * (swa_data_bytes + swa_scale_bytes) * 2)) / (1024.0 * 1024.0 * 1024.0);
        sys.print(
            "[inkling2-engine] Init OK (max_seq={d}, kv={s}, swa_kv={s}, kv_vram={d:.2} GiB, total_arena={d:.2} GiB, graphs={s}, dspark={s})\n",
            .{
                max_seq,
                kv_format.name(),
                swa_kv_format.name(),
                kv_gib,
                @as(f64, @floatFromInt(self.arena.cap)) / (1024.0 * 1024.0 * 1024.0),
                if (use_graphs) "ON" else "OFF",
                if (has_ds) "ON" else "OFF",
            },
        );
    }

    pub fn enable_prefix_cache(self: *Inkling2Engine) void {
        self.prefix_cache_enabled = true;
    }

    pub fn deinit(self: *Inkling2Engine) void {
        if (self.stream) |s| _ = cuda.le5090_cuda_stream_sync(s);
        for (&self.checkpoints) |*cp| cp.deinit();
        if (self.decode_graph_greedy) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        if (self.decode_graph_stoch) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        for (&self.verify_graphs_greedy) |*vg| {
            if (vg.*) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        }
        for (&self.verify_graphs_stoch) |*vg| {
            if (vg.*) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        }
        for (&self.dspark_draft_graphs_greedy) |*dg| {
            if (dg.*) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        }
        for (&self.dspark_draft_graphs_stoch) |*dg| {
            if (dg.*) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        }
        for (&self.dspark_step_graphs_greedy) |*sg| {
            if (sg.*) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        }
        for (&self.dspark_step_graphs_stoch) |*sg| {
            if (sg.*) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        }
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_tok_in));
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_tok_out));
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_ds_conf));
        sys.free_slice(i32, self.h_history);
        self.lookup_idx.deinit();
        self.arena.deinit();
        if (self.stream) |s| _ = cuda.le5090_cuda_stream_destroy(s);
        self.* = .{};
    }

    inline fn conv_hist_for(self: *const Inkling2Engine, state_ptr: [*]f32, record_hist: bool) ?[*]f32 {
        if (!record_hist) return null;
        const off = @intFromPtr(state_ptr) - @intFromPtr(self.conv_base);
        return @ptrCast(@alignCast(self.conv_hist_base + off));
    }

    pub fn reset(self: *Inkling2Engine) void {
        self.cur_pos = 0;
        self.gpu_kv_resident_slot = null;
        sys.check_cuda(cuda.le5090_cuda_memset_async(@ptrCast(self.d_pos), 0, 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_memset_async(self.conv_base, 0, @intCast(self.conv_total_bytes), self.stream));
        if (self.d_ds_f_ring) |fr| {
            sys.check_cuda(cuda.le5090_cuda_memset_async(@ptrCast(fr), 0, 16 * iw.hidden_dim * 4, self.stream));
        }
    }

    fn try_restore_prefix(self: *Inkling2Engine, prompt: []const i32) usize {
        if (!self.prefix_cache_enabled or prompt.len < 64) return 0;
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (&self.checkpoints, 0..) |*cp, i| {
            if (!cp.valid or cp.len >= prompt.len) continue;
            // Must match the ENTIRE saved checkpoint (SWA/SConv state is exact at cp.len!)
            if (cp.len > best_len and std.mem.eql(i32, cp.tokens[0..cp.len], prompt[0..cp.len])) {
                best_len = cp.len;
                best_idx = i;
            }
        }
        const idx = best_idx orelse {
            self.prefix_cache_misses += 1;
            return 0;
        };
        var cp = &self.checkpoints[idx];
        self.prefix_seq += 1;
        cp.last_used_seq = self.prefix_seq;
        self.prefix_cache_hits += 1;
        self.prefix_cached_tokens_total += cp.len;

        const s = self.stream;
        const kv_already_on_gpu = (self.gpu_kv_resident_slot != null and self.gpu_kv_resident_slot.? == idx);
        // SWA ring has 2x window capacity (2048 slots for 1024 window): as long as decode advanced <= 1024 tokens
        // beyond cp.len, all 40 SWA layers' [cp.len-1024 .. cp.len-1] slots remain 100% intact in GPU VRAM!
        const swa_already_on_gpu = (kv_already_on_gpu and self.cur_pos >= cp.len and (self.cur_pos - cp.len) <= iw.swa_window);
        const ds_local_already_on_gpu = (kv_already_on_gpu and self.cur_pos >= cp.len and (self.cur_pos - cp.len) <= (iw.dspark_local_ring_cap - iw.swa_window));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.conv_base, @ptrCast(cp.conv_buf.ptr), cp.conv_buf.len, s));

        if (!swa_already_on_gpu) {
            var si: u32 = 0;
            while (si < iw.swa_effective_count) : (si += 1) {
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.swa_k[si], @ptrCast(cp.swa_k[si].ptr), cp.swa_k[si].len, s));
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.swa_v[si], @ptrCast(cp.swa_v[si].ptr), cp.swa_v[si].len, s));
                if (self.swa_ks[si]) |ks| {
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(ks, @ptrCast(cp.swa_ks[si].ptr), cp.swa_ks[si].len, s));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.swa_vs[si].?, @ptrCast(cp.swa_vs[si].ptr), cp.swa_vs[si].len, s));
                }
            }
        }
        if (!kv_already_on_gpu) {
            var gi: u32 = 0;
            while (gi < iw.global_effective_count) : (gi += 1) {
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.global_k[gi], @ptrCast(cp.global_k[gi].ptr), cp.global_k[gi].len, s));
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.global_v[gi], @ptrCast(cp.global_v[gi].ptr), cp.global_v[gi].len, s));
                if (self.global_ks[gi]) |ks| {
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(ks, @ptrCast(cp.global_ks[gi].ptr), cp.global_ks[gi].len, s));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.global_vs[gi].?, @ptrCast(cp.global_vs[gi].ptr), cp.global_vs[gi].len, s));
                }
            }
        }
        if (self.has_dspark) {
            var dl: u32 = 0;
            while (dl < iw.mtp_layer_count) : (dl += 1) {
                if (iw.is_dspark_local_layer(dl)) {
                    if (ds_local_already_on_gpu) continue;
                } else if (kv_already_on_gpu) {
                    continue;
                }
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.ds_k[dl].?, @ptrCast(cp.ds_k[dl].ptr), cp.ds_k[dl].len, s));
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.ds_v[dl].?, @ptrCast(cp.ds_v[dl].ptr), cp.ds_v[dl].len, s));
                if (self.ds_ks[dl]) |ks| {
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(ks, @ptrCast(cp.ds_ks[dl].ptr), cp.ds_ks[dl].len, s));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.ds_vs[dl].?, @ptrCast(cp.ds_vs[dl].ptr), cp.ds_vs[dl].len, s));
                }
            }
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_ds_f_ring.?), @ptrCast(cp.ds_f_ring.ptr), cp.ds_f_ring.len, s));
        }

        self.gpu_kv_resident_slot = idx;
        self.cur_pos = @intCast(cp.len);
        cuda.ink2_set_pos(self.d_pos, @intCast(cp.len), s);
        return cp.len;
    }

    fn save_prefix_checkpoint(self: *Inkling2Engine, prompt: []const i32) void {
        if (!self.prefix_cache_enabled or prompt.len < 64) return;
        // Skip if an identical checkpoint already exists
        for (&self.checkpoints) |*cp| {
            if (cp.valid and cp.len == prompt.len and std.mem.eql(i32, cp.tokens[0..cp.len], prompt)) {
                self.prefix_seq += 1;
                cp.last_used_seq = self.prefix_seq;
                return;
            }
        }

        // Swarm-friendly slot allocation:
        // 1) In-place session upgrade: if this prompt strictly extends an existing checkpoint
        //    (e.g. turn-end extending prompt-end, or Turn N+1 extending Turn N of the same agent),
        //    upgrade that exact slot in-place so each swarm agent occupies only 1 slot (0 LRU thrash!).
        const is_shielded = (prompt.len >= prefix_shield_tokens);
        var slot: ?usize = null;
        var best_ext_len: usize = 0;
        for (&self.checkpoints, 0..) |*cp, i| {
            if (!cp.valid or cp.len >= prompt.len) continue;
            if (!is_shielded and cp.shielded) continue;
            if (cp.len > best_ext_len and std.mem.eql(i32, cp.tokens[0..cp.len], prompt[0..cp.len])) {
                best_ext_len = cp.len;
                slot = i;
            }
        }

        // Count current shielded slots so at least (prefix_checkpoints_max - prefix_shield_max_slots)
        // unshielded scratch slots always remain available for short multi-turn requests!
        var shielded_count: usize = 0;
        for (&self.checkpoints) |*cp| {
            if (cp.valid and cp.shielded) shielded_count += 1;
        }
        // If we are promoting an unshielded slot to shielded when shielded slots are already full,
        // fall back to evicting the LRU shielded slot instead of exceeding prefix_shield_max_slots.
        if (slot) |si| {
            if (is_shielded and !self.checkpoints[si].shielded and shielded_count >= prefix_shield_max_slots) {
                slot = null;
            }
        }

        // 2) Pick an empty slot (unless shielded cap is already reached)
        if (slot == null and (!is_shielded or shielded_count < prefix_shield_max_slots)) {
            for (&self.checkpoints, 0..) |*cp, i| {
                if (!cp.valid) {
                    slot = i;
                    break;
                }
            }
        }

        // 3) LRU eviction within tier
        if (slot == null) {
            var oldest_seq: u64 = std.math.maxInt(u64);
            for (&self.checkpoints, 0..) |*cp, i| {
                if (!is_shielded and cp.shielded) continue;
                if (is_shielded and shielded_count >= prefix_shield_max_slots and !cp.shielded) continue;
                if (cp.last_used_seq < oldest_seq) {
                    oldest_seq = cp.last_used_seq;
                    slot = i;
                }
            }
        }
        const target_idx = slot orelse return;
        var cp = &self.checkpoints[target_idx];
        const is_extend = (cp.valid and cp.len < prompt.len and std.mem.eql(i32, cp.tokens[0..cp.len], prompt[0..cp.len]));
        const old_len_u32: u32 = if (is_extend) @intCast(cp.len) else 0;
        const old_bytes: usize = if (is_extend) cp.host_bytes else 0;
        if (!is_extend) {
            if (self.gpu_kv_resident_slot != null and self.gpu_kv_resident_slot.? == target_idx) self.gpu_kv_resident_slot = null;
            cp.deinit();
        }

        const len_u32: u32 = @intCast(prompt.len);
        const s = self.stream;

        // Compute exact host-RAM footprint of this checkpoint and enforce prefix_cache_max_bytes ceiling
        // by evicting LRU checkpoints (preferring non-shielded first, then oldest shielded) before allocating.
        const swa_d = kv_data_bytes(iw.swa_ring_cap, self.swa_kv_format);
        const swa_s = kv_scale_bytes(iw.swa_ring_cap, self.swa_kv_format);
        const g_d = kv_data_bytes(len_u32, self.kv_format);
        const g_s = kv_scale_bytes(len_u32, self.kv_format);
        const old_g_d: usize = if (is_extend) @intCast(kv_data_bytes(old_len_u32, self.kv_format)) else 0;
        const old_g_s: usize = if (is_extend) @intCast(kv_scale_bytes(old_len_u32, self.kv_format)) else 0;
        var need_bytes: usize = prompt.len * @sizeOf(i32) + @as(usize, @intCast(self.conv_total_bytes));
        need_bytes += iw.swa_effective_count * 2 * @as(usize, @intCast(swa_d + swa_s));
        need_bytes += iw.global_effective_count * 2 * @as(usize, @intCast(g_d + g_s));
        if (self.has_dspark) {
            const ds_loc_d = kv_data_bytes(iw.dspark_local_ring_cap, .bf16);
            var dl_est: u32 = 0;
            while (dl_est < iw.mtp_layer_count) : (dl_est += 1) {
                if (iw.is_dspark_local_layer(dl_est)) {
                    need_bytes += 2 * @as(usize, @intCast(ds_loc_d));
                } else {
                    need_bytes += 2 * @as(usize, @intCast(g_d + g_s));
                }
            }
            need_bytes += 16 * iw.hidden_dim * 4;
        }
        if (need_bytes > prefix_cache_max_bytes) return;
        const delta_bytes: usize = if (need_bytes > old_bytes) (need_bytes - old_bytes) else 0;
        while (self.prefix_cache_host_bytes() + delta_bytes > prefix_cache_max_bytes) {
            var evict_idx: ?usize = null;
            var evict_seq: u64 = std.math.maxInt(u64);
            for (&self.checkpoints, 0..) |*ecp, ei| {
                if (!ecp.valid or ei == target_idx) continue;
                if (!is_shielded and ecp.shielded) continue;
                if (ecp.last_used_seq < evict_seq) {
                    evict_seq = ecp.last_used_seq;
                    evict_idx = ei;
                }
            }
            if (evict_idx == null and is_shielded) {
                for (&self.checkpoints, 0..) |*ecp, ei| {
                    if (!ecp.valid or ei == target_idx) continue;
                    if (ecp.last_used_seq < evict_seq) {
                        evict_seq = ecp.last_used_seq;
                        evict_idx = ei;
                    }
                }
            }
            if (evict_idx) |ei| {
                if (self.gpu_kv_resident_slot != null and self.gpu_kv_resident_slot.? == ei) self.gpu_kv_resident_slot = null;
                self.checkpoints[ei].deinit();
            } else {
                return;
            }
        }

        if (is_extend) {
            cp.tokens = sys.realloc_uninit(i32, cp.tokens, prompt.len);
            @memcpy(cp.tokens[old_len_u32..prompt.len], prompt[old_len_u32..prompt.len]);
        } else {
            cp.tokens = sys.alloc_uninit(i32, prompt.len);
            @memcpy(cp.tokens, prompt);
            cp.conv_buf = sys.alloc_uninit(u8, @intCast(self.conv_total_bytes));
        }
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.conv_buf.ptr), self.conv_base, cp.conv_buf.len, s));

        const swa_delta_ok = (is_extend and (len_u32 - old_len_u32) < iw.swa_ring_cap);
        const swa_d_per_tok: usize = @intCast(kv_data_bytes(1, self.swa_kv_format));
        const swa_s_per_tok: usize = @intCast(kv_scale_bytes(1, self.swa_kv_format));
        var si: u32 = 0;
        while (si < iw.swa_effective_count) : (si += 1) {
            if (!is_extend) {
                cp.swa_k[si] = sys.alloc_uninit(u8, @intCast(swa_d));
                cp.swa_v[si] = sys.alloc_uninit(u8, @intCast(swa_d));
            }
            if (swa_delta_ok) {
                copy_ring_delta_d2h(cp.swa_k[si].ptr, self.swa_k[si], old_len_u32, len_u32, iw.swa_ring_cap, swa_d_per_tok, s);
                copy_ring_delta_d2h(cp.swa_v[si].ptr, self.swa_v[si], old_len_u32, len_u32, iw.swa_ring_cap, swa_d_per_tok, s);
            } else {
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.swa_k[si].ptr), self.swa_k[si], @intCast(swa_d), s));
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.swa_v[si].ptr), self.swa_v[si], @intCast(swa_d), s));
            }
            if (swa_s > 0) {
                if (!is_extend) {
                    cp.swa_ks[si] = sys.alloc_uninit(u8, @intCast(swa_s));
                    cp.swa_vs[si] = sys.alloc_uninit(u8, @intCast(swa_s));
                }
                if (swa_delta_ok) {
                    copy_ring_delta_d2h(cp.swa_ks[si].ptr, self.swa_ks[si].?, old_len_u32, len_u32, iw.swa_ring_cap, swa_s_per_tok, s);
                    copy_ring_delta_d2h(cp.swa_vs[si].ptr, self.swa_vs[si].?, old_len_u32, len_u32, iw.swa_ring_cap, swa_s_per_tok, s);
                } else {
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.swa_ks[si].ptr), self.swa_ks[si].?, @intCast(swa_s), s));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.swa_vs[si].ptr), self.swa_vs[si].?, @intCast(swa_s), s));
                }
            }
        }

        const gd_u: usize = @intCast(g_d);
        const gs_u: usize = @intCast(g_s);
        var gi: u32 = 0;
        while (gi < iw.global_effective_count) : (gi += 1) {
            if (is_extend) {
                cp.global_k[gi] = sys.realloc_uninit(u8, cp.global_k[gi], gd_u);
                cp.global_v[gi] = sys.realloc_uninit(u8, cp.global_v[gi], gd_u);
            } else {
                cp.global_k[gi] = sys.alloc_uninit(u8, gd_u);
                cp.global_v[gi] = sys.alloc_uninit(u8, gd_u);
            }
            const gk_src: [*]const u8 = @ptrCast(self.global_k[gi]);
            const gv_src: [*]const u8 = @ptrCast(self.global_v[gi]);
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.global_k[gi].ptr + old_g_d), @ptrCast(gk_src + old_g_d), gd_u - old_g_d, s));
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.global_v[gi].ptr + old_g_d), @ptrCast(gv_src + old_g_d), gd_u - old_g_d, s));
            if (gs_u > 0) {
                if (is_extend) {
                    cp.global_ks[gi] = sys.realloc_uninit(u8, cp.global_ks[gi], gs_u);
                    cp.global_vs[gi] = sys.realloc_uninit(u8, cp.global_vs[gi], gs_u);
                } else {
                    cp.global_ks[gi] = sys.alloc_uninit(u8, gs_u);
                    cp.global_vs[gi] = sys.alloc_uninit(u8, gs_u);
                }
                const gks_src: [*]const u8 = @ptrCast(self.global_ks[gi].?);
                const gvs_src: [*]const u8 = @ptrCast(self.global_vs[gi].?);
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.global_ks[gi].ptr + old_g_s), @ptrCast(gks_src + old_g_s), gs_u - old_g_s, s));
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.global_vs[gi].ptr + old_g_s), @ptrCast(gvs_src + old_g_s), gs_u - old_g_s, s));
            }
        }

        if (self.has_dspark) {
            const ds_loc_d = kv_data_bytes(iw.dspark_local_ring_cap, .bf16);
            const ds_loc_per_tok: usize = @intCast(kv_data_bytes(1, .bf16));
            const ds_loc_delta_ok = (is_extend and (len_u32 - old_len_u32) < iw.dspark_local_ring_cap);
            var dl: u32 = 0;
            while (dl < iw.mtp_layer_count) : (dl += 1) {
                if (iw.is_dspark_local_layer(dl)) {
                    if (!is_extend) {
                        cp.ds_k[dl] = sys.alloc_uninit(u8, @intCast(ds_loc_d));
                        cp.ds_v[dl] = sys.alloc_uninit(u8, @intCast(ds_loc_d));
                    }
                    if (ds_loc_delta_ok) {
                        copy_ring_delta_d2h(cp.ds_k[dl].ptr, self.ds_k[dl].?, old_len_u32, len_u32, iw.dspark_local_ring_cap, ds_loc_per_tok, s);
                        copy_ring_delta_d2h(cp.ds_v[dl].ptr, self.ds_v[dl].?, old_len_u32, len_u32, iw.dspark_local_ring_cap, ds_loc_per_tok, s);
                    } else {
                        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.ds_k[dl].ptr), self.ds_k[dl].?, @intCast(ds_loc_d), s));
                        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.ds_v[dl].ptr), self.ds_v[dl].?, @intCast(ds_loc_d), s));
                    }
                } else {
                    if (is_extend) {
                        cp.ds_k[dl] = sys.realloc_uninit(u8, cp.ds_k[dl], gd_u);
                        cp.ds_v[dl] = sys.realloc_uninit(u8, cp.ds_v[dl], gd_u);
                    } else {
                        cp.ds_k[dl] = sys.alloc_uninit(u8, gd_u);
                        cp.ds_v[dl] = sys.alloc_uninit(u8, gd_u);
                    }
                    const dsk_src: [*]const u8 = @ptrCast(self.ds_k[dl].?);
                    const dsv_src: [*]const u8 = @ptrCast(self.ds_v[dl].?);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.ds_k[dl].ptr + old_g_d), @ptrCast(dsk_src + old_g_d), gd_u - old_g_d, s));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.ds_v[dl].ptr + old_g_d), @ptrCast(dsv_src + old_g_d), gd_u - old_g_d, s));
                    if (gs_u > 0) {
                        if (is_extend) {
                            cp.ds_ks[dl] = sys.realloc_uninit(u8, cp.ds_ks[dl], gs_u);
                            cp.ds_vs[dl] = sys.realloc_uninit(u8, cp.ds_vs[dl], gs_u);
                        } else {
                            cp.ds_ks[dl] = sys.alloc_uninit(u8, gs_u);
                            cp.ds_vs[dl] = sys.alloc_uninit(u8, gs_u);
                        }
                        const dsks_src: [*]const u8 = @ptrCast(self.ds_ks[dl].?);
                        const dsvs_src: [*]const u8 = @ptrCast(self.ds_vs[dl].?);
                        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.ds_ks[dl].ptr + old_g_s), @ptrCast(dsks_src + old_g_s), gs_u - old_g_s, s));
                        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.ds_vs[dl].ptr + old_g_s), @ptrCast(dsvs_src + old_g_s), gs_u - old_g_s, s));
                    }
                }
            }
            if (!is_extend) {
                cp.ds_f_ring = sys.alloc_uninit(u8, 16 * iw.hidden_dim * 4);
            }
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.ds_f_ring.ptr), @ptrCast(self.d_ds_f_ring.?), cp.ds_f_ring.len, s));
        }
        sys.check_cuda(cuda.le5090_cuda_stream_sync(s));

        self.gpu_kv_resident_slot = target_idx;
        self.prefix_seq += 1;
        cp.len = prompt.len;
        cp.host_bytes = need_bytes;
        cp.last_used_seq = self.prefix_seq;
        cp.shielded = is_shielded;
        cp.valid = true;
    }

    fn run_layer(
        self: *Inkling2Engine,
        phys_l: u32,
        eff_l: u32,
        pass_idx: u32,
        nb_blocks: *u32,
        batch_size: u32,
        record_conv_hist: bool,
    ) void {
        const w = self.weights;
        const lw = &w.layers[phys_l];
        const B: i32 = @intCast(batch_size);
        const B_u: usize = batch_size;
        const H_u: usize = iw.hidden_dim;
        const s = self.stream;

        // 1. Optional Cross-Pass Message Attention (loop pass 1 & 2)
        if (pass_idx > 0) {
            const loop_idx = phys_l - iw.loop_start;
            const mq = w.msg_queries.? + @as(usize, loop_idx) * 4 * H_u;
            cuda.ink2_attn_res(self.d_prev_loop_b2, 1, @intCast(prefill_chunk_max), self.d_prev_loop_h, mq, 4, self.d_msgs, B, s);
        }

        // 2. Attention Input (AttnRes + MessageGate + RMSNorm -> FP16)
        var xq_h: *anyopaque = self.d_q_in_h;
        var xk_h: *anyopaque = self.d_q_in_h;
        var xv_h: *anyopaque = self.d_q_in_h;

        if (!lw.is_global) {
            if (pass_idx == 0) {
                if (phys_l == 0) {
                    cuda.ink2_rmsnorm_f16(self.d_x, lw.attn_norm.?, self.d_q_in_h, B, s);
                } else {
                    cuda.ink2_attn_res_norm_f16(self.d_block_states, @intCast(nb_blocks.*), @intCast(prefill_chunk_max), self.d_x, lw.attn_query.?, lw.attn_norm.?, self.d_q_in_h, B, s);
                }
                xq_h = self.d_q_in_h;
                xk_h = self.d_q_in_h;
                xv_h = self.d_q_in_h;
            } else {
                cuda.ink2_attn_res(self.d_block_states, @intCast(nb_blocks.*), @intCast(prefill_chunk_max), self.d_x, lw.attn_query.?, 1, self.d_att_in, B, s);
                const msg_q = self.d_msgs + 0 * B_u * H_u;
                const msg_k = self.d_msgs + 1 * B_u * H_u;
                const msg_v = self.d_msgs + 2 * B_u * H_u;
                cuda.ink2_message_gate_qkv_norm_f16(
                    self.d_att_in, self.d_att_in, self.d_att_in,
                    msg_q, msg_k, msg_v,
                    lw.ctrl_attn.down.?, lw.ctrl_attn.forget.?, lw.ctrl_attn.gain.?, lw.attn_norm.?,
                    lw.ctrl_k.down.?, lw.ctrl_k.forget.?, lw.ctrl_k.gain.?, lw.attn_norm.?,
                    lw.ctrl_v.down.?, lw.ctrl_v.forget.?, lw.ctrl_v.gain.?, lw.attn_norm.?,
                    self.d_bf16_scratch, self.d_mg_z, self.d_mg_out,
                    self.d_q_in_h, self.d_k_in_h, self.d_v_in_h, B, s,
                );
                xq_h = self.d_q_in_h;
                xk_h = self.d_k_in_h;
                xv_h = self.d_v_in_h;
            }
        } else {
            cuda.ink2_attn_res(self.d_block_states, @intCast(nb_blocks.*), @intCast(prefill_chunk_max), self.d_x, lw.attn_query.?, 3, self.d_att_in, B, s);
            const aq = self.d_att_in + 0 * B_u * H_u;
            const ak = self.d_att_in + 1 * B_u * H_u;
            const av = self.d_att_in + 2 * B_u * H_u;
            if (pass_idx == 0) {
                cuda.ink2_rmsnorm_f16(aq, lw.q_input_norm.?, self.d_q_in_h, B, s);
                cuda.ink2_rmsnorm_f16(ak, lw.k_input_norm.?, self.d_k_in_h, B, s);
                cuda.ink2_rmsnorm_f16(av, lw.v_input_norm.?, self.d_v_in_h, B, s);
            } else {
                const msg_q = self.d_msgs + 0 * B_u * H_u;
                const msg_k = self.d_msgs + 1 * B_u * H_u;
                const msg_v = self.d_msgs + 2 * B_u * H_u;
                cuda.ink2_message_gate_qkv_norm_f16(
                    aq, ak, av,
                    msg_q, msg_k, msg_v,
                    lw.ctrl_attn.down.?, lw.ctrl_attn.forget.?, lw.ctrl_attn.gain.?, lw.q_input_norm.?,
                    lw.ctrl_k.down.?, lw.ctrl_k.forget.?, lw.ctrl_k.gain.?, lw.k_input_norm.?,
                    lw.ctrl_v.down.?, lw.ctrl_v.forget.?, lw.ctrl_v.gain.?, lw.v_input_norm.?,
                    self.d_bf16_scratch, self.d_mg_z, self.d_mg_out,
                    self.d_q_in_h, self.d_k_in_h, self.d_v_in_h, B, s,
                );
            }
            xq_h = self.d_q_in_h;
            xk_h = self.d_k_in_h;
            xv_h = self.d_v_in_h;
        }

        // 3. Attention Linear Projections (fused 1-launch for B=1..8; cuBLAS TC GEMMs for B > 8)
        if (batch_size <= 8) {
            cuda.ink2_fused_attn_projs(
                &lw.wq, &lw.wk, &lw.wv, &lw.wr, &lw.gate_attn, lw.attn_sink.?,
                lw.k_sconv_dyn, lw.v_sconv_dyn,
                xq_h, xk_h, xv_h,
                self.d_q, self.d_k, self.d_v, self.d_r, self.d_gate, self.d_sink,
                if (lw.is_global) self.d_k_dyn else null,
                if (lw.is_global) self.d_v_dyn else null,
                B, s,
            );
        } else {
            cuda.ink2_linear_h(&lw.wq, xq_h, self.d_q, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
            cuda.ink2_linear_h(&lw.wk, xk_h, self.d_k, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
            cuda.ink2_linear_h(&lw.wv, xv_h, self.d_v, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
            cuda.ink2_linear_h(&lw.wr, xq_h, self.d_r, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
            cuda.ink2_linear_h(&lw.gate_attn, xq_h, self.d_gate, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
            cuda.ink2_bf16_linear_h(lw.attn_sink.?, xq_h, self.d_sink, self.d_bf16_scratch, @intCast(iw.num_heads), @intCast(iw.hidden_dim), B, s);
            if (lw.is_global) {
                cuda.ink2_bf16_linear_h(lw.k_sconv_dyn.?, xk_h, self.d_k_dyn, self.d_bf16_scratch, 32, @intCast(iw.hidden_dim), B, s);
                cuda.ink2_bf16_linear_h(lw.v_sconv_dyn.?, xv_h, self.d_v_dyn, self.d_bf16_scratch, 32, @intCast(iw.hidden_dim), B, s);
            }
        }

        // 4. K & V SConv
        const hstride: usize = @intCast(self.conv_total_bytes / 4);
        if (lw.is_global) {
            cuda.ink2_dynamic_sconv(self.d_k, lw.k_sconv_w.?, self.d_k_dyn, self.k_conv_states[eff_l], self.conv_hist_for(self.k_conv_states[eff_l], record_conv_hist), hstride, B, s);
            cuda.ink2_dynamic_sconv(self.d_v, lw.v_sconv_w.?, self.d_v_dyn, self.v_conv_states[eff_l], self.conv_hist_for(self.v_conv_states[eff_l], record_conv_hist), hstride, B, s);
        } else {
            cuda.ink2_static_sconv(self.d_k, lw.k_sconv_w.?, self.k_conv_states[eff_l], self.conv_hist_for(self.k_conv_states[eff_l], record_conv_hist), hstride, @intCast(iw.kv_dim), B, s);
            cuda.ink2_static_sconv(self.d_v, lw.v_sconv_w.?, self.v_conv_states[eff_l], self.conv_hist_for(self.v_conv_states[eff_l], record_conv_hist), hstride, @intCast(iw.kv_dim), B, s);
        }

        // 5. Prep Q/R/K/V + Store KV Cache + Attention + Gated Output
        const kv_idx = self.eff_kv_idx[eff_l];
        const layer_kv_fmt = if (lw.is_global) self.kv_format else self.swa_kv_format;
        const kc = if (lw.is_global) self.global_k[kv_idx] else self.swa_k[kv_idx];
        const vc = if (lw.is_global) self.global_v[kv_idx] else self.swa_v[kv_idx];
        const ks = if (lw.is_global) self.global_ks[kv_idx] else self.swa_ks[kv_idx];
        const vs = if (lw.is_global) self.global_vs[kv_idx] else self.swa_vs[kv_idx];
        const kv_cap: i32 = if (lw.is_global) @intCast(self.max_seq) else @intCast(iw.swa_ring_cap);
        const is_g: i32 = if (lw.is_global) 1 else 0;

        cuda.ink2_prep_qkr_store_kv(
            self.d_q, lw.q_clip_scale.?,
            self.d_r, lw.rel_clip_scale.?, lw.rel_proj.?, self.d_rel_bias,
            self.d_k, self.d_v,
            kc, vc, ks, vs,
            @intFromEnum(layer_kv_fmt), kv_cap, is_g, B, self.d_pos, s,
        );
        cuda.ink2_attn_forward(
            self.d_q, self.d_gate, self.d_rel_bias, self.d_sink,
            kc, vc, ks, vs,
            @intFromEnum(layer_kv_fmt), is_g, self.d_split_buf, self.d_attn_o_h,
            B, self.d_pos, s,
        );

        // 6. Output Projection + Fused Post-Attention SConv + Optional Ablation + Block-Boundary / Residual
        cuda.ink2_linear_h(&lw.wo, self.d_attn_o_h, self.d_y, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);

        const abl = &w.ablation;
        const use_a_abl = abl.active and abl.attn_weight[eff_l] != 0.0;
        const a_dir: ?[*]const f32 = if (use_a_abl) abl.attn_dirs.? + @as(usize, eff_l) * H_u else null;
        const a_det: ?[*]const f32 = if (use_a_abl and abl.has_detectors) abl.attn_det.? + @as(usize, eff_l) * H_u else null;
        const blk_dst: ?[*]f32 = if (lw.is_boundary)
            self.d_block_states + @as(usize, nb_blocks.*) * @as(usize, prefill_chunk_max) * H_u
        else
            null;

        cuda.ink2_static_sconv_ablate_res(
            self.d_x, self.d_y, blk_dst,
            lw.attn_sconv_w.?, self.attn_conv_states[eff_l],
            self.conv_hist_for(self.attn_conv_states[eff_l], record_conv_hist), hstride,
            a_dir, a_det, abl.attn_weight[eff_l], abl.attn_offset[eff_l], abl.attn_threshold[eff_l],
            if (lw.is_boundary) 1 else 0, B, s,
        );
        if (lw.is_boundary) nb_blocks.* += 1;

        // 7. MLP Input
        if (pass_idx == 0) {
            cuda.ink2_attn_res_norm_f16(self.d_block_states, @intCast(nb_blocks.*), @intCast(prefill_chunk_max), self.d_x, lw.mlp_query.?, lw.mlp_norm.?, self.d_mlp_in_h, B, s);
        } else {
            cuda.ink2_attn_res(self.d_block_states, @intCast(nb_blocks.*), @intCast(prefill_chunk_max), self.d_x, lw.mlp_query.?, 1, self.d_mlp_in, B, s);
            const msg_mlp = self.d_msgs + 3 * B_u * H_u;
            cuda.ink2_message_gate_norm_f16(self.d_mlp_in, msg_mlp, lw.ctrl_mlp.down.?, lw.ctrl_mlp.forget.?, lw.ctrl_mlp.gain.?, lw.mlp_norm.?, self.d_bf16_scratch, self.d_mg_z, self.d_y, self.d_mlp_in_h, B, s);
        }

        // 8. 128-Expert Top-8 MoE (100% Official NVFP4 L0..19 & MXFP8 L20..23)
        cuda.ink2_moe_router(self.d_mlp_in_h, lw.router_w.?, lw.router_bias.?, self.d_router_logits, self.d_topk_ids, self.d_topk_weights, B, s);
        if (!lw.is_mxfp8) {
            cuda.ink2_moe_nvfp4(
                lw.w13_data.?, lw.w13_scale.?, lw.w13_factors.?,
                lw.w2_data.?, lw.w2_scale.?, lw.w2_factors.?,
                self.d_mlp_in_h, self.d_topk_ids, self.d_topk_weights,
                self.d_inter_h, self.d_exp_offsets, self.d_sorted_pairs,
                self.d_y, B, s,
            );
        } else {
            cuda.ink2_moe_mxfp8(
                lw.w13_data.?, lw.w13_scale.?,
                lw.w2_data.?, lw.w2_scale.?,
                self.d_mlp_in_h, self.d_topk_ids, self.d_topk_weights,
                self.d_inter_h, self.d_exp_offsets, self.d_sorted_pairs,
                self.d_y, B, s,
            );
        }

        // 9. Fused Post-MLP SConv + Optional Ablation + Residual Add
        const use_m_abl = abl.active and abl.mlp_weight[eff_l] != 0.0;
        const m_dir: ?[*]const f32 = if (use_m_abl) abl.mlp_dirs.? + @as(usize, eff_l) * H_u else null;
        const m_det: ?[*]const f32 = if (use_m_abl and abl.has_detectors) abl.mlp_det.? + @as(usize, eff_l) * H_u else null;
        cuda.ink2_static_sconv_ablate_res(
            self.d_x, self.d_y, null,
            lw.mlp_sconv_w.?, self.mlp_conv_states[eff_l],
            self.conv_hist_for(self.mlp_conv_states[eff_l], record_conv_hist), hstride,
            m_dir, m_det, abl.mlp_weight[eff_l], abl.mlp_offset[eff_l], abl.mlp_threshold[eff_l],
            0, B, s,
        );
    }

    fn run_all_layers(self: *Inkling2Engine, batch_size: u32, record_conv_hist: bool, commit_dspark: bool) void {
        self.run_all_layers_mm(batch_size, record_conv_hist, commit_dspark, 0, &.{}, &.{});
    }

    fn run_all_layers_mm(
        self: *Inkling2Engine,
        batch_size: u32,
        record_conv_hist: bool,
        commit_dspark: bool,
        chunk_off: usize,
        vis_embeds: []const f32,
        vis_spans: []const iv.Ink2VisSpan,
    ) void {
        const w = self.weights;
        const B: i32 = @intCast(batch_size);
        const state_bytes: usize = @as(usize, batch_size) * iw.hidden_dim * 4;
        const s = self.stream;
        const do_ds = commit_dspark and self.has_dspark;

        cuda.ink2_embed_norm(w.embed.?, w.embed_norm.?, self.d_tokens, self.d_x, B, s);

        if (vis_spans.len > 0) {
            const chunk_end = chunk_off + @as(usize, batch_size);
            for (vis_spans) |sp| {
                const ov0 = @max(sp.prompt_offset, chunk_off);
                const ov1 = @min(sp.prompt_offset + sp.token_count, chunk_end);
                if (ov0 < ov1) {
                    const cnt = ov1 - ov0;
                    const dst_tok = ov0 - chunk_off;
                    const src_tok = sp.embed_offset + (ov0 - sp.prompt_offset);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                        @ptrCast(self.d_x + dst_tok * iw.hidden_dim),
                        @ptrCast(vis_embeds[src_tok * iw.hidden_dim ..].ptr),
                        cnt * iw.hidden_dim * 4,
                        s,
                    ));
                }
            }
        }

        var nb: u32 = 0;
        var eff: u32 = 0;

        // Pre-loop: physical L0..5 (eff 0..5)
        var l: u32 = 0;
        while (l < iw.loop_start) : (l += 1) {
            if (do_ds and eff == 5) cuda.ink2_copy_taps(self.d_x, self.d_ds_taps.?, 0, B, s);
            self.run_layer(l, eff, 0, &nb, batch_size, record_conv_hist);
            eff += 1;
        }
        sys.check(nb == 1);
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.d_pre_loop_h), @ptrCast(self.d_x), state_bytes, s));

        // Loop Pass 0: physical L6..17 (eff 6..17)
        l = iw.loop_start;
        while (l < iw.loop_end) : (l += 1) {
            self.run_layer(l, eff, 0, &nb, batch_size, record_conv_hist);
            eff += 1;
        }
        sys.check(nb == 3);

        // Loop Passes 1 & 2: physical L6..17 (eff 18..29 and 30..41)
        var pass: u32 = 1;
        while (pass < iw.loop_passes) : (pass += 1) {
            const slot2_ptr = self.d_block_states + 2 * @as(usize, prefill_chunk_max) * iw.hidden_dim;
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.d_prev_loop_b2), @ptrCast(slot2_ptr), state_bytes, s));
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.d_prev_loop_h), @ptrCast(self.d_x), state_bytes, s));
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.d_x), @ptrCast(self.d_pre_loop_h), state_bytes, s));
            nb = 1;

            l = iw.loop_start;
            while (l < iw.loop_end) : (l += 1) {
                if (do_ds and eff == 23) cuda.ink2_copy_taps(self.d_x, self.d_ds_taps.?, 1, B, s);
                if (do_ds and eff == 41) cuda.ink2_copy_taps(self.d_x, self.d_ds_taps.?, 2, B, s);
                self.run_layer(l, eff, pass, &nb, batch_size, record_conv_hist);
                eff += 1;
            }
            sys.check(nb == 3);
        }

        // Post-loop: physical L18..23 (eff 42..47)
        l = iw.loop_end;
        while (l < iw.physical_layers) : (l += 1) {
            self.run_layer(l, eff, 0, &nb, batch_size, record_conv_hist);
            eff += 1;
        }
        sys.check(eff == iw.effective_layers);
        sys.check(nb == 4);

        // Final AttnRes + Final Norm (writes FP32 tap slot 3 + FP16 unembed input in 1 launch!)
        if (do_ds) {
            cuda.ink2_attn_res_norm_f32_f16(
                self.d_block_states, @intCast(nb), @intCast(prefill_chunk_max),
                self.d_x, w.final_output_query.?, w.final_norm.?,
                self.d_y, self.d_mlp_in_h, B, s,
            );
            cuda.ink2_copy_taps(self.d_y, self.d_ds_taps.?, 3, B, s);
            cuda.ink2_dspark_commit(
                &w.dspark,
                self.d_ds_taps.?,
                &self.ds_k, &self.ds_v, &self.ds_ks, &self.ds_vs,
                &self.ds_cap,
                @intFromEnum(self.kv_format),
                self.d_ds_f_ring.?,
                self.d_ds_mix_h.?,
                self.d_ds_kv_tmp.?,
                B, self.d_pos, s,
            );
        } else {
            cuda.ink2_attn_res_norm_f16(
                self.d_block_states, @intCast(nb), @intCast(prefill_chunk_max),
                self.d_x, w.final_output_query.?, w.final_norm.?,
                self.d_mlp_in_h, B, s,
            );
        }
    }

    fn launch_decode_body(self: *Inkling2Engine, stochastic: bool) void {
        self.run_all_layers(1, false, self.has_dspark);
        cuda.ink2_lm_head_sample(
            &self.weights.unembed,
            self.d_mlp_in_h,
            self.d_out_tokens,
            if (stochastic) self.d_logits else null,
            self.d_lm_val,
            self.d_lm_idx,
            if (stochastic) self.d_sample_cfg else null,
            self.d_pos,
            1,
            self.stream,
        );
        cuda.qwen38_add_pos(self.d_pos, 1, self.stream);
    }

    fn launch_dspark_draft_body(self: *Inkling2Engine, num_drafts: u32, stochastic: bool) void {
        cuda.ink2_dspark_draft(
            self.weights.embed.?,
            self.weights.embed_norm.?,
            &self.weights.dspark,
            self.d_anchor,
            self.d_pos,
            @intCast(num_drafts),
            &self.ds_k, &self.ds_v, &self.ds_ks, &self.ds_vs,
            &self.ds_cap,
            @intFromEnum(self.kv_format),
            self.d_split_buf,
            self.d_ds_f_ring.?,
            self.d_ds_ws.?,
            self.d_drafts,
            self.d_ds_conf,
            if (stochastic) self.d_sample_cfg else null,
            if (stochastic) self.d_ds_draft_probs else null,
            if (stochastic) self.d_ds_draft_q_sel else null,
            if (stochastic) self.d_draft_is_delta else null,
            self.stream,
        );
    }

    fn launch_verify_body(self: *Inkling2Engine, batch_size: u32, stochastic: bool) void {
        const k: i32 = @intCast(batch_size - 1);
        cuda.ink2_assemble_verify_tokens(self.d_anchor, self.d_drafts, self.d_tokens, k, self.stream);
        self.run_all_layers(batch_size, true, self.has_dspark);
        if (!stochastic) {
            cuda.ink2_lm_head_sample(
                &self.weights.unembed,
                self.d_mlp_in_h,
                self.d_out_tokens,
                null,
                self.d_lm_val,
                self.d_lm_idx,
                null,
                self.d_pos,
                @intCast(batch_size),
                self.stream,
            );
            cuda.ink2_spec_verify_greedy(
                self.d_out_tokens,
                self.d_drafts,
                @intCast(batch_size),
                self.d_accepted,
                self.d_num_acc,
                self.d_pos,
                self.d_anchor,
                self.stream,
            );
        } else {
            cuda.ink2_lm_head_verify_stoch(
                &self.weights.unembed,
                self.d_mlp_in_h,
                self.d_logits,
                self.d_lm_val,
                self.d_lm_idx,
                self.d_drafts,
                if (self.has_dspark) self.d_ds_draft_probs else null,
                if (self.has_dspark) self.d_ds_draft_q_sel else null,
                self.weights.dspark.inv_draft_vocab_ids,
                self.d_draft_is_delta,
                if (self.has_dspark) self.weights.dspark.draft_vocab_size else @intCast(iw.unpadded_vocab_size),
                @intCast(batch_size),
                self.d_sample_cfg,
                self.d_pos,
                self.d_accepted,
                self.d_num_acc,
                self.d_anchor,
                self.stream,
            );
        }
        // Conditional GPU-side SConv rollback inside the CUDA graph (zero host branch / post-sync copy!)
        cuda.ink2_rollback_conv_if_needed(
            self.conv_base,
            @ptrCast(self.conv_hist_base),
            self.d_num_acc,
            @intCast(batch_size),
            @intCast(self.conv_total_bytes),
            self.stream,
        );
    }

    fn ensure_decode_graph(self: *Inkling2Engine, stochastic: bool) void {
        const slot = if (stochastic) &self.decode_graph_stoch else &self.decode_graph_greedy;
        if (slot.* != null or !self.use_graphs) return;
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
        self.launch_decode_body(stochastic);
        sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, slot));
    }

    fn ensure_dspark_step_graph(self: *Inkling2Engine, num_drafts: u32, stochastic: bool) void {
        if (!self.use_graphs or !self.has_dspark or num_drafts < 1 or num_drafts >= spec_max_batch) return;
        const slot = if (stochastic) &self.dspark_step_graphs_stoch[num_drafts] else &self.dspark_step_graphs_greedy[num_drafts];
        if (slot.* != null) return;
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
        self.launch_dspark_draft_body(num_drafts, stochastic);
        self.launch_verify_body(num_drafts + 1, stochastic);
        sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, slot));
    }

    fn ensure_dspark_draft_graph(self: *Inkling2Engine, num_drafts: u32, stochastic: bool) void {
        if (!self.use_graphs or !self.has_dspark or num_drafts < 1 or num_drafts >= spec_max_batch) return;
        const slot = if (stochastic) &self.dspark_draft_graphs_stoch[num_drafts] else &self.dspark_draft_graphs_greedy[num_drafts];
        if (slot.* != null) return;
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
        self.launch_dspark_draft_body(num_drafts, stochastic);
        sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, slot));
    }

    fn ensure_verify_graph(self: *Inkling2Engine, batch_size: u32, stochastic: bool) void {
        if (!self.use_graphs or batch_size < 2 or batch_size > spec_max_batch) return;
        const slot = if (stochastic) &self.verify_graphs_stoch[batch_size] else &self.verify_graphs_greedy[batch_size];
        if (slot.* != null) return;
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
        self.launch_verify_body(batch_size, stochastic);
        sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, slot));
    }

    fn upload_sample_cfg(self: *Inkling2Engine) bool {
        const stoch = self.sample_params.temperature > 0.0;
        if (stoch) {
            var cfg: cuda.CSampleConfig = .{
                .inv_temp = 1.0 / self.sample_params.temperature,
                .top_p = self.sample_params.top_p,
                .top_k = self.sample_params.top_k,
                .seed = self.sample_params.seed,
            };
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_sample_cfg), @ptrCast(&cfg), @sizeOf(cuda.CSampleConfig), self.stream));
        }
        return stoch;
    }

    pub fn prefill_and_sample(self: *Inkling2Engine, prompt: []const i32) i32 {
        return self.prefill_mm_and_sample(prompt, &.{}, &.{});
    }

    pub fn prefill_mm_and_sample(
        self: *Inkling2Engine,
        prompt: []const i32,
        vis_embeds: []const f32,
        vis_spans: []const iv.Ink2VisSpan,
    ) i32 {
        sys.check(prompt.len > 0 and prompt.len < self.max_seq);
        const stoch = self.upload_sample_cfg();

        var off: usize = 0;
        if (vis_spans.len == 0) {
            off = self.try_restore_prefix(prompt);
        }
        if (off == 0) {
            self.reset();
        }
        self.prefix_cached_tokens_last = off;

        // Save prefix checkpoint at prompt.len - 1 so BOTH exact repeated prompts AND multi-turn follow-ups hit cache!
        const save_pos: usize = if (vis_spans.len == 0 and self.prefix_cache_enabled and prompt.len >= 65 and off < prompt.len - 1) prompt.len - 1 else 0;
        var saved = false;

        while (off < prompt.len) {
            const limit: usize = if (save_pos > 0 and !saved) save_pos else prompt.len;
            const chunk: usize = @min(limit - off, @as(usize, prefill_chunk_max));
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(prompt[off..].ptr), chunk * 4, self.stream));
            self.run_all_layers_mm(@intCast(chunk), false, self.has_dspark, off, vis_embeds, vis_spans);
            if (off + chunk == prompt.len) {
                const last_h = @as([*]u8, @ptrCast(self.d_mlp_in_h)) + (chunk - 1) * iw.hidden_dim * 2;
                cuda.ink2_lm_head_sample(
                    &self.weights.unembed,
                    @ptrCast(last_h),
                    self.d_out_tokens,
                    if (stoch) self.d_logits else null,
                    self.d_lm_val,
                    self.d_lm_idx,
                    if (stoch) self.d_sample_cfg else null,
                    self.d_pos,
                    1,
                    self.stream,
                );
            }
            cuda.qwen38_add_pos(self.d_pos, @intCast(chunk), self.stream);
            off += chunk;
            self.cur_pos += @intCast(chunk);
            if (save_pos > 0 and !saved and off == save_pos) {
                self.save_prefix_checkpoint(prompt[0..save_pos]);
                saved = true;
            }
        }

        // Seed d_anchor on GPU with first sampled token
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.d_anchor), @ptrCast(self.d_out_tokens), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));

        return self.h_tok_out[0];
    }

    pub fn step_decode(self: *Inkling2Engine, tok: i32, stoch: bool) i32 {
        self.h_tok_in[0] = tok;
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
        if (self.use_graphs) {
            self.ensure_decode_graph(stoch);
            const g = if (stoch) self.decode_graph_stoch.? else self.decode_graph_greedy.?;
            sys.check_cuda(cuda.le5090_cuda_graph_launch(g, self.stream));
        } else {
            self.launch_decode_body(stoch);
        }
        self.cur_pos += 1;
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.d_anchor), @ptrCast(self.d_out_tokens), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        return self.h_tok_out[0];
    }

    pub fn generate(
        self: *Inkling2Engine,
        prompt: []const i32,
        max_new_tokens: u32,
        eos1: i32,
        eos2: i32,
        cb: ?qe.TokenCallback,
        cb_ctx: ?*anyopaque,
        out_buf: []i32,
    ) qe.GenerateResult {
        return self.generate_mm(prompt, &.{}, &.{}, max_new_tokens, eos1, eos2, cb, cb_ctx, out_buf);
    }

    pub fn generate_mm(
        self: *Inkling2Engine,
        prompt: []const i32,
        vis_embeds: []const f32,
        vis_spans: []const iv.Ink2VisSpan,
        max_new_tokens: u32,
        eos1: i32,
        eos2: i32,
        cb: ?qe.TokenCallback,
        cb_ctx: ?*anyopaque,
        out_buf: []i32,
    ) qe.GenerateResult {
        var res: qe.GenerateResult = .{};
        if (prompt.len == 0 or max_new_tokens == 0) return res;

        const t0 = sys.monotonic_ns();
        const stoch = self.sample_params.temperature > 0.0;
        var tok = self.prefill_mm_and_sample(prompt, vis_embeds, vis_spans);
        const t1 = sys.monotonic_ns();
        res.prefill_ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
        res.cached_tokens = self.prefix_cached_tokens_last;

        if (out_buf.len > 0) out_buf[0] = tok;
        res.tokens_generated = 1;

        var hist_len: usize = @min(prompt.len, self.h_history.len);
        @memcpy(self.h_history[0..hist_len], prompt[0..hist_len]);
        if (hist_len < self.h_history.len) {
            self.h_history[hist_len] = tok;
            hist_len += 1;
        }
        self.lookup_idx.reset();
        self.lookup_idx.index_upto(self.h_history, hist_len);

        if (cb) |f| {
            if (!f(cb_ctx.?, tok)) return res;
        }
        if (tok == eos1 or tok == eos2) return res;

        var draft_host: [spec_max_batch]i32 = undefined;
        var ema_acc: f32 = 3.0;
        const td0 = sys.monotonic_ns();

        while (res.tokens_generated < max_new_tokens and self.cur_pos + 1 < self.max_seq) {
            const rem_gen: usize = max_new_tokens - res.tokens_generated;
            const rem_ctx: usize = self.max_seq - 1 - self.cur_pos;
            const max_k_allowed: usize = @min(spec_max_batch - 1, @min(rem_gen - 1, if (rem_ctx > 1) rem_ctx - 1 else 0));

            if (self.use_mtp and max_k_allowed >= 1) {
                // 1. O(1) SuffixDecoding longest-match check first (min_match_len = 8 with DSpark so short false hits never break 1-graph DSpark!)
                const min_match: usize = if (self.has_dspark) 8 else 5;
                const pl_k = self.lookup_idx.lookup(self.h_history, hist_len, min_match, max_k_allowed, &draft_host);

                var k: u32 = 0;
                var used_pl: bool = false;
                if (pl_k >= 1) {
                    k = @intCast(pl_k);
                    used_pl = true;
                    @memcpy(self.h_tok_in[0..pl_k], draft_host[0..pl_k]);
                    self.h_tok_in[8] = 1; // d_draft_is_delta = 1
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_drafts), @ptrCast(self.h_tok_in), pl_k * 4, self.stream));
                    if (stoch) {
                        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_draft_is_delta), @ptrCast(self.h_tok_in + 8), 4, self.stream));
                    }
                    const batch_b: u32 = k + 1;
                    if (self.use_graphs) {
                        self.ensure_verify_graph(batch_b, stoch);
                        const vg = if (stoch) self.verify_graphs_stoch[batch_b].? else self.verify_graphs_greedy[batch_b].?;
                        sys.check_cuda(cuda.le5090_cuda_graph_launch(vg, self.stream));
                    } else {
                        self.launch_verify_body(batch_b, stoch);
                    }
                } else if (self.has_dspark) {
                    const max_ds_k: u32 = @intCast(@min(@as(usize, self.mtp_k), max_k_allowed));
                    if (max_ds_k >= 1) {
                        if (self.spec_threshold > 0.0 and max_ds_k > 1 and self.d_ds_conf != null) {
                            // Confidence-Cutoff Dynamic Drafting (Eagle-2 / DSpark marginal-gain rule):
                            // 1) Draft up to max_ds_k (e.g. k=7) in 1 graphed DSpark pass
                            if (self.use_graphs) {
                                self.ensure_dspark_draft_graph(max_ds_k, stoch);
                                const dg = if (stoch) self.dspark_draft_graphs_stoch[max_ds_k].? else self.dspark_draft_graphs_greedy[max_ds_k].?;
                                sys.check_cuda(cuda.le5090_cuda_graph_launch(dg, self.stream));
                            } else {
                                self.launch_dspark_draft_body(max_ds_k, stoch);
                            }
                            // 2) Read 28B draft top-1 confidences and cut off when cumulative reach prob < spec_threshold
                            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_ds_conf), @ptrCast(self.d_ds_conf.?), @as(usize, max_ds_k) * 4, self.stream));
                            sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
                            var eff_k: u32 = 1;
                            var cum_p: f32 = self.h_ds_conf[0];
                            while (eff_k < max_ds_k) : (eff_k += 1) {
                                cum_p *= self.h_ds_conf[eff_k];
                                if (cum_p < self.spec_threshold) break;
                            }
                            k = eff_k;
                            // 3) Verify ONLY the high-confidence prefix [anchor, draft[0..eff_k]] -> minimizes MoE active experts!
                            const batch_b: u32 = k + 1;
                            if (self.use_graphs) {
                                self.ensure_verify_graph(batch_b, stoch);
                                const vg = if (stoch) self.verify_graphs_stoch[batch_b].? else self.verify_graphs_greedy[batch_b].?;
                                sys.check_cuda(cuda.le5090_cuda_graph_launch(vg, self.stream));
                            } else {
                                self.launch_verify_body(batch_b, stoch);
                            }
                        } else {
                            // Fallback fixed/adaptive fused 1-Graph DSpark Draft + Target Verify
                            const target_k: u32 = if (ema_acc >= 4.2) 7 else if (ema_acc >= 2.2) 4 else 2;
                            k = @intCast(@min(@as(usize, @min(target_k, self.mtp_k)), max_k_allowed));
                            if (self.use_graphs) {
                                self.ensure_dspark_step_graph(k, stoch);
                                const sg = if (stoch) self.dspark_step_graphs_stoch[k].? else self.dspark_step_graphs_greedy[k].?;
                                sys.check_cuda(cuda.le5090_cuda_graph_launch(sg, self.stream));
                            } else {
                                self.launch_dspark_draft_body(k, stoch);
                                self.launch_verify_body(k + 1, stoch);
                            }
                        }
                    }
                }

                if (k >= 1) {
                    const batch_b: u32 = k + 1;
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_accepted), batch_b * 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out + 8), @ptrCast(self.d_num_acc), 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));

                    const n_acc: u32 = @intCast(@max(1, @min(self.h_tok_out[8], @as(i32, @intCast(batch_b)))));
                    self.cur_pos += n_acc;

                    const accepted_drafts: usize = n_acc - 1;
                    res.spec_steps += 1;
                    res.spec_drafted += k;
                    res.spec_accepted += accepted_drafts;
                    if (!used_pl) {
                        ema_acc = 0.8 * ema_acc + 0.2 * @as(f32, @floatFromInt(n_acc));
                    }

                    var stop = false;
                    var j: u32 = 0;
                    while (j < n_acc and res.tokens_generated < max_new_tokens) : (j += 1) {
                        const nt = self.h_tok_out[j];
                        if (res.tokens_generated < out_buf.len) out_buf[res.tokens_generated] = nt;
                        res.tokens_generated += 1;
                        if (hist_len < self.h_history.len) {
                            self.h_history[hist_len] = nt;
                            hist_len += 1;
                        }
                        tok = nt;
                        if (cb) |f| {
                            if (!f(cb_ctx.?, nt)) {
                                stop = true;
                                break;
                            }
                        }
                        if (nt == eos1 or nt == eos2) {
                            stop = true;
                            break;
                        }
                    }
                    self.lookup_idx.index_upto(self.h_history, hist_len);
                    if (stop) break;
                    continue;
                }
            }

            // Standard B=1 graphed decode fallback
            tok = self.step_decode(tok, stoch);
            res.spec_steps += 1;
            if (res.tokens_generated < out_buf.len) out_buf[res.tokens_generated] = tok;
            res.tokens_generated += 1;
            if (hist_len < self.h_history.len) {
                self.h_history[hist_len] = tok;
                hist_len += 1;
                self.lookup_idx.index_upto(self.h_history, hist_len);
            }
            if (cb) |f| {
                if (!f(cb_ctx.?, tok)) break;
            }
            if (tok == eos1 or tok == eos2) break;
        }
        const td1 = sys.monotonic_ns();
        res.decode_ms = @as(f64, @floatFromInt(td1 - td0)) / 1e6;
        // Note: prompt-end checkpoint saved in prefill_mm_and_sample() is intentionally NOT overwritten
        // by turn-end generated tokens, because OpenAI clients omit reasoning_content (<|content_thinking|>)
        // on subsequent turns; keeping prompt-end guarantees multi-turn prefix cache hits and 1 slot/agent!
        return res;
    }

    pub fn eval_logits_streaming(
        self: *Inkling2Engine,
        prompt: []const i32,
        row_buf: []f32,
        cb: qe.LogitsCallback,
        cb_ctx: *anyopaque,
    ) bool {
        sys.check(prompt.len > 0 and prompt.len <= self.max_seq);
        sys.check(row_buf.len >= iw.unpadded_vocab_size);
        self.reset();

        var pos: usize = 0;
        while (pos < prompt.len) : (pos += 1) {
            self.h_tok_in[0] = prompt[pos];
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
            self.run_all_layers(1, false, false);
            cuda.ink2_lm_head_sample(
                &self.weights.unembed,
                self.d_mlp_in_h,
                self.d_out_tokens,
                self.d_logits,
                self.d_lm_val,
                self.d_lm_idx,
                null,
                self.d_pos,
                1,
                self.stream,
            );
            cuda.qwen38_add_pos(self.d_pos, 1, self.stream);
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(row_buf.ptr), @ptrCast(self.d_logits), @as(usize, iw.unpadded_vocab_size) * 4, self.stream));
            sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
            if (!cb(cb_ctx, pos, row_buf[0..iw.unpadded_vocab_size], 1)) return false;
        }
        return true;
    }
};

fn effective_to_physical(eff: u32) u32 {
    if (eff < iw.loop_start) return eff;
    const loop_total = iw.loop_layer_count * iw.loop_passes; // 36
    if (eff < iw.loop_start + loop_total) {
        return iw.loop_start + ((eff - iw.loop_start) % iw.loop_layer_count);
    }
    return iw.loop_end + (eff - iw.loop_start - loop_total);
}

inline fn align256(bytes: u64) u64 {
    return (bytes + 255) & ~@as(u64, 255);
}

fn copy_ring_delta_d2h(
    host_dst: [*]u8,
    dev_src_raw: *const anyopaque,
    old_pos: u32,
    new_pos: u32,
    ring_cap: u32,
    bytes_per_tok: usize,
    stream: ?*anyopaque,
) void {
    const dev_src: [*]const u8 = @ptrCast(dev_src_raw);
    const count: u32 = new_pos - old_pos;
    if (count == 0) return;
    const start_slot: u32 = old_pos % ring_cap;
    const first_n: u32 = @min(count, ring_cap - start_slot);
    const off0: usize = @as(usize, start_slot) * bytes_per_tok;
    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(host_dst + off0), @ptrCast(dev_src + off0), @as(usize, first_n) * bytes_per_tok, stream));
    if (count > first_n) {
        const rem_n: u32 = count - first_n;
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(host_dst), @ptrCast(dev_src), @as(usize, rem_n) * bytes_per_tok, stream));
    }
}

fn kv_data_bytes(cap: u32, fmt: constants.KVFormat) u64 {
    return switch (fmt) {
        .bf16 => @as(u64, cap) * iw.kv_dim * 2,
        .fp8 => @as(u64, cap) * iw.kv_dim,
        .q4 => @as(u64, cap) * (iw.kv_dim / 2),
    };
}

fn kv_scale_bytes(cap: u32, fmt: constants.KVFormat) u64 {
    return switch (fmt) {
        .bf16 => 0,
        .fp8 => @as(u64, cap) * iw.num_kv_heads * 4,
        .q4 => @as(u64, cap) * iw.kv_q4_scales_per_tok * 2,
    };
}

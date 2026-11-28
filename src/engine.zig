// Qwen3.8-27B (Qwen3_5ForConditionalGeneration) Inference Engine for llm-engine-5090.
// Supports:
// - 64-layer hybrid Gated DeltaNet (48L) + Full Gated Attention (16L) + Dense NVFP4 MLP
// - BF16 / FP8 / Group-32 Asym Q4 KV cache (up to 262K+ context on single RTX 5090)
// - CUDA Graph capture for B=1 decode + Batched B=2..8 speculative verify
// - Native Built-In Qwen3.8 MTP + N-gram Prompt Lookup Speculative Decoding (100% lossless!)
// - Exact 150 MiB GDN recurrent state snapshot/replay rollback (<0.35 ms)
// - Interleaved 3D M-RoPE for native 27L ViT image & video inputs
// - Runtime Fisher-LDA directional ablation (--ablation) & residual-write collector (`dump-writes`)

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const dflash2_mod = @import("dflash2.zig");
const qw = @import("weights.zig");
const sys = @import("sys.zig");
const arena_mod = @import("arena.zig");
const vision_mod = @import("vision.zig");

pub const prefill_chunk_max: u32 = 512;
pub const spec_max_batch: u32 = 32;
pub const prefix_max_slots: usize = 8;

const Qwen38PrefixCheckpoint = struct {
    valid: bool = false,
    last_used_tick: u64 = 0,
    has_mtp: bool = false,
    has_df2: bool = false,
    len: usize = 0,
    tokens: []i32 = &.{},
    gdn_conv: []u8 = &.{},
    gdn_rec: []u8 = &.{},
    k_data: [qw.full_layer_count][]u8 = @splat(&.{}),
    v_data: [qw.full_layer_count][]u8 = @splat(&.{}),
    k_scales: [qw.full_layer_count][]u8 = @splat(&.{}),
    v_scales: [qw.full_layer_count][]u8 = @splat(&.{}),
    df2_kv: []u8 = &.{},
    mtp_prev_h: [qw.hidden_dim]f32 = @splat(0),

    fn host_bytes(self: *const Qwen38PrefixCheckpoint) usize {
        var tot: usize = 0;
        if (self.tokens.len > 0) tot += self.tokens.len * @sizeOf(i32);
        tot += self.gdn_conv.len + self.gdn_rec.len;
        for (self.k_data) |s| tot += s.len;
        for (self.v_data) |s| tot += s.len;
        for (self.k_scales) |s| tot += s.len;
        for (self.v_scales) |s| tot += s.len;
        tot += self.df2_kv.len;
        tot += qw.hidden_dim * @sizeOf(f32);
        return tot;
    }

    fn deinit(self: *Qwen38PrefixCheckpoint) void {
        if (self.tokens.len > 0) sys.free_slice(i32, self.tokens);
        if (self.gdn_conv.len > 0) sys.free_slice(u8, self.gdn_conv);
        if (self.gdn_rec.len > 0) sys.free_slice(u8, self.gdn_rec);
        for (&self.k_data) |*s| if (s.*.len > 0) sys.free_slice(u8, s.*);
        for (&self.v_data) |*s| if (s.*.len > 0) sys.free_slice(u8, s.*);
        for (&self.k_scales) |*s| if (s.*.len > 0) sys.free_slice(u8, s.*);
        for (&self.v_scales) |*s| if (s.*.len > 0) sys.free_slice(u8, s.*);
        if (self.df2_kv.len > 0) sys.free_slice(u8, self.df2_kv);
        self.* = .{};
    }
};

pub const SampleParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 0.95,
    top_k: i32 = 0,
    seed: u64 = 0,
};

pub const GenerateResult = struct {
    tokens_generated: usize = 0,
    cached_tokens: usize = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    spec_steps: usize = 0,
    spec_drafted: usize = 0,
    spec_accepted: usize = 0,
};

pub const TokenCallback = *const fn (ctx: *anyopaque, token_id: i32) bool;
pub const LogitsCallback = *const fn (ctx: *anyopaque, pos_offset: usize, logits: []const f32, count: usize) bool;

/// SuffixDecoding (CMU/Snowflake, NeurIPS 2025) O(1) hash-chain longest-suffix matcher.
pub const QwenSuffixIndex = struct {
    const table_size: usize = 65536;
    const table_mask: usize = table_size - 1;
    const empty_slot: u32 = 0xFFFFFFFF;

    buckets: []u32 = &.{},
    next_link: []u32 = &.{},
    indexed_len: usize = 0,

    pub fn init(max_seq: usize) QwenSuffixIndex {
        const b = sys.alloc_zeroed(u32, table_size);
        @memset(b, empty_slot);
        const nl = sys.alloc_zeroed(u32, max_seq);
        @memset(nl, empty_slot);
        return .{ .buckets = b, .next_link = nl, .indexed_len = 0 };
    }

    pub fn deinit(self: *QwenSuffixIndex) void {
        if (self.buckets.len > 0) sys.free_slice(u32, self.buckets);
        if (self.next_link.len > 0) sys.free_slice(u32, self.next_link);
        self.* = .{};
    }

    pub fn reset(self: *QwenSuffixIndex) void {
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

    pub fn index_upto(self: *QwenSuffixIndex, history: []const i32, len: usize) void {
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

    pub fn lookup(self: *const QwenSuffixIndex, history: []const i32, hist_len: usize, min_match: usize, max_k: usize, out_draft: []i32) usize {
        if (self.buckets.len == 0 or hist_len < @max(min_match, 4) or max_k == 0) return 0;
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
            if (cpos >= tip or cpos + 1 < min_match) continue;
            var mlen: usize = 0;
            const lim = @min(max_check, cpos + 1);
            while (mlen < lim and history[cpos - mlen] == history[tip - mlen]) : (mlen += 1) {}
            if (mlen >= min_match and mlen > best_len) {
                const start = cpos + 1;
                if (start < hist_len) {
                    best_len = mlen;
                    best_start = start;
                    if (best_len >= max_check) break;
                }
            }
        }
        if (best_len >= min_match) {
            const avail = @min(max_k, hist_len - best_start);
            if (avail > 0) {
                @memcpy(out_draft[0..avail], history[best_start .. best_start + avail]);
                return avail;
            }
        }
        return 0;
    }

    /// Hybrid Lookup-Augmented Drafting (HyperQwen trick): checks if the tail of
    /// `history[0..hist_len] ++ draft_prefix` matches anywhere in `history`, and returns
    /// continuation tokens to append right onto the neural draft block!
    pub fn lookup_tail(
        self: *const QwenSuffixIndex,
        history: []const i32,
        hist_len: usize,
        draft_prefix: []const i32,
        min_match: usize,
        max_k: usize,
        out_ext: []i32,
    ) usize {
        if (self.buckets.len == 0 or max_k == 0 or draft_prefix.len == 0) return 0;
        const total_len = hist_len + draft_prefix.len;
        if (total_len < @max(min_match, 4)) return 0;
        // Build tiny scratch window of last <= 24 virtual tokens
        var win: [24]i32 = undefined;
        const wlen: usize = @min(24, total_len);
        const start_v: usize = total_len - wlen;
        var wi: usize = 0;
        while (wi < wlen) : (wi += 1) {
            const vi = start_v + wi;
            win[wi] = if (vi < hist_len) history[vi] else draft_prefix[vi - hist_len];
        }
        const h = hash4(win[wlen - 4], win[wlen - 3], win[wlen - 2], win[wlen - 1]);
        var cand = self.buckets[h];
        var probes: u32 = 0;
        var best_len: usize = 0;
        var best_start: usize = 0;
        while (cand != empty_slot and probes < 48) : (probes += 1) {
            const cpos: usize = cand;
            cand = self.next_link[cpos];
            if (cpos + 1 < min_match or cpos + 1 >= hist_len) continue;
            var mlen: usize = 0;
            const lim = @min(wlen, cpos + 1);
            while (mlen < lim and history[cpos - mlen] == win[wlen - 1 - mlen]) : (mlen += 1) {}
            if (mlen >= min_match and mlen > best_len) {
                best_len = mlen;
                best_start = cpos + 1;
                if (best_len >= wlen) break;
            }
        }
        if (best_len >= min_match) {
            const avail = @min(max_k, hist_len - best_start);
            if (avail > 0) {
                @memcpy(out_ext[0..avail], history[best_start .. best_start + avail]);
                return avail;
            }
        }
        return 0;
    }
};

pub const Qwen38Engine = struct {
    weights: *const qw.Qwen38Weights = undefined,
    kv_format: constants.KVFormat = .q4,
    max_seq: u32 = 8192,
    use_graphs: bool = true,
    use_mtp: bool = true,
    mtp_k: u32 = 4,
    cur_pos: u32 = 0,
    mtp_pos: u32 = 0,

    sample_params: SampleParams = .{},

    stream: ?*anyopaque = null,
    copy_stream: ?*anyopaque = null,
    ev_fork: ?*anyopaque = null,
    ev_copy_done: [2]?*anyopaque = .{ null, null },
    ev_comp_done: [2]?*anyopaque = .{ null, null },
    d_mlp_stage: [2]?*anyopaque = .{ null, null },
    arena: arena_mod.GpuArena = .{},
    decode_graph: ?*anyopaque = null,
    verify_graphs_greedy: [spec_max_batch + 1]?*anyopaque = @splat(null),
    verify_graphs_stoch: [spec_max_batch + 1]?*anyopaque = @splat(null),
    mtp_draft_graphs: [spec_max_batch]?*anyopaque = @splat(null),
    mtp_step_graphs_greedy: [spec_max_batch]?*anyopaque = @splat(null),
    mtp_step_graphs_stoch: [spec_max_batch]?*anyopaque = @splat(null),
    mtp_refresh_graphs: [spec_max_batch]?*anyopaque = @splat(null),
    gdn_rollback_graphs: [spec_max_batch + 1]?*anyopaque = @splat(null),
    dflash2_step_graph_greedy: ?*anyopaque = null,
    dflash2_step_graph_stoch: ?*anyopaque = null,
    df2_commit_graphs: [spec_max_batch + 1]?*anyopaque = @splat(null),

    // Device state pointers
    d_pos: *i32 = undefined,
    d_mtp_pos: *i32 = undefined,
    d_rope_delta: *i32 = undefined,
    d_pos3: [*]i32 = undefined, // [3 * prefill_chunk_max]
    d_tokens: [*]i32 = undefined, // [prefill_chunk_max]
    d_draft_tokens: [*]i32 = undefined, // [spec_max_batch]
    d_out_tokens: [*]i32 = undefined, // [spec_max_batch]
    d_sample_cfg: *cuda.CSampleConfig = undefined,

    // Gated DeltaNet states (48 layers, contiguous blocks for 0.09 ms D2D snapshot!)
    gdn_conv_base: *anyopaque = undefined,
    gdn_rec_base: *anyopaque = undefined,
    gdn_conv_each_bytes: u64 = 0,
    gdn_rec_each_bytes: u64 = 0,
    gdn_conv_block_bytes: u64 = 0,
    gdn_rec_block_bytes: u64 = 0,
    gdn_conv_states: [qw.gdn_layer_count][*]f32 = undefined,
    gdn_rec_states: [qw.gdn_layer_count][*]f32 = undefined,

    // GDN speculative rollback buffers (allocated when weights.mtp.has_mtp)
    gdn_snap_conv: ?*anyopaque = null,
    gdn_snap_rec: ?*anyopaque = null,
    gdn_hist_qkv: ?[*]f32 = null, // [48 * 8 * 10240]
    gdn_hist_a: ?[*]f32 = null, // [48 * 8 * 48]
    gdn_hist_b: ?[*]f32 = null, // [48 * 8 * 48]

    // Full Gated Attention KV caches (16 layers)
    k_caches: [qw.full_layer_count]*anyopaque = undefined,
    v_caches: [qw.full_layer_count]*anyopaque = undefined,
    k_scales: [qw.full_layer_count]?*anyopaque = @splat(null),
    v_scales: [qw.full_layer_count]?*anyopaque = @splat(null),

    // Native MTP 1-layer KV cache & activations (when weights.mtp.has_mtp)
    mtp_k_cache: ?*anyopaque = null,
    mtp_v_cache: ?*anyopaque = null,
    mtp_k_scale: ?*anyopaque = null,
    mtp_v_scale: ?*anyopaque = null,
    d_last_hidden: ?[*]f32 = null, // [prefill_chunk_max * 5120] post-final-norm
    d_mtp_prev_h: ?[*]f32 = null, // [5120] saved h_main[P-1]
    d_mtp_cur_h: ?[*]f32 = null, // [5120] rolling h_mtp during multi-step draft
    d_mtp_emb: ?[*]f32 = null, // [prefill_chunk_max * 5120]
    d_mtp_fc_in_h: ?*anyopaque = null, // [prefill_chunk_max * 10240] FP16

    // Shared activations & scratch (sized for prefill_chunk_max = 512)
    d_x: [*]f32 = undefined, // [B, 5120]
    d_norm_h: *anyopaque = undefined, // [B, 5120] FP16
    d_qkv_or_qg: [*]f32 = undefined, // [B, 12288]
    d_z_or_q: [*]f32 = undefined, // [B, 6144]
    d_k_or_a: [*]f32 = undefined, // [B, 1024]
    d_v_or_b: [*]f32 = undefined, // [B, 1024]
    d_attn_o: [*]f32 = undefined, // [B, 6144]
    d_attn_o_h: *anyopaque = undefined, // [B, 6144] FP16
    d_y: [*]f32 = undefined, // [B, 5120]
    d_gate: [*]f32 = undefined, // [B, 17408]
    d_up: [*]f32 = undefined, // [B, 17408]
    d_mlp_h: *anyopaque = undefined, // [B, 17408] FP16
    d_split_buf: [*]f32 = undefined, // [spec_max_batch * 24 * 64 * 258]
    d_w_f16_scratch: *anyopaque = undefined, // [17408 * 5120] FP16 (178.3 MB)
    d_logits: [*]f32 = undefined, // [248320] FP32
    d_lm_val: [*]f32 = undefined, // [spec_max_batch * 1024]
    d_lm_idx: [*]i32 = undefined, // [spec_max_batch * 1024]

    // Optional write-dump device buffer: [2 * 64 * 5120] F32
    d_dump_writes: ?[*]f32 = null,

    // Pinned host staging for decode / verify token sync
    h_tok_in: [*]i32 = undefined, // [spec_max_batch]
    h_tok_out: [*]i32 = undefined, // [spec_max_batch]
    h_draft_out: [*]i32 = undefined, // [spec_max_batch]

    // Host history ring & O(1) SuffixDecoding longest-match index
    h_history: []i32 = &.{},
    suffix_idx: QwenSuffixIndex = .{},

    // Multi-turn Host-RAM 8-Slot LRU Prefix KV + GDN + DFlash2 + MTP Cache (0 extra VRAM, 100% bit-exact!)
    prefix_slots: [prefix_max_slots]Qwen38PrefixCheckpoint = @splat(.{}),
    prefix_lru_clock: u64 = 0,
    prefix_cache_hits: u64 = 0,
    prefix_cache_misses: u64 = 0,
    prefix_cached_tokens_last: usize = 0,

    // Optional DFlash2 5-Layer Block-Diffusion Drafter (z-lab/Qwen3.8-27B-DFlash2)
    dflash2: dflash2_mod.DFlash2Runtime = .{},
    dflash2_draft_graph: ?*anyopaque = null,

    pub fn prefix_cache_slots_used(self: *const Qwen38Engine) usize {
        var n: usize = 0;
        for (&self.prefix_slots) |*cp| if (cp.valid) {
            n += 1;
        };
        return n;
    }

    pub fn prefix_cache_host_bytes(self: *const Qwen38Engine) usize {
        var tot: usize = 0;
        for (&self.prefix_slots) |*cp| if (cp.valid) {
            tot += cp.host_bytes();
        };
        return tot;
    }

    pub fn clear_prefix_cache(self: *Qwen38Engine) void {
        for (&self.prefix_slots) |*cp| cp.deinit();
        self.prefix_lru_clock = 0;
    }

    pub fn init(
        self: *Qwen38Engine,
        weights: *const qw.Qwen38Weights,
        max_seq: u32,
        use_graphs: bool,
        kv_format: constants.KVFormat,
    ) void {
        self.* = .{
            .weights = weights,
            .kv_format = kv_format,
            .max_seq = max_seq,
            .use_graphs = use_graphs,
        };
        sys.check_cuda(cuda.le5090_cuda_stream_create(&self.stream));

        const kv_data_bytes = kv_layer_data_bytes(max_seq, kv_format);
        const kv_scale_bytes = kv_layer_scale_bytes(max_seq, kv_format);
        const gdn_conv_each: u64 = align256(@as(u64, qw.gdn_conv_dim) * 3 * 4);
        const gdn_rec_each: u64 = align256(@as(u64, qw.gdn_num_v_heads) * qw.gdn_head_dim * qw.gdn_head_dim * 4);
        const gdn_conv_tot: u64 = @as(u64, qw.gdn_layer_count) * gdn_conv_each;
        const gdn_rec_tot: u64 = @as(u64, qw.gdn_layer_count) * gdn_rec_each;
        self.gdn_conv_each_bytes = gdn_conv_each;
        self.gdn_rec_each_bytes = gdn_rec_each;
        self.gdn_conv_block_bytes = gdn_conv_tot;
        self.gdn_rec_block_bytes = gdn_rec_tot;
        const B: u64 = prefill_chunk_max;
        const has_mtp = weights.mtp.has_mtp;

        var total: u64 = 0;
        total += align256(4); // d_pos
        total += align256(4); // d_mtp_pos
        total += align256(4); // d_rope_delta
        total += align256(B * 3 * 4); // d_pos3
        total += align256(B * 4); // d_tokens
        total += align256(@as(u64, spec_max_batch) * 4); // d_draft_tokens
        total += align256(@as(u64, spec_max_batch) * 4); // d_out_tokens
        total += align256(@sizeOf(cuda.CSampleConfig));

        total += gdn_conv_tot + gdn_rec_tot;
        total += @as(u64, qw.full_layer_count) * (align256(kv_data_bytes) * 2 + align256(kv_scale_bytes) * 2);

        if (has_mtp) {
            total += gdn_conv_tot + gdn_rec_tot; // GDN snapshots
            total += align256(@as(u64, qw.gdn_layer_count) * spec_max_batch * qw.gdn_conv_dim * 4); // gdn_hist_qkv
            total += align256(@as(u64, qw.gdn_layer_count) * spec_max_batch * qw.gdn_num_v_heads * 4) * 2; // gdn_hist_a/b
            total += align256(kv_data_bytes) * 2 + align256(kv_scale_bytes) * 2; // MTP KV cache
            total += align256(B * qw.hidden_dim * 4); // d_last_hidden
            total += align256(qw.hidden_dim * 4) * 2; // d_mtp_prev_h, d_mtp_cur_h
            total += align256(B * qw.hidden_dim * 4); // d_mtp_emb
            total += align256(B * qw.hidden_dim * 2 * 2); // d_mtp_fc_in_h FP16 [B, 10240]
        }

        total += align256(B * qw.hidden_dim * 4); // d_x
        total += align256(B * qw.hidden_dim * 2); // d_norm_h
        total += align256(B * qw.qg_dim * 4); // d_qkv_or_qg
        total += align256(B * qw.q_dim * 4); // d_z_or_q
        total += align256(B * qw.kv_dim * 4); // d_k_or_a
        total += align256(B * qw.kv_dim * 4); // d_v_or_b
        total += align256(B * qw.gdn_val_dim * 4); // d_attn_o
        total += align256(B * qw.gdn_val_dim * 2); // d_attn_o_h
        total += align256(B * qw.hidden_dim * 4); // d_y
        total += align256(B * qw.intermediate_dim * 4); // d_gate
        total += align256(B * qw.intermediate_dim * 4); // d_up
        total += align256(B * qw.intermediate_dim * 2); // d_mlp_h
        total += align256(@as(u64, spec_max_batch) * qw.num_heads * qw.kv_split_k * (qw.head_dim + 2) * 4); // d_split_buf
        const w_scratch_bytes: u64 = @as(u64, @max(@as(u64, qw.intermediate_dim) * qw.hidden_dim, @as(u64, qw.hidden_dim) * 5 * qw.hidden_dim)) * 2;
        total += align256(w_scratch_bytes); // d_w_f16_scratch (250 MiB -> also fits DFlash2 fc cuBLAS TC prefill!)
        total += align256(@as(u64, spec_max_batch) * qw.vocab_size * 4); // d_logits [8 * 248320]
        total += align256(@as(u64, spec_max_batch) * qw.lm_head_blocks * 4); // d_lm_val
        total += align256(@as(u64, spec_max_batch) * qw.lm_head_blocks * 4); // d_lm_idx
        if (weights.offload_layers > 0) {
            total += align256(qw.mlp_blob_bytes) * 2; // double-buffered async PCIe staging (286.9 MiB)
        }

        self.arena = arena_mod.GpuArena.init(total);

        self.d_pos = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_mtp_pos = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_rope_delta = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_pos3 = self.arena.alloc_many(i32, prefill_chunk_max * 3);
        self.d_tokens = self.arena.alloc_many(i32, prefill_chunk_max);
        self.d_draft_tokens = self.arena.alloc_many(i32, spec_max_batch);
        self.d_out_tokens = self.arena.alloc_many(i32, spec_max_batch);
        self.d_sample_cfg = @ptrCast(@alignCast(self.arena.alloc_raw(@sizeOf(cuda.CSampleConfig))));

        self.gdn_conv_base = self.arena.alloc_raw(gdn_conv_tot);
        self.gdn_rec_base = self.arena.alloc_raw(gdn_rec_tot);
        var gi: u32 = 0;
        while (gi < qw.gdn_layer_count) : (gi += 1) {
            const c_off: usize = @intCast(@as(u64, gi) * gdn_conv_each);
            const r_off: usize = @intCast(@as(u64, gi) * gdn_rec_each);
            self.gdn_conv_states[gi] = @ptrCast(@alignCast(@as([*]u8, @ptrCast(self.gdn_conv_base)) + c_off));
            self.gdn_rec_states[gi] = @ptrCast(@alignCast(@as([*]u8, @ptrCast(self.gdn_rec_base)) + r_off));
        }

        var fi: u32 = 0;
        while (fi < qw.full_layer_count) : (fi += 1) {
            self.k_caches[fi] = self.arena.alloc_raw(kv_data_bytes);
            self.v_caches[fi] = self.arena.alloc_raw(kv_data_bytes);
            if (kv_scale_bytes > 0) {
                self.k_scales[fi] = self.arena.alloc_raw(kv_scale_bytes);
                self.v_scales[fi] = self.arena.alloc_raw(kv_scale_bytes);
            }
        }

        if (has_mtp) {
            self.gdn_snap_conv = self.arena.alloc_raw(gdn_conv_tot);
            self.gdn_snap_rec = self.arena.alloc_raw(gdn_rec_tot);
            self.gdn_hist_qkv = self.arena.alloc_many(f32, qw.gdn_layer_count * spec_max_batch * qw.gdn_conv_dim);
            self.gdn_hist_a = self.arena.alloc_many(f32, qw.gdn_layer_count * spec_max_batch * qw.gdn_num_v_heads);
            self.gdn_hist_b = self.arena.alloc_many(f32, qw.gdn_layer_count * spec_max_batch * qw.gdn_num_v_heads);
            self.mtp_k_cache = self.arena.alloc_raw(kv_data_bytes);
            self.mtp_v_cache = self.arena.alloc_raw(kv_data_bytes);
            if (kv_scale_bytes > 0) {
                self.mtp_k_scale = self.arena.alloc_raw(kv_scale_bytes);
                self.mtp_v_scale = self.arena.alloc_raw(kv_scale_bytes);
            }
            self.d_last_hidden = self.arena.alloc_many(f32, @intCast(B * qw.hidden_dim));
            self.d_mtp_prev_h = self.arena.alloc_many(f32, qw.hidden_dim);
            self.d_mtp_cur_h = self.arena.alloc_many(f32, qw.hidden_dim);
            self.d_mtp_emb = self.arena.alloc_many(f32, @intCast(B * qw.hidden_dim));
            self.d_mtp_fc_in_h = self.arena.alloc_raw(B * qw.hidden_dim * 2 * 2);
        }

        self.d_x = self.arena.alloc_many(f32, @intCast(B * qw.hidden_dim));
        self.d_norm_h = self.arena.alloc_raw(B * qw.hidden_dim * 2);
        self.d_qkv_or_qg = self.arena.alloc_many(f32, @intCast(B * qw.qg_dim));
        self.d_z_or_q = self.arena.alloc_many(f32, @intCast(B * qw.q_dim));
        self.d_k_or_a = self.arena.alloc_many(f32, @intCast(B * qw.kv_dim));
        self.d_v_or_b = self.arena.alloc_many(f32, @intCast(B * qw.kv_dim));
        self.d_attn_o = self.arena.alloc_many(f32, @intCast(B * qw.gdn_val_dim));
        self.d_attn_o_h = self.arena.alloc_raw(B * qw.gdn_val_dim * 2);
        self.d_y = self.arena.alloc_many(f32, @intCast(B * qw.hidden_dim));
        self.d_gate = self.arena.alloc_many(f32, @intCast(B * qw.intermediate_dim));
        self.d_up = self.arena.alloc_many(f32, @intCast(B * qw.intermediate_dim));
        self.d_mlp_h = self.arena.alloc_raw(B * qw.intermediate_dim * 2);
        self.d_split_buf = self.arena.alloc_many(f32, spec_max_batch * qw.num_heads * qw.kv_split_k * (qw.head_dim + 2));
        self.d_w_f16_scratch = self.arena.alloc_raw(w_scratch_bytes);
        self.d_logits = self.arena.alloc_many(f32, spec_max_batch * qw.vocab_size);
        self.d_lm_val = self.arena.alloc_many(f32, spec_max_batch * qw.lm_head_blocks);
        self.d_lm_idx = self.arena.alloc_many(i32, spec_max_batch * qw.lm_head_blocks);
        if (weights.offload_layers > 0) {
            self.d_mlp_stage[0] = self.arena.alloc_raw(qw.mlp_blob_bytes);
            self.d_mlp_stage[1] = self.arena.alloc_raw(qw.mlp_blob_bytes);
            sys.check_cuda(cuda.le5090_cuda_stream_create(&self.copy_stream));
            sys.check_cuda(cuda.le5090_cuda_event_create(&self.ev_fork));
            sys.check_cuda(cuda.le5090_cuda_event_create(&self.ev_copy_done[0]));
            sys.check_cuda(cuda.le5090_cuda_event_create(&self.ev_copy_done[1]));
            sys.check_cuda(cuda.le5090_cuda_event_create(&self.ev_comp_done[0]));
            sys.check_cuda(cuda.le5090_cuda_event_create(&self.ev_comp_done[1]));
        }

        sys.check(self.arena.used == self.arena.cap);

        var p_in: ?*anyopaque = null;
        var p_out: ?*anyopaque = null;
        var p_draft: ?*anyopaque = null;
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&p_in, spec_max_batch * 4, 0));
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&p_out, spec_max_batch * 4, 0));
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&p_draft, spec_max_batch * 4, 0));
        self.h_tok_in = @ptrCast(@alignCast(p_in.?));
        self.h_tok_out = @ptrCast(@alignCast(p_out.?));
        self.h_draft_out = @ptrCast(@alignCast(p_draft.?));
        const hist_cap: usize = @intCast(@min(max_seq, 262_144));
        self.h_history = sys.alloc_zeroed(i32, hist_cap);
        self.suffix_idx = QwenSuffixIndex.init(hist_cap);

        // Auto-load 5L DFlash2 when no layer offload; M4-B: cache the GPU-resident d_mask_embed right after load
        // (restored: M4-A dropped this call during the 8-slot LRU prefix cache refactor)
        if (weights.offload_layers == 0) {
            if (self.dflash2.load("/opt/models/qwen38-27b-dflash2", dflash2_mod.qwen38_spec)) {
                self.dflash2.cache_mask_embed(weights.embed.?, self.stream); // M4-B: GPU-resident mask row (zero PCIe per draft step)
            }
        }

        self.reset();
        sys.print(
            "[qwen38-engine] Ready: ctx={d}, kv={s}, runtime_vram={d:.2} GiB, graphs={s}, mtp={s}, dflash2={s}\n",
            .{
                max_seq,
                kv_format.name(),
                @as(f64, @floatFromInt(self.arena.cap)) / (1024.0 * 1024.0 * 1024.0),
                if (use_graphs) "ON" else "OFF",
                if (has_mtp) "ON" else "OFF",
                if (self.dflash2.active) "ON" else "OFF",
            },
        );
    }

    pub fn deinit(self: *Qwen38Engine) void {
        if (self.decode_graph) |g| {
            _ = cuda.le5090_cuda_graph_destroy(g);
            self.decode_graph = null;
        }
        for (&self.verify_graphs_greedy) |*gp| {
            if (gp.*) |g| { _ = cuda.le5090_cuda_graph_destroy(g); gp.* = null; }
        }
        for (&self.verify_graphs_stoch) |*gp| {
            if (gp.*) |g| { _ = cuda.le5090_cuda_graph_destroy(g); gp.* = null; }
        }
        for (&self.mtp_draft_graphs) |*gp| {
            if (gp.*) |g| { _ = cuda.le5090_cuda_graph_destroy(g); gp.* = null; }
        }
        for (&self.mtp_step_graphs_greedy) |*gp| {
            if (gp.*) |g| { _ = cuda.le5090_cuda_graph_destroy(g); gp.* = null; }
        }
        for (&self.mtp_step_graphs_stoch) |*gp| {
            if (gp.*) |g| { _ = cuda.le5090_cuda_graph_destroy(g); gp.* = null; }
        }
        for (&self.mtp_refresh_graphs) |*gp| {
            if (gp.*) |g| { _ = cuda.le5090_cuda_graph_destroy(g); gp.* = null; }
        }
        for (&self.gdn_rollback_graphs) |*gp| {
            if (gp.*) |g| { _ = cuda.le5090_cuda_graph_destroy(g); gp.* = null; }
        }
        if (self.dflash2_draft_graph) |g| {
            _ = cuda.le5090_cuda_graph_destroy(g);
            self.dflash2_draft_graph = null;
        }
        if (self.dflash2_step_graph_greedy) |g| {
            _ = cuda.le5090_cuda_graph_destroy(g);
            self.dflash2_step_graph_greedy = null;
        }
        if (self.dflash2_step_graph_stoch) |g| {
            _ = cuda.le5090_cuda_graph_destroy(g);
            self.dflash2_step_graph_stoch = null;
        }
        for (&self.df2_commit_graphs) |*gp| {
            if (gp.*) |g| { _ = cuda.le5090_cuda_graph_destroy(g); gp.* = null; }
        }
        self.dflash2.deinit();
        if (self.d_dump_writes) |p| {
            _ = cuda.le5090_cuda_free(@ptrCast(p));
            self.d_dump_writes = null;
        }
        self.suffix_idx.deinit();
        sys.free_slice(i32, self.h_history);
        self.clear_prefix_cache();
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_tok_in));
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_tok_out));
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_draft_out));
        self.arena.deinit();
        if (self.ev_fork) |ev| _ = cuda.le5090_cuda_event_destroy(ev);
        if (self.ev_copy_done[0]) |ev| _ = cuda.le5090_cuda_event_destroy(ev);
        if (self.ev_copy_done[1]) |ev| _ = cuda.le5090_cuda_event_destroy(ev);
        if (self.ev_comp_done[0]) |ev| _ = cuda.le5090_cuda_event_destroy(ev);
        if (self.ev_comp_done[1]) |ev| _ = cuda.le5090_cuda_event_destroy(ev);
        if (self.copy_stream) |cs| _ = cuda.le5090_cuda_stream_destroy(cs);
        if (self.stream) |s| _ = cuda.le5090_cuda_stream_destroy(s);
        self.* = .{};
    }

    pub fn reset(self: *Qwen38Engine) void {
        self.cur_pos = 0;
        self.mtp_pos = 0;
        const zero: i32 = 0;
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&zero), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_mtp_pos), @ptrCast(&zero), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_rope_delta), @ptrCast(&zero), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_memset_async(self.gdn_conv_base, 0, @intCast(self.gdn_conv_block_bytes), self.stream));
        sys.check_cuda(cuda.le5090_cuda_memset_async(self.gdn_rec_base, 0, @intCast(self.gdn_rec_block_bytes), self.stream));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
    }

    fn upload_sample_cfg(self: *Qwen38Engine, force_logits: bool) void {
        const inv_t: f32 = if (force_logits)
            -1.0
        else if (self.sample_params.temperature > 1e-6)
            1.0 / self.sample_params.temperature
        else
            0.0;
        const cfg: cuda.CSampleConfig = .{
            .inv_temp = inv_t,
            .top_p = self.sample_params.top_p,
            .top_k = self.sample_params.top_k,
            .pad = 0,
            .seed = self.sample_params.seed,
        };
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_sample_cfg), @ptrCast(&cfg), @sizeOf(cuda.CSampleConfig), self.stream));
    }

    fn run_linear(self: *Qwen38Engine, w: *const cuda.CLinearWeight, x_h: *const anyopaque, y: [*]f32, B: i32) void {
        if (B <= 8 or (B <= 32 and w.kind != @intFromEnum(constants.WeightKind.bf16))) {
            cuda.le5090_launch_linear_h(w, x_h, y, B, self.stream);
        } else {
            cuda.le5090_launch_prefill_gemm_h(w, x_h, y, self.d_w_f16_scratch, B, self.stream);
        }
    }

    fn run_bf16_small(self: *Qwen38Engine, w_ptr: *const anyopaque, x_h: *const anyopaque, y: [*]f32, rows: i32, cols: i32, B: i32) void {
        if (B <= 32) {
            cuda.qwen38_bf16_linear_h(w_ptr, x_h, y, rows, cols, B, self.stream);
        } else {
            const lw: cuda.CLinearWeight = .{
                .kind = @intFromEnum(constants.WeightKind.bf16),
                .rows = rows,
                .cols = cols,
                .data = @constCast(w_ptr),
                .global_scale = 1.0,
            };
            cuda.le5090_launch_prefill_gemm_h(&lw, x_h, y, self.d_w_f16_scratch, B, self.stream);
        }
    }

    fn snapshot_gdn(self: *Qwen38Engine) void {
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(self.gdn_snap_conv.?, self.gdn_conv_base, @intCast(self.gdn_conv_block_bytes), self.stream));
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(self.gdn_snap_rec.?, self.gdn_rec_base, @intCast(self.gdn_rec_block_bytes), self.stream));
    }

    fn restore_and_replay_gdn(self: *Qwen38Engine, keep_count: i32) void {
        const kc_u: usize = @intCast(@max(0, keep_count));
        if (self.use_graphs and kc_u <= spec_max_batch) {
            const slot = &self.gdn_rollback_graphs[kc_u];
            if (slot.* == null) {
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                cuda.qwen38_gdn_replay_all48(
                    self.gdn_hist_qkv.?,
                    self.gdn_hist_a.?,
                    self.gdn_hist_b.?,
                    self.weights.gdn_conv_w_ptrs.?,
                    self.weights.gdn_a_log_ptrs.?,
                    self.weights.gdn_dt_bias_ptrs.?,
                    self.gdn_snap_conv.?,
                    self.gdn_conv_base,
                    @intCast(self.gdn_conv_each_bytes),
                    self.gdn_snap_rec.?,
                    self.gdn_rec_base,
                    @intCast(self.gdn_rec_each_bytes),
                    keep_count,
                    @intCast(spec_max_batch),
                    self.stream,
                );
                var exec: ?*anyopaque = null;
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &exec));
                slot.* = exec;
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(slot.*.?, self.stream));
        } else {
            cuda.qwen38_gdn_replay_all48(
                self.gdn_hist_qkv.?,
                self.gdn_hist_a.?,
                self.gdn_hist_b.?,
                self.weights.gdn_conv_w_ptrs.?,
                self.weights.gdn_a_log_ptrs.?,
                self.weights.gdn_dt_bias_ptrs.?,
                self.gdn_snap_conv.?,
                self.gdn_conv_base,
                @intCast(self.gdn_conv_each_bytes),
                self.gdn_snap_rec.?,
                self.gdn_rec_base,
                @intCast(self.gdn_rec_each_bytes),
                keep_count,
                @intCast(spec_max_batch),
                self.stream,
            );
        }
    }

    /// Runs the 1-layer native Qwen3.8 MTP head for `B` tokens:
    /// Input: `d_tokens[0..B]` (shifted next tokens) + `hid_in[0..B*5120]` (post-norm hidden states).
    /// Output: updates MTP KV cache at `d_mtp_pos..+B`, writes post-mtp-norm FP32 to `hid_out`,
    /// and if `sample_last`, runs `lm_head` on the last token to write argmax into `d_out_tokens[0]`.
    fn run_mtp_forward(
        self: *Qwen38Engine,
        hid_in: [*]const f32,
        hid_out: ?[*]f32,
        B: i32,
        sample_last: bool,
    ) void {
        self.run_mtp_forward_ex(hid_in, hid_out, B, sample_last, false, false);
    }

    fn run_mtp_forward_ex(
        self: *Qwen38Engine,
        hid_in: [*]const f32,
        hid_out: ?[*]f32,
        B: i32,
        sample_last: bool,
        preloaded_emb: bool,
        use_mrope: bool,
    ) void {
        const w = self.weights;
        const mtp = &w.mtp;
        const kv_fmt_i: i32 = @intFromEnum(self.kv_format);

        // 1. Embed shifted tokens -> d_mtp_emb, then concat([norm(emb), norm(hid)]) -> d_mtp_fc_in_h [B, 10240] FP16
        if (!preloaded_emb) {
            cuda.qwen38_embed_lookup(w.embed.?, self.d_tokens, self.d_mtp_emb.?, B, self.stream);
        }
        cuda.qwen38_mtp_prep_fc_f16(
            self.d_mtp_emb.?,
            hid_in,
            mtp.pre_fc_norm_emb.?,
            mtp.pre_fc_norm_hid.?,
            self.d_mtp_fc_in_h.?,
            B,
            self.stream,
        );

        // 2. mtp.fc: [B, 10240] FP16 -> d_x [B, 5120] FP32
        self.run_linear(&mtp.fc, self.d_mtp_fc_in_h.?, self.d_x, B);

        // 3. mtp.layers.0 (Full Gated Attention + Dense NVFP4 SwiGLU MLP)
        cuda.qwen38_rmsnorm_f16(self.d_x, mtp.input_norm.?, self.d_norm_h, B, self.stream);
        if (B <= 8) {
            cuda.le5090_launch_fused_full_qkv(&mtp.q_proj, &mtp.k_proj, &mtp.v_proj, self.d_norm_h, self.d_qkv_or_qg, self.d_k_or_a, self.d_v_or_b, B, self.stream);
        } else {
            self.run_linear(&mtp.q_proj, self.d_norm_h, self.d_qkv_or_qg, B);
            self.run_linear(&mtp.k_proj, self.d_norm_h, self.d_k_or_a, B);
            self.run_linear(&mtp.v_proj, self.d_norm_h, self.d_v_or_b, B);
        }
        cuda.qwen38_full_attn_prep_store(
            self.d_qkv_or_qg,
            self.d_k_or_a,
            self.d_v_or_b,
            mtp.q_norm.?,
            mtp.k_norm.?,
            self.d_z_or_q,
            self.mtp_k_cache.?,
            self.mtp_v_cache.?,
            self.mtp_k_scale,
            self.mtp_v_scale,
            kv_fmt_i,
            @intCast(self.max_seq),
            B,
            self.d_mtp_pos,
            if (use_mrope) self.d_pos3 else null,
            self.d_rope_delta,
            self.stream,
        );
        if (B <= 32) {
            cuda.qwen38_full_attn_decode(
                self.d_z_or_q,
                self.d_qkv_or_qg,
                self.mtp_k_cache.?,
                self.mtp_v_cache.?,
                self.mtp_k_scale,
                self.mtp_v_scale,
                kv_fmt_i,
                self.d_split_buf,
                self.d_attn_o_h,
                B,
                self.d_mtp_pos,
                self.stream,
            );
        } else {
            cuda.qwen38_full_attn_prefill(
                self.d_z_or_q,
                self.d_qkv_or_qg,
                self.mtp_k_cache.?,
                self.mtp_v_cache.?,
                self.mtp_k_scale,
                self.mtp_v_scale,
                kv_fmt_i,
                self.d_attn_o_h,
                B,
                self.d_mtp_pos,
                self.stream,
            );
        }
        self.run_linear(&mtp.o_proj, self.d_attn_o_h, self.d_y, B);
        cuda.qwen38_res_add_ablate_rmsnorm_f16(self.d_x, self.d_y, mtp.post_norm.?, self.d_norm_h, null, null, null, B, self.stream);

        if (B <= 32 and mtp.gate_proj.kind == @intFromEnum(constants.WeightKind.nvfp4)) {
            cuda.le5090_launch_fused_gate_up_swiglu(&mtp.gate_proj, &mtp.up_proj, self.d_norm_h, self.d_mlp_h, B, self.stream);
        } else {
            self.run_linear(&mtp.gate_proj, self.d_norm_h, self.d_gate, B);
            self.run_linear(&mtp.up_proj, self.d_norm_h, self.d_up, B);
            cuda.qwen38_swiglu_f16(self.d_gate, self.d_up, self.d_mlp_h, B, self.stream);
        }
        self.run_linear(&mtp.down_proj, self.d_mlp_h, self.d_y, B);
        cuda.qwen38_res_add_ablate(self.d_x, self.d_y, null, null, null, null, B, self.stream);

        // 4. mtp.norm -> optional hid_out + optional lm_head argmax
        if (hid_out != null or sample_last) {
            const target_x = if (hid_out != null) self.d_x else (self.d_x + @as(usize, @intCast(B - 1)) * qw.hidden_dim);
            const norm_b: i32 = if (hid_out != null) B else 1;
            if (hid_out) |ho| {
                cuda.qwen38_rmsnorm_f32_f16(target_x, mtp.norm.?, self.d_norm_h, ho, norm_b, self.stream);
            } else {
                cuda.qwen38_rmsnorm_f16(target_x, mtp.norm.?, self.d_norm_h, 1, self.stream);
            }
            if (sample_last) {
                const lm_in: *const anyopaque = if (hid_out != null and B > 1)
                    @ptrCast(@as([*]u8, @ptrCast(self.d_norm_h)) + @as(usize, @intCast(B - 1)) * qw.hidden_dim * 2)
                else
                    self.d_norm_h;
                cuda.qwen38_lm_head_sample(
                    &w.lm_head,
                    lm_in,
                    self.d_out_tokens,
                    null,
                    self.d_lm_val,
                    self.d_lm_idx,
                    null, // always greedy argmax for draft token!
                    self.d_mtp_pos,
                    1,
                    self.stream,
                );
            }
        }
        cuda.qwen38_add_pos(self.d_mtp_pos, B, self.stream);
        self.mtp_pos += @intCast(B);
    }

    fn forward_batch(
        self: *Qwen38Engine,
        B: i32,
        run_lm_head: bool,
        dump_writes_enabled: bool,
        use_pos3: bool,
        skip_embed: bool,
        record_gdn_hist: bool,
        save_all_final_h: bool,
        lm_head_all_b: bool,
    ) void {
        const w = self.weights;
        const kv_fmt_i: i32 = @intFromEnum(self.kv_format);

        if (!skip_embed) {
            cuda.qwen38_embed_lookup(w.embed.?, self.d_tokens, self.d_x, B, self.stream);
        }
        const can_fuse_norm = !dump_writes_enabled;
        if (can_fuse_norm) {
            cuda.qwen38_rmsnorm_f16(self.d_x, w.layers[0].input_norm.?, self.d_norm_h, B, self.stream);
        }

        const offload_start: u32 = qw.layer_count - w.offload_layers;
        const use_async_stage: bool = (w.offload_layers > 0 and self.copy_stream != null and self.d_mlp_stage[0] != null);
        if (use_async_stage) {
            // Fork copy_stream from compute stream and start prefetching first offloaded MLP immediately!
            sys.check_cuda(cuda.le5090_cuda_event_record(self.ev_fork.?, self.stream));
            sys.check_cuda(cuda.le5090_cuda_stream_wait_event(self.copy_stream.?, self.ev_fork.?));
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                self.d_mlp_stage[0].?,
                w.layers[offload_start].host_mlp_blob.?,
                @intCast(qw.mlp_blob_bytes),
                self.copy_stream.?,
            ));
            sys.check_cuda(cuda.le5090_cuda_event_record(self.ev_copy_done[0].?, self.copy_stream.?));
        }

        var l: u32 = 0;
        while (l < qw.layer_count) : (l += 1) {
            const lw: *const qw.Qwen38LayerWeights = &w.layers[l];
            if (use_async_stage and l >= offload_start and l + 1 < qw.layer_count) {
                const next_slot: usize = ((l + 1) - offload_start) & 1;
                if (l >= offload_start + 1) {
                    sys.check_cuda(cuda.le5090_cuda_stream_wait_event(self.copy_stream.?, self.ev_comp_done[next_slot].?));
                }
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                    self.d_mlp_stage[next_slot].?,
                    w.layers[l + 1].host_mlp_blob.?,
                    @intCast(qw.mlp_blob_bytes),
                    self.copy_stream.?,
                ));
                sys.check_cuda(cuda.le5090_cuda_event_record(self.ev_copy_done[next_slot].?, self.copy_stream.?));
            }
            if (!can_fuse_norm) {
                cuda.qwen38_rmsnorm_f16(self.d_x, lw.input_norm.?, self.d_norm_h, B, self.stream);
            }

            if (lw.is_full_attn) {
                const fi = lw.sub_idx;
                if (B <= 8) {
                    cuda.le5090_launch_fused_full_qkv(&lw.q_proj, &lw.k_proj, &lw.v_proj, self.d_norm_h, self.d_qkv_or_qg, self.d_k_or_a, self.d_v_or_b, B, self.stream);
                } else {
                    self.run_linear(&lw.q_proj, self.d_norm_h, self.d_qkv_or_qg, B);
                    self.run_linear(&lw.k_proj, self.d_norm_h, self.d_k_or_a, B);
                    self.run_linear(&lw.v_proj, self.d_norm_h, self.d_v_or_b, B);
                }

                cuda.qwen38_full_attn_prep_store(
                    self.d_qkv_or_qg,
                    self.d_k_or_a,
                    self.d_v_or_b,
                    lw.q_norm.?,
                    lw.k_norm.?,
                    self.d_z_or_q,
                    self.k_caches[fi],
                    self.v_caches[fi],
                    self.k_scales[fi],
                    self.v_scales[fi],
                    kv_fmt_i,
                    @intCast(self.max_seq),
                    B,
                    self.d_pos,
                    if (use_pos3) self.d_pos3 else null,
                    self.d_rope_delta,
                    self.stream,
                );

                if (B <= 32) {
                    cuda.qwen38_full_attn_decode(
                        self.d_z_or_q,
                        self.d_qkv_or_qg,
                        self.k_caches[fi],
                        self.v_caches[fi],
                        self.k_scales[fi],
                        self.v_scales[fi],
                        kv_fmt_i,
                        self.d_split_buf,
                        self.d_attn_o_h,
                        B,
                        self.d_pos,
                        self.stream,
                    );
                } else {
                    cuda.qwen38_full_attn_prefill(
                        self.d_z_or_q,
                        self.d_qkv_or_qg,
                        self.k_caches[fi],
                        self.v_caches[fi],
                        self.k_scales[fi],
                        self.v_scales[fi],
                        kv_fmt_i,
                        self.d_attn_o_h,
                        B,
                        self.d_pos,
                        self.stream,
                    );
                }
                self.run_linear(&lw.o_proj, self.d_attn_o_h, self.d_y, B);
            } else {
                const gi = lw.sub_idx;
                if (B <= 8) {
                    cuda.le5090_launch_fused_gdn_in_proj(&lw.in_proj_qkv, &lw.in_proj_z, lw.in_proj_a.?, lw.in_proj_b.?, self.d_norm_h, self.d_qkv_or_qg, self.d_z_or_q, self.d_k_or_a, self.d_v_or_b, B, self.stream);
                } else {
                    self.run_linear(&lw.in_proj_qkv, self.d_norm_h, self.d_qkv_or_qg, B);
                    self.run_linear(&lw.in_proj_z, self.d_norm_h, self.d_z_or_q, B);
                    self.run_bf16_small(lw.in_proj_a.?, self.d_norm_h, self.d_k_or_a, qw.gdn_num_v_heads, qw.hidden_dim, B);
                    self.run_bf16_small(lw.in_proj_b.?, self.d_norm_h, self.d_v_or_b, qw.gdn_num_v_heads, qw.hidden_dim, B);
                }

                if (record_gdn_hist) {
                    const bu: usize = @intCast(B);
                    const qkv_dst = self.gdn_hist_qkv.? + @as(usize, gi) * spec_max_batch * qw.gdn_conv_dim;
                    const a_dst = self.gdn_hist_a.? + @as(usize, gi) * spec_max_batch * qw.gdn_num_v_heads;
                    const b_dst = self.gdn_hist_b.? + @as(usize, gi) * spec_max_batch * qw.gdn_num_v_heads;
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(qkv_dst), @ptrCast(self.d_qkv_or_qg), bu * qw.gdn_conv_dim * 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(a_dst), @ptrCast(self.d_k_or_a), bu * qw.gdn_num_v_heads * 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(b_dst), @ptrCast(self.d_v_or_b), bu * qw.gdn_num_v_heads * 4, self.stream));
                }

                cuda.qwen38_gdn_conv1d_silu(self.d_qkv_or_qg, lw.conv1d_w.?, self.gdn_conv_states[gi], B, self.stream);
                cuda.qwen38_gdn_recurrent(
                    self.d_qkv_or_qg,
                    self.d_k_or_a,
                    self.d_v_or_b,
                    lw.a_log.?,
                    lw.dt_bias.?,
                    self.gdn_rec_states[gi],
                    self.d_attn_o,
                    B,
                    self.stream,
                );
                cuda.qwen38_gdn_norm_gate_f16(self.d_attn_o, self.d_z_or_q, lw.gdn_norm.?, self.d_attn_o_h, B, self.stream);
                self.run_linear(&lw.out_proj, self.d_attn_o_h, self.d_y, B);
            }

            const attn_abl = ablation_slice(w, false, l);
            if (can_fuse_norm) {
                cuda.qwen38_res_add_ablate_rmsnorm_f16(self.d_x, self.d_y, lw.post_norm.?, self.d_norm_h, attn_abl.r, attn_abl.d, attn_abl.p, B, self.stream);
            } else {
                const dump_attn: ?[*]f32 = if (self.d_dump_writes != null)
                    self.d_dump_writes.? + @as(usize, l) * qw.hidden_dim
                else
                    null;
                cuda.qwen38_res_add_ablate(self.d_x, self.d_y, attn_abl.r, attn_abl.d, attn_abl.p, dump_attn, B, self.stream);
                cuda.qwen38_rmsnorm_f16(self.d_x, lw.post_norm.?, self.d_norm_h, B, self.stream);
            }

            // Dense SwiGLU MLP (Fused for B=1..8! Async-staged in VRAM when offloaded -> 1,500 GB/s HBM!)
            var gate_w: cuda.CLinearWeight = lw.gate_proj;
            var up_w: cuda.CLinearWeight = lw.up_proj;
            var down_w: cuda.CLinearWeight = lw.down_proj;
            const staged_here: bool = (use_async_stage and lw.is_offloaded);
            var cur_slot: usize = 0;
            if (staged_here) {
                cur_slot = (l - offload_start) & 1;
                sys.check_cuda(cuda.le5090_cuda_stream_wait_event(self.stream, self.ev_copy_done[cur_slot].?));
                const sbase: [*]u8 = @ptrCast(self.d_mlp_stage[cur_slot].?);
                gate_w.data = @ptrCast(sbase + @as(usize, @intCast(qw.mlp_blob_off_gate_d)));
                gate_w.scales = @ptrCast(sbase + @as(usize, @intCast(qw.mlp_blob_off_gate_s)));
                up_w.data = @ptrCast(sbase + @as(usize, @intCast(qw.mlp_blob_off_up_d)));
                up_w.scales = @ptrCast(sbase + @as(usize, @intCast(qw.mlp_blob_off_up_s)));
                down_w.data = @ptrCast(sbase + @as(usize, @intCast(qw.mlp_blob_off_down_d)));
                down_w.scales = @ptrCast(sbase + @as(usize, @intCast(qw.mlp_blob_off_down_s)));
            }
            if (B <= 32) {
                cuda.le5090_launch_fused_gate_up_swiglu(&gate_w, &up_w, self.d_norm_h, self.d_mlp_h, B, self.stream);
            } else {
                self.run_linear(&gate_w, self.d_norm_h, self.d_gate, B);
                self.run_linear(&up_w, self.d_norm_h, self.d_up, B);
                cuda.qwen38_swiglu_f16(self.d_gate, self.d_up, self.d_mlp_h, B, self.stream);
            }
            self.run_linear(&down_w, self.d_mlp_h, self.d_y, B);
            if (staged_here and l + 2 < qw.layer_count) {
                sys.check_cuda(cuda.le5090_cuda_event_record(self.ev_comp_done[cur_slot].?, self.stream));
            }

            const mlp_abl = ablation_slice(w, true, l);
            if (can_fuse_norm and l + 1 < qw.layer_count) {
                cuda.qwen38_res_add_ablate_rmsnorm_f16(self.d_x, self.d_y, w.layers[l + 1].input_norm.?, self.d_norm_h, mlp_abl.r, mlp_abl.d, mlp_abl.p, B, self.stream);
            } else if (can_fuse_norm and l + 1 == qw.layer_count and B == 1 and run_lm_head and !save_all_final_h) {
                cuda.qwen38_res_add_ablate_rmsnorm_f16(self.d_x, self.d_y, w.final_norm.?, self.d_norm_h, mlp_abl.r, mlp_abl.d, mlp_abl.p, 1, self.stream);
            } else {
                const dump_mlp: ?[*]f32 = if (dump_writes_enabled and self.d_dump_writes != null)
                    self.d_dump_writes.? + (@as(usize, qw.layer_count) + l) * qw.hidden_dim
                else
                    null;
                cuda.qwen38_res_add_ablate(self.d_x, self.d_y, mlp_abl.r, mlp_abl.d, mlp_abl.p, dump_mlp, B, self.stream);
            }
            if (self.dflash2.active) {
                self.dflash2.capture_layer(l, self.d_x, B, self.stream);
            }
        }

        if (save_all_final_h) {
            cuda.qwen38_rmsnorm_f32_f16(self.d_x, w.final_norm.?, self.d_norm_h, self.d_last_hidden.?, B, self.stream);
        }

        if (run_lm_head) {
            if (lm_head_all_b) {
                if (!save_all_final_h) {
                    cuda.qwen38_rmsnorm_f16(self.d_x, w.final_norm.?, self.d_norm_h, B, self.stream);
                }
                const is_stoch = (self.sample_params.temperature > 1e-6);
                cuda.qwen38_lm_head_sample(
                    &w.lm_head,
                    self.d_norm_h,
                    self.d_out_tokens,
                    if (is_stoch) self.d_logits else null,
                    self.d_lm_val,
                    self.d_lm_idx,
                    if (is_stoch) self.d_sample_cfg else null,
                    self.d_pos,
                    B,
                    self.stream,
                );
            } else {
                const lm_in: *const anyopaque = if (save_all_final_h)
                    @ptrCast(@as([*]u8, @ptrCast(self.d_norm_h)) + @as(usize, @intCast(B - 1)) * qw.hidden_dim * 2)
                else blk: {
                    if (!(can_fuse_norm and B == 1)) {
                        const last_x = self.d_x + @as(usize, @intCast(B - 1)) * qw.hidden_dim;
                        cuda.qwen38_rmsnorm_f16(last_x, w.final_norm.?, self.d_norm_h, 1, self.stream);
                    }
                    break :blk self.d_norm_h;
                };
                cuda.qwen38_lm_head_sample(
                    &w.lm_head,
                    lm_in,
                    self.d_out_tokens,
                    self.d_logits,
                    self.d_lm_val,
                    self.d_lm_idx,
                    self.d_sample_cfg,
                    self.d_pos,
                    1,
                    self.stream,
                );
            }
        }
        cuda.qwen38_add_pos(self.d_pos, B, self.stream);
    }

    fn ensure_decode_graph(self: *Qwen38Engine) void {
        if (!self.use_graphs or self.decode_graph != null) return;
        sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
        self.forward_batch(1, true, false, false, false, false, false, false);
        var exec: ?*anyopaque = null;
        sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &exec));
        self.decode_graph = exec;
    }

    fn run_verify_batched(self: *Qwen38Engine, B: usize, is_stoch: bool) void {
        const need_final_h = !self.dflash2.active;
        if (self.use_graphs and B >= 2 and B <= spec_max_batch) {
            const table = if (is_stoch) &self.verify_graphs_stoch else &self.verify_graphs_greedy;
            if (table[B] == null) {
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                self.snapshot_gdn();
                self.forward_batch(@intCast(B), true, false, false, false, true, need_final_h, true);
                var exec: ?*anyopaque = null;
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &exec));
                table[B] = exec;
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(table[B].?, self.stream));
        } else {
            self.snapshot_gdn();
            self.forward_batch(@intCast(B), true, false, false, false, true, need_final_h, true);
        }
    }

    fn run_dflash2_draft_graphed(self: *Qwen38Engine) void {
        const w = self.weights;
        const d_anchor: *const i32 = @ptrCast(self.d_tokens);
        if (self.use_graphs) {
            if (self.dflash2_draft_graph == null) {
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                self.dflash2.run_backbone(w.embed.?, d_anchor, self.d_pos, self.stream);
                cuda.qwen38_lm_head_sample(
                    &w.lm_head,
                    self.dflash2.d_norm_h.?,
                    self.d_out_tokens,
                    self.d_logits,
                    self.d_lm_val,
                    self.d_lm_idx,
                    null,
                    self.d_pos,
                    @intCast(dflash2_mod.num_drafts),
                    self.stream,
                );
                self.dflash2.finish_select(
                    self.d_logits,
                    qw.vocab_size,
                    d_anchor,
                    self.dflash2.d_drafts.?,
                    dflash2_mod.num_drafts,
                    self.stream,
                );
                var exec: ?*anyopaque = null;
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &exec));
                self.dflash2_draft_graph = exec;
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(self.dflash2_draft_graph.?, self.stream));
        } else {
            self.dflash2.run_backbone(w.embed.?, d_anchor, self.d_pos, self.stream);
            cuda.qwen38_lm_head_sample(
                &w.lm_head,
                self.dflash2.d_norm_h.?,
                self.d_out_tokens,
                self.d_logits,
                self.d_lm_val,
                self.d_lm_idx,
                null,
                self.d_pos,
                @intCast(dflash2_mod.num_drafts),
                self.stream,
            );
            self.dflash2.finish_select(
                self.d_logits,
                qw.vocab_size,
                d_anchor,
                self.dflash2.d_drafts.?,
                dflash2_mod.num_drafts,
                self.stream,
            );
        }
    }

    /// 1-Graph Fused DFlash2 Draft (7 tokens) + Token Assembly + GDN Snapshot + Main Verify (B=8) -> ZERO mid-step GPU stall!
    fn run_dflash2_step_graphed(self: *Qwen38Engine, is_stoch: bool) void {
        const w = self.weights;
        const d_anchor: *const i32 = @ptrCast(self.d_draft_tokens + (spec_max_batch - 1));
        if (self.use_graphs) {
            const slot = if (is_stoch) &self.dflash2_step_graph_stoch else &self.dflash2_step_graph_greedy;
            if (slot.* == null) {
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                self.dflash2.run_backbone(w.embed.?, d_anchor, self.d_pos, self.stream);
                cuda.qwen38_lm_head_sample(
                    &w.lm_head,
                    self.dflash2.d_norm_h.?,
                    self.d_out_tokens,
                    self.d_logits,
                    self.d_lm_val,
                    self.d_lm_idx,
                    null,
                    self.d_pos,
                    @intCast(dflash2_mod.num_drafts),
                    self.stream,
                );
                self.dflash2.finish_select(
                    self.d_logits,
                    qw.vocab_size,
                    d_anchor,
                    self.dflash2.d_drafts.?,
                    dflash2_mod.num_drafts,
                    self.stream,
                );
                cuda.qwen38_mtp_assemble_verify(d_anchor, self.dflash2.d_drafts.?, self.d_tokens, @intCast(dflash2_mod.num_drafts), self.stream);
                self.snapshot_gdn();
                self.forward_batch(@intCast(dflash2_mod.block_size), true, false, false, false, true, false, true);
                var exec: ?*anyopaque = null;
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &exec));
                slot.* = exec;
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(slot.*.?, self.stream));
        } else {
            self.dflash2.run_backbone(w.embed.?, d_anchor, self.d_pos, self.stream);
            cuda.qwen38_lm_head_sample(
                &w.lm_head,
                self.dflash2.d_norm_h.?,
                self.d_out_tokens,
                self.d_logits,
                self.d_lm_val,
                self.d_lm_idx,
                null,
                self.d_pos,
                @intCast(dflash2_mod.num_drafts),
                self.stream,
            );
            self.dflash2.finish_select(
                self.d_logits,
                qw.vocab_size,
                d_anchor,
                self.dflash2.d_drafts.?,
                dflash2_mod.num_drafts,
                self.stream,
            );
            cuda.qwen38_mtp_assemble_verify(d_anchor, self.dflash2.d_drafts.?, self.d_tokens, @intCast(dflash2_mod.num_drafts), self.stream);
            self.snapshot_gdn();
            self.forward_batch(@intCast(dflash2_mod.block_size), true, false, false, false, true, false, true);
        }
    }

    /// CUDA-Graphed DFlash2 context commit (reads `*self.d_pos` on GPU -> 17 launches reduced to 1 graph launch!)
    fn run_dflash2_commit_graphed(self: *Qwen38Engine, n_commit: usize) void {
        if (self.use_graphs and n_commit >= 1 and n_commit <= spec_max_batch) {
            const slot = &self.df2_commit_graphs[n_commit];
            if (slot.* == null) {
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                self.dflash2.commit_context_ex(@intCast(n_commit), 0, self.d_pos, null, self.stream);
                var exec: ?*anyopaque = null;
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &exec));
                slot.* = exec;
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(slot.*.?, self.stream));
        } else {
            self.dflash2.commit_context_ex(@intCast(n_commit), 0, self.d_pos, null, self.stream);
        }
    }

    fn run_mtp_step_graphed(self: *Qwen38Engine, k: usize, is_stoch: bool) void {
        const B: usize = k + 1;
        const d_anchor: *i32 = @ptrCast(self.d_draft_tokens + (spec_max_batch - 1));
        if (self.use_graphs and k >= 1 and k < spec_max_batch - 1) {
            const table = if (is_stoch) &self.mtp_step_graphs_stoch else &self.mtp_step_graphs_greedy;
            if (table[k] == null) {
                const saved_pos = self.mtp_pos;
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                cuda.qwen38_mtp_prep_step(self.d_pos, self.d_mtp_pos, self.d_tokens, d_anchor, self.stream);
                var j: usize = 0;
                while (j < k) : (j += 1) {
                    const hin: [*]const f32 = if (j == 0) self.d_mtp_prev_h.? else self.d_mtp_cur_h.?;
                    self.run_mtp_forward(hin, self.d_mtp_cur_h, 1, true);
                    cuda.qwen38_mtp_chain_token(self.d_out_tokens, self.d_tokens, self.d_draft_tokens, @intCast(j), self.stream);
                }
                cuda.qwen38_mtp_assemble_verify(d_anchor, self.d_draft_tokens, self.d_tokens, @intCast(k), self.stream);
                self.snapshot_gdn();
                self.forward_batch(@intCast(B), true, false, false, false, true, true, true);
                var exec: ?*anyopaque = null;
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &exec));
                table[k] = exec;
                self.mtp_pos = saved_pos;
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(table[k].?, self.stream));
            self.mtp_pos += @intCast(k);
        } else {
            cuda.qwen38_mtp_prep_step(self.d_pos, self.d_mtp_pos, self.d_tokens, d_anchor, self.stream);
            var j: usize = 0;
            while (j < k) : (j += 1) {
                const hin: [*]const f32 = if (j == 0) self.d_mtp_prev_h.? else self.d_mtp_cur_h.?;
                self.run_mtp_forward(hin, self.d_mtp_cur_h, 1, true);
                cuda.qwen38_mtp_chain_token(self.d_out_tokens, self.d_tokens, self.d_draft_tokens, @intCast(j), self.stream);
            }
            cuda.qwen38_mtp_assemble_verify(d_anchor, self.d_draft_tokens, self.d_tokens, @intCast(k), self.stream);
            self.snapshot_gdn();
            self.forward_batch(@intCast(B), true, false, false, false, true, true, true);
        }
    }

    fn run_mtp_draft_k_graphed(self: *Qwen38Engine, k: usize) void {
        if (self.use_graphs and k >= 1 and k < spec_max_batch) {
            const slot = &self.mtp_draft_graphs[k];
            if (slot.* == null) {
                const saved_pos = self.mtp_pos;
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                var j: usize = 0;
                while (j < k) : (j += 1) {
                    const hin: [*]const f32 = if (j == 0) self.d_mtp_prev_h.? else self.d_mtp_cur_h.?;
                    self.run_mtp_forward(hin, self.d_mtp_cur_h, 1, true);
                    cuda.qwen38_mtp_chain_token(self.d_out_tokens, self.d_tokens, self.d_draft_tokens, @intCast(j), self.stream);
                }
                var exec: ?*anyopaque = null;
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &exec));
                slot.* = exec;
                self.mtp_pos = saved_pos;
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(slot.*.?, self.stream));
            self.mtp_pos += @intCast(k);
        } else {
            var j: usize = 0;
            while (j < k) : (j += 1) {
                const hin: [*]const f32 = if (j == 0) self.d_mtp_prev_h.? else self.d_mtp_cur_h.?;
                self.run_mtp_forward(hin, self.d_mtp_cur_h, 1, true);
                cuda.qwen38_mtp_chain_token(self.d_out_tokens, self.d_tokens, self.d_draft_tokens, @intCast(j), self.stream);
            }
        }
    }

    fn run_mtp_refresh_graphed(self: *Qwen38Engine, n_acc: usize) void {
        if (self.use_graphs and n_acc >= 1 and n_acc < spec_max_batch) {
            const slot = &self.mtp_refresh_graphs[n_acc];
            if (slot.* == null) {
                const saved_pos = self.mtp_pos;
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                self.run_mtp_forward(self.d_last_hidden.?, null, @intCast(n_acc), false);
                var exec: ?*anyopaque = null;
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &exec));
                slot.* = exec;
                self.mtp_pos = saved_pos;
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(slot.*.?, self.stream));
            self.mtp_pos += @intCast(n_acc);
        } else {
            self.run_mtp_forward(self.d_last_hidden.?, null, @intCast(n_acc), false);
        }
    }

    pub fn save_prefix_checkpoint(self: *Qwen38Engine, tokens: []const i32, has_mtp: bool) void {
        if (tokens.len == 0 or tokens.len > self.max_seq) return;
        // 1) Slot selection: reuse identical prefix slot, else first empty slot, else LRU (lowest last_used_tick)
        var slot: ?usize = null;
        for (&self.prefix_slots, 0..) |*cp, i| {
            if (cp.valid and cp.len == tokens.len and std.mem.eql(i32, cp.tokens[0..cp.len], tokens)) {
                slot = i;
                break;
            }
        }
        if (slot == null) {
            for (&self.prefix_slots, 0..) |*cp, i| {
                if (!cp.valid) {
                    slot = i;
                    break;
                }
            }
        }
        if (slot == null) {
            var oldest: u64 = std.math.maxInt(u64);
            for (&self.prefix_slots, 0..) |*cp, i| {
                if (cp.last_used_tick < oldest) {
                    oldest = cp.last_used_tick;
                    slot = i;
                }
            }
        }
        const ti = slot orelse return;
        var cp = &self.prefix_slots[ti];
        cp.deinit();
        cp.* = .{};

        cp.len = tokens.len;
        cp.has_mtp = has_mtp;
        cp.has_df2 = self.dflash2.active;
        cp.tokens = sys.alloc_zeroed(i32, tokens.len);
        @memcpy(cp.tokens, tokens);

        const s = self.stream;
        const conv_b: usize = @intCast(self.gdn_conv_block_bytes);
        const rec_b: usize = @intCast(self.gdn_rec_block_bytes);
        cp.gdn_conv = sys.alloc_zeroed(u8, conv_b);
        cp.gdn_rec = sys.alloc_zeroed(u8, rec_b);
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.gdn_conv.ptr), self.gdn_conv_base, conv_b, s));
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.gdn_rec.ptr), self.gdn_rec_base, rec_b, s));

        // D2H K/V (+ per-token scales when kv_format != .bf16) for positions 0..len on every full-attn layer
        const data_bytes: usize = @intCast(kv_layer_data_bytes(@intCast(tokens.len), self.kv_format));
        const scale_bytes: usize = @intCast(kv_layer_scale_bytes(@intCast(tokens.len), self.kv_format));
        var fi: u32 = 0;
        while (fi < qw.full_layer_count) : (fi += 1) {
            cp.k_data[fi] = sys.alloc_zeroed(u8, data_bytes);
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.k_data[fi].ptr), self.k_caches[fi], data_bytes, s));
            cp.v_data[fi] = sys.alloc_zeroed(u8, data_bytes);
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.v_data[fi].ptr), self.v_caches[fi], data_bytes, s));
            if (self.kv_format != .bf16) {
                cp.k_scales[fi] = sys.alloc_zeroed(u8, scale_bytes);
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.k_scales[fi].ptr), self.k_scales[fi].?, scale_bytes, s));
                cp.v_scales[fi] = sys.alloc_zeroed(u8, scale_bytes);
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.v_scales[fi].ptr), self.v_scales[fi].?, scale_bytes, s));
            }
        }

        if (self.dflash2.active) {
            const df2_b: usize = self.dflash2.total_kv_ring_bytes();
            cp.df2_kv = sys.alloc_zeroed(u8, df2_b);
            self.dflash2.save_kv_rings_d2h(@ptrCast(cp.df2_kv.ptr), s);
        }
        if (has_mtp and !self.dflash2.active) {
            if (self.d_mtp_prev_h) |pmh| {
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(&cp.mtp_prev_h), @ptrCast(pmh), qw.hidden_dim * @sizeOf(f32), s));
            }
        }

        sys.check_cuda(cuda.le5090_cuda_stream_sync(s));
        self.prefix_lru_clock += 1;
        cp.last_used_tick = self.prefix_lru_clock;
        cp.valid = true;
    }

    pub fn try_restore_prefix(self: *Qwen38Engine, prompt: []const i32, need_mtp: bool) usize {
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (&self.prefix_slots, 0..) |*cp, i| {
            if (!cp.valid or cp.len == 0 or prompt.len <= cp.len) continue;
            if (self.dflash2.active and !cp.has_df2) continue;
            if (need_mtp and !self.dflash2.active and !cp.has_mtp) continue;
            if (!std.mem.eql(i32, prompt[0..cp.len], cp.tokens[0..cp.len])) continue;
            if (cp.len > best_len) {
                best_len = cp.len;
                best_idx = i;
            }
        }
        const idx = best_idx orelse {
            self.prefix_cache_misses += 1;
            return 0;
        };
        var cp = &self.prefix_slots[idx];
        self.prefix_lru_clock += 1;
        cp.last_used_tick = self.prefix_lru_clock;
        self.prefix_cache_hits += 1;
        const P: u32 = @intCast(cp.len);
        const s = self.stream;

        self.cur_pos = P;
        cuda.qwen38_set_pos(self.d_pos, @intCast(P), s);
        cuda.qwen38_set_pos(self.d_rope_delta, 0, s);
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.gdn_conv_base, @ptrCast(cp.gdn_conv.ptr), @intCast(self.gdn_conv_block_bytes), s));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.gdn_rec_base, @ptrCast(cp.gdn_rec.ptr), @intCast(self.gdn_rec_block_bytes), s));
        const restore_data: usize = @intCast(kv_layer_data_bytes(P, self.kv_format));
        const restore_scales: usize = @intCast(kv_layer_scale_bytes(P, self.kv_format));
        var fi: u32 = 0;
        while (fi < qw.full_layer_count) : (fi += 1) {
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.k_caches[fi], @ptrCast(cp.k_data[fi].ptr), restore_data, s));
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.v_caches[fi], @ptrCast(cp.v_data[fi].ptr), restore_data, s));
            if (self.kv_format != .bf16) {
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.k_scales[fi].?, @ptrCast(cp.k_scales[fi].ptr), restore_scales, s));
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.v_scales[fi].?, @ptrCast(cp.v_scales[fi].ptr), restore_scales, s));
            }
        }
        if (self.dflash2.active and cp.df2_kv.len > 0) {
            self.dflash2.restore_kv_rings_h2d(@ptrCast(cp.df2_kv.ptr), s);
        }
        if (need_mtp and !self.dflash2.active) {
            self.mtp_pos = P - 1;
            cuda.qwen38_set_pos(self.d_mtp_pos, @intCast(P - 1), s);
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_mtp_prev_h.?), @ptrCast(&cp.mtp_prev_h), qw.hidden_dim * @sizeOf(f32), s));
            self.h_tok_in[0] = prompt[cp.len];
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, s));
            self.run_mtp_forward(self.d_mtp_prev_h.?, null, 1, false);
        } else {
            self.mtp_pos = 0;
            cuda.qwen38_set_pos(self.d_mtp_pos, 0, s);
        }
        return cp.len;
    }

    pub fn prefill_and_sample_first(self: *Qwen38Engine, tokens: []const i32, feed_mtp: bool) i32 {
        return self.prefill_and_sample_first_from(tokens, 0, feed_mtp, 0);
    }

    fn find_prefix_save_boundary(tokens: []const i32, eos_id: i32) usize {
        if (tokens.len < 65) return 0;
        const scan_min = if (tokens.len > 20) tokens.len - 20 else 1;
        var i: usize = tokens.len - 1;
        while (i > scan_min) {
            i -= 1;
            if (tokens[i] == eos_id) {
                const boundary = i + 1;
                if (boundary >= 64 and boundary < tokens.len) return boundary;
                break;
            }
        }
        return tokens.len - 1;
    }

    fn prefill_and_sample_first_from(self: *Qwen38Engine, tokens: []const i32, start_off: usize, feed_mtp: bool, save_pos: usize) i32 {
        sys.check(tokens.len > start_off);
        sys.check(tokens.len <= self.max_seq);
        self.upload_sample_cfg(false);

        const do_save = (save_pos > start_off and save_pos < tokens.len);
        const use_old_mtp = feed_mtp and !self.dflash2.active;
        var saved = false;
        var off: usize = start_off;
        while (off < tokens.len) {
            const limit: usize = if (do_save and !saved) save_pos else tokens.len;
            const rem = limit - off;
            const chunk: usize = @min(rem, prefill_chunk_max);
            const hit_save = (do_save and !saved and off + chunk == save_pos);
            const is_last = (off + chunk == tokens.len);
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                @ptrCast(self.d_tokens),
                @ptrCast(tokens.ptr + off),
                chunk * 4,
                self.stream,
            ));
            self.forward_batch(@intCast(chunk), is_last, false, false, false, false, use_old_mtp, false);
            if (self.dflash2.active) {
                const need_df2_tail = (off + chunk + dflash2_mod.sw_cap >= tokens.len) or (do_save and !saved and off + chunk + dflash2_mod.sw_cap >= save_pos);
                if (need_df2_tail) {
                    self.dflash2.commit_context_ex(@intCast(chunk), @intCast(off), null, self.d_w_f16_scratch, self.stream);
                }
            }
            self.cur_pos += @intCast(chunk);

            if (use_old_mtp) {
                if (is_last or hit_save) {
                    // Save h_main[end-1] for either the prefix checkpoint or the first speculative draft step!
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(
                        @ptrCast(self.d_mtp_prev_h.?),
                        @ptrCast(self.d_last_hidden.? + (chunk - 1) * qw.hidden_dim),
                        qw.hidden_dim * 4,
                        self.stream,
                    ));
                }
                const n_feed: usize = if (is_last or hit_save) (chunk - 1) else chunk;
                if (n_feed > 0) {
                    // Shifted tokens tokens[off + 1 .. off + 1 + n_feed] paired with d_last_hidden[0 .. n_feed]
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                        @ptrCast(self.d_tokens),
                        @ptrCast(tokens.ptr + off + 1),
                        n_feed * 4,
                        self.stream,
                    ));
                    self.run_mtp_forward(self.d_last_hidden.?, null, @intCast(n_feed), false);
                }
            }
            off += chunk;

            if (hit_save) {
                self.save_prefix_checkpoint(tokens[0..save_pos], feed_mtp);
                if (use_old_mtp) {
                    // Bridge MTP from h_main[save_pos - 1] with tokens[save_pos] so mtp_pos == save_pos
                    self.h_tok_in[0] = tokens[save_pos];
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
                    self.run_mtp_forward(self.d_mtp_prev_h.?, null, 1, false);
                }
                saved = true;
            }
        }

        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(
            @ptrCast(self.h_tok_out),
            @ptrCast(self.d_out_tokens),
            4,
            self.stream,
        ));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        return self.h_tok_out[0];
    }

    pub fn prefill_and_sample_first_mm(
        self: *Qwen38Engine,
        tokens: []const i32,
        pos3: []const i32,
        spans: []const vision_mod.VisSpan,
        vis_embeds: []const f32,
        mrope_delta: i32,
        feed_mtp: bool,
    ) i32 {
        sys.check(tokens.len > 0);
        sys.check(self.cur_pos + tokens.len <= self.max_seq);
        sys.check(pos3.len >= tokens.len * 3);
        self.upload_sample_cfg(false);

        var off: usize = 0;
        while (off < tokens.len) {
            const rem = tokens.len - off;
            const chunk: usize = @min(rem, prefill_chunk_max);
            const is_last = (off + chunk == tokens.len);
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(tokens.ptr + off), chunk * 4, self.stream));
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_pos3), @ptrCast(pos3.ptr + off * 3), chunk * 3 * 4, self.stream));
            cuda.qwen38_embed_lookup(self.weights.embed.?, self.d_tokens, self.d_x, @intCast(chunk), self.stream);
            for (spans) |sp| {
                const ov0 = @max(sp.prompt_offset, off);
                const ov1 = @min(sp.prompt_offset + sp.token_count, off + chunk);
                if (ov0 < ov1) {
                    const n_ov = ov1 - ov0;
                    const dst_slot = ov0 - off;
                    const emb_slot = sp.embed_offset + (ov0 - sp.prompt_offset);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                        @ptrCast(self.d_x + dst_slot * qw.hidden_dim),
                        @ptrCast(vis_embeds.ptr + emb_slot * qw.hidden_dim),
                        n_ov * qw.hidden_dim * 4,
                        self.stream,
                    ));
                }
            }
            self.forward_batch(@intCast(chunk), is_last, false, true, true, false, feed_mtp and !self.dflash2.active, false);
            if (self.dflash2.active and off + chunk + dflash2_mod.sw_cap >= tokens.len) {
                self.dflash2.commit_context_ex(@intCast(chunk), @intCast(off), null, self.d_w_f16_scratch, self.stream);
            }
            self.cur_pos += @intCast(chunk);

            if (feed_mtp and !self.dflash2.active) {
                if (is_last) {
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(
                        @ptrCast(self.d_mtp_prev_h.?),
                        @ptrCast(self.d_last_hidden.? + (chunk - 1) * qw.hidden_dim),
                        qw.hidden_dim * 4,
                        self.stream,
                    ));
                }
                const n_feed: usize = if (is_last) (chunk - 1) else chunk;
                if (n_feed > 0) {
                    const sh_off = off + 1;
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(tokens.ptr + sh_off), n_feed * 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_pos3), @ptrCast(pos3.ptr + sh_off * 3), n_feed * 3 * 4, self.stream));
                    cuda.qwen38_embed_lookup(self.weights.embed.?, self.d_tokens, self.d_mtp_emb.?, @intCast(n_feed), self.stream);
                    for (spans) |sp| {
                        const ov0 = @max(sp.prompt_offset, sh_off);
                        const ov1 = @min(sp.prompt_offset + sp.token_count, sh_off + n_feed);
                        if (ov0 < ov1) {
                            const n_ov = ov1 - ov0;
                            const dst_slot = ov0 - sh_off;
                            const emb_slot = sp.embed_offset + (ov0 - sp.prompt_offset);
                            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                                @ptrCast(self.d_mtp_emb.? + dst_slot * qw.hidden_dim),
                                @ptrCast(vis_embeds.ptr + emb_slot * qw.hidden_dim),
                                n_ov * qw.hidden_dim * 4,
                                self.stream,
                            ));
                        }
                    }
                    self.run_mtp_forward_ex(self.d_last_hidden.?, null, @intCast(n_feed), false, true, true);
                }
            }
            off += chunk;
        }

        cuda.qwen38_set_pos(self.d_rope_delta, mrope_delta, self.stream);
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        return self.h_tok_out[0];
    }

    pub fn decode_step(self: *Qwen38Engine, tok: i32) i32 {
        self.h_tok_in[0] = tok;
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
        if (self.use_graphs) {
            self.ensure_decode_graph();
            sys.check_cuda(cuda.le5090_cuda_graph_launch(self.decode_graph.?, self.stream));
        } else {
            self.forward_batch(1, true, false, false, false, false, false, false);
        }
        self.cur_pos += 1;
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        return self.h_tok_out[0];
    }

    /// N-gram suffix lookup in prompt + generated history (Copy-Decode for code edits / JSON / repetition).
    fn lookup_ngram_draft(history: []const i32, hist_len: usize, max_k: usize, out_draft: []i32) usize {
        const n: usize = 4;
        if (hist_len < n + 2) return 0;
        const t0 = history[hist_len - 4];
        const t1 = history[hist_len - 3];
        const t2 = history[hist_len - 2];
        const t3 = history[hist_len - 1];
        // Scan backwards for most recent exact 4-gram match (bounded window 16K for <2us lookup)
        const min_i: usize = if (hist_len > 16384) hist_len - 16384 else 0;
        var i: usize = hist_len - n - 1;
        while (true) {
            if (history[i] == t0 and history[i + 1] == t1 and history[i + 2] == t2 and history[i + 3] == t3) {
                const avail = hist_len - (i + n);
                const k = @min(max_k, avail);
                var j: usize = 0;
                while (j < k) : (j += 1) out_draft[j] = history[i + n + j];
                return k;
            }
            if (i <= min_i) break;
            i -= 1;
        }
        return 0;
    }

    fn run_spec_decode_loop(
        self: *Qwen38Engine,
        prompt_tokens: []const i32,
        first_tok: i32,
        can_spec: bool,
        save_text_prefix: bool,
        max_new_tokens: u32,
        eos_id: i32,
        eos_id2: i32,
        callback: ?TokenCallback,
        cb_ctx: ?*anyopaque,
        out_tokens: ?[]i32,
        res: *GenerateResult,
    ) void {
        const is_stoch = (self.sample_params.temperature > 1e-6);
        var cur_tok = first_tok;

        // Seed history & O(1) SuffixDecoding index for longest-match Copy-Decode
        var hist_len: usize = @min(prompt_tokens.len, self.h_history.len);
        @memcpy(self.h_history[0..hist_len], prompt_tokens[0..hist_len]);
        self.suffix_idx.reset();
        self.suffix_idx.index_upto(self.h_history, hist_len);

        const td0 = sys.monotonic_ns();
        if (!can_spec) {
            var step: u32 = 0;
            while (step < max_new_tokens) : (step += 1) {
                if (out_tokens) |ob| {
                    if (step < ob.len) ob[step] = cur_tok;
                }
                res.tokens_generated += 1;
                if (hist_len < self.h_history.len) {
                    self.h_history[hist_len] = cur_tok;
                    hist_len += 1;
                }
                if (callback) |cb| {
                    if (!cb(cb_ctx.?, cur_tok)) break;
                }
                if (cur_tok == eos_id or (eos_id2 >= 0 and cur_tok == eos_id2)) break;
                if (step + 1 >= max_new_tokens or self.cur_pos + 1 >= self.max_seq) break;
                cur_tok = self.decode_step(cur_tok);
            }
            res.decode_ms = @as(f64, @floatFromInt(sys.monotonic_ns() - td0)) / 1_000_000.0;
            if (save_text_prefix and self.cur_pos <= hist_len and self.cur_pos > 0) {
                self.save_prefix_checkpoint(self.h_history[0..self.cur_pos], false);
            }
            return;
        }

        // Emit first token sampled right after prefill
        if (out_tokens) |ob| {
            if (0 < ob.len) ob[0] = cur_tok;
        }
        res.tokens_generated = 1;
        if (hist_len < self.h_history.len) {
            self.h_history[hist_len] = cur_tok;
            hist_len += 1;
        }
        if (callback) |cb| {
            if (!cb(cb_ctx.?, cur_tok)) {
                res.decode_ms = @as(f64, @floatFromInt(sys.monotonic_ns() - td0)) / 1_000_000.0;
                if (save_text_prefix and self.cur_pos <= hist_len) self.save_prefix_checkpoint(self.h_history[0..self.cur_pos], true);
                return;
            }
        }
        if (cur_tok == eos_id or (eos_id2 >= 0 and cur_tok == eos_id2)) {
            res.decode_ms = @as(f64, @floatFromInt(sys.monotonic_ns() - td0)) / 1_000_000.0;
            if (save_text_prefix and self.cur_pos <= hist_len) self.save_prefix_checkpoint(self.h_history[0..self.cur_pos], true);
            return;
        }

        // Lossless Hybrid Speculative Loop:
        // 1. Wide Copy-Decode (0 ms draft, up to B=32 via Blackwell TC Wide kernels!) for verbatim code/JSON/edits
        // 2. GPU-Chained Zero-Sync Graphed Native Qwen3.8 NVFP4 MTP + Adaptive k + Graphed 2-Launch GDN Rollback!
        const mtp_k_base: usize = @min(@as(usize, self.mtp_k), 7);
        var cur_k: usize = mtp_k_base;
        var df2_tail_hot: bool = false;
        var draft: [spec_max_batch]i32 = undefined;

        while (res.tokens_generated < max_new_tokens) {
            const rem_toks: usize = @as(usize, max_new_tokens) - res.tokens_generated;
            const rem_ctx: usize = if (self.cur_pos + 1 < self.max_seq) @as(usize, self.max_seq - self.cur_pos - 1) else 0;
            if (rem_ctx == 0) break;
            // Copy-pass width cap: B = k + 1 must stay <= 32 so the verify uses the
            // wide GEMV path instead of the B>32 prefill GEMM path (measured 2x+ slower
            // per pass, and it also changes the greedy token stream).
            const max_k = @min(@min(rem_toks - 1, rem_ctx), spec_max_batch - 1);
            if (max_k == 0) {
                cur_tok = self.decode_step(cur_tok);
                if (out_tokens) |ob| {
                    if (res.tokens_generated < ob.len) ob[res.tokens_generated] = cur_tok;
                }
                res.tokens_generated += 1;
                if (hist_len < self.h_history.len) {
                    self.h_history[hist_len] = cur_tok;
                    hist_len += 1;
                }
                if (callback) |cb| _ = cb(cb_ctx.?, cur_tok);
                break;
            }

            const P: u32 = self.cur_pos;

            // 1. Hybrid Speculative Drafting:
            //    (a) Direct O(1) SuffixDecoding longest-match Wide Copy-Decode (min_match=4, up to B=32!)
            //    (b) Else if DFlash2 active:
            //        - Fast Path (Natural/Reasoning): 1-Graph Fused DFlash2 + Verify (B=8, ZERO mid-step sync!)
            //        - Tail-Hot Path (Code/Refactor): DFlash2 (7) + Hybrid Lookup-Tail Extension (up to B=16!)
            //    (c) Else fallback: 1-Graph Native Qwen3.8 MTP
            self.suffix_idx.index_upto(self.h_history, hist_len);
            var k: usize = self.suffix_idx.lookup(self.h_history, hist_len, 4, max_k, &draft);
            const used_lookup: bool = (k > 0);
            if (used_lookup) {
                const B: usize = k + 1;
                self.h_tok_in[0] = cur_tok;
                var bi: usize = 0;
                while (bi < k) : (bi += 1) self.h_tok_in[1 + bi] = draft[bi];
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), B * 4, self.stream));
                self.run_verify_batched(B, is_stoch);
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), B * 4, self.stream));
                sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
            } else if (self.dflash2.active) {
                const df_k: usize = @min(max_k, dflash2_mod.num_drafts);
                if (df_k == dflash2_mod.num_drafts and (!df2_tail_hot or max_k <= dflash2_mod.num_drafts)) {
                    // 1-Graph Fused DFlash2 + Verify (B=8): ONE sync reads both drafts & verified outputs!
                    k = dflash2_mod.num_drafts;
                    const B: usize = dflash2_mod.block_size;
                    self.h_tok_in[0] = cur_tok;
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                        @ptrCast(self.d_draft_tokens + (spec_max_batch - 1)),
                        @ptrCast(self.h_tok_in),
                        4,
                        self.stream,
                    ));
                    self.run_dflash2_step_graphed(is_stoch);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_draft_out), @ptrCast(self.dflash2.d_drafts.?), k * 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), B * 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
                    var di: usize = 0;
                    while (di < k) : (di += 1) draft[di] = self.h_draft_out[di];
                } else {
                    self.h_tok_in[0] = cur_tok;
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
                    self.run_dflash2_draft_graphed();
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_draft_out), @ptrCast(self.dflash2.d_drafts.?), df_k * 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
                    var di: usize = 0;
                    while (di < df_k) : (di += 1) draft[di] = self.h_draft_out[di];
                    k = df_k;

                    // HyperQwen Lookup-Augmented Tail Extension: append up to 8 lookup tokens onto DFlash2's 7 drafts (up to B=16)!
                    if (k == dflash2_mod.num_drafts and max_k > k) {
                        const ext_max = @min(max_k - k, 8);
                        const ext_k = self.suffix_idx.lookup_tail(self.h_history, hist_len, draft[0..k], 4, ext_max, draft[k..]);
                        k += ext_k;
                    }

                    const B: usize = k + 1;
                    self.h_tok_in[0] = cur_tok;
                    var bi: usize = 0;
                    while (bi < k) : (bi += 1) self.h_tok_in[1 + bi] = draft[bi];
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), B * 4, self.stream));
                    self.run_verify_batched(B, is_stoch);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), B * 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
                }
            } else {
                k = @min(max_k, cur_k);
                const B: usize = k + 1;
                self.mtp_pos = P - 1;
                self.h_tok_in[0] = cur_tok;
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));

                // Fused 1-Graph MTP Draft (k steps) + Token Assembly + GDN Snapshot + Main Verify (ZERO inter-graph host overhead!)
                self.run_mtp_step_graphed(k, is_stoch);

                // ONE single stream sync reads both draft[0..k] and verified out[0..k+1]!
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_draft_out), @ptrCast(self.d_draft_tokens), k * 4, self.stream));
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), B * 4, self.stream));
                sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));

                var di: usize = 0;
                while (di < k) : (di += 1) draft[di] = self.h_draft_out[di];
            }

            // 2. Exact acceptance check (100% bit-identical to non-speculative at every T >= 0!)
            var accepted: usize = 0;
            while (accepted < k and self.h_tok_out[accepted] == draft[accepted]) : (accepted += 1) {}
            const bonus_tok = self.h_tok_out[accepted];

            res.spec_steps += 1;
            res.spec_drafted += k;
            res.spec_accepted += accepted;

            // Adaptive draft length for MTP (expands up to 6 on high-confidence code, shrinks to 2 on unpredictable text)
            if (!used_lookup) {
                if (accepted == k and cur_k < 6) {
                    cur_k += 1;
                } else if (accepted == 0 and cur_k > 2) {
                    cur_k -= 1;
                } else if (accepted + 1 < cur_k and cur_k > mtp_k_base) {
                    cur_k -= 1;
                }
            }

            // Emit accepted draft tokens + 1 verified bonus token
            var stop = false;
            var last_emitted_ei: usize = 0;
            var ei: usize = 0;
            while (ei <= accepted) : (ei += 1) {
                last_emitted_ei = ei;
                const tok = if (ei < accepted) draft[ei] else bonus_tok;
                if (out_tokens) |ob| {
                    if (res.tokens_generated < ob.len) ob[res.tokens_generated] = tok;
                }
                res.tokens_generated += 1;
                if (hist_len < self.h_history.len) {
                    self.h_history[hist_len] = tok;
                    hist_len += 1;
                }
                if (callback) |cb| {
                    if (!cb(cb_ctx.?, tok)) {
                        stop = true;
                        break;
                    }
                }
                if (tok == eos_id or (eos_id2 >= 0 and tok == eos_id2) or res.tokens_generated >= max_new_tokens) {
                    stop = true;
                    break;
                }
            }

            // 3. Commit exact main-model pos, 2-launch graphed GDN rollback, and graphed DFlash2/MTP KV refresh
            df2_tail_hot = used_lookup or (accepted >= dflash2_mod.num_drafts);
            const n_commit: usize = last_emitted_ei + 1;
            const new_pos: u32 = P + @as(u32, @intCast(n_commit));
            self.cur_pos = new_pos;

            if (n_commit <= k) {
                self.restore_and_replay_gdn(@intCast(n_commit));
            }

            if (self.dflash2.active) {
                // CUDA-Graphed DFlash2 ring KV commit at pos=P (17 launches -> 1 graph launch!), then advance d_pos=new_pos!
                cuda.qwen38_set_pos(self.d_pos, @intCast(P), self.stream);
                self.run_dflash2_commit_graphed(n_commit);
                cuda.qwen38_set_pos(self.d_pos, @intCast(new_pos), self.stream);
            } else {
                cuda.qwen38_set_pos(self.d_pos, @intCast(new_pos), self.stream);
                if (used_lookup) {
                    self.mtp_pos = P - 1;
                    cuda.qwen38_set_pos(self.d_mtp_pos, @intCast(P - 1), self.stream);
                    self.h_tok_in[0] = cur_tok;
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
                    self.run_mtp_forward(self.d_mtp_prev_h.?, null, 1, false);
                }
                const mtp_refresh_n: usize = n_commit - 1;
                if (mtp_refresh_n > 0) {
                    self.mtp_pos = P;
                    cuda.qwen38_set_pos(self.d_mtp_pos, @intCast(P), self.stream);
                    if (used_lookup) {
                        var ri: usize = 0;
                        while (ri < mtp_refresh_n) : (ri += 1) self.h_tok_in[ri] = draft[ri];
                        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), mtp_refresh_n * 4, self.stream));
                    } else {
                        sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.d_tokens), @ptrCast(self.d_draft_tokens), mtp_refresh_n * 4, self.stream));
                    }
                    self.run_mtp_refresh_graphed(mtp_refresh_n);
                }

                // Save true h_main[P + n_commit - 1] -> d_mtp_prev_h[0] and advance cur_tok
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(
                    @ptrCast(self.d_mtp_prev_h.?),
                    @ptrCast(self.d_last_hidden.? + last_emitted_ei * qw.hidden_dim),
                    qw.hidden_dim * 4,
                    self.stream,
                ));
            }
            cur_tok = bonus_tok;
            if (stop) break;
        }

        res.decode_ms = @as(f64, @floatFromInt(sys.monotonic_ns() - td0)) / 1_000_000.0;
        if (save_text_prefix and self.cur_pos <= hist_len and self.cur_pos > 0) {
            self.save_prefix_checkpoint(self.h_history[0..self.cur_pos], true);
        }
    }

    pub fn generate(
        self: *Qwen38Engine,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        eos_id: i32,
        eos_id2: i32,
        callback: ?TokenCallback,
        cb_ctx: ?*anyopaque,
        out_tokens: ?[]i32,
    ) GenerateResult {
        const can_spec = self.use_mtp and self.weights.mtp.has_mtp and self.mtp_k > 0 and max_new_tokens > 2;

        const t0 = sys.monotonic_ns();
        const cached = self.try_restore_prefix(prompt_tokens, can_spec);
        self.prefix_cached_tokens_last = cached;
        if (cached == 0) {
            self.reset();
        }
        const save_pos = find_prefix_save_boundary(prompt_tokens, eos_id);
        const first_tok = self.prefill_and_sample_first_from(prompt_tokens, cached, can_spec, save_pos);
        const t1 = sys.monotonic_ns();

        var res: GenerateResult = .{
            .cached_tokens = cached,
            .prefill_ms = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0,
        };
        // Keep the clean prompt-end checkpoint (saved at last <|im_end|> + 1) intact instead of overwriting
        // with turn-end tokens, guaranteeing multi-turn prefix cache hits even when assistant turns omit <think>!
        self.run_spec_decode_loop(prompt_tokens, first_tok, can_spec, false, max_new_tokens, eos_id, eos_id2, callback, cb_ctx, out_tokens, &res);
        return res;
    }

    pub fn generate_mm(
        self: *Qwen38Engine,
        prompt_tokens: []const i32,
        pos3: []const i32,
        spans: []const vision_mod.VisSpan,
        vis_embeds: []const f32,
        mrope_delta: i32,
        max_new_tokens: u32,
        eos_id: i32,
        eos_id2: i32,
        callback: ?TokenCallback,
        cb_ctx: ?*anyopaque,
        out_tokens: ?[]i32,
    ) GenerateResult {
        self.reset();
        self.prefix_cached_tokens_last = 0;
        const can_spec = self.use_mtp and self.weights.mtp.has_mtp and self.mtp_k > 0 and max_new_tokens > 2;
        const t0 = sys.monotonic_ns();
        const first_tok = self.prefill_and_sample_first_mm(prompt_tokens, pos3, spans, vis_embeds, mrope_delta, can_spec);
        const t1 = sys.monotonic_ns();

        var res: GenerateResult = .{
            .cached_tokens = 0,
            .prefill_ms = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0,
        };
        self.run_spec_decode_loop(prompt_tokens, first_tok, can_spec, false, max_new_tokens, eos_id, eos_id2, callback, cb_ctx, out_tokens, &res);
        return res;
    }

    pub fn collect_last_writes(self: *Qwen38Engine, prompt_tokens: []const i32, host_out: []f32) void {
        const n_floats: usize = 2 * @as(usize, qw.layer_count) * qw.hidden_dim;
        sys.check(host_out.len >= n_floats);
        if (self.d_dump_writes == null) {
            var p: ?*anyopaque = null;
            sys.check_cuda(cuda.le5090_cuda_malloc(&p, n_floats * 4));
            self.d_dump_writes = @ptrCast(@alignCast(p.?));
        }

        self.reset();
        var off: usize = 0;
        while (off < prompt_tokens.len) {
            const rem = prompt_tokens.len - off;
            const chunk: usize = @min(rem, prefill_chunk_max);
            const is_last = (off + chunk == prompt_tokens.len);
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(prompt_tokens.ptr + off), chunk * 4, self.stream));
            self.forward_batch(@intCast(chunk), false, is_last, false, false, false, false, false);
            self.cur_pos += @intCast(chunk);
            off += chunk;
        }
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(host_out.ptr), @ptrCast(self.d_dump_writes.?), n_floats * 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
    }

    pub fn eval_logits_streaming(
        self: *Qwen38Engine,
        tokens: []const i32,
        row_buf: []f32,
        on_chunk: LogitsCallback,
        ctx_ptr: *anyopaque,
    ) bool {
        sys.check(row_buf.len >= qw.vocab_size);
        self.reset();
        self.upload_sample_cfg(true);
        var i: usize = 0;
        while (i < tokens.len) : (i += 1) {
            self.h_tok_in[0] = tokens[i];
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
            self.forward_batch(1, true, false, false, false, false, false, false);
            self.cur_pos += 1;
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(row_buf.ptr), @ptrCast(self.d_logits), @as(usize, qw.vocab_size) * 4, self.stream));
            sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
            if (!on_chunk(ctx_ptr, i, row_buf[0..qw.vocab_size], 1)) return false;
        }
        return true;
    }
};

const AblationSlice = struct {
    r: ?[*]const f32 = null,
    d: ?[*]const f32 = null,
    p: ?[*]const f32 = null,
};

fn ablation_slice(w: *const qw.Qwen38Weights, is_mlp: bool, layer_idx: u32) AblationSlice {
    if (!w.ablation.active) return .{};
    const active = if (is_mlp) w.ablation.mlp_nonzero[layer_idx] else w.ablation.attn_nonzero[layer_idx];
    if (!active) return .{};
    const dirs = if (is_mlp) w.ablation.mlp_dirs.? else w.ablation.attn_dirs.?;
    const det_opt = if (is_mlp) w.ablation.mlp_det else w.ablation.attn_det;
    const params = if (is_mlp) w.ablation.mlp_params.? else w.ablation.attn_params.?;
    return .{
        .r = dirs + @as(usize, layer_idx) * qw.hidden_dim,
        .d = if (det_opt) |dp| dp + @as(usize, layer_idx) * qw.hidden_dim else null,
        .p = params + @as(usize, layer_idx) * 4,
    };
}

inline fn align256(bytes: u64) u64 {
    return (bytes + 255) & ~@as(u64, 255);
}

fn kv_layer_data_bytes(max_seq: u32, fmt: constants.KVFormat) u64 {
    return switch (fmt) {
        .bf16 => @as(u64, max_seq) * qw.num_kv_heads * qw.head_dim * 2,
        .fp8 => @as(u64, max_seq) * qw.num_kv_heads * qw.head_dim,
        .q4 => @as(u64, max_seq) * qw.num_kv_heads * (qw.head_dim / 2),
    };
}

fn kv_layer_scale_bytes(max_seq: u32, fmt: constants.KVFormat) u64 {
    return switch (fmt) {
        .bf16 => 0,
        .fp8 => @as(u64, max_seq) * qw.num_kv_heads * 2,
        .q4 => @as(u64, max_seq) * qw.kv_q4_scales_per_tok * 2,
    };
}

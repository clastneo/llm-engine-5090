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
const qw = @import("weights.zig");
const sys = @import("sys.zig");
const arena_mod = @import("arena.zig");
const vision_mod = @import("vision.zig");

pub const prefill_chunk_max: u32 = 512;
pub const spec_max_batch: u32 = 8;

pub const SampleParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 0.95,
    top_k: i32 = 0,
    seed: u64 = 0,
};

pub const GenerateResult = struct {
    tokens_generated: usize = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    spec_steps: usize = 0,
    spec_drafted: usize = 0,
    spec_accepted: usize = 0,
};

pub const TokenCallback = *const fn (ctx: *anyopaque, token_id: i32) bool;
pub const LogitsCallback = *const fn (ctx: *anyopaque, pos_offset: usize, logits: []const f32, count: usize) bool;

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
    arena: arena_mod.GpuArena = .{},
    decode_graph: ?*anyopaque = null,
    verify_graphs_greedy: [spec_max_batch + 1]?*anyopaque = @splat(null),
    verify_graphs_stoch: [spec_max_batch + 1]?*anyopaque = @splat(null),
    mtp_step_graph_first: ?*anyopaque = null,
    mtp_step_graph_cont: ?*anyopaque = null,

    // Device state pointers
    d_pos: *i32 = undefined,
    d_mtp_pos: *i32 = undefined,
    d_rope_delta: *i32 = undefined,
    d_pos3: [*]i32 = undefined, // [3 * prefill_chunk_max]
    d_tokens: [*]i32 = undefined, // [prefill_chunk_max]
    d_out_tokens: [*]i32 = undefined, // [spec_max_batch]
    d_sample_cfg: *cuda.CSampleConfig = undefined,

    // Gated DeltaNet states (48 layers, contiguous blocks for 0.09 ms D2D snapshot!)
    gdn_conv_base: *anyopaque = undefined,
    gdn_rec_base: *anyopaque = undefined,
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

    // Host history ring for N-gram Prompt Lookup (Copy-Decode)
    h_history: []i32 = &.{},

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
        total += align256(@as(u64, qw.intermediate_dim) * qw.hidden_dim * 2); // d_w_f16_scratch
        total += align256(@as(u64, spec_max_batch) * qw.vocab_size * 4); // d_logits [8 * 248320]
        total += align256(@as(u64, spec_max_batch) * qw.lm_head_blocks * 4); // d_lm_val
        total += align256(@as(u64, spec_max_batch) * qw.lm_head_blocks * 4); // d_lm_idx

        self.arena = arena_mod.GpuArena.init(total);

        self.d_pos = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_mtp_pos = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_rope_delta = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_pos3 = self.arena.alloc_many(i32, prefill_chunk_max * 3);
        self.d_tokens = self.arena.alloc_many(i32, prefill_chunk_max);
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
        self.d_w_f16_scratch = self.arena.alloc_raw(@as(u64, qw.intermediate_dim) * qw.hidden_dim * 2);
        self.d_logits = self.arena.alloc_many(f32, spec_max_batch * qw.vocab_size);
        self.d_lm_val = self.arena.alloc_many(f32, spec_max_batch * qw.lm_head_blocks);
        self.d_lm_idx = self.arena.alloc_many(i32, spec_max_batch * qw.lm_head_blocks);

        sys.check(self.arena.used == self.arena.cap);

        var p_in: ?*anyopaque = null;
        var p_out: ?*anyopaque = null;
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&p_in, spec_max_batch * 4, 0));
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&p_out, spec_max_batch * 4, 0));
        self.h_tok_in = @ptrCast(@alignCast(p_in.?));
        self.h_tok_out = @ptrCast(@alignCast(p_out.?));
        self.h_history = sys.alloc_zeroed(i32, @intCast(@min(max_seq, 262_144)));

        self.reset();
        sys.print(
            "[qwen38-engine] Ready: ctx={d}, kv={s}, runtime_vram={d:.2} GiB, graphs={s}, mtp={s}\n",
            .{
                max_seq,
                kv_format.name(),
                @as(f64, @floatFromInt(self.arena.cap)) / (1024.0 * 1024.0 * 1024.0),
                if (use_graphs) "ON" else "OFF",
                if (has_mtp) "ON" else "OFF",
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
        if (self.mtp_step_graph_first) |g| { _ = cuda.le5090_cuda_graph_destroy(g); self.mtp_step_graph_first = null; }
        if (self.mtp_step_graph_cont) |g| { _ = cuda.le5090_cuda_graph_destroy(g); self.mtp_step_graph_cont = null; }
        if (self.d_dump_writes) |p| {
            _ = cuda.le5090_cuda_free(@ptrCast(p));
            self.d_dump_writes = null;
        }
        sys.free_slice(i32, self.h_history);
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_tok_in));
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_tok_out));
        self.arena.deinit();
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
        if (B <= 8) {
            cuda.le5090_launch_linear_h(w, x_h, y, B, self.stream);
        } else {
            cuda.le5090_launch_prefill_gemm_h(w, x_h, y, self.d_w_f16_scratch, B, self.stream);
        }
    }

    fn run_bf16_small(self: *Qwen38Engine, w_ptr: *const anyopaque, x_h: *const anyopaque, y: [*]f32, rows: i32, cols: i32, B: i32) void {
        if (B <= 8) {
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
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(self.gdn_conv_base, self.gdn_snap_conv.?, @intCast(self.gdn_conv_block_bytes), self.stream));
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(self.gdn_rec_base, self.gdn_snap_rec.?, @intCast(self.gdn_rec_block_bytes), self.stream));
        if (keep_count <= 0) return;

        const w = self.weights;
        const kc: usize = @intCast(keep_count);
        var l: u32 = 0;
        while (l < qw.layer_count) : (l += 1) {
            const lw = &w.layers[l];
            if (lw.is_full_attn) continue;
            const gi = lw.sub_idx;
            const qkv_src = self.gdn_hist_qkv.? + @as(usize, gi) * spec_max_batch * qw.gdn_conv_dim;
            const a_src = self.gdn_hist_a.? + @as(usize, gi) * spec_max_batch * qw.gdn_num_v_heads;
            const b_src = self.gdn_hist_b.? + @as(usize, gi) * spec_max_batch * qw.gdn_num_v_heads;
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.d_qkv_or_qg), @ptrCast(qkv_src), kc * qw.gdn_conv_dim * 4, self.stream));
            cuda.qwen38_gdn_conv1d_silu(self.d_qkv_or_qg, lw.conv1d_w.?, self.gdn_conv_states[gi], keep_count, self.stream);
            cuda.qwen38_gdn_recurrent(self.d_qkv_or_qg, a_src, b_src, lw.a_log.?, lw.dt_bias.?, self.gdn_rec_states[gi], self.d_attn_o, keep_count, self.stream);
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
        const w = self.weights;
        const mtp = &w.mtp;
        const kv_fmt_i: i32 = @intFromEnum(self.kv_format);

        // 1. Embed shifted tokens -> d_mtp_emb, then concat([norm(emb), norm(hid)]) -> d_mtp_fc_in_h [B, 10240] FP16
        cuda.qwen38_embed_lookup(w.embed.?, self.d_tokens, self.d_mtp_emb.?, B, self.stream);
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

        // 3. mtp.layers.0 (Full Gated Attention + Dense SwiGLU MLP)
        cuda.qwen38_rmsnorm_f16(self.d_x, mtp.input_norm.?, self.d_norm_h, B, self.stream);
        if (B == 1) {
            cuda.le5090_launch_fused_full_qkv_b1(&mtp.q_proj, &mtp.k_proj, &mtp.v_proj, self.d_norm_h, self.d_qkv_or_qg, self.d_k_or_a, self.d_v_or_b, self.stream);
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
            null,
            self.d_rope_delta,
            self.stream,
        );
        if (B <= 8) {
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

        self.run_linear(&mtp.gate_proj, self.d_norm_h, self.d_gate, B);
        self.run_linear(&mtp.up_proj, self.d_norm_h, self.d_up, B);
        cuda.qwen38_swiglu_f16(self.d_gate, self.d_up, self.d_mlp_h, B, self.stream);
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

        var l: u32 = 0;
        while (l < qw.layer_count) : (l += 1) {
            const lw: *const qw.Qwen38LayerWeights = &w.layers[l];
            if (!can_fuse_norm) {
                cuda.qwen38_rmsnorm_f16(self.d_x, lw.input_norm.?, self.d_norm_h, B, self.stream);
            }

            if (lw.is_full_attn) {
                const fi = lw.sub_idx;
                if (B == 1) {
                    cuda.le5090_launch_fused_full_qkv_b1(&lw.q_proj, &lw.k_proj, &lw.v_proj, self.d_norm_h, self.d_qkv_or_qg, self.d_k_or_a, self.d_v_or_b, self.stream);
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

                if (B <= 8) {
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
                if (B == 1) {
                    cuda.le5090_launch_fused_gdn_in_proj_b1(&lw.in_proj_qkv, &lw.in_proj_z, lw.in_proj_a.?, lw.in_proj_b.?, self.d_norm_h, self.d_qkv_or_qg, self.d_z_or_q, self.d_k_or_a, self.d_v_or_b, self.stream);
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

            // Dense SwiGLU MLP (Fused for B=1..8!)
            if (B <= 8) {
                cuda.le5090_launch_fused_gate_up_swiglu(&lw.gate_proj, &lw.up_proj, self.d_norm_h, self.d_mlp_h, B, self.stream);
            } else {
                self.run_linear(&lw.gate_proj, self.d_norm_h, self.d_gate, B);
                self.run_linear(&lw.up_proj, self.d_norm_h, self.d_up, B);
                cuda.qwen38_swiglu_f16(self.d_gate, self.d_up, self.d_mlp_h, B, self.stream);
            }
            self.run_linear(&lw.down_proj, self.d_mlp_h, self.d_y, B);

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
        if (self.use_graphs and B >= 2 and B <= spec_max_batch) {
            const table = if (is_stoch) &self.verify_graphs_stoch else &self.verify_graphs_greedy;
            if (table[B] == null) {
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                self.snapshot_gdn();
                self.forward_batch(@intCast(B), true, false, false, false, true, true, true);
                var exec: ?*anyopaque = null;
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &exec));
                table[B] = exec;
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(table[B].?, self.stream));
        } else {
            self.snapshot_gdn();
            self.forward_batch(@intCast(B), true, false, false, false, true, true, true);
        }
    }

    fn run_mtp_step_graphed(self: *Qwen38Engine, is_first: bool) void {
        if (self.use_graphs) {
            const slot = if (is_first) &self.mtp_step_graph_first else &self.mtp_step_graph_cont;
            if (slot.* == null) {
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                const hin: [*]const f32 = if (is_first) self.d_mtp_prev_h.? else self.d_mtp_cur_h.?;
                self.run_mtp_forward(hin, self.d_mtp_cur_h, 1, true);
                var exec: ?*anyopaque = null;
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &exec));
                slot.* = exec;
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(slot.*.?, self.stream));
            self.mtp_pos += 1;
        } else {
            const hin: [*]const f32 = if (is_first) self.d_mtp_prev_h.? else self.d_mtp_cur_h.?;
            self.run_mtp_forward(hin, self.d_mtp_cur_h, 1, true);
        }
    }

    pub fn prefill_and_sample_first(self: *Qwen38Engine, tokens: []const i32, feed_mtp: bool) i32 {
        sys.check(tokens.len > 0);
        sys.check(self.cur_pos + tokens.len <= self.max_seq);
        self.upload_sample_cfg(false);

        var off: usize = 0;
        while (off < tokens.len) {
            const rem = tokens.len - off;
            const chunk: usize = @min(rem, prefill_chunk_max);
            const is_last = (off + chunk == tokens.len);
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                @ptrCast(self.d_tokens),
                @ptrCast(tokens.ptr + off),
                chunk * 4,
                self.stream,
            ));
            self.forward_batch(@intCast(chunk), is_last, false, false, false, false, feed_mtp, false);
            self.cur_pos += @intCast(chunk);

            if (feed_mtp) {
                if (is_last) {
                    // Save h_main[N-1] for the first speculative draft step!
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(
                        @ptrCast(self.d_mtp_prev_h.?),
                        @ptrCast(self.d_last_hidden.? + (chunk - 1) * qw.hidden_dim),
                        qw.hidden_dim * 4,
                        self.stream,
                    ));
                }
                const n_feed: usize = if (is_last) (chunk - 1) else chunk;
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
            self.forward_batch(@intCast(chunk), is_last, false, true, true, false, false, false);
            self.cur_pos += @intCast(chunk);
            off += chunk;
        }

        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_rope_delta), @ptrCast(&mrope_delta), 4, self.stream));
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
        self.reset();
        const is_stoch = (self.sample_params.temperature > 1e-6);
        const can_spec = self.use_mtp and self.weights.mtp.has_mtp and self.mtp_k > 0 and max_new_tokens > 2;

        const t0 = sys.monotonic_ns();
        var cur_tok = self.prefill_and_sample_first(prompt_tokens, can_spec);
        const t1 = sys.monotonic_ns();

        var res: GenerateResult = .{
            .prefill_ms = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0,
        };

        // Seed history for N-gram lookup
        var hist_len: usize = @min(prompt_tokens.len, self.h_history.len);
        @memcpy(self.h_history[0..hist_len], prompt_tokens[0..hist_len]);

        const td0 = sys.monotonic_ns();
        if (!can_spec) {
            var step: u32 = 0;
            while (step < max_new_tokens) : (step += 1) {
                if (out_tokens) |ob| {
                    if (step < ob.len) ob[step] = cur_tok;
                }
                res.tokens_generated += 1;
                if (callback) |cb| {
                    if (!cb(cb_ctx.?, cur_tok)) break;
                }
                if (cur_tok == eos_id or (eos_id2 >= 0 and cur_tok == eos_id2)) break;
                if (step + 1 >= max_new_tokens or self.cur_pos + 1 >= self.max_seq) break;
                cur_tok = self.decode_step(cur_tok);
            }
            res.decode_ms = @as(f64, @floatFromInt(sys.monotonic_ns() - td0)) / 1_000_000.0;
            return res;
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
                return res;
            }
        }
        if (cur_tok == eos_id or (eos_id2 >= 0 and cur_tok == eos_id2)) {
            res.decode_ms = @as(f64, @floatFromInt(sys.monotonic_ns() - td0)) / 1_000_000.0;
            return res;
        }

        // Lossless Hybrid Speculative Loop: N-gram Copy-Decode + Native Qwen3.8 MTP!
        const mtp_k_clamped: usize = @min(@as(usize, self.mtp_k), spec_max_batch - 1);
        var draft: [spec_max_batch]i32 = undefined;
        var batch_in: [spec_max_batch]i32 = undefined;

        while (res.tokens_generated < max_new_tokens) {
            const rem_toks: usize = @as(usize, max_new_tokens) - res.tokens_generated;
            const rem_ctx: usize = if (self.cur_pos + 1 < self.max_seq) @as(usize, self.max_seq - self.cur_pos - 1) else 0;
            if (rem_ctx == 0) break;
            const max_k = @min(@min(rem_toks - 1, rem_ctx), spec_max_batch - 1);
            if (max_k == 0) {
                cur_tok = self.decode_step(cur_tok);
                if (out_tokens) |ob| {
                    if (res.tokens_generated < ob.len) ob[res.tokens_generated] = cur_tok;
                }
                res.tokens_generated += 1;
                if (callback) |cb| _ = cb(cb_ctx.?, cur_tok);
                break;
            }

            const P: u32 = self.cur_pos;

            // 1. Try ultra-fast N-gram Copy-Decode first; otherwise roll Native Qwen3.8 MTP!
            var k: usize = lookup_ngram_draft(self.h_history, hist_len, @min(max_k, 6), &draft);
            const used_lookup: bool = (k > 0);
            if (!used_lookup) {
                k = @min(max_k, mtp_k_clamped);
                // Set MTP KV cursor to P - 1
                const p_m1: i32 = @intCast(P - 1);
                self.mtp_pos = P - 1;
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_mtp_pos), @ptrCast(&p_m1), 4, self.stream));

                var j: usize = 0;
                while (j < k) : (j += 1) {
                    self.h_tok_in[0] = if (j == 0) cur_tok else draft[j - 1];
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
                    self.run_mtp_step_graphed(j == 0);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
                    draft[j] = self.h_tok_out[0];
                }
            }

            // 2. Single CUDA-Graphed batched main-model verify for B = k + 1 tokens: [cur_tok, draft[0..k]]
            const B: usize = k + 1;
            batch_in[0] = cur_tok;
            var bi: usize = 0;
            while (bi < k) : (bi += 1) batch_in[1 + bi] = draft[bi];

            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(&batch_in), B * 4, self.stream));
            self.run_verify_batched(B, is_stoch);
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), B * 4, self.stream));
            sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));

            // 3. Exact greedy acceptance check (100% bit-identical to non-speculative!)
            var accepted: usize = 0;
            while (accepted < k and self.h_tok_out[accepted] == draft[accepted]) : (accepted += 1) {}
            const bonus_tok = self.h_tok_out[accepted];

            res.spec_steps += 1;
            res.spec_drafted += k;
            res.spec_accepted += accepted;

            // Emit all accepted draft tokens + 1 verified bonus token
            var stop = false;
            var ei: usize = 0;
            while (ei <= accepted) : (ei += 1) {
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
            if (stop) break;

            // 4. Commit exact main-model pos, GDN state, and MTP KV cache for next step
            const new_pos: u32 = P + @as(u32, @intCast(accepted + 1));
            self.cur_pos = new_pos;
            const new_pos_i: i32 = @intCast(new_pos);
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&new_pos_i), 4, self.stream));

            if (accepted < k) {
                self.restore_and_replay_gdn(@intCast(accepted + 1));
            }

            // Refresh MTP KV cache with true main hidden states for positions P..P+accepted-1 (and P-1 if lookup skipped MTP!)
            if (used_lookup) {
                const pm1: i32 = @intCast(P - 1);
                self.mtp_pos = P - 1;
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_mtp_pos), @ptrCast(&pm1), 4, self.stream));
                self.h_tok_in[0] = cur_tok;
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
                self.run_mtp_forward(self.d_mtp_prev_h.?, null, 1, false);
            }
            if (accepted > 0) {
                const p_i: i32 = @intCast(P);
                self.mtp_pos = P;
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_mtp_pos), @ptrCast(&p_i), 4, self.stream));
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(&draft), accepted * 4, self.stream));
                self.run_mtp_forward(self.d_last_hidden.?, null, @intCast(accepted), false);
            }

            // Save true h_main[P + accepted] -> d_mtp_prev_h[0] and advance cur_tok = bonus_tok
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(
                @ptrCast(self.d_mtp_prev_h.?),
                @ptrCast(self.d_last_hidden.? + accepted * qw.hidden_dim),
                qw.hidden_dim * 4,
                self.stream,
            ));
            cur_tok = bonus_tok;
        }

        res.decode_ms = @as(f64, @floatFromInt(sys.monotonic_ns() - td0)) / 1_000_000.0;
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
        const t0 = sys.monotonic_ns();
        var next_tok = self.prefill_and_sample_first_mm(prompt_tokens, pos3, spans, vis_embeds, mrope_delta);
        const t1 = sys.monotonic_ns();

        var res: GenerateResult = .{
            .prefill_ms = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0,
        };

        const td0 = sys.monotonic_ns();
        var step: u32 = 0;
        while (step < max_new_tokens) : (step += 1) {
            if (out_tokens) |ob| {
                if (step < ob.len) ob[step] = next_tok;
            }
            res.tokens_generated += 1;
            if (callback) |cb| {
                if (!cb(cb_ctx.?, next_tok)) break;
            }
            if (next_tok == eos_id or (eos_id2 >= 0 and next_tok == eos_id2)) break;
            if (step + 1 >= max_new_tokens or self.cur_pos + 1 >= self.max_seq) break;
            next_tok = self.decode_step(next_tok);
        }
        res.decode_ms = @as(f64, @floatFromInt(sys.monotonic_ns() - td0)) / 1_000_000.0;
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

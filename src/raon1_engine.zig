// Clean-room High-Speed Inference Engine for KRAFTON/Raon-1-mini (Raon1MiniForCausalLM).
// Features:
// - Single contiguous GpuArena for 18L RDA conv/recurrent state + 7L Absorbed MLA latent KV cache + workspace
// - CUDA Graphs for B=1 decode and B=2..8 SuffixDecoding speculative verify with exact GPU RDA rollback
// - Multi-turn Prefix Caching (saves/restores MLA latent KV + 18L RDA states on host RAM)
// - Built-in reasoning_effort steering (none/low/medium/high/xhigh/max) + GPU presence_penalty
// - Runtime-Gated Fisher-LDA Ablation + `dump_writes` calibration hook

const std = @import("std");
const arena_mod = @import("arena.zig");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const dflash2_mod = @import("dflash2.zig");
const qe = @import("engine.zig");
const rw = @import("raon1_weights.zig");
const sys = @import("sys.zig");

const prefill_chunk_max: u32 = 512;
const mla_split_batch: u32 = 16;
pub const spec_max_batch: u32 = 8;
const prefix_checkpoints_max: usize = 8;
const prefix_cache_max_bytes: usize = 2 * 1024 * 1024 * 1024; // 2 GiB cap

const Raon1PrefixCheckpoint = struct {
    valid: bool = false,
    tokens: []i32 = &.{},
    len: usize = 0,
    last_used_seq: u64 = 0,
    host_bytes: usize = 0,
    rda_conv: []u8 = &.{},
    rda_rec: []u8 = &.{},
    mla_kv: [rw.num_mla_layers][]u8 = @splat(&.{}),
    mla_ks: [rw.num_mla_layers][]u8 = @splat(&.{}),
    df2_kv: []u8 = &.{},

    fn deinit(self: *Raon1PrefixCheckpoint) void {
        if (self.tokens.len > 0) sys.free_slice(i32, self.tokens);
        if (self.rda_conv.len > 0) sys.free_slice(u8, self.rda_conv);
        if (self.rda_rec.len > 0) sys.free_slice(u8, self.rda_rec);
        for (&self.mla_kv) |*s| if (s.*.len > 0) sys.free_slice(u8, s.*);
        for (&self.mla_ks) |*s| if (s.*.len > 0) sys.free_slice(u8, s.*);
        if (self.df2_kv.len > 0) sys.free_slice(u8, self.df2_kv);
        self.* = .{};
    }
};

pub const Raon1Engine = struct {
    weights: *const rw.Raon1Weights = undefined,
    max_seq: u32 = 65536,
    kv_format: constants.KVFormat = .bf16, // .bf16 (0) or .fp8 (1)
    use_graphs: bool = true,
    use_mtp: bool = true, // SuffixDecoding / Prompt-Lookup speculative decode
    sample_params: qe.SampleParams = .{},
    presence_penalty: f32 = 0.0,
    steer_alpha: f32 = 0.05, // default "high"

    arena: arena_mod.GpuArena = .{},
    stream: ?*anyopaque = null,
    cur_pos: u32 = 0,

    // Persistent states
    rda_conv_base: [*]f32 = undefined,
    rda_conv_stride_f32: usize = 0,
    rda_rec_base: [*]f32 = undefined,
    rda_rec_stride_f32: usize = 0,
    rda_conv_snap: [*]f32 = undefined,
    rda_rec_snap: [*]f32 = undefined,

    // Speculative RDA rollback histories + pointer tables
    d_hist_qkv: [*]f32 = undefined,
    d_hist_decay: [*]f32 = undefined,
    d_hist_beta: [*]f32 = undefined,
    d_hist_delta: [*]f32 = undefined,
    d_qw_ptrs: *anyopaque = undefined,
    d_kw_ptrs: *anyopaque = undefined,
    d_vw_ptrs: *anyopaque = undefined,
    d_alog_ptrs: *anyopaque = undefined,
    d_dt_ptrs: *anyopaque = undefined,

    // 7L Absorbed MLA latent KV caches
    mla_kv: [rw.num_mla_layers]*anyopaque = undefined,
    mla_ks: [rw.num_mla_layers]?[*]f32 = @splat(null),

    // Activation scratch buffers
    d_tokens: [*]i32 = undefined,
    d_out_tokens: [*]i32 = undefined,
    d_pos: *i32 = undefined,
    d_sample_cfg: *cuda.CSampleConfig = undefined,
    d_dyn_cfg: [*]f32 = undefined, // [2]: [0]=steer_alpha, [1]=presence_penalty (CUDA-graph dynamic!)
    d_seen_mask: [*]u8 = undefined,

    d_stream: [*]f32 = undefined, // [chunk, 10240]
    d_mhc_z_inv: [*]f32 = undefined, // [chunk, 18]
    d_mhc_hpost: [*]f32 = undefined, // [chunk, 4]
    d_mhc_hres: [*]f32 = undefined, // [chunk, 16]
    d_branch_in_h: *anyopaque = undefined, // [chunk, 2560] FP16
    d_branch_out: [*]f32 = undefined, // [chunk, 2560] F32

    d_q: [*]f32 = undefined, // [chunk, 7680] (covers RDA 5120 & MLA q_b 7680!)
    d_k: [*]f32 = undefined, // [chunk, 5120]
    d_v: [*]f32 = undefined, // [chunk, 5120]
    d_g: [*]f32 = undefined, // [chunk, 5120]
    d_fa_h: *anyopaque = undefined, // [chunk, 576] FP16 (covers RDA f_a 128 & MLA q_a 576!)
    d_decay: [*]f32 = undefined, // [chunk, 5120]
    d_beta: [*]f32 = undefined, // [chunk, 40]
    d_delta: [*]f32 = undefined, // [chunk, 40]
    d_attn_o: [*]f32 = undefined, // [chunk, 5120]
    d_attn_o_h: *anyopaque = undefined, // [chunk, 5120] FP16

    d_q_abs: [*]f32 = undefined, // [chunk, 40 * 512]
    d_mla_split: [*]f32 = undefined, // [chunk, 40 * 32 * 516]
    d_o_lat: [*]f32 = undefined, // [chunk, 40 * 512]

    d_dense_g: [*]f32 = undefined, // [chunk, 12032]
    d_dense_u: [*]f32 = undefined, // [chunk, 12032]
    d_dense_act_h: *anyopaque = undefined, // [chunk, 12032] FP16
    d_shared_out: [*]f32 = undefined, // [chunk, 2560]
    d_router_logits: [*]f32 = undefined, // [chunk, 128]
    d_topk_ids: [*]i32 = undefined, // [chunk, 6]
    d_topk_weights: [*]f32 = undefined, // [chunk, 6]
    d_exp_offsets: [*]i32 = undefined, // [258]
    d_sorted_pairs: [*]i32 = undefined, // [chunk * 6]
    d_inter_h: *anyopaque = undefined, // [chunk * 6, 1088] FP16

    d_bf16_scratch: *anyopaque = undefined, // [chunk, 12032] BF16
    d_w_bf16_scratch: *anyopaque = undefined, // [12032, 2560] BF16 (max dense weight for cuBLAS prefill)

    d_logits: [*]f32 = undefined, // [spec_max_batch, 259840]
    d_lm_val: [*]f32 = undefined, // [spec_max_batch, 1024]
    d_lm_idx: [*]i32 = undefined, // [spec_max_batch, 1024]
    d_dump_buf: ?[*]f32 = null, // optional [2, 25, 2560] for dump-writes

    // CUDA Graphs + Optional DFlash2 5-Layer Block-Diffusion Drafter
    decode_graph_greedy: ?*anyopaque = null,
    decode_graph_stoch: ?*anyopaque = null,
    verify_graphs_greedy: [spec_max_batch + 1]?*anyopaque = @splat(null),
    verify_graphs_stoch: [spec_max_batch + 1]?*anyopaque = @splat(null),
    dflash2: dflash2_mod.DFlash2Runtime = .{},
    dflash2_draft_graph: ?*anyopaque = null,
    dflash2_fused_greedy: ?*anyopaque = null,
    dflash2_fused_stoch: ?*anyopaque = null,
    dflash2_commit_graphs: [spec_max_batch + 1]?*anyopaque = @splat(null),

    // Host pinned buffers + SuffixDecoding index + Prefix cache
    h_tok_in: [*]i32 = undefined,
    h_tok_out: [*]i32 = undefined,
    h_history: []i32 = &.{},
    lookup_idx: qe.QwenSuffixIndex = .{},

    prefix_cache_enabled: bool = true,
    checkpoints: [prefix_checkpoints_max]Raon1PrefixCheckpoint = @splat(.{}),
    gpu_kv_resident_slot: ?usize = null,
    prefix_seq: u64 = 0,
    prefix_cache_hits: u64 = 0,
    prefix_cache_misses: u64 = 0,
    prefix_cached_tokens_last: usize = 0,

    pub fn set_reasoning_effort(self: *Raon1Engine, effort: []const u8) void {
        self.steer_alpha = rw.effort_to_alpha(effort);
    }

    pub fn clear_prefix_cache(self: *Raon1Engine) void {
        self.gpu_kv_resident_slot = null;
        for (&self.checkpoints) |*cp| cp.deinit();
    }

    pub fn prefix_cache_slots_used(self: *const Raon1Engine) usize {
        var n: usize = 0;
        for (&self.checkpoints) |*cp| if (cp.valid) { n += 1; };
        return n;
    }

    pub fn prefix_cache_host_bytes(self: *const Raon1Engine) usize {
        var tot: usize = 0;
        for (&self.checkpoints) |*cp| if (cp.valid) { tot += cp.host_bytes; };
        return tot;
    }

    pub fn init(self: *Raon1Engine, w: *const rw.Raon1Weights, max_seq_in: u32, use_graphs: bool, kv_fmt_in: constants.KVFormat) void {
        self.* = .{};
        self.weights = w;
        self.max_seq = @max(256, @min(max_seq_in, 262144));
        self.kv_format = if (kv_fmt_in == .bf16) .bf16 else .fp8;
        self.use_graphs = use_graphs;

        sys.check_cuda(cuda.le5090_cuda_stream_create(&self.stream));

        const chunk: usize = prefill_chunk_max;
        const mla_kv_b: usize = if (self.kv_format == .bf16)
            @as(usize, self.max_seq) * rw.mla_lat_stride * 2
        else
            @as(usize, self.max_seq) * rw.mla_lat_stride;
        const mla_ks_b: usize = if (self.kv_format == .fp8) @as(usize, self.max_seq) * 4 else 0;

        self.rda_conv_stride_f32 = 3 * @as(usize, rw.proj_dim) * 3; // 46080 floats
        self.rda_rec_stride_f32 = @as(usize, rw.num_heads) * rw.head_dim * rw.head_dim; // 655360 floats
        const rda_conv_bytes = @as(usize, rw.num_rda_layers) * self.rda_conv_stride_f32 * 4;
        const rda_rec_bytes = @as(usize, rw.num_rda_layers) * self.rda_rec_stride_f32 * 4;

        // Calculate exact runtime VRAM arena size
        var tot: u64 = 0;
        tot += 2 * align256(rda_conv_bytes);
        tot += 2 * align256(rda_rec_bytes);
        tot += align256(@as(u64, rw.num_rda_layers) * 3 * spec_max_batch * rw.proj_dim * 4); // hist_qkv
        tot += align256(@as(u64, rw.num_rda_layers) * spec_max_batch * rw.proj_dim * 4); // hist_decay
        tot += 2 * align256(@as(u64, rw.num_rda_layers) * spec_max_batch * rw.num_heads * 4); // hist_beta, hist_delta
        tot += 5 * align256(@as(u64, rw.num_rda_layers) * @sizeOf(usize));
        tot += @as(u64, rw.num_mla_layers) * (align256(mla_kv_b) + (if (mla_ks_b > 0) align256(mla_ks_b) else 0));

        tot += align256(chunk * 4) * 2 + align256(4) + align256(@sizeOf(cuda.CSampleConfig)) + align256(8) + align256(rw.vocab_size);
        tot += align256(chunk * rw.stream_dim * 4); // stream
        tot += align256(chunk * 18 * 8 * 4) + align256(chunk * 4 * 4) + align256(chunk * 16 * 4);
        tot += align256(chunk * rw.hidden_dim * 2) + align256(chunk * rw.hidden_dim * 4);
        tot += align256(chunk * rw.num_heads * rw.q_head_dim * 4); // d_q (7680)
        tot += 3 * align256(chunk * rw.proj_dim * 4); // d_k, d_v, d_g
        tot += align256(chunk * rw.q_lora_rank * 2); // d_fa_h
        tot += align256(chunk * rw.proj_dim * 4) + 2 * align256(chunk * rw.num_heads * 4);
        tot += align256(chunk * rw.proj_dim * 4) + align256(chunk * rw.proj_dim * 2);
        tot += 2 * align256(chunk * rw.num_heads * rw.kv_lora_rank * 4); // q_abs, o_lat
        tot += align256(@as(u64, mla_split_batch) * rw.num_heads * rw.mla_split_k * (rw.kv_lora_rank + 4) * 4); // mla_split
        tot += 2 * align256(chunk * rw.dense_inter * 4) + align256(chunk * rw.dense_inter * 2);
        tot += align256(chunk * rw.hidden_dim * 4); // shared_out
        tot += align256(chunk * rw.num_experts * 4) + 2 * align256(chunk * rw.top_k * 4);
        tot += align256(258 * 4) + align256(chunk * rw.top_k * 4) + align256(chunk * rw.top_k * rw.moe_inter * 2);
        const w_scratch_bytes: u64 = @max(
            @as(u64, rw.dense_inter) * rw.hidden_dim,
            @as(u64, dflash2_mod.raon1_spec.hidden_size) * dflash2_mod.raon1_spec.fc_in_dim(),
        ) * 2;
        tot += align256(chunk * rw.dense_inter * 2) + align256(w_scratch_bytes);
        tot += align256(@as(u64, spec_max_batch) * rw.vocab_size * 4);
        tot += 2 * align256(@as(u64, spec_max_batch) * rw.lm_head_blocks * 4);
        tot += align256(2 * @as(u64, rw.num_layers) * rw.hidden_dim * 4); // dump_buf
        tot += 8192;

        self.arena = arena_mod.GpuArena.init(tot);

        self.rda_conv_base = @ptrCast(@alignCast(self.arena.alloc_raw(rda_conv_bytes)));
        self.rda_conv_snap = @ptrCast(@alignCast(self.arena.alloc_raw(rda_conv_bytes)));
        self.rda_rec_base = @ptrCast(@alignCast(self.arena.alloc_raw(rda_rec_bytes)));
        self.rda_rec_snap = @ptrCast(@alignCast(self.arena.alloc_raw(rda_rec_bytes)));
        self.d_hist_qkv = @ptrCast(@alignCast(self.arena.alloc_raw(@as(usize, rw.num_rda_layers) * 3 * spec_max_batch * rw.proj_dim * 4)));
        self.d_hist_decay = @ptrCast(@alignCast(self.arena.alloc_raw(@as(usize, rw.num_rda_layers) * spec_max_batch * rw.proj_dim * 4)));
        self.d_hist_beta = @ptrCast(@alignCast(self.arena.alloc_raw(@as(usize, rw.num_rda_layers) * spec_max_batch * rw.num_heads * 4)));
        self.d_hist_delta = @ptrCast(@alignCast(self.arena.alloc_raw(@as(usize, rw.num_rda_layers) * spec_max_batch * rw.num_heads * 4)));

        // Upload 18-layer RDA pointer tables for GPU rollback
        var h_qw: [rw.num_rda_layers]?[*]f32 = undefined;
        var h_kw: [rw.num_rda_layers]?[*]f32 = undefined;
        var h_vw: [rw.num_rda_layers]?[*]f32 = undefined;
        var h_al: [rw.num_rda_layers]?[*]f32 = undefined;
        var h_dt: [rw.num_rda_layers]?[*]f32 = undefined;
        for (&w.layers) |*lw| {
            if (!lw.is_mla) {
                h_qw[lw.rda_idx] = lw.q_conv_w;
                h_kw[lw.rda_idx] = lw.k_conv_w;
                h_vw[lw.rda_idx] = lw.v_conv_w;
                h_al[lw.rda_idx] = lw.a_log;
                h_dt[lw.rda_idx] = lw.dt_bias;
            }
        }
        const pt_bytes = rw.num_rda_layers * @sizeOf(usize);
        self.d_qw_ptrs = self.arena.alloc_raw(pt_bytes);
        self.d_kw_ptrs = self.arena.alloc_raw(pt_bytes);
        self.d_vw_ptrs = self.arena.alloc_raw(pt_bytes);
        self.d_alog_ptrs = self.arena.alloc_raw(pt_bytes);
        self.d_dt_ptrs = self.arena.alloc_raw(pt_bytes);
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(self.d_qw_ptrs, @ptrCast(&h_qw), pt_bytes));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(self.d_kw_ptrs, @ptrCast(&h_kw), pt_bytes));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(self.d_vw_ptrs, @ptrCast(&h_vw), pt_bytes));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(self.d_alog_ptrs, @ptrCast(&h_al), pt_bytes));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(self.d_dt_ptrs, @ptrCast(&h_dt), pt_bytes));

        var mi: usize = 0;
        while (mi < rw.num_mla_layers) : (mi += 1) {
            self.mla_kv[mi] = self.arena.alloc_raw(mla_kv_b);
            if (mla_ks_b > 0) self.mla_ks[mi] = @ptrCast(@alignCast(self.arena.alloc_raw(mla_ks_b)));
        }

        self.d_tokens = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * 4)));
        self.d_out_tokens = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * 4)));
        self.d_pos = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_sample_cfg = @ptrCast(@alignCast(self.arena.alloc_raw(@sizeOf(cuda.CSampleConfig))));
        self.d_dyn_cfg = @ptrCast(@alignCast(self.arena.alloc_raw(8)));
        self.d_seen_mask = @ptrCast(self.arena.alloc_raw(rw.vocab_size));

        self.d_stream = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.stream_dim * 4)));
        self.d_mhc_z_inv = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * 18 * 8 * 4)));
        self.d_mhc_hpost = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * 4 * 4)));
        self.d_mhc_hres = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * 16 * 4)));
        self.d_branch_in_h = self.arena.alloc_raw(chunk * rw.hidden_dim * 2);
        self.d_branch_out = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.hidden_dim * 4)));

        self.d_q = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.num_heads * rw.q_head_dim * 4)));
        self.d_k = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.proj_dim * 4)));
        self.d_v = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.proj_dim * 4)));
        self.d_g = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.proj_dim * 4)));
        self.d_fa_h = self.arena.alloc_raw(chunk * rw.q_lora_rank * 2);
        self.d_decay = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.proj_dim * 4)));
        self.d_beta = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.num_heads * 4)));
        self.d_delta = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.num_heads * 4)));
        self.d_attn_o = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.proj_dim * 4)));
        self.d_attn_o_h = self.arena.alloc_raw(chunk * rw.proj_dim * 2);

        self.d_q_abs = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.num_heads * rw.kv_lora_rank * 4)));
        self.d_o_lat = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.num_heads * rw.kv_lora_rank * 4)));
        self.d_mla_split = @ptrCast(@alignCast(self.arena.alloc_raw(@as(usize, mla_split_batch) * rw.num_heads * rw.mla_split_k * (rw.kv_lora_rank + 4) * 4)));

        self.d_dense_g = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.dense_inter * 4)));
        self.d_dense_u = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.dense_inter * 4)));
        self.d_dense_act_h = self.arena.alloc_raw(chunk * rw.dense_inter * 2);
        self.d_shared_out = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.hidden_dim * 4)));
        self.d_router_logits = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.num_experts * 4)));
        self.d_topk_ids = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.top_k * 4)));
        self.d_topk_weights = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.top_k * 4)));
        self.d_exp_offsets = @ptrCast(@alignCast(self.arena.alloc_raw(258 * 4)));
        self.d_sorted_pairs = @ptrCast(@alignCast(self.arena.alloc_raw(chunk * rw.top_k * 4)));
        self.d_inter_h = self.arena.alloc_raw(chunk * rw.top_k * rw.moe_inter * 2);

        self.d_bf16_scratch = self.arena.alloc_raw(chunk * rw.dense_inter * 2);
        self.d_w_bf16_scratch = self.arena.alloc_raw(@intCast(w_scratch_bytes));

        self.d_logits = @ptrCast(@alignCast(self.arena.alloc_raw(@as(usize, spec_max_batch) * rw.vocab_size * 4)));
        self.d_lm_val = @ptrCast(@alignCast(self.arena.alloc_raw(@as(usize, spec_max_batch) * rw.lm_head_blocks * 4)));
        self.d_lm_idx = @ptrCast(@alignCast(self.arena.alloc_raw(@as(usize, spec_max_batch) * rw.lm_head_blocks * 4)));
        self.d_dump_buf = @ptrCast(@alignCast(self.arena.alloc_raw(2 * @as(usize, rw.num_layers) * rw.hidden_dim * 4)));

        var hp_in: ?*anyopaque = null;
        var hp_out: ?*anyopaque = null;
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&hp_in, 64, 0));
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&hp_out, 64, 0));
        self.h_tok_in = @ptrCast(@alignCast(hp_in.?));
        self.h_tok_out = @ptrCast(@alignCast(hp_out.?));
        self.h_history = sys.alloc_zeroed(i32, self.max_seq);
        self.lookup_idx = qe.QwenSuffixIndex.init(self.max_seq);

        // Auto-load 5L DFlash2 on 4-bit NVFP4 (unless LLM5090_NO_RAON_DFLASH2=1); opt-in on 8-bit MXFP8 via LLM5090_RAON_DFLASH2=1.
        if ((w.is_nvfp4 and std.c.getenv("LLM5090_NO_RAON_DFLASH2") == null) or std.c.getenv("LLM5090_RAON_DFLASH2") != null) {
            _ = self.dflash2.load("/opt/models/raon-1-mini-dflash2", dflash2_mod.raon1_spec);
            if (self.dflash2.active) self.dflash2.cache_mask_embed(w.embed.?, self.stream); // M4-B: GPU-resident mask row (zero PCIe per draft step)
        }

        self.reset();
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        sys.print("[raon1-engine] Init OK (max_seq={d}, kv={s}, runtime_vram={d:.2} GiB, graphs={s}, dflash2={s})\n", .{
            self.max_seq,
            if (self.kv_format == .bf16) "bf16" else "fp8",
            @as(f64, @floatFromInt(self.arena.used)) / (1024.0 * 1024.0 * 1024.0),
            if (self.use_graphs) "ON" else "OFF",
            if (self.dflash2.active) "ON" else "OFF",
        });
    }

    pub fn deinit(self: *Raon1Engine) void {
        _ = cuda.le5090_cuda_device_sync();
        self.clear_prefix_cache();
        if (self.decode_graph_greedy) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        if (self.decode_graph_stoch) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        for (&self.verify_graphs_greedy) |*vg| if (vg.*) |g| { _ = cuda.le5090_cuda_graph_destroy(g); };
        for (&self.verify_graphs_stoch) |*vg| if (vg.*) |g| { _ = cuda.le5090_cuda_graph_destroy(g); };
        if (self.dflash2_draft_graph) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        if (self.dflash2_fused_greedy) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        if (self.dflash2_fused_stoch) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        for (&self.dflash2_commit_graphs) |*cg| if (cg.*) |g| { _ = cuda.le5090_cuda_graph_destroy(g); };
        self.dflash2.deinit();
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_tok_in));
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_tok_out));
        if (self.h_history.len > 0) sys.free_slice(i32, self.h_history);
        self.lookup_idx.deinit();
        self.arena.deinit();
        if (self.stream) |s| _ = cuda.le5090_cuda_stream_destroy(s);
        self.* = .{};
    }

    pub fn reset(self: *Raon1Engine) void {
        self.cur_pos = 0;
        self.gpu_kv_resident_slot = null;
        const s = self.stream;
        sys.check_cuda(cuda.le5090_cuda_memset_async(@ptrCast(self.d_pos), 0, 4, s));
        sys.check_cuda(cuda.le5090_cuda_memset_async(@ptrCast(self.d_seen_mask), 0, rw.vocab_size, s));
        sys.check_cuda(cuda.le5090_cuda_memset_async(@ptrCast(self.rda_conv_base), 0, @as(usize, rw.num_rda_layers) * self.rda_conv_stride_f32 * 4, s));
        sys.check_cuda(cuda.le5090_cuda_memset_async(@ptrCast(self.rda_rec_base), 0, @as(usize, rw.num_rda_layers) * self.rda_rec_stride_f32 * 4, s));
    }

    fn try_restore_prefix(self: *Raon1Engine, prompt: []const i32) usize {
        if (!self.prefix_cache_enabled or prompt.len < 64) return 0;
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (&self.checkpoints, 0..) |*cp, i| {
            if (!cp.valid or cp.len >= prompt.len) continue;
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

        const s = self.stream;
        const kv_already_on_gpu = (self.gpu_kv_resident_slot != null and self.gpu_kv_resident_slot.? == idx);
        sys.check_cuda(cuda.le5090_cuda_memset_async(@ptrCast(self.d_seen_mask), 0, rw.vocab_size, s));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.rda_conv_base), @ptrCast(cp.rda_conv.ptr), cp.rda_conv.len, s));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.rda_rec_base), @ptrCast(cp.rda_rec.ptr), cp.rda_rec.len, s));
        if (!kv_already_on_gpu) {
            var mi: usize = 0;
            while (mi < rw.num_mla_layers) : (mi += 1) {
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(self.mla_kv[mi], @ptrCast(cp.mla_kv[mi].ptr), cp.mla_kv[mi].len, s));
                if (self.mla_ks[mi]) |ks| {
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(ks), @ptrCast(cp.mla_ks[mi].ptr), cp.mla_ks[mi].len, s));
                }
            }
        }
        if (self.dflash2.active and cp.df2_kv.len == self.dflash2.total_kv_ring_bytes()) {
            self.dflash2.restore_kv_rings_h2d(cp.df2_kv.ptr, s);
        }
        self.gpu_kv_resident_slot = idx;
        self.cur_pos = @intCast(cp.len);
        cuda.qwen38_set_pos(self.d_pos, @intCast(cp.len), s);
        return cp.len;
    }

    fn save_prefix_checkpoint(self: *Raon1Engine, prompt: []const i32) void {
        if (!self.prefix_cache_enabled or prompt.len < 64) return;
        for (&self.checkpoints, 0..) |*cp, i| {
            if (cp.valid and cp.len == prompt.len and std.mem.eql(i32, cp.tokens[0..cp.len], prompt)) {
                self.prefix_seq += 1;
                cp.last_used_seq = self.prefix_seq;
                self.gpu_kv_resident_slot = i;
                return;
            }
        }
        const conv_b = @as(usize, rw.num_rda_layers) * self.rda_conv_stride_f32 * 4;
        const rec_b = @as(usize, rw.num_rda_layers) * self.rda_rec_stride_f32 * 4;
        const kv_b = if (self.kv_format == .bf16) prompt.len * rw.mla_lat_stride * 2 else prompt.len * rw.mla_lat_stride;
        const ks_b = if (self.kv_format == .fp8) prompt.len * 4 else 0;
        const df2_b = if (self.dflash2.active) self.dflash2.total_kv_ring_bytes() else 0;
        const need_b = prompt.len * 4 + conv_b + rec_b + rw.num_mla_layers * (kv_b + ks_b) + df2_b;
        if (need_b > prefix_cache_max_bytes) return;

        // 1) In-place session upgrade when extending an existing checkpoint (0 page faults + delta-only MLA KV copy!)
        var slot: ?usize = null;
        var best_ext_len: usize = 0;
        for (&self.checkpoints, 0..) |*cp, i| {
            if (cp.valid and cp.len < prompt.len and cp.len > best_ext_len and std.mem.eql(i32, cp.tokens[0..cp.len], prompt[0..cp.len])) {
                best_ext_len = cp.len;
                slot = i;
            }
        }
        if (slot == null) {
            for (&self.checkpoints, 0..) |*cp, i| {
                if (!cp.valid) { slot = i; break; }
            }
        }
        if (slot == null) {
            var oldest: u64 = std.math.maxInt(u64);
            for (&self.checkpoints, 0..) |*cp, i| {
                if (cp.last_used_seq < oldest) { oldest = cp.last_used_seq; slot = i; }
            }
        }
        const ti = slot orelse return;
        var cp = &self.checkpoints[ti];
        const is_extend = (cp.valid and cp.len < prompt.len and std.mem.eql(i32, cp.tokens[0..cp.len], prompt[0..cp.len]));
        const old_len: usize = if (is_extend) cp.len else 0;
        const old_bytes: usize = if (is_extend) cp.host_bytes else 0;
        const old_kv_b: usize = if (is_extend) (if (self.kv_format == .bf16) old_len * rw.mla_lat_stride * 2 else old_len * rw.mla_lat_stride) else 0;
        const old_ks_b: usize = if (is_extend and self.kv_format == .fp8) old_len * 4 else 0;
        if (!is_extend) {
            if (self.gpu_kv_resident_slot != null and self.gpu_kv_resident_slot.? == ti) self.gpu_kv_resident_slot = null;
            cp.deinit();
        }
        const delta_b: usize = if (need_b > old_bytes) (need_b - old_bytes) else 0;
        while (self.prefix_cache_host_bytes() + delta_b > prefix_cache_max_bytes) {
            var ei: ?usize = null;
            var oldest: u64 = std.math.maxInt(u64);
            for (&self.checkpoints, 0..) |*ecp, i| {
                if (ecp.valid and i != ti and ecp.last_used_seq < oldest) { oldest = ecp.last_used_seq; ei = i; }
            }
            if (ei) |eidx| {
                if (self.gpu_kv_resident_slot != null and self.gpu_kv_resident_slot.? == eidx) self.gpu_kv_resident_slot = null;
                self.checkpoints[eidx].deinit();
            } else return;
        }
        const s = self.stream;
        if (is_extend) {
            cp.tokens = sys.realloc_uninit(i32, cp.tokens, prompt.len);
            @memcpy(cp.tokens[old_len..prompt.len], prompt[old_len..prompt.len]);
        } else {
            cp.tokens = sys.alloc_uninit(i32, prompt.len);
            @memcpy(cp.tokens, prompt);
            cp.rda_conv = sys.alloc_uninit(u8, conv_b);
            cp.rda_rec = sys.alloc_uninit(u8, rec_b);
        }
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.rda_conv.ptr), @ptrCast(self.rda_conv_base), conv_b, s));
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.rda_rec.ptr), @ptrCast(self.rda_rec_base), rec_b, s));
        var mi: usize = 0;
        while (mi < rw.num_mla_layers) : (mi += 1) {
            if (is_extend) {
                cp.mla_kv[mi] = sys.realloc_uninit(u8, cp.mla_kv[mi], kv_b);
            } else {
                cp.mla_kv[mi] = sys.alloc_uninit(u8, kv_b);
            }
            const mkv_src: [*]const u8 = @ptrCast(self.mla_kv[mi]);
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.mla_kv[mi].ptr + old_kv_b), @ptrCast(mkv_src + old_kv_b), kv_b - old_kv_b, s));
            if (ks_b > 0) {
                if (is_extend) {
                    cp.mla_ks[mi] = sys.realloc_uninit(u8, cp.mla_ks[mi], ks_b);
                } else {
                    cp.mla_ks[mi] = sys.alloc_uninit(u8, ks_b);
                }
                const mks_src: [*]const u8 = @ptrCast(self.mla_ks[mi].?);
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(cp.mla_ks[mi].ptr + old_ks_b), @ptrCast(mks_src + old_ks_b), ks_b - old_ks_b, s));
            }
        }
        if (df2_b > 0) {
            if (cp.df2_kv.len != df2_b) {
                if (cp.df2_kv.len > 0) sys.free_slice(u8, cp.df2_kv);
                cp.df2_kv = sys.alloc_uninit(u8, df2_b);
            }
            self.dflash2.save_kv_rings_d2h(cp.df2_kv.ptr, s);
        }
        sys.check_cuda(cuda.le5090_cuda_stream_sync(s));
        self.gpu_kv_resident_slot = ti;
        self.prefix_seq += 1;
        cp.len = prompt.len;
        cp.host_bytes = need_b;
        cp.last_used_seq = self.prefix_seq;
        cp.valid = true;
    }

    fn run_all_layers(self: *Raon1Engine, batch_size: u32, record_rda_hist: bool, do_dump: bool) void {
        const w = self.weights;
        const B: i32 = @intCast(batch_size);
        const B_u: usize = batch_size;
        const s = self.stream;

        cuda.raon1_embed_init_streams(w.embed.?, self.d_tokens, self.d_stream, B, s);

        var l: u32 = 0;
        while (l < rw.num_layers) : (l += 1) {
            const lw = &w.layers[l];

            // 1. Attention Raon_mHC Route + Aggregate + input_layernorm -> FP16
            cuda.raon1_mhc_route_agg_norm_f16(
                self.d_stream, lw.attn_mhc.phi_cat.?, lw.attn_mhc.params.?, lw.input_norm.?,
                self.d_mhc_z_inv, self.d_mhc_hpost, self.d_mhc_hres, self.d_branch_in_h, B, s,
            );

            // 2. Attention branch (RDA or Absorbed MLA)
            if (!lw.is_mla) {
                if (batch_size == 1 and lw.q_proj.kind == 1) {
                    cuda.raon1_rda_in_projs_fp8_b1(
                        &lw.q_proj, &lw.k_proj, &lw.v_proj, &lw.g_proj,
                        lw.f_a_proj.?, lw.b_proj.?, lw.rda_w_proj.?,
                        self.d_branch_in_h,
                        self.d_q, self.d_k, self.d_v, self.d_g, self.d_fa_h, self.d_beta, self.d_delta, s,
                    );
                } else {
                    cuda.raon1_linear_h(&lw.q_proj, self.d_branch_in_h, self.d_q, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
                    cuda.raon1_linear_h(&lw.k_proj, self.d_branch_in_h, self.d_k, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
                    cuda.raon1_linear_h(&lw.v_proj, self.d_branch_in_h, self.d_v, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
                    cuda.raon1_linear_h(&lw.g_proj, self.d_branch_in_h, self.d_g, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
                    cuda.raon1_bf16_linear_h(lw.f_a_proj.?, self.d_branch_in_h, self.d_attn_o, self.d_bf16_scratch, @intCast(rw.rda_decay_rank), @intCast(rw.hidden_dim), B, s);
                    cuda.raon1_f32_to_f16(self.d_attn_o, self.d_fa_h, B_u * rw.rda_decay_rank, s);
                    cuda.raon1_bf16_linear_h(lw.b_proj.?, self.d_branch_in_h, self.d_beta, self.d_bf16_scratch, @intCast(rw.num_heads), @intCast(rw.hidden_dim), B, s);
                    cuda.raon1_bf16_linear_h(lw.rda_w_proj.?, self.d_branch_in_h, self.d_delta, self.d_bf16_scratch, @intCast(rw.num_heads), @intCast(rw.hidden_dim), B, s);
                }
                cuda.raon1_linear_h(&lw.f_b_proj, self.d_fa_h, self.d_decay, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);

                if (record_rda_hist) {
                    const ri: usize = lw.rda_idx;
                    const qkv_b = B_u * rw.proj_dim * 4;
                    const hq = self.d_hist_qkv + (ri * 3 + 0) * spec_max_batch * rw.proj_dim;
                    const hk = self.d_hist_qkv + (ri * 3 + 1) * spec_max_batch * rw.proj_dim;
                    const hv = self.d_hist_qkv + (ri * 3 + 2) * spec_max_batch * rw.proj_dim;
                    const hd = self.d_hist_decay + ri * spec_max_batch * rw.proj_dim;
                    const hb = self.d_hist_beta + ri * spec_max_batch * rw.num_heads;
                    const hr = self.d_hist_delta + ri * spec_max_batch * rw.num_heads;
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(hq), @ptrCast(self.d_q), qkv_b, s));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(hk), @ptrCast(self.d_k), qkv_b, s));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(hv), @ptrCast(self.d_v), qkv_b, s));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(hd), @ptrCast(self.d_decay), qkv_b, s));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(hb), @ptrCast(self.d_beta), B_u * rw.num_heads * 4, s));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(hr), @ptrCast(self.d_delta), B_u * rw.num_heads * 4, s));
                }

                const conv_st = self.rda_conv_base + @as(usize, lw.rda_idx) * self.rda_conv_stride_f32;
                const rec_st = self.rda_rec_base + @as(usize, lw.rda_idx) * self.rda_rec_stride_f32;
                cuda.raon1_rda_conv1d_silu(self.d_q, self.d_k, self.d_v, lw.q_conv_w.?, lw.k_conv_w.?, lw.v_conv_w.?, conv_st, B, s);
                cuda.raon1_rda_recurrent(self.d_q, self.d_k, self.d_v, self.d_decay, self.d_beta, self.d_delta, lw.a_log.?, lw.dt_bias.?, rec_st, self.d_attn_o, B, s);
                cuda.raon1_rda_o_norm_gate_f16(self.d_attn_o, self.d_g, lw.o_norm.?, self.d_attn_o_h, B, s);
                cuda.raon1_linear_h(&lw.o_proj, self.d_attn_o_h, self.d_branch_out, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
            } else {
                // Absorbed NoPE Gated MLA
                if (batch_size == 1 and lw.g_proj.kind == 1) {
                    cuda.raon1_mla_in_projs_fp8_b1(
                        &lw.g_proj, lw.q_a_proj.?, lw.kv_a_proj.?,
                        self.d_branch_in_h, self.d_g, self.d_k, self.d_v, s,
                    );
                } else {
                    cuda.raon1_bf16_linear_h(lw.q_a_proj.?, self.d_branch_in_h, self.d_k, self.d_bf16_scratch, @intCast(rw.q_lora_rank), @intCast(rw.hidden_dim), B, s);
                    cuda.raon1_bf16_linear_h(lw.kv_a_proj.?, self.d_branch_in_h, self.d_v, self.d_bf16_scratch, @intCast(rw.mla_lat_stride), @intCast(rw.hidden_dim), B, s);
                    cuda.raon1_linear_h(&lw.g_proj, self.d_branch_in_h, self.d_g, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
                }
                cuda.raon1_mla_q_norm_f16(self.d_k, lw.q_a_norm.?, self.d_fa_h, B, s);
                cuda.raon1_linear_h(&lw.q_b_proj, self.d_fa_h, self.d_q, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);

                cuda.raon1_mla_kv_norm_store(
                    self.d_v, lw.kv_a_norm.?, self.mla_kv[lw.mla_idx], self.mla_ks[lw.mla_idx],
                    if (self.kv_format == .bf16) 0 else 1, @intCast(self.max_seq), B, self.d_pos, s,
                );
                cuda.raon1_mla_absorbed_attn_gate_f16(
                    self.d_q, lw.w_uk_t.?, lw.w_uv.?, self.d_g,
                    self.mla_kv[lw.mla_idx], self.mla_ks[lw.mla_idx], if (self.kv_format == .bf16) 0 else 1,
                    self.d_q_abs, self.d_mla_split, self.d_o_lat, self.d_attn_o_h, B, self.d_pos, s,
                );
                cuda.raon1_linear_h(&lw.o_proj, self.d_attn_o_h, self.d_branch_out, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
            }

            // 3. Attention Raon_mHC Mix + Optional Ablation / Dump
            const abl = &w.ablation;
            const use_a_abl = !do_dump and abl.active and abl.attn_weight[l] != 0.0;
            const a_dir: ?[*]const f32 = if (use_a_abl) abl.attn_dirs.? + @as(usize, l) * rw.hidden_dim else null;
            const a_det: ?[*]const f32 = if (use_a_abl and abl.has_detectors) abl.attn_det.? + @as(usize, l) * rw.hidden_dim else null;
            const a_dump: ?[*]f32 = if (do_dump) self.d_dump_buf.? + @as(usize, l) * rw.hidden_dim else null;
            cuda.raon1_mhc_mix_ablate(
                self.d_stream, self.d_branch_out, self.d_mhc_hpost, self.d_mhc_hres,
                null, null, a_dir, a_det, abl.attn_weight[l], abl.attn_offset[l], abl.attn_threshold[l],
                a_dump, B, s,
            );

            // 4. MLP Raon_mHC Route + Aggregate + post_attention_layernorm -> FP16
            cuda.raon1_mhc_route_agg_norm_f16(
                self.d_stream, lw.mlp_mhc.phi_cat.?, lw.mlp_mhc.params.?, lw.post_attn_norm.?,
                self.d_mhc_z_inv, self.d_mhc_hpost, self.d_mhc_hres, self.d_branch_in_h, B, s,
            );

            // 5. Dense SiTU-GLU (L0) or 128-Expert Top-6 MXFP8 MoE + Shared Expert (L1..24)
            if (!lw.is_moe) {
                if (batch_size == 1 and lw.mlp_gate.kind == 1) {
                    cuda.raon1_fused_gate_up_situ_router_fp8_b1(
                        &lw.mlp_gate, &lw.mlp_up, null, null,
                        self.d_branch_in_h, self.d_dense_act_h, null, null, null, s,
                    );
                } else {
                    cuda.raon1_linear_h(&lw.mlp_gate, self.d_branch_in_h, self.d_dense_g, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
                    cuda.raon1_linear_h(&lw.mlp_up, self.d_branch_in_h, self.d_dense_u, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
                    cuda.raon1_situ_glu_f16(self.d_dense_g, self.d_dense_u, self.d_dense_act_h, B_u * rw.dense_inter, s);
                }
                cuda.raon1_linear_h(&lw.mlp_down, self.d_dense_act_h, self.d_branch_out, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
            } else if (batch_size == 1 and lw.shared_gate.kind == 1 and lw.shared_down.kind == 1) {
                // Fused B=1 Shared(gate+up+SiTU-GLU) + Router + Top-6, then Fused Routed w13 + (Routed w2 + Shared down)!
                cuda.raon1_fused_gate_up_situ_router_fp8_b1(
                    &lw.shared_gate, &lw.shared_up, lw.router_w.?, lw.router_bias.?,
                    self.d_branch_in_h, self.d_dense_act_h, self.d_router_logits, self.d_topk_ids, self.d_topk_weights, s,
                );
                cuda.raon1_moe_mxfp8_b1_fused_shared(
                    lw.w13_data.?, lw.w13_scale.?, lw.w2_data.?, lw.w2_scale.?,
                    &lw.shared_down, self.d_dense_act_h,
                    self.d_branch_in_h, self.d_topk_ids, self.d_topk_weights,
                    self.d_inter_h, self.d_branch_out, s,
                );
            } else if (batch_size == 1 and w.is_nvfp4 and lw.shared_gate.kind == 2 and lw.shared_down.kind == 2) {
                // Fused B=1 NVFP4 Shared(gate+up+SiTU-GLU) + Router + Top-6, then Fused Routed w13 + (Routed w2 + Shared down)!
                cuda.raon1_fused_gate_up_situ_router_nvfp4_b1(
                    &lw.shared_gate, &lw.shared_up, lw.router_w.?, lw.router_bias.?,
                    self.d_branch_in_h, self.d_dense_act_h, self.d_router_logits, self.d_topk_ids, self.d_topk_weights, s,
                );
                cuda.raon1_moe_nvfp4_b1_fused_shared(
                    lw.w13_data.?, lw.w13_scale.?, lw.w13_gscales.?,
                    lw.w2_data.?, lw.w2_scale.?, lw.w2_gscales.?,
                    &lw.shared_down, self.d_dense_act_h,
                    self.d_branch_in_h, self.d_topk_ids, self.d_topk_weights,
                    self.d_inter_h, self.d_branch_out, s,
                );
            } else {
                // Shared expert
                cuda.raon1_linear_h(&lw.shared_gate, self.d_branch_in_h, self.d_dense_g, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
                cuda.raon1_linear_h(&lw.shared_up, self.d_branch_in_h, self.d_dense_u, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);
                cuda.raon1_situ_glu_f16(self.d_dense_g, self.d_dense_u, self.d_dense_act_h, B_u * rw.moe_inter, s);
                cuda.raon1_linear_h(&lw.shared_down, self.d_dense_act_h, self.d_shared_out, self.d_bf16_scratch, self.d_w_bf16_scratch, B, s);

                // Routed 128-expert Top-6 MoE (NVFP4 or MXFP8) + fused add shared_out
                cuda.raon1_moe_router(self.d_branch_in_h, lw.router_w.?, lw.router_bias.?, self.d_router_logits, self.d_topk_ids, self.d_topk_weights, B, s);
                if (w.is_nvfp4) {
                    cuda.raon1_moe_nvfp4(
                        lw.w13_data.?, lw.w13_scale.?, lw.w13_gscales.?,
                        lw.w2_data.?, lw.w2_scale.?, lw.w2_gscales.?,
                        self.d_branch_in_h, self.d_topk_ids, self.d_topk_weights,
                        self.d_inter_h, self.d_exp_offsets, self.d_sorted_pairs,
                        self.d_shared_out, self.d_branch_out, B, s,
                    );
                } else {
                    cuda.raon1_moe_mxfp8(
                        lw.w13_data.?, lw.w13_scale.?, lw.w2_data.?, lw.w2_scale.?,
                        self.d_branch_in_h, self.d_topk_ids, self.d_topk_weights,
                        self.d_inter_h, self.d_exp_offsets, self.d_sorted_pairs,
                        self.d_shared_out, self.d_branch_out, B, s,
                    );
                }
            }

            // 6. MLP Raon_mHC Mix + Built-in reasoning_effort_steering + Optional Ablation / Dump
            const use_m_abl = !do_dump and abl.active and abl.mlp_weight[l] != 0.0;
            const m_dir: ?[*]const f32 = if (use_m_abl) abl.mlp_dirs.? + @as(usize, l) * rw.hidden_dim else null;
            const m_det: ?[*]const f32 = if (use_m_abl and abl.has_detectors) abl.mlp_det.? + @as(usize, l) * rw.hidden_dim else null;
            const m_dump: ?[*]f32 = if (do_dump) self.d_dump_buf.? + (@as(usize, rw.num_layers) + l) * rw.hidden_dim else null;
            cuda.raon1_mhc_mix_ablate(
                self.d_stream, self.d_branch_out, self.d_mhc_hpost, self.d_mhc_hres,
                lw.steer_vec, if (lw.steer_vec != null) &self.d_dyn_cfg[0] else null,
                m_dir, m_det, abl.mlp_weight[l], abl.mlp_offset[l], abl.mlp_threshold[l],
                m_dump, B, s,
            );
            if (self.dflash2.active) {
                self.dflash2.capture_layer(l, self.d_stream, B, s);
            }
        }

        // Final 4-stream mean + RMSNorm -> FP16 in d_branch_in_h
        cuda.raon1_final_mean_norm_f16(self.d_stream, w.final_norm.?, self.d_branch_in_h, B, s);
    }

    fn upload_sample_cfg(self: *Raon1Engine) bool {
        const dyn: [2]f32 = .{ self.steer_alpha, self.presence_penalty };
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_dyn_cfg), @ptrCast(&dyn), @sizeOf([2]f32), self.stream));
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

    fn launch_decode_body(self: *Raon1Engine, stoch: bool) void {
        self.run_all_layers(1, false, false);
        if (self.dflash2.active) {
            self.dflash2.commit_context_ex(1, 0, self.d_pos, null, self.stream);
        }
        cuda.raon1_lm_head_sample(
            &self.weights.unembed,
            self.d_branch_in_h,
            self.d_seen_mask,
            &self.d_dyn_cfg[1],
            self.d_out_tokens,
            if (stoch) self.d_logits else null,
            self.d_lm_val,
            self.d_lm_idx,
            if (stoch) self.d_sample_cfg else null,
            self.d_pos,
            1,
            self.stream,
        );
        cuda.qwen38_add_pos(self.d_pos, 1, self.stream);
    }

    fn ensure_decode_graph(self: *Raon1Engine, stoch: bool) void {
        const slot = if (stoch) &self.decode_graph_stoch else &self.decode_graph_greedy;
        if (slot.* != null or !self.use_graphs) return;
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
        self.launch_decode_body(stoch);
        sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, slot));
    }

    fn ensure_verify_graph(self: *Raon1Engine, B: u32, stoch: bool) void {
        if (!self.use_graphs or B < 2 or B > spec_max_batch) return;
        const slot = if (stoch) &self.verify_graphs_stoch[B] else &self.verify_graphs_greedy[B];
        if (slot.* != null) return;
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
        self.run_all_layers(B, true, false);
        cuda.raon1_lm_head_sample(
            &self.weights.unembed,
            self.d_branch_in_h,
            self.d_seen_mask,
            &self.d_dyn_cfg[1],
            self.d_out_tokens,
            if (stoch) self.d_logits else null,
            self.d_lm_val,
            self.d_lm_idx,
            if (stoch) self.d_sample_cfg else null,
            self.d_pos,
            @intCast(B),
            self.stream,
        );
        sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, slot));
    }

    fn run_dflash2_draft_graphed(self: *Raon1Engine) void {
        const w = self.weights;
        const d_anchor: *const i32 = @ptrCast(self.d_tokens);
        if (self.use_graphs) {
            if (self.dflash2_draft_graph == null) {
                sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                self.dflash2.run_backbone(w.embed.?, d_anchor, self.d_pos, self.stream);
                cuda.raon1_lm_head_sample(
                    &w.unembed,
                    self.dflash2.d_norm_h.?,
                    null,
                    null,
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
                    rw.vocab_size,
                    d_anchor,
                    self.dflash2.d_drafts.?,
                    dflash2_mod.num_drafts,
                    self.stream,
                );
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &self.dflash2_draft_graph));
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(self.dflash2_draft_graph.?, self.stream));
        } else {
            self.dflash2.run_backbone(w.embed.?, d_anchor, self.d_pos, self.stream);
            cuda.raon1_lm_head_sample(
                &w.unembed,
                self.dflash2.d_norm_h.?,
                null,
                null,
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
                rw.vocab_size,
                d_anchor,
                self.dflash2.d_drafts.?,
                dflash2_mod.num_drafts,
                self.stream,
            );
        }
    }

    fn run_dflash2_fused_verify_b8(self: *Raon1Engine, stoch: bool) void {
        const w = self.weights;
        const d_anchor: *const i32 = @ptrCast(self.d_tokens);
        const conv_bytes = @as(usize, rw.num_rda_layers) * self.rda_conv_stride_f32 * 4;
        const rec_bytes = @as(usize, rw.num_rda_layers) * self.rda_rec_stride_f32 * 4;
        const slot = if (stoch) &self.dflash2_fused_stoch else &self.dflash2_fused_greedy;
        if (self.use_graphs) {
            if (slot.* == null) {
                sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                self.dflash2.run_backbone(w.embed.?, d_anchor, self.d_pos, self.stream);
                cuda.raon1_lm_head_sample(
                    &w.unembed,
                    self.dflash2.d_norm_h.?,
                    null,
                    null,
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
                    rw.vocab_size,
                    d_anchor,
                    self.d_tokens + 1,
                    dflash2_mod.num_drafts,
                    self.stream,
                );
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.rda_conv_snap), @ptrCast(self.rda_conv_base), conv_bytes, self.stream));
                sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.rda_rec_snap), @ptrCast(self.rda_rec_base), rec_bytes, self.stream));
                self.run_all_layers(8, true, false);
                cuda.raon1_lm_head_sample(
                    &w.unembed,
                    self.d_branch_in_h,
                    self.d_seen_mask,
                    &self.d_dyn_cfg[1],
                    self.d_out_tokens,
                    if (stoch) self.d_logits else null,
                    self.d_lm_val,
                    self.d_lm_idx,
                    if (stoch) self.d_sample_cfg else null,
                    self.d_pos,
                    8,
                    self.stream,
                );
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, slot));
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(slot.*.?, self.stream));
        } else {
            self.dflash2.run_backbone(w.embed.?, d_anchor, self.d_pos, self.stream);
            cuda.raon1_lm_head_sample(&w.unembed, self.dflash2.d_norm_h.?, null, null, self.d_out_tokens, self.d_logits, self.d_lm_val, self.d_lm_idx, null, self.d_pos, @intCast(dflash2_mod.num_drafts), self.stream);
            self.dflash2.finish_select(self.d_logits, rw.vocab_size, d_anchor, self.d_tokens + 1, dflash2_mod.num_drafts, self.stream);
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.rda_conv_snap), @ptrCast(self.rda_conv_base), conv_bytes, self.stream));
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.rda_rec_snap), @ptrCast(self.rda_rec_base), rec_bytes, self.stream));
            self.run_all_layers(8, true, false);
            cuda.raon1_lm_head_sample(&w.unembed, self.d_branch_in_h, self.d_seen_mask, &self.d_dyn_cfg[1], self.d_out_tokens, if (stoch) self.d_logits else null, self.d_lm_val, self.d_lm_idx, if (stoch) self.d_sample_cfg else null, self.d_pos, 8, self.stream);
        }
    }

    fn run_dflash2_commit_graphed(self: *Raon1Engine, n_acc: u32) void {
        if (!self.dflash2.active or n_acc == 0 or n_acc > spec_max_batch) return;
        if (self.use_graphs) {
            const slot = &self.dflash2_commit_graphs[n_acc];
            if (slot.* == null) {
                sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
                sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
                self.dflash2.commit_context_ex(@intCast(n_acc), 0, self.d_pos, null, self.stream);
                sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, slot));
            }
            sys.check_cuda(cuda.le5090_cuda_graph_launch(slot.*.?, self.stream));
        } else {
            self.dflash2.commit_context_ex(@intCast(n_acc), 0, self.d_pos, null, self.stream);
        }
    }

    pub fn prefill_and_sample(self: *Raon1Engine, prompt: []const i32) i32 {
        sys.check(prompt.len > 0 and prompt.len < self.max_seq);
        const stoch = self.upload_sample_cfg();
        var off = self.try_restore_prefix(prompt);
        if (off == 0) self.reset();
        self.prefix_cached_tokens_last = off;

        // Save prefix checkpoint at prompt.len - 1 so BOTH exact repeated prompts AND multi-turn follow-ups hit cache!
        const save_pos: usize = if (self.prefix_cache_enabled and prompt.len >= 65 and off < prompt.len - 1) prompt.len - 1 else 0;
        var saved = false;

        while (off < prompt.len) {
            const limit: usize = if (save_pos > 0 and !saved) save_pos else prompt.len;
            const chunk: usize = @min(limit - off, @as(usize, prefill_chunk_max));
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(prompt[off..].ptr), chunk * 4, self.stream));
            self.run_all_layers(@intCast(chunk), false, false);
            if (self.dflash2.active) {
                const need_df2_tail = (off + chunk + dflash2_mod.sw_cap >= prompt.len) or (save_pos > 0 and !saved and off + chunk + dflash2_mod.sw_cap >= save_pos);
                if (need_df2_tail) {
                    self.dflash2.commit_context_ex(@intCast(chunk), @intCast(off), null, self.d_w_bf16_scratch, self.stream);
                }
            }
            if (off + chunk == prompt.len) {
                const last_h = @as([*]u8, @ptrCast(self.d_branch_in_h)) + (chunk - 1) * rw.hidden_dim * 2;
                cuda.raon1_lm_head_sample(
                    &self.weights.unembed,
                    @ptrCast(last_h),
                    null,
                    null,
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
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        if (self.presence_penalty != 0.0) {
            cuda.raon1_mark_seen_tokens(self.d_seen_mask, self.d_out_tokens, 1, self.stream);
        }
        return self.h_tok_out[0];
    }

    pub fn dump_prompt_writes(self: *Raon1Engine, prompt: []const i32, out_host: []f32) void {
        sys.check(prompt.len > 0 and prompt.len < self.max_seq);
        sys.check(out_host.len >= 2 * rw.num_layers * rw.hidden_dim);
        self.reset();
        var off: usize = 0;
        while (off < prompt.len) {
            const chunk: usize = @min(prompt.len - off, @as(usize, prefill_chunk_max));
            const is_last = (off + chunk == prompt.len);
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(prompt[off..].ptr), chunk * 4, self.stream));
            self.run_all_layers(@intCast(chunk), false, is_last);
            cuda.qwen38_add_pos(self.d_pos, @intCast(chunk), self.stream);
            off += chunk;
            self.cur_pos += @intCast(chunk);
        }
        const bytes: usize = 2 * @as(usize, rw.num_layers) * rw.hidden_dim * 4;
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(out_host.ptr), @ptrCast(self.d_dump_buf.?), bytes, self.stream));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
    }

    pub fn generate(
        self: *Raon1Engine,
        prompt: []const i32,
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
        var tok = self.prefill_and_sample(prompt);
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

        if (cb) |f| if (!f(cb_ctx.?, tok)) return res;
        if (tok == eos1 or tok == eos2) return res;

        var draft_host: [spec_max_batch]i32 = undefined;
        const conv_bytes = @as(usize, rw.num_rda_layers) * self.rda_conv_stride_f32 * 4;
        const rec_bytes = @as(usize, rw.num_rda_layers) * self.rda_rec_stride_f32 * 4;
        var df2_ema: f32 = 3.2;
        var df2_cooldown: u32 = 0;
        const td0 = sys.monotonic_ns();

        while (res.tokens_generated < max_new_tokens and self.cur_pos + 1 < self.max_seq) {
            const rem_gen: usize = max_new_tokens - res.tokens_generated;
            const rem_ctx: usize = self.max_seq - 1 - self.cur_pos;
            const max_k: usize = @min(spec_max_batch - 1, @min(rem_gen - 1, if (rem_ctx > 1) rem_ctx - 1 else 0));

            // Hybrid Speculative Decoding: Direct SuffixLookup OR Adaptive 1-Graph Fused 5L DFlash2+Verify (B=8)
            if (self.use_mtp and self.presence_penalty == 0.0 and max_k >= 1) {
                var pl_k = self.lookup_idx.lookup(self.h_history, hist_len, 5, max_k, &draft_host);
                if (pl_k < 3 and !self.dflash2.active) pl_k = 0;

                const allow_df2 = self.dflash2.active and (df2_cooldown == 0);
                // Fast path: 1-Graph Fused DFlash2 Draft + RDA Snap + Verify (B=8), ZERO intermediate stream sync!
                if (pl_k == 0 and allow_df2 and max_k >= dflash2_mod.num_drafts) {
                    const B: u32 = dflash2_mod.num_drafts + 1;
                    self.h_tok_in[0] = tok;
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
                    self.run_dflash2_fused_verify_b8(stoch);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_in), @ptrCast(self.d_tokens), B * 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), B * 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));

                    var n_acc: u32 = 0;
                    var j: u32 = 0;
                    while (j < dflash2_mod.num_drafts) : (j += 1) {
                        const tp = self.h_tok_out[j];
                        n_acc += 1;
                        if (tp != self.h_tok_in[1 + j]) break;
                    } else {
                        n_acc = B;
                    }
                    df2_ema = 0.70 * df2_ema + 0.30 * @as(f32, @floatFromInt(n_acc));
                    if (df2_ema < 2.25 and n_acc <= 2) df2_cooldown = 8;
                    if (n_acc < B) {
                        cuda.raon1_rda_replay_all18(
                            self.d_hist_qkv, self.d_hist_decay, self.d_hist_beta, self.d_hist_delta,
                            self.d_qw_ptrs, self.d_kw_ptrs, self.d_vw_ptrs, self.d_alog_ptrs, self.d_dt_ptrs,
                            self.rda_conv_snap, self.rda_conv_base, self.rda_conv_stride_f32,
                            self.rda_rec_snap, self.rda_rec_base, self.rda_rec_stride_f32,
                            @intCast(n_acc), @intCast(spec_max_batch), self.stream,
                        );
                    }
                    self.run_dflash2_commit_graphed(n_acc);
                    cuda.qwen38_add_pos(self.d_pos, @intCast(n_acc), self.stream);
                    self.cur_pos += n_acc;
                    res.spec_steps += 1;
                    res.spec_drafted += dflash2_mod.num_drafts;
                    res.spec_accepted += n_acc - 1;

                    var stop = false;
                    var k_i: u32 = 0;
                    while (k_i < n_acc and res.tokens_generated < max_new_tokens) : (k_i += 1) {
                        const nt = self.h_tok_out[k_i];
                        if (res.tokens_generated < out_buf.len) out_buf[res.tokens_generated] = nt;
                        res.tokens_generated += 1;
                        if (hist_len < self.h_history.len) {
                            self.h_history[hist_len] = nt;
                            hist_len += 1;
                        }
                        tok = nt;
                        if (cb) |f| if (!f(cb_ctx.?, nt)) { stop = true; break; };
                        if (nt == eos1 or nt == eos2) { stop = true; break; }
                    }
                    self.lookup_idx.index_upto(self.h_history, hist_len);
                    if (stop) break;
                    continue;
                }

                if (pl_k == 0 and allow_df2) {
                    const df_k: usize = @min(max_k, dflash2_mod.num_drafts);
                    self.h_tok_in[0] = tok;
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
                    self.run_dflash2_draft_graphed();
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.dflash2.d_drafts.?), df_k * 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
                    var di: usize = 0;
                    while (di < df_k) : (di += 1) draft_host[di] = self.h_tok_out[di];
                    pl_k = df_k;
                }
                if (pl_k >= 1) {
                    const B: u32 = @intCast(pl_k + 1);
                    self.h_tok_in[0] = tok;
                    @memcpy(self.h_tok_in[1..B], draft_host[0..pl_k]);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.rda_conv_snap), @ptrCast(self.rda_conv_base), conv_bytes, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(@ptrCast(self.rda_rec_snap), @ptrCast(self.rda_rec_base), rec_bytes, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), B * 4, self.stream));

                    if (self.use_graphs) {
                        self.ensure_verify_graph(B, stoch);
                        const vg = if (stoch) self.verify_graphs_stoch[B].? else self.verify_graphs_greedy[B].?;
                        sys.check_cuda(cuda.le5090_cuda_graph_launch(vg, self.stream));
                    } else {
                        self.run_all_layers(B, true, false);
                        cuda.raon1_lm_head_sample(&self.weights.unembed, self.d_branch_in_h, self.d_seen_mask, &self.d_dyn_cfg[1], self.d_out_tokens, if (stoch) self.d_logits else null, self.d_lm_val, self.d_lm_idx, if (stoch) self.d_sample_cfg else null, self.d_pos, @intCast(B), self.stream);
                    }
                    sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), B * 4, self.stream));
                    sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));

                    var n_acc: u32 = 0;
                    var j: u32 = 0;
                    while (j < pl_k) : (j += 1) {
                        const tp = self.h_tok_out[j];
                        n_acc += 1;
                        if (tp != draft_host[j]) break;
                    } else {
                        n_acc = B;
                    }
                    if (n_acc < B) {
                        cuda.raon1_rda_replay_all18(
                            self.d_hist_qkv, self.d_hist_decay, self.d_hist_beta, self.d_hist_delta,
                            self.d_qw_ptrs, self.d_kw_ptrs, self.d_vw_ptrs, self.d_alog_ptrs, self.d_dt_ptrs,
                            self.rda_conv_snap, self.rda_conv_base, self.rda_conv_stride_f32,
                            self.rda_rec_snap, self.rda_rec_base, self.rda_rec_stride_f32,
                            @intCast(n_acc), @intCast(spec_max_batch), self.stream,
                        );
                    }
                    if (self.dflash2.active) {
                        self.run_dflash2_commit_graphed(n_acc);
                    }
                    cuda.qwen38_add_pos(self.d_pos, @intCast(n_acc), self.stream);
                    if (self.presence_penalty != 0.0) {
                        cuda.raon1_mark_seen_tokens(self.d_seen_mask, self.d_out_tokens, @intCast(n_acc), self.stream);
                    }
                    self.cur_pos += n_acc;
                    res.spec_steps += 1;
                    res.spec_drafted += pl_k;
                    res.spec_accepted += n_acc - 1;

                    var stop = false;
                    var k_i: u32 = 0;
                    while (k_i < n_acc and res.tokens_generated < max_new_tokens) : (k_i += 1) {
                        const nt = self.h_tok_out[k_i];
                        if (res.tokens_generated < out_buf.len) out_buf[res.tokens_generated] = nt;
                        res.tokens_generated += 1;
                        if (hist_len < self.h_history.len) {
                            self.h_history[hist_len] = nt;
                            hist_len += 1;
                        }
                        tok = nt;
                        if (cb) |f| if (!f(cb_ctx.?, nt)) { stop = true; break; };
                        if (nt == eos1 or nt == eos2) { stop = true; break; }
                    }
                    self.lookup_idx.index_upto(self.h_history, hist_len);
                    if (stop) break;
                    continue;
                }
            }

            // Standard B=1 CUDA-graphed decode
            if (df2_cooldown > 0) df2_cooldown -= 1;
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
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), 4, self.stream));
            sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
            tok = self.h_tok_out[0];
            res.spec_steps += 1;
            if (res.tokens_generated < out_buf.len) out_buf[res.tokens_generated] = tok;
            res.tokens_generated += 1;
            if (hist_len < self.h_history.len) {
                self.h_history[hist_len] = tok;
                hist_len += 1;
                self.lookup_idx.index_upto(self.h_history, hist_len);
            }
            if (cb) |f| if (!f(cb_ctx.?, tok)) break;
            if (tok == eos1 or tok == eos2) break;
        }
        const td1 = sys.monotonic_ns();
        res.decode_ms = @as(f64, @floatFromInt(td1 - td0)) / 1e6;
        return res;
    }
};

inline fn align256(n: u64) u64 {
    return (n + 255) & ~@as(u64, 255);
}

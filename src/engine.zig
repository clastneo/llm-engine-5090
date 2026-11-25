// Qwen3.8-27B (Qwen3_5ForConditionalGeneration) Inference Engine for llm-engine-5090.
// Supports:
// - 64-layer hybrid Gated DeltaNet (48L) + Full Gated Attention (16L) + Dense NVFP4 MLP
// - BF16 / FP8 / Group-32 Asym Q4 KV cache (up to 262K+ context on single RTX 5090)
// - CUDA Graph capture for B=1 decode (zero host launch overhead)
// - Runtime Fisher-LDA directional ablation (--ablation)
// - Built-in residual-write collector (`dump_writes`) for zero-Python-model ablation extraction
// - Streaming logits / KLD verification

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const qw = @import("weights.zig");
const sys = @import("sys.zig");
const arena_mod = @import("arena.zig");
const vision_mod = @import("vision.zig");

pub const prefill_chunk_max: u32 = 128;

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
};

pub const TokenCallback = *const fn (ctx: *anyopaque, token_id: i32) bool;
pub const LogitsCallback = *const fn (ctx: *anyopaque, pos_offset: usize, logits: []const f32, count: usize) bool;

pub const Qwen38Engine = struct {
    weights: *const qw.Qwen38Weights = undefined,
    kv_format: constants.KVFormat = .q4,
    max_seq: u32 = 8192,
    use_graphs: bool = true,
    cur_pos: u32 = 0,

    sample_params: SampleParams = .{},

    stream: ?*anyopaque = null,
    arena: arena_mod.GpuArena = .{},
    decode_graph: ?*anyopaque = null,

    // Device state pointers
    d_pos: *i32 = undefined,
    d_rope_delta: *i32 = undefined,
    d_pos3: [*]i32 = undefined, // [3 * prefill_chunk_max]
    d_tokens: [*]i32 = undefined, // [prefill_chunk_max]
    d_out_tokens: [*]i32 = undefined, // [1]
    d_sample_cfg: *cuda.CSampleConfig = undefined,

    // Gated DeltaNet states (48 layers)
    gdn_conv_states: [qw.gdn_layer_count][*]f32 = undefined, // each [10240 * 3]
    gdn_rec_states: [qw.gdn_layer_count][*]f32 = undefined, // each [48 * 128 * 128]

    // Full Gated Attention KV caches (16 layers)
    k_caches: [qw.full_layer_count]*anyopaque = undefined,
    v_caches: [qw.full_layer_count]*anyopaque = undefined,
    k_scales: [qw.full_layer_count]?*anyopaque = @splat(null),
    v_scales: [qw.full_layer_count]?*anyopaque = @splat(null),

    // Shared activations & scratch (sized for prefill_chunk_max = 128)
    d_x: [*]f32 = undefined, // [B, 5120]
    d_norm_h: *anyopaque = undefined, // [B, 5120] FP16
    d_qkv_or_qg: [*]f32 = undefined, // [B, 12288] (used for GDN qkv[10240] or Full qg[12288])
    d_z_or_q: [*]f32 = undefined, // [B, 6144] (used for GDN z[6144] or Full q_out[6144])
    d_k_or_a: [*]f32 = undefined, // [B, 1024] (used for Full k[1024] or GDN a[48])
    d_v_or_b: [*]f32 = undefined, // [B, 1024] (used for Full v[1024] or GDN b[48])
    d_attn_o: [*]f32 = undefined, // [B, 6144] (GDN recurrent out)
    d_attn_o_h: *anyopaque = undefined, // [B, 6144] FP16
    d_y: [*]f32 = undefined, // [B, 5120] sublayer output
    d_gate: [*]f32 = undefined, // [B, 17408]
    d_up: [*]f32 = undefined, // [B, 17408]
    d_mlp_h: *anyopaque = undefined, // [B, 17408] FP16
    d_split_buf: [*]f32 = undefined, // [24 * 64 * 258]
    d_w_f16_scratch: *anyopaque = undefined, // [17408 * 5120] FP16 (178.3 MB)
    d_logits: [*]f32 = undefined, // [248320] FP32
    d_lm_val: [*]f32 = undefined, // [1024]
    d_lm_idx: [*]i32 = undefined, // [1024]

    // Optional write-dump device buffer: [2 * 64 * 5120] F32 (attn[0..63], mlp[0..63])
    d_dump_writes: ?[*]f32 = null,

    // Pinned host staging for decode token sync
    h_tok_in: *i32 = undefined,
    h_tok_out: *i32 = undefined,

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
        const gdn_conv_bytes: u64 = @as(u64, qw.gdn_conv_dim) * 3 * 4;
        const gdn_rec_bytes: u64 = @as(u64, qw.gdn_num_v_heads) * qw.gdn_head_dim * qw.gdn_head_dim * 4;
        const B: u64 = prefill_chunk_max;

        var total: u64 = 0;
        total += align256(4); // d_pos
        total += align256(4); // d_rope_delta
        total += align256(B * 3 * 4); // d_pos3
        total += align256(B * 4); // d_tokens
        total += align256(4); // d_out_tokens
        total += align256(@sizeOf(cuda.CSampleConfig));

        total += @as(u64, qw.gdn_layer_count) * (align256(gdn_conv_bytes) + align256(gdn_rec_bytes));
        total += @as(u64, qw.full_layer_count) * (align256(kv_data_bytes) * 2 + align256(kv_scale_bytes) * 2);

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
        total += align256(@as(u64, qw.num_heads) * qw.kv_split_k * (qw.head_dim + 2) * 4); // d_split_buf
        total += align256(@as(u64, qw.intermediate_dim) * qw.hidden_dim * 2); // d_w_f16_scratch
        total += align256(@as(u64, qw.vocab_size) * 4); // d_logits
        total += align256(@as(u64, qw.lm_head_blocks) * 4); // d_lm_val
        total += align256(@as(u64, qw.lm_head_blocks) * 4); // d_lm_idx

        self.arena = arena_mod.GpuArena.init(total);

        self.d_pos = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_rope_delta = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_pos3 = self.arena.alloc_many(i32, prefill_chunk_max * 3);
        self.d_tokens = self.arena.alloc_many(i32, prefill_chunk_max);
        self.d_out_tokens = self.arena.alloc_many(i32, 1);
        self.d_sample_cfg = @ptrCast(@alignCast(self.arena.alloc_raw(@sizeOf(cuda.CSampleConfig))));

        var gi: u32 = 0;
        while (gi < qw.gdn_layer_count) : (gi += 1) {
            self.gdn_conv_states[gi] = self.arena.alloc_many(f32, qw.gdn_conv_dim * 3);
            self.gdn_rec_states[gi] = self.arena.alloc_many(f32, qw.gdn_num_v_heads * qw.gdn_head_dim * qw.gdn_head_dim);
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
        self.d_split_buf = self.arena.alloc_many(f32, qw.num_heads * qw.kv_split_k * (qw.head_dim + 2));
        self.d_w_f16_scratch = self.arena.alloc_raw(@as(u64, qw.intermediate_dim) * qw.hidden_dim * 2);
        self.d_logits = self.arena.alloc_many(f32, qw.vocab_size);
        self.d_lm_val = self.arena.alloc_many(f32, qw.lm_head_blocks);
        self.d_lm_idx = self.arena.alloc_many(i32, qw.lm_head_blocks);

        sys.check(self.arena.used == self.arena.cap);

        var p_in: ?*anyopaque = null;
        var p_out: ?*anyopaque = null;
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&p_in, 4, 0));
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&p_out, 4, 0));
        self.h_tok_in = @ptrCast(@alignCast(p_in.?));
        self.h_tok_out = @ptrCast(@alignCast(p_out.?));

        self.reset();
        sys.print(
            "[qwen38-engine] Ready: ctx={d}, kv={s}, runtime_vram={d:.2} GiB, graphs={s}\n",
            .{
                max_seq,
                kv_format.name(),
                @as(f64, @floatFromInt(self.arena.cap)) / (1024.0 * 1024.0 * 1024.0),
                if (use_graphs) "ON" else "OFF",
            },
        );
    }

    pub fn deinit(self: *Qwen38Engine) void {
        if (self.decode_graph) |g| {
            _ = cuda.le5090_cuda_graph_destroy(g);
            self.decode_graph = null;
        }
        if (self.d_dump_writes) |p| {
            _ = cuda.le5090_cuda_free(@ptrCast(p));
            self.d_dump_writes = null;
        }
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_tok_in));
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_tok_out));
        self.arena.deinit();
        if (self.stream) |s| _ = cuda.le5090_cuda_stream_destroy(s);
        self.* = .{};
    }

    pub fn reset(self: *Qwen38Engine) void {
        self.cur_pos = 0;
        const zero: i32 = 0;
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&zero), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_rope_delta), @ptrCast(&zero), 4, self.stream));
        const conv_bytes: usize = qw.gdn_conv_dim * 3 * 4;
        const rec_bytes: usize = qw.gdn_num_v_heads * qw.gdn_head_dim * qw.gdn_head_dim * 4;
        var gi: u32 = 0;
        while (gi < qw.gdn_layer_count) : (gi += 1) {
            sys.check_cuda(cuda.le5090_cuda_memset_async(@ptrCast(self.gdn_conv_states[gi]), 0, conv_bytes, self.stream));
            sys.check_cuda(cuda.le5090_cuda_memset_async(@ptrCast(self.gdn_rec_states[gi]), 0, rec_bytes, self.stream));
        }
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

    fn forward_batch(self: *Qwen38Engine, B: i32, run_lm_head: bool, dump_writes_enabled: bool, use_pos3: bool, skip_embed: bool) void {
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

                if (B == 1) {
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

            // Attention residual add + optional Fisher-LDA ablation + fused post_norm!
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

            // Dense SwiGLU MLP
            if (B == 1) {
                cuda.le5090_launch_fused_gate_up_swiglu_b1(&lw.gate_proj, &lw.up_proj, self.d_norm_h, self.d_mlp_h, self.stream);
            } else {
                self.run_linear(&lw.gate_proj, self.d_norm_h, self.d_gate, B);
                self.run_linear(&lw.up_proj, self.d_norm_h, self.d_up, B);
                cuda.qwen38_swiglu_f16(self.d_gate, self.d_up, self.d_mlp_h, B, self.stream);
            }
            self.run_linear(&lw.down_proj, self.d_mlp_h, self.d_y, B);

            // MLP residual add + optional Fisher-LDA ablation + fused next layer input_norm!
            const mlp_abl = ablation_slice(w, true, l);
            if (can_fuse_norm and l + 1 < qw.layer_count) {
                cuda.qwen38_res_add_ablate_rmsnorm_f16(self.d_x, self.d_y, w.layers[l + 1].input_norm.?, self.d_norm_h, mlp_abl.r, mlp_abl.d, mlp_abl.p, B, self.stream);
            } else if (can_fuse_norm and l + 1 == qw.layer_count and B == 1 and run_lm_head) {
                cuda.qwen38_res_add_ablate_rmsnorm_f16(self.d_x, self.d_y, w.final_norm.?, self.d_norm_h, mlp_abl.r, mlp_abl.d, mlp_abl.p, 1, self.stream);
            } else {
                const dump_mlp: ?[*]f32 = if (dump_writes_enabled and self.d_dump_writes != null)
                    self.d_dump_writes.? + (@as(usize, qw.layer_count) + l) * qw.hidden_dim
                else
                    null;
                cuda.qwen38_res_add_ablate(self.d_x, self.d_y, mlp_abl.r, mlp_abl.d, mlp_abl.p, dump_mlp, B, self.stream);
            }
        }

        if (run_lm_head) {
            if (!(can_fuse_norm and B == 1)) {
                const last_x = self.d_x + @as(usize, @intCast(B - 1)) * qw.hidden_dim;
                cuda.qwen38_rmsnorm_f16(last_x, w.final_norm.?, self.d_norm_h, 1, self.stream);
            }
            cuda.qwen38_lm_head_sample(
                &w.lm_head,
                self.d_norm_h,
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
        cuda.qwen38_add_pos(self.d_pos, B, self.stream);
    }

    fn ensure_decode_graph(self: *Qwen38Engine) void {
        if (!self.use_graphs or self.decode_graph != null) return;
        sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
        self.forward_batch(1, true, false, false, false);
        var exec: ?*anyopaque = null;
        sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &exec));
        self.decode_graph = exec;
    }

    pub fn prefill_and_sample_first(self: *Qwen38Engine, tokens: []const i32) i32 {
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
            self.forward_batch(@intCast(chunk), is_last, false, false, false);
            self.cur_pos += @intCast(chunk);
            off += chunk;
        }

        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(
            @ptrCast(self.h_tok_out),
            @ptrCast(self.d_out_tokens),
            4,
            self.stream,
        ));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        return self.h_tok_out.*;
    }

    /// Multimodal prefill with exact Qwen3.8 3D Interleaved M-RoPE and injected visual embeddings.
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
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                @ptrCast(self.d_tokens),
                @ptrCast(tokens.ptr + off),
                chunk * 4,
                self.stream,
            ));
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                @ptrCast(self.d_pos3),
                @ptrCast(pos3.ptr + off * 3),
                chunk * 3 * 4,
                self.stream,
            ));
            // Fill text embeddings first, then overwrite any overlapping visual spans directly in d_x!
            cuda.qwen38_embed_lookup(self.weights.embed.?, self.d_tokens, self.d_x, @intCast(chunk), self.stream);
            for (spans) |sp| {
                const s0 = sp.prompt_offset;
                const s1 = s0 + sp.token_count;
                const c0 = off;
                const c1 = off + chunk;
                const ov0 = @max(s0, c0);
                const ov1 = @min(s1, c1);
                if (ov0 < ov1) {
                    const n_ov = ov1 - ov0;
                    const dst_slot = ov0 - c0;
                    const emb_slot = sp.embed_offset + (ov0 - s0);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                        @ptrCast(self.d_x + dst_slot * qw.hidden_dim),
                        @ptrCast(vis_embeds.ptr + emb_slot * qw.hidden_dim),
                        n_ov * qw.hidden_dim * 4,
                        self.stream,
                    ));
                }
            }
            self.forward_batch(@intCast(chunk), is_last, false, true, true);
            self.cur_pos += @intCast(chunk);
            off += chunk;
        }

        // Upload mrope_delta for subsequent B=1 CUDA-Graph text decode steps!
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_rope_delta), @ptrCast(&mrope_delta), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(
            @ptrCast(self.h_tok_out),
            @ptrCast(self.d_out_tokens),
            4,
            self.stream,
        ));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        return self.h_tok_out.*;
    }

    pub fn decode_step(self: *Qwen38Engine, tok: i32) i32 {
        self.h_tok_in.* = tok;
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
        if (self.use_graphs) {
            self.ensure_decode_graph();
            sys.check_cuda(cuda.le5090_cuda_graph_launch(self.decode_graph.?, self.stream));
        } else {
            self.forward_batch(1, true, false, false, false);
        }
        self.cur_pos += 1;
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        return self.h_tok_out.*;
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
        const td1 = sys.monotonic_ns();
        res.decode_ms = @as(f64, @floatFromInt(td1 - td0)) / 1_000_000.0;
        return res;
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
        const t0 = sys.monotonic_ns();
        var next_tok = self.prefill_and_sample_first(prompt_tokens);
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
        const td1 = sys.monotonic_ns();
        res.decode_ms = @as(f64, @floatFromInt(td1 - td0)) / 1_000_000.0;
        return res;
    }

    /// Collect raw [2, 64, 5120] F32 residual writes (attn[0..63], mlp[0..63]) at the final token of `prompt_tokens`.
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
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
                @ptrCast(self.d_tokens),
                @ptrCast(prompt_tokens.ptr + off),
                chunk * 4,
                self.stream,
            ));
            self.forward_batch(@intCast(chunk), false, is_last, false, false);
            self.cur_pos += @intCast(chunk);
            off += chunk;
        }
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(
            @ptrCast(host_out.ptr),
            @ptrCast(self.d_dump_writes.?),
            n_floats * 4,
            self.stream,
        ));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
    }

    /// Evaluate exact per-position logits for KLD verification.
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
            self.h_tok_in.* = tokens[i];
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), 4, self.stream));
            self.forward_batch(1, true, false, false, false);
            self.cur_pos += 1;
            sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(
                @ptrCast(row_buf.ptr),
                @ptrCast(self.d_logits),
                @as(usize, qw.vocab_size) * 4,
                self.stream,
            ));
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

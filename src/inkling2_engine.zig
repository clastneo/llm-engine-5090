// Clean-room 48-Effective-Layer Inference Engine for Inkling-2-Mini (Inkling2LoopForConditionalGeneration).
// Features:
// - Full 24 physical -> 48 effective looped MoE architecture (3 passes over core L6..17)
// - 8 Global KV caches (up to 512K Group-32 Asym Q4 / FP8 / BF16) + 40 SWA 1024-ring KV caches
// - 48 x 4 causal SConv states (Static + Global Dynamic SConv)
// - CUDA Graph capture for B=1 decode (zero host overhead across all 48 effective layers!)
// - Fast chunked prefill (B <= 256) with cuBLAS BF16 Tensor Core GEMMs + GPU-grouped MoE
// - Optional 48-visit Runtime Fisher-LDA Ablation

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const iv = @import("inkling2_vision.zig");
const iw = @import("inkling2_weights.zig");
const qe = @import("engine.zig");
const sys = @import("sys.zig");
const arena_mod = @import("arena.zig");

pub const prefill_chunk_max: u32 = 256;
pub const spec_max_batch: u32 = 8;
const max_attn_res_blocks: u32 = 4;

pub const Inkling2Engine = struct {
    weights: *const iw.Inkling2Weights = undefined,
    kv_format: constants.KVFormat = .q4,
    max_seq: u32 = 8192,
    use_graphs: bool = true,
    use_mtp: bool = true,
    mtp_k: u32 = 6,
    cur_pos: u32 = 0,

    sample_params: qe.SampleParams = .{},

    stream: ?*anyopaque = null,
    arena: arena_mod.GpuArena = .{},
    decode_graph_greedy: ?*anyopaque = null,
    decode_graph_stoch: ?*anyopaque = null,
    verify_graphs_greedy: [spec_max_batch + 1]?*anyopaque = @splat(null),

    // Device control scalars
    d_pos: *i32 = undefined,
    d_tokens: [*]i32 = undefined, // [prefill_chunk_max]
    d_out_tokens: [*]i32 = undefined, // [8]
    d_sample_cfg: *cuda.CSampleConfig = undefined,

    // 48 effective layers x 4 conv states (contiguous block for 1-call memset reset + 0.003ms rollback!)
    conv_base: *anyopaque = undefined,
    conv_hist_base: [*]u8 = undefined, // [8 * conv_total_bytes] for exact B=2..8 rollback
    conv_total_bytes: u64 = 0,
    k_conv_states: [iw.effective_layers][*]f32 = undefined, // [3 * 1024]
    v_conv_states: [iw.effective_layers][*]f32 = undefined, // [3 * 1024]
    attn_conv_states: [iw.effective_layers][*]f32 = undefined, // [3 * 2304]
    mlp_conv_states: [iw.effective_layers][*]f32 = undefined, // [3 * 2304]

    // KV caches: 8 global (max_seq) + 40 SWA (1024 ring)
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
    d_split_buf: [*]f32 = undefined, // [8 * 24 * 64 * 130]
    d_bf16_scratch: *anyopaque = undefined, // [3 * B * 2 * H] BF16 (cuBLAS + 3-way QKV msg_gate)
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
    d_logits: [*]f32 = undefined, // [200058]
    d_lm_val: [*]f32 = undefined, // [8 * 1024]
    d_lm_idx: [*]i32 = undefined, // [8 * 1024]

    // Pinned host staging
    h_tok_in: [*]i32 = undefined,
    h_tok_out: [*]i32 = undefined,
    h_history: []i32 = &.{},

    pub fn init(
        self: *Inkling2Engine,
        weights: *const iw.Inkling2Weights,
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

        // Build effective layer -> global/swa KV mapping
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
        const swa_data_bytes = kv_data_bytes(iw.swa_ring_cap, kv_format);
        const swa_scale_bytes = kv_scale_bytes(iw.swa_ring_cap, kv_format);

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
        total += align256(@sizeOf(cuda.CSampleConfig));
        total += conv_tot;
        total += align256(spec_max_batch * conv_tot); // conv_hist_base (30.4 MiB)

        total += @as(u64, iw.global_effective_count) * (align256(g_data_bytes) * 2 + align256(g_scale_bytes) * 2);
        total += @as(u64, iw.swa_effective_count) * (align256(swa_data_bytes) * 2 + align256(swa_scale_bytes) * 2);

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
        total += align256(3 * B * (2 * H) * 2); // d_bf16_scratch ([3*B, 4608] BF16)
        total += align256(3 * B * iw.gate_rank * 4); // d_mg_z
        total += align256(3 * B * H * 4); // d_mg_out
        total += align256(B * iw.num_experts * 4); // d_router_logits

        total += align256(B * iw.top_k * 4) * 2; // d_topk_ids, d_topk_weights
        total += align256(B * iw.top_k * iw.intermediate_dim * 2); // d_inter_h
        total += align256(129 * 4); // d_exp_offsets
        total += align256(B * iw.top_k * 4); // d_sorted_pairs

        total += align256(@as(u64, iw.unpadded_vocab_size) * 4); // d_logits
        total += align256(8 * iw.lm_head_blocks * 4) * 2; // d_lm_val, d_lm_idx

        self.arena = arena_mod.GpuArena.init(total);

        self.d_pos = @ptrCast(@alignCast(self.arena.alloc_raw(4)));
        self.d_tokens = self.arena.alloc_many(i32, prefill_chunk_max);
        self.d_out_tokens = self.arena.alloc_many(i32, 8);
        self.d_sample_cfg = @ptrCast(@alignCast(self.arena.alloc_raw(@sizeOf(cuda.CSampleConfig))));

        // Conv states contiguous block + 8-step rollback history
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

        // Global KV caches
        var gi: u32 = 0;
        while (gi < iw.global_effective_count) : (gi += 1) {
            self.global_k[gi] = self.arena.alloc_raw(g_data_bytes);
            self.global_v[gi] = self.arena.alloc_raw(g_data_bytes);
            if (g_scale_bytes > 0) {
                self.global_ks[gi] = self.arena.alloc_raw(g_scale_bytes);
                self.global_vs[gi] = self.arena.alloc_raw(g_scale_bytes);
            }
        }
        // SWA 1024-ring KV caches
        var si: u32 = 0;
        while (si < iw.swa_effective_count) : (si += 1) {
            self.swa_k[si] = self.arena.alloc_raw(swa_data_bytes);
            self.swa_v[si] = self.arena.alloc_raw(swa_data_bytes);
            if (swa_scale_bytes > 0) {
                self.swa_ks[si] = self.arena.alloc_raw(swa_scale_bytes);
                self.swa_vs[si] = self.arena.alloc_raw(swa_scale_bytes);
            }
        }

        // Activations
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
        self.d_mg_z = self.arena.alloc_many(f32, 3 * prefill_chunk_max * iw.gate_rank);
        self.d_mg_out = self.arena.alloc_many(f32, 3 * prefill_chunk_max * iw.hidden_dim);
        self.d_router_logits = self.arena.alloc_many(f32, prefill_chunk_max * iw.num_experts);

        self.d_topk_ids = self.arena.alloc_many(i32, prefill_chunk_max * iw.top_k);
        self.d_topk_weights = self.arena.alloc_many(f32, prefill_chunk_max * iw.top_k);
        self.d_inter_h = self.arena.alloc_raw(B * iw.top_k * iw.intermediate_dim * 2);
        self.d_exp_offsets = self.arena.alloc_many(i32, 129);
        self.d_sorted_pairs = self.arena.alloc_many(i32, prefill_chunk_max * iw.top_k);

        self.d_logits = self.arena.alloc_many(f32, iw.unpadded_vocab_size);
        self.d_lm_val = self.arena.alloc_many(f32, 8 * iw.lm_head_blocks);
        self.d_lm_idx = self.arena.alloc_many(i32, 8 * iw.lm_head_blocks);

        sys.check(self.arena.used == self.arena.cap);

        var hp_in: ?*anyopaque = null;
        var hp_out: ?*anyopaque = null;
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&hp_in, 8 * 4, 0));
        sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&hp_out, 8 * 4, 0));
        self.h_tok_in = @ptrCast(@alignCast(hp_in.?));
        self.h_tok_out = @ptrCast(@alignCast(hp_out.?));
        self.h_history = sys.alloc_zeroed(i32, max_seq);

        const kv_gib = @as(f64, @floatFromInt(@as(u64, iw.global_effective_count) * (g_data_bytes + g_scale_bytes) * 2 +
            @as(u64, iw.swa_effective_count) * (swa_data_bytes + swa_scale_bytes) * 2)) / (1024.0 * 1024.0 * 1024.0);
        sys.print(
            "[inkling2-engine] Init OK (max_seq={d}, kv={s}, kv_vram={d:.2} GiB, total_arena={d:.2} GiB, graphs={s})\n",
            .{
                max_seq,
                kv_format.name(),
                kv_gib,
                @as(f64, @floatFromInt(self.arena.cap)) / (1024.0 * 1024.0 * 1024.0),
                if (use_graphs) "ON" else "OFF",
            },
        );
    }

    pub fn deinit(self: *Inkling2Engine) void {
        if (self.decode_graph_greedy) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        if (self.decode_graph_stoch) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        for (&self.verify_graphs_greedy) |*vg| {
            if (vg.*) |g| _ = cuda.le5090_cuda_graph_destroy(g);
        }
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_tok_in));
        _ = cuda.le5090_cuda_free_host(@ptrCast(self.h_tok_out));
        sys.free_slice(i32, self.h_history);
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
        sys.check_cuda(cuda.le5090_cuda_memset_async(@ptrCast(self.d_pos), 0, 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_memset_async(self.conv_base, 0, @intCast(self.conv_total_bytes), self.stream));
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
            // Global layer: 3 separate queries -> (q, k, v)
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

        // 3. Attention Linear Projections (fused 1-launch for B=1; cuBLAS GEMMs for prefill)
        if (batch_size == 1) {
            cuda.ink2_fused_attn_projs_b1(
                lw.wq.?, lw.wk.?, lw.wv.?, lw.wr.?, lw.gate_attn.?, lw.attn_sink.?,
                lw.k_sconv_dyn, lw.v_sconv_dyn,
                xq_h, xk_h, xv_h,
                self.d_q, self.d_k, self.d_v, self.d_r, self.d_gate, self.d_sink,
                if (lw.is_global) self.d_k_dyn else null,
                if (lw.is_global) self.d_v_dyn else null,
                s,
            );
        } else {
            cuda.ink2_bf16_linear_h(lw.wq.?, xq_h, self.d_q, self.d_bf16_scratch, @intCast(iw.q_dim), @intCast(iw.hidden_dim), B, s);
            cuda.ink2_bf16_linear_h(lw.wk.?, xk_h, self.d_k, self.d_bf16_scratch, @intCast(iw.kv_dim), @intCast(iw.hidden_dim), B, s);
            cuda.ink2_bf16_linear_h(lw.wv.?, xv_h, self.d_v, self.d_bf16_scratch, @intCast(iw.kv_dim), @intCast(iw.hidden_dim), B, s);
            cuda.ink2_bf16_linear_h(lw.wr.?, xq_h, self.d_r, self.d_bf16_scratch, @intCast(iw.rel_dim), @intCast(iw.hidden_dim), B, s);
            cuda.ink2_bf16_linear_h(lw.gate_attn.?, xq_h, self.d_gate, self.d_bf16_scratch, @intCast(iw.q_dim), @intCast(iw.hidden_dim), B, s);
            cuda.ink2_bf16_linear_h(lw.attn_sink.?, xq_h, self.d_sink, self.d_bf16_scratch, @intCast(iw.num_heads), @intCast(iw.hidden_dim), B, s);
            if (lw.is_global) {
                cuda.ink2_bf16_linear_h(lw.k_sconv_dyn.?, xk_h, self.d_k_dyn, self.d_bf16_scratch, 32, @intCast(iw.hidden_dim), B, s);
                cuda.ink2_bf16_linear_h(lw.v_sconv_dyn.?, xv_h, self.d_v_dyn, self.d_bf16_scratch, 32, @intCast(iw.hidden_dim), B, s);
            }
        }

        // 4. K & V SConv (Static on local, Dynamic on global)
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
            @intFromEnum(self.kv_format), kv_cap, is_g, B, self.d_pos, s,
        );
        cuda.ink2_attn_forward(
            self.d_q, self.d_gate, self.d_rel_bias, self.d_sink,
            kc, vc, ks, vs,
            @intFromEnum(self.kv_format), is_g, self.d_split_buf, self.d_attn_o_h,
            B, self.d_pos, s,
        );

        // 6. Output Projection + Post-Attention SConv + Optional Ablation + Block-Boundary / Residual
        cuda.ink2_bf16_linear_h(lw.wo.?, self.d_attn_o_h, self.d_y, self.d_bf16_scratch, @intCast(iw.hidden_dim), @intCast(iw.q_dim), B, s);
        cuda.ink2_static_sconv(self.d_y, lw.attn_sconv_w.?, self.attn_conv_states[eff_l], self.conv_hist_for(self.attn_conv_states[eff_l], record_conv_hist), hstride, @intCast(iw.hidden_dim), B, s);

        const abl = &w.ablation;
        const use_a_abl = abl.active and abl.attn_weight[eff_l] != 0.0;
        const a_dir: ?[*]const f32 = if (use_a_abl) abl.attn_dirs.? + @as(usize, eff_l) * H_u else null;
        const a_det: ?[*]const f32 = if (use_a_abl and abl.has_detectors) abl.attn_det.? + @as(usize, eff_l) * H_u else null;
        const blk_dst: ?[*]f32 = if (lw.is_boundary)
            self.d_block_states + @as(usize, nb_blocks.*) * @as(usize, prefill_chunk_max) * H_u
        else
            null;

        cuda.ink2_ablate_and_res(
            self.d_x, self.d_y, self.d_x, blk_dst,
            a_dir, a_det, abl.attn_weight[eff_l], abl.attn_offset[eff_l], abl.attn_threshold[eff_l],
            if (lw.is_boundary) 1 else 0, B, s,
        );
        if (lw.is_boundary) nb_blocks.* += 1;

        // 7. MLP Input (Fused AttnRes+RMSNorm on pass 0; AttnRes+MessageGate+RMSNorm on pass 1..2)
        if (pass_idx == 0) {
            cuda.ink2_attn_res_norm_f16(self.d_block_states, @intCast(nb_blocks.*), @intCast(prefill_chunk_max), self.d_x, lw.mlp_query.?, lw.mlp_norm.?, self.d_mlp_in_h, B, s);
        } else {
            cuda.ink2_attn_res(self.d_block_states, @intCast(nb_blocks.*), @intCast(prefill_chunk_max), self.d_x, lw.mlp_query.?, 1, self.d_mlp_in, B, s);
            const msg_mlp = self.d_msgs + 3 * B_u * H_u;
            cuda.ink2_message_gate_norm_f16(self.d_mlp_in, msg_mlp, lw.ctrl_mlp.down.?, lw.ctrl_mlp.forget.?, lw.ctrl_mlp.gain.?, lw.mlp_norm.?, self.d_bf16_scratch, self.d_mg_z, self.d_y, self.d_mlp_in_h, B, s);
        }

        // 8. 128-Expert Top-8 MoE (Router + NVFP4/MXFP8 Gate+Up+SoftcappedSwiGLU + Down)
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

        // 9. Post-MLP SConv + Optional Ablation + Residual Add
        cuda.ink2_static_sconv(self.d_y, lw.mlp_sconv_w.?, self.mlp_conv_states[eff_l], self.conv_hist_for(self.mlp_conv_states[eff_l], record_conv_hist), hstride, @intCast(iw.hidden_dim), B, s);

        const use_m_abl = abl.active and abl.mlp_weight[eff_l] != 0.0;
        const m_dir: ?[*]const f32 = if (use_m_abl) abl.mlp_dirs.? + @as(usize, eff_l) * H_u else null;
        const m_det: ?[*]const f32 = if (use_m_abl and abl.has_detectors) abl.mlp_det.? + @as(usize, eff_l) * H_u else null;
        cuda.ink2_ablate_and_res(
            self.d_x, self.d_y, self.d_x, null,
            m_dir, m_det, abl.mlp_weight[eff_l], abl.mlp_offset[eff_l], abl.mlp_threshold[eff_l],
            0, B, s,
        );
    }

    fn run_all_layers(self: *Inkling2Engine, batch_size: u32, record_conv_hist: bool) void {
        self.run_all_layers_mm(batch_size, record_conv_hist, 0, &.{}, &.{});
    }

    fn run_all_layers_mm(
        self: *Inkling2Engine,
        batch_size: u32,
        record_conv_hist: bool,
        chunk_off: usize,
        vis_embeds: []const f32,
        vis_spans: []const iv.Ink2VisSpan,
    ) void {
        const w = self.weights;
        const B: i32 = @intCast(batch_size);
        const state_bytes: usize = @as(usize, batch_size) * iw.hidden_dim * 4;
        const s = self.stream;

        // Embed + EmbedNorm -> d_x
        cuda.ink2_embed_norm(w.embed.?, w.embed_norm.?, self.d_tokens, self.d_x, B, s);

        // Scatter precomputed Inkling-2 visual embeddings directly into d_x (post-embed_norm, matching HF Inkling2Model)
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
            self.run_layer(l, eff, 0, &nb, batch_size, record_conv_hist);
            eff += 1;
        }
        // Save pre-loop h (slot 0 of d_block_states already holds h_embed, nb == 1!)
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

        // Final AttnRes + Final Norm (fused!) -> FP16 in d_mlp_in_h
        cuda.ink2_attn_res_norm_f16(self.d_block_states, @intCast(nb), @intCast(prefill_chunk_max), self.d_x, w.final_output_query.?, w.final_norm.?, self.d_mlp_in_h, B, s);
    }

    fn launch_decode_body(self: *Inkling2Engine, stochastic: bool) void {
        self.run_all_layers(1, false);
        cuda.ink2_lm_head_sample(
            self.weights.unembed.?,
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

    fn launch_verify_body(self: *Inkling2Engine, batch_size: u32) void {
        self.run_all_layers(batch_size, true);
        cuda.ink2_lm_head_sample(
            self.weights.unembed.?,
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
        cuda.qwen38_add_pos(self.d_pos, @intCast(batch_size), self.stream);
    }

    fn ensure_decode_graph(self: *Inkling2Engine, stochastic: bool) void {
        const slot = if (stochastic) &self.decode_graph_stoch else &self.decode_graph_greedy;
        if (slot.* != null or !self.use_graphs) return;
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
        self.launch_decode_body(stochastic);
        sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, slot));
    }

    fn ensure_verify_graph(self: *Inkling2Engine, batch_size: u32) void {
        if (!self.use_graphs or batch_size < 2 or batch_size > spec_max_batch) return;
        if (self.verify_graphs_greedy[batch_size] != null) return;
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        sys.check_cuda(cuda.le5090_cuda_graph_begin(self.stream));
        self.launch_verify_body(batch_size);
        sys.check_cuda(cuda.le5090_cuda_graph_end_instantiate(self.stream, &self.verify_graphs_greedy[batch_size]));
    }

    fn lookup_ngram_draft(self: *const Inkling2Engine, hist_len: usize, cur_tok: i32, max_k: usize, out_draft: []i32) usize {
        if (hist_len < 4 or max_k == 0) return 0;
        const h = self.h_history;
        const win_start: usize = if (hist_len > 16384) hist_len - 16384 else 0;
        const lens = [_]usize{ 5, 4 };
        for (lens) |n| {
            if (hist_len < n) continue;
            var pos: usize = hist_len - n;
            while (pos > win_start) {
                pos -= 1;
                if (h[pos + n - 1] != cur_tok) continue;
                var ok = true;
                var j: usize = 0;
                while (j + 1 < n) : (j += 1) {
                    if (h[pos + j] != h[hist_len - n + j]) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    const start_copy = pos + n;
                    const avail = @min(max_k, hist_len - start_copy);
                    if (avail > 0) {
                        @memcpy(out_draft[0..avail], h[start_copy .. start_copy + avail]);
                        return avail;
                    }
                }
            }
        }
        return 0;
    }

    fn verify_batch_greedy(self: *Inkling2Engine, in_toks: []const i32, out_toks: []i32) void {
        const b: u32 = @intCast(in_toks.len);
        @memcpy(self.h_tok_in[0..b], in_toks);
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(self.h_tok_in), b * 4, self.stream));
        if (self.use_graphs) {
            self.ensure_verify_graph(b);
            sys.check_cuda(cuda.le5090_cuda_graph_launch(self.verify_graphs_greedy[b].?, self.stream));
        } else {
            self.launch_verify_body(b);
        }
        self.cur_pos += b;
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(@ptrCast(self.h_tok_out), @ptrCast(self.d_out_tokens), b * 4, self.stream));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
        @memcpy(out_toks[0..b], self.h_tok_out[0..b]);
    }

    fn rollback_spec(self: *Inkling2Engine, accepted: usize, k: usize) void {
        if (accepted >= k) return;
        const reject_n: u32 = @intCast(k - accepted);
        self.cur_pos -= reject_n;
        cuda.ink2_set_pos(self.d_pos, @intCast(self.cur_pos), self.stream);
        const src_hist = self.conv_hist_base + accepted * @as(usize, @intCast(self.conv_total_bytes));
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2d_async(self.conv_base, @ptrCast(src_hist), @intCast(self.conv_total_bytes), self.stream));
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
        self.reset();
        const stoch = self.upload_sample_cfg();

        var off: usize = 0;
        while (off < prompt.len) {
            const chunk: usize = @min(prompt.len - off, @as(usize, prefill_chunk_max));
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(prompt[off..].ptr), chunk * 4, self.stream));
            self.run_all_layers_mm(@intCast(chunk), false, off, vis_embeds, vis_spans);
            if (off + chunk == prompt.len) {
                // Sample from last token of final chunk
                const last_h = @as([*]u8, @ptrCast(self.d_mlp_in_h)) + (chunk - 1) * iw.hidden_dim * 2;
                cuda.ink2_lm_head_sample(
                    self.weights.unembed.?,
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
        }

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

        if (out_buf.len > 0) out_buf[0] = tok;
        res.tokens_generated = 1;
        var hist_len: usize = @min(prompt.len, self.h_history.len);
        @memcpy(self.h_history[0..hist_len], prompt[0..hist_len]);
        if (hist_len < self.h_history.len) {
            self.h_history[hist_len] = tok;
            hist_len += 1;
        }
        if (cb) |f| {
            if (!f(cb_ctx.?, tok)) return res;
        }
        if (tok == eos1 or tok == eos2) return res;

        var draft: [spec_max_batch]i32 = undefined;
        var v_in: [spec_max_batch]i32 = undefined;
        var v_out: [spec_max_batch]i32 = undefined;

        const td0 = sys.monotonic_ns();
        while (res.tokens_generated < max_new_tokens and self.cur_pos + 1 < self.max_seq) {
            const rem_gen: usize = max_new_tokens - res.tokens_generated;
            const rem_ctx: usize = self.max_seq - 1 - self.cur_pos;
            const max_k: usize = @min(@as(usize, @min(self.mtp_k, spec_max_batch - 1)), @min(rem_gen - 1, if (rem_ctx > 1) rem_ctx - 1 else 0));

            const k: usize = if (self.use_mtp and !stoch and max_k >= 1)
                self.lookup_ngram_draft(hist_len, tok, max_k, &draft)
            else
                0;

            if (k >= 1) {
                v_in[0] = tok;
                @memcpy(v_in[1 .. 1 + k], draft[0..k]);
                self.verify_batch_greedy(v_in[0 .. 1 + k], v_out[0 .. 1 + k]);

                var accepted: usize = 0;
                while (accepted < k and v_out[accepted] == draft[accepted]) : (accepted += 1) {}
                self.rollback_spec(accepted, k);
                res.spec_steps += 1;
                res.spec_drafted += k;
                res.spec_accepted += accepted;

                var stop = false;
                var j: usize = 0;
                while (j <= accepted and res.tokens_generated < max_new_tokens) : (j += 1) {
                    const nt = v_out[j];
                    if (res.tokens_generated < out_buf.len) out_buf[res.tokens_generated] = nt;
                    res.tokens_generated += 1;
                    if (hist_len < self.h_history.len) {
                        self.h_history[hist_len] = nt;
                        hist_len += 1;
                    }
                    tok = nt;
                    if (cb) |f| {
                        if (!f(cb_ctx.?, nt)) { stop = true; break; }
                    }
                    if (nt == eos1 or nt == eos2) { stop = true; break; }
                }
                if (stop) break;
            } else {
                tok = self.step_decode(tok, stoch);
                res.spec_steps += 1;
                if (res.tokens_generated < out_buf.len) out_buf[res.tokens_generated] = tok;
                res.tokens_generated += 1;
                if (hist_len < self.h_history.len) {
                    self.h_history[hist_len] = tok;
                    hist_len += 1;
                }
                if (cb) |f| {
                    if (!f(cb_ctx.?, tok)) break;
                }
                if (tok == eos1 or tok == eos2) break;
            }
        }
        const td1 = sys.monotonic_ns();
        res.decode_ms = @as(f64, @floatFromInt(td1 - td0)) / 1e6;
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
            self.run_all_layers(1, false);
            cuda.ink2_lm_head_sample(
                self.weights.unembed.?,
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

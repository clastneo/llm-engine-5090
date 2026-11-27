// Clean-room Two-Pass VRAM Weights Loader for KRAFTON/Raon-1-mini (Raon1MiniForCausalLM).
// - Routed MXFP8 experts (L1..24, 128 experts/layer) loaded directly as E4M3 + UE8M0 without re-quantization
// - --mode fp8 (default): row-wise FP8 on dense/attn/shared/lm_head (~26.9 GiB with --embed-host -> fits RTX 5090 32 GiB!)
// - --mode exact: full BF16 on dense/attn/shared/lm_head
// - Pre-transposes MLA kv_b_proj into coalesced W_UK_T [40, 512, 128] and W_UV [40, 128, 512] for Absorbed MLA
// - Optional 25-layer Runtime-Gated Fisher-LDA Ablation sidecar (~1.0 MB)

const std = @import("std");
const arena_mod = @import("arena.zig");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const safetensors = @import("safetensors.zig");
const sys = @import("sys.zig");

pub const hidden_dim: u32 = 2560;
pub const streams: u32 = 4;
pub const stream_dim: u32 = hidden_dim * streams; // 10240
pub const num_layers: u32 = 25;
pub const num_rda_layers: u32 = 18;
pub const num_mla_layers: u32 = 7;
pub const vocab_size: u32 = 259840;

pub const num_heads: u32 = 40;
pub const head_dim: u32 = 128;
pub const proj_dim: u32 = num_heads * head_dim; // 5120
pub const rda_decay_rank: u32 = 128;

pub const q_lora_rank: u32 = 576;
pub const kv_lora_rank: u32 = 512;
pub const qk_nope_dim: u32 = 128;
pub const qk_pe_dim: u32 = 64;
pub const q_head_dim: u32 = qk_nope_dim + qk_pe_dim; // 192
pub const v_head_dim: u32 = 128;
pub const mla_lat_stride: u32 = kv_lora_rank + qk_pe_dim; // 576
pub const mla_split_k: u32 = 32;

pub const dense_inter: u32 = 12032;
pub const num_experts: u32 = 128;
pub const top_k: u32 = 6;
pub const moe_inter: u32 = 1088;
pub const lm_head_blocks: u32 = 1024;

pub inline fn is_mla_layer(l: u32) bool {
    return l == 3 or l == 7 or l == 11 or l == 15 or l == 19 or l == 23 or l == 24;
}

pub inline fn is_rda_layer(l: u32) bool {
    return !is_mla_layer(l);
}

pub inline fn is_moe_layer(l: u32) bool {
    return l >= 1;
}

pub inline fn is_steering_layer(l: u32) bool {
    return l == 12 or l == 14 or l == 16 or l == 18 or l == 20;
}

pub fn effort_to_alpha(effort: []const u8) f32 {
    if (std.ascii.eqlIgnoreCase(effort, "none")) return 0.0;
    if (std.ascii.eqlIgnoreCase(effort, "low")) return 0.3;
    if (std.ascii.eqlIgnoreCase(effort, "medium")) return 0.1;
    if (std.ascii.eqlIgnoreCase(effort, "high")) return 0.05;
    if (std.ascii.eqlIgnoreCase(effort, "xhigh")) return 0.02;
    if (std.ascii.eqlIgnoreCase(effort, "max")) return 0.0;
    return 0.05; // official default ("high")
}

pub const RaonMHCWeights = struct {
    phi_cat: ?*anyopaque = null, // BF16 [17, 10240]
    params: ?[*]f32 = null, // F32 [21]
};

pub const Raon1LayerWeights = struct {
    is_mla: bool = false,
    is_moe: bool = false,
    rda_idx: u32 = 0,
    mla_idx: u32 = 0,

    attn_mhc: RaonMHCWeights = .{},
    mlp_mhc: RaonMHCWeights = .{},
    input_norm: ?*anyopaque = null, // BF16 [2560]
    post_attn_norm: ?*anyopaque = null, // BF16 [2560]

    // RDA weights
    q_proj: cuda.CLinearWeight = .{}, // [5120, 2560]
    k_proj: cuda.CLinearWeight = .{}, // [5120, 2560]
    v_proj: cuda.CLinearWeight = .{}, // [5120, 2560]
    g_proj: cuda.CLinearWeight = .{}, // [5120, 2560]
    f_a_proj: ?*anyopaque = null, // BF16 [128, 2560]
    f_b_proj: cuda.CLinearWeight = .{}, // [5120, 128]
    b_proj: ?*anyopaque = null, // BF16 [40, 2560]
    rda_w_proj: ?*anyopaque = null, // BF16 [40, 2560]
    q_conv_w: ?[*]f32 = null, // F32 [5120, 4]
    k_conv_w: ?[*]f32 = null, // F32 [5120, 4]
    v_conv_w: ?[*]f32 = null, // F32 [5120, 4]
    a_log: ?[*]f32 = null, // F32 [40]
    dt_bias: ?[*]f32 = null, // F32 [5120]
    o_norm: ?*anyopaque = null, // BF16 [128]
    o_proj: cuda.CLinearWeight = .{}, // [2560, 5120]

    // MLA weights
    q_a_proj: ?*anyopaque = null, // BF16 [576, 2560]
    q_a_norm: ?*anyopaque = null, // BF16 [576]
    q_b_proj: cuda.CLinearWeight = .{}, // [7680, 576]
    kv_a_proj: ?*anyopaque = null, // BF16 [576, 2560]
    kv_a_norm: ?*anyopaque = null, // BF16 [512]
    w_uk_t: ?*anyopaque = null, // BF16 [40, 512, 128]
    w_uv: ?*anyopaque = null, // BF16 [40, 128, 512]

    // Layer 0 Dense MLP
    mlp_gate: cuda.CLinearWeight = .{}, // [12032, 2560]
    mlp_up: cuda.CLinearWeight = .{}, // [12032, 2560]
    mlp_down: cuda.CLinearWeight = .{}, // [2560, 12032]

    // MoE (L1..24)
    router_w: ?*anyopaque = null, // BF16 [128, 2560]
    router_bias: ?[*]f32 = null, // F32 [128]
    shared_gate: cuda.CLinearWeight = .{}, // [1088, 2560]
    shared_up: cuda.CLinearWeight = .{}, // [1088, 2560]
    shared_down: cuda.CLinearWeight = .{}, // [2560, 1088]
    w13_data: ?*anyopaque = null, // MXFP8 [128, 2176, 2560] or NVFP4 [128, 2176, 1280]
    w13_scale: ?[*]u8 = null, // MXFP8 [128, 2176, 80] or NVFP4 [128, 2176, 160]
    w13_gscales: ?[*]f32 = null, // NVFP4 only: [256] (2*e=gate_s2, 2*e+1=up_s2)
    w2_data: ?*anyopaque = null, // MXFP8 [128, 2560, 1088] or NVFP4 [128, 2560, 544]
    w2_scale: ?[*]u8 = null, // MXFP8 [128, 2560, 34] or NVFP4 [128, 2560, 68]
    w2_gscales: ?[*]f32 = null, // NVFP4 only: [128] (down_s2)

    // Optional built-in reasoning_effort steering vector (L12,14,16,18,20)
    steer_vec: ?[*]f32 = null, // F32 [2560]
};

pub const Raon1AblationWeights = struct {
    active: bool = false,
    has_detectors: bool = false,
    attn_dirs: ?[*]f32 = null, // [25 * 2560]
    mlp_dirs: ?[*]f32 = null, // [25 * 2560]
    attn_det: ?[*]f32 = null, // [25 * 2560]
    mlp_det: ?[*]f32 = null, // [25 * 2560]
    attn_weight: [num_layers]f32 = @splat(0.0),
    attn_offset: [num_layers]f32 = @splat(0.0),
    attn_threshold: [num_layers]f32 = @splat(0.0),
    mlp_weight: [num_layers]f32 = @splat(0.0),
    mlp_offset: [num_layers]f32 = @splat(0.0),
    mlp_threshold: [num_layers]f32 = @splat(0.0),
};

pub const Raon1Weights = struct {
    arena: arena_mod.GpuArena = .{},
    pinned_host_embed: ?*anyopaque = null,
    mode: constants.QuantMode = .fp8,
    is_nvfp4: bool = false,

    embed: ?*anyopaque = null, // BF16 [259840, 2560] (GPU or mapped pinned host!)
    final_norm: ?*anyopaque = null, // BF16 [2560]
    unembed: cuda.CLinearWeight = .{}, // BF16, FP8, or native MXFP8 [259840, 2560]

    layers: [num_layers]Raon1LayerWeights = @splat(.{}),
    ablation: Raon1AblationWeights = .{},

    pub fn deinit(self: *Raon1Weights) void {
        _ = cuda.le5090_cuda_device_sync();
        self.arena.deinit();
        if (self.pinned_host_embed) |hp| {
            _ = cuda.le5090_cuda_free_host(hp);
            self.pinned_host_embed = null;
        }
        self.* = .{};
    }

    pub fn estimate_vram_bytes(embed_on_host: bool, mode: constants.QuantMode) u64 {
        const dk: constants.WeightKind = if (mode == .exact) .bf16 else .fp8;
        return compute_total_vram(embed_on_host, dk, false, true);
    }

    pub fn estimate_vram_bytes_ex(embed_on_host: bool, mode: constants.QuantMode, is_nvfp4: bool) u64 {
        const dk: constants.WeightKind = if (is_nvfp4) .nvfp4 else if (mode == .exact) .bf16 else .fp8;
        return compute_total_vram(embed_on_host, dk, is_nvfp4, true);
    }

    pub fn load(
        self: *Raon1Weights,
        model_directory: []const u8,
        embed_on_host: bool,
        ablation_path: []const u8,
        mode: constants.QuantMode,
    ) bool {
        sys.check(model_directory.len > 0);
        sys.check(self.arena.base == null);
        self.mode = mode;

        const t0 = sys.monotonic_ns();
        var sf: safetensors.SafetensorsSet = .{};
        if (!sf.open_dir(model_directory)) {
            sys.eprint("[raon1-weights] Failed to open safetensors in {s}\n", .{model_directory});
            return false;
        }
        defer sf.close_all();

        self.is_nvfp4 = (sf.find("model.layers.1.moe.experts.0.gate_proj.weight_scale_2") != null);
        const dense_kind: constants.WeightKind = if (self.is_nvfp4) .nvfp4 else if (mode == .exact) .bf16 else .fp8;

        var sf_abl: safetensors.SafetensorsFile = .{};
        var has_abl = false;
        if (ablation_path.len > 0 and ablation_path.len < 1024) {
            var pbuf: [1024]u8 = undefined;
            @memcpy(pbuf[0..ablation_path.len], ablation_path);
            pbuf[ablation_path.len] = 0;
            if (sf_abl.open_path(@ptrCast(&pbuf))) {
                has_abl = true;
            } else {
                sys.eprint("[raon1-weights] Warning: failed to open ablation sidecar {s}\n", .{ablation_path});
            }
        }
        defer if (has_abl) sf_abl.close();

        const total_vram = compute_total_vram(embed_on_host, dense_kind, self.is_nvfp4, has_abl);
        self.arena = arena_mod.GpuArena.init(total_vram);

        // Scratch buffer on GPU for BF16 -> FP8 load-time row-wise quantization (only needed for MXFP8 --mode fp8)
        const chunk_rows: u32 = 8192;
        const stage_bytes: usize = @as(usize, chunk_rows) * @as(usize, dense_inter) * 2;
        var d_stage: ?*anyopaque = null;
        if (dense_kind == .fp8) {
            sys.check_cuda(cuda.le5090_cuda_malloc(&d_stage, stage_bytes));
        }
        defer if (d_stage) |p| {
            _ = cuda.le5090_cuda_free(p);
        };

        // 1. Embedding (mapped pinned host or GPU)
        const embed_bytes: usize = @as(usize, vocab_size) * hidden_dim * 2;
        const emb_ref = sf.require("model.embed_tokens.weight");
        if (embed_on_host) {
            sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&self.pinned_host_embed, embed_bytes, 1));
            @memcpy(@as([*]u8, @ptrCast(self.pinned_host_embed.?))[0..embed_bytes], emb_ref.slice()[0..embed_bytes]);
            var dev_ptr: ?*anyopaque = null;
            sys.check_cuda(cuda.le5090_cuda_host_get_device_pointer(&dev_ptr, self.pinned_host_embed.?));
            self.embed = dev_ptr;
        } else {
            self.embed = upload_raw(&self.arena, emb_ref);
        }

        self.final_norm = upload_raw(&self.arena, sf.require("model.norm.weight"));
        if (self.is_nvfp4) {
            // Official KRAFTON/Raon-1-mini-nvfp4 stores lm_head in native MXFP8 (F8_E4M3 + U8 UE8M0 block-32)!
            const lm_d = upload_raw(&self.arena, sf.require("lm_head.weight"));
            const lm_s: [*]u8 = @ptrCast(upload_raw(&self.arena, sf.require("lm_head.weight_scale")));
            self.unembed = .{
                .kind = @intFromEnum(constants.WeightKind.mxfp8),
                .rows = @intCast(vocab_size),
                .cols = @intCast(hidden_dim),
                .data = lm_d,
                .scales = lm_s,
                .global_scale = 1.0,
            };
        } else {
            self.unembed = upload_linear(&self.arena, sf.require("lm_head.weight"), vocab_size, hidden_dim, dense_kind, d_stage, chunk_rows);
        }

        // Temporary host buffer for packing/transposing per-layer small tensors & MoE w13/w2
        const max_w13_d_bytes: usize = if (self.is_nvfp4)
            @as(usize, num_experts) * (2 * moe_inter) * (hidden_dim / 2)
        else
            @as(usize, num_experts) * (2 * moe_inter) * hidden_dim;
        const max_w13_s_bytes: usize = if (self.is_nvfp4)
            @as(usize, num_experts) * (2 * moe_inter) * (hidden_dim / 16)
        else
            @as(usize, num_experts) * (2 * moe_inter) * (hidden_dim / 32);
        const max_w2_d_bytes: usize = if (self.is_nvfp4)
            @as(usize, num_experts) * hidden_dim * (moe_inter / 2)
        else
            @as(usize, num_experts) * hidden_dim * moe_inter;
        const max_w2_s_bytes: usize = if (self.is_nvfp4)
            @as(usize, num_experts) * hidden_dim * (moe_inter / 16)
        else
            @as(usize, num_experts) * hidden_dim * (moe_inter / 32);
        const h_pack_buf = sys.alloc_zeroed(u8, @max(max_w13_d_bytes, 64 * 1024 * 1024));
        defer sys.free_slice(u8, h_pack_buf);
        const h_scale_buf = sys.alloc_zeroed(u8, max_w13_s_bytes);
        defer sys.free_slice(u8, h_scale_buf);
        var h_gscales: [2 * num_experts]f32 = @splat(1.0);

        var rda_i: u32 = 0;
        var mla_i: u32 = 0;
        var nbuf: [256]u8 = undefined;

        var l: u32 = 0;
        while (l < num_layers) : (l += 1) {
            var lw = &self.layers[l];
            lw.is_mla = is_mla_layer(l);
            lw.is_moe = is_moe_layer(l);
            if (lw.is_mla) {
                lw.mla_idx = mla_i;
                mla_i += 1;
            } else {
                lw.rda_idx = rda_i;
                rda_i += 1;
            }

            lw.attn_mhc = load_mhc(&self.arena, &sf, l, "self_attn_raon_mhc", h_pack_buf);
            lw.mlp_mhc = load_mhc(&self.arena, &sf, l, "mlp_raon_mhc", h_pack_buf);
            lw.input_norm = upload_raw(&self.arena, sf.require(fmt(&nbuf, "model.layers.{d}.input_layernorm.weight", .{l})));
            lw.post_attn_norm = upload_raw(&self.arena, sf.require(fmt(&nbuf, "model.layers.{d}.post_attention_layernorm.weight", .{l})));

            if (!lw.is_mla) {
                lw.q_proj = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.q_proj", .{l}), proj_dim, hidden_dim, dense_kind, d_stage, chunk_rows);
                lw.k_proj = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.k_proj", .{l}), proj_dim, hidden_dim, dense_kind, d_stage, chunk_rows);
                lw.v_proj = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.v_proj", .{l}), proj_dim, hidden_dim, dense_kind, d_stage, chunk_rows);
                lw.g_proj = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.g_proj", .{l}), proj_dim, hidden_dim, dense_kind, d_stage, chunk_rows);
                lw.f_a_proj = upload_small_bf16_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.f_a_proj", .{l}), rda_decay_rank, hidden_dim, h_pack_buf);
                lw.f_b_proj = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.f_b_proj", .{l}), proj_dim, rda_decay_rank, dense_kind, d_stage, chunk_rows);
                lw.b_proj = upload_small_bf16_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.b_proj", .{l}), num_heads, hidden_dim, h_pack_buf);
                lw.rda_w_proj = upload_small_bf16_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.rda_w_proj", .{l}), num_heads, hidden_dim, h_pack_buf);
                lw.q_conv_w = upload_bf16_as_f32(&self.arena, sf.require(fmt(&nbuf, "model.layers.{d}.self_attn.q_conv1d.weight", .{l})), proj_dim * 4, h_pack_buf);
                lw.k_conv_w = upload_bf16_as_f32(&self.arena, sf.require(fmt(&nbuf, "model.layers.{d}.self_attn.k_conv1d.weight", .{l})), proj_dim * 4, h_pack_buf);
                lw.v_conv_w = upload_bf16_as_f32(&self.arena, sf.require(fmt(&nbuf, "model.layers.{d}.self_attn.v_conv1d.weight", .{l})), proj_dim * 4, h_pack_buf);
                lw.a_log = @ptrCast(@alignCast(upload_raw(&self.arena, sf.require(fmt(&nbuf, "model.layers.{d}.self_attn.A_log", .{l})))));
                lw.dt_bias = @ptrCast(@alignCast(upload_raw(&self.arena, sf.require(fmt(&nbuf, "model.layers.{d}.self_attn.dt_bias", .{l})))));
                lw.o_norm = upload_raw(&self.arena, sf.require(fmt(&nbuf, "model.layers.{d}.self_attn.o_norm.weight", .{l})));
                lw.o_proj = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.o_proj", .{l}), hidden_dim, proj_dim, dense_kind, d_stage, chunk_rows);
            } else {
                lw.q_a_proj = upload_small_bf16_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.q_a_proj", .{l}), q_lora_rank, hidden_dim, h_pack_buf);
                lw.q_a_norm = upload_raw(&self.arena, sf.require(fmt(&nbuf, "model.layers.{d}.self_attn.q_a_layernorm.weight", .{l})));
                lw.q_b_proj = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.q_b_proj", .{l}), num_heads * q_head_dim, q_lora_rank, dense_kind, d_stage, chunk_rows);
                lw.kv_a_proj = upload_small_bf16_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.kv_a_proj_with_mqa", .{l}), mla_lat_stride, hidden_dim, h_pack_buf);
                lw.kv_a_norm = upload_raw(&self.arena, sf.require(fmt(&nbuf, "model.layers.{d}.self_attn.kv_a_layernorm.weight", .{l})));
                lw.g_proj = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.g_proj", .{l}), proj_dim, hidden_dim, dense_kind, d_stage, chunk_rows);
                lw.o_proj = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.self_attn.o_proj", .{l}), hidden_dim, proj_dim, dense_kind, d_stage, chunk_rows);

                // Split kv_b_proj [40, 256, 512] BF16 -> W_UK_T [40, 512, 128] & W_UV [40, 128, 512]
                const kvb_ref = sf.require(fmt(&nbuf, "model.layers.{d}.self_attn.kv_b_proj.weight", .{l}));
                const kvb_u16: [*]const u16 = @ptrCast(@alignCast(kvb_ref.slice().ptr));
                const half_bytes: usize = @as(usize, num_heads) * qk_nope_dim * kv_lora_rank * 2;
                const uk_t_u16: [*]u16 = @ptrCast(@alignCast(h_pack_buf.ptr));
                const uv_u16: [*]u16 = @ptrCast(@alignCast(h_pack_buf[half_bytes..].ptr));
                var h: usize = 0;
                while (h < num_heads) : (h += 1) {
                    const h_src = kvb_u16 + h * (qk_nope_dim + v_head_dim) * kv_lora_rank;
                    const uk_dst = uk_t_u16 + h * kv_lora_rank * qk_nope_dim;
                    const uv_dst = uv_u16 + h * v_head_dim * kv_lora_rank;
                    var r: usize = 0;
                    while (r < qk_nope_dim) : (r += 1) {
                        var c: usize = 0;
                        while (c < kv_lora_rank) : (c += 1) {
                            uk_dst[c * qk_nope_dim + r] = h_src[r * kv_lora_rank + c];
                        }
                    }
                    const uv_src = h_src + qk_nope_dim * kv_lora_rank;
                    @memcpy(uv_dst[0 .. v_head_dim * kv_lora_rank], uv_src[0 .. v_head_dim * kv_lora_rank]);
                }
                lw.w_uk_t = self.arena.alloc_raw(half_bytes);
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(lw.w_uk_t.?, @ptrCast(uk_t_u16), half_bytes));
                lw.w_uv = self.arena.alloc_raw(half_bytes);
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(lw.w_uv.?, @ptrCast(uv_u16), half_bytes));
            }

            if (!lw.is_moe) {
                lw.mlp_gate = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.mlp.gate_proj", .{l}), dense_inter, hidden_dim, dense_kind, d_stage, chunk_rows);
                lw.mlp_up = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.mlp.up_proj", .{l}), dense_inter, hidden_dim, dense_kind, d_stage, chunk_rows);
                lw.mlp_down = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.mlp.down_proj", .{l}), hidden_dim, dense_inter, dense_kind, d_stage, chunk_rows);
            } else {
                lw.router_w = upload_raw(&self.arena, sf.require(fmt(&nbuf, "model.layers.{d}.moe.gate.weight", .{l})));
                lw.router_bias = @ptrCast(@alignCast(upload_raw(&self.arena, sf.require(fmt(&nbuf, "model.layers.{d}.moe.gate.e_score_correction_bias", .{l})))));
                lw.shared_gate = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.moe.shared_experts.gate_proj", .{l}), moe_inter, hidden_dim, dense_kind, d_stage, chunk_rows);
                lw.shared_up = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.moe.shared_experts.up_proj", .{l}), moe_inter, hidden_dim, dense_kind, d_stage, chunk_rows);
                lw.shared_down = upload_linear_auto(&self.arena, &sf, fmt(&nbuf, "model.layers.{d}.moe.shared_experts.down_proj", .{l}), hidden_dim, moe_inter, dense_kind, d_stage, chunk_rows);

                if (is_steering_layer(l)) {
                    if (sf.find(fmt(&nbuf, "model.layers.{d}.moe.reasoning_effort_steering", .{l}))) |sref| {
                        lw.steer_vec = @ptrCast(@alignCast(upload_raw(&self.arena, sref)));
                    }
                }

                if (self.is_nvfp4) {
                    // Pack 128 NVFP4 experts: interleaved w13 [128, 2176, H/2] + scales [128, 2176, H/16] + gscales [256]
                    const row_d: usize = hidden_dim / 2;
                    const row_s: usize = hidden_dim / 16;
                    const exp_w13_d: usize = (2 * moe_inter) * row_d;
                    const exp_w13_s: usize = (2 * moe_inter) * row_s;
                    var e: u32 = 0;
                    while (e < num_experts) : (e += 1) {
                        const gd = sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.gate_proj.weight", .{ l, e })).slice();
                        const gs = sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.gate_proj.weight_scale", .{ l, e })).slice();
                        const ud = sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.up_proj.weight", .{ l, e })).slice();
                        const us = sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.up_proj.weight_scale", .{ l, e })).slice();
                        h_gscales[2 * e] = read_bf16_scalar(sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.gate_proj.weight_scale_2", .{ l, e })));
                        h_gscales[2 * e + 1] = read_bf16_scalar(sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.up_proj.weight_scale_2", .{ l, e })));
                        const d_dst = h_pack_buf[@as(usize, e) * exp_w13_d ..];
                        const s_dst = h_scale_buf[@as(usize, e) * exp_w13_s ..];
                        var j: usize = 0;
                        while (j < moe_inter) : (j += 1) {
                            @memcpy(d_dst[(2 * j) * row_d .. (2 * j + 1) * row_d], gd[j * row_d .. (j + 1) * row_d]);
                            @memcpy(d_dst[(2 * j + 1) * row_d .. (2 * j + 2) * row_d], ud[j * row_d .. (j + 1) * row_d]);
                            @memcpy(s_dst[(2 * j) * row_s .. (2 * j + 1) * row_s], gs[j * row_s .. (j + 1) * row_s]);
                            @memcpy(s_dst[(2 * j + 1) * row_s .. (2 * j + 2) * row_s], us[j * row_s .. (j + 1) * row_s]);
                        }
                    }
                    lw.w13_data = self.arena.alloc_raw(max_w13_d_bytes);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(lw.w13_data.?, @ptrCast(h_pack_buf.ptr), max_w13_d_bytes));
                    lw.w13_scale = @ptrCast(self.arena.alloc_raw(max_w13_s_bytes));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(lw.w13_scale.?), @ptrCast(h_scale_buf.ptr), max_w13_s_bytes));
                    lw.w13_gscales = @ptrCast(@alignCast(self.arena.alloc_raw(2 * num_experts * 4)));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(lw.w13_gscales.?), @ptrCast(&h_gscales), 2 * num_experts * 4));

                    // Pack 128 NVFP4 experts w2 [128, 2560, 544] + scales [128, 2560, 68] + gscales [128]
                    const exp_w2_d: usize = hidden_dim * (moe_inter / 2);
                    const exp_w2_s: usize = hidden_dim * (moe_inter / 16);
                    e = 0;
                    while (e < num_experts) : (e += 1) {
                        const dd = sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.down_proj.weight", .{ l, e })).slice();
                        const ds = sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.down_proj.weight_scale", .{ l, e })).slice();
                        h_gscales[e] = read_bf16_scalar(sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.down_proj.weight_scale_2", .{ l, e })));
                        @memcpy(h_pack_buf[@as(usize, e) * exp_w2_d .. (@as(usize, e) + 1) * exp_w2_d], dd[0..exp_w2_d]);
                        @memcpy(h_scale_buf[@as(usize, e) * exp_w2_s .. (@as(usize, e) + 1) * exp_w2_s], ds[0..exp_w2_s]);
                    }
                    lw.w2_data = self.arena.alloc_raw(max_w2_d_bytes);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(lw.w2_data.?, @ptrCast(h_pack_buf.ptr), max_w2_d_bytes));
                    lw.w2_scale = @ptrCast(self.arena.alloc_raw(max_w2_s_bytes));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(lw.w2_scale.?), @ptrCast(h_scale_buf.ptr), max_w2_s_bytes));
                    lw.w2_gscales = @ptrCast(@alignCast(self.arena.alloc_raw(num_experts * 4)));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(lw.w2_gscales.?), @ptrCast(&h_gscales), num_experts * 4));
                } else {
                    // Pack 128 MXFP8 experts: interleaved w13 [128, 2176, 2560] & scales [128, 2176, 80]
                    const exp_w13_d: usize = (2 * moe_inter) * hidden_dim;
                    const exp_w13_s: usize = (2 * moe_inter) * (hidden_dim / 32);
                    const row_s: usize = hidden_dim / 32;
                    var e: u32 = 0;
                    while (e < num_experts) : (e += 1) {
                        const gd = sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.gate_proj.weight", .{ l, e })).slice();
                        const gs = sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.gate_proj.weight_scale_inv", .{ l, e })).slice();
                        const ud = sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.up_proj.weight", .{ l, e })).slice();
                        const us = sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.up_proj.weight_scale_inv", .{ l, e })).slice();
                        const d_dst = h_pack_buf[@as(usize, e) * exp_w13_d ..];
                        const s_dst = h_scale_buf[@as(usize, e) * exp_w13_s ..];
                        var j: usize = 0;
                        while (j < moe_inter) : (j += 1) {
                            @memcpy(d_dst[(2 * j) * hidden_dim .. (2 * j + 1) * hidden_dim], gd[j * hidden_dim .. (j + 1) * hidden_dim]);
                            @memcpy(d_dst[(2 * j + 1) * hidden_dim .. (2 * j + 2) * hidden_dim], ud[j * hidden_dim .. (j + 1) * hidden_dim]);
                            @memcpy(s_dst[(2 * j) * row_s .. (2 * j + 1) * row_s], gs[j * row_s .. (j + 1) * row_s]);
                            @memcpy(s_dst[(2 * j + 1) * row_s .. (2 * j + 2) * row_s], us[j * row_s .. (j + 1) * row_s]);
                        }
                    }
                    lw.w13_data = self.arena.alloc_raw(max_w13_d_bytes);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(lw.w13_data.?, @ptrCast(h_pack_buf.ptr), max_w13_d_bytes));
                    lw.w13_scale = @ptrCast(self.arena.alloc_raw(max_w13_s_bytes));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(lw.w13_scale.?), @ptrCast(h_scale_buf.ptr), max_w13_s_bytes));

                    // Pack 128 MXFP8 experts w2 [128, 2560, 1088] & scales [128, 2560, 34]
                    const exp_w2_d: usize = hidden_dim * moe_inter;
                    const exp_w2_s: usize = hidden_dim * (moe_inter / 32);
                    e = 0;
                    while (e < num_experts) : (e += 1) {
                        const dd = sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.down_proj.weight", .{ l, e })).slice();
                        const ds = sf.require(fmt(&nbuf, "model.layers.{d}.moe.experts.{d}.down_proj.weight_scale_inv", .{ l, e })).slice();
                        @memcpy(h_pack_buf[@as(usize, e) * exp_w2_d .. (@as(usize, e) + 1) * exp_w2_d], dd[0..exp_w2_d]);
                        @memcpy(h_scale_buf[@as(usize, e) * exp_w2_s .. (@as(usize, e) + 1) * exp_w2_s], ds[0..exp_w2_s]);
                    }
                    lw.w2_data = self.arena.alloc_raw(max_w2_d_bytes);
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(lw.w2_data.?, @ptrCast(h_pack_buf.ptr), max_w2_d_bytes));
                    lw.w2_scale = @ptrCast(self.arena.alloc_raw(max_w2_s_bytes));
                    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(lw.w2_scale.?), @ptrCast(h_scale_buf.ptr), max_w2_s_bytes));
                }
            }
        }

        if (has_abl) {
            self.load_ablation(&sf_abl);
        }

        sys.check_cuda(cuda.le5090_cuda_device_sync());
        const sec = @as(f64, @floatFromInt(sys.monotonic_ns() - t0)) / 1e9;
        sys.print("[raon1-weights] Loaded 25L Raon-1-mini in {d:.2}s (quant={s}, VRAM={d:.2} GiB, embed={s}, ablation={s})\n", .{
            sec,
            if (self.is_nvfp4) "nvfp4" else if (mode == .fp8) "mxfp8+fp8" else "mxfp8+bf16",
            @as(f64, @floatFromInt(self.arena.used)) / (1024.0 * 1024.0 * 1024.0),
            if (embed_on_host) "HOST" else "GPU",
            if (self.ablation.active) "ON" else "OFF",
        });
        return true;
    }

    fn load_ablation(self: *Raon1Weights, sf: *const safetensors.SafetensorsFile) void {
        const dir_bytes: usize = @as(usize, num_layers) * hidden_dim * 4;
        const a_dir_m = sf.find("attn_dirs") orelse return;
        const m_dir_m = sf.find("mlp_dirs") orelse return;
        const a_w_m = sf.find("attn_weight") orelse return;
        const a_o_m = sf.find("attn_offset") orelse return;
        const m_w_m = sf.find("mlp_weight") orelse return;
        const m_o_m = sf.find("mlp_offset") orelse return;

        self.ablation.attn_dirs = @ptrCast(@alignCast(self.arena.alloc_raw(dir_bytes)));
        self.ablation.mlp_dirs = @ptrCast(@alignCast(self.arena.alloc_raw(dir_bytes)));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(self.ablation.attn_dirs.?), sf.ptr_of(a_dir_m), dir_bytes));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(self.ablation.mlp_dirs.?), sf.ptr_of(m_dir_m), dir_bytes));

        @memcpy(std.mem.sliceAsBytes(&self.ablation.attn_weight), sf.slice(a_w_m)[0 .. num_layers * 4]);
        @memcpy(std.mem.sliceAsBytes(&self.ablation.attn_offset), sf.slice(a_o_m)[0 .. num_layers * 4]);
        @memcpy(std.mem.sliceAsBytes(&self.ablation.mlp_weight), sf.slice(m_w_m)[0 .. num_layers * 4]);
        @memcpy(std.mem.sliceAsBytes(&self.ablation.mlp_offset), sf.slice(m_o_m)[0 .. num_layers * 4]);

        if (sf.find("attn_det")) |ad_m| {
            if (sf.find("mlp_det")) |md_m| {
                self.ablation.attn_det = @ptrCast(@alignCast(self.arena.alloc_raw(dir_bytes)));
                self.ablation.mlp_det = @ptrCast(@alignCast(self.arena.alloc_raw(dir_bytes)));
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(self.ablation.attn_det.?), sf.ptr_of(ad_m), dir_bytes));
                sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(self.ablation.mlp_det.?), sf.ptr_of(md_m), dir_bytes));
                if (sf.find("attn_threshold")) |at_m| @memcpy(std.mem.sliceAsBytes(&self.ablation.attn_threshold), sf.slice(at_m)[0 .. num_layers * 4]);
                if (sf.find("mlp_threshold")) |mt_m| @memcpy(std.mem.sliceAsBytes(&self.ablation.mlp_threshold), sf.slice(mt_m)[0 .. num_layers * 4]);
                self.ablation.has_detectors = true;
            }
        }
        self.ablation.active = true;
    }
};

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, f, args) catch @panic("name fmt overflow");
}

inline fn bf16_to_f32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn read_bf16_scalar(ref: safetensors.TensorRef) f32 {
    const s = ref.slice();
    if (s.len == 4) return @bitCast(std.mem.readInt(u32, s[0..4], .little));
    return bf16_to_f32(std.mem.readInt(u16, s[0..2], .little));
}

fn read_bf16_vec(ref: safetensors.TensorRef, dst: []f32) void {
    const s = ref.slice();
    if (s.len == dst.len * 4) {
        @memcpy(std.mem.sliceAsBytes(dst), s[0 .. dst.len * 4]);
        return;
    }
    var i: usize = 0;
    while (i < dst.len) : (i += 1) {
        dst[i] = bf16_to_f32(std.mem.readInt(u16, s[i * 2 ..][0..2], .little));
    }
}

fn load_mhc(
    arena: *arena_mod.GpuArena,
    sf: *const safetensors.SafetensorsSet,
    l: u32,
    site: []const u8,
    scratch: []u8,
) RaonMHCWeights {
    var nb: [256]u8 = undefined;
    var out: RaonMHCWeights = .{};

    // Concatenate phi_pre[4,10240] + phi_post[4,10240] + res.phi_z[9,10240] -> [17,10240] BF16
    const p_pre = sf.require(fmt(&nb, "model.layers.{d}.{s}.phi_pre", .{ l, site })).slice();
    const p_post = sf.require(fmt(&nb, "model.layers.{d}.{s}.phi_post", .{ l, site })).slice();
    const p_z = sf.require(fmt(&nb, "model.layers.{d}.{s}.res.phi_z", .{ l, site })).slice();
    const phi_bytes: usize = 17 * @as(usize, stream_dim) * 2;
    @memcpy(scratch[0..p_pre.len], p_pre);
    @memcpy(scratch[p_pre.len .. p_pre.len + p_post.len], p_post);
    @memcpy(scratch[p_pre.len + p_post.len .. phi_bytes], p_z);
    out.phi_cat = arena.alloc_raw(phi_bytes);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(out.phi_cat.?, @ptrCast(scratch.ptr), phi_bytes));

    var params: [21]f32 = undefined;
    params[0] = read_bf16_scalar(sf.require(fmt(&nb, "model.layers.{d}.{s}.alpha_pre", .{ l, site })));
    params[1] = read_bf16_scalar(sf.require(fmt(&nb, "model.layers.{d}.{s}.alpha_post", .{ l, site })));
    params[2] = read_bf16_scalar(sf.require(fmt(&nb, "model.layers.{d}.{s}.res.alpha_z", .{ l, site })));
    params[3] = read_bf16_scalar(sf.require(fmt(&nb, "model.layers.{d}.{s}.res.eta", .{ l, site })));
    read_bf16_vec(sf.require(fmt(&nb, "model.layers.{d}.{s}.b_pre", .{ l, site })), params[4..8]);
    read_bf16_vec(sf.require(fmt(&nb, "model.layers.{d}.{s}.b_post", .{ l, site })), params[8..12]);
    read_bf16_vec(sf.require(fmt(&nb, "model.layers.{d}.{s}.res.b_z", .{ l, site })), params[12..21]);
    out.params = @ptrCast(@alignCast(arena.alloc_raw(21 * 4)));
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.params.?), @ptrCast(&params), 21 * 4));
    return out;
}

fn upload_raw(arena: *arena_mod.GpuArena, ref: safetensors.TensorRef) *anyopaque {
    const s = ref.slice();
    const dst = arena.alloc_raw(s.len);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dst, @ptrCast(s.ptr), s.len));
    return dst;
}

fn upload_bf16_as_f32(arena: *arena_mod.GpuArena, ref: safetensors.TensorRef, count: usize, scratch: []u8) [*]f32 {
    const dst_f32: [*]f32 = @ptrCast(@alignCast(scratch.ptr));
    read_bf16_vec(ref, dst_f32[0..count]);
    const gpu = arena.alloc_raw(count * 4);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(gpu, @ptrCast(dst_f32), count * 4));
    return @ptrCast(@alignCast(gpu));
}

fn upload_linear(
    arena: *arena_mod.GpuArena,
    ref: safetensors.TensorRef,
    rows: u32,
    cols: u32,
    kind: constants.WeightKind,
    d_stage: ?*anyopaque,
    chunk_rows: u32,
) cuda.CLinearWeight {
    const s = ref.slice();
    if (kind == .bf16) {
        const bytes: usize = @as(usize, rows) * cols * 2;
        const dst = arena.alloc_raw(bytes);
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dst, @ptrCast(s.ptr), bytes));
        return .{ .kind = 0, .rows = @intCast(rows), .cols = @intCast(cols), .data = dst };
    }
    // Row-wise FP8 E4M3 quantization on GPU in row chunks
    const fp8_bytes: usize = @as(usize, rows) * cols;
    const sc_bytes: usize = @as(usize, rows) * 4;
    const d_fp8: [*]u8 = @ptrCast(arena.alloc_raw(fp8_bytes));
    const d_sc: [*]f32 = @ptrCast(@alignCast(arena.alloc_raw(sc_bytes)));
    var r0: u32 = 0;
    while (r0 < rows) {
        const cnt: u32 = @min(chunk_rows, rows - r0);
        const src_off: usize = @as(usize, r0) * cols * 2;
        const src_bytes: usize = @as(usize, cnt) * cols * 2;
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(d_stage.?, @ptrCast(s[src_off..].ptr), src_bytes));
        cuda.qwen38_bf16_to_fp8_rowwise(
            d_stage.?,
            @ptrCast(d_fp8 + @as(usize, r0) * cols),
            d_sc + r0,
            @intCast(cnt),
            @intCast(cols),
        );
        r0 += cnt;
    }
    return .{
        .kind = 1,
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .data = @ptrCast(d_fp8),
        .row_scales = d_sc,
    };
}

inline fn e4m3_to_f32(b: u8) f32 {
    const sign: f32 = if ((b & 0x80) != 0) -1.0 else 1.0;
    const exp: u32 = (b >> 3) & 0xF;
    const mant: u32 = b & 0x7;
    if (exp == 0) {
        return sign * (@as(f32, @floatFromInt(mant)) / 8.0) * std.math.ldexp(@as(f32, 1.0), -6);
    }
    return sign * (1.0 + @as(f32, @floatFromInt(mant)) / 8.0) * std.math.ldexp(@as(f32, 1.0), @as(i32, @intCast(exp)) - 7);
}

inline fn f32_to_bf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    const r: u32 = u +% 0x7FFF +% ((u >> 16) & 1);
    return @intCast(r >> 16);
}

fn upload_small_bf16_auto(
    arena: *arena_mod.GpuArena,
    sf: *const safetensors.SafetensorsSet,
    prefix: []const u8,
    rows: u32,
    cols: u32,
    scratch: []u8,
) *anyopaque {
    var kb: [256]u8 = undefined;
    const w_ref = sf.require(fmt(&kb, "{s}.weight", .{prefix}));
    if (sf.find(fmt(&kb, "{s}.weight_scale_2", .{prefix}))) |s2_ref| {
        const sc_ref = sf.require(fmt(&kb, "{s}.weight_scale", .{prefix}));
        const gscale = read_bf16_scalar(s2_ref);
        const w_bytes = w_ref.slice();
        const sc_bytes = sc_ref.slice();
        const dst_u16: [*]u16 = @ptrCast(@alignCast(scratch.ptr));
        const e2m1_lut = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
        const n_blocks: usize = @as(usize, rows) * (cols / 16);
        var bi: usize = 0;
        while (bi < n_blocks) : (bi += 1) {
            const sc = e4m3_to_f32(sc_bytes[bi]) * gscale;
            const wb = w_bytes[bi * 8 ..][0..8];
            const out = dst_u16 + bi * 16;
            var j: usize = 0;
            while (j < 8) : (j += 1) {
                const byte = wb[j];
                const lo = byte & 0xF;
                const hi = byte >> 4;
                const v0 = (if ((lo & 8) != 0) -e2m1_lut[lo & 7] else e2m1_lut[lo & 7]) * sc;
                const v1 = (if ((hi & 8) != 0) -e2m1_lut[hi & 7] else e2m1_lut[hi & 7]) * sc;
                out[2 * j] = f32_to_bf16(v0);
                out[2 * j + 1] = f32_to_bf16(v1);
            }
        }
        const total_b: usize = @as(usize, rows) * cols * 2;
        const dst = arena.alloc_raw(total_b);
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dst, @ptrCast(dst_u16), total_b));
        return dst;
    }
    return upload_raw(arena, w_ref);
}

fn upload_linear_auto(
    arena: *arena_mod.GpuArena,
    sf: *const safetensors.SafetensorsSet,
    prefix: []const u8,
    rows: u32,
    cols: u32,
    kind: constants.WeightKind,
    d_stage: ?*anyopaque,
    chunk_rows: u32,
) cuda.CLinearWeight {
    var kb: [256]u8 = undefined;
    const w_ref = sf.require(fmt(&kb, "{s}.weight", .{prefix}));
    if (kind == .nvfp4) {
        const sc_ref = sf.require(fmt(&kb, "{s}.weight_scale", .{prefix}));
        const s2_ref = sf.require(fmt(&kb, "{s}.weight_scale_2", .{prefix}));
        const data_ptr = upload_raw(arena, w_ref);
        const scales_ptr: [*]u8 = @ptrCast(upload_raw(arena, sc_ref));
        return .{
            .kind = @intFromEnum(constants.WeightKind.nvfp4),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .data = data_ptr,
            .scales = scales_ptr,
            .global_scale = read_bf16_scalar(s2_ref),
        };
    }
    return upload_linear(arena, w_ref, rows, cols, kind, d_stage, chunk_rows);
}

inline fn align256(n: u64) u64 {
    return (n + 255) & ~@as(u64, 255);
}

inline fn lin_bytes(rows: u32, cols: u32, kind: constants.WeightKind) u64 {
    if (kind == .bf16) return align256(@as(u64, rows) * cols * 2);
    if (kind == .nvfp4) return align256(@as(u64, rows) * (cols / 2)) + align256(@as(u64, rows) * (cols / 16));
    return align256(@as(u64, rows) * cols) + align256(@as(u64, rows) * 4);
}

fn compute_total_vram(embed_on_host: bool, dk: constants.WeightKind, is_nvfp4: bool, has_abl: bool) u64 {
    var tot: u64 = 0;
    if (!embed_on_host) tot += align256(@as(u64, vocab_size) * hidden_dim * 2);
    tot += align256(@as(u64, hidden_dim) * 2); // final_norm
    if (is_nvfp4) {
        tot += align256(@as(u64, vocab_size) * hidden_dim) + align256(@as(u64, vocab_size) * (hidden_dim / 32)); // native MXFP8 lm_head
    } else {
        tot += lin_bytes(vocab_size, hidden_dim, dk); // unembed
    }

    var l: u32 = 0;
    while (l < num_layers) : (l += 1) {
        // 2x Raon_mHC + 2x LayerNorm
        tot += 2 * (align256(17 * @as(u64, stream_dim) * 2) + align256(21 * 4));
        tot += 2 * align256(@as(u64, hidden_dim) * 2);

        if (!is_mla_layer(l)) {
            tot += 4 * lin_bytes(proj_dim, hidden_dim, dk); // q,k,v,g
            tot += align256(@as(u64, rda_decay_rank) * hidden_dim * 2); // f_a
            tot += lin_bytes(proj_dim, rda_decay_rank, dk); // f_b
            tot += 2 * align256(@as(u64, num_heads) * hidden_dim * 2); // b, rda_w
            tot += 3 * align256(@as(u64, proj_dim) * 4 * 4); // q,k,v conv_w F32
            tot += align256(@as(u64, num_heads) * 4); // A_log
            tot += align256(@as(u64, proj_dim) * 4); // dt_bias
            tot += align256(@as(u64, head_dim) * 2); // o_norm
            tot += lin_bytes(hidden_dim, proj_dim, dk); // o_proj
        } else {
            tot += align256(@as(u64, q_lora_rank) * hidden_dim * 2); // q_a
            tot += align256(@as(u64, q_lora_rank) * 2); // q_a_norm
            tot += lin_bytes(num_heads * q_head_dim, q_lora_rank, dk); // q_b
            tot += align256(@as(u64, mla_lat_stride) * hidden_dim * 2); // kv_a
            tot += align256(@as(u64, kv_lora_rank) * 2); // kv_a_norm
            tot += lin_bytes(proj_dim, hidden_dim, dk); // g_proj
            tot += lin_bytes(hidden_dim, proj_dim, dk); // o_proj
            tot += 2 * align256(@as(u64, num_heads) * qk_nope_dim * kv_lora_rank * 2); // w_uk_t + w_uv
        }

        if (!is_moe_layer(l)) {
            tot += 2 * lin_bytes(dense_inter, hidden_dim, dk);
            tot += lin_bytes(hidden_dim, dense_inter, dk);
        } else {
            tot += align256(@as(u64, num_experts) * hidden_dim * 2); // router_w
            tot += align256(@as(u64, num_experts) * 4); // router_bias
            tot += 2 * lin_bytes(moe_inter, hidden_dim, dk); // shared gate, up
            tot += lin_bytes(hidden_dim, moe_inter, dk); // shared down
            if (is_steering_layer(l)) tot += align256(@as(u64, hidden_dim) * 4);
            if (is_nvfp4) {
                tot += align256(@as(u64, num_experts) * (2 * moe_inter) * (hidden_dim / 2)); // w13_data
                tot += align256(@as(u64, num_experts) * (2 * moe_inter) * (hidden_dim / 16)); // w13_scale
                tot += align256(@as(u64, 2 * num_experts) * 4); // w13_gscales
                tot += align256(@as(u64, num_experts) * hidden_dim * (moe_inter / 2)); // w2_data
                tot += align256(@as(u64, num_experts) * hidden_dim * (moe_inter / 16)); // w2_scale
                tot += align256(@as(u64, num_experts) * 4); // w2_gscales
            } else {
                tot += align256(@as(u64, num_experts) * (2 * moe_inter) * hidden_dim); // w13_data
                tot += align256(@as(u64, num_experts) * (2 * moe_inter) * (hidden_dim / 32)); // w13_scale
                tot += align256(@as(u64, num_experts) * hidden_dim * moe_inter); // w2_data
                tot += align256(@as(u64, num_experts) * hidden_dim * (moe_inter / 32)); // w2_scale
            }
        }
    }

    if (has_abl) {
        tot += 4 * align256(@as(u64, num_layers) * hidden_dim * 4);
    }
    return tot + 4096;
}

// Two-pass Qwen3.8-27B (nvidia/Qwen3.8-27B-NVFP4) VRAM Weights Loader for llm-engine-5090.
// Loads all 64 layers (48 Gated DeltaNet FP8 + 16 Full Gated Attn FP8 + 64 Dense MLP NVFP4),
// NVFP4 LM Head, BF16 Embed (GPU or pinned host RAM), and optional 64-layer Fisher-LDA
// runtime ablation sidecar (~5.2 MB) into ONE contiguous GpuArena.

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const safetensors = @import("safetensors.zig");
const sys = @import("sys.zig");
const arena_mod = @import("arena.zig");

pub const hidden_dim: u32 = 5120;
pub const intermediate_dim: u32 = 17408;
pub const layer_count: u32 = 64;
pub const full_attn_interval: u32 = 4;
pub const full_layer_count: u32 = 16;
pub const gdn_layer_count: u32 = 48;
pub const vocab_size: u32 = 248320;

pub const num_heads: u32 = 24;
pub const num_kv_heads: u32 = 4;
pub const head_dim: u32 = 256;
pub const q_dim: u32 = num_heads * head_dim; // 6144
pub const qg_dim: u32 = q_dim * 2; // 12288
pub const kv_dim: u32 = num_kv_heads * head_dim; // 1024

pub const gdn_num_k_heads: u32 = 16;
pub const gdn_num_v_heads: u32 = 48;
pub const gdn_head_dim: u32 = 128;
pub const gdn_key_dim: u32 = gdn_num_k_heads * gdn_head_dim; // 2048
pub const gdn_val_dim: u32 = gdn_num_v_heads * gdn_head_dim; // 6144
pub const gdn_conv_dim: u32 = gdn_key_dim * 2 + gdn_val_dim; // 10240
pub const gdn_conv_k: u32 = 4;

pub const kv_q4_groups_per_head: u32 = head_dim / 32; // 8
pub const kv_q4_scales_per_tok: u32 = num_kv_heads * kv_q4_groups_per_head * 2; // 64 halfs
pub const kv_split_k: u32 = 64;
pub const lm_head_blocks: u32 = 1024;

// Contiguous 256B-aligned offloaded MLP blob layout (143.4 MiB/layer -> single PCIe H2D DMA burst!)
pub const mlp_data_bytes: u64 = (@as(u64, intermediate_dim) * (hidden_dim / 2) + 255) & ~@as(u64, 255);
pub const mlp_scale_bytes: u64 = (@as(u64, intermediate_dim) * (hidden_dim / 16) + 255) & ~@as(u64, 255);
pub const mlp_blob_off_gate_d: u64 = 0;
pub const mlp_blob_off_gate_s: u64 = mlp_blob_off_gate_d + mlp_data_bytes;
pub const mlp_blob_off_up_d: u64 = mlp_blob_off_gate_s + mlp_scale_bytes;
pub const mlp_blob_off_up_s: u64 = mlp_blob_off_up_d + mlp_data_bytes;
pub const mlp_blob_off_down_d: u64 = mlp_blob_off_up_s + mlp_scale_bytes;
pub const mlp_blob_off_down_s: u64 = mlp_blob_off_down_d + mlp_data_bytes;
pub const mlp_blob_bytes: u64 = mlp_blob_off_down_s + mlp_scale_bytes;

pub inline fn is_full_attn_layer(layer_idx: u32) bool {
    return (layer_idx % full_attn_interval) == (full_attn_interval - 1);
}

pub const Qwen38LayerWeights = struct {
    is_full_attn: bool = false,
    sub_idx: u32 = 0, // 0..15 for full_attn, 0..47 for linear_attn

    input_norm: ?*anyopaque = null, // BF16 [5120]
    post_norm: ?*anyopaque = null, // BF16 [5120]

    // Gated DeltaNet weights (is_full_attn == false)
    in_proj_qkv: cuda.CLinearWeight = .{}, // FP8 [10240, 5120]
    in_proj_z: cuda.CLinearWeight = .{}, // FP8 [6144, 5120]
    in_proj_a: ?*anyopaque = null, // BF16 [48, 5120]
    in_proj_b: ?*anyopaque = null, // BF16 [48, 5120]
    conv1d_w: ?[*]f32 = null, // F32 [10240 * 4]
    a_log: ?[*]f32 = null, // F32 [48]
    dt_bias: ?[*]f32 = null, // F32 [48]
    gdn_norm: ?[*]f32 = null, // F32 [128]
    out_proj: cuda.CLinearWeight = .{}, // FP8 [5120, 6144]

    // Full Gated Attention weights (is_full_attn == true)
    q_proj: cuda.CLinearWeight = .{}, // FP8 [12288, 5120]
    k_proj: cuda.CLinearWeight = .{}, // FP8 [1024, 5120]
    v_proj: cuda.CLinearWeight = .{}, // FP8 [1024, 5120]
    o_proj: cuda.CLinearWeight = .{}, // FP8 [5120, 6144]
    q_norm: ?*anyopaque = null, // BF16 [256]
    k_norm: ?*anyopaque = null, // BF16 [256]

    // Dense MLP weights (all 64 layers, NVFP4)
    is_offloaded: bool = false,
    host_mlp_blob: ?*anyopaque = null, // pinned host blob [mlp_blob_bytes] for async copy-stream prefetch
    gate_proj: cuda.CLinearWeight = .{}, // NVFP4 [17408, 5120]
    up_proj: cuda.CLinearWeight = .{}, // NVFP4 [17408, 5120]
    down_proj: cuda.CLinearWeight = .{}, // NVFP4 [5120, 17408]
};

pub const Qwen38AblationWeights = struct {
    active: bool = false,
    has_detectors: bool = false,
    attn_dirs: ?[*]f32 = null, // [64 * 5120]
    mlp_dirs: ?[*]f32 = null, // [64 * 5120]
    attn_det: ?[*]f32 = null, // [64 * 5120]
    mlp_det: ?[*]f32 = null, // [64 * 5120]
    attn_params: ?[*]f32 = null, // [64 * 4] {w, offset, floor, threshold}
    mlp_params: ?[*]f32 = null, // [64 * 4]
    attn_nonzero: [layer_count]bool = @splat(false),
    mlp_nonzero: [layer_count]bool = @splat(false),
};

pub const Qwen38MtpWeights = struct {
    has_mtp: bool = false,
    pre_fc_norm_emb: ?*anyopaque = null, // BF16 [5120] zero-centered
    pre_fc_norm_hid: ?*anyopaque = null, // BF16 [5120] zero-centered
    norm: ?*anyopaque = null, // BF16 [5120] zero-centered
    fc: cuda.CLinearWeight = .{}, // FP8 [5120, 10240] (quantized from BF16 at load time)

    input_norm: ?*anyopaque = null, // BF16 [5120]
    post_norm: ?*anyopaque = null, // BF16 [5120]
    q_norm: ?*anyopaque = null, // BF16 [256]
    k_norm: ?*anyopaque = null, // BF16 [256]
    q_proj: cuda.CLinearWeight = .{}, // FP8 [12288, 5120]
    k_proj: cuda.CLinearWeight = .{}, // FP8 [1024, 5120]
    v_proj: cuda.CLinearWeight = .{}, // FP8 [1024, 5120]
    o_proj: cuda.CLinearWeight = .{}, // FP8 [5120, 6144]
    gate_proj: cuda.CLinearWeight = .{}, // FP8 [17408, 5120]
    up_proj: cuda.CLinearWeight = .{}, // FP8 [17408, 5120]
    down_proj: cuda.CLinearWeight = .{}, // FP8 [5120, 17408]
};

pub const Qwen38Weights = struct {
    pub const max_host_allocs: usize = 512;

    arena: arena_mod.GpuArena = .{},
    pinned_host_embed: ?*anyopaque = null,
    pinned_host_allocs: [max_host_allocs]?*anyopaque = @splat(null),
    pinned_host_count: usize = 0,
    host_offload_bytes: u64 = 0,
    offload_layers: u32 = 0,

    embed: ?*anyopaque = null, // BF16 [248320, 5120] (GPU or mapped pinned host)
    final_norm: ?*anyopaque = null, // BF16 [5120]
    lm_head: cuda.CLinearWeight = .{}, // NVFP4 [248320, 5120]

    layers: [layer_count]Qwen38LayerWeights = @splat(.{}),
    gdn_conv_w_ptrs: ?*anyopaque = null, // device [*][*]f32 [48]
    gdn_a_log_ptrs: ?*anyopaque = null, // device [*][*]f32 [48]
    gdn_dt_bias_ptrs: ?*anyopaque = null, // device [*][*]f32 [48]
    mtp: Qwen38MtpWeights = .{},
    ablation: Qwen38AblationWeights = .{},

    pub fn deinit(self: *Qwen38Weights) void {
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

    pub fn estimate_vram_bytes(embed_on_host: bool, offload_layers: u32) u64 {
        return compute_total_vram_bytes(embed_on_host, true, true, true, true, offload_layers);
    }

    pub fn load(
        self: *Qwen38Weights,
        model_directory: []const u8,
        embed_on_host: bool,
        ablation_path: []const u8,
    ) bool {
        return self.load_with_offload(model_directory, embed_on_host, ablation_path, 0);
    }

    pub fn load_with_offload(
        self: *Qwen38Weights,
        model_directory: []const u8,
        embed_on_host: bool,
        ablation_path: []const u8,
        offload_layers_in: u32,
    ) bool {
        sys.check(model_directory.len > 0);
        sys.check(self.arena.base == null);
        const offload_layers: u32 = @min(offload_layers_in, layer_count);
        const offload_start: u32 = layer_count - offload_layers;
        self.offload_layers = offload_layers;

        const start_ns = sys.monotonic_ns();
        var sf: safetensors.SafetensorsSet = .{};
        if (!sf.open_dir(model_directory)) {
            sys.eprint("[qwen38-weights] Failed to open safetensors shards in {s}\n", .{model_directory});
            return false;
        }
        defer sf.close_all();

        var abl_path_buf: [1024]u8 = undefined;
        var sf_abl: safetensors.SafetensorsFile = .{};
        var has_ablation: bool = false;
        var has_ablation_detectors: bool = false;
        if (ablation_path.len > 0) {
            sys.check(ablation_path.len < abl_path_buf.len);
            @memcpy(abl_path_buf[0..ablation_path.len], ablation_path);
            abl_path_buf[ablation_path.len] = 0;
            const abl_z: [*:0]const u8 = @ptrCast(abl_path_buf[0..ablation_path.len :0]);
            if (!sf_abl.open_path(abl_z)) {
                sys.eprint("[qwen38-weights] Failed to open ablation safetensors: {s}\n", .{ablation_path});
                return false;
            }
            has_ablation = true;
            has_ablation_detectors = sf_abl.find("attn_det") != null;
        }
        defer if (has_ablation) sf_abl.close();

        // Check if lm_head is NVFP4 or BF16 and whether native MTP head exists
        const lm_is_nvfp4: bool = sf.find("lm_head.weight_scale") != null;
        const has_mtp: bool = sf.find("mtp.fc.weight") != null;

        // --- PASS 1: Exact 256-byte-aligned VRAM Arena Accounting ---
        const total_vram: u64 = compute_total_vram_bytes(embed_on_host, lm_is_nvfp4, has_mtp, has_ablation, has_ablation_detectors, offload_layers);
        self.arena = arena_mod.GpuArena.init(total_vram);

        // Temporary staging buffer on GPU for small BF16 -> F32 or MTP BF16 -> FP8 conversions
        const tmp_bytes: usize = if (has_mtp) @as(usize, intermediate_dim) * hidden_dim * 2 else (1024 * 1024);
        var d_tmp_opt: ?*anyopaque = null;
        sys.check_cuda(cuda.le5090_cuda_malloc(&d_tmp_opt, tmp_bytes));
        const d_tmp: *anyopaque = d_tmp_opt.?;
        defer sys.check_cuda(cuda.le5090_cuda_free(d_tmp));

        // --- PASS 2: Upload all tensors into VRAMArena ---
        const emb_ref = sf.require("model.language_model.embed_tokens.weight");
        const emb_bytes: u64 = @as(u64, vocab_size) * hidden_dim * 2;
        sys.check(emb_ref.meta.byte_length == emb_bytes);
        if (embed_on_host) {
            var host_ptr: ?*anyopaque = null;
            sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&host_ptr, @intCast(emb_bytes), 1));
            self.pinned_host_embed = host_ptr.?;
            const dst_slice = @as([*]u8, @ptrCast(host_ptr.?))[0..@intCast(emb_bytes)];
            @memcpy(dst_slice, emb_ref.slice());
            var dev_alias: ?*anyopaque = null;
            sys.check_cuda(cuda.le5090_cuda_host_get_device_pointer(&dev_alias, host_ptr.?));
            self.embed = dev_alias.?;
        } else {
            self.embed = alloc_upload_raw(&self.arena, emb_ref, emb_bytes);
        }

        self.final_norm = alloc_upload_raw(&self.arena, sf.require("model.language_model.norm.weight"), hidden_dim * 2);

        if (lm_is_nvfp4) {
            self.lm_head = load_nvfp4_linear(&self.arena, &sf, "lm_head", vocab_size, hidden_dim);
        } else {
            self.lm_head = load_bf16_linear(&self.arena, &sf, "lm_head", vocab_size, hidden_dim);
        }

        var full_idx: u32 = 0;
        var gdn_idx: u32 = 0;
        var name_buf: [160]u8 = undefined;
        var l: u32 = 0;
        while (l < layer_count) : (l += 1) {
            var lw: *Qwen38LayerWeights = &self.layers[l];
            lw.is_full_attn = is_full_attn_layer(l);

            const in_norm_k = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.input_layernorm.weight", .{l}) catch unreachable;
            lw.input_norm = alloc_upload_raw(&self.arena, sf.require(in_norm_k), hidden_dim * 2);

            const post_norm_k = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{l}) catch unreachable;
            lw.post_norm = alloc_upload_raw(&self.arena, sf.require(post_norm_k), hidden_dim * 2);

            if (lw.is_full_attn) {
                lw.sub_idx = full_idx;
                full_idx += 1;

                const q_pfx = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.q_proj", .{l}) catch unreachable;
                lw.q_proj = load_fp8_linear(&self.arena, &sf, q_pfx, qg_dim, hidden_dim);

                const k_pfx = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.k_proj", .{l}) catch unreachable;
                lw.k_proj = load_fp8_linear(&self.arena, &sf, k_pfx, kv_dim, hidden_dim);

                const v_pfx = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.v_proj", .{l}) catch unreachable;
                lw.v_proj = load_fp8_linear(&self.arena, &sf, v_pfx, kv_dim, hidden_dim);

                const o_pfx = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.o_proj", .{l}) catch unreachable;
                lw.o_proj = load_fp8_linear(&self.arena, &sf, o_pfx, hidden_dim, q_dim);

                const qn_k = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable;
                lw.q_norm = alloc_upload_raw(&self.arena, sf.require(qn_k), head_dim * 2);

                const kn_k = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable;
                lw.k_norm = alloc_upload_raw(&self.arena, sf.require(kn_k), head_dim * 2);
            } else {
                lw.sub_idx = gdn_idx;
                gdn_idx += 1;

                const qkv_pfx = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv", .{l}) catch unreachable;
                lw.in_proj_qkv = load_fp8_linear(&self.arena, &sf, qkv_pfx, gdn_conv_dim, hidden_dim);

                const z_pfx = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.linear_attn.in_proj_z", .{l}) catch unreachable;
                lw.in_proj_z = load_fp8_linear(&self.arena, &sf, z_pfx, gdn_val_dim, hidden_dim);

                const a_k = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{l}) catch unreachable;
                lw.in_proj_a = alloc_upload_raw(&self.arena, sf.require(a_k), @as(u64, gdn_num_v_heads) * hidden_dim * 2);

                const b_k = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{l}) catch unreachable;
                lw.in_proj_b = alloc_upload_raw(&self.arena, sf.require(b_k), @as(u64, gdn_num_v_heads) * hidden_dim * 2);

                const conv_k = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{l}) catch unreachable;
                lw.conv1d_w = alloc_upload_f32_auto(&self.arena, sf.require(conv_k), gdn_conv_dim * gdn_conv_k, d_tmp);

                const alog_k = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.linear_attn.A_log", .{l}) catch unreachable;
                lw.a_log = alloc_upload_f32_auto(&self.arena, sf.require(alog_k), gdn_num_v_heads, d_tmp);

                const dtb_k = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{l}) catch unreachable;
                lw.dt_bias = alloc_upload_f32_auto(&self.arena, sf.require(dtb_k), gdn_num_v_heads, d_tmp);

                const gnorm_k = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{l}) catch unreachable;
                lw.gdn_norm = alloc_upload_f32_auto(&self.arena, sf.require(gnorm_k), gdn_head_dim, d_tmp);

                const out_pfx = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.linear_attn.out_proj", .{l}) catch unreachable;
                lw.out_proj = load_fp8_linear(&self.arena, &sf, out_pfx, hidden_dim, gdn_val_dim);
            }

            // Dense NVFP4 MLP (all 64 layers; last `offload_layers` packed into 1 contiguous pinned host blob for 1-DMA async prefetch!)
            const offload_mlp = (l >= offload_start);
            lw.is_offloaded = offload_mlp;
            const gate_pfx = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.gate_proj", .{l}) catch unreachable;
            if (offload_mlp) {
                var up_buf: [160]u8 = undefined;
                var dn_buf: [160]u8 = undefined;
                const up_pfx = std.fmt.bufPrint(&up_buf, "model.language_model.layers.{d}.mlp.up_proj", .{l}) catch unreachable;
                const dn_pfx = std.fmt.bufPrint(&dn_buf, "model.language_model.layers.{d}.mlp.down_proj", .{l}) catch unreachable;
                load_nvfp4_mlp_host_blob(self, &sf, lw, gate_pfx, up_pfx, dn_pfx);
            } else {
                lw.gate_proj = load_nvfp4_linear(&self.arena, &sf, gate_pfx, intermediate_dim, hidden_dim);
                const up_pfx = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.up_proj", .{l}) catch unreachable;
                lw.up_proj = load_nvfp4_linear(&self.arena, &sf, up_pfx, intermediate_dim, hidden_dim);
                const down_pfx = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.down_proj", .{l}) catch unreachable;
                lw.down_proj = load_nvfp4_linear(&self.arena, &sf, down_pfx, hidden_dim, intermediate_dim);
            }
        }

        sys.check(full_idx == full_layer_count);
        sys.check(gdn_idx == gdn_layer_count);

        // Upload device pointer tables for fused 48-layer GDN rollback
        {
            var h_conv: [gdn_layer_count]usize = undefined;
            var h_alog: [gdn_layer_count]usize = undefined;
            var h_dtb: [gdn_layer_count]usize = undefined;
            var li: u32 = 0;
            while (li < layer_count) : (li += 1) {
                const lw = &self.layers[li];
                if (!lw.is_full_attn) {
                    h_conv[lw.sub_idx] = @intFromPtr(lw.conv1d_w.?);
                    h_alog[lw.sub_idx] = @intFromPtr(lw.a_log.?);
                    h_dtb[lw.sub_idx] = @intFromPtr(lw.dt_bias.?);
                }
            }
            const pt_bytes: u64 = @as(u64, gdn_layer_count) * @sizeOf(usize);
            self.gdn_conv_w_ptrs = self.arena.alloc_raw(pt_bytes);
            self.gdn_a_log_ptrs = self.arena.alloc_raw(pt_bytes);
            self.gdn_dt_bias_ptrs = self.arena.alloc_raw(pt_bytes);
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(self.gdn_conv_w_ptrs.?, @ptrCast(&h_conv), @intCast(pt_bytes)));
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(self.gdn_a_log_ptrs.?, @ptrCast(&h_alog), @intCast(pt_bytes)));
            sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(self.gdn_dt_bias_ptrs.?, @ptrCast(&h_dtb), @intCast(pt_bytes)));
        }

        if (has_mtp) {
            self.mtp.has_mtp = true;
            self.mtp.pre_fc_norm_emb = alloc_upload_raw(&self.arena, sf.require("mtp.pre_fc_norm_embedding.weight"), hidden_dim * 2);
            self.mtp.pre_fc_norm_hid = alloc_upload_raw(&self.arena, sf.require("mtp.pre_fc_norm_hidden.weight"), hidden_dim * 2);
            self.mtp.norm = alloc_upload_raw(&self.arena, sf.require("mtp.norm.weight"), hidden_dim * 2);
            self.mtp.input_norm = alloc_upload_raw(&self.arena, sf.require("mtp.layers.0.input_layernorm.weight"), hidden_dim * 2);
            self.mtp.post_norm = alloc_upload_raw(&self.arena, sf.require("mtp.layers.0.post_attention_layernorm.weight"), hidden_dim * 2);
            self.mtp.q_norm = alloc_upload_raw(&self.arena, sf.require("mtp.layers.0.self_attn.q_norm.weight"), head_dim * 2);
            self.mtp.k_norm = alloc_upload_raw(&self.arena, sf.require("mtp.layers.0.self_attn.k_norm.weight"), head_dim * 2);

            // Row-wise FP8 MTP head (higher draft acceptance rate than NVFP4 -> restores 195-200+ tok/s!)
            self.mtp.fc = load_bf16_as_fp8_linear(&self.arena, &sf, "mtp.fc.weight", hidden_dim, hidden_dim * 2, d_tmp);
            self.mtp.q_proj = load_bf16_as_fp8_linear(&self.arena, &sf, "mtp.layers.0.self_attn.q_proj.weight", qg_dim, hidden_dim, d_tmp);
            self.mtp.k_proj = load_bf16_as_fp8_linear(&self.arena, &sf, "mtp.layers.0.self_attn.k_proj.weight", kv_dim, hidden_dim, d_tmp);
            self.mtp.v_proj = load_bf16_as_fp8_linear(&self.arena, &sf, "mtp.layers.0.self_attn.v_proj.weight", kv_dim, hidden_dim, d_tmp);
            self.mtp.o_proj = load_bf16_as_fp8_linear(&self.arena, &sf, "mtp.layers.0.self_attn.o_proj.weight", hidden_dim, q_dim, d_tmp);
            self.mtp.gate_proj = load_bf16_as_fp8_linear(&self.arena, &sf, "mtp.layers.0.mlp.gate_proj.weight", intermediate_dim, hidden_dim, d_tmp);
            self.mtp.up_proj = load_bf16_as_fp8_linear(&self.arena, &sf, "mtp.layers.0.mlp.up_proj.weight", intermediate_dim, hidden_dim, d_tmp);
            self.mtp.down_proj = load_bf16_as_fp8_linear(&self.arena, &sf, "mtp.layers.0.mlp.down_proj.weight", hidden_dim, intermediate_dim, d_tmp);
        }

        if (has_ablation) {
            load_ablation(&self.arena, &sf_abl, has_ablation_detectors, &self.ablation);
        }

        sys.check_cuda(cuda.le5090_cuda_device_sync());
        sys.check(self.arena.used == self.arena.cap);

        const elapsed_s: f64 = @as(f64, @floatFromInt(sys.monotonic_ns() - start_ns)) / 1e9;
        sys.print(
            "[qwen38-weights] Loaded 64L Qwen3.8-27B-NVFP4 in {d:.2}s (VRAM arena={d:.2} GiB, offload={d}L/{d:.2} GiB, embed={s}, mtp={s}, ablation={s})\n",
            .{
                elapsed_s,
                @as(f64, @floatFromInt(self.arena.cap)) / (1024.0 * 1024.0 * 1024.0),
                offload_layers,
                @as(f64, @floatFromInt(self.host_offload_bytes)) / (1024.0 * 1024.0 * 1024.0),
                if (embed_on_host) "HOST_PINNED" else "GPU",
                if (self.mtp.has_mtp) "FP8" else "OFF",
                if (self.ablation.active) (if (self.ablation.has_detectors) "FISHER_LDA" else "DIRECTIONAL") else "OFF",
            },
        );
        return true;
    }
};

fn compute_total_vram_bytes(
    embed_on_host: bool,
    lm_is_nvfp4: bool,
    has_mtp: bool,
    has_ablation: bool,
    has_ablation_detectors: bool,
    offload_layers_in: u32,
) u64 {
    const offload_layers: u32 = @min(offload_layers_in, layer_count);
    const offload_start: u32 = layer_count - offload_layers;
    var total: u64 = 0;
    if (!embed_on_host) total += align256(@as(u64, vocab_size) * hidden_dim * 2);
    total += align256(@as(u64, hidden_dim) * 2); // final_norm
    if (lm_is_nvfp4) {
        total += nvfp4_bytes(vocab_size, hidden_dim);
    } else {
        total += align256(@as(u64, vocab_size) * hidden_dim * 2);
    }

    var l: u32 = 0;
    while (l < layer_count) : (l += 1) {
        total += align256(@as(u64, hidden_dim) * 2); // input_norm
        total += align256(@as(u64, hidden_dim) * 2); // post_norm
        if (is_full_attn_layer(l)) {
            total += fp8_bytes(qg_dim, hidden_dim);
            total += fp8_bytes(kv_dim, hidden_dim);
            total += fp8_bytes(kv_dim, hidden_dim);
            total += fp8_bytes(hidden_dim, q_dim);
            total += align256(@as(u64, head_dim) * 2); // q_norm
            total += align256(@as(u64, head_dim) * 2); // k_norm
        } else {
            total += fp8_bytes(gdn_conv_dim, hidden_dim);
            total += fp8_bytes(gdn_val_dim, hidden_dim);
            total += align256(@as(u64, gdn_num_v_heads) * hidden_dim * 2); // in_proj_a
            total += align256(@as(u64, gdn_num_v_heads) * hidden_dim * 2); // in_proj_b
            total += align256(@as(u64, gdn_conv_dim) * gdn_conv_k * 4); // conv1d_w F32
            total += align256(@as(u64, gdn_num_v_heads) * 4); // a_log F32
            total += align256(@as(u64, gdn_num_v_heads) * 4); // dt_bias F32
            total += align256(@as(u64, gdn_head_dim) * 4); // gdn_norm F32
            total += fp8_bytes(hidden_dim, gdn_val_dim); // out_proj
        }
        if (l < offload_start) {
            total += nvfp4_bytes(intermediate_dim, hidden_dim); // gate_proj
            total += nvfp4_bytes(intermediate_dim, hidden_dim); // up_proj
            total += nvfp4_bytes(hidden_dim, intermediate_dim); // down_proj
        }
    }

    total += align256(@as(u64, gdn_layer_count) * @sizeOf(usize)) * 3; // gdn_*_ptrs

    if (has_mtp) {
        total += align256(@as(u64, hidden_dim) * 2) * 5; // pre_fc_norm_emb, pre_fc_norm_hid, norm, input_norm, post_norm
        total += align256(@as(u64, head_dim) * 2) * 2; // q_norm, k_norm
        total += fp8_bytes(hidden_dim, hidden_dim * 2); // fc
        total += fp8_bytes(qg_dim, hidden_dim); // q_proj
        total += fp8_bytes(kv_dim, hidden_dim) * 2; // k_proj, v_proj
        total += fp8_bytes(hidden_dim, q_dim); // o_proj
        total += fp8_bytes(intermediate_dim, hidden_dim) * 2; // gate_proj, up_proj
        total += fp8_bytes(hidden_dim, intermediate_dim); // down_proj
    }

    if (has_ablation) {
        const dir_bytes = align256(@as(u64, layer_count) * hidden_dim * 4);
        const param_bytes = align256(@as(u64, layer_count) * 4 * 4);
        total += dir_bytes * 2;
        if (has_ablation_detectors) total += dir_bytes * 2;
        total += param_bytes * 2;
    }
    return total;
}

inline fn align256(bytes: u64) u64 {
    return (bytes + 255) & ~@as(u64, 255);
}

inline fn nvfp4_bytes(rows: u32, cols: u32) u64 {
    return align256(@as(u64, rows) * (cols / 2)) + align256(@as(u64, rows) * (cols / 16));
}

inline fn fp8_bytes(rows: u32, cols: u32) u64 {
    return align256(@as(u64, rows) * cols) + align256(@as(u64, rows) * 4);
}

fn alloc_upload_raw(arena: *arena_mod.GpuArena, ref: safetensors.TensorRef, expected_bytes: u64) *anyopaque {
    sys.check(ref.meta.byte_length == expected_bytes);
    const dst = arena.alloc_raw(expected_bytes);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dst, ref.ptr(), @intCast(expected_bytes)));
    return dst;
}

fn alloc_upload_f32_auto(
    arena: *arena_mod.GpuArena,
    ref: safetensors.TensorRef,
    n_elems: u32,
    d_tmp: *anyopaque,
) [*]f32 {
    const f32_bytes: u64 = @as(u64, n_elems) * 4;
    const bf16_bytes: u64 = @as(u64, n_elems) * 2;
    const dst_ptr = arena.alloc_many(f32, n_elems);
    if (ref.meta.byte_length == f32_bytes) {
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(dst_ptr), ref.ptr(), @intCast(f32_bytes)));
    } else {
        sys.check(ref.meta.byte_length == bf16_bytes);
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(d_tmp, ref.ptr(), @intCast(bf16_bytes)));
        cuda.qwen38_bf16_to_f32(d_tmp, dst_ptr, @intCast(n_elems));
    }
    return dst_ptr;
}

fn read_scalar_f32(ref: safetensors.TensorRef) f32 {
    sys.check(ref.meta.byte_length == 4);
    const s = ref.slice();
    const bits = std.mem.readInt(u32, s[0..4], .little);
    return @bitCast(bits);
}

fn load_bf16_linear(
    arena: *arena_mod.GpuArena,
    sf: *const safetensors.SafetensorsSet,
    prefix: []const u8,
    rows: u32,
    cols: u32,
) cuda.CLinearWeight {
    var kbuf: [192]u8 = undefined;
    const wk = std.fmt.bufPrint(&kbuf, "{s}.weight", .{prefix}) catch unreachable;
    const data_ptr = alloc_upload_raw(arena, sf.require(wk), @as(u64, rows) * cols * 2);
    return .{
        .kind = @intFromEnum(constants.WeightKind.bf16),
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .data = data_ptr,
        .global_scale = 1.0,
    };
}

fn alloc_upload_host_mapped(self: *Qwen38Weights, ref: safetensors.TensorRef, expected_bytes: u64) *anyopaque {
    sys.check(ref.meta.byte_length == expected_bytes);
    sys.check(self.pinned_host_count < Qwen38Weights.max_host_allocs);
    var host_ptr: ?*anyopaque = null;
    sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&host_ptr, @intCast(expected_bytes), 1));
    self.pinned_host_allocs[self.pinned_host_count] = host_ptr.?;
    self.pinned_host_count += 1;
    self.host_offload_bytes += expected_bytes;
    const dst_slice = @as([*]u8, @ptrCast(host_ptr.?))[0..@intCast(expected_bytes)];
    @memcpy(dst_slice, ref.slice());
    var dev_alias: ?*anyopaque = null;
    sys.check_cuda(cuda.le5090_cuda_host_get_device_pointer(&dev_alias, host_ptr.?));
    return dev_alias.?;
}

fn load_bf16_as_fp8_linear(
    arena: *arena_mod.GpuArena,
    sf: *const safetensors.SafetensorsSet,
    key: []const u8,
    rows: u32,
    cols: u32,
    d_tmp: *anyopaque,
) cuda.CLinearWeight {
    const ref = sf.require(key);
    const bf16_bytes: u64 = @as(u64, rows) * cols * 2;
    sys.check(ref.meta.byte_length == bf16_bytes);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(d_tmp, ref.ptr(), @intCast(bf16_bytes)));
    const data_ptr = arena.alloc_raw(@as(u64, rows) * cols);
    const row_scales = arena.alloc_many(f32, rows);
    cuda.qwen38_bf16_to_fp8_rowwise(d_tmp, data_ptr, row_scales, @intCast(rows), @intCast(cols));
    return .{
        .kind = @intFromEnum(constants.WeightKind.fp8),
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .data = data_ptr,
        .row_scales = row_scales,
        .global_scale = 1.0,
    };
}

fn load_nvfp4_mlp_host_blob(
    self: *Qwen38Weights,
    sf: *const safetensors.SafetensorsSet,
    lw: *Qwen38LayerWeights,
    gate_pfx: []const u8,
    up_pfx: []const u8,
    down_pfx: []const u8,
) void {
    sys.check(self.pinned_host_count < Qwen38Weights.max_host_allocs);
    var host_ptr: ?*anyopaque = null;
    sys.check_cuda(cuda.le5090_cuda_malloc_host_pinned(&host_ptr, @intCast(mlp_blob_bytes), 1));
    self.pinned_host_allocs[self.pinned_host_count] = host_ptr.?;
    self.pinned_host_count += 1;
    self.host_offload_bytes += mlp_blob_bytes;
    lw.host_mlp_blob = host_ptr.?;

    var dev_alias: ?*anyopaque = null;
    sys.check_cuda(cuda.le5090_cuda_host_get_device_pointer(&dev_alias, host_ptr.?));
    const hbase: [*]u8 = @ptrCast(host_ptr.?);
    const dbase: [*]u8 = @ptrCast(dev_alias.?);

    const copy_part = struct {
        fn run(sf_in: *const safetensors.SafetensorsSet, pfx: []const u8, dst_h: [*]u8, dst_d: [*]u8, off_d: u64, off_s: u64, rows: u32, cols: u32) cuda.CLinearWeight {
            var kbuf: [192]u8 = undefined;
            const d_len: usize = @intCast(@as(u64, rows) * (cols / 2));
            const s_len: usize = @intCast(@as(u64, rows) * (cols / 16));
            const wk = std.fmt.bufPrint(&kbuf, "{s}.weight", .{pfx}) catch unreachable;
            const wref = sf_in.require(wk);
            sys.check(wref.meta.byte_length == d_len);
            @memcpy(dst_h[@intCast(off_d)..][0..d_len], wref.slice());

            const sk = std.fmt.bufPrint(&kbuf, "{s}.weight_scale", .{pfx}) catch unreachable;
            const sref = sf_in.require(sk);
            sys.check(sref.meta.byte_length == s_len);
            @memcpy(dst_h[@intCast(off_s)..][0..s_len], sref.slice());

            const s2k = std.fmt.bufPrint(&kbuf, "{s}.weight_scale_2", .{pfx}) catch unreachable;
            const gscale = read_scalar_f32(sf_in.require(s2k));
            return .{
                .kind = @intFromEnum(constants.WeightKind.nvfp4),
                .rows = @intCast(rows),
                .cols = @intCast(cols),
                .data = @ptrCast(dst_d + @as(usize, @intCast(off_d))),
                .scales = @ptrCast(dst_d + @as(usize, @intCast(off_s))),
                .global_scale = gscale,
            };
        }
    }.run;

    lw.gate_proj = copy_part(sf, gate_pfx, hbase, dbase, mlp_blob_off_gate_d, mlp_blob_off_gate_s, intermediate_dim, hidden_dim);
    lw.up_proj = copy_part(sf, up_pfx, hbase, dbase, mlp_blob_off_up_d, mlp_blob_off_up_s, intermediate_dim, hidden_dim);
    lw.down_proj = copy_part(sf, down_pfx, hbase, dbase, mlp_blob_off_down_d, mlp_blob_off_down_s, hidden_dim, intermediate_dim);
}

fn load_nvfp4_linear_host(
    self: *Qwen38Weights,
    sf: *const safetensors.SafetensorsSet,
    prefix: []const u8,
    rows: u32,
    cols: u32,
) cuda.CLinearWeight {
    var kbuf: [192]u8 = undefined;
    const wk = std.fmt.bufPrint(&kbuf, "{s}.weight", .{prefix}) catch unreachable;
    const data_ptr = alloc_upload_host_mapped(self, sf.require(wk), @as(u64, rows) * (cols / 2));

    const sk = std.fmt.bufPrint(&kbuf, "{s}.weight_scale", .{prefix}) catch unreachable;
    const scales_raw = alloc_upload_host_mapped(self, sf.require(sk), @as(u64, rows) * (cols / 16));

    const s2k = std.fmt.bufPrint(&kbuf, "{s}.weight_scale_2", .{prefix}) catch unreachable;
    const gscale = read_scalar_f32(sf.require(s2k));

    return .{
        .kind = @intFromEnum(constants.WeightKind.nvfp4),
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .data = data_ptr,
        .scales = @ptrCast(scales_raw),
        .global_scale = gscale,
    };
}

fn load_bf16_as_nvfp4_linear(
    arena: *arena_mod.GpuArena,
    sf: *const safetensors.SafetensorsSet,
    key: []const u8,
    rows: u32,
    cols: u32,
    d_tmp: *anyopaque,
    d_amax: *f32,
) cuda.CLinearWeight {
    const ref = sf.require(key);
    const bf16_bytes: u64 = @as(u64, rows) * cols * 2;
    sys.check(ref.meta.byte_length == bf16_bytes);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(d_tmp, ref.ptr(), @intCast(bf16_bytes)));
    const data_ptr = arena.alloc_raw(@as(u64, rows) * (cols / 2));
    const scales_ptr = arena.alloc_many(u8, @as(u64, rows) * (cols / 16));
    const gscale = cuda.le5090_pack_bf16_to_nvfp4(d_tmp, data_ptr, scales_ptr, d_amax, @intCast(rows), @intCast(cols));
    return .{
        .kind = @intFromEnum(constants.WeightKind.nvfp4),
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .data = data_ptr,
        .scales = scales_ptr,
        .global_scale = gscale,
    };
}

fn load_fp8_linear(
    arena: *arena_mod.GpuArena,
    sf: *const safetensors.SafetensorsSet,
    prefix: []const u8,
    rows: u32,
    cols: u32,
) cuda.CLinearWeight {
    var kbuf: [192]u8 = undefined;
    const wk = std.fmt.bufPrint(&kbuf, "{s}.weight", .{prefix}) catch unreachable;
    const data_ptr = alloc_upload_raw(arena, sf.require(wk), @as(u64, rows) * cols);

    const sk = std.fmt.bufPrint(&kbuf, "{s}.weight_scale", .{prefix}) catch unreachable;
    const sref = sf.require(sk);
    const row_scales = arena.alloc_many(f32, rows);
    if (sref.meta.byte_length == 4) {
        const sc = read_scalar_f32(sref);
        cuda.qwen38_fill_f32(row_scales, sc, @intCast(rows));
    } else {
        sys.check(sref.meta.byte_length == @as(u64, rows) * 4);
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(row_scales), sref.ptr(), @intCast(@as(u64, rows) * 4)));
    }
    return .{
        .kind = @intFromEnum(constants.WeightKind.fp8),
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .data = data_ptr,
        .row_scales = row_scales,
        .global_scale = 1.0,
    };
}

fn load_nvfp4_linear(
    arena: *arena_mod.GpuArena,
    sf: *const safetensors.SafetensorsSet,
    prefix: []const u8,
    rows: u32,
    cols: u32,
) cuda.CLinearWeight {
    var kbuf: [192]u8 = undefined;
    const wk = std.fmt.bufPrint(&kbuf, "{s}.weight", .{prefix}) catch unreachable;
    const data_ptr = alloc_upload_raw(arena, sf.require(wk), @as(u64, rows) * (cols / 2));

    const sk = std.fmt.bufPrint(&kbuf, "{s}.weight_scale", .{prefix}) catch unreachable;
    const scales_raw = alloc_upload_raw(arena, sf.require(sk), @as(u64, rows) * (cols / 16));

    const s2k = std.fmt.bufPrint(&kbuf, "{s}.weight_scale_2", .{prefix}) catch unreachable;
    const gscale = read_scalar_f32(sf.require(s2k));

    return .{
        .kind = @intFromEnum(constants.WeightKind.nvfp4),
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .data = data_ptr,
        .scales = @ptrCast(scales_raw),
        .global_scale = gscale,
    };
}

fn load_ablation(
    arena: *arena_mod.GpuArena,
    sf_abl: *const safetensors.SafetensorsFile,
    has_detectors: bool,
    out: *Qwen38AblationWeights,
) void {
    const dir_elems: u64 = @as(u64, layer_count) * hidden_dim;
    const dir_bytes: u64 = dir_elems * 4;
    const param_elems: u64 = @as(u64, layer_count) * 4;
    const param_bytes: u64 = param_elems * 4;

    const ad_info = sf_abl.require("attn_dir");
    const md_info = sf_abl.require("mlp_dir");
    const ap_info = sf_abl.require("attn_params");
    const mp_info = sf_abl.require("mlp_params");
    sys.check(ad_info.byte_length == dir_bytes);
    sys.check(md_info.byte_length == dir_bytes);
    sys.check(ap_info.byte_length == param_bytes);
    sys.check(mp_info.byte_length == param_bytes);

    out.attn_dirs = arena.alloc_many(f32, @intCast(dir_elems));
    out.mlp_dirs = arena.alloc_many(f32, @intCast(dir_elems));
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.attn_dirs.?), sf_abl.ptr_of(ad_info), @intCast(dir_bytes)));
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.mlp_dirs.?), sf_abl.ptr_of(md_info), @intCast(dir_bytes)));

    if (has_detectors) {
        const adet_info = sf_abl.require("attn_det");
        const mdet_info = sf_abl.require("mlp_det");
        sys.check(adet_info.byte_length == dir_bytes);
        sys.check(mdet_info.byte_length == dir_bytes);
        out.attn_det = arena.alloc_many(f32, @intCast(dir_elems));
        out.mlp_det = arena.alloc_many(f32, @intCast(dir_elems));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.attn_det.?), sf_abl.ptr_of(adet_info), @intCast(dir_bytes)));
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.mlp_det.?), sf_abl.ptr_of(mdet_info), @intCast(dir_bytes)));
    }

    out.attn_params = arena.alloc_many(f32, @intCast(param_elems));
    out.mlp_params = arena.alloc_many(f32, @intCast(param_elems));
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.attn_params.?), sf_abl.ptr_of(ap_info), @intCast(param_bytes)));
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(@ptrCast(out.mlp_params.?), sf_abl.ptr_of(mp_info), @intCast(param_bytes)));

    const ap_slice = sf_abl.slice(ap_info);
    const mp_slice = sf_abl.slice(mp_info);
    var l: u32 = 0;
    while (l < layer_count) : (l += 1) {
        const off = @as(usize, l) * 16;
        const aw: f32 = @bitCast(std.mem.readInt(u32, ap_slice[off..][0..4], .little));
        const mw: f32 = @bitCast(std.mem.readInt(u32, mp_slice[off..][0..4], .little));
        out.attn_nonzero[l] = (aw != 0.0);
        out.mlp_nonzero[l] = (mw != 0.0);
    }
    out.has_detectors = has_detectors;
    out.active = true;
}

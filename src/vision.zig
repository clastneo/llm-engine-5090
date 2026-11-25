// Native Qwen3.8-27B Vision Encoder (27-layer BF16 ViT + 3D Patch Embed + Spatial Merger)
// with Zero-Standby-VRAM lazy loading and ffmpeg image/video frame pipeline.

const std = @import("std");
const arena_mod = @import("arena.zig");
const cuda = @import("cuda.zig");
const safetensors = @import("safetensors.zig");
const sys = @import("sys.zig");
const tokenizer_mod = @import("tokenizer.zig");
const qw = @import("weights.zig");

pub const vis_depth: usize = 27;
pub const vis_dim: usize = 1152;
pub const vis_mlp_dim: usize = 4304;
pub const vis_merge_dim: usize = 4608;
pub const vis_out_dim: usize = 5120;
pub const vis_patch_in: usize = 1536; // 3 * 2 * 16 * 16
pub const max_patches: usize = 4096;  // up to 1024x1024 image -> 1024 visual tokens

pub const id_vision_start: i32 = 248053;
pub const id_vision_end: i32 = 248054;
pub const id_image_pad: i32 = 248056;
pub const id_video_pad: i32 = 248057;

pub const EncodedMedia = struct {
    is_video: bool = false,
    grid_t: u32 = 0, // 1 for image, >=1 for video frame pairs
    grid_h: u32 = 0, // patch height (even)
    grid_w: u32 = 0, // patch width (even)
    tokens_per_slice: u32 = 0, // (grid_h/2) * (grid_w/2)
    embeds: []f32 = &.{}, // [grid_t * tokens_per_slice * 5120] FP32 host buffer
    timestamps: [128]f32 = @splat(0.0),

    pub fn deinit(self: *EncodedMedia) void {
        sys.free_slice(f32, self.embeds);
        self.* = .{};
    }
};

pub const VisSpan = struct {
    prompt_offset: usize, // index in prompt_tokens where visual tokens begin
    embed_offset: usize,  // index in flat vis_embeds (in tokens, multiply by 5120 for floats)
    token_count: usize,
};

pub const Qwen38Vision = struct {
    model_dir_buf: [1024]u8 = undefined,
    model_dir_len: usize = 0,
    loaded: bool = false,

    stream: ?*anyopaque = null,
    arena: arena_mod.GpuArena = .{},
    c_weights: cuda.CVisionWeights = .{},
    c_scratch: cuda.CVisionScratch = .{},
    h_patches_bf16: []u16 = &.{},

    pub fn init(self: *Qwen38Vision, dir: []const u8) void {
        self.* = .{};
        const n = @min(dir.len, self.model_dir_buf.len - 1);
        @memcpy(self.model_dir_buf[0..n], dir[0..n]);
        self.model_dir_buf[n] = 0;
        self.model_dir_len = n;
    }

    pub fn deinit(self: *Qwen38Vision) void {
        if (self.loaded) {
            sys.free_slice(u16, self.h_patches_bf16);
            self.arena.deinit();
            if (self.stream) |s| _ = cuda.le5090_cuda_stream_destroy(s);
        }
        self.* = .{};
    }

    fn model_dir(self: *const Qwen38Vision) []const u8 {
        return self.model_dir_buf[0..self.model_dir_len];
    }

    /// Lazy-loads 333 BF16 ViT tensors (~0.86 GiB) + scratch (~0.22 GiB) on first image/video request.
    pub fn ensure_loaded(self: *Qwen38Vision) bool {
        if (self.loaded) return true;
        const t0 = sys.monotonic_ns();
        var set: safetensors.SafetensorsSet = .{};
        if (!set.open_dir(self.model_dir())) {
            sys.eprint("[vision] Failed to open safetensors in {s}\n", .{self.model_dir()});
            return false;
        }
        defer set.close_all();

        if (set.find("model.visual.patch_embed.proj.weight") == null) {
            sys.eprint("[vision] Checkpoint has no model.visual.* weights\n", .{});
            return false;
        }

        sys.check_cuda(cuda.le5090_cuda_stream_create(&self.stream));

        // Pass 1: measure total GPU arena size (weights + scratch)
        var total: u64 = 0;
        var nbuf: [128]u8 = undefined;
        total += align256(set.require("model.visual.patch_embed.proj.weight").meta.byte_length);
        total += align256(set.require("model.visual.patch_embed.proj.bias").meta.byte_length);
        total += align256(set.require("model.visual.pos_embed.weight").meta.byte_length);
        total += align256(set.require("model.visual.merger.norm.weight").meta.byte_length);
        total += align256(set.require("model.visual.merger.norm.bias").meta.byte_length);
        total += align256(set.require("model.visual.merger.linear_fc1.weight").meta.byte_length);
        total += align256(set.require("model.visual.merger.linear_fc1.bias").meta.byte_length);
        total += align256(set.require("model.visual.merger.linear_fc2.weight").meta.byte_length);
        total += align256(set.require("model.visual.merger.linear_fc2.bias").meta.byte_length);

        var l: usize = 0;
        while (l < vis_depth) : (l += 1) {
            const suffixes = [_][]const u8{
                "norm1.weight", "norm1.bias",
                "attn.qkv.weight", "attn.qkv.bias",
                "attn.proj.weight", "attn.proj.bias",
                "norm2.weight", "norm2.bias",
                "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
                "mlp.linear_fc2.weight", "mlp.linear_fc2.bias",
            };
            for (suffixes) |suf| {
                const nm = std.fmt.bufPrint(&nbuf, "model.visual.blocks.{d}.{s}", .{ l, suf }) catch unreachable;
                total += align256(set.require(nm).meta.byte_length);
            }
        }

        // Scratch buffers for max_patches = 4096
        const sc_patches_bytes: u64 = max_patches * vis_patch_in * 2;
        const sc_hidden_bytes: u64 = max_patches * vis_dim * 4;
        const sc_norm_bytes: u64 = max_patches * vis_dim * 2;
        const sc_qkv_bytes: u64 = max_patches * (3 * vis_dim) * 4;
        const sc_attn_bytes: u64 = max_patches * vis_dim * 2;
        const sc_mlp_f32_bytes: u64 = max_patches * vis_mlp_dim * 4;
        const sc_mlp_bf16_bytes: u64 = max_patches * vis_mlp_dim * 2;
        const sc_out_bytes: u64 = (max_patches / 4) * vis_out_dim * 4;
        total += align256(sc_patches_bytes) + align256(sc_hidden_bytes) + align256(sc_norm_bytes) +
            align256(sc_qkv_bytes) + align256(sc_attn_bytes) + align256(sc_mlp_f32_bytes) +
            align256(sc_mlp_bf16_bytes) + align256(sc_out_bytes);

        self.arena = arena_mod.GpuArena.init(total);

        // Pass 2: upload BF16 weights into GPU arena
        self.c_weights.patch_w = upload_tensor(&self.arena, &set, "model.visual.patch_embed.proj.weight");
        self.c_weights.patch_b = upload_tensor(&self.arena, &set, "model.visual.patch_embed.proj.bias");
        self.c_weights.pos_embed = upload_tensor(&self.arena, &set, "model.visual.pos_embed.weight");
        self.c_weights.merger_norm_w = upload_tensor(&self.arena, &set, "model.visual.merger.norm.weight");
        self.c_weights.merger_norm_b = upload_tensor(&self.arena, &set, "model.visual.merger.norm.bias");
        self.c_weights.merger_fc1_w = upload_tensor(&self.arena, &set, "model.visual.merger.linear_fc1.weight");
        self.c_weights.merger_fc1_b = upload_tensor(&self.arena, &set, "model.visual.merger.linear_fc1.bias");
        self.c_weights.merger_fc2_w = upload_tensor(&self.arena, &set, "model.visual.merger.linear_fc2.weight");
        self.c_weights.merger_fc2_b = upload_tensor(&self.arena, &set, "model.visual.merger.linear_fc2.bias");

        l = 0;
        while (l < vis_depth) : (l += 1) {
            var blk = &self.c_weights.blocks[l];
            blk.norm1_w = upload_block_tensor(&self.arena, &set, &nbuf, l, "norm1.weight");
            blk.norm1_b = upload_block_tensor(&self.arena, &set, &nbuf, l, "norm1.bias");
            blk.qkv_w = upload_block_tensor(&self.arena, &set, &nbuf, l, "attn.qkv.weight");
            blk.qkv_b = upload_block_tensor(&self.arena, &set, &nbuf, l, "attn.qkv.bias");
            blk.proj_w = upload_block_tensor(&self.arena, &set, &nbuf, l, "attn.proj.weight");
            blk.proj_b = upload_block_tensor(&self.arena, &set, &nbuf, l, "attn.proj.bias");
            blk.norm2_w = upload_block_tensor(&self.arena, &set, &nbuf, l, "norm2.weight");
            blk.norm2_b = upload_block_tensor(&self.arena, &set, &nbuf, l, "norm2.bias");
            blk.fc1_w = upload_block_tensor(&self.arena, &set, &nbuf, l, "mlp.linear_fc1.weight");
            blk.fc1_b = upload_block_tensor(&self.arena, &set, &nbuf, l, "mlp.linear_fc1.bias");
            blk.fc2_w = upload_block_tensor(&self.arena, &set, &nbuf, l, "mlp.linear_fc2.weight");
            blk.fc2_b = upload_block_tensor(&self.arena, &set, &nbuf, l, "mlp.linear_fc2.bias");
        }

        self.c_scratch = .{
            .patches_bf16 = self.arena.alloc_raw(sc_patches_bytes),
            .hidden_f32 = self.arena.alloc_many(f32, max_patches * vis_dim),
            .norm_bf16 = self.arena.alloc_raw(sc_norm_bytes),
            .qkv_f32 = self.arena.alloc_many(f32, max_patches * 3 * vis_dim),
            .attn_bf16 = self.arena.alloc_raw(sc_attn_bytes),
            .mlp_f32 = self.arena.alloc_many(f32, max_patches * vis_mlp_dim),
            .mlp_bf16 = self.arena.alloc_raw(sc_mlp_bf16_bytes),
            .out_f32 = self.arena.alloc_many(f32, (max_patches / 4) * vis_out_dim),
        };
        sys.check(self.arena.used == self.arena.cap);

        self.h_patches_bf16 = sys.alloc_zeroed(u16, max_patches * vis_patch_in);
        self.loaded = true;

        const dt = @as(f64, @floatFromInt(sys.monotonic_ns() - t0)) / 1e9;
        sys.print("[vision] Lazy-loaded 27L Qwen3.8 ViT in {d:.2}s (VRAM={d:.2} GiB)\n", .{
            dt,
            @as(f64, @floatFromInt(self.arena.cap)) / (1024.0 * 1024.0 * 1024.0),
        });
        return true;
    }

    /// Encode a single image (path or data:image/...;base64,...) into [H_m * W_m, 5120] FP32 embeddings.
    pub fn encode_image(self: *Qwen38Vision, src: []const u8, max_pixels: u32) ?EncodedMedia {
        if (!self.ensure_loaded()) return null;
        var tmp_buf: [256]u8 = undefined;
        var is_tmp = false;
        const path = materialize_media_source(src, &tmp_buf, &is_tmp) orelse return null;
        defer if (is_tmp) {
            var pz: [256]u8 = undefined;
            @memcpy(pz[0..path.len], path);
            pz[path.len] = 0;
            _ = sys.unlink(@ptrCast(&pz));
        };

        const dims = probe_media(path) orelse return null;
        const sz = smart_resize(dims.height, dims.width, @min(max_pixels, max_patches * 256));
        const frame_bytes: usize = @as(usize, sz.height) * sz.width * 3;
        const rgb = sys.alloc_zeroed(u8, frame_bytes);
        defer sys.free_slice(u8, rgb);

        var cmd_buf: [2048]u8 = undefined;
        const cmd = std.fmt.bufPrint(&cmd_buf, "ffmpeg -v error -i '{s}' -frames:v 1 -vf scale={d}:{d}:flags=bicubic -f rawvideo -pix_fmt rgb24 -\x00", .{
            path, sz.width, sz.height,
        }) catch return null;
        const got = run_popen_read(@ptrCast(cmd[0 .. cmd.len - 1 :0]), rgb);
        if (got < frame_bytes) {
            sys.eprint("[vision] ffmpeg image decode failed (got {d}/{d} bytes for '{s}')\n", .{ got, frame_bytes, path });
            return null;
        }

        const h_p: u32 = sz.height / 16;
        const w_p: u32 = sz.width / 16;
        const toks: u32 = (h_p / 2) * (w_p / 2);
        const out_embeds = sys.alloc_zeroed(f32, @as(usize, toks) * vis_out_dim);

        self.run_frame_pair(rgb, rgb, sz.height, sz.width, out_embeds);
        return .{
            .is_video = false,
            .grid_t = 1,
            .grid_h = h_p,
            .grid_w = w_p,
            .tokens_per_slice = toks,
            .embeds = out_embeds,
        };
    }

    /// Encode a video (path or data:video/...;base64,...) into T frame pairs x [H_m * W_m, 5120] FP32 embeddings.
    pub fn encode_video(self: *Qwen38Vision, src: []const u8, target_fps: f32, max_frames: u32, max_frame_pixels: u32) ?EncodedMedia {
        if (!self.ensure_loaded()) return null;
        var tmp_buf: [256]u8 = undefined;
        var is_tmp = false;
        const path = materialize_media_source(src, &tmp_buf, &is_tmp) orelse return null;
        defer if (is_tmp) {
            var pz: [256]u8 = undefined;
            @memcpy(pz[0..path.len], path);
            pz[path.len] = 0;
            _ = sys.unlink(@ptrCast(&pz));
        };

        const dims = probe_media(path) orelse return null;
        const clamped_max_f: u32 = @max(2, @min(max_frames, 128) & ~@as(u32, 1));
        var eff_fps: f32 = if (target_fps > 0.05) target_fps else 1.0;
        if (dims.duration > 0.1) {
            const est = dims.duration * eff_fps;
            if (est > @as(f32, @floatFromInt(clamped_max_f))) {
                eff_fps = @as(f32, @floatFromInt(clamped_max_f)) / dims.duration;
            }
        }
        const sz = smart_resize(dims.height, dims.width, @min(max_frame_pixels, max_patches * 256));
        const frame_bytes: usize = @as(usize, sz.height) * sz.width * 3;
        const max_buf_bytes: usize = frame_bytes * clamped_max_f;
        const all_rgb = sys.alloc_zeroed(u8, max_buf_bytes);
        defer sys.free_slice(u8, all_rgb);

        var cmd_buf: [2048]u8 = undefined;
        const cmd = std.fmt.bufPrint(&cmd_buf, "ffmpeg -v error -i '{s}' -vf \"fps={d:.4},scale={d}:{d}:flags=bicubic\" -frames:v {d} -f rawvideo -pix_fmt rgb24 -\x00", .{
            path, eff_fps, sz.width, sz.height, clamped_max_f,
        }) catch return null;
        const got = run_popen_read(@ptrCast(cmd[0 .. cmd.len - 1 :0]), all_rgb);
        var n_frames: usize = got / frame_bytes;
        if (n_frames == 0) {
            sys.eprint("[vision] ffmpeg video decode yielded 0 frames for '{s}'\n", .{path});
            return null;
        }
        // Pad odd frame count by duplicating the last frame
        if ((n_frames & 1) == 1) {
            if (n_frames < clamped_max_f) {
                @memcpy(
                    all_rgb[n_frames * frame_bytes .. (n_frames + 1) * frame_bytes],
                    all_rgb[(n_frames - 1) * frame_bytes .. n_frames * frame_bytes],
                );
                n_frames += 1;
            } else {
                n_frames -= 1;
            }
        }
        const grid_t: u32 = @intCast(n_frames / 2);
        const h_p: u32 = sz.height / 16;
        const w_p: u32 = sz.width / 16;
        const toks: u32 = (h_p / 2) * (w_p / 2);
        const out_embeds = sys.alloc_zeroed(f32, @as(usize, grid_t) * toks * vis_out_dim);

        var res: EncodedMedia = .{
            .is_video = true,
            .grid_t = grid_t,
            .grid_h = h_p,
            .grid_w = w_p,
            .tokens_per_slice = toks,
            .embeds = out_embeds,
        };

        var k: u32 = 0;
        while (k < grid_t) : (k += 1) {
            const f0 = all_rgb[(2 * k) * frame_bytes .. (2 * k + 1) * frame_bytes];
            const f1 = all_rgb[(2 * k + 1) * frame_bytes .. (2 * k + 2) * frame_bytes];
            const dst = out_embeds[@as(usize, k) * toks * vis_out_dim .. @as(usize, k + 1) * toks * vis_out_dim];
            self.run_frame_pair(f0, f1, sz.height, sz.width, dst);
            if (k < res.timestamps.len) {
                res.timestamps[k] = (@as(f32, @floatFromInt(2 * k)) + 0.5) / eff_fps;
            }
        }
        sys.print("[vision] Encoded video: {d} frames ({d} pairs) @ {d}x{d} -> {d} visual tokens\n", .{
            n_frames, grid_t, sz.width, sz.height, grid_t * toks,
        });
        return res;
    }

    fn run_frame_pair(
        self: *Qwen38Vision,
        frame0: []const u8,
        frame1: []const u8,
        height: u32,
        width: u32,
        out_f32: []f32,
    ) void {
        const h_p: usize = height / 16;
        const w_p: usize = width / 16;
        const h_m: usize = h_p / 2;
        const w_m: usize = w_p / 2;
        const S: usize = h_p * w_p;
        sys.check(S <= max_patches);

        // Pack patches in exact 2x2 merge-block order: [mb_h, mb_w, sh(2), sw(2), C(3), t(2), py(16), px(16)]
        const scale: f32 = 2.0 / 255.0; // (px/255 - 0.5) / 0.5 = px * (2/255) - 1.0
        var p_idx: usize = 0;
        var mb_h: usize = 0;
        while (mb_h < h_m) : (mb_h += 1) {
            var mb_w: usize = 0;
            while (mb_w < w_m) : (mb_w += 1) {
                var sub: usize = 0;
                while (sub < 4) : (sub += 1) {
                    const hp = mb_h * 2 + (sub >> 1);
                    const wp = mb_w * 2 + (sub & 1);
                    const dst = self.h_patches_bf16[p_idx * vis_patch_in .. (p_idx + 1) * vis_patch_in];
                    var c: usize = 0;
                    while (c < 3) : (c += 1) {
                        var t: usize = 0;
                        while (t < 2) : (t += 1) {
                            const fbuf = if (t == 0) frame0 else frame1;
                            const base_off = (c * 2 + t) * 256;
                            var py: usize = 0;
                            while (py < 16) : (py += 1) {
                                const y = hp * 16 + py;
                                const row_off = y * width * 3;
                                var px: usize = 0;
                                while (px < 16) : (px += 1) {
                                    const x = wp * 16 + px;
                                    const val = @as(f32, @floatFromInt(fbuf[row_off + x * 3 + c])) * scale - 1.0;
                                    dst[base_off + py * 16 + px] = f32_to_bf16(val);
                                }
                            }
                        }
                    }
                    p_idx += 1;
                }
            }
        }

        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
            self.c_scratch.patches_bf16.?,
            @ptrCast(self.h_patches_bf16.ptr),
            S * vis_patch_in * 2,
            self.stream,
        ));
        cuda.qwen38_vision_encode_frame_pair(&self.c_weights, &self.c_scratch, @intCast(h_p), @intCast(w_p), self.stream);
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(
            @ptrCast(out_f32.ptr),
            @ptrCast(self.c_scratch.out_f32.?),
            (S / 4) * vis_out_dim * 4,
            self.stream,
        ));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));
    }
};

/// Helper for assembling token IDs + exact 3D M-RoPE pos3 + visual spans for Qwen3.8 multimodal prompts.
pub const MMPrompt = struct {
    tokens: []i32,
    pos3: []i32, // [3 * len] -> (t, h, w) per token
    vis_embeds: []f32, // flat [vis_tok_count * 5120]
    spans: [256]VisSpan = undefined,
    span_count: usize = 0,
    len: usize = 0,
    vis_tok_count: usize = 0,
    cur_pos: i32 = 0,
    cap_tokens: usize,
    cap_vis_tokens: usize,

    pub fn init(cap_tokens: usize, cap_vis_tokens: usize) MMPrompt {
        return .{
            .tokens = sys.alloc_zeroed(i32, cap_tokens),
            .pos3 = sys.alloc_zeroed(i32, cap_tokens * 3),
            .vis_embeds = sys.alloc_zeroed(f32, cap_vis_tokens * qw.hidden_dim),
            .cap_tokens = cap_tokens,
            .cap_vis_tokens = cap_vis_tokens,
        };
    }

    pub fn deinit(self: *MMPrompt) void {
        sys.free_slice(i32, self.tokens);
        sys.free_slice(i32, self.pos3);
        sys.free_slice(f32, self.vis_embeds);
    }

    pub fn push_text(self: *MMPrompt, tok: *const tokenizer_mod.Tokenizer, scratch: *tokenizer_mod.TokenizerScratch, text: []const u8) void {
        if (text.len == 0 or self.len >= self.cap_tokens) return;
        const n = tok.encode_into(text, true, scratch, self.tokens[self.len..self.cap_tokens]);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            const idx = self.len + i;
            self.pos3[idx * 3 + 0] = self.cur_pos;
            self.pos3[idx * 3 + 1] = self.cur_pos;
            self.pos3[idx * 3 + 2] = self.cur_pos;
            self.cur_pos += 1;
        }
        self.len += n;
    }

    pub fn push_single_token(self: *MMPrompt, tid: i32) void {
        if (self.len >= self.cap_tokens) return;
        const idx = self.len;
        self.tokens[idx] = tid;
        self.pos3[idx * 3 + 0] = self.cur_pos;
        self.pos3[idx * 3 + 1] = self.cur_pos;
        self.pos3[idx * 3 + 2] = self.cur_pos;
        self.cur_pos += 1;
        self.len += 1;
    }

    /// Emits exact Qwen3.8 image or timestamped video tokens + 3D M-RoPE coordinates.
    pub fn push_media(self: *MMPrompt, tok: *const tokenizer_mod.Tokenizer, scratch: *tokenizer_mod.TokenizerScratch, media: *const EncodedMedia) void {
        const h_m: i32 = @intCast(media.grid_h / 2);
        const w_m: i32 = @intCast(media.grid_w / 2);
        const slice_toks: usize = @intCast(media.tokens_per_slice);
        const pad_id: i32 = if (media.is_video) id_video_pad else id_image_pad;

        var t: u32 = 0;
        while (t < media.grid_t) : (t += 1) {
            if (media.is_video) {
                var tbuf: [64]u8 = undefined;
                const ts = if (t < media.timestamps.len) media.timestamps[t] else @as(f32, @floatFromInt(t));
                const tstr = std.fmt.bufPrint(&tbuf, "<{d:.1} seconds>", .{ts}) catch "<0.0 seconds>";
                self.push_text(tok, scratch, tstr);
            }
            self.push_single_token(id_vision_start);

            if (self.len + slice_toks > self.cap_tokens or self.vis_tok_count + slice_toks > self.cap_vis_tokens or self.span_count >= self.spans.len) {
                self.push_single_token(id_vision_end);
                break;
            }

            const p_off = self.len;
            const e_off = self.vis_tok_count;
            const src_embeds = media.embeds[@as(usize, t) * slice_toks * vis_out_dim .. @as(usize, t + 1) * slice_toks * vis_out_dim];
            @memcpy(
                self.vis_embeds[e_off * vis_out_dim .. (e_off + slice_toks) * vis_out_dim],
                src_embeds,
            );

            var r: i32 = 0;
            var k: usize = 0;
            while (r < h_m) : (r += 1) {
                var c: i32 = 0;
                while (c < w_m) : (c += 1) {
                    const idx = p_off + k;
                    self.tokens[idx] = pad_id;
                    self.pos3[idx * 3 + 0] = self.cur_pos;
                    self.pos3[idx * 3 + 1] = self.cur_pos + r;
                    self.pos3[idx * 3 + 2] = self.cur_pos + c;
                    k += 1;
                }
            }
            self.spans[self.span_count] = .{
                .prompt_offset = p_off,
                .embed_offset = e_off,
                .token_count = slice_toks,
            };
            self.span_count += 1;
            self.len += slice_toks;
            self.vis_tok_count += slice_toks;
            self.cur_pos += @max(h_m, w_m);

            self.push_single_token(id_vision_end);
        }
    }

    pub fn mrope_delta(self: *const MMPrompt) i32 {
        return self.cur_pos - @as(i32, @intCast(self.len));
    }
};

// ============================================================================
// Internal Helpers
// ============================================================================

inline fn align256(bytes: u64) u64 {
    return (bytes + 255) & ~@as(u64, 255);
}

inline fn f32_to_bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% 0x7FFF +% lsb;
    return @intCast(rounded >> 16);
}

fn upload_tensor(arena: *arena_mod.GpuArena, set: *const safetensors.SafetensorsSet, name: []const u8) *anyopaque {
    const ref = set.require(name);
    const dev = arena.alloc_raw(ref.meta.byte_length);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dev, ref.ptr(), @intCast(ref.meta.byte_length)));
    return dev;
}

fn upload_block_tensor(arena: *arena_mod.GpuArena, set: *const safetensors.SafetensorsSet, nbuf: []u8, l: usize, suf: []const u8) *anyopaque {
    const nm = std.fmt.bufPrint(nbuf, "model.visual.blocks.{d}.{s}", .{ l, suf }) catch unreachable;
    return upload_tensor(arena, set, nm);
}

const MediaProbe = struct {
    width: u32,
    height: u32,
    duration: f32,
};

fn probe_media(path: []const u8) ?MediaProbe {
    var cmd_buf: [2048]u8 = undefined;
    const cmd = std.fmt.bufPrint(&cmd_buf, "ffprobe -v error -select_streams v:0 -show_entries stream=width,height -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 '{s}'\x00", .{path}) catch return null;
    var out_buf: [256]u8 = undefined;
    const n = run_popen_read(@ptrCast(cmd[0 .. cmd.len - 1 :0]), &out_buf);
    if (n == 0) return null;
    const s = out_buf[0..n];
    var it = std.mem.tokenizeAny(u8, s, " \r\n\t");
    const w_s = it.next() orelse return null;
    const h_s = it.next() orelse return null;
    const d_s = it.next();
    const w = std.fmt.parseInt(u32, w_s, 10) catch return null;
    const h = std.fmt.parseInt(u32, h_s, 10) catch return null;
    if (w == 0 or h == 0) return null;
    const dur: f32 = if (d_s) |ds| (std.fmt.parseFloat(f32, ds) catch 0.0) else 0.0;
    return .{ .width = w, .height = h, .duration = dur };
}

fn smart_resize(orig_h: u32, orig_w: u32, max_pixels: u32) struct { height: u32, width: u32 } {
    const factor: f64 = 32.0;
    var h: f64 = @floatFromInt(orig_h);
    var w: f64 = @floatFromInt(orig_w);
    const mp: f64 = @floatFromInt(max_pixels);
    const minp: f64 = 64.0 * 64.0;
    if (h * w > mp) {
        const beta = @sqrt((h * w) / mp);
        h = @floor(h / beta / factor) * factor;
        w = @floor(w / beta / factor) * factor;
    } else if (h * w < minp) {
        const beta = @sqrt(minp / (h * w));
        h = @ceil(h * beta / factor) * factor;
        w = @ceil(w * beta / factor) * factor;
    } else {
        h = @round(h / factor) * factor;
        w = @round(w / factor) * factor;
    }
    const fh: u32 = @max(32, @as(u32, @intFromFloat(h)));
    const fw: u32 = @max(32, @as(u32, @intFromFloat(w)));
    return .{ .height = fh, .width = fw };
}

fn run_popen_read(cmd_z: [*:0]const u8, dst: []u8) usize {
    const fp = sys.popen(cmd_z, "r") orelse return 0;
    defer _ = sys.pclose(fp);
    var total: usize = 0;
    while (total < dst.len) {
        const got = sys.fread(dst[total..].ptr, 1, dst.len - total, fp);
        if (got == 0) break;
        total += got;
    }
    return total;
}

/// Converts a data URI (base64), file:// URI, Windows drive path, or POSIX path into a readable local path.
fn materialize_media_source(src: []const u8, out_buf: []u8, is_tmp: *bool) ?[]const u8 {
    is_tmp.* = false;
    if (std.mem.startsWith(u8, src, "data:")) {
        const comma = std.mem.indexOfScalar(u8, src, ',') orelse return null;
        const b64 = src[comma + 1 ..];
        const decoded_max = (b64.len / 4) * 3 + 4;
        const raw = sys.alloc_zeroed(u8, decoded_max);
        defer sys.free_slice(u8, raw);
        const dec_len = decode_base64(b64, raw);
        if (dec_len == 0) return null;

        const ext: []const u8 = if (std.mem.indexOf(u8, src[0..comma], "mp4") != null)
            "mp4"
        else if (std.mem.indexOf(u8, src[0..comma], "webm") != null)
            "webm"
        else if (std.mem.indexOf(u8, src[0..comma], "png") != null)
            "png"
        else if (std.mem.indexOf(u8, src[0..comma], "webp") != null)
            "webp"
        else
            "bin";

        const path_z = std.fmt.bufPrint(out_buf, "/tmp/le5090_vis_{d}.{s}\x00", .{ sys.monotonic_ns(), ext }) catch return null;
        const fd = sys.open(@ptrCast(path_z[0 .. path_z.len - 1 :0]), sys.O_WRONLY | sys.O_CREAT | sys.O_TRUNC, @as(c_uint, 0o600));
        if (fd < 0) return null;
        defer _ = sys.close(fd);
        if (!sys.write_all(fd, raw[0..dec_len])) return null;
        is_tmp.* = true;
        return path_z[0 .. path_z.len - 1];
    }

    var p = src;
    if (std.mem.startsWith(u8, p, "file://")) {
        p = p["file://".len..];
        if (p.len >= 3 and p[0] == '/' and p[2] == ':') p = p[1..];
    }
    // Convert Windows drive path (e.g. C:\foo\bar) to WSL2 /mnt/c/foo/bar
    if (p.len >= 3 and p[1] == ':' and (p[2] == '\\' or p[2] == '/')) {
        const drv = std.ascii.toLower(p[0]);
        var w = sys.BufWriter.init(out_buf);
        if (!w.put_fmt("/mnt/{c}/", .{drv})) return null;
        for (p[3..]) |ch| {
            if (!w.put_byte(if (ch == '\\') '/' else ch)) return null;
        }
        return w.slice();
    }
    if (p.len >= out_buf.len) return null;
    @memcpy(out_buf[0..p.len], p);
    return out_buf[0..p.len];
}

fn decode_base64(input: []const u8, out: []u8) usize {
    var acc: u32 = 0;
    var bits: u5 = 0;
    var oi: usize = 0;
    for (input) |ch| {
        const v: u32 = if (ch >= 'A' and ch <= 'Z')
            ch - 'A'
        else if (ch >= 'a' and ch <= 'z')
            ch - 'a' + 26
        else if (ch >= '0' and ch <= '9')
            ch - '0' + 52
        else if (ch == '+' or ch == '-')
            62
        else if (ch == '/' or ch == '_')
            63
        else
            continue;
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (oi < out.len) {
                out[oi] = @intCast((acc >> bits) & 0xFF);
                oi += 1;
            }
        }
    }
    return oi;
}

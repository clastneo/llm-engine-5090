// Clean-room Native Inkling-2-Mini 23-Layer ViT Vision Encoder with Zero-Standby-VRAM lazy loading.
// Supports PNG/JPEG/WEBP files, file:// URIs, Windows paths (in WSL2), and base64 data:image/... URIs via ffmpeg.

const std = @import("std");
const arena_mod = @import("arena.zig");
const cuda = @import("cuda.zig");
const iw = @import("inkling2_weights.zig");
const safetensors = @import("safetensors.zig");
const sys = @import("sys.zig");

pub const vis_depth: usize = 23;
pub const vis_dim: usize = 1024;
pub const vis_mlp_dim: usize = 4096;
pub const vis_out_dim: usize = iw.hidden_dim; // 2304
pub const vis_patch_size: usize = 20;
pub const vis_merge_size: usize = 2;
pub const vis_patch_in: usize = vis_patch_size * vis_patch_size * 3; // 1200 (HWC)
pub const max_patches: usize = 4096; // up to 1280x1280 -> 1024 visual tokens
pub const id_image_placeholder: i32 = 200054; // <|unused_200054|>

pub const Ink2EncodedImage = struct {
    rows: u32 = 0, // H_tok
    cols: u32 = 0, // W_tok
    token_count: u32 = 0, // rows * cols
    embeds: []f32 = &.{}, // [token_count * 2304] FP32 host buffer

    pub fn deinit(self: *Ink2EncodedImage) void {
        sys.free_slice(f32, self.embeds);
        self.* = .{};
    }
};

pub const Ink2VisSpan = struct {
    prompt_offset: usize,
    embed_offset: usize, // in tokens (* 2304 floats)
    token_count: usize,
};

pub const Inkling2Vision = struct {
    model_dir_buf: [1024]u8 = undefined,
    model_dir_len: usize = 0,
    loaded: bool = false,

    stream: ?*anyopaque = null,
    arena: arena_mod.GpuArena = .{},
    c_weights: cuda.CInk2VisWeights = .{},
    c_scratch: cuda.CInk2VisScratch = .{},
    h_patches_bf16: []u16 = &.{},

    pub fn init(self: *Inkling2Vision, dir: []const u8) void {
        self.* = .{};
        const n = @min(dir.len, self.model_dir_buf.len - 1);
        @memcpy(self.model_dir_buf[0..n], dir[0..n]);
        self.model_dir_buf[n] = 0;
        self.model_dir_len = n;
    }

    pub fn deinit(self: *Inkling2Vision) void {
        if (self.loaded) {
            sys.free_slice(u16, self.h_patches_bf16);
            self.arena.deinit();
            if (self.stream) |s| _ = cuda.le5090_cuda_stream_destroy(s);
        }
        self.* = .{};
    }

    fn model_dir(self: *const Inkling2Vision) []const u8 {
        return self.model_dir_buf[0..self.model_dir_len];
    }

    pub fn ensure_loaded(self: *Inkling2Vision) bool {
        if (self.loaded) return true;
        const t0 = sys.monotonic_ns();
        var set: safetensors.SafetensorsSet = .{};
        if (!set.open_dir(self.model_dir())) {
            sys.eprint("[ink2-vision] Failed to open safetensors in {s}\n", .{self.model_dir()});
            return false;
        }
        defer set.close_all();

        if (set.find("model.visual.backbone.embeddings.patch_embedding.weight") == null) {
            sys.eprint("[ink2-vision] Checkpoint has no model.visual.* weights\n", .{});
            return false;
        }

        sys.check_cuda(cuda.le5090_cuda_stream_create(&self.stream));

        // Pass 1: measure GPU arena
        var total: u64 = 0;
        var nbuf: [160]u8 = undefined;
        const globals = [_][]const u8{
            "model.visual.backbone.embeddings.class_embedding",
            "model.visual.backbone.embeddings.cls_position_embedding",
            "model.visual.backbone.embeddings.patch_embedding.weight",
            "model.visual.backbone.embeddings.position_embedding",
            "model.visual.backbone.ln_pre.weight",
            "model.visual.backbone.ln_pre.bias",
            "model.visual.proj_in.weight",
            "model.visual.proj_out.weight",
        };
        for (globals) |nm| total += align256(set.require(nm).meta.byte_length);

        const suffixes = [_][]const u8{
            "ln_1.weight", "ln_1.bias",
            "self_attn.q_proj.weight", "self_attn.q_proj.bias",
            "self_attn.k_proj.weight", "self_attn.k_proj.bias",
            "self_attn.v_proj.weight", "self_attn.v_proj.bias",
            "self_attn.out_proj.weight", "self_attn.out_proj.bias",
            "ls_1.gamma",
            "ln_2.weight", "ln_2.bias",
            "mlp.c_fc.weight", "mlp.c_fc.bias",
            "mlp.c_proj.weight", "mlp.c_proj.bias",
            "ls_2.gamma",
        };
        var l: usize = 0;
        while (l < vis_depth) : (l += 1) {
            for (suffixes) |suf| {
                const nm = std.fmt.bufPrint(&nbuf, "model.visual.backbone.layers.{d}.{s}", .{ l, suf }) catch unreachable;
                total += align256(set.require(nm).meta.byte_length);
            }
        }

        const max_s: u64 = max_patches + 1;
        total += align256(max_patches * vis_patch_in * 2); // patches_bf16
        total += align256(max_s * vis_dim * 4); // hidden_f32
        total += align256(max_s * vis_dim * 2); // norm_bf16
        total += align256(max_s * vis_dim * 4) * 3; // q, k, v_f32
        total += align256(max_s * vis_dim * 2); // attn_bf16
        total += align256(max_s * vis_mlp_dim * 4); // mlp_f32
        total += align256(max_s * vis_mlp_dim * 2); // mlp_bf16
        total += align256((max_patches / 4) * vis_out_dim * 4); // out_f32

        self.arena = arena_mod.GpuArena.init(total);

        // Pass 2: upload weights
        self.c_weights.class_emb = upload(&self.arena, &set, "model.visual.backbone.embeddings.class_embedding");
        self.c_weights.cls_pos_emb = upload(&self.arena, &set, "model.visual.backbone.embeddings.cls_position_embedding");
        self.c_weights.patch_w = upload(&self.arena, &set, "model.visual.backbone.embeddings.patch_embedding.weight");
        self.c_weights.pos_emb = upload(&self.arena, &set, "model.visual.backbone.embeddings.position_embedding");
        self.c_weights.ln_pre_w = upload(&self.arena, &set, "model.visual.backbone.ln_pre.weight");
        self.c_weights.ln_pre_b = upload(&self.arena, &set, "model.visual.backbone.ln_pre.bias");
        self.c_weights.proj_in_w = upload(&self.arena, &set, "model.visual.proj_in.weight");
        self.c_weights.proj_out_w = upload(&self.arena, &set, "model.visual.proj_out.weight");

        l = 0;
        while (l < vis_depth) : (l += 1) {
            var b = &self.c_weights.blocks[l];
            b.ln1_w = upload_blk(&self.arena, &set, &nbuf, l, "ln_1.weight");
            b.ln1_b = upload_blk(&self.arena, &set, &nbuf, l, "ln_1.bias");
            b.q_w = upload_blk(&self.arena, &set, &nbuf, l, "self_attn.q_proj.weight");
            b.q_b = upload_blk(&self.arena, &set, &nbuf, l, "self_attn.q_proj.bias");
            b.k_w = upload_blk(&self.arena, &set, &nbuf, l, "self_attn.k_proj.weight");
            b.k_b = upload_blk(&self.arena, &set, &nbuf, l, "self_attn.k_proj.bias");
            b.v_w = upload_blk(&self.arena, &set, &nbuf, l, "self_attn.v_proj.weight");
            b.v_b = upload_blk(&self.arena, &set, &nbuf, l, "self_attn.v_proj.bias");
            b.out_w = upload_blk(&self.arena, &set, &nbuf, l, "self_attn.out_proj.weight");
            b.out_b = upload_blk(&self.arena, &set, &nbuf, l, "self_attn.out_proj.bias");
            b.ls1_g = upload_blk(&self.arena, &set, &nbuf, l, "ls_1.gamma");
            b.ln2_w = upload_blk(&self.arena, &set, &nbuf, l, "ln_2.weight");
            b.ln2_b = upload_blk(&self.arena, &set, &nbuf, l, "ln_2.bias");
            b.fc1_w = upload_blk(&self.arena, &set, &nbuf, l, "mlp.c_fc.weight");
            b.fc1_b = upload_blk(&self.arena, &set, &nbuf, l, "mlp.c_fc.bias");
            b.fc2_w = upload_blk(&self.arena, &set, &nbuf, l, "mlp.c_proj.weight");
            b.fc2_b = upload_blk(&self.arena, &set, &nbuf, l, "mlp.c_proj.bias");
            b.ls2_g = upload_blk(&self.arena, &set, &nbuf, l, "ls_2.gamma");
        }

        self.c_scratch = .{
            .patches_bf16 = self.arena.alloc_raw(max_patches * vis_patch_in * 2),
            .hidden_f32 = self.arena.alloc_many(f32, max_s * vis_dim),
            .norm_bf16 = self.arena.alloc_raw(max_s * vis_dim * 2),
            .q_f32 = self.arena.alloc_many(f32, max_s * vis_dim),
            .k_f32 = self.arena.alloc_many(f32, max_s * vis_dim),
            .v_f32 = self.arena.alloc_many(f32, max_s * vis_dim),
            .attn_bf16 = self.arena.alloc_raw(max_s * vis_dim * 2),
            .mlp_f32 = self.arena.alloc_many(f32, max_s * vis_mlp_dim),
            .mlp_bf16 = self.arena.alloc_raw(max_s * vis_mlp_dim * 2),
            .out_f32 = self.arena.alloc_many(f32, (max_patches / 4) * vis_out_dim),
        };
        sys.check(self.arena.used == self.arena.cap);

        self.h_patches_bf16 = sys.alloc_zeroed(u16, max_patches * vis_patch_in);
        self.loaded = true;
        const dt = @as(f64, @floatFromInt(sys.monotonic_ns() - t0)) / 1e9;
        sys.print("[ink2-vision] Lazy-loaded 23L Inkling-2 ViT in {d:.2}s (VRAM={d:.2} GiB)\n", .{
            dt, @as(f64, @floatFromInt(self.arena.cap)) / (1024.0 * 1024.0 * 1024.0),
        });
        return true;
    }

    pub fn encode_image(self: *Inkling2Vision, src: []const u8, max_pixels: u32) ?Ink2EncodedImage {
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

        const dims = probe_image(path) orelse return null;
        const sz = smart_resize_40(dims.height, dims.width, @min(max_pixels, max_patches * 400));
        const frame_bytes: usize = @as(usize, sz.height) * sz.width * 3;
        const rgb = sys.alloc_zeroed(u8, frame_bytes);
        defer sys.free_slice(u8, rgb);

        var cmd_buf: [2048]u8 = undefined;
        const cmd = std.fmt.bufPrint(&cmd_buf, "ffmpeg -v error -i '{s}' -frames:v 1 -vf scale={d}:{d}:flags=bicubic -f rawvideo -pix_fmt rgb24 -\x00", .{
            path, sz.width, sz.height,
        }) catch return null;
        const got = run_popen_read(@ptrCast(cmd[0 .. cmd.len - 1 :0]), rgb);
        if (got < frame_bytes) {
            sys.eprint("[ink2-vision] ffmpeg decode failed ({d}/{d} bytes for '{s}')\n", .{ got, frame_bytes, path });
            return null;
        }

        const h_p: usize = sz.height / vis_patch_size;
        const w_p: usize = sz.width / vis_patch_size;
        const rows: usize = h_p / vis_merge_size;
        const cols: usize = w_p / vis_merge_size;
        const n_patches: usize = h_p * w_p;
        const n_toks: usize = rows * cols;
        sys.check(n_patches <= max_patches);

        // Pack patches in Inkling-2 order: [rows, cols, sh(2), sw(2), py(20), px(20), c(3)] HWC in [-1, 1]
        const scale: f32 = 2.0 / 255.0;
        var p_idx: usize = 0;
        var mb_h: usize = 0;
        while (mb_h < rows) : (mb_h += 1) {
            var mb_w: usize = 0;
            while (mb_w < cols) : (mb_w += 1) {
                var sub: usize = 0;
                while (sub < 4) : (sub += 1) {
                    const hp = mb_h * 2 + (sub >> 1);
                    const wp = mb_w * 2 + (sub & 1);
                    const dst = self.h_patches_bf16[p_idx * vis_patch_in .. (p_idx + 1) * vis_patch_in];
                    var py: usize = 0;
                    while (py < vis_patch_size) : (py += 1) {
                        const y = hp * vis_patch_size + py;
                        const row_off = y * sz.width * 3;
                        var px: usize = 0;
                        while (px < vis_patch_size) : (px += 1) {
                            const x = wp * vis_patch_size + px;
                            const src_off = row_off + x * 3;
                            const dst_off = (py * vis_patch_size + px) * 3;
                            dst[dst_off + 0] = f32_to_bf16(@as(f32, @floatFromInt(rgb[src_off + 0])) * scale - 1.0);
                            dst[dst_off + 1] = f32_to_bf16(@as(f32, @floatFromInt(rgb[src_off + 1])) * scale - 1.0);
                            dst[dst_off + 2] = f32_to_bf16(@as(f32, @floatFromInt(rgb[src_off + 2])) * scale - 1.0);
                        }
                    }
                    p_idx += 1;
                }
            }
        }

        const out_embeds = sys.alloc_zeroed(f32, n_toks * vis_out_dim);
        sys.check_cuda(cuda.le5090_cuda_memcpy_h2d_async(
            self.c_scratch.patches_bf16.?,
            @ptrCast(self.h_patches_bf16.ptr),
            n_patches * vis_patch_in * 2,
            self.stream,
        ));
        cuda.ink2_vision_encode_image(&self.c_weights, &self.c_scratch, @intCast(h_p), @intCast(w_p), self.stream);
        sys.check_cuda(cuda.le5090_cuda_memcpy_d2h_async(
            @ptrCast(out_embeds.ptr),
            @ptrCast(self.c_scratch.out_f32.?),
            n_toks * vis_out_dim * 4,
            self.stream,
        ));
        sys.check_cuda(cuda.le5090_cuda_stream_sync(self.stream));

        return .{
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .token_count = @intCast(n_toks),
            .embeds = out_embeds,
        };
    }
};

inline fn align256(bytes: u64) u64 {
    return (bytes + 255) & ~@as(u64, 255);
}

inline fn f32_to_bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% 0x7FFF +% lsb;
    return @intCast(rounded >> 16);
}

fn upload(arena: *arena_mod.GpuArena, set: *const safetensors.SafetensorsSet, name: []const u8) *anyopaque {
    const ref = set.require(name);
    const dev = arena.alloc_raw(ref.meta.byte_length);
    sys.check_cuda(cuda.le5090_cuda_memcpy_h2d(dev, ref.ptr(), @intCast(ref.meta.byte_length)));
    return dev;
}

fn upload_blk(arena: *arena_mod.GpuArena, set: *const safetensors.SafetensorsSet, nbuf: []u8, l: usize, suf: []const u8) *anyopaque {
    const nm = std.fmt.bufPrint(nbuf, "model.visual.backbone.layers.{d}.{s}", .{ l, suf }) catch unreachable;
    return upload(arena, set, nm);
}

fn probe_image(path: []const u8) ?struct { width: u32, height: u32 } {
    var cmd_buf: [2048]u8 = undefined;
    const cmd = std.fmt.bufPrint(&cmd_buf, "ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of default=noprint_wrappers=1:nokey=1 '{s}'\x00", .{path}) catch return null;
    var out_buf: [128]u8 = undefined;
    const n = run_popen_read(@ptrCast(cmd[0 .. cmd.len - 1 :0]), &out_buf);
    if (n == 0) return null;
    var it = std.mem.tokenizeAny(u8, out_buf[0..n], " \r\n\t");
    const w = std.fmt.parseInt(u32, it.next() orelse return null, 10) catch return null;
    const h = std.fmt.parseInt(u32, it.next() orelse return null, 10) catch return null;
    if (w == 0 or h == 0) return null;
    return .{ .width = w, .height = h };
}

fn smart_resize_40(orig_h: u32, orig_w: u32, max_pixels: u32) struct { height: u32, width: u32 } {
    const factor: f64 = 40.0;
    var h: f64 = @floatFromInt(orig_h);
    var w: f64 = @floatFromInt(orig_w);
    const mp: f64 = @floatFromInt(max_pixels);
    const minp: f64 = 80.0 * 80.0;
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
    return .{
        .height = @max(40, @as(u32, @intFromFloat(h))),
        .width = @max(40, @as(u32, @intFromFloat(w))),
    };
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

fn materialize_media_source(src: []const u8, out_buf: []u8, is_tmp: *bool) ?[]const u8 {
    is_tmp.* = false;
    if (std.mem.startsWith(u8, src, "data:")) {
        const comma = std.mem.indexOfScalar(u8, src, ',') orelse return null;
        const b64 = src[comma + 1 ..];
        const raw = sys.alloc_zeroed(u8, (b64.len / 4) * 3 + 4);
        defer sys.free_slice(u8, raw);
        const dec_len = decode_base64(b64, raw);
        if (dec_len == 0) return null;
        const ext: []const u8 = if (std.mem.indexOf(u8, src[0..comma], "png") != null)
            "png"
        else if (std.mem.indexOf(u8, src[0..comma], "webp") != null)
            "webp"
        else
            "jpg";
        const path_z = std.fmt.bufPrint(out_buf, "/tmp/le5090_ink2vis_{d}.{s}\x00", .{ sys.monotonic_ns(), ext }) catch return null;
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

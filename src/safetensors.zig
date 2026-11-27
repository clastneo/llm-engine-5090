// Clean-room POSIX mmap multi-shard Safetensors reader for llm-engine-5090.
// Uses Zig standard library StringHashMapUnmanaged + libc allocator for O(1) lookup.

const std = @import("std");
const sys = @import("sys.zig");

pub const TensorMeta = struct {
    data_offset: u64 = 0,
    byte_length: u64 = 0,
};

pub const SafetensorsFile = struct {
    fd: c_int = -1,
    base: ?[*]const u8 = null,
    file_len: u64 = 0,
    data_base: u64 = 0,
    index: std.StringHashMapUnmanaged(TensorMeta) = .empty,

    pub fn open_path(self: *SafetensorsFile, path_z: [*:0]const u8) bool {
        const fd = sys.open(path_z, sys.O_RDONLY);
        if (fd < 0) return false;

        const sz = sys.lseek(fd, 0, sys.SEEK_END);
        if (sz <= 8) {
            _ = sys.close(fd);
            return false;
        }
        const flen: u64 = @intCast(sz);
        const raw = sys.mmap(null, @intCast(flen), sys.PROT_READ, sys.MAP_PRIVATE, fd, 0);
        if (@intFromPtr(raw) == sys.MAP_FAILED_ADDR) {
            _ = sys.close(fd);
            return false;
        }
        const ptr: [*]const u8 = @ptrCast(raw);
        const hdr_len = std.mem.readInt(u64, ptr[0..8], .little);
        if (hdr_len == 0 or 8 + hdr_len > flen) {
            _ = sys.munmap(raw, @intCast(flen));
            _ = sys.close(fd);
            return false;
        }

        self.fd = fd;
        self.base = ptr;
        self.file_len = flen;
        self.data_base = 8 + hdr_len;
        self.index = .empty;

        const hdr = ptr[8 .. 8 + @as(usize, @intCast(hdr_len))];
        self.parse_header(hdr);
        return self.index.count() > 0;
    }

    pub fn close(self: *SafetensorsFile) void {
        self.index.deinit(std.heap.c_allocator);
        if (self.base) |b| {
            _ = sys.munmap(@ptrCast(@constCast(b)), @intCast(self.file_len));
        }
        if (self.fd >= 0) {
            // Release Linux page cache for weight shards immediately after GPU upload
            // so 17-20 GiB of dead safetensors pages don't bloat WSL2 vmmemWSL / Windows RAM!
            _ = sys.posix_fadvise(self.fd, 0, 0, sys.POSIX_FADV_DONTNEED);
            _ = sys.close(self.fd);
        }
        self.* = .{};
    }

    pub fn find(self: *const SafetensorsFile, name: []const u8) ?TensorMeta {
        return self.index.get(name);
    }

    pub fn require(self: *const SafetensorsFile, name: []const u8) TensorMeta {
        return self.find(name) orelse {
            sys.eprint("[safetensors] missing tensor: {s}\n", .{name});
            @panic("missing tensor");
        };
    }

    pub fn slice(self: *const SafetensorsFile, meta: TensorMeta) []const u8 {
        const s = self.data_base + meta.data_offset;
        const e = s + meta.byte_length;
        sys.check(e <= self.file_len);
        return self.base.?[@intCast(s)..@intCast(e)];
    }

    pub fn ptr_of(self: *const SafetensorsFile, meta: TensorMeta) *const anyopaque {
        return @ptrCast(self.slice(meta).ptr);
    }

    fn parse_header(self: *SafetensorsFile, hdr: []const u8) void {
        var p: usize = 0;
        skip_ws(hdr, &p);
        if (p >= hdr.len or hdr[p] != '{') return;
        p += 1;
        while (p < hdr.len) {
            skip_ws(hdr, &p);
            if (p >= hdr.len or hdr[p] == '}') break;
            const key = read_raw_str(hdr, &p) orelse break;
            skip_ws(hdr, &p);
            if (p >= hdr.len or hdr[p] != ':') break;
            p += 1;
            skip_ws(hdr, &p);
            if (std.mem.eql(u8, key, "__metadata__")) {
                skip_val(hdr, &p);
            } else if (p < hdr.len and hdr[p] == '{') {
                p += 1;
                var d0: u64 = 0;
                var d1: u64 = 0;
                var ok = false;
                while (p < hdr.len) {
                    skip_ws(hdr, &p);
                    if (p >= hdr.len or hdr[p] == '}') {
                        if (p < hdr.len) p += 1;
                        break;
                    }
                    const fk = read_raw_str(hdr, &p) orelse break;
                    skip_ws(hdr, &p);
                    if (p < hdr.len and hdr[p] == ':') p += 1;
                    skip_ws(hdr, &p);
                    if (std.mem.eql(u8, fk, "data_offsets") and p < hdr.len and hdr[p] == '[') {
                        p += 1;
                        d0 = read_u64(hdr, &p);
                        skip_ws(hdr, &p);
                        if (p < hdr.len and hdr[p] == ',') p += 1;
                        d1 = read_u64(hdr, &p);
                        skip_ws(hdr, &p);
                        if (p < hdr.len and hdr[p] == ']') p += 1;
                        ok = true;
                    } else {
                        skip_val(hdr, &p);
                    }
                    skip_ws(hdr, &p);
                    if (p < hdr.len and hdr[p] == ',') p += 1;
                }
                if (ok and d1 >= d0) {
                    self.index.put(std.heap.c_allocator, key, .{
                        .data_offset = d0,
                        .byte_length = d1 - d0,
                    }) catch @panic("safetensors index OOM");
                }
            } else {
                skip_val(hdr, &p);
            }
            skip_ws(hdr, &p);
            if (p < hdr.len and hdr[p] == ',') p += 1;
        }
    }
};

pub const TensorRef = struct {
    file: *const SafetensorsFile,
    meta: TensorMeta,

    pub fn slice(self: TensorRef) []const u8 {
        return self.file.slice(self.meta);
    }

    pub fn ptr(self: TensorRef) *const anyopaque {
        return self.file.ptr_of(self.meta);
    }
};

pub const max_shards: usize = 64;

pub const SafetensorsSet = struct {
    shards: [max_shards]SafetensorsFile = @splat(.{}),
    count: usize = 0,

    pub fn open_dir(self: *SafetensorsSet, dir: []const u8) bool {
        self.* = .{};
        var pbuf: [1024]u8 = undefined;
        const single = sys.join_path_z(&pbuf, dir, "/model.safetensors");
        if (self.shards[0].open_path(single)) {
            self.count = 1;
            return true;
        }
        // Standard HF/ModelOpt sharded index (handles model-00001-of-XXXXX, model-moe-01 + model-unquantized, etc.)
        if (self.open_from_index(dir)) return true;

        var total: usize = 1;
        while (total <= max_shards) : (total += 1) {
            const s1 = std.fmt.bufPrint(&pbuf, "{s}/model-00001-of-{d:0>5}.safetensors\x00", .{ dir, total }) catch continue;
            if (self.shards[0].open_path(@ptrCast(s1[0 .. s1.len - 1 :0]))) {
                self.count = 1;
                var idx: usize = 2;
                while (idx <= total) : (idx += 1) {
                    const si = std.fmt.bufPrint(&pbuf, "{s}/model-{d:0>5}-of-{d:0>5}.safetensors\x00", .{ dir, idx, total }) catch {
                        self.close_all();
                        return false;
                    };
                    if (!self.shards[idx - 1].open_path(@ptrCast(si[0 .. si.len - 1 :0]))) {
                        self.close_all();
                        return false;
                    }
                    self.count = idx;
                }
                return true;
            }
        }
        return false;
    }

    fn open_from_index(self: *SafetensorsSet, dir: []const u8) bool {
        var pbuf: [1024]u8 = undefined;
        const idx_path = sys.join_path_z(&pbuf, dir, "/model.safetensors.index.json");
        const fd = sys.open(idx_path, sys.O_RDONLY);
        if (fd < 0) return false;
        defer _ = sys.close(fd);
        const sz = sys.lseek(fd, 0, sys.SEEK_END);
        if (sz <= 8) return false;
        const flen: usize = @intCast(sz);
        const raw = sys.mmap(null, flen, sys.PROT_READ, sys.MAP_PRIVATE, fd, 0);
        if (@intFromPtr(raw) == sys.MAP_FAILED_ADDR) return false;
        defer _ = sys.munmap(raw, flen);

        const data: []const u8 = @as([*]const u8, @ptrCast(raw))[0..flen];
        const wm_pos = std.mem.indexOf(u8, data, "\"weight_map\"") orelse return false;
        var p: usize = wm_pos + "\"weight_map\"".len;
        skip_ws(data, &p);
        if (p >= data.len or data[p] != ':') return false;
        p += 1;
        skip_ws(data, &p);
        if (p >= data.len or data[p] != '{') return false;
        p += 1;

        var seen: [max_shards][]const u8 = @splat("");
        var seen_cnt: usize = 0;

        while (p < data.len) {
            skip_ws(data, &p);
            if (p >= data.len or data[p] == '}') break;
            _ = read_raw_str(data, &p) orelse break; // tensor name
            skip_ws(data, &p);
            if (p >= data.len or data[p] != ':') break;
            p += 1;
            const fname = read_raw_str(data, &p) orelse break;
            skip_ws(data, &p);
            if (p < data.len and data[p] == ',') p += 1;

            var dup = false;
            var k: usize = 0;
            while (k < seen_cnt) : (k += 1) {
                if (std.mem.eql(u8, seen[k], fname)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                if (seen_cnt >= max_shards) {
                    self.close_all();
                    return false;
                }
                seen[seen_cnt] = fname;
                seen_cnt += 1;
            }
        }
        if (seen_cnt == 0) return false;

        var i: usize = 0;
        while (i < seen_cnt) : (i += 1) {
            const sp = std.fmt.bufPrint(&pbuf, "{s}/{s}\x00", .{ dir, seen[i] }) catch {
                self.close_all();
                return false;
            };
            if (!self.shards[i].open_path(@ptrCast(sp[0 .. sp.len - 1 :0]))) {
                self.close_all();
                return false;
            }
            self.count = i + 1;
        }
        return true;
    }

    pub fn close_all(self: *SafetensorsSet) void {
        var i: usize = 0;
        while (i < self.count) : (i += 1) self.shards[i].close();
        self.count = 0;
    }

    pub fn find(self: *const SafetensorsSet, name: []const u8) ?TensorRef {
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            if (self.shards[i].find(name)) |m| {
                return .{ .file = &self.shards[i], .meta = m };
            }
        }
        return null;
    }

    pub fn require(self: *const SafetensorsSet, name: []const u8) TensorRef {
        return self.find(name) orelse {
            sys.eprint("[safetensors] missing tensor across {d} shards: {s}\n", .{ self.count, name });
            @panic("missing tensor in shard set");
        };
    }
};

fn skip_ws(s: []const u8, p: *usize) void {
    while (p.* < s.len and (s[p.*] == ' ' or s[p.*] == '\t' or s[p.*] == '\n' or s[p.*] == '\r')) p.* += 1;
}

fn read_raw_str(s: []const u8, p: *usize) ?[]const u8 {
    skip_ws(s, p);
    if (p.* >= s.len or s[p.*] != '"') return null;
    p.* += 1;
    const start = p.*;
    while (p.* < s.len) {
        if (s[p.*] == '\\') {
            p.* = @min(p.* + 2, s.len);
            continue;
        }
        if (s[p.*] == '"') {
            const out = s[start..p.*];
            p.* += 1;
            return out;
        }
        p.* += 1;
    }
    return null;
}

fn read_u64(s: []const u8, p: *usize) u64 {
    skip_ws(s, p);
    var v: u64 = 0;
    while (p.* < s.len and s[p.*] >= '0' and s[p.*] <= '9') {
        v = v * 10 + (s[p.*] - '0');
        p.* += 1;
    }
    return v;
}

fn skip_val(s: []const u8, p: *usize) void {
    skip_ws(s, p);
    if (p.* >= s.len) return;
    if (s[p.*] == '"') {
        _ = read_raw_str(s, p);
        return;
    }
    if (s[p.*] == '{' or s[p.*] == '[') {
        var depth: i32 = 0;
        while (p.* < s.len) {
            if (s[p.*] == '"') {
                _ = read_raw_str(s, p);
                continue;
            }
            if (s[p.*] == '{' or s[p.*] == '[') depth += 1 else if (s[p.*] == '}' or s[p.*] == ']') {
                depth -= 1;
                p.* += 1;
                if (depth == 0) return;
                continue;
            }
            p.* += 1;
        }
        return;
    }
    while (p.* < s.len and s[p.*] != ',' and s[p.*] != '}' and s[p.*] != ']' and s[p.*] != ' ' and s[p.*] != '\t' and s[p.*] != '\n' and s[p.*] != '\r') p.* += 1;
}

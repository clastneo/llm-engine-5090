// Clean-room Qwen2 / Qwen3 Byte-Level BPE Tokenizer for llm-engine-5090.
// Built with Zig standard library hash maps (StringHashMapUnmanaged / AutoHashMapUnmanaged)
// and exact Qwen3 pre-tokenization (single-digit \p{N}, contractions, Unicode letters, whitespace).

const std = @import("std");
const sys = @import("sys.zig");

const ByteTable = struct {
    cp_to_byte: [512]i16,

    fn init() ByteTable {
        var t: ByteTable = .{ .cp_to_byte = @splat(-1) };
        var direct: [256]bool = @splat(false);
        var b: u32 = 33;
        while (b <= 126) : (b += 1) direct[b] = true;
        b = 161;
        while (b <= 172) : (b += 1) direct[b] = true;
        b = 174;
        while (b <= 255) : (b += 1) direct[b] = true;

        var next_cp: u32 = 256;
        b = 0;
        while (b < 256) : (b += 1) {
            const cp: u32 = if (direct[b]) b else blk: {
                const c = next_cp;
                next_cp += 1;
                break :blk c;
            };
            t.cp_to_byte[cp] = @intCast(b);
        }
        return t;
    }
};

const g_byte_table: ByteTable = ByteTable.init();

const MergeVal = struct {
    rank: u32,
    merged: i32,
};

const SpecialEntry = struct {
    text: []const u8,
    id: i32,
};

pub const TokenizerScratch = struct {
    cps: []u32,
    offs: []u32,
    bpe: []i32,

    pub fn init() TokenizerScratch {
        return .{
            .cps = sys.alloc_zeroed(u32, 1_048_576),
            .offs = sys.alloc_zeroed(u32, 1_048_577),
            .bpe = sys.alloc_zeroed(i32, 65536),
        };
    }

    pub fn deinit(self: *TokenizerScratch) void {
        sys.free_slice(u32, self.cps);
        sys.free_slice(u32, self.offs);
        sys.free_slice(i32, self.bpe);
    }
};

pub const Tokenizer = struct {
    arena: std.heap.ArenaAllocator = std.heap.ArenaAllocator.init(std.heap.c_allocator),
    vocab_map: std.StringHashMapUnmanaged(i32) = .empty,
    merges_map: std.AutoHashMapUnmanaged(u64, MergeVal) = .empty,
    id_to_bytes: [][]const u8 = &.{},
    id_is_special: []bool = &.{},
    specials: [1024]SpecialEntry = undefined,
    special_count: usize = 0,
    byte_to_id: [256]i32 = @splat(0),
    max_id: u32 = 0,

    // Pre-tokenizer dialect (auto-detected from tokenizer.json)
    is_o200k: bool = false,
    is_raon: bool = false,

    // Qwen3.8 control token IDs
    id_im_start: i32 = 248045,
    id_im_end: i32 = 248046,
    id_endoftext: i32 = 248044,
    id_think_open: i32 = 248068,
    id_think_close: i32 = 248069,
    id_tool_call_open: i32 = 248058,
    id_tool_call_close: i32 = 248059,

    // Inkling-2-Mini control token IDs
    id_ink_msg_user: i32 = 200000,
    id_ink_msg_model: i32 = 200001,
    id_ink_msg_system: i32 = 200002,
    id_ink_msg_tool: i32 = 200003,
    id_ink_content_text: i32 = 200004,
    id_ink_content_image: i32 = 200005,
    id_ink_end_sampling: i32 = 200006,
    id_ink_content_thinking: i32 = 200008,
    id_ink_end_message: i32 = 200010,
    id_ink_invoke_tool_json: i32 = 200049,

    pub fn load(self: *Tokenizer, model_dir: []const u8) bool {
        const t0 = sys.monotonic_ns();
        self.arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        const alloc = self.arena.allocator();

        var pbuf: [1024]u8 = undefined;
        const pz = sys.join_path_z(&pbuf, model_dir, "/tokenizer.json");
        const fd = sys.open(pz, sys.O_RDONLY);
        if (fd < 0) {
            sys.eprint("[tokenizer] failed to open {s}/tokenizer.json\n", .{model_dir});
            return false;
        }
        defer _ = sys.close(fd);

        const sz = sys.lseek(fd, 0, sys.SEEK_END);
        if (sz <= 2) return false;
        const flen: usize = @intCast(sz);
        const raw = sys.mmap(null, flen, sys.PROT_READ, sys.MAP_PRIVATE, fd, 0);
        if (@intFromPtr(raw) == sys.MAP_FAILED_ADDR) return false;
        defer _ = sys.munmap(raw, flen);
        const data: []const u8 = @as([*]const u8, @ptrCast(raw))[0..flen];

        const cap: usize = 262_144;
        self.id_to_bytes = alloc.alloc([]const u8, cap) catch return false;
        @memset(self.id_to_bytes, &.{});
        self.id_is_special = alloc.alloc(bool, cap) catch return false;
        @memset(self.id_is_special, false);

        self.vocab_map.ensureTotalCapacity(alloc, 262_144) catch return false;
        self.merges_map.ensureTotalCapacity(alloc, 262_144) catch return false;

        var ub1: [4096]u8 = undefined;
        var ub2: [4096]u8 = undefined;
        var d1: [4096]u8 = undefined;
        var d2: [4096]u8 = undefined;
        var cat: [8192]u8 = undefined;

        var merges_pos: ?usize = null;
        var pos: usize = 0;
        skip_ws(data, &pos);
        if (pos >= data.len or data[pos] != '{') return false;
        pos += 1;

        while (pos < data.len) {
            skip_ws(data, &pos);
            if (pos >= data.len or data[pos] == '}') break;
            const key = parse_json_string(data, &pos, &ub1) orelse return false;
            skip_ws(data, &pos);
            if (pos >= data.len or data[pos] != ':') return false;
            pos += 1;
            skip_ws(data, &pos);

            if (std.mem.eql(u8, key, "added_tokens") and pos < data.len and data[pos] == '[') {
                pos += 1;
                while (pos < data.len) {
                    skip_ws(data, &pos);
                    if (pos >= data.len or data[pos] == ']') {
                        if (pos < data.len) pos += 1;
                        break;
                    }
                    if (data[pos] == '{') {
                        pos += 1;
                        var aid: i32 = -1;
                        var clen: usize = 0;
                        while (pos < data.len) {
                            skip_ws(data, &pos);
                            if (pos >= data.len or data[pos] == '}') {
                                if (pos < data.len) pos += 1;
                                break;
                            }
                            const fk = parse_json_string(data, &pos, &ub1) orelse return false;
                            skip_ws(data, &pos);
                            if (pos < data.len and data[pos] == ':') pos += 1;
                            skip_ws(data, &pos);
                            if (std.mem.eql(u8, fk, "id")) {
                                aid = @intCast(parse_i64(data, &pos));
                            } else if (std.mem.eql(u8, fk, "content")) {
                                const cs = parse_json_string(data, &pos, &ub2) orelse return false;
                                clen = cs.len;
                            } else {
                                skip_json_value(data, &pos);
                            }
                            skip_ws(data, &pos);
                            if (pos < data.len and data[pos] == ',') pos += 1;
                        }
                        if (aid >= 0 and clen > 0 and @as(usize, @intCast(aid)) < cap) {
                            const uid: u32 = @intCast(aid);
                            const dup = alloc.dupe(u8, ub2[0..clen]) catch return false;
                            self.id_to_bytes[uid] = dup;
                            self.id_is_special[uid] = true;
                            if (uid > self.max_id) self.max_id = uid;
                            if (self.special_count < self.specials.len) {
                                self.specials[self.special_count] = .{ .text = dup, .id = aid };
                                self.special_count += 1;
                            }
                        }
                    } else {
                        skip_json_value(data, &pos);
                    }
                    skip_ws(data, &pos);
                    if (pos < data.len and data[pos] == ',') pos += 1;
                }
            } else if (std.mem.eql(u8, key, "model") and pos < data.len and data[pos] == '{') {
                pos += 1;
                while (pos < data.len) {
                    skip_ws(data, &pos);
                    if (pos >= data.len or data[pos] == '}') {
                        if (pos < data.len) pos += 1;
                        break;
                    }
                    const mk = parse_json_string(data, &pos, &ub1) orelse return false;
                    skip_ws(data, &pos);
                    if (pos >= data.len or data[pos] != ':') return false;
                    pos += 1;
                    skip_ws(data, &pos);
                    if (std.mem.eql(u8, mk, "vocab") and pos < data.len and data[pos] == '{') {
                        pos += 1;
                        while (pos < data.len) {
                            skip_ws(data, &pos);
                            if (pos >= data.len or data[pos] == '}') {
                                if (pos < data.len) pos += 1;
                                break;
                            }
                            const tok_s = parse_json_string(data, &pos, &ub1) orelse return false;
                            skip_ws(data, &pos);
                            if (pos < data.len and data[pos] == ':') pos += 1;
                            const id: i32 = @intCast(parse_i64(data, &pos));
                            if (id >= 0 and @as(usize, @intCast(id)) < cap) {
                                const uid: u32 = @intCast(id);
                                const decoded = decode_byte_level(tok_s, &d1);
                                const dup = alloc.dupe(u8, decoded) catch return false;
                                self.id_to_bytes[uid] = dup;
                                if (uid > self.max_id) self.max_id = uid;
                                self.vocab_map.put(alloc, dup, id) catch return false;
                            }
                            skip_ws(data, &pos);
                            if (pos < data.len and data[pos] == ',') pos += 1;
                        }
                    } else if (std.mem.eql(u8, mk, "merges") and pos < data.len and data[pos] == '[') {
                        merges_pos = pos;
                        skip_json_value(data, &pos);
                    } else {
                        skip_json_value(data, &pos);
                    }
                    skip_ws(data, &pos);
                    if (pos < data.len and data[pos] == ',') pos += 1;
                }
            } else {
                skip_json_value(data, &pos);
            }
            skip_ws(data, &pos);
            if (pos < data.len and data[pos] == ',') pos += 1;
        }

        // Parse BPE merges
        if (merges_pos) |mstart| {
            var mp: usize = mstart + 1;
            var rank: u32 = 0;
            while (mp < data.len) {
                skip_ws(data, &mp);
                if (mp >= data.len or data[mp] == ']') break;
                var sa: []const u8 = &.{};
                var sb: []const u8 = &.{};
                if (data[mp] == '[') {
                    mp += 1;
                    sa = parse_json_string(data, &mp, &ub1) orelse break;
                    skip_ws(data, &mp);
                    if (mp < data.len and data[mp] == ',') mp += 1;
                    sb = parse_json_string(data, &mp, &ub2) orelse break;
                    skip_ws(data, &mp);
                    if (mp < data.len and data[mp] == ']') mp += 1;
                } else if (data[mp] == '"') {
                    const pair = parse_json_string(data, &mp, &ub1) orelse break;
                    if (std.mem.indexOfScalar(u8, pair, ' ')) |sp| {
                        sa = pair[0..sp];
                        sb = pair[sp + 1 ..];
                    }
                } else {
                    skip_json_value(data, &mp);
                }
                if (sa.len > 0 and sb.len > 0) {
                    const ra = decode_byte_level(sa, &d1);
                    const rb = decode_byte_level(sb, &d2);
                    if (self.vocab_map.get(ra)) |ida| {
                        if (self.vocab_map.get(rb)) |idb| {
                            if (ra.len + rb.len <= cat.len) {
                                @memcpy(cat[0..ra.len], ra);
                                @memcpy(cat[ra.len .. ra.len + rb.len], rb);
                                if (self.vocab_map.get(cat[0 .. ra.len + rb.len])) |idab| {
                                    const pk: u64 = (@as(u64, @as(u32, @intCast(ida))) << 32) | @as(u64, @as(u32, @intCast(idb)));
                                    self.merges_map.put(alloc, pk, .{ .rank = rank, .merged = idab }) catch return false;
                                }
                            }
                        }
                    }
                }
                rank += 1;
                skip_ws(data, &mp);
                if (mp < data.len and data[mp] == ',') mp += 1;
            }
        }

        var bv: u32 = 0;
        while (bv < 256) : (bv += 1) {
            const single: [1]u8 = .{@intCast(bv)};
            self.byte_to_id[bv] = self.vocab_map.get(&single) orelse 0;
        }

        // Longest-first sort for special token matching
        var i: usize = 1;
        while (i < self.special_count) : (i += 1) {
            const cur = self.specials[i];
            var j = i;
            while (j > 0 and self.specials[j - 1].text.len < cur.text.len) : (j -= 1) {
                self.specials[j] = self.specials[j - 1];
            }
            self.specials[j] = cur;
        }

        self.id_im_start = self.find_special("<|im_start|>", 248045);
        self.id_im_end = self.find_special("<|im_end|>", 248046);
        self.id_endoftext = self.find_special("<|endoftext|>", 248044);
        self.id_think_open = self.find_special("<think>", 248068);
        self.id_think_close = self.find_special("</think>", 248069);
        self.id_tool_call_open = self.find_special("<tool_call>", 248058);
        self.id_tool_call_close = self.find_special("</tool_call>", 248059);

        self.id_ink_msg_user = self.find_special("<|message_user|>", 200000);
        self.id_ink_msg_model = self.find_special("<|message_model|>", 200001);
        self.id_ink_msg_system = self.find_special("<|message_system|>", 200002);
        self.id_ink_msg_tool = self.find_special("<|message_tool|>", 200003);
        self.id_ink_content_text = self.find_special("<|content_text|>", 200004);
        self.id_ink_content_image = self.find_special("<|content_image|>", 200005);
        self.id_ink_end_sampling = self.find_special("<|content_model_end_sampling|>", 200006);
        self.id_ink_content_thinking = self.find_special("<|content_thinking|>", 200008);
        self.id_ink_end_message = self.find_special("<|end_message|>", 200010);
        self.id_ink_invoke_tool_json = self.find_special("<|content_invoke_tool_json|>", 200049);
        self.is_o200k = (self.find_special("<|content_model_end_sampling|>", -1) >= 0);
        self.is_raon = (!self.is_o200k and self.id_im_start == 259201);

        const ms: f64 = @as(f64, @floatFromInt(sys.monotonic_ns() - t0)) / 1e6;
        const mode_str: []const u8 = if (self.is_o200k) "o200k" else if (self.is_raon) "raon" else "qwen3";
        sys.print("[tokenizer] loaded vocab={d} merges={d} specials={d} mode={s} in {d:.1}ms\n", .{
            self.vocab_map.count(), self.merges_map.count(), self.special_count, mode_str, ms,
        });
        return self.vocab_map.count() > 0;
    }

    pub fn deinit(self: *Tokenizer) void {
        self.arena.deinit();
        self.* = .{};
    }

    fn find_special(self: *const Tokenizer, s: []const u8, fallback: i32) i32 {
        var i: usize = 0;
        while (i < self.special_count) : (i += 1) {
            if (std.mem.eql(u8, self.specials[i].text, s)) return self.specials[i].id;
        }
        return fallback;
    }

    pub fn decode_token_bytes(self: *const Tokenizer, id: i32, skip_special: bool) []const u8 {
        if (id < 0) return &.{};
        const uid: u32 = @intCast(id);
        if (uid > self.max_id) return &.{};
        if (skip_special and self.id_is_special[uid]) return &.{};
        return self.id_to_bytes[uid];
    }

    pub fn encode_into(
        self: *const Tokenizer,
        text: []const u8,
        parse_special: bool,
        scratch: *TokenizerScratch,
        out_ids: []i32,
    ) usize {
        var out_len: usize = 0;
        if (text.len == 0 or out_ids.len == 0) return 0;
        if (!parse_special or self.special_count == 0) {
            self.encode_text(text, scratch, out_ids, &out_len);
            return out_len;
        }
        var pos: usize = 0;
        var seg: usize = 0;
        while (pos < text.len and out_len < out_ids.len) {
            const rel = std.mem.indexOfScalar(u8, text[pos..], '<') orelse break;
            const cand = pos + rel;
            var hit_id: i32 = -1;
            var hit_len: usize = 0;
            var si: usize = 0;
            while (si < self.special_count) : (si += 1) {
                const sp = self.specials[si];
                if (cand + sp.text.len <= text.len and std.mem.eql(u8, text[cand .. cand + sp.text.len], sp.text)) {
                    hit_id = sp.id;
                    hit_len = sp.text.len;
                    break;
                }
            }
            if (hit_id >= 0) {
                if (cand > seg) self.encode_text(text[seg..cand], scratch, out_ids, &out_len);
                if (out_len >= out_ids.len) return out_len;
                out_ids[out_len] = hit_id;
                out_len += 1;
                pos = cand + hit_len;
                seg = pos;
            } else {
                pos = cand + 1;
            }
        }
        if (seg < text.len and out_len < out_ids.len) {
            self.encode_text(text[seg..], scratch, out_ids, &out_len);
        }
        return out_len;
    }

    fn encode_text(self: *const Tokenizer, text: []const u8, sc: *TokenizerScratch, out: []i32, out_len: *usize) void {
        var off: usize = 0;
        const max_chunk: usize = 512 * 1024;
        while (off < text.len and out_len.* < out.len) {
            var end = @min(text.len, off + max_chunk);
            if (end < text.len) {
                while (end > off + 1 and (text[end] & 0xC0) == 0x80) end -= 1;
            }
            self.encode_chunk(text[off..end], sc, out, out_len);
            off = end;
        }
    }

    /// Exact Qwen2/Qwen3 pre-tokenization:
    /// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    fn encode_chunk(self: *const Tokenizer, text: []const u8, sc: *TokenizerScratch, out: []i32, out_len: *usize) void {
        var n: usize = 0;
        var bp: usize = 0;
        while (bp < text.len and n < sc.cps.len) {
            sc.offs[n] = @intCast(bp);
            sc.cps[n] = read_utf8(text, &bp);
            n += 1;
        }
        sc.offs[n] = @intCast(text.len);

        const cps = sc.cps[0..n];
        const offs = sc.offs[0 .. n + 1];
        var i: usize = 0;
        while (i < n and out_len.* < out.len) {
            var end: usize = i + 1;
            const c = cps[i];

            if (self.is_raon) {
                // Raon-1-mini SuperBPE pre-tokenizer:
                //  ?[CJK/Kana]+ | ?(non-CJK L M*)+(?: (non-CJK L M*)+)* | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
                if (is_cjk_kana(c) or (c == ' ' and i + 1 < n and is_cjk_kana(cps[i + 1]))) {
                    var j = if (c == ' ') i + 1 else i;
                    while (j < n and is_cjk_kana(cps[j])) : (j += 1) {}
                    end = j;
                } else if (is_non_cjk_letter(c) or (c == ' ' and i + 1 < n and is_non_cjk_letter(cps[i + 1]))) {
                    var j = if (c == ' ') i + 1 else i;
                    while (true) {
                        while (j < n and (is_non_cjk_letter(cps[j]) or is_mark(cps[j]))) : (j += 1) {}
                        if (j + 1 < n and cps[j] == ' ' and is_non_cjk_letter(cps[j + 1])) {
                            j += 1;
                            continue;
                        }
                        break;
                    }
                    end = j;
                } else if (is_digit(c)) {
                    var d_end = i;
                    while (d_end < n and is_digit(cps[d_end])) : (d_end += 1) {}
                    const rem = (d_end - i) % 3;
                    end = i + (if (rem == 0) 3 else rem);
                } else if ((c == ' ' and i + 1 < n and is_punct(cps[i + 1])) or is_punct(c)) {
                    var j = if (c == ' ') i + 1 else i;
                    while (j < n and is_punct(cps[j])) : (j += 1) {}
                    while (j < n and (is_nl(cps[j]) or cps[j] == '/')) : (j += 1) {}
                    end = j;
                } else if (is_space(c)) {
                    var j = i;
                    var last_nl: ?usize = null;
                    while (j < n and is_space(cps[j])) : (j += 1) {
                        if (is_nl(cps[j])) last_nl = j;
                    }
                    if (last_nl) |nl_idx| {
                        end = nl_idx + 1;
                    } else if (j == n) {
                        end = j;
                    } else if (j - i > 1) {
                        end = j - 1;
                    } else {
                        end = i + 1;
                    }
                }
            } else if (self.is_o200k) {
                if (is_letter(c) or (!is_nl(c) and !is_digit(c) and i + 1 < n and is_letter(cps[i + 1]))) {
                    var j = if (is_letter(c)) i else i + 1;
                    while (j < n and is_upper_or_caseless(cps[j])) : (j += 1) {}
                    while (j < n and is_lower_or_caseless(cps[j])) : (j += 1) {}
                    if (contraction_len(cps, j)) |clen| j += clen;
                    end = j;
                } else if (is_digit(c)) {
                    var j = i + 1;
                    while (j < n and j < i + 3 and is_digit(cps[j])) : (j += 1) {}
                    end = j;
                } else if ((c == ' ' and i + 1 < n and is_punct(cps[i + 1])) or is_punct(c)) {
                    var j = if (c == ' ') i + 1 else i;
                    while (j < n and is_punct(cps[j])) : (j += 1) {}
                    while (j < n and (is_nl(cps[j]) or cps[j] == '/')) : (j += 1) {}
                    end = j;
                } else if (is_space(c)) {
                    var j = i;
                    var last_nl: ?usize = null;
                    while (j < n and is_space(cps[j])) : (j += 1) {
                        if (is_nl(cps[j])) last_nl = j;
                    }
                    if (last_nl) |nl_idx| {
                        end = nl_idx + 1;
                    } else if (j == n) {
                        end = j;
                    } else if (j - i > 1) {
                        end = j - 1;
                    } else {
                        end = i + 1;
                    }
                }
            } else if (contraction_len(cps, i)) |clen| {
                end = i + clen;
            } else if (is_letter(c) or (!is_nl(c) and !is_digit(c) and i + 1 < n and is_letter(cps[i + 1]))) {
                var j = if (is_letter(c)) i else i + 1;
                while (j < n and is_letter(cps[j])) : (j += 1) {}
                end = j;
            } else if (is_digit(c)) {
                end = i + 1; // Qwen3: single digit \p{N}
            } else if ((c == ' ' and i + 1 < n and is_punct(cps[i + 1])) or is_punct(c)) {
                var j = if (c == ' ') i + 1 else i;
                while (j < n and is_punct(cps[j])) : (j += 1) {}
                while (j < n and is_nl(cps[j])) : (j += 1) {}
                end = j;
            } else if (is_space(c)) {
                var j = i;
                var last_nl: ?usize = null;
                while (j < n and is_space(cps[j])) : (j += 1) {
                    if (is_nl(cps[j])) last_nl = j;
                }
                if (last_nl) |nl_idx| {
                    end = nl_idx + 1;
                } else if (j == n) {
                    end = j;
                } else if (j - i > 1) {
                    end = j - 1;
                } else {
                    end = i + 1;
                }
            }
            self.bpe_encode_piece(text[offs[i]..offs[end]], sc, out, out_len);
            i = end;
        }
    }

    fn bpe_encode_piece(self: *const Tokenizer, piece: []const u8, sc: *TokenizerScratch, out: []i32, out_len: *usize) void {
        if (piece.len == 0 or out_len.* >= out.len) return;
        if (piece.len == 1) {
            out[out_len.*] = self.byte_to_id[piece[0]];
            out_len.* += 1;
            return;
        }
        if (piece.len > sc.bpe.len) {
            var p: usize = 0;
            while (p < piece.len and out_len.* < out.len) {
                const e = @min(piece.len, p + sc.bpe.len);
                self.bpe_encode_piece(piece[p..e], sc, out, out_len);
                p = e;
            }
            return;
        }
        var len: usize = piece.len;
        for (piece, 0..) |b, idx| sc.bpe[idx] = self.byte_to_id[b];

        while (len >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_id: i32 = -1;
            var best_a: i32 = 0;
            var best_b: i32 = 0;

            var k: usize = 0;
            while (k + 1 < len) : (k += 1) {
                const pk: u64 = (@as(u64, @as(u32, @intCast(sc.bpe[k]))) << 32) | @as(u64, @as(u32, @intCast(sc.bpe[k + 1])));
                if (self.merges_map.get(pk)) |mv| {
                    if (mv.rank < best_rank) {
                        best_rank = mv.rank;
                        best_id = mv.merged;
                        best_a = sc.bpe[k];
                        best_b = sc.bpe[k + 1];
                    }
                }
            }
            if (best_rank == std.math.maxInt(u32)) break;

            var w: usize = 0;
            var r: usize = 0;
            while (r < len) {
                if (r + 1 < len and sc.bpe[r] == best_a and sc.bpe[r + 1] == best_b) {
                    sc.bpe[w] = best_id;
                    w += 1;
                    r += 2;
                } else {
                    sc.bpe[w] = sc.bpe[r];
                    w += 1;
                    r += 1;
                }
            }
            len = w;
        }
        const take = @min(len, out.len - out_len.*);
        @memcpy(out[out_len.* .. out_len.* + take], sc.bpe[0..take]);
        out_len.* += take;
    }
};

fn read_utf8(s: []const u8, p: *usize) u32 {
    const c0: u32 = s[p.*];
    p.* += 1;
    if (c0 < 0x80) return c0;
    if ((c0 & 0xE0) == 0xC0 and p.* < s.len) {
        const c1: u32 = s[p.*];
        p.* += 1;
        return ((c0 & 0x1F) << 6) | (c1 & 0x3F);
    }
    if ((c0 & 0xF0) == 0xE0 and p.* + 1 < s.len) {
        const c1: u32 = s[p.*];
        const c2: u32 = s[p.* + 1];
        p.* += 2;
        return ((c0 & 0x0F) << 12) | ((c1 & 0x3F) << 6) | (c2 & 0x3F);
    }
    if ((c0 & 0xF8) == 0xF0 and p.* + 2 < s.len) {
        const c1: u32 = s[p.*];
        const c2: u32 = s[p.* + 1];
        const c3: u32 = s[p.* + 2];
        p.* += 3;
        return ((c0 & 0x07) << 18) | ((c1 & 0x3F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F);
    }
    return c0;
}

fn decode_byte_level(input: []const u8, out: []u8) []const u8 {
    var len: usize = 0;
    var p: usize = 0;
    while (p < input.len and len < out.len) {
        const prev = p;
        const cp = read_utf8(input, &p);
        if (cp < 512 and g_byte_table.cp_to_byte[cp] >= 0) {
            out[len] = @intCast(g_byte_table.cp_to_byte[cp]);
            len += 1;
        } else {
            const slen = @min(p - prev, out.len - len);
            @memcpy(out[len .. len + slen], input[prev .. prev + slen]);
            len += slen;
        }
    }
    return out[0..len];
}

inline fn is_nl(cp: u32) bool {
    return cp == '\r' or cp == '\n';
}

inline fn is_space(cp: u32) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x0B or cp == 0x0C or cp == 0xA0 or cp == 0x3000;
}

inline fn is_digit(cp: u32) bool {
    return (cp >= '0' and cp <= '9') or (cp >= 0xFF10 and cp <= 0xFF19);
}

inline fn is_letter(cp: u32) bool {
    if (cp < 0x80) return (cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z');
    return (cp >= 0x00C0 and cp <= 0x024F) or (cp >= 0x0300 and cp <= 0x036F) or
        (cp >= 0x0370 and cp <= 0x052F) or (cp >= 0x0590 and cp <= 0x06FF) or
        (cp >= 0x3040 and cp <= 0x30FF) or (cp >= 0x3400 and cp <= 0x9FFF) or
        (cp >= 0xAC00 and cp <= 0xD7AF) or (cp >= 0xF900 and cp <= 0xFAFF);
}

inline fn is_upper_or_caseless(cp: u32) bool {
    if (cp < 0x80) return cp >= 'A' and cp <= 'Z';
    if (cp >= 0x00C0 and cp <= 0x00DE and cp != 0x00D7) return true;
    if (cp >= 0x00DF and cp <= 0x00FF) return false;
    return is_letter(cp);
}

inline fn is_lower_or_caseless(cp: u32) bool {
    if (cp < 0x80) return cp >= 'a' and cp <= 'z';
    if (cp >= 0x00C0 and cp <= 0x00DE and cp != 0x00D7) return false;
    return is_letter(cp);
}

inline fn is_cjk_kana(cp: u32) bool {
    return (cp >= 0x4E00 and cp <= 0x9FA5) or (cp >= 0x3040 and cp <= 0x309F) or (cp >= 0x30A0 and cp <= 0x30FF);
}

fn is_non_cjk_letter(cp: u32) bool {
    return is_letter(cp) and !is_cjk_kana(cp);
}

fn is_mark(cp: u32) bool {
    return (cp >= 0x0300 and cp <= 0x036F) or (cp >= 0x1AB0 and cp <= 0x1AFF) or
        (cp >= 0x1DC0 and cp <= 0x1DFF) or (cp >= 0x20D0 and cp <= 0x20FF) or
        (cp >= 0xFE20 and cp <= 0xFE2F);
}

fn is_punct(cp: u32) bool {
    return !is_space(cp) and !is_letter(cp) and !is_digit(cp);
}

fn contraction_len(cps: []const u32, i: usize) ?usize {
    if (i + 1 >= cps.len or cps[i] != '\'') return null;
    const c1 = if (cps[i + 1] >= 'A' and cps[i + 1] <= 'Z') cps[i + 1] + 32 else cps[i + 1];
    if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return 2;
    if (i + 2 < cps.len) {
        const c2 = if (cps[i + 2] >= 'A' and cps[i + 2] <= 'Z') cps[i + 2] + 32 else cps[i + 2];
        if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) return 3;
    }
    return null;
}

// --- Shared lightweight JSON scanner helpers ---

pub fn skip_ws(data: []const u8, pos: *usize) void {
    while (pos.* < data.len and (data[pos.*] == ' ' or data[pos.*] == '\t' or data[pos.*] == '\n' or data[pos.*] == '\r')) pos.* += 1;
}

fn hex_val(c: u8) ?u32 {
    if (c >= '0' and c <= '9') return c - '0';
    if (c >= 'a' and c <= 'f') return c - 'a' + 10;
    if (c >= 'A' and c <= 'F') return c - 'A' + 10;
    return null;
}

fn read_hex4(data: []const u8, p: usize) ?u32 {
    if (p + 4 > data.len) return null;
    return ((hex_val(data[p]) orelse return null) << 12) |
        ((hex_val(data[p + 1]) orelse return null) << 8) |
        ((hex_val(data[p + 2]) orelse return null) << 4) |
        (hex_val(data[p + 3]) orelse return null);
}

fn emit_utf8(out: []u8, len: *usize, cp: u32) bool {
    if (cp < 0x80) {
        if (len.* + 1 > out.len) return false;
        out[len.*] = @intCast(cp);
        len.* += 1;
    } else if (cp < 0x800) {
        if (len.* + 2 > out.len) return false;
        out[len.*] = @intCast(0xC0 | (cp >> 6));
        out[len.* + 1] = @intCast(0x80 | (cp & 0x3F));
        len.* += 2;
    } else if (cp < 0x10000) {
        if (len.* + 3 > out.len) return false;
        out[len.*] = @intCast(0xE0 | (cp >> 12));
        out[len.* + 1] = @intCast(0x80 | ((cp >> 6) & 0x3F));
        out[len.* + 2] = @intCast(0x80 | (cp & 0x3F));
        len.* += 3;
    } else {
        if (len.* + 4 > out.len) return false;
        out[len.*] = @intCast(0xF0 | (cp >> 18));
        out[len.* + 1] = @intCast(0x80 | ((cp >> 12) & 0x3F));
        out[len.* + 2] = @intCast(0x80 | ((cp >> 6) & 0x3F));
        out[len.* + 3] = @intCast(0x80 | (cp & 0x3F));
        len.* += 4;
    }
    return true;
}

pub fn parse_json_string(data: []const u8, pos: *usize, out: []u8) ?[]const u8 {
    skip_ws(data, pos);
    if (pos.* >= data.len or data[pos.*] != '"') return null;
    pos.* += 1;
    var len: usize = 0;
    while (pos.* < data.len) {
        const c = data[pos.*];
        pos.* += 1;
        if (c == '"') return out[0..len];
        if (c == '\\') {
            if (pos.* >= data.len) return null;
            const e = data[pos.*];
            pos.* += 1;
            const b: ?u8 = switch (e) {
                '"' => '"',
                '\\' => '\\',
                '/' => '/',
                'b' => 0x08,
                'f' => 0x0C,
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                else => null,
            };
            if (b) |bv| {
                if (len < out.len) {
                    out[len] = bv;
                    len += 1;
                }
            } else if (e == 'u') {
                var cp = read_hex4(data, pos.*) orelse return null;
                pos.* += 4;
                if (cp >= 0xD800 and cp <= 0xDBFF and pos.* + 6 <= data.len and data[pos.*] == '\\' and data[pos.* + 1] == 'u') {
                    const lo = read_hex4(data, pos.* + 2) orelse return null;
                    if (lo >= 0xDC00 and lo <= 0xDFFF) {
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        pos.* += 6;
                    }
                }
                _ = emit_utf8(out, &len, cp);
            } else if (len < out.len) {
                out[len] = e;
                len += 1;
            }
        } else if (len < out.len) {
            out[len] = c;
            len += 1;
        }
    }
    return null;
}

pub fn parse_i64(data: []const u8, pos: *usize) i64 {
    skip_ws(data, pos);
    var neg = false;
    if (pos.* < data.len and data[pos.*] == '-') {
        neg = true;
        pos.* += 1;
    }
    var v: i64 = 0;
    while (pos.* < data.len and data[pos.*] >= '0' and data[pos.*] <= '9') {
        v = v * 10 + (data[pos.*] - '0');
        pos.* += 1;
    }
    return if (neg) -v else v;
}

pub fn skip_json_value(data: []const u8, pos: *usize) void {
    skip_ws(data, pos);
    if (pos.* >= data.len) return;
    if (data[pos.*] == '"') {
        pos.* += 1;
        while (pos.* < data.len) {
            if (data[pos.*] == '\\') {
                pos.* = @min(pos.* + 2, data.len);
                continue;
            }
            if (data[pos.*] == '"') {
                pos.* += 1;
                return;
            }
            pos.* += 1;
        }
        return;
    }
    if (data[pos.*] == '{' or data[pos.*] == '[') {
        var depth: i32 = 0;
        while (pos.* < data.len) {
            if (data[pos.*] == '"') {
                skip_json_value(data, pos);
                continue;
            }
            if (data[pos.*] == '{' or data[pos.*] == '[') depth += 1 else if (data[pos.*] == '}' or data[pos.*] == ']') {
                depth -= 1;
                pos.* += 1;
                if (depth == 0) return;
                continue;
            }
            pos.* += 1;
        }
        return;
    }
    while (pos.* < data.len and data[pos.*] != ',' and data[pos.*] != '}' and data[pos.*] != ']' and data[pos.*] != ' ' and data[pos.*] != '\t' and data[pos.*] != '\n' and data[pos.*] != '\r') pos.* += 1;
}

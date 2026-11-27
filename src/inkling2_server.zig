// Zero-Malloc-Per-Request OpenAI HTTP/1.1 + SSE Server for Inkling-2-Mini (Inkling2LoopForConditionalGeneration).
// Implements Inkling-2-Mini's exact chat_template.jinja + tool calling + 23L ViT Vision + Prefix KV Cache:
// - Normalized tool declarations: <|message_system|>tool_declare<|content_xml|>[...]<|end_message|>
// - Thinking effort system message: <|message_system|><|content_text|>Thinking effort level: {num}<|end_message|>
// - Reconstructs prior assistant.tool_calls -> <|message_model|>{fname}<|content_invoke_tool_json|>{"name":...,"args":...}<|end_message|>
// - Resolves tool role names via tool_call_id lookup in prior assistant messages
// - Encodes untrusted text with parse_special=false (blocks special-token injection)
// - Flushes unfinished tool_json on EOS and chunks large tool_calls SSE arguments (<= 4 KiB/frame)
// - Supports /health, /v1/models, /v1/chat/completions, /v1/completions, and direct in-process dispatch from router.zig

const std = @import("std");
const ie = @import("inkling2_engine.zig");
const iv = @import("inkling2_vision.zig");
const iw = @import("inkling2_weights.zig");
const server_mod = @import("server.zig");
const sys = @import("sys.zig");
const tokenizer_mod = @import("tokenizer.zig");

const req_buf_bytes: usize = 32 * 1024 * 1024;
const render_buf_bytes: usize = 32 * 1024 * 1024;
const resp_buf_bytes: usize = 16 * 1024 * 1024;
const content_buf_bytes: usize = 8 * 1024 * 1024;
const reasoning_buf_bytes: usize = 8 * 1024 * 1024;
const scratch_str_bytes: usize = 16 * 1024 * 1024;
const sse_buf_bytes: usize = 65536;
const prompt_tokens_max: usize = 524_288;
const tool_calls_max: usize = 32;

var g_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);
var g_lfd: std.atomic.Value(i32) = std.atomic.Value(i32).init(-1);

fn handle_sig(_: i32) callconv(.c) void {
    g_stop.store(true, .release);
    const fd = g_lfd.swap(-1, .acq_rel);
    if (fd >= 0) _ = sys.close(fd);
}

pub fn render_inkling2_single_user_prompt(w: *sys.BufWriter, user_text: []const u8, effort: []const u8) void {
    const eff_num = effort_to_num_str(effort);
    _ = w.put_slice("<|message_system|><|content_text|>Thinking effort level: ");
    _ = w.put_slice(eff_num);
    _ = w.put_slice("<|end_message|><|message_user|><|content_text|>");
    _ = w.put_slice(user_text);
    _ = w.put_slice("<|end_message|>");
}

fn effort_to_num_str(effort: []const u8) []const u8 {
    if (std.mem.eql(u8, effort, "none")) return "0";
    if (std.mem.eql(u8, effort, "minimal")) return "0.1";
    if (std.mem.eql(u8, effort, "low")) return "0.2";
    if (std.mem.eql(u8, effort, "medium")) return "0.7";
    if (std.mem.eql(u8, effort, "high")) return "0.9";
    if (std.mem.eql(u8, effort, "xhigh") or std.mem.eql(u8, effort, "max")) return "0.99";
    return "0.7";
}

const ToolRec = struct {
    id_hex: [12]u8 = undefined,
    name_off: usize = 0,
    name_len: usize = 0,
    args_off: usize = 0,
    args_len: usize = 0,
};

pub const Buffers = struct {
    req: []u8,
    render: []u8,
    resp: []u8,
    content: []u8,
    reasoning: []u8,
    tool_raw: []u8,
    tool_store: []u8,
    scratch: []u8,
    sse: []u8,
    prompt_ids: []i32,
    tok_scratch: tokenizer_mod.TokenizerScratch,

    pub fn init() Buffers {
        return .{
            .req = sys.alloc_zeroed(u8, req_buf_bytes),
            .render = sys.alloc_zeroed(u8, render_buf_bytes),
            .resp = sys.alloc_zeroed(u8, resp_buf_bytes),
            .content = sys.alloc_zeroed(u8, content_buf_bytes),
            .reasoning = sys.alloc_zeroed(u8, reasoning_buf_bytes),
            .tool_raw = sys.alloc_zeroed(u8, 256 * 1024),
            .tool_store = sys.alloc_zeroed(u8, 512 * 1024),
            .scratch = sys.alloc_zeroed(u8, scratch_str_bytes),
            .sse = sys.alloc_zeroed(u8, sse_buf_bytes),
            .prompt_ids = sys.alloc_zeroed(i32, prompt_tokens_max),
            .tok_scratch = tokenizer_mod.TokenizerScratch.init(),
        };
    }

    pub fn deinit(self: *Buffers) void {
        sys.free_slice(u8, self.req);
        sys.free_slice(u8, self.render);
        sys.free_slice(u8, self.resp);
        sys.free_slice(u8, self.content);
        sys.free_slice(u8, self.reasoning);
        sys.free_slice(u8, self.tool_raw);
        sys.free_slice(u8, self.tool_store);
        sys.free_slice(u8, self.scratch);
        sys.free_slice(u8, self.sse);
        sys.free_slice(i32, self.prompt_ids);
        self.tok_scratch.deinit();
    }
};

const StreamMode = enum { none, header, thinking, text, tool_json };

const InklingStreamParser = struct {
    tok: *const tokenizer_mod.Tokenizer,
    raw_thinking: bool,
    mode: StreamMode = .none,
    pending_utf8: [16]u8 = undefined,
    pending_utf8_len: usize = 0,
    content_w: sys.BufWriter,
    reasoning_w: sys.BufWriter,
    tool_raw_w: sys.BufWriter,
    tool_store_w: sys.BufWriter,
    tool_calls: [tool_calls_max]ToolRec = undefined,
    tool_count: usize = 0,
    prng: u64,

    const Delta = struct {
        reasoning: []const u8 = &.{},
        content: []const u8 = &.{},
    };

    fn init(tok: *const tokenizer_mod.Tokenizer, raw_thinking: bool, start_in_text: bool, bufs: *Buffers, seed: u64) InklingStreamParser {
        return .{
            .tok = tok,
            .raw_thinking = raw_thinking,
            .mode = if (start_in_text) .text else .none,
            .content_w = sys.BufWriter.init(bufs.content),
            .reasoning_w = sys.BufWriter.init(bufs.reasoning),
            .tool_raw_w = sys.BufWriter.init(bufs.tool_raw),
            .tool_store_w = sys.BufWriter.init(bufs.tool_store),
            .prng = seed,
        };
    }

    fn flush(self: *InklingStreamParser) void {
        if (self.mode == .tool_json and self.tool_raw_w.len > 0) {
            self.parse_tool_json();
            self.tool_raw_w.reset();
        }
        self.mode = .none;
        self.pending_utf8_len = 0;
    }

    fn feed(self: *InklingStreamParser, tid: i32) Delta {
        if (tid == self.tok.id_ink_end_sampling or tid == self.tok.id_endoftext) {
            self.flush();
            return .{};
        }
        if (self.raw_thinking) {
            return self.push_utf8(self.tok.decode_token_bytes(tid, false), false);
        }
        if (tid == self.tok.id_ink_msg_model) {
            if (self.mode == .tool_json and self.tool_raw_w.len > 0) {
                self.parse_tool_json();
                self.tool_raw_w.reset();
            }
            self.mode = .header;
            self.pending_utf8_len = 0;
            return .{};
        }
        if (tid == self.tok.id_ink_content_thinking) {
            self.mode = .thinking;
            self.pending_utf8_len = 0;
            return .{};
        }
        if (tid == self.tok.id_ink_content_text) {
            self.mode = .text;
            self.pending_utf8_len = 0;
            return .{};
        }
        if (tid == self.tok.id_ink_invoke_tool_json) {
            self.mode = .tool_json;
            self.tool_raw_w.reset();
            self.pending_utf8_len = 0;
            return .{};
        }
        if (tid == self.tok.id_ink_end_message) {
            if (self.mode == .tool_json and self.tool_raw_w.len > 0) {
                self.parse_tool_json();
                self.tool_raw_w.reset();
            }
            self.mode = .none;
            self.pending_utf8_len = 0;
            return .{};
        }
        switch (self.mode) {
            .header => return .{}, // swallows optional assistant/tool name before <|content_*|>
            .thinking => return self.push_utf8(self.tok.decode_token_bytes(tid, true), true),
            .text, .none => return self.push_utf8(self.tok.decode_token_bytes(tid, true), false),
            .tool_json => {
                _ = self.tool_raw_w.put_slice(self.tok.decode_token_bytes(tid, true));
                return .{};
            },
        }
    }

    fn push_utf8(self: *InklingStreamParser, bytes: []const u8, is_reasoning: bool) Delta {
        if (bytes.len == 0) return .{};
        var comb: [256]u8 = undefined;
        var clen: usize = 0;
        if (self.pending_utf8_len > 0) {
            @memcpy(comb[0..self.pending_utf8_len], self.pending_utf8[0..self.pending_utf8_len]);
            clen = self.pending_utf8_len;
        }
        const ncopy = @min(bytes.len, comb.len - clen);
        @memcpy(comb[clen .. clen + ncopy], bytes[0..ncopy]);
        clen += ncopy;

        const vlen = valid_utf8_prefix(comb[0..clen]);
        const rem = clen - vlen;
        if (rem <= self.pending_utf8.len) {
            @memcpy(self.pending_utf8[0..rem], comb[vlen..clen]);
            self.pending_utf8_len = rem;
        } else {
            self.pending_utf8_len = 0;
        }
        if (vlen == 0) return .{};
        const ready = comb[0..vlen];
        if (is_reasoning) {
            const st = self.reasoning_w.len;
            if (!self.reasoning_w.put_slice(ready)) return .{};
            return .{ .reasoning = self.reasoning_w.buf[st..self.reasoning_w.len] };
        } else {
            const st = self.content_w.len;
            if (!self.content_w.put_slice(ready)) return .{};
            return .{ .content = self.content_w.buf[st..self.content_w.len] };
        }
    }

    /// Parses Inkling tool JSON: {"name":"fn","args":{...}}
    fn parse_tool_json(self: *InklingStreamParser) void {
        if (self.tool_count >= tool_calls_max) return;
        const raw = self.tool_raw_w.slice();
        var pos: usize = 0;
        tokenizer_mod.skip_ws(raw, &pos);
        if (pos >= raw.len or raw[pos] != '{') return;
        pos += 1;

        var name_buf: [256]u8 = undefined;
        var name_slice: []const u8 = &.{};
        var args_slice: []const u8 = "{}";
        var kb: [64]u8 = undefined;

        var iter: u32 = 0;
        while (pos < raw.len and iter < 32) : (iter += 1) {
            tokenizer_mod.skip_ws(raw, &pos);
            if (pos >= raw.len or raw[pos] == '}') break;
            const k = tokenizer_mod.parse_json_string(raw, &pos, &kb) orelse break;
            tokenizer_mod.skip_ws(raw, &pos);
            if (pos < raw.len and raw[pos] == ':') pos += 1;
            tokenizer_mod.skip_ws(raw, &pos);
            if (std.mem.eql(u8, k, "name")) {
                name_slice = tokenizer_mod.parse_json_string(raw, &pos, &name_buf) orelse &.{};
            } else if (std.mem.eql(u8, k, "args") or std.mem.eql(u8, k, "arguments")) {
                const start = pos;
                tokenizer_mod.skip_json_value(raw, &pos);
                args_slice = trim_ascii_ws(raw[start..pos]);
                if (args_slice.len == 0) args_slice = "{}";
            } else {
                tokenizer_mod.skip_json_value(raw, &pos);
            }
            tokenizer_mod.skip_ws(raw, &pos);
            if (pos < raw.len and raw[pos] == ',') pos += 1;
        }
        if (name_slice.len == 0) return;

        var rec: ToolRec = .{};
        self.prng = self.prng *% 6364136223846793005 +% 1442695040888963407;
        const hex = "0123456789abcdef";
        var v = self.prng;
        for (&rec.id_hex) |*ch| {
            ch.* = hex[v & 0xF];
            v >>= 4;
        }
        rec.name_off = self.tool_store_w.len;
        if (!self.tool_store_w.put_slice(name_slice)) return;
        rec.name_len = name_slice.len;
        rec.args_off = self.tool_store_w.len;
        if (!self.tool_store_w.put_slice(args_slice)) return;
        rec.args_len = args_slice.len;
        self.tool_calls[self.tool_count] = rec;
        self.tool_count += 1;
    }
};

pub fn run_inkling2_openai_server(
    engine: *ie.Inkling2Engine,
    tok: *const tokenizer_mod.Tokenizer,
    vision: *iv.Inkling2Vision,
    cfg: server_mod.QwenServerConfig,
) u8 {
    _ = sys.signal(sys.SIGINT, @intFromPtr(&handle_sig));
    _ = sys.signal(sys.SIGTERM, @intFromPtr(&handle_sig));
    _ = sys.signal(sys.SIGPIPE, sys.SIG_IGN);

    const lfd = sys.socket(sys.AF_INET, sys.SOCK_STREAM, 0);
    if (lfd < 0) return 1;
    var one: c_int = 1;
    _ = sys.setsockopt(lfd, sys.SOL_SOCKET, sys.SO_REUSEADDR, @ptrCast(&one), @sizeOf(c_int));

    var addr: sys.SockaddrIn = .{ .sin_port = sys.htons(cfg.port), .sin_addr = 0 };
    var host_z: [64]u8 = undefined;
    if (cfg.host.len > 0 and cfg.host.len < host_z.len) {
        @memcpy(host_z[0..cfg.host.len], cfg.host);
        host_z[cfg.host.len] = 0;
        _ = sys.inet_pton(sys.AF_INET, @ptrCast(host_z[0..cfg.host.len :0]), &addr.sin_addr);
    }
    if (sys.bind(lfd, &addr, @sizeOf(sys.SockaddrIn)) < 0) {
        sys.eprint("[inkling2-server] bind({s}:{d}) failed\n", .{ cfg.host, cfg.port });
        _ = sys.close(lfd);
        return 1;
    }
    if (sys.listen(lfd, 64) < 0) {
        _ = sys.close(lfd);
        return 1;
    }
    g_lfd.store(lfd, .release);

    engine.enable_prefix_cache();
    var bufs = Buffers.init();
    defer bufs.deinit();

    sys.print(
        "[inkling2-server] Ready on http://{s}:{d} (model={s}, ctx={d}, kv={s}, mode={s}, dspark={s}, effort={s})\n",
        .{
            cfg.host,
            cfg.port,
            cfg.model_name,
            cfg.context_tokens_max,
            engine.kv_format.name(),
            engine.weights.mode.name(),
            if (engine.has_dspark) "ON" else "OFF",
            cfg.default_effort,
        },
    );

    const sock_timeout: sys.Timeval = .{ .tv_sec = 30, .tv_usec = 0 };
    var req_counter: u64 = 1;
    while (!g_stop.load(.acquire)) {
        const cfd = sys.accept(lfd, null, null);
        if (cfd < 0) {
            if (g_stop.load(.acquire)) break;
            continue;
        }
        defer _ = sys.close(cfd);
        var nodelay: i32 = 1;
        _ = sys.setsockopt(cfd, sys.IPPROTO_TCP, sys.TCP_NODELAY, @ptrCast(&nodelay), @sizeOf(i32));
        _ = sys.setsockopt(cfd, sys.SOL_SOCKET, sys.SO_RCVTIMEO, @ptrCast(&sock_timeout), @sizeOf(sys.Timeval));
        _ = sys.setsockopt(cfd, sys.SOL_SOCKET, sys.SO_SNDTIMEO, @ptrCast(&sock_timeout), @sizeOf(sys.Timeval));
        handle_client(cfd, engine, tok, vision, cfg, &bufs, &req_counter);
    }
    if (g_lfd.swap(-1, .acq_rel) >= 0) _ = sys.close(lfd);
    return 0;
}

fn handle_client(
    cfd: i32,
    engine: *ie.Inkling2Engine,
    tok: *const tokenizer_mod.Tokenizer,
    vision: *iv.Inkling2Vision,
    cfg: server_mod.QwenServerConfig,
    bufs: *Buffers,
    req_counter: *u64,
) void {
    const req = read_http_request(cfd, bufs.req) orelse return;
    if (std.mem.eql(u8, req.method, "OPTIONS")) {
        _ = send_http(cfd, "204 No Content", "text/plain", "");
        return;
    }
    if (std.mem.eql(u8, req.path, "/health") or std.mem.eql(u8, req.path, "/")) {
        _ = send_http(cfd, "200 OK", "application/json", "{\"status\":\"ok\",\"engine\":\"llm-engine-5090\"}");
        return;
    }
    if (std.mem.eql(u8, req.path, "/v1/models") or std.mem.eql(u8, req.path, "/models")) {
        var rw = sys.BufWriter.init(bufs.resp);
        _ = rw.put_fmt(
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"llm-engine-5090\",\"context_length\":{d}}}]}}",
            .{ cfg.model_name, cfg.context_tokens_max },
        );
        _ = send_http(cfd, "200 OK", "application/json", rw.slice());
        return;
    }
    if (std.mem.eql(u8, req.method, "POST") and (std.mem.eql(u8, req.path, "/v1/chat/completions") or std.mem.eql(u8, req.path, "/chat/completions"))) {
        handle_chat_body(cfd, req.body, engine, tok, vision, cfg, bufs, req_counter);
        return;
    }
    if (std.mem.eql(u8, req.method, "POST") and (std.mem.eql(u8, req.path, "/v1/completions") or std.mem.eql(u8, req.path, "/completions"))) {
        handle_completions_body(cfd, req.body, engine, tok, cfg, bufs, req_counter);
        return;
    }
    _ = send_http(cfd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"Not found\"}}");
}

const MMBuild = struct {
    prompt_len: usize = 0,
    vis_embeds: []f32 = &.{},
    vis_tok_count: usize = 0,
    spans: [64]iv.Ink2VisSpan = undefined,
    span_count: usize = 0,

    fn deinit(self: *MMBuild) void {
        if (self.vis_embeds.len > 0) sys.free_slice(f32, self.vis_embeds);
        self.* = .{};
    }

    fn append_text(self: *MMBuild, tok: *const tokenizer_mod.Tokenizer, sc: *tokenizer_mod.TokenizerScratch, out_ids: []i32, txt: []const u8, parse_special: bool) void {
        if (txt.len == 0 or self.prompt_len >= out_ids.len) return;
        const n = tok.encode_into(txt, parse_special, sc, out_ids[self.prompt_len..]);
        self.prompt_len += n;
    }

    fn append_image(self: *MMBuild, out_ids: []i32, img: *const iv.Ink2EncodedImage) void {
        const cnt: usize = img.token_count;
        if (cnt == 0 or self.prompt_len + cnt > out_ids.len or self.span_count >= self.spans.len) return;
        const new_tot = self.vis_tok_count + cnt;
        const new_buf = sys.alloc_zeroed(f32, new_tot * iw.hidden_dim);
        if (self.vis_tok_count > 0) {
            @memcpy(new_buf[0 .. self.vis_tok_count * iw.hidden_dim], self.vis_embeds[0 .. self.vis_tok_count * iw.hidden_dim]);
            sys.free_slice(f32, self.vis_embeds);
        }
        @memcpy(new_buf[self.vis_tok_count * iw.hidden_dim .. new_tot * iw.hidden_dim], img.embeds[0 .. cnt * iw.hidden_dim]);
        self.vis_embeds = new_buf;

        const p_off = self.prompt_len;
        @memset(out_ids[p_off .. p_off + cnt], iv.id_image_placeholder);
        self.spans[self.span_count] = .{
            .prompt_offset = p_off,
            .embed_offset = self.vis_tok_count,
            .token_count = cnt,
        };
        self.span_count += 1;
        self.prompt_len += cnt;
        self.vis_tok_count = new_tot;
    }
};

pub fn handle_chat_body(
    cfd: i32,
    body: []const u8,
    engine: *ie.Inkling2Engine,
    tok: *const tokenizer_mod.Tokenizer,
    vision: *iv.Inkling2Vision,
    cfg: server_mod.QwenServerConfig,
    bufs: *Buffers,
    req_counter: *u64,
) void {
    var stream_mode = false;
    var max_tokens: u32 = 32768;
    var temp: f32 = cfg.default_temperature;
    var top_p: f32 = cfg.default_top_p;
    var top_k: i32 = cfg.default_top_k;
    var effort_buf: [32]u8 = undefined;
    var effort: []const u8 = cfg.default_effort;
    var enable_thinking_override: ?bool = null;
    var messages_json: []const u8 = &.{};
    var tools_json: []const u8 = &.{};

    var pos: usize = 0;
    tokenizer_mod.skip_ws(body, &pos);
    if (pos >= body.len or body[pos] != '{') {
        _ = send_http(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
        return;
    }
    pos += 1;
    var kb: [128]u8 = undefined;
    while (pos < body.len) {
        tokenizer_mod.skip_ws(body, &pos);
        if (pos >= body.len or body[pos] == '}') break;
        const k = tokenizer_mod.parse_json_string(body, &pos, &kb) orelse break;
        tokenizer_mod.skip_ws(body, &pos);
        if (pos < body.len and body[pos] == ':') pos += 1;
        tokenizer_mod.skip_ws(body, &pos);

        if (std.mem.eql(u8, k, "stream")) {
            stream_mode = parse_bool(body, &pos);
        } else if (std.mem.eql(u8, k, "enable_thinking")) {
            enable_thinking_override = parse_bool(body, &pos);
        } else if (std.mem.eql(u8, k, "max_tokens") or std.mem.eql(u8, k, "max_completion_tokens")) {
            const v = tokenizer_mod.parse_i64(body, &pos);
            if (v > 0) max_tokens = @intCast(@min(v, 131072));
        } else if (std.mem.eql(u8, k, "temperature")) {
            temp = parse_f32(body, &pos);
        } else if (std.mem.eql(u8, k, "top_p")) {
            top_p = parse_f32(body, &pos);
        } else if (std.mem.eql(u8, k, "top_k")) {
            top_k = @intCast(tokenizer_mod.parse_i64(body, &pos));
        } else if (std.mem.eql(u8, k, "reasoning_effort")) {
            if (pos < body.len and body[pos] == '"') {
                if (tokenizer_mod.parse_json_string(body, &pos, &effort_buf)) |es| effort = es;
            } else {
                tokenizer_mod.skip_json_value(body, &pos);
            }
        } else if (std.mem.eql(u8, k, "messages") and pos < body.len and body[pos] == '[') {
            const st = pos;
            tokenizer_mod.skip_json_value(body, &pos);
            messages_json = body[st..pos];
        } else if (std.mem.eql(u8, k, "tools") and pos < body.len and body[pos] == '[') {
            const st = pos;
            tokenizer_mod.skip_json_value(body, &pos);
            tools_json = body[st..pos];
        } else {
            tokenizer_mod.skip_json_value(body, &pos);
        }
        tokenizer_mod.skip_ws(body, &pos);
        if (pos < body.len and body[pos] == ',') pos += 1;
    }

    var enable_thinking = !std.mem.eql(u8, effort, "none");
    if (enable_thinking_override) |et| {
        enable_thinking = et;
        if (!et) effort = "none";
    }

    var mm: MMBuild = .{};
    defer mm.deinit();
    build_chat_prompt(&mm, tok, &bufs.tok_scratch, bufs.prompt_ids, vision, messages_json, tools_json, effort, enable_thinking, bufs.render, bufs.scratch);
    const prompt_len = mm.prompt_len;
    if (prompt_len == 0 or prompt_len >= cfg.context_tokens_max) {
        _ = send_http(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"Prompt empty or exceeds ctx\"}}");
        return;
    }

    const avail: u32 = cfg.context_tokens_max - @as(u32, @intCast(prompt_len)) - 1;
    if (max_tokens > avail) max_tokens = avail;
    if (max_tokens == 0) max_tokens = 1;

    req_counter.* += 1;
    const req_id = req_counter.*;
    const created: u64 = @intCast(@max(0, sys.epoch_seconds()));
    engine.sample_params = .{ .temperature = temp, .top_p = top_p, .top_k = top_k, .seed = sys.monotonic_ns() ^ req_id };

    var parser = InklingStreamParser.init(tok, cfg.raw_thinking, !enable_thinking, bufs, sys.monotonic_ns() ^ req_id);

    if (stream_mode) {
        const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if (!sys.write_all(cfd, hdr)) return;

        // Initial role chunk (OpenAI SDKs expect assistant role delta first)
        {
            var rw = sys.BufWriter.init(bufs.sse);
            _ = rw.put_fmt("data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n", .{ req_id, created, cfg.model_name });
            if (!sys.write_all(cfd, rw.slice())) return;
        }

        const Ctx = struct {
            cfd: i32,
            req_id: u64,
            created: u64,
            model: []const u8,
            parser: *InklingStreamParser,
            sse: []u8,
            fn on_tok(p: *anyopaque, tid: i32) bool {
                const self: *@This() = @ptrCast(@alignCast(p));
                const d = self.parser.feed(tid);
                if (d.reasoning.len == 0 and d.content.len == 0) return true;
                var w = sys.BufWriter.init(self.sse);
                _ = w.put_fmt("data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{", .{ self.req_id, self.created, self.model });
                if (d.reasoning.len > 0) {
                    _ = w.put_slice("\"reasoning_content\":\"");
                    put_json_escaped(&w, d.reasoning);
                    _ = w.put_byte('"');
                } else {
                    _ = w.put_slice("\"content\":\"");
                    put_json_escaped(&w, d.content);
                    _ = w.put_byte('"');
                }
                _ = w.put_slice("},\"finish_reason\":null}]}\n\n");
                return sys.write_all(self.cfd, w.slice());
            }
        };
        var sctx: Ctx = .{ .cfd = cfd, .req_id = req_id, .created = created, .model = cfg.model_name, .parser = &parser, .sse = bufs.sse };
        const res = engine.generate_mm(bufs.prompt_ids[0..prompt_len], mm.vis_embeds, mm.spans[0..mm.span_count], max_tokens, tok.id_ink_end_sampling, tok.id_endoftext, Ctx.on_tok, @ptrCast(&sctx), &.{});
        parser.flush();

        if (parser.tool_count > 0) {
            if (!send_sse_tool_calls(cfd, bufs.sse, req_id, created, cfg.model_name, &parser, bufs.tool_store)) return;
        }

        const finish = if (parser.tool_count > 0) "tool_calls" else if (res.tokens_generated >= max_tokens) "length" else "stop";
        var w = sys.BufWriter.init(bufs.sse);
        _ = w.put_fmt(
            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n",
            .{ req_id, created, cfg.model_name, finish, prompt_len, res.tokens_generated, prompt_len + res.tokens_generated, res.cached_tokens },
        );
        _ = sys.write_all(cfd, w.slice());
    } else {
        const Ctx = struct {
            parser: *InklingStreamParser,
            fn on_tok(p: *anyopaque, tid: i32) bool {
                const self: *@This() = @ptrCast(@alignCast(p));
                _ = self.parser.feed(tid);
                return true;
            }
        };
        var nctx: Ctx = .{ .parser = &parser };
        const res = engine.generate_mm(bufs.prompt_ids[0..prompt_len], mm.vis_embeds, mm.spans[0..mm.span_count], max_tokens, tok.id_ink_end_sampling, tok.id_endoftext, Ctx.on_tok, @ptrCast(&nctx), &.{});
        parser.flush();
        const finish = if (parser.tool_count > 0) "tool_calls" else if (res.tokens_generated >= max_tokens) "length" else "stop";

        var w = sys.BufWriter.init(bufs.resp);
        _ = w.put_fmt(
            "{{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"",
            .{ req_id, created, cfg.model_name },
        );
        put_json_escaped(&w, parser.content_w.slice());
        _ = w.put_byte('"');
        if (parser.reasoning_w.len > 0) {
            _ = w.put_slice(",\"reasoning_content\":\"");
            put_json_escaped(&w, parser.reasoning_w.slice());
            _ = w.put_byte('"');
        }
        if (parser.tool_count > 0) {
            _ = w.put_slice(",\"tool_calls\":[");
            var ti: usize = 0;
            while (ti < parser.tool_count) : (ti += 1) {
                const tc = parser.tool_calls[ti];
                if (ti > 0) _ = w.put_byte(',');
                _ = w.put_fmt("{{\"id\":\"call_{s}\",\"type\":\"function\",\"function\":{{\"name\":\"", .{tc.id_hex});
                put_json_escaped(&w, bufs.tool_store[tc.name_off .. tc.name_off + tc.name_len]);
                _ = w.put_slice("\",\"arguments\":\"");
                put_json_escaped(&w, bufs.tool_store[tc.args_off .. tc.args_off + tc.args_len]);
                _ = w.put_slice("\"}}");
            }
            _ = w.put_byte(']');
        }
        _ = w.put_fmt(
            "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"decode_tps\":{d:.2}}}}}",
            .{
                finish,
                prompt_len,
                res.tokens_generated,
                prompt_len + res.tokens_generated,
                res.cached_tokens,
                res.prefill_ms,
                res.decode_ms,
                if (res.decode_ms > 0.0) @as(f64, @floatFromInt(res.tokens_generated)) / (res.decode_ms / 1000.0) else 0.0,
            },
        );
        _ = send_http(cfd, "200 OK", "application/json", w.slice());
    }
}

pub fn handle_completions_body(
    cfd: i32,
    body: []const u8,
    engine: *ie.Inkling2Engine,
    tok: *const tokenizer_mod.Tokenizer,
    cfg: server_mod.QwenServerConfig,
    bufs: *Buffers,
    req_counter: *u64,
) void {
    var stream_mode = false;
    var max_tokens: u32 = 4096;
    var temp: f32 = cfg.default_temperature;
    var top_p: f32 = cfg.default_top_p;
    var top_k: i32 = cfg.default_top_k;
    var prompt_str: []const u8 = &.{};

    var pos: usize = 0;
    tokenizer_mod.skip_ws(body, &pos);
    if (pos >= body.len or body[pos] != '{') {
        _ = send_http(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
        return;
    }
    pos += 1;
    var kb: [128]u8 = undefined;
    while (pos < body.len) {
        tokenizer_mod.skip_ws(body, &pos);
        if (pos >= body.len or body[pos] == '}') break;
        const k = tokenizer_mod.parse_json_string(body, &pos, &kb) orelse break;
        tokenizer_mod.skip_ws(body, &pos);
        if (pos < body.len and body[pos] == ':') pos += 1;
        tokenizer_mod.skip_ws(body, &pos);

        if (std.mem.eql(u8, k, "stream")) {
            stream_mode = parse_bool(body, &pos);
        } else if (std.mem.eql(u8, k, "max_tokens")) {
            const v = tokenizer_mod.parse_i64(body, &pos);
            if (v > 0) max_tokens = @intCast(@min(v, 131072));
        } else if (std.mem.eql(u8, k, "temperature")) {
            temp = parse_f32(body, &pos);
        } else if (std.mem.eql(u8, k, "top_p")) {
            top_p = parse_f32(body, &pos);
        } else if (std.mem.eql(u8, k, "top_k")) {
            top_k = @intCast(tokenizer_mod.parse_i64(body, &pos));
        } else if (std.mem.eql(u8, k, "prompt") and pos < body.len and body[pos] == '"') {
            prompt_str = tokenizer_mod.parse_json_string(body, &pos, bufs.render) orelse &.{};
        } else {
            tokenizer_mod.skip_json_value(body, &pos);
        }
        tokenizer_mod.skip_ws(body, &pos);
        if (pos < body.len and body[pos] == ',') pos += 1;
    }

    const prompt_len = tok.encode_into(prompt_str, true, &bufs.tok_scratch, bufs.prompt_ids);
    if (prompt_len == 0 or prompt_len >= cfg.context_tokens_max) {
        _ = send_http(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"Prompt empty or exceeds ctx\"}}");
        return;
    }
    const avail: u32 = cfg.context_tokens_max - @as(u32, @intCast(prompt_len)) - 1;
    if (max_tokens > avail) max_tokens = avail;
    if (max_tokens == 0) max_tokens = 1;

    req_counter.* += 1;
    const req_id = req_counter.*;
    const created: u64 = @intCast(@max(0, sys.epoch_seconds()));
    engine.sample_params = .{ .temperature = temp, .top_p = top_p, .top_k = top_k, .seed = sys.monotonic_ns() ^ req_id };
    var parser = InklingStreamParser.init(tok, true, true, bufs, sys.monotonic_ns() ^ req_id);

    if (stream_mode) {
        const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if (!sys.write_all(cfd, hdr)) return;
        const Ctx = struct {
            cfd: i32,
            req_id: u64,
            created: u64,
            model: []const u8,
            parser: *InklingStreamParser,
            sse: []u8,
            fn on_tok(p: *anyopaque, tid: i32) bool {
                const self: *@This() = @ptrCast(@alignCast(p));
                const d = self.parser.feed(tid);
                if (d.content.len == 0) return true;
                var w = sys.BufWriter.init(self.sse);
                _ = w.put_fmt("data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":\"", .{ self.req_id, self.created, self.model });
                put_json_escaped(&w, d.content);
                _ = w.put_slice("\",\"logprobs\":null,\"finish_reason\":null}]}\n\n");
                return sys.write_all(self.cfd, w.slice());
            }
        };
        var sctx: Ctx = .{ .cfd = cfd, .req_id = req_id, .created = created, .model = cfg.model_name, .parser = &parser, .sse = bufs.sse };
        const res = engine.generate(bufs.prompt_ids[0..prompt_len], max_tokens, tok.id_ink_end_sampling, tok.id_endoftext, Ctx.on_tok, @ptrCast(&sctx), &.{});
        const finish = if (res.tokens_generated >= max_tokens) "length" else "stop";
        var w = sys.BufWriter.init(bufs.sse);
        _ = w.put_fmt(
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"{s}\"}}]}}\n\ndata: [DONE]\n\n",
            .{ req_id, created, cfg.model_name, finish },
        );
        _ = sys.write_all(cfd, w.slice());
    } else {
        const Ctx = struct {
            parser: *InklingStreamParser,
            fn on_tok(p: *anyopaque, tid: i32) bool {
                const self: *@This() = @ptrCast(@alignCast(p));
                _ = self.parser.feed(tid);
                return true;
            }
        };
        var nctx: Ctx = .{ .parser = &parser };
        const res = engine.generate(bufs.prompt_ids[0..prompt_len], max_tokens, tok.id_ink_end_sampling, tok.id_endoftext, Ctx.on_tok, @ptrCast(&nctx), &.{});
        const finish = if (res.tokens_generated >= max_tokens) "length" else "stop";
        var w = sys.BufWriter.init(bufs.resp);
        _ = w.put_fmt(
            "{{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":\"",
            .{ req_id, created, cfg.model_name },
        );
        put_json_escaped(&w, parser.content_w.slice());
        _ = w.put_fmt(
            "\",\"logprobs\":null,\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
            .{ finish, prompt_len, res.tokens_generated, prompt_len + res.tokens_generated },
        );
        _ = send_http(cfd, "200 OK", "application/json", w.slice());
    }
}

fn send_sse_tool_calls(
    cfd: i32,
    sse_buf: []u8,
    req_id: u64,
    created: u64,
    model_name: []const u8,
    parser: *const InklingStreamParser,
    tool_store: []const u8,
) bool {
    const arg_chunk_bytes: usize = 4096;
    var ti: usize = 0;
    while (ti < parser.tool_count) : (ti += 1) {
        const tc = parser.tool_calls[ti];
        const tname = tool_store[tc.name_off .. tc.name_off + tc.name_len];
        const targs = tool_store[tc.args_off .. tc.args_off + tc.args_len];

        var first_end: usize = @min(targs.len, arg_chunk_bytes);
        if (first_end < targs.len) {
            var back: usize = 0;
            while (back < 4 and first_end > 1 and (targs[first_end] & 0xC0) == 0x80) : (back += 1) first_end -= 1;
        }
        var w = sys.BufWriter.init(sse_buf);
        _ = w.put_fmt("data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_{s}\",\"type\":\"function\",\"function\":{{\"name\":\"", .{ req_id, created, model_name, ti, tc.id_hex });
        put_json_escaped(&w, tname);
        _ = w.put_slice("\",\"arguments\":\"");
        put_json_escaped(&w, targs[0..first_end]);
        _ = w.put_slice("\"}}]},\"finish_reason\":null}]}\n\n");
        if (!sys.write_all(cfd, w.slice())) return false;

        var off: usize = first_end;
        while (off < targs.len) {
            var end: usize = @min(targs.len, off + arg_chunk_bytes);
            if (end < targs.len) {
                var back: usize = 0;
                while (back < 4 and end > off + 1 and (targs[end] & 0xC0) == 0x80) : (back += 1) end -= 1;
            }
            w.reset();
            _ = w.put_fmt("data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"function\":{{\"arguments\":\"", .{ req_id, created, model_name, ti });
            put_json_escaped(&w, targs[off..end]);
            _ = w.put_slice("\"}}]},\"finish_reason\":null}]}\n\n");
            if (!sys.write_all(cfd, w.slice())) return false;
            off = end;
        }
    }
    return true;
}

fn json_array_has_items(arr: []const u8) bool {
    if (arr.len < 2 or arr[0] != '[') return false;
    var p: usize = 1;
    tokenizer_mod.skip_ws(arr, &p);
    return p < arr.len and arr[p] != ']';
}

fn build_chat_prompt(
    mm: *MMBuild,
    tok: *const tokenizer_mod.Tokenizer,
    sc: *tokenizer_mod.TokenizerScratch,
    out_ids: []i32,
    vision: *iv.Inkling2Vision,
    messages_json: []const u8,
    tools_json: []const u8,
    effort: []const u8,
    enable_thinking: bool,
    render_buf: []u8,
    scratch: []u8,
) void {
    const eff_num = effort_to_num_str(effort);

    // 1. Normalized Inkling-2-Mini tool declarations
    if (json_array_has_items(tools_json)) {
        mm.append_text(tok, sc, out_ids, "<|message_system|>tool_declare<|content_xml|>", true);
        var rw = sys.BufWriter.init(render_buf);
        _ = rw.put_byte('[');
        var tp: usize = 1;
        var t_iter: u32 = 0;
        var emitted_tools: u32 = 0;
        while (tp < tools_json.len and t_iter < 256) : (t_iter += 1) {
            tokenizer_mod.skip_ws(tools_json, &tp);
            if (tp >= tools_json.len or tools_json[tp] == ']') break;
            const t_start = tp;
            tokenizer_mod.skip_json_value(tools_json, &tp);
            const tool_obj = tools_json[t_start..tp];
            if (tool_obj.len >= 2 and tool_obj[0] == '{') {
                const fn_obj = extract_raw_field(tool_obj, "function") orelse tool_obj;
                var type_buf: [64]u8 = undefined;
                const ttype = extract_string_field(tool_obj, "type", &type_buf) orelse "function";
                var tname_buf: [256]u8 = undefined;
                const tname = extract_string_field(fn_obj, "name", &tname_buf) orelse "";
                const tdesc = extract_string_field(fn_obj, "description", scratch) orelse "";
                const tparams = extract_raw_field(fn_obj, "parameters") orelse "{}";

                if (emitted_tools > 0) _ = rw.put_byte(',');
                _ = rw.put_slice("{\"description\":\"");
                put_json_escaped(&rw, tdesc);
                _ = rw.put_slice("\",\"name\":\"");
                put_json_escaped(&rw, tname);
                _ = rw.put_slice("\",\"parameters\":");
                _ = rw.put_slice(tparams);
                _ = rw.put_slice(",\"type\":\"");
                put_json_escaped(&rw, ttype);
                _ = rw.put_slice("\"}");
                emitted_tools += 1;
            }
            tokenizer_mod.skip_ws(tools_json, &tp);
            if (tp < tools_json.len and tools_json[tp] == ',') tp += 1;
        }
        _ = rw.put_byte(']');
        mm.append_text(tok, sc, out_ids, rw.slice(), false);
        mm.append_text(tok, sc, out_ids, "<|end_message|>", true);
    }

    var effort_emitted = false;
    var pos: usize = 0;
    tokenizer_mod.skip_ws(messages_json, &pos);
    if (pos < messages_json.len and messages_json[pos] == '[') pos += 1;

    var msg_iter: u32 = 0;
    while (pos < messages_json.len and msg_iter < 1024) : (msg_iter += 1) {
        tokenizer_mod.skip_ws(messages_json, &pos);
        if (pos >= messages_json.len or messages_json[pos] == ']') break;
        if (messages_json[pos] != '{') {
            tokenizer_mod.skip_json_value(messages_json, &pos);
            tokenizer_mod.skip_ws(messages_json, &pos);
            if (pos < messages_json.len and messages_json[pos] == ',') pos += 1;
            continue;
        }
        const obj_start = pos;
        tokenizer_mod.skip_json_value(messages_json, &pos);
        const msg_obj = messages_json[obj_start..pos];

        var role_buf: [32]u8 = undefined;
        const role = extract_string_field(msg_obj, "role", &role_buf) orelse "user";
        const is_sys = std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer");
        const is_assistant = std.mem.eql(u8, role, "assistant");
        const is_tool = std.mem.eql(u8, role, "tool");

        if (!effort_emitted and !is_sys) {
            mm.append_text(tok, sc, out_ids, "<|message_system|><|content_text|>Thinking effort level: ", true);
            mm.append_text(tok, sc, out_ids, eff_num, true);
            mm.append_text(tok, sc, out_ids, "<|end_message|>", true);
            effort_emitted = true;
        }

        const rtok: []const u8 = if (is_sys)
            "<|message_system|>"
        else if (is_assistant)
            "<|message_model|>"
        else if (is_tool)
            "<|message_tool|>"
        else
            "<|message_user|>";

        var name_buf: [128]u8 = undefined;
        var resolved_name: []const u8 = extract_string_field(msg_obj, "name", &name_buf) orelse &.{};
        if (is_tool and resolved_name.len == 0) {
            var tcid_buf: [128]u8 = undefined;
            if (extract_string_field(msg_obj, "tool_call_id", &tcid_buf)) |tcid| {
                resolved_name = resolve_tool_name_by_id(messages_json[0..obj_start], tcid, &name_buf) orelse &.{};
            }
        }

        const tc_raw_opt = if (is_assistant) extract_raw_field(msg_obj, "tool_calls") else null;
        const has_tool_calls = (tc_raw_opt != null and json_array_has_items(tc_raw_opt.?));
        var has_reasoning = false;
        var emitted_assistant = false;

        // Preserve prior assistant reasoning_content (official Inkling-2-Mini chat_template.jinja lines 67-69!)
        // Eliminates multi-turn agentic amnesia / self-check loops AND preserves Prefix KV Cache across tool turns!
        if (is_assistant) {
            const rc_opt = extract_raw_field(msg_obj, "reasoning_content") orelse extract_raw_field(msg_obj, "reasoning");
            if (rc_opt) |rc_raw| {
                if (rc_raw.len > 0 and rc_raw[0] == '"') {
                    var rcp: usize = 0;
                    if (tokenizer_mod.parse_json_string(rc_raw, &rcp, scratch)) |rcs| {
                        if (rcs.len > 0) {
                            has_reasoning = true;
                            emitted_assistant = true;
                            mm.append_text(tok, sc, out_ids, rtok, true);
                            if (resolved_name.len > 0) mm.append_text(tok, sc, out_ids, resolved_name, false);
                            mm.append_text(tok, sc, out_ids, "<|content_thinking|>", true);
                            mm.append_text(tok, sc, out_ids, rcs, false);
                            mm.append_text(tok, sc, out_ids, "<|end_message|>", true);
                        }
                    }
                }
            }
        }

        // Content (string or multimodal array)
        if (extract_raw_field(msg_obj, "content")) |c_raw| {
            if (c_raw.len > 0 and c_raw[0] == '"') {
                var cp: usize = 0;
                if (tokenizer_mod.parse_json_string(c_raw, &cp, scratch)) |cs| {
                    if (cs.len > 0 or !(is_assistant and (has_tool_calls or has_reasoning))) {
                        emitted_assistant = true;
                        mm.append_text(tok, sc, out_ids, rtok, true);
                        if (resolved_name.len > 0) mm.append_text(tok, sc, out_ids, resolved_name, false);
                        mm.append_text(tok, sc, out_ids, "<|content_text|>", true);
                        mm.append_text(tok, sc, out_ids, cs, false);
                        mm.append_text(tok, sc, out_ids, "<|end_message|>", true);
                    }
                }
            } else if (c_raw.len > 0 and c_raw[0] == '[') {
                emitted_assistant = true;
                emit_content_parts(mm, tok, sc, out_ids, vision, rtok, resolved_name, c_raw, scratch);
            }
        }

        // Reconstruct prior assistant tool_calls in Inkling's native tool_invoke format!
        if (has_tool_calls) {
            const tc_arr = tc_raw_opt.?;
            var tcp: usize = 1;
            var tc_iter: u32 = 0;
            while (tcp < tc_arr.len and tc_iter < 64) : (tc_iter += 1) {
                tokenizer_mod.skip_ws(tc_arr, &tcp);
                if (tcp >= tc_arr.len or tc_arr[tcp] == ']') break;
                const tc_start = tcp;
                tokenizer_mod.skip_json_value(tc_arr, &tcp);
                const tc_obj = tc_arr[tc_start..tcp];
                if (extract_raw_field(tc_obj, "function")) |fn_obj| {
                    var fname_buf: [256]u8 = undefined;
                    if (extract_string_field(fn_obj, "name", &fname_buf)) |fname| {
                        emitted_assistant = true;
                        mm.append_text(tok, sc, out_ids, "<|message_model|>", true);
                        mm.append_text(tok, sc, out_ids, fname, false);
                        mm.append_text(tok, sc, out_ids, "<|content_invoke_tool_json|>", true);

                        var tw = sys.BufWriter.init(render_buf);
                        _ = tw.put_slice("{\"name\":\"");
                        put_json_escaped(&tw, fname);
                        _ = tw.put_slice("\",\"args\":");
                        if (extract_raw_field(fn_obj, "arguments")) |args_raw| {
                            if (args_raw.len > 0 and args_raw[0] == '"') {
                                var ap2: usize = 0;
                                if (tokenizer_mod.parse_json_string(args_raw, &ap2, scratch)) |args_str| {
                                    const trimmed = trim_ascii_ws(args_str);
                                    _ = tw.put_slice(if (trimmed.len > 0) trimmed else "{}");
                                } else {
                                    _ = tw.put_slice("{}");
                                }
                            } else {
                                const trimmed = trim_ascii_ws(args_raw);
                                _ = tw.put_slice(if (trimmed.len > 0) trimmed else "{}");
                            }
                        } else {
                            _ = tw.put_slice("{}");
                        }
                        _ = tw.put_byte('}');
                        mm.append_text(tok, sc, out_ids, tw.slice(), false);
                        mm.append_text(tok, sc, out_ids, "<|end_message|>", true);
                    }
                }
                tokenizer_mod.skip_ws(tc_arr, &tcp);
                if (tcp < tc_arr.len and tc_arr[tcp] == ',') tcp += 1;
            }
        }

        if (is_assistant and emitted_assistant) {
            mm.append_text(tok, sc, out_ids, "<|content_model_end_sampling|>", true);
        }

        tokenizer_mod.skip_ws(messages_json, &pos);
        if (pos < messages_json.len and messages_json[pos] == ',') pos += 1;
    }

    if (!effort_emitted) {
        mm.append_text(tok, sc, out_ids, "<|message_system|><|content_text|>Thinking effort level: ", true);
        mm.append_text(tok, sc, out_ids, eff_num, true);
        mm.append_text(tok, sc, out_ids, "<|end_message|>", true);
    }
    if (!enable_thinking) {
        mm.append_text(tok, sc, out_ids, "<|message_model|><|content_text|>", true);
    }
}

fn resolve_tool_name_by_id(prior_messages_prefix: []const u8, target_id: []const u8, out_buf: []u8) ?[]const u8 {
    if (prior_messages_prefix.len < 2 or target_id.len == 0) return null;
    var pos: usize = 1;
    var msg_iter: u32 = 0;
    while (pos < prior_messages_prefix.len and msg_iter < 1024) : (msg_iter += 1) {
        tokenizer_mod.skip_ws(prior_messages_prefix, &pos);
        if (pos >= prior_messages_prefix.len or prior_messages_prefix[pos] != '{') {
            if (pos < prior_messages_prefix.len) pos += 1;
            continue;
        }
        const obj_start = pos;
        tokenizer_mod.skip_json_value(prior_messages_prefix, &pos);
        const msg_obj = prior_messages_prefix[obj_start..pos];
        if (extract_raw_field(msg_obj, "tool_calls")) |tc_arr| {
            if (tc_arr.len > 2 and tc_arr[0] == '[') {
                var tcp: usize = 1;
                var tc_iter: u32 = 0;
                while (tcp < tc_arr.len and tc_iter < 64) : (tc_iter += 1) {
                    tokenizer_mod.skip_ws(tc_arr, &tcp);
                    if (tcp >= tc_arr.len or tc_arr[tcp] == ']') break;
                    const tc_start = tcp;
                    tokenizer_mod.skip_json_value(tc_arr, &tcp);
                    const tc_obj = tc_arr[tc_start..tcp];
                    var id_buf: [128]u8 = undefined;
                    if (extract_string_field(tc_obj, "id", &id_buf)) |tid| {
                        if (std.mem.eql(u8, tid, target_id)) {
                            if (extract_raw_field(tc_obj, "function")) |fn_obj| {
                                return extract_string_field(fn_obj, "name", out_buf);
                            }
                        }
                    }
                    tokenizer_mod.skip_ws(tc_arr, &tcp);
                    if (tcp < tc_arr.len and tc_arr[tcp] == ',') tcp += 1;
                }
            }
        }
        tokenizer_mod.skip_ws(prior_messages_prefix, &pos);
        if (pos < prior_messages_prefix.len and prior_messages_prefix[pos] == ',') pos += 1;
    }
    return null;
}

fn emit_content_parts(
    mm: *MMBuild,
    tok: *const tokenizer_mod.Tokenizer,
    sc: *tokenizer_mod.TokenizerScratch,
    out_ids: []i32,
    vision: *iv.Inkling2Vision,
    rtok: []const u8,
    mname: []const u8,
    arr: []const u8,
    scratch: []u8,
) void {
    var pos: usize = 0;
    if (pos >= arr.len or arr[pos] != '[') return;
    pos += 1;
    var tb: [64]u8 = undefined;

    while (pos < arr.len) {
        tokenizer_mod.skip_ws(arr, &pos);
        if (pos >= arr.len or arr[pos] == ']') break;
        if (arr[pos] == '"') {
            if (tokenizer_mod.parse_json_string(arr, &pos, scratch)) |ts| {
                mm.append_text(tok, sc, out_ids, rtok, true);
                if (mname.len > 0) mm.append_text(tok, sc, out_ids, mname, false);
                mm.append_text(tok, sc, out_ids, "<|content_text|>", true);
                mm.append_text(tok, sc, out_ids, ts, false);
                mm.append_text(tok, sc, out_ids, "<|end_message|>", true);
            }
        } else if (arr[pos] == '{') {
            const obj_st = pos;
            tokenizer_mod.skip_json_value(arr, &pos);
            const part_obj = arr[obj_st..pos];
            const ptype = extract_string_field(part_obj, "type", &tb) orelse "text";
            const is_img = std.mem.eql(u8, ptype, "image_url") or std.mem.eql(u8, ptype, "image") or std.mem.eql(u8, ptype, "input_image");

            if (is_img) {
                var img_url: ?[]const u8 = null;
                if (extract_raw_field(part_obj, "image_url")) |iu_raw| {
                    if (iu_raw.len > 0 and iu_raw[0] == '"') {
                        var up: usize = 0;
                        img_url = tokenizer_mod.parse_json_string(iu_raw, &up, scratch);
                    } else if (iu_raw.len > 0 and iu_raw[0] == '{') {
                        img_url = extract_string_field(iu_raw, "url", scratch);
                    }
                } else if (extract_string_field(part_obj, "image", scratch)) |u| {
                    img_url = u;
                } else if (extract_string_field(part_obj, "url", scratch)) |u| {
                    img_url = u;
                }
                if (img_url) |uri| {
                    if (vision.encode_image(uri, 1280 * 1280)) |enc_img_const| {
                        var enc_img = enc_img_const;
                        defer enc_img.deinit();
                        mm.append_text(tok, sc, out_ids, rtok, true);
                        if (mname.len > 0) mm.append_text(tok, sc, out_ids, mname, false);
                        mm.append_text(tok, sc, out_ids, "<|content_image|>", true);
                        mm.append_image(out_ids, &enc_img);
                        mm.append_text(tok, sc, out_ids, "<|end_message|>", true);
                    }
                }
            } else if (extract_string_field(part_obj, "text", scratch)) |ts| {
                mm.append_text(tok, sc, out_ids, rtok, true);
                if (mname.len > 0) mm.append_text(tok, sc, out_ids, mname, false);
                mm.append_text(tok, sc, out_ids, "<|content_text|>", true);
                mm.append_text(tok, sc, out_ids, ts, false);
                mm.append_text(tok, sc, out_ids, "<|end_message|>", true);
            }
        } else {
            tokenizer_mod.skip_json_value(arr, &pos);
        }
        tokenizer_mod.skip_ws(arr, &pos);
        if (pos < arr.len and arr[pos] == ',') pos += 1;
    }
}

fn extract_raw_field(json: []const u8, target: []const u8) ?[]const u8 {
    var p: usize = 0;
    tokenizer_mod.skip_ws(json, &p);
    if (p >= json.len or json[p] != '{') return null;
    p += 1;
    var kbuf: [128]u8 = undefined;
    var iter: u32 = 0;
    while (p < json.len and iter < 256) : (iter += 1) {
        tokenizer_mod.skip_ws(json, &p);
        if (p >= json.len or json[p] == '}') break;
        const k = tokenizer_mod.parse_json_string(json, &p, &kbuf) orelse break;
        tokenizer_mod.skip_ws(json, &p);
        if (p >= json.len or json[p] != ':') break;
        p += 1;
        tokenizer_mod.skip_ws(json, &p);
        const vs = p;
        tokenizer_mod.skip_json_value(json, &p);
        if (std.mem.eql(u8, k, target)) return json[vs..p];
        tokenizer_mod.skip_ws(json, &p);
        if (p < json.len and json[p] == ',') p += 1;
    }
    return null;
}

fn extract_string_field(json: []const u8, target: []const u8, out: []u8) ?[]const u8 {
    const raw = extract_raw_field(json, target) orelse return null;
    if (raw.len < 2 or raw[0] != '"') return null;
    var p: usize = 0;
    return tokenizer_mod.parse_json_string(raw, &p, out);
}

fn trim_ascii_ws(s: []const u8) []const u8 {
    var a: usize = 0;
    var b: usize = s.len;
    while (a < b and (s[a] == ' ' or s[a] == '\t' or s[a] == '\r' or s[a] == '\n')) : (a += 1) {}
    while (b > a and (s[b - 1] == ' ' or s[b - 1] == '\t' or s[b - 1] == '\r' or s[b - 1] == '\n')) : (b -= 1) {}
    return s[a..b];
}

pub const HttpRequest = struct {
    method: []const u8,
    path: []const u8,
    body: []const u8,
};

pub fn read_http_request(cfd: i32, buf: []u8) ?HttpRequest {
    var got: usize = 0;
    var hdr_end: ?usize = null;
    while (got < buf.len) {
        const n = sys.read(cfd, buf[got..].ptr, buf.len - got);
        if (n <= 0) break;
        got += @intCast(n);
        if (std.mem.indexOf(u8, buf[0..got], "\r\n\r\n")) |idx| {
            hdr_end = idx + 4;
            break;
        }
    }
    const hend = hdr_end orelse return null;
    const hdr = buf[0..hend];
    const clen = parse_content_length(hdr);
    while (got < hend + clen and got < buf.len) {
        const n = sys.read(cfd, buf[got..].ptr, @min(buf.len - got, hend + clen - got));
        if (n <= 0) break;
        got += @intCast(n);
    }
    const sp1 = std.mem.indexOfScalar(u8, hdr, ' ') orelse return null;
    const sp2 = std.mem.indexOfScalarPos(u8, hdr, sp1 + 1, ' ') orelse return null;
    const raw_path = hdr[sp1 + 1 .. sp2];
    const qpos = std.mem.indexOfScalar(u8, raw_path, '?') orelse raw_path.len;
    const bend = @min(got, hend + clen);
    return .{ .method = hdr[0..sp1], .path = raw_path[0..qpos], .body = buf[hend..bend] };
}

fn parse_content_length(hdr: []const u8) usize {
    var i: usize = 0;
    while (i + 15 < hdr.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(hdr[i .. i + 15], "content-length:")) {
            var p = i + 15;
            while (p < hdr.len and (hdr[p] == ' ' or hdr[p] == '\t')) : (p += 1) {}
            var v: usize = 0;
            while (p < hdr.len and hdr[p] >= '0' and hdr[p] <= '9') : (p += 1) v = v * 10 + (hdr[p] - '0');
            return v;
        }
    }
    return 0;
}

pub fn send_http(cfd: i32, status: []const u8, ctype: []const u8, body: []const u8) bool {
    var hbuf: [512]u8 = undefined;
    var w = sys.BufWriter.init(&hbuf);
    _ = w.put_fmt(
        "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n",
        .{ status, ctype, body.len },
    );
    if (!sys.write_all(cfd, w.slice())) return false;
    return if (body.len > 0) sys.write_all(cfd, body) else true;
}

fn parse_bool(data: []const u8, pos: *usize) bool {
    tokenizer_mod.skip_ws(data, pos);
    if (pos.* + 4 <= data.len and std.mem.eql(u8, data[pos.* .. pos.* + 4], "true")) {
        pos.* += 4;
        return true;
    }
    tokenizer_mod.skip_json_value(data, pos);
    return false;
}

fn parse_f32(data: []const u8, pos: *usize) f32 {
    tokenizer_mod.skip_ws(data, pos);
    const st = pos.*;
    tokenizer_mod.skip_json_value(data, pos);
    return std.fmt.parseFloat(f32, data[st..pos.*]) catch 0.0;
}

fn valid_utf8_prefix(s: []const u8) usize {
    var i: usize = 0;
    while (i < s.len) {
        const b = s[i];
        const need: usize = if (b < 0x80) 1 else if ((b & 0xE0) == 0xC0) 2 else if ((b & 0xF0) == 0xE0) 3 else if ((b & 0xF8) == 0xF0) 4 else 1;
        if (i + need > s.len) break;
        i += need;
    }
    return i;
}

fn put_json_escaped(w: *sys.BufWriter, s: []const u8) void {
    for (s) |c| {
        switch (c) {
            '"' => _ = w.put_slice("\\\""),
            '\\' => _ = w.put_slice("\\\\"),
            '\n' => _ = w.put_slice("\\n"),
            '\r' => _ = w.put_slice("\\r"),
            '\t' => _ = w.put_slice("\\t"),
            else => {
                if (c < 0x20) {
                    _ = w.put_fmt("\\u{x:0>4}", .{c});
                } else {
                    _ = w.put_byte(c);
                }
            },
        }
    }
}

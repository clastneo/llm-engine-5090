// Clean-room OpenAI HTTP/1.1 + SSE Server for Inkling-2-Mini (Inkling2LoopForConditionalGeneration).
// Implements Inkling-2-Mini's exact chat_template.jinja:
// - Thinking effort system message: <|message_system|><|content_text|>Thinking effort level: {num}<|end_message|>
// - Tool declarations: <|message_system|>tool_declare<|content_xml|>[...]<|end_message|>
// - Messages: <|message_user|>, <|message_model|>, <|message_system|>, <|message_tool|>
// - Stream parser splits <|content_thinking|> -> reasoning_content, <|content_text|> -> content,
//   <|content_invoke_tool_json|> -> OpenAI tool_calls, stopping at <|content_model_end_sampling|> (200006).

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
const tool_calls_max: usize = 16;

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

const Buffers = struct {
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

    fn init() Buffers {
        return .{
            .req = sys.alloc_zeroed(u8, req_buf_bytes),
            .render = sys.alloc_zeroed(u8, render_buf_bytes),
            .resp = sys.alloc_zeroed(u8, resp_buf_bytes),
            .content = sys.alloc_zeroed(u8, content_buf_bytes),
            .reasoning = sys.alloc_zeroed(u8, reasoning_buf_bytes),
            .tool_raw = sys.alloc_zeroed(u8, 65536),
            .tool_store = sys.alloc_zeroed(u8, 131072),
            .scratch = sys.alloc_zeroed(u8, scratch_str_bytes),
            .sse = sys.alloc_zeroed(u8, sse_buf_bytes),
            .prompt_ids = sys.alloc_zeroed(i32, prompt_tokens_max),
            .tok_scratch = tokenizer_mod.TokenizerScratch.init(),
        };
    }

    fn deinit(self: *Buffers) void {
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

const StreamMode = enum { header, thinking, text, tool_json };

const InklingStreamParser = struct {
    tok: *const tokenizer_mod.Tokenizer,
    raw_thinking: bool,
    mode: StreamMode = .header,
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

    fn init(tok: *const tokenizer_mod.Tokenizer, raw_thinking: bool, bufs: *Buffers, seed: u64) InklingStreamParser {
        return .{
            .tok = tok,
            .raw_thinking = raw_thinking,
            .content_w = sys.BufWriter.init(bufs.content),
            .reasoning_w = sys.BufWriter.init(bufs.reasoning),
            .tool_raw_w = sys.BufWriter.init(bufs.tool_raw),
            .tool_store_w = sys.BufWriter.init(bufs.tool_store),
            .prng = seed,
        };
    }

    fn feed(self: *InklingStreamParser, tid: i32) Delta {
        if (tid == self.tok.id_ink_end_sampling or tid == self.tok.id_endoftext) return .{};
        if (self.raw_thinking) {
            return self.push_utf8(self.tok.decode_token_bytes(tid, false), false);
        }
        if (tid == self.tok.id_ink_msg_model) {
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
            self.mode = .header;
            self.pending_utf8_len = 0;
            return .{};
        }
        switch (self.mode) {
            .header => return .{}, // swallows optional assistant/tool name before <|content_*|>
            .thinking => return self.push_utf8(self.tok.decode_token_bytes(tid, true), true),
            .text => return self.push_utf8(self.tok.decode_token_bytes(tid, true), false),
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

        while (pos < raw.len) {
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
                args_slice = raw[start..pos];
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
    if (sys.listen(lfd, 16) < 0) {
        _ = sys.close(lfd);
        return 1;
    }
    g_lfd.store(lfd, .release);

    var bufs = Buffers.init();
    defer bufs.deinit();

    sys.print(
        "[inkling2-server] Ready on http://{s}:{d} (model={s}, ctx={d}, kv={s}, effort={s})\n",
        .{ cfg.host, cfg.port, cfg.model_name, cfg.context_tokens_max, engine.kv_format.name(), cfg.default_effort },
    );

    var req_counter: u64 = 1;
    while (!g_stop.load(.acquire)) {
        const cfd = sys.accept(lfd, null, null);
        if (cfd < 0) {
            if (g_stop.load(.acquire)) break;
            continue;
        }
        defer _ = sys.close(cfd);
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
        _ = send_http(cfd, "200 OK", "application/json", "{\"status\":\"ok\"}");
        return;
    }
    if (std.mem.eql(u8, req.path, "/v1/models")) {
        var rw = sys.BufWriter.init(bufs.resp);
        _ = rw.put_fmt(
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"llm-engine-5090\",\"context_length\":{d}}}]}}",
            .{ cfg.model_name, cfg.context_tokens_max },
        );
        _ = send_http(cfd, "200 OK", "application/json", rw.slice());
        return;
    }
    if (!std.mem.eql(u8, req.path, "/v1/chat/completions") or !std.mem.eql(u8, req.method, "POST")) {
        _ = send_http(cfd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"Not found\"}}");
        return;
    }

    handle_chat(cfd, req.body, engine, tok, vision, cfg, bufs, req_counter);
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

    fn append_text(self: *MMBuild, tok: *const tokenizer_mod.Tokenizer, sc: *tokenizer_mod.TokenizerScratch, out_ids: []i32, txt: []const u8) void {
        if (txt.len == 0 or self.prompt_len >= out_ids.len) return;
        const n = tok.encode_into(txt, true, sc, out_ids[self.prompt_len..]);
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

fn handle_chat(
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
    var max_tokens: u32 = 4096;
    var temp: f32 = cfg.default_temperature;
    var top_p: f32 = cfg.default_top_p;
    var top_k: i32 = cfg.default_top_k;
    var effort_buf: [32]u8 = undefined;
    var effort: []const u8 = cfg.default_effort;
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

    var mm: MMBuild = .{};
    defer mm.deinit();
    build_chat_prompt(&mm, tok, &bufs.tok_scratch, bufs.prompt_ids, vision, messages_json, tools_json, effort, bufs.scratch);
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
    const created = @divFloor(sys.monotonic_ns(), 1_000_000_000);
    engine.sample_params = .{ .temperature = temp, .top_p = top_p, .top_k = top_k, .seed = sys.monotonic_ns() ^ req_id };

    var parser = InklingStreamParser.init(tok, cfg.raw_thinking, bufs, sys.monotonic_ns() ^ req_id);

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

        if (parser.tool_count > 0) {
            var w = sys.BufWriter.init(bufs.sse);
            _ = w.put_fmt("data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[", .{ req_id, created, cfg.model_name });
            var ti: usize = 0;
            while (ti < parser.tool_count) : (ti += 1) {
                const tc = parser.tool_calls[ti];
                if (ti > 0) _ = w.put_byte(',');
                _ = w.put_fmt("{{\"index\":{d},\"id\":\"call_{s}\",\"type\":\"function\",\"function\":{{\"name\":\"", .{ ti, tc.id_hex });
                put_json_escaped(&w, bufs.tool_store[tc.name_off .. tc.name_off + tc.name_len]);
                _ = w.put_slice("\",\"arguments\":\"");
                put_json_escaped(&w, bufs.tool_store[tc.args_off .. tc.args_off + tc.args_len]);
                _ = w.put_slice("\"}}");
            }
            _ = w.put_slice("]},\"finish_reason\":null}]}\n\n");
            _ = sys.write_all(cfd, w.slice());
        }

        const finish = if (parser.tool_count > 0) "tool_calls" else if (res.tokens_generated >= max_tokens) "length" else "stop";
        var w = sys.BufWriter.init(bufs.sse);
        _ = w.put_fmt(
            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\ndata: [DONE]\n\n",
            .{ req_id, created, cfg.model_name, finish, prompt_len, res.tokens_generated, prompt_len + res.tokens_generated },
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
            "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
            .{ finish, prompt_len, res.tokens_generated, prompt_len + res.tokens_generated },
        );
        _ = send_http(cfd, "200 OK", "application/json", w.slice());
    }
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
    scratch: []u8,
) void {
    const eff_num = effort_to_num_str(effort);
    if (tools_json.len > 2) {
        mm.append_text(tok, sc, out_ids, "<|message_system|>tool_declare<|content_xml|>");
        mm.append_text(tok, sc, out_ids, tools_json);
        mm.append_text(tok, sc, out_ids, "<|end_message|>");
    }

    var effort_emitted = false;
    var pos: usize = 0;
    tokenizer_mod.skip_ws(messages_json, &pos);
    if (pos < messages_json.len and messages_json[pos] == '[') pos += 1;

    var kb: [64]u8 = undefined;
    var role_buf: [32]u8 = undefined;
    var name_buf: [128]u8 = undefined;

    while (pos < messages_json.len) {
        tokenizer_mod.skip_ws(messages_json, &pos);
        if (pos >= messages_json.len or messages_json[pos] == ']') break;
        if (messages_json[pos] != '{') {
            tokenizer_mod.skip_json_value(messages_json, &pos);
            continue;
        }
        pos += 1;

        var role: []const u8 = "user";
        var mname: []const u8 = &.{};
        var content_str: []const u8 = &.{};
        var content_arr: []const u8 = &.{};
        var has_arr = false;
        var reasoning: []const u8 = &.{};
        var cw = sys.BufWriter.init(scratch);
        var has_reasoning = false;

        while (pos < messages_json.len) {
            tokenizer_mod.skip_ws(messages_json, &pos);
            if (pos >= messages_json.len or messages_json[pos] == '}') {
                if (pos < messages_json.len) pos += 1;
                break;
            }
            const k = tokenizer_mod.parse_json_string(messages_json, &pos, &kb) orelse break;
            tokenizer_mod.skip_ws(messages_json, &pos);
            if (pos < messages_json.len and messages_json[pos] == ':') pos += 1;
            tokenizer_mod.skip_ws(messages_json, &pos);

            if (std.mem.eql(u8, k, "role")) {
                role = tokenizer_mod.parse_json_string(messages_json, &pos, &role_buf) orelse "user";
            } else if (std.mem.eql(u8, k, "name")) {
                if (pos < messages_json.len and messages_json[pos] == '"') {
                    mname = tokenizer_mod.parse_json_string(messages_json, &pos, &name_buf) orelse &.{};
                } else tokenizer_mod.skip_json_value(messages_json, &pos);
            } else if (std.mem.eql(u8, k, "content")) {
                if (pos < messages_json.len and messages_json[pos] == '"') {
                    const st = cw.len;
                    if (tokenizer_mod.parse_json_string(messages_json, &pos, cw.buf[st..])) |cs| {
                        cw.len += cs.len;
                        content_str = cs;
                    }
                } else if (pos < messages_json.len and messages_json[pos] == '[') {
                    const st = pos;
                    tokenizer_mod.skip_json_value(messages_json, &pos);
                    content_arr = messages_json[st..pos];
                    has_arr = true;
                } else {
                    tokenizer_mod.skip_json_value(messages_json, &pos);
                }
            } else if (std.mem.eql(u8, k, "reasoning_content")) {
                if (pos < messages_json.len and messages_json[pos] == '"') {
                    const st = cw.len;
                    if (tokenizer_mod.parse_json_string(messages_json, &pos, cw.buf[st..])) |rs| {
                        cw.len += rs.len;
                        reasoning = rs;
                        has_reasoning = rs.len > 0;
                    }
                } else tokenizer_mod.skip_json_value(messages_json, &pos);
            } else {
                tokenizer_mod.skip_json_value(messages_json, &pos);
            }
            tokenizer_mod.skip_ws(messages_json, &pos);
            if (pos < messages_json.len and messages_json[pos] == ',') pos += 1;
        }

        if (!effort_emitted and !std.mem.eql(u8, role, "system")) {
            mm.append_text(tok, sc, out_ids, "<|message_system|><|content_text|>Thinking effort level: ");
            mm.append_text(tok, sc, out_ids, eff_num);
            mm.append_text(tok, sc, out_ids, "<|end_message|>");
            effort_emitted = true;
        }

        const rtok: []const u8 = if (std.mem.eql(u8, role, "system"))
            "<|message_system|>"
        else if (std.mem.eql(u8, role, "assistant"))
            "<|message_model|>"
        else if (std.mem.eql(u8, role, "tool"))
            "<|message_tool|>"
        else
            "<|message_user|>";

        if (std.mem.eql(u8, role, "assistant") and has_reasoning) {
            mm.append_text(tok, sc, out_ids, rtok);
            mm.append_text(tok, sc, out_ids, "<|content_thinking|>");
            mm.append_text(tok, sc, out_ids, reasoning);
            mm.append_text(tok, sc, out_ids, "<|end_message|>");
        }

        if (has_arr) {
            emit_content_parts(mm, tok, sc, out_ids, vision, rtok, mname, role, content_arr, scratch[cw.len..]);
        } else if (content_str.len > 0 or !std.mem.eql(u8, role, "assistant") or !has_reasoning) {
            mm.append_text(tok, sc, out_ids, rtok);
            if ((std.mem.eql(u8, role, "tool") or std.mem.eql(u8, role, "assistant")) and mname.len > 0) {
                mm.append_text(tok, sc, out_ids, mname);
            }
            mm.append_text(tok, sc, out_ids, "<|content_text|>");
            mm.append_text(tok, sc, out_ids, content_str);
            mm.append_text(tok, sc, out_ids, "<|end_message|>");
        }

        if (std.mem.eql(u8, role, "assistant")) {
            mm.append_text(tok, sc, out_ids, "<|content_model_end_sampling|>");
        }

        tokenizer_mod.skip_ws(messages_json, &pos);
        if (pos < messages_json.len and messages_json[pos] == ',') pos += 1;
    }

    if (!effort_emitted) {
        mm.append_text(tok, sc, out_ids, "<|message_system|><|content_text|>Thinking effort level: ");
        mm.append_text(tok, sc, out_ids, eff_num);
        mm.append_text(tok, sc, out_ids, "<|end_message|>");
    }
}

fn emit_content_parts(
    mm: *MMBuild,
    tok: *const tokenizer_mod.Tokenizer,
    sc: *tokenizer_mod.TokenizerScratch,
    out_ids: []i32,
    vision: *iv.Inkling2Vision,
    rtok: []const u8,
    mname: []const u8,
    role: []const u8,
    arr: []const u8,
    scratch: []u8,
) void {
    var pos: usize = 0;
    if (pos >= arr.len or arr[pos] != '[') return;
    pos += 1;
    var kb: [64]u8 = undefined;
    var tb: [64]u8 = undefined;

    while (pos < arr.len) {
        tokenizer_mod.skip_ws(arr, &pos);
        if (pos >= arr.len or arr[pos] == ']') break;
        if (arr[pos] == '{') {
            pos += 1;
            var ptype: []const u8 = "text";
            var text_val: []const u8 = &.{};
            var img_url: []const u8 = &.{};
            var sw = sys.BufWriter.init(scratch);

            while (pos < arr.len) {
                tokenizer_mod.skip_ws(arr, &pos);
                if (pos >= arr.len or arr[pos] == '}') {
                    if (pos < arr.len) pos += 1;
                    break;
                }
                const k = tokenizer_mod.parse_json_string(arr, &pos, &kb) orelse break;
                tokenizer_mod.skip_ws(arr, &pos);
                if (pos < arr.len and arr[pos] == ':') pos += 1;
                tokenizer_mod.skip_ws(arr, &pos);

                if (std.mem.eql(u8, k, "type") and pos < arr.len and arr[pos] == '"') {
                    ptype = tokenizer_mod.parse_json_string(arr, &pos, &tb) orelse "text";
                } else if (std.mem.eql(u8, k, "text") and pos < arr.len and arr[pos] == '"') {
                    if (tokenizer_mod.parse_json_string(arr, &pos, sw.buf[sw.len..])) |ts| {
                        text_val = ts;
                        sw.len += ts.len;
                    }
                } else if (std.mem.eql(u8, k, "image_url")) {
                    if (pos < arr.len and arr[pos] == '"') {
                        if (tokenizer_mod.parse_json_string(arr, &pos, sw.buf[sw.len..])) |us| {
                            img_url = us;
                            sw.len += us.len;
                        }
                    } else if (pos < arr.len and arr[pos] == '{') {
                        pos += 1;
                        while (pos < arr.len) {
                            tokenizer_mod.skip_ws(arr, &pos);
                            if (pos >= arr.len or arr[pos] == '}') {
                                if (pos < arr.len) pos += 1;
                                break;
                            }
                            const uk = tokenizer_mod.parse_json_string(arr, &pos, &kb) orelse break;
                            tokenizer_mod.skip_ws(arr, &pos);
                            if (pos < arr.len and arr[pos] == ':') pos += 1;
                            tokenizer_mod.skip_ws(arr, &pos);
                            if (std.mem.eql(u8, uk, "url") and pos < arr.len and arr[pos] == '"') {
                                if (tokenizer_mod.parse_json_string(arr, &pos, sw.buf[sw.len..])) |us| {
                                    img_url = us;
                                    sw.len += us.len;
                                }
                            } else {
                                tokenizer_mod.skip_json_value(arr, &pos);
                            }
                            tokenizer_mod.skip_ws(arr, &pos);
                            if (pos < arr.len and arr[pos] == ',') pos += 1;
                        }
                    } else {
                        tokenizer_mod.skip_json_value(arr, &pos);
                    }
                } else if (std.mem.eql(u8, k, "image") and pos < arr.len and arr[pos] == '"') {
                    if (tokenizer_mod.parse_json_string(arr, &pos, sw.buf[sw.len..])) |us| {
                        img_url = us;
                        sw.len += us.len;
                    }
                } else {
                    tokenizer_mod.skip_json_value(arr, &pos);
                }
                tokenizer_mod.skip_ws(arr, &pos);
                if (pos < arr.len and arr[pos] == ',') pos += 1;
            }

            if (img_url.len > 0 or std.mem.eql(u8, ptype, "image_url") or std.mem.eql(u8, ptype, "image") or std.mem.eql(u8, ptype, "input_image")) {
                if (img_url.len > 0) {
                    if (vision.encode_image(img_url, 1280 * 1280)) |enc_img_const| {
                        var enc_img = enc_img_const;
                        defer enc_img.deinit();
                        mm.append_text(tok, sc, out_ids, rtok);
                        mm.append_text(tok, sc, out_ids, "<|content_image|>");
                        mm.append_image(out_ids, &enc_img);
                        mm.append_text(tok, sc, out_ids, "<|end_message|>");
                    }
                }
            } else {
                mm.append_text(tok, sc, out_ids, rtok);
                if ((std.mem.eql(u8, role, "tool") or std.mem.eql(u8, role, "assistant")) and mname.len > 0) {
                    mm.append_text(tok, sc, out_ids, mname);
                }
                mm.append_text(tok, sc, out_ids, "<|content_text|>");
                mm.append_text(tok, sc, out_ids, text_val);
                mm.append_text(tok, sc, out_ids, "<|end_message|>");
            }
        } else {
            tokenizer_mod.skip_json_value(arr, &pos);
        }
        tokenizer_mod.skip_ws(arr, &pos);
        if (pos < arr.len and arr[pos] == ',') pos += 1;
    }
}

const HttpRequest = struct {
    method: []const u8,
    path: []const u8,
    body: []const u8,
};

fn read_http_request(cfd: i32, buf: []u8) ?HttpRequest {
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

fn send_http(cfd: i32, status: []const u8, ctype: []const u8, body: []const u8) bool {
    var hbuf: [512]u8 = undefined;
    var w = sys.BufWriter.init(&hbuf);
    _ = w.put_fmt(
        "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n",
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

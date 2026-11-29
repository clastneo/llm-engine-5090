// Zero-Malloc-Per-Request OpenAI HTTP/1.1 + SSE Server for Qwen3.8-27B (Qwen3_5ForConditionalGeneration).
// Supports:
// - /health, /v1/models, /v1/chat/completions, /v1/completions (streaming SSE & non-streaming JSON)
// - Native Qwen3.8 ChatML template (<|im_start|>/<|im_end|>) + reasoning_effort (none/low/medium/high/xhigh)
// - Native <think>...</think> split into OpenAI `reasoning_content` vs `content`
// - Native Qwen3.8 XML <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call> -> OpenAI tool_calls
// - Reconstructs prior assistant.tool_calls in multi-turn conversations + flushes tool_call on EOS
// - Direct in-process dispatch hooks (Buffers, handle_chat_body, handle_completions_body) for router.zig

const std = @import("std");
const qe = @import("engine.zig");
const sys = @import("sys.zig");
const tokenizer_mod = @import("tokenizer.zig");
const vision_mod = @import("vision.zig");

const req_buf_bytes: usize = 32 * 1024 * 1024;
const render_buf_bytes: usize = 32 * 1024 * 1024;
const resp_buf_bytes: usize = 16 * 1024 * 1024;
const content_buf_bytes: usize = 8 * 1024 * 1024;
const reasoning_buf_bytes: usize = 8 * 1024 * 1024;
const scratch_str_bytes: usize = 16 * 1024 * 1024;
const sse_buf_bytes: usize = 65536;
const prompt_tokens_max: usize = 262_144;
const tool_calls_max: usize = 32;

var g_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);
var g_lfd: std.atomic.Value(i32) = std.atomic.Value(i32).init(-1);

fn handle_sig(_: i32) callconv(.c) void {
    g_stop.store(true, .release);
    const fd = g_lfd.swap(-1, .acq_rel);
    if (fd >= 0) _ = sys.close(fd);
}

pub const QwenServerConfig = struct {
    host: []const u8 = "0.0.0.0",
    port: u16 = 8000,
    model_name: []const u8 = "qwen3.8-27b",
    api_key: []const u8 = "",
    default_effort: []const u8 = "medium",
    default_temperature: f32 = 0.7,
    default_top_p: f32 = 0.95,
    default_top_k: i32 = 20,
    context_tokens_max: u32 = 262144,
    raw_thinking: bool = false,
};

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

const QwenStreamParser = struct {
    tok: *const tokenizer_mod.Tokenizer,
    raw_thinking: bool,
    in_thinking: bool,
    in_tool: bool = false,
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

    fn init(tok: *const tokenizer_mod.Tokenizer, raw_thinking: bool, start_in_thinking: bool, bufs: *Buffers, seed: u64) QwenStreamParser {
        return .{
            .tok = tok,
            .raw_thinking = raw_thinking,
            .in_thinking = start_in_thinking,
            .content_w = sys.BufWriter.init(bufs.content),
            .reasoning_w = sys.BufWriter.init(bufs.reasoning),
            .tool_raw_w = sys.BufWriter.init(bufs.tool_raw),
            .tool_store_w = sys.BufWriter.init(bufs.tool_store),
            .prng = seed,
        };
    }

    fn flush(self: *QwenStreamParser) void {
        if (self.in_tool and self.tool_raw_w.len > 0) {
            self.parse_qwen_tool_call();
            self.tool_raw_w.reset();
        }
        self.in_tool = false;
        self.pending_utf8_len = 0;
    }

    fn feed(self: *QwenStreamParser, token_id: i32) Delta {
        if (token_id == self.tok.id_im_end or token_id == self.tok.id_endoftext) {
            self.flush();
            return .{};
        }
        if (self.raw_thinking) {
            return self.push_utf8(self.tok.decode_token_bytes(token_id, false), false);
        }
        if (token_id == self.tok.id_think_open) {
            self.in_thinking = true;
            self.pending_utf8_len = 0;
            return .{};
        }
        if (token_id == self.tok.id_think_close) {
            self.in_thinking = false;
            self.pending_utf8_len = 0;
            return .{};
        }
        if (self.tok.id_tool_call_open >= 0 and token_id == self.tok.id_tool_call_open) {
            self.in_tool = true;
            self.tool_raw_w.reset();
            return .{};
        }
        if (self.tok.id_tool_call_close >= 0 and token_id == self.tok.id_tool_call_close) {
            if (self.in_tool and self.tool_raw_w.len > 0) {
                self.parse_qwen_tool_call();
                self.tool_raw_w.reset();
            }
            self.in_tool = false;
            return .{};
        }
        if (self.in_tool) {
            _ = self.tool_raw_w.put_slice(self.tok.decode_token_bytes(token_id, true));
            return .{};
        }
        const bytes = self.tok.decode_token_bytes(token_id, false);
        return self.push_utf8(bytes, self.in_thinking);
    }

    fn push_utf8(self: *QwenStreamParser, bytes: []const u8, is_reasoning: bool) Delta {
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

    /// Parses Qwen3.8 XML tool call:
    /// <function=NAME><parameter=K1>V1</parameter><parameter=K2>V2</parameter></function>
    /// or JSON fallback {"name": "...", "arguments": {...}}
    fn parse_qwen_tool_call(self: *QwenStreamParser) void {
        if (self.tool_count >= tool_calls_max) return;
        const raw = trim_ws(self.tool_raw_w.slice());
        if (raw.len == 0) return;

        var args_buf: [65536]u8 = undefined;
        var aw = sys.BufWriter.init(&args_buf);

        if (std.mem.indexOf(u8, raw, "<function=")) |fstart| {
            const nstart = fstart + "<function=".len;
            const nend = std.mem.indexOfScalarPos(u8, raw, nstart, '>') orelse return;
            const fname = trim_ws(raw[nstart..nend]);
            if (fname.len == 0) return;

            _ = aw.put_byte('{');
            var ppos: usize = nend + 1;
            var pcount: usize = 0;
            while (ppos < raw.len) {
                const ptag = std.mem.indexOfPos(u8, raw, ppos, "<parameter=") orelse break;
                const kstart = ptag + "<parameter=".len;
                const kend = std.mem.indexOfScalarPos(u8, raw, kstart, '>') orelse break;
                const pname = trim_ws(raw[kstart..kend]);
                const vstart = kend + 1;
                const vend = std.mem.indexOfPos(u8, raw, vstart, "</parameter>") orelse break;
                const pval = trim_newlines_once(raw[vstart..vend]);
                if (pcount > 0) _ = aw.put_byte(',');
                _ = aw.put_json_str(pname);
                _ = aw.put_byte(':');
                if (looks_like_json_literal(pval)) {
                    _ = aw.put_slice(pval);
                } else {
                    _ = aw.put_json_str(pval);
                }
                pcount += 1;
                ppos = vend + "</parameter>".len;
            }
            _ = aw.put_byte('}');
            self.record_tool(fname, aw.slice());
        } else if (raw[0] == '{') {
            var nb: [256]u8 = undefined;
            const fname = extract_string_field(raw, "name", &nb) orelse return;
            const args = extract_raw_field(raw, "arguments") orelse "{}";
            self.record_tool(fname, args);
        }
    }

    fn record_tool(self: *QwenStreamParser, name: []const u8, args: []const u8) void {
        if (self.tool_count >= tool_calls_max or name.len == 0) return;
        const noff = self.tool_store_w.len;
        if (!self.tool_store_w.put_slice(name)) return;
        const aoff = self.tool_store_w.len;
        if (!self.tool_store_w.put_slice(args)) return;
        var rec: ToolRec = .{
            .name_off = noff,
            .name_len = name.len,
            .args_off = aoff,
            .args_len = args.len,
        };
        fill_hex(&self.prng, &rec.id_hex);
        self.tool_calls[self.tool_count] = rec;
        self.tool_count += 1;
    }
};

pub fn run_qwen_openai_server(
    engine: *qe.Qwen38Engine,
    tokenizer: *const tokenizer_mod.Tokenizer,
    vision: ?*vision_mod.Qwen38Vision,
    cfg: QwenServerConfig,
) u8 {
    _ = sys.signal(sys.SIGPIPE, sys.SIG_IGN);
    sys.set_signal_handler(sys.SIGINT, handle_sig);
    sys.set_signal_handler(sys.SIGTERM, handle_sig);

    const lfd = sys.socket(sys.AF_INET, sys.SOCK_STREAM, 0);
    if (lfd < 0) return 1;
    var reuse: i32 = 1;
    _ = sys.setsockopt(lfd, sys.SOL_SOCKET, sys.SO_REUSEADDR, @ptrCast(&reuse), @sizeOf(i32));

    var addr: sys.SockaddrIn = .{
        .sin_family = sys.AF_INET,
        .sin_port = sys.htons(cfg.port),
        .sin_addr = 0,
    };
    if (!std.mem.eql(u8, cfg.host, "0.0.0.0")) {
        var hz: [128]u8 = undefined;
        @memcpy(hz[0..cfg.host.len], cfg.host);
        hz[cfg.host.len] = 0;
        if (sys.inet_pton(sys.AF_INET, @ptrCast(&hz), &addr.sin_addr) != 1) {
            _ = sys.close(lfd);
            return 1;
        }
    }
    if (sys.bind(lfd, &addr, @sizeOf(sys.SockaddrIn)) < 0) {
        sys.eprint("[qwen38-server] Failed to bind {s}:{d}\n", .{ cfg.host, cfg.port });
        _ = sys.close(lfd);
        return 1;
    }
    if (sys.listen(lfd, 128) < 0) {
        _ = sys.close(lfd);
        return 1;
    }
    g_lfd.store(lfd, .release);

    var bufs = Buffers.init();
    defer bufs.deinit();

    sys.print(
        "[qwen38-server] Listening on http://{s}:{d} (model='{s}', ctx={d}, kv={s}, temp={d:.2})\n",
        .{ cfg.host, cfg.port, cfg.model_name, cfg.context_tokens_max, engine.kv_format.name(), cfg.default_temperature },
    );

    const sock_timeout: sys.Timeval = .{ .tv_sec = 30, .tv_usec = 0 };
    while (!g_stop.load(.acquire)) {
        const cfd = sys.accept(lfd, null, null);
        if (cfd < 0) {
            if (g_stop.load(.acquire)) break;
            continue;
        }
        var nodelay: i32 = 1;
        _ = sys.setsockopt(cfd, sys.IPPROTO_TCP, sys.TCP_NODELAY, @ptrCast(&nodelay), @sizeOf(i32));
        _ = sys.setsockopt(cfd, sys.SOL_SOCKET, sys.SO_RCVTIMEO, @ptrCast(&sock_timeout), @sizeOf(sys.Timeval));
        _ = sys.setsockopt(cfd, sys.SOL_SOCKET, sys.SO_SNDTIMEO, @ptrCast(&sock_timeout), @sizeOf(sys.Timeval));
        handle_client(cfd, engine, tokenizer, vision, cfg, &bufs);
        _ = sys.close(cfd);
    }
    const rem_fd = g_lfd.swap(-1, .acq_rel);
    if (rem_fd >= 0) _ = sys.close(rem_fd);
    return 0;
}

fn handle_client(
    cfd: i32,
    engine: *qe.Qwen38Engine,
    tokenizer: *const tokenizer_mod.Tokenizer,
    vision: ?*vision_mod.Qwen38Vision,
    cfg: QwenServerConfig,
    bufs: *Buffers,
) void {
    const req_len = read_http_req(cfd, bufs.req) orelse return;
    const req = bufs.req[0..req_len];
    const hdr_end = std.mem.indexOf(u8, req, "\r\n\r\n") orelse return;
    const first_eol = std.mem.indexOf(u8, req[0..hdr_end], "\r\n") orelse hdr_end;
    const req_line = req[0..first_eol];
    const sp1 = std.mem.indexOfScalar(u8, req_line, ' ') orelse return;
    const sp2 = std.mem.indexOfScalarPos(u8, req_line, sp1 + 1, ' ') orelse req_line.len;
    const method = req_line[0..sp1];
    const full_path = req_line[sp1 + 1 .. sp2];
    const path = if (std.mem.indexOfScalar(u8, full_path, '?')) |q| full_path[0..q] else full_path;
    const body = req[hdr_end + 4 ..];

    if (std.mem.eql(u8, method, "OPTIONS")) {
        send_http(cfd, "204 No Content", "text/plain", "");
        return;
    }
    if (std.mem.eql(u8, path, "/health") or std.mem.eql(u8, path, "/")) {
        send_http(cfd, "200 OK", "application/json", "{\"status\":\"ok\",\"engine\":\"llm-engine-5090\"}");
        return;
    }
    if (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models")) {
        var w = sys.BufWriter.init(bufs.resp);
        _ = w.put_slice("{\"object\":\"list\",\"data\":[{\"id\":");
        _ = w.put_json_str(cfg.model_name);
        _ = w.put_fmt(",\"object\":\"model\",\"owned_by\":\"llm-engine-5090\",\"context_length\":{d}}}]}}", .{cfg.context_tokens_max});
        send_http(cfd, "200 OK", "application/json", w.slice());
        return;
    }
    if (std.mem.eql(u8, method, "POST") and (std.mem.eql(u8, path, "/v1/chat/completions") or std.mem.eql(u8, path, "/chat/completions"))) {
        handle_chat_body(cfd, body, engine, tokenizer, vision, cfg, bufs);
        return;
    }
    if (std.mem.eql(u8, method, "POST") and (std.mem.eql(u8, path, "/v1/completions") or std.mem.eql(u8, path, "/completions"))) {
        handle_completions_body(cfd, body, engine, tokenizer, cfg, bufs);
        return;
    }
    send_http(cfd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"Not found\"}}");
}

pub fn handle_chat_body(
    cfd: i32,
    body: []const u8,
    engine: *qe.Qwen38Engine,
    tokenizer: *const tokenizer_mod.Tokenizer,
    vision: ?*vision_mod.Qwen38Vision,
    cfg: QwenServerConfig,
    bufs: *Buffers,
) void {
    const messages_raw = extract_raw_field(body, "messages") orelse {
        send_http(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"Missing messages\"}}");
        return;
    };
    const tools_raw = extract_raw_field(body, "tools");
    const stream_req = extract_bool_field(body, "stream") orelse false;
    var max_tokens_req: u32 = @intCast(@max(1, @min(131072, extract_i64_field(body, "max_completion_tokens") orelse extract_i64_field(body, "max_tokens") orelse 32768)));
    const temp: f32 = extract_f32_field(body, "temperature") orelse cfg.default_temperature;
    const top_p: f32 = extract_f32_field(body, "top_p") orelse cfg.default_top_p;
    const top_k: i32 = @intCast(extract_i64_field(body, "top_k") orelse cfg.default_top_k);

    var eff_buf: [32]u8 = undefined;
    const effort = extract_string_field(body, "reasoning_effort", &eff_buf) orelse cfg.default_effort;
    var enable_thinking = !std.mem.eql(u8, effort, "none");
    if (extract_bool_field(body, "enable_thinking")) |et| enable_thinking = et;

    const is_mm = (vision != null) and has_multimodal_marker(messages_raw);
    var mm_prompt: ?vision_mod.MMPrompt = null;
    defer if (mm_prompt) |*mp| mp.deinit();

    var prompt_len: usize = 0;
    if (is_mm) {
        var mp = vision_mod.MMPrompt.init(prompt_tokens_max, 16384);
        render_qwen_chatml_mm(&mp, tokenizer, &bufs.tok_scratch, vision.?, messages_raw, tools_raw, effort, enable_thinking, bufs.render, bufs.scratch);
        prompt_len = mp.len;
        mm_prompt = mp;
    } else {
        var rw = sys.BufWriter.init(bufs.render);
        render_qwen_chatml(&rw, messages_raw, tools_raw, effort, enable_thinking, bufs.scratch);
        prompt_len = tokenizer.encode_into(rw.slice(), true, &bufs.tok_scratch, bufs.prompt_ids);
    }
    if (prompt_len == 0 or prompt_len >= cfg.context_tokens_max) {
        send_http(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"Prompt empty or exceeds context\"}}");
        return;
    }
    const avail: u32 = cfg.context_tokens_max - @as(u32, @intCast(prompt_len)) - 1;
    if (max_tokens_req > avail) max_tokens_req = avail;
    if (max_tokens_req == 0) max_tokens_req = 1;

    const seed = sys.monotonic_ns();
    const created: u64 = @intCast(@max(0, sys.epoch_seconds()));
    engine.sample_params = .{
        .temperature = temp,
        .top_p = top_p,
        .top_k = top_k,
        .seed = seed,
    };

    var id_hex: [12]u8 = undefined;
    var prng = seed;
    fill_hex(&prng, &id_hex);
    var parser = QwenStreamParser.init(tokenizer, cfg.raw_thinking, enable_thinking, bufs, prng);

    if (stream_req) {
        const sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        if (!sys.write_all(cfd, sse_hdr)) return;

        {
            var rw = sys.BufWriter.init(bufs.sse);
            _ = rw.put_slice("data: {\"id\":\"chatcmpl-");
            _ = rw.put_slice(&id_hex);
            _ = rw.put_fmt("\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
            _ = rw.put_json_str(cfg.model_name);
            _ = rw.put_slice(",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n");
            if (!sys.write_all(cfd, rw.slice())) return;
        }

        const StreamCtx = struct {
            cfd: i32,
            parser: *QwenStreamParser,
            sse_buf: []u8,
            id_hex: []const u8,
            created: u64,
            model_name: []const u8,
            fn on_tok(ptr: *anyopaque, tid: i32) bool {
                const self: *@This() = @ptrCast(@alignCast(ptr));
                const d = self.parser.feed(tid);
                if (d.reasoning.len > 0) {
                    if (!write_sse_delta(self.cfd, self.sse_buf, self.id_hex, self.created, self.model_name, d.reasoning, true)) return false;
                }
                if (d.content.len > 0) {
                    if (!write_sse_delta(self.cfd, self.sse_buf, self.id_hex, self.created, self.model_name, d.content, false)) return false;
                }
                return true;
            }
        };
        var sctx: StreamCtx = .{
            .cfd = cfd,
            .parser = &parser,
            .sse_buf = bufs.sse,
            .id_hex = &id_hex,
            .created = created,
            .model_name = cfg.model_name,
        };
        const res = if (mm_prompt) |*mp|
            engine.generate_mm(
                mp.tokens[0..mp.len],
                mp.pos3[0 .. mp.len * 3],
                mp.spans[0..mp.span_count],
                mp.vis_embeds,
                mp.mrope_delta(),
                max_tokens_req,
                tokenizer.id_im_end,
                tokenizer.id_endoftext,
                StreamCtx.on_tok,
                @ptrCast(&sctx),
                null,
            )
        else
            engine.generate(
                bufs.prompt_ids[0..prompt_len],
                max_tokens_req,
                tokenizer.id_im_end,
                tokenizer.id_endoftext,
                StreamCtx.on_tok,
                @ptrCast(&sctx),
                null,
            );
        parser.flush();

        if (parser.tool_count > 0) {
            if (!send_sse_tool_calls(cfd, bufs.sse, &id_hex, created, cfg.model_name, &parser)) return;
        }
        const reason = if (parser.tool_count > 0) "tool_calls" else if (res.tokens_generated >= max_tokens_req) "length" else "stop";
        var sw = sys.BufWriter.init(bufs.sse);
        _ = sw.put_slice("data: {\"id\":\"chatcmpl-");
        _ = sw.put_slice(&id_hex);
        _ = sw.put_fmt("\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
        _ = sw.put_json_str(cfg.model_name);
        _ = sw.put_fmt(",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n", .{
            reason, prompt_len, res.tokens_generated, prompt_len + res.tokens_generated, res.cached_tokens,
        });
        _ = sys.write_all(cfd, sw.slice());
        return;
    }

    const CollectCtx = struct {
        parser: *QwenStreamParser,
        fn on_tok(ptr: *anyopaque, tid: i32) bool {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            _ = self.parser.feed(tid);
            return true;
        }
    };
    var cctx: CollectCtx = .{ .parser = &parser };
    const res = if (mm_prompt) |*mp|
        engine.generate_mm(
            mp.tokens[0..mp.len],
            mp.pos3[0 .. mp.len * 3],
            mp.spans[0..mp.span_count],
            mp.vis_embeds,
            mp.mrope_delta(),
            max_tokens_req,
            tokenizer.id_im_end,
            tokenizer.id_endoftext,
            CollectCtx.on_tok,
            @ptrCast(&cctx),
            null,
        )
    else
        engine.generate(
            bufs.prompt_ids[0..prompt_len],
            max_tokens_req,
            tokenizer.id_im_end,
            tokenizer.id_endoftext,
            CollectCtx.on_tok,
            @ptrCast(&cctx),
            null,
        );
    parser.flush();

    const finish_reason = if (parser.tool_count > 0) "tool_calls" else if (res.tokens_generated >= max_tokens_req) "length" else "stop";
    var w = sys.BufWriter.init(bufs.resp);
    _ = w.put_slice("{\"id\":\"chatcmpl-");
    _ = w.put_slice(&id_hex);
    _ = w.put_fmt("\",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{created});
    _ = w.put_json_str(cfg.model_name);
    _ = w.put_slice(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    _ = w.put_json_str(parser.content_w.slice());
    if (parser.reasoning_w.len > 0) {
        _ = w.put_slice(",\"reasoning_content\":");
        _ = w.put_json_str(parser.reasoning_w.slice());
    }
    if (parser.tool_count > 0) {
        _ = w.put_slice(",\"tool_calls\":[");
        var ti: usize = 0;
        while (ti < parser.tool_count) : (ti += 1) {
            const tc = parser.tool_calls[ti];
            if (ti > 0) _ = w.put_byte(',');
            _ = w.put_fmt("{{\"id\":\"call_{s}\",\"type\":\"function\",\"function\":{{\"name\":", .{tc.id_hex});
            _ = w.put_json_str(parser.tool_store_w.buf[tc.name_off .. tc.name_off + tc.name_len]);
            _ = w.put_slice(",\"arguments\":");
            _ = w.put_json_str(parser.tool_store_w.buf[tc.args_off .. tc.args_off + tc.args_len]);
            _ = w.put_slice("}}");
        }
        _ = w.put_byte(']');
    }
    // Speculative-decode accounting. mtp_avg is tokens emitted per verify pass; spec_drafted/steps is
    // the average draft length actually used and accepted/drafted the exact-match takeover rate.
    // Together they split "tok/s" into (draft length) x (acceptance) x (pass time), which is what the
    // decode tuning decisions need - none of it is visible from tok/s alone.
    const mtp_avg: f64 = if (res.spec_steps > 0) @as(f64, @floatFromInt(res.spec_accepted + res.spec_steps)) / @as(f64, @floatFromInt(res.spec_steps)) else 1.0;
    _ = w.put_fmt("}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"decode_tps\":{d:.2},\"spec_steps\":{d},\"spec_drafted\":{d},\"spec_accepted\":{d},\"mtp_avg\":{d:.3}}}}}", .{
        finish_reason,
        prompt_len,
        res.tokens_generated,
        prompt_len + res.tokens_generated,
        res.cached_tokens,
        res.prefill_ms,
        res.decode_ms,
        if (res.decode_ms > 0.0) @as(f64, @floatFromInt(res.tokens_generated)) / (res.decode_ms / 1000.0) else 0.0,
        res.spec_steps,
        res.spec_drafted,
        res.spec_accepted,
        mtp_avg,
    });
    send_http(cfd, "200 OK", "application/json", w.slice());
}

pub fn handle_completions_body(
    cfd: i32,
    body: []const u8,
    engine: *qe.Qwen38Engine,
    tokenizer: *const tokenizer_mod.Tokenizer,
    cfg: QwenServerConfig,
    bufs: *Buffers,
) void {
    const prompt_str = extract_string_field(body, "prompt", bufs.render) orelse {
        send_http(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"Missing prompt\"}}");
        return;
    };
    const stream_req = extract_bool_field(body, "stream") orelse false;
    var max_tokens_req: u32 = @intCast(@max(1, @min(131072, extract_i64_field(body, "max_tokens") orelse 4096)));
    const temp: f32 = extract_f32_field(body, "temperature") orelse cfg.default_temperature;
    const top_p: f32 = extract_f32_field(body, "top_p") orelse cfg.default_top_p;
    const top_k: i32 = @intCast(extract_i64_field(body, "top_k") orelse cfg.default_top_k);

    const prompt_len = tokenizer.encode_into(prompt_str, true, &bufs.tok_scratch, bufs.prompt_ids);
    if (prompt_len == 0 or prompt_len >= cfg.context_tokens_max) {
        send_http(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"Prompt empty or exceeds context\"}}");
        return;
    }
    const avail: u32 = cfg.context_tokens_max - @as(u32, @intCast(prompt_len)) - 1;
    if (max_tokens_req > avail) max_tokens_req = avail;
    if (max_tokens_req == 0) max_tokens_req = 1;

    const seed = sys.monotonic_ns();
    const created: u64 = @intCast(@max(0, sys.epoch_seconds()));
    engine.sample_params = .{ .temperature = temp, .top_p = top_p, .top_k = top_k, .seed = seed };
    var id_hex: [12]u8 = undefined;
    var prng = seed;
    fill_hex(&prng, &id_hex);
    var parser = QwenStreamParser.init(tokenizer, true, false, bufs, prng);

    if (stream_req) {
        const sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        if (!sys.write_all(cfd, sse_hdr)) return;
        const SC = struct {
            cfd: i32,
            parser: *QwenStreamParser,
            sse_buf: []u8,
            id_hex: []const u8,
            created: u64,
            model_name: []const u8,
            fn on_tok(ptr: *anyopaque, tid: i32) bool {
                const self: *@This() = @ptrCast(@alignCast(ptr));
                const d = self.parser.feed(tid);
                if (d.content.len == 0) return true;
                var w = sys.BufWriter.init(self.sse_buf);
                _ = w.put_slice("data: {\"id\":\"cmpl-");
                _ = w.put_slice(self.id_hex);
                _ = w.put_fmt("\",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{self.created});
                _ = w.put_json_str(self.model_name);
                _ = w.put_slice(",\"choices\":[{\"index\":0,\"text\":");
                _ = w.put_json_str(d.content);
                _ = w.put_slice(",\"logprobs\":null,\"finish_reason\":null}]}\n\n");
                return sys.write_all(self.cfd, w.slice());
            }
        };
        var sctx: SC = .{ .cfd = cfd, .parser = &parser, .sse_buf = bufs.sse, .id_hex = &id_hex, .created = created, .model_name = cfg.model_name };
        const res = engine.generate(bufs.prompt_ids[0..prompt_len], max_tokens_req, tokenizer.id_im_end, tokenizer.id_endoftext, SC.on_tok, @ptrCast(&sctx), null);
        const reason = if (res.tokens_generated >= max_tokens_req) "length" else "stop";
        var w = sys.BufWriter.init(bufs.sse);
        _ = w.put_slice("data: {\"id\":\"cmpl-");
        _ = w.put_slice(&id_hex);
        _ = w.put_fmt("\",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created});
        _ = w.put_json_str(cfg.model_name);
        _ = w.put_fmt(",\"choices\":[{{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"{s}\"}}]}}\n\ndata: [DONE]\n\n", .{reason});
        _ = sys.write_all(cfd, w.slice());
    } else {
        const CC = struct {
            parser: *QwenStreamParser,
            fn on_tok(ptr: *anyopaque, tid: i32) bool {
                const self: *@This() = @ptrCast(@alignCast(ptr));
                _ = self.parser.feed(tid);
                return true;
            }
        };
        var cctx: CC = .{ .parser = &parser };
        const res = engine.generate(bufs.prompt_ids[0..prompt_len], max_tokens_req, tokenizer.id_im_end, tokenizer.id_endoftext, CC.on_tok, @ptrCast(&cctx), null);
        const reason = if (res.tokens_generated >= max_tokens_req) "length" else "stop";
        var w = sys.BufWriter.init(bufs.resp);
        _ = w.put_slice("{\"id\":\"cmpl-");
        _ = w.put_slice(&id_hex);
        _ = w.put_fmt("\",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created});
        _ = w.put_json_str(cfg.model_name);
        _ = w.put_slice(",\"choices\":[{\"index\":0,\"text\":");
        _ = w.put_json_str(parser.content_w.slice());
        _ = w.put_fmt(",\"logprobs\":null,\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}", .{
            reason, prompt_len, res.tokens_generated, prompt_len + res.tokens_generated,
        });
        send_http(cfd, "200 OK", "application/json", w.slice());
    }
}

fn send_sse_tool_calls(
    cfd: i32,
    sse_buf: []u8,
    id_hex: []const u8,
    created: u64,
    model_name: []const u8,
    parser: *const QwenStreamParser,
) bool {
    const arg_chunk_bytes: usize = 4096;
    var ti: usize = 0;
    while (ti < parser.tool_count) : (ti += 1) {
        const tc = parser.tool_calls[ti];
        const tname = parser.tool_store_w.buf[tc.name_off .. tc.name_off + tc.name_len];
        const targs = parser.tool_store_w.buf[tc.args_off .. tc.args_off + tc.args_len];

        var first_end: usize = @min(targs.len, arg_chunk_bytes);
        if (first_end < targs.len) {
            var back: usize = 0;
            while (back < 4 and first_end > 1 and (targs[first_end] & 0xC0) == 0x80) : (back += 1) first_end -= 1;
        }
        var sw = sys.BufWriter.init(sse_buf);
        _ = sw.put_slice("data: {\"id\":\"chatcmpl-");
        _ = sw.put_slice(id_hex);
        _ = sw.put_fmt("\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
        _ = sw.put_json_str(model_name);
        _ = sw.put_fmt(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_{s}\",\"type\":\"function\",\"function\":{{\"name\":", .{ ti, tc.id_hex });
        _ = sw.put_json_str(tname);
        _ = sw.put_slice(",\"arguments\":");
        _ = sw.put_json_str(targs[0..first_end]);
        _ = sw.put_slice("}}]},\"finish_reason\":null}]}\n\n");
        if (!sys.write_all(cfd, sw.slice())) return false;

        var off: usize = first_end;
        while (off < targs.len) {
            var end: usize = @min(targs.len, off + arg_chunk_bytes);
            if (end < targs.len) {
                var back: usize = 0;
                while (back < 4 and end > off + 1 and (targs[end] & 0xC0) == 0x80) : (back += 1) end -= 1;
            }
            sw.reset();
            _ = sw.put_slice("data: {\"id\":\"chatcmpl-");
            _ = sw.put_slice(id_hex);
            _ = sw.put_fmt("\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
            _ = sw.put_json_str(model_name);
            _ = sw.put_fmt(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"function\":{{\"arguments\":", .{ti});
            _ = sw.put_json_str(targs[off..end]);
            _ = sw.put_slice("}}]},\"finish_reason\":null}]}\n\n");
            if (!sys.write_all(cfd, sw.slice())) return false;
            off = end;
        }
    }
    return true;
}

pub fn render_qwen_single_user_prompt(writer: *sys.BufWriter, prompt_text: []const u8, effort: []const u8) void {
    const enable_thinking = !std.mem.eql(u8, effort, "none");
    if (enable_thinking and std.mem.eql(u8, effort, "low")) {
        _ = writer.put_slice("<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.<|im_end|>\n");
    } else if (enable_thinking and (std.mem.eql(u8, effort, "xhigh") or std.mem.eql(u8, effort, "max"))) {
        _ = writer.put_slice("<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>\n");
    }
    _ = writer.put_slice("<|im_start|>user\n");
    _ = writer.put_slice(prompt_text);
    _ = writer.put_slice("<|im_end|>\n<|im_start|>assistant\n");
    if (enable_thinking) {
        _ = writer.put_slice("<think>\n");
    } else {
        _ = writer.put_slice("<think>\n\n</think>\n\n");
    }
}

fn emit_qwen_tool_calls(w: *sys.BufWriter, tc_arr: []const u8, has_content: bool, scratch: []u8) void {
    if (tc_arr.len < 2 or tc_arr[0] != '[') return;
    const half = scratch.len / 2;
    const args_scratch = scratch[0..half];
    const val_scratch = scratch[half..];
    var tcp: usize = 1;
    var iter: u32 = 0;
    var first = true;
    while (tcp < tc_arr.len and iter < 64) : (iter += 1) {
        tokenizer_mod.skip_ws(tc_arr, &tcp);
        if (tcp >= tc_arr.len or tc_arr[tcp] == ']') break;
        const st = tcp;
        tokenizer_mod.skip_json_value(tc_arr, &tcp);
        const obj = tc_arr[st..tcp];
        const fn_obj = extract_raw_field(obj, "function") orelse obj;
        var nb: [256]u8 = undefined;
        if (extract_string_field(fn_obj, "name", &nb)) |fname| {
            if (first) {
                if (has_content) _ = w.put_slice("\n\n");
                first = false;
            } else {
                _ = w.put_byte('\n');
            }
            _ = w.put_slice("<tool_call>\n<function=");
            _ = w.put_slice(fname);
            _ = w.put_slice(">\n");
            if (extract_raw_field(fn_obj, "arguments")) |ar| {
                var args_json = trim_ws(ar);
                if (args_json.len > 0 and args_json[0] == '"') {
                    var ap: usize = 0;
                    args_json = trim_ws(tokenizer_mod.parse_json_string(args_json, &ap, args_scratch) orelse "{}");
                }
                if (args_json.len >= 2 and args_json[0] == '{') {
                    var p: usize = 1;
                    var kbuf: [256]u8 = undefined;
                    var piter: u32 = 0;
                    while (p < args_json.len and piter < 64) : (piter += 1) {
                        tokenizer_mod.skip_ws(args_json, &p);
                        if (p >= args_json.len or args_json[p] == '}') break;
                        const k = tokenizer_mod.parse_json_string(args_json, &p, &kbuf) orelse break;
                        tokenizer_mod.skip_ws(args_json, &p);
                        if (p >= args_json.len or args_json[p] != ':') break;
                        p += 1;
                        tokenizer_mod.skip_ws(args_json, &p);
                        const vs = p;
                        tokenizer_mod.skip_json_value(args_json, &p);
                        const vraw = trim_ws(args_json[vs..p]);
                        _ = w.put_slice("<parameter=");
                        _ = w.put_slice(k);
                        _ = w.put_slice(">\n");
                        if (vraw.len >= 2 and vraw[0] == '"') {
                            var vp: usize = 0;
                            const vstr = tokenizer_mod.parse_json_string(vraw, &vp, val_scratch) orelse vraw;
                            _ = w.put_slice(vstr);
                        } else {
                            _ = w.put_slice(vraw);
                        }
                        _ = w.put_slice("\n</parameter>\n");
                        tokenizer_mod.skip_ws(args_json, &p);
                        if (p < args_json.len and args_json[p] == ',') p += 1;
                    }
                }
            }
            _ = w.put_slice("</function>\n</tool_call>");
        }
        tokenizer_mod.skip_ws(tc_arr, &tcp);
        if (tcp < tc_arr.len and tc_arr[tcp] == ',') tcp += 1;
    }
}

fn emit_qwen_tools_block(w: *sys.BufWriter, tools_raw: []const u8) void {
    _ = w.put_slice("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    var tp: usize = 1;
    var titer: u32 = 0;
    while (tp < tools_raw.len and titer < 128) : (titer += 1) {
        tokenizer_mod.skip_ws(tools_raw, &tp);
        if (tp >= tools_raw.len or tools_raw[tp] == ']') break;
        const ts = tp;
        tokenizer_mod.skip_json_value(tools_raw, &tp);
        _ = w.put_byte('\n');
        _ = w.put_slice(tools_raw[ts..tp]);
        tokenizer_mod.skip_ws(tools_raw, &tp);
        if (tp < tools_raw.len and tools_raw[tp] == ',') tp += 1;
    }
    _ = w.put_slice("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
}

fn qwen_reasoning_instructions(effort: []const u8, enable_thinking: bool) []const u8 {
    if (enable_thinking and std.ascii.eqlIgnoreCase(effort, "low")) {
        return "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
    }
    if (enable_thinking and (std.ascii.eqlIgnoreCase(effort, "xhigh") or std.ascii.eqlIgnoreCase(effort, "high") or std.ascii.eqlIgnoreCase(effort, "max"))) {
        return "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
    }
    return "";
}

fn render_qwen_chatml(
    w: *sys.BufWriter,
    messages_json: []const u8,
    tools_raw: ?[]const u8,
    effort: []const u8,
    enable_thinking: bool,
    scratch: []u8,
) void {
    var pos: usize = 1;
    var has_sys = false;
    var sys_emitted = false;
    const has_tools = if (tools_raw) |tr| (tr.len > 2 and tr[0] == '[') else false;
    const reason_instr = qwen_reasoning_instructions(effort, enable_thinking);

    if (reason_instr.len > 0 or has_tools) {
        _ = w.put_slice("<|im_start|>system\n");
        sys_emitted = true;
        if (reason_instr.len > 0) {
            _ = w.put_slice(reason_instr);
            if (has_tools) _ = w.put_slice("\n\n");
        }
        if (has_tools) {
            emit_qwen_tools_block(w, tools_raw.?);
        }
    }

    var in_tool_user_block = false;
    var iter: u32 = 0;
    while (pos < messages_json.len and iter < 512) : (iter += 1) {
        tokenizer_mod.skip_ws(messages_json, &pos);
        if (pos >= messages_json.len or messages_json[pos] == ']') break;
        const mstart = pos;
        tokenizer_mod.skip_json_value(messages_json, &pos);
        const mobj = messages_json[mstart..pos];

        var rbuf: [32]u8 = undefined;
        const role = extract_string_field(mobj, "role", &rbuf) orelse "user";
        const is_asst = std.mem.eql(u8, role, "assistant");

        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            if (in_tool_user_block) {
                _ = w.put_slice("<|im_end|>\n");
                in_tool_user_block = false;
            }
            const content = trim_ws(extract_content_text(mobj, scratch));
            has_sys = true;
            if (!sys_emitted) {
                _ = w.put_slice("<|im_start|>system\n");
                sys_emitted = true;
                _ = w.put_slice(content);
            } else if (content.len > 0) {
                _ = w.put_slice("\n\n");
                _ = w.put_slice(content);
            }
            _ = w.put_slice("<|im_end|>\n");
        } else {
            if (sys_emitted and !has_sys) {
                _ = w.put_slice("<|im_end|>\n");
                has_sys = true;
            }
            if (std.mem.eql(u8, role, "tool")) {
                const content = trim_ws(extract_content_text(mobj, scratch));
                if (!in_tool_user_block) {
                    _ = w.put_slice("<|im_start|>user");
                    in_tool_user_block = true;
                }
                _ = w.put_slice("\n<tool_response>\n");
                _ = w.put_slice(content);
                _ = w.put_slice("\n</tool_response>");
            } else {
                if (in_tool_user_block) {
                    _ = w.put_slice("<|im_end|>\n");
                    in_tool_user_block = false;
                }
                _ = w.put_slice("<|im_start|>");
                _ = w.put_slice(role);
                _ = w.put_byte('\n');
                if (is_asst) {
                    const rsn = extract_string_field(mobj, "reasoning_content", scratch) orelse
                        extract_string_field(mobj, "reasoning", scratch) orelse "";
                    const rsn_t = trim_ws(rsn);
                    _ = w.put_slice("<think>\n");
                    _ = w.put_slice(rsn_t);
                    _ = w.put_slice("\n</think>\n\n");
                }
                const content = trim_ws(extract_content_text(mobj, scratch));
                _ = w.put_slice(content);
                if (is_asst) {
                    if (extract_raw_field(mobj, "tool_calls")) |tc_arr| {
                        emit_qwen_tool_calls(w, tc_arr, content.len > 0, scratch);
                    }
                }
                _ = w.put_slice("<|im_end|>\n");
            }
        }
        tokenizer_mod.skip_ws(messages_json, &pos);
        if (pos < messages_json.len and messages_json[pos] == ',') pos += 1;
    }
    if (sys_emitted and !has_sys) _ = w.put_slice("<|im_end|>\n");
    if (in_tool_user_block) _ = w.put_slice("<|im_end|>\n");
    _ = w.put_slice("<|im_start|>assistant\n");
    if (enable_thinking) {
        _ = w.put_slice("<think>\n");
    } else {
        _ = w.put_slice("<think>\n\n</think>\n\n");
    }
}

fn has_multimodal_marker(messages_json: []const u8) bool {
    return std.mem.indexOf(u8, messages_json, "\"image_url\"") != null or
        std.mem.indexOf(u8, messages_json, "\"video_url\"") != null or
        std.mem.indexOf(u8, messages_json, "\"type\":\"image\"") != null or
        std.mem.indexOf(u8, messages_json, "\"type\": \"image\"") != null or
        std.mem.indexOf(u8, messages_json, "\"type\":\"video\"") != null or
        std.mem.indexOf(u8, messages_json, "\"type\": \"video\"") != null;
}

fn render_qwen_chatml_mm(
    mp: *vision_mod.MMPrompt,
    tok: *const tokenizer_mod.Tokenizer,
    tok_scratch: *tokenizer_mod.TokenizerScratch,
    vision: *vision_mod.Qwen38Vision,
    messages_json: []const u8,
    tools_raw: ?[]const u8,
    effort: []const u8,
    enable_thinking: bool,
    render_buf: []u8,
    scratch: []u8,
) void {
    var pos: usize = 1;
    var has_sys = false;
    var sys_emitted = false;
    const has_tools = if (tools_raw) |tr| (tr.len > 2 and tr[0] == '[') else false;
    const reason_instr = qwen_reasoning_instructions(effort, enable_thinking);

    if (reason_instr.len > 0 or has_tools) {
        var sw = sys.BufWriter.init(render_buf);
        _ = sw.put_slice("<|im_start|>system\n");
        if (reason_instr.len > 0) {
            _ = sw.put_slice(reason_instr);
            if (has_tools) _ = sw.put_slice("\n\n");
        }
        if (has_tools) {
            emit_qwen_tools_block(&sw, tools_raw.?);
        }
        mp.push_text(tok, tok_scratch, sw.slice());
        sys_emitted = true;
    }

    var in_tool_user_block = false;
    var iter: u32 = 0;
    while (pos < messages_json.len and iter < 512) : (iter += 1) {
        tokenizer_mod.skip_ws(messages_json, &pos);
        if (pos >= messages_json.len or messages_json[pos] == ']') break;
        const mstart = pos;
        tokenizer_mod.skip_json_value(messages_json, &pos);
        const mobj = messages_json[mstart..pos];

        var rbuf: [32]u8 = undefined;
        const role = extract_string_field(mobj, "role", &rbuf) orelse "user";
        const is_asst = std.mem.eql(u8, role, "assistant");
        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            if (in_tool_user_block) {
                mp.push_text(tok, tok_scratch, "<|im_end|>\n");
                in_tool_user_block = false;
            }
            const content = trim_ws(extract_content_text(mobj, scratch));
            has_sys = true;
            if (!sys_emitted) {
                mp.push_text(tok, tok_scratch, "<|im_start|>system\n");
                sys_emitted = true;
                mp.push_text(tok, tok_scratch, content);
            } else if (content.len > 0) {
                mp.push_text(tok, tok_scratch, "\n\n");
                mp.push_text(tok, tok_scratch, content);
            }
            mp.push_text(tok, tok_scratch, "<|im_end|>\n");
        } else {
            if (sys_emitted and !has_sys) {
                mp.push_text(tok, tok_scratch, "<|im_end|>\n");
                has_sys = true;
            }
            if (std.mem.eql(u8, role, "tool")) {
                if (!in_tool_user_block) {
                    mp.push_text(tok, tok_scratch, "<|im_start|>user");
                    in_tool_user_block = true;
                }
                mp.push_text(tok, tok_scratch, "\n<tool_response>\n");
                mp.push_text(tok, tok_scratch, trim_ws(extract_content_text(mobj, scratch)));
                mp.push_text(tok, tok_scratch, "\n</tool_response>");
            } else {
                if (in_tool_user_block) {
                    mp.push_text(tok, tok_scratch, "<|im_end|>\n");
                    in_tool_user_block = false;
                }
                mp.push_text(tok, tok_scratch, "<|im_start|>");
                mp.push_text(tok, tok_scratch, role);
                mp.push_text(tok, tok_scratch, "\n");
                if (is_asst) {
                    const rsn = extract_string_field(mobj, "reasoning_content", scratch) orelse
                        extract_string_field(mobj, "reasoning", scratch) orelse "";
                    const rsn_t = trim_ws(rsn);
                    mp.push_text(tok, tok_scratch, "<think>\n");
                    mp.push_text(tok, tok_scratch, rsn_t);
                    mp.push_text(tok, tok_scratch, "\n</think>\n\n");
                }
                const prev_len = mp.len;
                emit_content_mm(mp, tok, tok_scratch, vision, mobj, scratch);
                if (is_asst) {
                    if (extract_raw_field(mobj, "tool_calls")) |tc_arr| {
                        var tw = sys.BufWriter.init(render_buf);
                        emit_qwen_tool_calls(&tw, tc_arr, mp.len > prev_len, scratch);
                        if (tw.len > 0) mp.push_text(tok, tok_scratch, tw.slice());
                    }
                }
                mp.push_text(tok, tok_scratch, "<|im_end|>\n");
            }
        }
        tokenizer_mod.skip_ws(messages_json, &pos);
        if (pos < messages_json.len and messages_json[pos] == ',') pos += 1;
    }
    if (sys_emitted and !has_sys) mp.push_text(tok, tok_scratch, "<|im_end|>\n");
    if (in_tool_user_block) mp.push_text(tok, tok_scratch, "<|im_end|>\n");
    mp.push_text(tok, tok_scratch, "<|im_start|>assistant\n");
    if (enable_thinking) {
        mp.push_text(tok, tok_scratch, "<think>\n");
    } else {
        mp.push_text(tok, tok_scratch, "<think>\n\n</think>\n\n");
    }
}

fn emit_content_mm(
    mp: *vision_mod.MMPrompt,
    tok: *const tokenizer_mod.Tokenizer,
    tok_scratch: *tokenizer_mod.TokenizerScratch,
    vision: *vision_mod.Qwen38Vision,
    mobj: []const u8,
    scratch: []u8,
) void {
    const raw = extract_raw_field(mobj, "content") orelse return;
    if (raw.len == 0) return;
    if (raw[0] == '"') {
        var p: usize = 0;
        const s = tokenizer_mod.parse_json_string(raw, &p, scratch) orelse return;
        mp.push_text(tok, tok_scratch, s);
        return;
    }
    if (raw[0] != '[') return;

    var p: usize = 1;
    var tbuf: [32]u8 = undefined;
    while (p < raw.len) {
        tokenizer_mod.skip_ws(raw, &p);
        if (p >= raw.len or raw[p] == ']') break;
        const s = p;
        tokenizer_mod.skip_json_value(raw, &p);
        const item = raw[s..p];

        const itype = extract_string_field(item, "type", &tbuf) orelse "";
        if (std.mem.eql(u8, itype, "image_url") or std.mem.eql(u8, itype, "image")) {
            if (extract_media_url(item, "image_url", "image", scratch)) |url| {
                if (vision.encode_image(url, 768 * 768)) |enc| {
                    var med = enc;
                    defer med.deinit();
                    mp.push_media(tok, tok_scratch, &med);
                }
            }
        } else if (std.mem.eql(u8, itype, "video_url") or std.mem.eql(u8, itype, "video")) {
            const fps: f32 = extract_f32_field(item, "fps") orelse 1.0;
            const max_f: u32 = @intCast(@max(2, @min(128, extract_i64_field(item, "max_frames") orelse 32)));
            if (extract_media_url(item, "video_url", "video", scratch)) |url| {
                if (vision.encode_video(url, fps, max_f, 384 * 384)) |enc| {
                    var med = enc;
                    defer med.deinit();
                    mp.push_media(tok, tok_scratch, &med);
                }
            }
        } else if (extract_string_field(item, "text", scratch)) |ts| {
            mp.push_text(tok, tok_scratch, ts);
        }

        tokenizer_mod.skip_ws(raw, &p);
        if (p < raw.len and raw[p] == ',') p += 1;
    }
}

fn extract_media_url(item: []const u8, k1: []const u8, k2: []const u8, scratch: []u8) ?[]const u8 {
    if (extract_raw_field(item, k1)) |v| {
        if (v.len > 0 and v[0] == '{') {
            return extract_string_field(v, "url", scratch);
        } else if (v.len > 0 and v[0] == '"') {
            var p: usize = 0;
            return tokenizer_mod.parse_json_string(v, &p, scratch);
        }
    }
    if (extract_string_field(item, k2, scratch)) |s| return s;
    return extract_string_field(item, "url", scratch);
}

fn extract_content_text(mobj: []const u8, scratch: []u8) []const u8 {
    const raw = extract_raw_field(mobj, "content") orelse return "";
    if (raw.len == 0) return "";
    if (raw[0] == '"') {
        var p: usize = 0;
        return tokenizer_mod.parse_json_string(raw, &p, scratch) orelse "";
    }
    if (raw[0] == '[') {
        var w = sys.BufWriter.init(scratch);
        var p: usize = 1;
        var tmp: [65536]u8 = undefined;
        while (p < raw.len) {
            tokenizer_mod.skip_ws(raw, &p);
            if (p >= raw.len or raw[p] == ']') break;
            const s = p;
            tokenizer_mod.skip_json_value(raw, &p);
            const item = raw[s..p];
            if (extract_string_field(item, "text", &tmp)) |ts| {
                _ = w.put_slice(ts);
            }
            tokenizer_mod.skip_ws(raw, &p);
            if (p < raw.len and raw[p] == ',') p += 1;
        }
        return w.slice();
    }
    return "";
}

fn write_sse_delta(cfd: i32, buf: []u8, id_hex: []const u8, created: u64, model_name: []const u8, text: []const u8, is_reasoning: bool) bool {
    var w = sys.BufWriter.init(buf);
    _ = w.put_slice("data: {\"id\":\"chatcmpl-");
    _ = w.put_slice(id_hex);
    _ = w.put_fmt("\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
    _ = w.put_json_str(model_name);
    _ = w.put_slice(",\"choices\":[{\"index\":0,\"delta\":{");
    _ = w.put_slice(if (is_reasoning) "\"reasoning_content\":" else "\"content\":");
    _ = w.put_json_str(text);
    _ = w.put_slice("},\"finish_reason\":null}]}\n\n");
    return sys.write_all(cfd, w.slice());
}

fn send_http(cfd: i32, status: []const u8, ctype: []const u8, body: []const u8) void {
    var hdr: [512]u8 = undefined;
    const h = std.fmt.bufPrint(&hdr, "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n", .{ status, ctype, body.len }) catch return;
    _ = sys.write_all(cfd, h);
    if (body.len > 0) _ = sys.write_all(cfd, body);
}

fn read_http_req(cfd: i32, buf: []u8) ?usize {
    var total: usize = 0;
    var expected: usize = 0;
    var have_hdr = false;
    while (total < buf.len) {
        const n = sys.read(cfd, buf[total..].ptr, buf.len - total);
        if (n <= 0) break;
        total += @intCast(n);
        if (!have_hdr) {
            if (std.mem.indexOf(u8, buf[0..total], "\r\n\r\n")) |hend| {
                have_hdr = true;
                const cl = parse_content_length(buf[0..hend]);
                expected = hend + 4 + cl;
            }
        }
        if (have_hdr and total >= expected) return expected;
    }
    return if (have_hdr) total else null;
}

fn parse_content_length(hdr: []const u8) usize {
    var pos: usize = 0;
    while (pos < hdr.len) {
        const eol = std.mem.indexOfPos(u8, hdr, pos, "\r\n") orelse hdr.len;
        const line = hdr[pos..eol];
        if (line.len > 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            return std.fmt.parseInt(usize, trim_ws(line[15..]), 10) catch 0;
        }
        pos = if (eol + 2 <= hdr.len) eol + 2 else hdr.len;
    }
    return 0;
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

fn extract_bool_field(json: []const u8, target: []const u8) ?bool {
    const raw = trim_ws(extract_raw_field(json, target) orelse return null);
    if (std.mem.eql(u8, raw, "true")) return true;
    if (std.mem.eql(u8, raw, "false")) return false;
    return null;
}

fn extract_i64_field(json: []const u8, target: []const u8) ?i64 {
    const raw = trim_ws(extract_raw_field(json, target) orelse return null);
    return std.fmt.parseInt(i64, raw, 10) catch null;
}

fn extract_f32_field(json: []const u8, target: []const u8) ?f32 {
    const raw = trim_ws(extract_raw_field(json, target) orelse return null);
    return std.fmt.parseFloat(f32, raw) catch null;
}

fn trim_ws(s: []const u8) []const u8 {
    var a: usize = 0;
    var b: usize = s.len;
    while (a < b and (s[a] == ' ' or s[a] == '\t' or s[a] == '\r' or s[a] == '\n')) a += 1;
    while (b > a and (s[b - 1] == ' ' or s[b - 1] == '\t' or s[b - 1] == '\r' or s[b - 1] == '\n')) b -= 1;
    return s[a..b];
}

fn trim_newlines_once(s: []const u8) []const u8 {
    var out = s;
    if (out.len > 0 and out[0] == '\n') out = out[1..];
    if (out.len > 0 and out[out.len - 1] == '\n') out = out[0 .. out.len - 1];
    return out;
}

fn looks_like_json_literal(s: []const u8) bool {
    if (s.len == 0) return false;
    if (s[0] == '{' or s[0] == '[') return true;
    if (std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "null")) return true;
    return false;
}

fn valid_utf8_prefix(s: []const u8) usize {
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        const need: usize = if (c < 0x80) 1 else if ((c & 0xE0) == 0xC0) 2 else if ((c & 0xF0) == 0xE0) 3 else if ((c & 0xF8) == 0xF0) 4 else 1;
        if (i + need > s.len) break;
        i += need;
    }
    return i;
}

fn fill_hex(state: *u64, out: *[12]u8) void {
    const hex = "0123456789abcdef";
    var s = state.*;
    for (out) |*c| {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        c.* = hex[@intCast((s *% 2685821657736338717) >> 60)];
    }
    state.* = s;
}

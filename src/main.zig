// llm-engine-5090 -- Standalone Blackwell sm_120a CUDA + Zig Inference Engine
// Supports both Qwen3.8-27B (Qwen3_5ForConditionalGeneration) and Inkling-2-Mini (Inkling2LoopForConditionalGeneration),
// plus a built-in single-endpoint multi-model internal OpenAI router (`llm-engine-5090 router`).

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const engine_mod = @import("engine.zig");
const inkling2_engine_mod = @import("inkling2_engine.zig");
const inkling2_server_mod = @import("inkling2_server.zig");
const inkling2_vision_mod = @import("inkling2_vision.zig");
const inkling2_weights_mod = @import("inkling2_weights.zig");
const raon1_engine_mod = @import("raon1_engine.zig");
const raon1_server_mod = @import("raon1_server.zig");
const raon1_weights_mod = @import("raon1_weights.zig");
const router_mod = @import("router.zig");
const server_mod = @import("server.zig");
const sys = @import("sys.zig");
const tokenizer_mod = @import("tokenizer.zig");
const vision_mod = @import("vision.zig");
const weights_mod = @import("weights.zig");

const bench_runs_max: usize = 64;
const cli_tokens_max: usize = 524_288;

fn is_inkling2_model(model_dir: []const u8) bool {
    var pbuf: [1024]u8 = undefined;
    const pz = sys.join_path_z(&pbuf, model_dir, "/config.json");
    const fd = sys.open(pz, sys.O_RDONLY);
    if (fd < 0) return false;
    defer _ = sys.close(fd);
    var buf: [8192]u8 = undefined;
    const n = sys.read(fd, &buf, buf.len);
    if (n <= 0) return false;
    const slice = buf[0..@intCast(n)];
    return std.mem.indexOf(u8, slice, "\"inkling2_loop\"") != null;
}

fn is_raon1_model(model_dir: []const u8) bool {
    var pbuf: [1024]u8 = undefined;
    const pz = sys.join_path_z(&pbuf, model_dir, "/config.json");
    const fd = sys.open(pz, sys.O_RDONLY);
    if (fd < 0) return false;
    defer _ = sys.close(fd);
    var buf: [8192]u8 = undefined;
    const n = sys.read(fd, &buf, buf.len);
    if (n <= 0) return false;
    const slice = buf[0..@intCast(n)];
    return std.mem.indexOf(u8, slice, "\"raon1_mini\"") != null;
}

pub fn main(init: std.process.Init.Minimal) u8 {
    const argv = init.args.vector;
    if (argv.len < 2) {
        print_usage();
        return 1;
    }

    const command = std.mem.span(argv[1]);
    if (std.mem.eql(u8, command, "--help") or std.mem.eql(u8, command, "-h") or std.mem.eql(u8, command, "help")) {
        print_usage();
        return 0;
    }

    // Use yielding CUDA device sync instead of 100% CPU busy-spin!
    _ = cuda.le5090_cuda_set_device_yield();

    // Built-in single-endpoint multi-model OpenAI router
    if (std.mem.eql(u8, command, "router")) {
        var rcfg: router_mod.RouterConfig = .{};
        var ai: usize = 2;
        while (ai < argv.len) : (ai += 1) {
            const arg = std.mem.span(argv[ai]);
            if (std.mem.eql(u8, arg, "--host") and ai + 1 < argv.len) {
                ai += 1;
                rcfg.host = std.mem.span(argv[ai]);
            } else if (std.mem.eql(u8, arg, "--port") and ai + 1 < argv.len) {
                ai += 1;
                rcfg.port = std.fmt.parseInt(u16, std.mem.span(argv[ai]), 10) catch 18080;
            } else if (std.mem.eql(u8, arg, "--api-key") and ai + 1 < argv.len) {
                ai += 1;
                rcfg.api_key = std.mem.span(argv[ai]);
            } else if (std.mem.eql(u8, arg, "--idle-unload") and ai + 1 < argv.len) {
                ai += 1;
                rcfg.idle_unload_sec = std.fmt.parseInt(u32, std.mem.span(argv[ai]), 10) catch 600;
            } else if (std.mem.eql(u8, arg, "--preload") and ai + 1 < argv.len) {
                ai += 1;
                rcfg.preload_id = std.mem.span(argv[ai]);
            } else if (std.mem.eql(u8, arg, "--co-resident")) {
                rcfg.co_resident = true;
            } else if (std.mem.eql(u8, arg, "--route") and ai + 1 < argv.len) {
                ai += 1;
                if (rcfg.route_count < router_mod.max_routes) {
                    if (router_mod.parse_route_spec(std.mem.span(argv[ai]))) |entry| {
                        rcfg.routes[rcfg.route_count] = entry;
                        rcfg.route_count += 1;
                    } else {
                        sys.eprint("[router] Invalid --route spec: {s}\n", .{std.mem.span(argv[ai])});
                        return 1;
                    }
                }
            }
        }
        return router_mod.run_router_server(rcfg);
    }

    if (argv.len < 3) {
        print_usage();
        return 1;
    }

    const model_directory = std.mem.span(argv[2]);

    var tokens_csv: []const u8 = "1,2,3";
    var tokens_file: []const u8 = "";
    var prompt_text: []const u8 = "";
    var prompt_file: []const u8 = "";
    var kv_str: []const u8 = "auto";
    var swa_kv_str: []const u8 = "auto";
    var mode_str: []const u8 = "auto";
    var host: []const u8 = "0.0.0.0";
    var model_name: []const u8 = "qwen3.8-27b";
    var model_name_explicit: bool = false;
    var ablation_path: []const u8 = "";
    var out_path: []const u8 = "";
    var ref_path: []const u8 = "";
    var effort: []const u8 = "medium";
    var api_key: []const u8 = "";
    var image_path: []const u8 = "";
    var video_path: []const u8 = "";
    var video_fps: f32 = 1.0;
    var video_max_frames: u32 = 32;

    var port: u16 = 8000;
    var temperature: f32 = if (std.mem.eql(u8, command, "serve")) 0.7 else 0.0;
    var top_p: f32 = 0.95;
    var top_k: i32 = 20;
    var seed: u64 = 0;
    var max_tokens: u32 = 256;
    var runs: u32 = 5;
    var ctx: u32 = if (std.mem.eql(u8, command, "serve")) 262144 else 8192;
    var use_graphs: bool = true;
    var use_mtp: bool = true;
    var mtp_k: u32 = 4;
    var mtp_k_explicit: bool = false;
    var spec_threshold: f32 = 0.45;
    var embed_on_host: bool = false;
    var offload_layers: u32 = 0;
    var raw_prompt: bool = false;
    var raw_thinking: bool = false;
    var has_tokens_arg: bool = false;

    var arg_i: usize = 3;
    while (arg_i < argv.len) : (arg_i += 1) {
        const arg = std.mem.span(argv[arg_i]);
        if (std.mem.eql(u8, arg, "--tokens") and arg_i + 1 < argv.len) {
            arg_i += 1;
            tokens_csv = std.mem.span(argv[arg_i]);
            has_tokens_arg = true;
        } else if (std.mem.eql(u8, arg, "--tokens-file") and arg_i + 1 < argv.len) {
            arg_i += 1;
            tokens_file = std.mem.span(argv[arg_i]);
            has_tokens_arg = true;
        } else if (std.mem.eql(u8, arg, "--prompt") and arg_i + 1 < argv.len) {
            arg_i += 1;
            prompt_text = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--prompt-file") and arg_i + 1 < argv.len) {
            arg_i += 1;
            prompt_file = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--kv") and arg_i + 1 < argv.len) {
            arg_i += 1;
            kv_str = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--swa-kv") and arg_i + 1 < argv.len) {
            arg_i += 1;
            swa_kv_str = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--mode") and arg_i + 1 < argv.len) {
            arg_i += 1;
            mode_str = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--host") and arg_i + 1 < argv.len) {
            arg_i += 1;
            host = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--port") and arg_i + 1 < argv.len) {
            arg_i += 1;
            port = std.fmt.parseInt(u16, std.mem.span(argv[arg_i]), 10) catch 8000;
        } else if (std.mem.eql(u8, arg, "--model-name") and arg_i + 1 < argv.len) {
            arg_i += 1;
            model_name = std.mem.span(argv[arg_i]);
            model_name_explicit = true;
        } else if (std.mem.eql(u8, arg, "--ablation") and arg_i + 1 < argv.len) {
            arg_i += 1;
            ablation_path = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--out") and arg_i + 1 < argv.len) {
            arg_i += 1;
            out_path = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--ref") and arg_i + 1 < argv.len) {
            arg_i += 1;
            ref_path = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--effort") and arg_i + 1 < argv.len) {
            arg_i += 1;
            effort = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--api-key") and arg_i + 1 < argv.len) {
            arg_i += 1;
            api_key = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--temp") and arg_i + 1 < argv.len) {
            arg_i += 1;
            temperature = std.fmt.parseFloat(f32, std.mem.span(argv[arg_i])) catch 0.0;
        } else if (std.mem.eql(u8, arg, "--top-p") and arg_i + 1 < argv.len) {
            arg_i += 1;
            top_p = std.fmt.parseFloat(f32, std.mem.span(argv[arg_i])) catch 0.95;
        } else if (std.mem.eql(u8, arg, "--top-k") and arg_i + 1 < argv.len) {
            arg_i += 1;
            top_k = std.fmt.parseInt(i32, std.mem.span(argv[arg_i]), 10) catch 20;
        } else if (std.mem.eql(u8, arg, "--seed") and arg_i + 1 < argv.len) {
            arg_i += 1;
            seed = std.fmt.parseInt(u64, std.mem.span(argv[arg_i]), 10) catch 0;
        } else if (std.mem.eql(u8, arg, "--max-tokens") and arg_i + 1 < argv.len) {
            arg_i += 1;
            max_tokens = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 256;
        } else if (std.mem.eql(u8, arg, "--runs") and arg_i + 1 < argv.len) {
            arg_i += 1;
            runs = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 5;
        } else if (std.mem.eql(u8, arg, "--ctx") and arg_i + 1 < argv.len) {
            arg_i += 1;
            ctx = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 8192;
        } else if (std.mem.eql(u8, arg, "--embed-host")) {
            embed_on_host = true;
        } else if (std.mem.eql(u8, arg, "--offload-layers") and arg_i + 1 < argv.len) {
            arg_i += 1;
            offload_layers = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 0;
        } else if (std.mem.eql(u8, arg, "--no-graph")) {
            use_graphs = false;
        } else if (std.mem.eql(u8, arg, "--no-mtp")) {
            use_mtp = false;
        } else if (std.mem.eql(u8, arg, "--mtp-k") and arg_i + 1 < argv.len) {
            arg_i += 1;
            mtp_k = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 4;
            mtp_k_explicit = true;
        } else if (std.mem.eql(u8, arg, "--spec-threshold") and arg_i + 1 < argv.len) {
            arg_i += 1;
            spec_threshold = std.fmt.parseFloat(f32, std.mem.span(argv[arg_i])) catch 0.45;
        } else if (std.mem.eql(u8, arg, "--image") and arg_i + 1 < argv.len) {
            arg_i += 1;
            image_path = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--video") and arg_i + 1 < argv.len) {
            arg_i += 1;
            video_path = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--fps") and arg_i + 1 < argv.len) {
            arg_i += 1;
            video_fps = std.fmt.parseFloat(f32, std.mem.span(argv[arg_i])) catch 1.0;
        } else if (std.mem.eql(u8, arg, "--max-frames") and arg_i + 1 < argv.len) {
            arg_i += 1;
            video_max_frames = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 32;
        } else if (std.mem.eql(u8, arg, "--raw")) {
            raw_prompt = true;
        } else if (std.mem.eql(u8, arg, "--raw-thinking")) {
            raw_thinking = true;
        }
    }

    const prompt_file_buf: ?[]u8 = if (prompt_file.len > 0) sys.alloc_zeroed(u8, 32 * 1024 * 1024) else null;
    defer if (prompt_file_buf) |b| sys.free_slice(u8, b);
    if (prompt_file_buf) |b| {
        prompt_text = read_file_into(prompt_file, b) orelse {
            sys.eprint("Failed to read --prompt-file '{s}'\n", .{prompt_file});
            return 1;
        };
    }

    const is_inkling2 = is_inkling2_model(model_directory);
    const is_raon1 = !is_inkling2 and is_raon1_model(model_directory);
    if (!model_name_explicit) {
        if (is_inkling2) {
            model_name = if (ablation_path.len > 0) "inkling-2-mini-abliterated" else "inkling-2-mini";
        } else if (is_raon1) {
            model_name = "raon-1-mini";
        } else if (ablation_path.len > 0) {
            model_name = "qwen3.8-27b-abliterated";
        }
    }

    var tokenizer: tokenizer_mod.Tokenizer = .{};
    if (!tokenizer.load(model_directory)) return 1;
    defer tokenizer.deinit();

    var scratch = tokenizer_mod.TokenizerScratch.init();
    defer scratch.deinit();

    const render_buf = sys.alloc_zeroed(u8, 32 * 1024 * 1024);
    defer sys.free_slice(u8, render_buf);
    const prompt_ids_buf = sys.alloc_zeroed(i32, cli_tokens_max);
    defer sys.free_slice(i32, prompt_ids_buf);

    if (std.mem.eql(u8, command, "tokenize")) {
        var input_slice: []const u8 = prompt_text;
        if (!raw_prompt) {
            var rw = sys.BufWriter.init(render_buf);
            if (is_inkling2) {
                inkling2_server_mod.render_inkling2_single_user_prompt(&rw, prompt_text, effort);
            } else if (is_raon1) {
                raon1_server_mod.render_raon1_single_user_prompt(&rw, prompt_text, effort);
            } else {
                server_mod.render_qwen_single_user_prompt(&rw, prompt_text, effort);
            }
            input_slice = rw.slice();
        }
        const count = tokenizer.encode_into(input_slice, true, &scratch, prompt_ids_buf);
        sys.print("[llm-engine-5090-tokenize] count={d}\n", .{count});
        print_token_csv("IDS:", prompt_ids_buf[0..count]);
        return 0;
    }

    const kv_format: constants.KVFormat = if (std.mem.eql(u8, kv_str, "bf16"))
        .bf16
    else if (std.mem.eql(u8, kv_str, "fp8"))
        .fp8
    else if (std.mem.eql(u8, kv_str, "q4"))
        .q4
    else if (ctx > 65536)
        .q4
    else
        .fp8;

    const swa_kv_format: constants.KVFormat = if (std.mem.eql(u8, swa_kv_str, "bf16"))
        .bf16
    else if (std.mem.eql(u8, swa_kv_str, "fp8"))
        .fp8
    else if (std.mem.eql(u8, swa_kv_str, "q4"))
        .q4
    else
        .bf16; // auto -> lossless BF16 for SWA layers

    if (is_inkling2) {
        const quant_mode: constants.QuantMode = if (std.mem.eql(u8, mode_str, "exact"))
            .exact
        else if (std.mem.eql(u8, mode_str, "fp8"))
            .fp8
        else if (std.mem.eql(u8, command, "logits") or std.mem.eql(u8, command, "kld"))
            .exact
        else
            .fp8;

        var iweights: inkling2_weights_mod.Inkling2Weights = .{};
        if (!iweights.load_with_offload(model_directory, embed_on_host, ablation_path, quant_mode, offload_layers)) return 1;
        defer iweights.deinit();

        var iengine: inkling2_engine_mod.Inkling2Engine = .{};
        iengine.init(&iweights, ctx, use_graphs, kv_format, swa_kv_format);
        iengine.use_mtp = use_mtp;
        iengine.mtp_k = if (mtp_k_explicit) mtp_k else 7;
        iengine.spec_threshold = spec_threshold;
        iengine.sample_params = .{
            .temperature = temperature,
            .top_p = top_p,
            .top_k = top_k,
            .seed = if (seed != 0) seed else sys.monotonic_ns(),
        };
        defer iengine.deinit();

        var ivision: inkling2_vision_mod.Inkling2Vision = .{};
        ivision.init(model_directory);
        defer ivision.deinit();

        if (std.mem.eql(u8, command, "serve")) {
            return inkling2_server_mod.run_inkling2_openai_server(&iengine, &tokenizer, &ivision, .{
                .host = host,
                .port = port,
                .model_name = model_name,
                .api_key = api_key,
                .default_effort = effort,
                .default_temperature = temperature,
                .default_top_p = top_p,
                .default_top_k = top_k,
                .context_tokens_max = ctx,
                .raw_thinking = raw_thinking,
            });
        }

        if (std.mem.eql(u8, command, "generate") and image_path.len > 0) {
            var enc_img = ivision.encode_image(image_path, 1280 * 1280) orelse {
                sys.eprint("[ink2-vision] Failed to encode image '{s}'\n", .{image_path});
                return 1;
            };
            defer enc_img.deinit();

            var plen: usize = 0;
            var rw = sys.BufWriter.init(render_buf);
            _ = rw.put_slice("<|message_system|><|content_text|>Thinking effort level: ");
            _ = rw.put_slice(if (std.mem.eql(u8, effort, "none")) "0" else if (std.mem.eql(u8, effort, "low")) "0.2" else "0.7");
            _ = rw.put_slice("<|end_message|><|message_user|><|content_image|>");
            plen += tokenizer.encode_into(rw.slice(), true, &scratch, prompt_ids_buf[plen..]);

            const img_off = plen;
            const img_cnt: usize = enc_img.token_count;
            @memset(prompt_ids_buf[img_off .. img_off + img_cnt], inkling2_vision_mod.id_image_placeholder);
            plen += img_cnt;

            rw.reset();
            _ = rw.put_slice("<|end_message|><|message_user|><|content_text|>");
            _ = rw.put_slice(if (prompt_text.len > 0) prompt_text else "Describe this image concisely.");
            _ = rw.put_slice("<|end_message|>");
            plen += tokenizer.encode_into(rw.slice(), true, &scratch, prompt_ids_buf[plen..]);

            const spans = [_]inkling2_vision_mod.Ink2VisSpan{.{
                .prompt_offset = img_off,
                .embed_offset = 0,
                .token_count = img_cnt,
            }};
            const out_tokens = sys.alloc_zeroed(i32, max_tokens + 16);
            defer sys.free_slice(i32, out_tokens);
            const res = iengine.generate_mm(prompt_ids_buf[0..plen], enc_img.embeds, &spans, max_tokens, tokenizer.id_ink_end_sampling, tokenizer.id_endoftext, null, null, out_tokens);
            const dec_toks: f64 = @floatFromInt(if (res.tokens_generated > 0) res.tokens_generated - 1 else 0);
            const tps: f64 = if (res.decode_ms > 0.0) dec_toks * 1000.0 / res.decode_ms else 0.0;
            sys.print(
                "[llm-engine-5090-inkling2-vision] prompt={d} (img_toks={d}) gen={d} prefill={d:.2}ms decode={d:.2}ms speed={d:.2} tok/s\n",
                .{ plen, img_cnt, res.tokens_generated, res.prefill_ms, res.decode_ms, tps },
            );
            print_decoded(&tokenizer, out_tokens[0..res.tokens_generated]);
            return 0;
        }

        var prompt_len: usize = 0;
        if (prompt_text.len > 0 and !has_tokens_arg) {
            var input_slice: []const u8 = prompt_text;
            if (!raw_prompt) {
                var rw = sys.BufWriter.init(render_buf);
                inkling2_server_mod.render_inkling2_single_user_prompt(&rw, prompt_text, effort);
                input_slice = rw.slice();
            }
            prompt_len = tokenizer.encode_into(input_slice, true, &scratch, prompt_ids_buf);
        } else if (tokens_file.len > 0) {
            const fb = sys.alloc_zeroed(u8, 16 * 1024 * 1024);
            defer sys.free_slice(u8, fb);
            const loaded = read_file_into(tokens_file, fb) orelse return 1;
            prompt_len = parse_csv_tokens(loaded, prompt_ids_buf);
        } else {
            prompt_len = parse_csv_tokens(tokens_csv, prompt_ids_buf);
        }
        if (prompt_len == 0 or prompt_len >= ctx) {
            sys.eprint("[llm-engine-5090] Invalid prompt_len={d} for ctx={d}\n", .{ prompt_len, ctx });
            return 1;
        }

        if (std.mem.eql(u8, command, "logits")) {
            if (out_path.len == 0) return 1;
            const vocab: usize = inkling2_weights_mod.unpadded_vocab_size;
            const row_buf = sys.alloc_zeroed(f32, vocab);
            defer sys.free_slice(f32, row_buf);
            var pz: [1024]u8 = undefined;
            @memcpy(pz[0..out_path.len], out_path);
            pz[out_path.len] = 0;
            const fd = sys.open(@ptrCast(&pz), sys.O_WRONLY | sys.O_CREAT | sys.O_TRUNC, @as(c_uint, 0o644));
            if (fd < 0) return 1;
            defer _ = sys.close(fd);

            const WC = struct {
                fd: i32,
                fn on_chunk(p: *anyopaque, _: usize, logits: []const f32, _: usize) bool {
                    const self: *@This() = @ptrCast(@alignCast(p));
                    const raw: []const u8 = @as([*]const u8, @ptrCast(logits.ptr))[0 .. logits.len * 4];
                    return sys.write_all(self.fd, raw);
                }
            };
            var wc: WC = .{ .fd = fd };
            if (!iengine.eval_logits_streaming(prompt_ids_buf[0..prompt_len], row_buf, WC.on_chunk, @ptrCast(&wc))) return 1;
            sys.print("[llm-engine-5090-inkling2-logits] wrote {d} x {d} (mode={s}) to {s}\n", .{ prompt_len, vocab, quant_mode.name(), out_path });
            return 0;
        }

        if (std.mem.eql(u8, command, "kld")) {
            if (ref_path.len == 0) return 1;
            const vocab: usize = inkling2_weights_mod.unpadded_vocab_size;
            const row_buf = sys.alloc_zeroed(f32, vocab);
            defer sys.free_slice(f32, row_buf);
            const ref_row = sys.alloc_zeroed(f32, vocab);
            defer sys.free_slice(f32, ref_row);
            var pz: [1024]u8 = undefined;
            @memcpy(pz[0..ref_path.len], ref_path);
            pz[ref_path.len] = 0;
            const fd = sys.open(@ptrCast(&pz), sys.O_RDONLY);
            if (fd < 0) return 1;
            defer _ = sys.close(fd);

            var kc: KldCollector = .{ .fd = fd, .ref_row = ref_row };
            if (!iengine.eval_logits_streaming(prompt_ids_buf[0..prompt_len], row_buf, KldCollector.on_chunk, @ptrCast(&kc))) return 1;
            const mean_kld = if (kc.n > 0) kc.sum_kld / @as(f64, @floatFromInt(kc.n)) else 0.0;
            const t1 = if (kc.n > 0) 100.0 * @as(f64, @floatFromInt(kc.top1_match)) / @as(f64, @floatFromInt(kc.n)) else 0.0;
            sys.print("[llm-engine-5090-inkling2-kld] mode={s} kv={s} n={d} mean_KLD={d:.6} top1={d:.2}%\n", .{ quant_mode.name(), kv_format.name(), kc.n, mean_kld, t1 });
            return 0;
        }

        const out_tokens = sys.alloc_zeroed(i32, max_tokens + 16);
        defer sys.free_slice(i32, out_tokens);

        if (std.mem.eql(u8, command, "generate")) {
            const res = iengine.generate(prompt_ids_buf[0..prompt_len], max_tokens, tokenizer.id_ink_end_sampling, tokenizer.id_endoftext, null, null, out_tokens);
            const dec_toks: f64 = @floatFromInt(if (res.tokens_generated > 0) res.tokens_generated - 1 else 0);
            const tps: f64 = if (res.decode_ms > 0.0) dec_toks * 1000.0 / res.decode_ms else 0.0;
            const avg_step: f64 = if (res.spec_steps > 0) @as(f64, @floatFromInt(res.spec_accepted + res.spec_steps)) / @as(f64, @floatFromInt(res.spec_steps)) else 1.0;
            sys.print(
                "[llm-engine-5090-inkling2-generate] prompt={d} gen={d} prefill={d:.2}ms decode={d:.2}ms speed={d:.2} tok/s (mode={s}, kv={s}, spec_avg={d:.2} tok/step)\n",
                .{ prompt_len, res.tokens_generated, res.prefill_ms, res.decode_ms, tps, quant_mode.name(), kv_format.name(), avg_step },
            );
            print_token_csv("TOKENS:", out_tokens[0..res.tokens_generated]);
            print_decoded(&tokenizer, out_tokens[0..res.tokens_generated]);
            return 0;
        }

        if (std.mem.eql(u8, command, "bench")) {
            const clamped_runs: usize = @max(1, @min(runs, bench_runs_max));
            var speeds: [bench_runs_max]f64 = @splat(0.0);
            var last_prefill: f64 = 0.0;
            var sample_len: usize = 0;
            var r: usize = 0;
            while (r < clamped_runs) : (r += 1) {
                const res = iengine.generate(prompt_ids_buf[0..prompt_len], max_tokens, tokenizer.id_ink_end_sampling, tokenizer.id_endoftext, null, null, out_tokens);
                const dec_toks: f64 = @floatFromInt(if (res.tokens_generated > 0) res.tokens_generated - 1 else 0);
                const tps: f64 = if (res.decode_ms > 0.0) dec_toks * 1000.0 / res.decode_ms else 0.0;
                const avg_step: f64 = if (res.spec_steps > 0) @as(f64, @floatFromInt(res.spec_accepted + res.spec_steps)) / @as(f64, @floatFromInt(res.spec_steps)) else 1.0;
                speeds[r] = tps;
                last_prefill = res.prefill_ms;
                if (r == 0) sample_len = res.tokens_generated;
                sys.print("  run {d}/{d}: gen={d} prefill={d:.2}ms decode={d:.2}ms speed={d:.2} tok/s (spec_avg={d:.2})\n", .{ r + 1, clamped_runs, res.tokens_generated, res.prefill_ms, res.decode_ms, tps, avg_step });
            }
            var si: usize = 1;
            while (si < clamped_runs) : (si += 1) {
                const v = speeds[si];
                var sj: usize = si;
                while (sj > 0 and speeds[sj - 1] > v) : (sj -= 1) speeds[sj] = speeds[sj - 1];
                speeds[sj] = v;
            }
            const median: f64 = if (clamped_runs % 2 == 1) speeds[clamped_runs / 2] else 0.5 * (speeds[clamped_runs / 2 - 1] + speeds[clamped_runs / 2]);
            sys.print("MEDIAN: {d:.2} tok/s | prefill={d:.2}ms | mode={s} | kv={s}\n", .{ median, last_prefill, quant_mode.name(), kv_format.name() });
            print_decoded(&tokenizer, out_tokens[0..sample_len]);
            return 0;
        }

        sys.eprint("Unknown Inkling-2-Mini command '{s}'\n", .{command});
        return 1;
    }

    if (is_raon1) {
        const raon_mode: constants.QuantMode = if (std.mem.eql(u8, mode_str, "exact")) .exact else .fp8;
        const raon_kv: constants.KVFormat = if (std.mem.eql(u8, kv_str, "bf16"))
            .bf16
        else if (std.mem.eql(u8, kv_str, "fp8"))
            .fp8
        else if (ctx > 65536)
            .fp8
        else
            .bf16;
        const raon_embed_host: bool = true; // fits RTX 5090 32 GiB cleanly (~26.9 GiB weights)

        var rweights: raon1_weights_mod.Raon1Weights = .{};
        if (!rweights.load(model_directory, raon_embed_host, "", raon_mode)) return 1;
        defer rweights.deinit();

        var rengine: raon1_engine_mod.Raon1Engine = .{};
        rengine.init(&rweights, ctx, use_graphs, raon_kv);
        rengine.use_mtp = use_mtp;
        rengine.set_reasoning_effort(effort);
        rengine.sample_params = .{
            .temperature = temperature,
            .top_p = top_p,
            .top_k = top_k,
            .seed = if (seed != 0) seed else sys.monotonic_ns(),
        };
        defer rengine.deinit();

        if (std.mem.eql(u8, command, "serve")) {
            return raon1_server_mod.run_raon1_openai_server(&rengine, &tokenizer, .{
                .host = host,
                .port = port,
                .model_name = model_name,
                .api_key = api_key,
                .default_effort = effort,
                .default_temperature = temperature,
                .default_top_p = top_p,
                .default_top_k = top_k,
                .context_tokens_max = ctx,
                .raw_thinking = raw_thinking,
            });
        }

        var prompt_len: usize = 0;
        if (prompt_text.len > 0 and !has_tokens_arg) {
            var input_slice: []const u8 = prompt_text;
            if (!raw_prompt) {
                var rw = sys.BufWriter.init(render_buf);
                raon1_server_mod.render_raon1_single_user_prompt(&rw, prompt_text, effort);
                input_slice = rw.slice();
            }
            prompt_len = tokenizer.encode_into(input_slice, true, &scratch, prompt_ids_buf);
        } else if (tokens_file.len > 0) {
            const fb = sys.alloc_zeroed(u8, 16 * 1024 * 1024);
            defer sys.free_slice(u8, fb);
            const loaded = read_file_into(tokens_file, fb) orelse return 1;
            prompt_len = parse_csv_tokens(loaded, prompt_ids_buf);
        } else {
            prompt_len = parse_csv_tokens(tokens_csv, prompt_ids_buf);
        }
        if (prompt_len == 0 or prompt_len >= ctx) {
            sys.eprint("[llm-engine-5090] Invalid prompt_len={d} for ctx={d}\n", .{ prompt_len, ctx });
            return 1;
        }

        const out_tokens = sys.alloc_zeroed(i32, max_tokens + 16);
        defer sys.free_slice(i32, out_tokens);

        if (std.mem.eql(u8, command, "generate")) {
            const res = rengine.generate(prompt_ids_buf[0..prompt_len], max_tokens, tokenizer.id_im_end, tokenizer.id_endoftext, null, null, out_tokens);
            const dec_toks: f64 = @floatFromInt(if (res.tokens_generated > 0) res.tokens_generated - 1 else 0);
            const tps: f64 = if (res.decode_ms > 0.0) dec_toks * 1000.0 / res.decode_ms else 0.0;
            const avg_step: f64 = if (res.spec_steps > 0) @as(f64, @floatFromInt(res.spec_accepted + res.spec_steps)) / @as(f64, @floatFromInt(res.spec_steps)) else 1.0;
            sys.print(
                "[llm-engine-5090-raon1-generate] prompt={d} gen={d} prefill={d:.2}ms decode={d:.2}ms speed={d:.2} tok/s (mode={s}, kv={s}, effort={s}, spec_avg={d:.2} tok/step)\n",
                .{ prompt_len, res.tokens_generated, res.prefill_ms, res.decode_ms, tps, raon_mode.name(), raon_kv.name(), effort, avg_step },
            );
            print_token_csv("TOKENS:", out_tokens[0..res.tokens_generated]);
            print_decoded(&tokenizer, out_tokens[0..res.tokens_generated]);
            return 0;
        }

        if (std.mem.eql(u8, command, "bench")) {
            const clamped_runs: usize = @max(1, @min(runs, bench_runs_max));
            var speeds: [bench_runs_max]f64 = @splat(0.0);
            var last_prefill: f64 = 0.0;
            var sample_len: usize = 0;
            var r: usize = 0;
            while (r < clamped_runs) : (r += 1) {
                const res = rengine.generate(prompt_ids_buf[0..prompt_len], max_tokens, tokenizer.id_im_end, tokenizer.id_endoftext, null, null, out_tokens);
                const dec_toks: f64 = @floatFromInt(if (res.tokens_generated > 0) res.tokens_generated - 1 else 0);
                const tps: f64 = if (res.decode_ms > 0.0) dec_toks * 1000.0 / res.decode_ms else 0.0;
                const avg_step: f64 = if (res.spec_steps > 0) @as(f64, @floatFromInt(res.spec_accepted + res.spec_steps)) / @as(f64, @floatFromInt(res.spec_steps)) else 1.0;
                speeds[r] = tps;
                last_prefill = res.prefill_ms;
                if (r == 0) sample_len = res.tokens_generated;
                sys.print("  run {d}/{d}: gen={d} prefill={d:.2}ms decode={d:.2}ms speed={d:.2} tok/s (spec_avg={d:.2})\n", .{ r + 1, clamped_runs, res.tokens_generated, res.prefill_ms, res.decode_ms, tps, avg_step });
            }
            var si: usize = 1;
            while (si < clamped_runs) : (si += 1) {
                const v = speeds[si];
                var sj: usize = si;
                while (sj > 0 and speeds[sj - 1] > v) : (sj -= 1) speeds[sj] = speeds[sj - 1];
                speeds[sj] = v;
            }
            const median: f64 = if (clamped_runs % 2 == 1) speeds[clamped_runs / 2] else 0.5 * (speeds[clamped_runs / 2 - 1] + speeds[clamped_runs / 2]);
            sys.print("MEDIAN: {d:.2} tok/s | prefill={d:.2}ms | mode={s} | kv={s}\n", .{ median, last_prefill, raon_mode.name(), raon_kv.name() });
            print_decoded(&tokenizer, out_tokens[0..sample_len]);
            return 0;
        }

        sys.eprint("Unknown Raon-1-mini command '{s}'\n", .{command});
        return 1;
    }

    const use_embed_host: bool = embed_on_host or (ctx > 131072);

    var weights: weights_mod.Qwen38Weights = .{};
    if (!weights.load_with_offload(model_directory, use_embed_host, ablation_path, offload_layers)) return 1;
    defer weights.deinit();

    var engine: engine_mod.Qwen38Engine = .{};
    engine.init(&weights, ctx, use_graphs, kv_format);
    engine.use_mtp = use_mtp;
    engine.mtp_k = mtp_k;
    engine.sample_params = .{
        .temperature = temperature,
        .top_p = top_p,
        .top_k = top_k,
        .seed = if (seed != 0) seed else sys.monotonic_ns(),
    };
    defer engine.deinit();

    var vision: vision_mod.Qwen38Vision = .{};
    vision.init(model_directory);
    defer vision.deinit();

    if (std.mem.eql(u8, command, "serve")) {
        return server_mod.run_qwen_openai_server(&engine, &tokenizer, &vision, .{
            .host = host,
            .port = port,
            .model_name = model_name,
            .api_key = api_key,
            .default_effort = effort,
            .default_temperature = temperature,
            .default_top_p = top_p,
            .default_top_k = top_k,
            .context_tokens_max = ctx,
            .raw_thinking = raw_thinking,
        });
    }

    if (std.mem.eql(u8, command, "dump-writes")) {
        if (prompt_text.len == 0 or out_path.len == 0) {
            sys.eprint("Usage: llm-engine-5090 dump-writes <model_dir> --prompt-file <jsonl> --out <writes.bin>\n", .{});
            return 1;
        }
        var pz: [1024]u8 = undefined;
        @memcpy(pz[0..out_path.len], out_path);
        pz[out_path.len] = 0;
        const fd = sys.open(@ptrCast(&pz), sys.O_WRONLY | sys.O_CREAT | sys.O_TRUNC, @as(c_uint, 0o644));
        if (fd < 0) return 1;
        defer _ = sys.close(fd);

        const n_floats: usize = 2 * @as(usize, weights_mod.layer_count) * weights_mod.hidden_dim;
        const host_writes = sys.alloc_zeroed(f32, n_floats);
        defer sys.free_slice(f32, host_writes);
        const unesc_buf = sys.alloc_zeroed(u8, 1024 * 1024);
        defer sys.free_slice(u8, unesc_buf);

        var line_start: usize = 0;
        var count: usize = 0;
        const t0 = sys.monotonic_ns();
        while (line_start < prompt_text.len) {
            const nl = std.mem.indexOfScalarPos(u8, prompt_text, line_start, '\n') orelse prompt_text.len;
            var line = prompt_text[line_start..nl];
            line_start = if (nl < prompt_text.len) nl + 1 else prompt_text.len;
            if (line.len > 0 and line[line.len - 1] == '\r') line = line[0 .. line.len - 1];
            if (line.len == 0) continue;

            var text_slice = line;
            if (line[0] == '"') {
                var lp: usize = 0;
                text_slice = tokenizer_mod.parse_json_string(line, &lp, unesc_buf) orelse line;
            }
            var input_slice = text_slice;
            if (!raw_prompt) {
                var rw = sys.BufWriter.init(render_buf);
                server_mod.render_qwen_single_user_prompt(&rw, text_slice, effort);
                input_slice = rw.slice();
            }
            const plen = tokenizer.encode_into(input_slice, true, &scratch, prompt_ids_buf);
            if (plen == 0 or plen >= ctx) continue;
            engine.collect_last_writes(prompt_ids_buf[0..plen], host_writes);
            const raw_bytes: []const u8 = @as([*]const u8, @ptrCast(host_writes.ptr))[0 .. n_floats * 4];
            if (!sys.write_all(fd, raw_bytes)) return 1;
            count += 1;
            if (count % 50 == 0) {
                const dt = @as(f64, @floatFromInt(sys.monotonic_ns() - t0)) / 1e9;
                sys.print("[dump-writes] {d} prompts ({d:.1}s)\n", .{ count, dt });
            }
        }
        const dt = @as(f64, @floatFromInt(sys.monotonic_ns() - t0)) / 1e9;
        sys.print("[dump-writes] DONE: {d} prompts -> {s} in {d:.2}s\n", .{ count, out_path, dt });
        return 0;
    }

    var prompt_len: usize = 0;
    if (prompt_text.len > 0 and !has_tokens_arg) {
        var input_slice: []const u8 = prompt_text;
        if (!raw_prompt) {
            var rw = sys.BufWriter.init(render_buf);
            server_mod.render_qwen_single_user_prompt(&rw, prompt_text, effort);
            input_slice = rw.slice();
        }
        prompt_len = tokenizer.encode_into(input_slice, true, &scratch, prompt_ids_buf);
    } else if (tokens_file.len > 0) {
        const fb = sys.alloc_zeroed(u8, 16 * 1024 * 1024);
        defer sys.free_slice(u8, fb);
        const loaded = read_file_into(tokens_file, fb) orelse return 1;
        prompt_len = parse_csv_tokens(loaded, prompt_ids_buf);
    } else {
        prompt_len = parse_csv_tokens(tokens_csv, prompt_ids_buf);
    }
    if (prompt_len == 0 or prompt_len >= ctx) {
        sys.eprint("[llm-engine-5090] Invalid prompt_len={d} for ctx={d}\n", .{ prompt_len, ctx });
        return 1;
    }

    if (std.mem.eql(u8, command, "logits")) {
        if (out_path.len == 0) return 1;
        const row_buf = sys.alloc_zeroed(f32, weights_mod.vocab_size);
        defer sys.free_slice(f32, row_buf);
        var pz: [1024]u8 = undefined;
        @memcpy(pz[0..out_path.len], out_path);
        pz[out_path.len] = 0;
        const fd = sys.open(@ptrCast(&pz), sys.O_WRONLY | sys.O_CREAT | sys.O_TRUNC, @as(c_uint, 0o644));
        if (fd < 0) return 1;
        defer _ = sys.close(fd);

        const WC = struct {
            fd: i32,
            fn on_chunk(p: *anyopaque, _: usize, logits: []const f32, _: usize) bool {
                const self: *@This() = @ptrCast(@alignCast(p));
                const raw: []const u8 = @as([*]const u8, @ptrCast(logits.ptr))[0 .. logits.len * 4];
                return sys.write_all(self.fd, raw);
            }
        };
        var wc: WC = .{ .fd = fd };
        if (!engine.eval_logits_streaming(prompt_ids_buf[0..prompt_len], row_buf, WC.on_chunk, @ptrCast(&wc))) return 1;
        sys.print("[llm-engine-5090-logits] wrote {d} x {d} to {s}\n", .{ prompt_len, weights_mod.vocab_size, out_path });
        return 0;
    }

    if (std.mem.eql(u8, command, "kld")) {
        if (ref_path.len == 0) return 1;
        const vocab: usize = weights_mod.vocab_size;
        const row_buf = sys.alloc_zeroed(f32, vocab);
        defer sys.free_slice(f32, row_buf);
        const ref_row = sys.alloc_zeroed(f32, vocab);
        defer sys.free_slice(f32, ref_row);
        var pz: [1024]u8 = undefined;
        @memcpy(pz[0..ref_path.len], ref_path);
        pz[ref_path.len] = 0;
        const fd = sys.open(@ptrCast(&pz), sys.O_RDONLY);
        if (fd < 0) return 1;
        defer _ = sys.close(fd);

        var kc: KldCollector = .{ .fd = fd, .ref_row = ref_row };
        if (!engine.eval_logits_streaming(prompt_ids_buf[0..prompt_len], row_buf, KldCollector.on_chunk, @ptrCast(&kc))) return 1;
        const mean_kld = if (kc.n > 0) kc.sum_kld / @as(f64, @floatFromInt(kc.n)) else 0.0;
        const t1 = if (kc.n > 0) 100.0 * @as(f64, @floatFromInt(kc.top1_match)) / @as(f64, @floatFromInt(kc.n)) else 0.0;
        sys.print("[llm-engine-5090-kld] n={d} mean_KLD={d:.6} top1={d:.2}%\n", .{ kc.n, mean_kld, t1 });
        return 0;
    }

    const out_tokens = sys.alloc_zeroed(i32, max_tokens + 16);
    defer sys.free_slice(i32, out_tokens);

    if (std.mem.eql(u8, command, "generate")) {
        if (image_path.len > 0 or video_path.len > 0) {
            var mp = vision_mod.MMPrompt.init(cli_tokens_max, 16384);
            defer mp.deinit();
            const enable_thinking = !std.mem.eql(u8, effort, "none");
            mp.push_text(&tokenizer, &scratch, "<|im_start|>user\n");
            if (image_path.len > 0) {
                var med = vision.encode_image(image_path, 768 * 768) orelse {
                    sys.eprint("[vision] Failed to encode --image '{s}'\n", .{image_path});
                    return 1;
                };
                defer med.deinit();
                mp.push_media(&tokenizer, &scratch, &med);
            }
            if (video_path.len > 0) {
                var med = vision.encode_video(video_path, video_fps, video_max_frames, 384 * 384) orelse {
                    sys.eprint("[vision] Failed to encode --video '{s}'\n", .{video_path});
                    return 1;
                };
                defer med.deinit();
                mp.push_media(&tokenizer, &scratch, &med);
            }
            if (prompt_text.len > 0) {
                mp.push_text(&tokenizer, &scratch, prompt_text);
            } else {
                mp.push_text(&tokenizer, &scratch, "Describe what you see in detail.");
            }
            mp.push_text(&tokenizer, &scratch, "<|im_end|>\n<|im_start|>assistant\n");
            if (enable_thinking) {
                mp.push_text(&tokenizer, &scratch, "<think>\n");
            } else {
                mp.push_text(&tokenizer, &scratch, "<think>\n\n</think>\n\n");
            }
            const res = engine.generate_mm(
                mp.tokens[0..mp.len],
                mp.pos3[0 .. mp.len * 3],
                mp.spans[0..mp.span_count],
                mp.vis_embeds,
                mp.mrope_delta(),
                max_tokens,
                tokenizer.id_im_end,
                tokenizer.id_endoftext,
                null,
                null,
                out_tokens,
            );
            const dec_toks: f64 = @floatFromInt(if (res.tokens_generated > 0) res.tokens_generated - 1 else 0);
            const tps: f64 = if (res.decode_ms > 0.0) dec_toks * 1000.0 / res.decode_ms else 0.0;
            sys.print(
                "[llm-engine-5090-generate-mm] prompt={d} (vis={d}) gen={d} prefill={d:.2}ms decode={d:.2}ms speed={d:.2} tok/s (kv={s})\n",
                .{ mp.len, mp.vis_tok_count, res.tokens_generated, res.prefill_ms, res.decode_ms, tps, kv_format.name() },
            );
            print_decoded(&tokenizer, out_tokens[0..res.tokens_generated]);
            return 0;
        }
        const res = engine.generate(prompt_ids_buf[0..prompt_len], max_tokens, tokenizer.id_im_end, tokenizer.id_endoftext, null, null, out_tokens);
        const dec_toks: f64 = @floatFromInt(if (res.tokens_generated > 0) res.tokens_generated - 1 else 0);
        const tps: f64 = if (res.decode_ms > 0.0) dec_toks * 1000.0 / res.decode_ms else 0.0;
        const avg_step: f64 = if (res.spec_steps > 0) @as(f64, @floatFromInt(res.spec_accepted + res.spec_steps)) / @as(f64, @floatFromInt(res.spec_steps)) else 1.0;
        sys.print(
            "[llm-engine-5090-generate] prompt={d} gen={d} prefill={d:.2}ms decode={d:.2}ms speed={d:.2} tok/s (kv={s}, mtp_avg={d:.2} tok/step)\n",
            .{ prompt_len, res.tokens_generated, res.prefill_ms, res.decode_ms, tps, kv_format.name(), avg_step },
        );
        print_token_csv("TOKENS:", out_tokens[0..res.tokens_generated]);
        print_decoded(&tokenizer, out_tokens[0..res.tokens_generated]);
        return 0;
    }

    if (std.mem.eql(u8, command, "bench")) {
        const clamped_runs: usize = @max(1, @min(runs, bench_runs_max));
        var speeds: [bench_runs_max]f64 = @splat(0.0);
        var last_prefill: f64 = 0.0;
        var sample_len: usize = 0;
        var r: usize = 0;
        while (r < clamped_runs) : (r += 1) {
            const res = engine.generate(prompt_ids_buf[0..prompt_len], max_tokens, tokenizer.id_im_end, tokenizer.id_endoftext, null, null, out_tokens);
            const dec_toks: f64 = @floatFromInt(if (res.tokens_generated > 0) res.tokens_generated - 1 else 0);
            const tps: f64 = if (res.decode_ms > 0.0) dec_toks * 1000.0 / res.decode_ms else 0.0;
            speeds[r] = tps;
            last_prefill = res.prefill_ms;
            if (r == 0) sample_len = res.tokens_generated;
            sys.print("  run {d}/{d}: gen={d} prefill={d:.2}ms decode={d:.2}ms speed={d:.2} tok/s\n", .{ r + 1, clamped_runs, res.tokens_generated, res.prefill_ms, res.decode_ms, tps });
        }
        var si: usize = 1;
        while (si < clamped_runs) : (si += 1) {
            const v = speeds[si];
            var sj: usize = si;
            while (sj > 0 and speeds[sj - 1] > v) : (sj -= 1) speeds[sj] = speeds[sj - 1];
            speeds[sj] = v;
        }
        const median: f64 = if (clamped_runs % 2 == 1) speeds[clamped_runs / 2] else 0.5 * (speeds[clamped_runs / 2 - 1] + speeds[clamped_runs / 2]);
        sys.print("MEDIAN: {d:.2} tok/s | prefill={d:.2}ms | kv={s}\n", .{ median, last_prefill, kv_format.name() });
        print_decoded(&tokenizer, out_tokens[0..sample_len]);
        return 0;
    }

    sys.eprint("Unknown command '{s}'\n", .{command});
    return 1;
}

const KldCollector = struct {
    fd: i32,
    ref_row: []f32,
    sum_kld: f64 = 0.0,
    top1_match: usize = 0,
    n: usize = 0,
    fn on_chunk(p: *anyopaque, _: usize, logits: []const f32, _: usize) bool {
        const self: *@This() = @ptrCast(@alignCast(p));
        const row_bytes = self.ref_row.len * 4;
        const dst: [*]u8 = @ptrCast(self.ref_row.ptr);
        var got: usize = 0;
        while (got < row_bytes) {
            const r = sys.read(self.fd, dst + got, row_bytes - got);
            if (r <= 0) return false;
            got += @intCast(r);
        }
        var mp: f64 = -1e30;
        var mq: f64 = -1e30;
        var argp: usize = 0;
        var argq: usize = 0;
        for (self.ref_row, logits, 0..) |rp, lq, idx| {
            if (rp > mp) {
                mp = rp;
                argp = idx;
            }
            if (lq > mq) {
                mq = lq;
                argq = idx;
            }
        }
        if (argp == argq) self.top1_match += 1;
        var zp: f64 = 0.0;
        var zq: f64 = 0.0;
        for (self.ref_row, logits) |rp, lq| {
            zp += @exp(@as(f64, rp) - mp);
            zq += @exp(@as(f64, lq) - mq);
        }
        const lzp = @log(zp) + mp;
        const lzq = @log(zq) + mq;
        var kld: f64 = 0.0;
        for (self.ref_row, logits) |rp, lq| {
            const lp = @as(f64, rp) - lzp;
            const lqf = @as(f64, lq) - lzq;
            const pv = @exp(lp);
            if (pv > 1e-12) kld += pv * (lp - lqf);
        }
        self.sum_kld += kld;
        self.n += 1;
        return true;
    }
};

fn parse_csv_tokens(csv: []const u8, out: []i32) usize {
    var count: usize = 0;
    var pos: usize = 0;
    while (pos < csv.len and count < out.len) {
        while (pos < csv.len and (csv[pos] == ',' or csv[pos] == ' ' or csv[pos] == '\n' or csv[pos] == '\r' or csv[pos] == '\t')) : (pos += 1) {}
        if (pos >= csv.len) break;
        const start = pos;
        while (pos < csv.len and csv[pos] != ',' and csv[pos] != ' ' and csv[pos] != '\n' and csv[pos] != '\r' and csv[pos] != '\t') : (pos += 1) {}
        if (std.fmt.parseInt(i32, csv[start..pos], 10)) |v| {
            out[count] = v;
            count += 1;
        } else |_| {}
    }
    return count;
}

fn read_file_into(path: []const u8, buf: []u8) ?[]const u8 {
    var pz: [1024]u8 = undefined;
    if (path.len >= pz.len) return null;
    @memcpy(pz[0..path.len], path);
    pz[path.len] = 0;
    const fd = sys.open(@ptrCast(&pz), sys.O_RDONLY);
    if (fd < 0) return null;
    defer _ = sys.close(fd);
    var total: usize = 0;
    var iter: u32 = 0;
    while (total < buf.len and iter < 65536) : (iter += 1) {
        const n = sys.read(fd, buf[total..].ptr, buf.len - total);
        if (n < 0 and sys.get_errno() == sys.EINTR) continue;
        if (n <= 0) break;
        total += @intCast(n);
    }
    return buf[0..total];
}

fn print_token_csv(prefix: []const u8, tokens: []const i32) void {
    _ = sys.write_all(1, prefix);
    var chunk: [4096]u8 = undefined;
    var w = sys.BufWriter.init(&chunk);
    for (tokens, 0..) |tok, idx| {
        if (w.remaining() < 24) {
            _ = sys.write_all(1, w.slice());
            w.reset();
        }
        _ = w.put_fmt("{s}{d}", .{ if (idx == 0) " " else ",", tok });
    }
    _ = w.put_byte('\n');
    _ = sys.write_all(1, w.slice());
}

fn print_decoded(tok: *const tokenizer_mod.Tokenizer, tokens: []const i32) void {
    _ = sys.write_all(1, "\n--- DECODED OUTPUT ---\n");
    for (tokens) |tid| {
        const bytes = tok.decode_token_bytes(tid, false);
        if (bytes.len > 0) _ = sys.write_all(1, bytes);
    }
    _ = sys.write_all(1, "\n----------------------\n");
}

fn print_usage() void {
    _ = sys.write_all(2,
        "llm-engine-5090 -- Standalone Blackwell sm_120a CUDA + Zig Engine (Qwen3.8-27B & Inkling-2-Mini)\n\n" ++
            "Usage:\n" ++
            "  llm-engine-5090 router      [--host 0.0.0.0] [--port 18080] [--co-resident] [--idle-unload 600] [--preload ID|all] [--route id=dir|mode=fp8|kv=q4|swa-kv=bf16|ctx=262144|offload=0|embed_host=0|ablation=PATH|aliases=a,b]...\n" ++
            "  llm-engine-5090 serve       <model_dir> [--host 0.0.0.0] [--port 8000] [--mode exact|fp8] [--kv auto|bf16|fp8|q4] [--swa-kv auto|bf16|fp8|q4] [--ctx 262144] [--temp 0.7] [--ablation PATH] [--model-name NAME] [--embed-host] [--offload-layers N]\n" ++
            "  llm-engine-5090 generate    <model_dir> (--prompt TEXT | --prompt-file PATH | --tokens CSV) [--mode exact|fp8] [--image PATH] [--video PATH] [--kv q4] [--swa-kv auto|bf16|fp8|q4] [--ctx 8192] [--max-tokens 256] [--effort none|low|medium|xhigh] [--ablation PATH]\n" ++
            "  llm-engine-5090 bench       <model_dir> (--prompt TEXT | --tokens CSV) [--mode exact|fp8] [--runs 5] [--max-tokens 128] [--kv q4] [--swa-kv auto|bf16|fp8|q4] [--ctx 8192]\n" ++
            "  llm-engine-5090 dump-writes <model_dir> --prompt-file <jsonl> --out <writes.bin> [--effort none|medium]\n" ++
            "  llm-engine-5090 logits      <model_dir> (--prompt TEXT | --tokens-file PATH) --out <file.bin> [--mode exact|fp8]\n" ++
            "  llm-engine-5090 kld         <model_dir> (--prompt TEXT | --tokens-file PATH) --ref <file.bin> [--mode exact|fp8] [--ablation PATH]\n" ++
            "  llm-engine-5090 tokenize    <model_dir> --prompt TEXT [--raw]\n",
    );
}

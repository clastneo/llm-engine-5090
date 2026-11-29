// Single-Binary Built-In Multi-Model OpenAI Internal Router (`llm-engine-5090 router`).
// Production 2-Plane Architecture:
// - Control Plane (Accept Thread): Non-blocking <1ms /ui, /health, /v1/models, /v1/router/status, /v1/router/metrics
// - Execution Plane (Dedicated Single GPU Worker Thread):
//   * Multi-slot Co-Resident Dual-Model pool (Inkling-2-Mini + Qwen3.8-27B loaded simultaneously with 0s switching)
//     OR Exclusive Max-Speed Hot-Swap mode
//   * Model-Affinity + Anti-Starvation Aging scheduler + client-disconnect queue pruning
//   * Pre-flight RTX 5090 VRAM guard (le5090_cuda_mem_get_info) + per-slot idle auto-unload
//   * Live per-model config updates (/v1/router/config), one-click presets (/v1/router/preset),
//     prefix cache clear (/v1/router/cache/clear), and embedded Control Center Web UI (GET /ui)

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
const router_ui = @import("router_ui.zig");
const server_mod = @import("server.zig");
const sys = @import("sys.zig");
const tokenizer_mod = @import("tokenizer.zig");
const vision_mod = @import("vision.zig");
const weights_mod = @import("weights.zig");

pub const max_routes: usize = 16;
pub const max_aliases: usize = 8;
const max_queue_jobs: usize = 64;
const max_affinity_streak: u32 = 4;
const starvation_age_sec: i64 = 15;

var g_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);
var g_lfd: std.atomic.Value(i32) = std.atomic.Value(i32).init(-1);

fn handle_sig(_: i32) callconv(.c) void {
    g_stop.store(true, .release);
    const fd = g_lfd.swap(-1, .acq_rel);
    if (fd >= 0) _ = sys.close(fd);
}

pub const ModelArch = enum { qwen38, inkling2, raon1 };

fn arch_name(a: ModelArch) []const u8 {
    return switch (a) {
        .qwen38 => "qwen38",
        .inkling2 => "inkling2",
        .raon1 => "raon1",
    };
}

pub const RouteEntry = struct {
    id: []const u8 = "",
    model_dir: []const u8 = "",
    arch: ModelArch = .qwen38,
    mode: constants.QuantMode = .fp8,
    kv_format: constants.KVFormat = .q4,
    swa_kv_format: constants.KVFormat = .bf16,
    ctx: u32 = 262144,
    ablation_path: []const u8 = "",
    ablation_enabled: bool = true,
    effort: []const u8 = "medium",
    temperature: f32 = 0.7,
    top_p: f32 = 0.95,
    top_k: i32 = 20,
    mtp_k: u32 = 4,
    use_mtp: bool = true,
    use_graphs: bool = true,
    embed_on_host: bool = false,
    offload_layers: u32 = 0,
    raw_thinking: bool = false,
    aliases: [max_aliases][]const u8 = @splat(""),
    alias_count: usize = 0,

    pub fn matches(self: *const RouteEntry, name: []const u8) bool {
        if (std.ascii.eqlIgnoreCase(self.id, name)) return true;
        var i: usize = 0;
        while (i < self.alias_count) : (i += 1) {
            if (std.ascii.eqlIgnoreCase(self.aliases[i], name)) return true;
        }
        return false;
    }

    pub fn effective_ablation_path(self: *const RouteEntry) []const u8 {
        return if (self.ablation_enabled) self.ablation_path else "";
    }
};

pub const RouterConfig = struct {
    host: []const u8 = "0.0.0.0",
    port: u16 = 18080,
    api_key: []const u8 = "",
    idle_unload_sec: u32 = 600,
    preload_id: []const u8 = "",
    co_resident: bool = false,
    routes: [max_routes]RouteEntry = @splat(.{}),
    route_count: usize = 0,
};

pub const RouteStats = struct {
    requests_total: u64 = 0,
    errors_total: u64 = 0,
    load_count: u64 = 0,
    last_load_ms: u64 = 0,
    total_request_ms: u64 = 0,
    loaded: bool = false,
    last_used_epoch: i64 = 0,
    prefix_cache_hits: u64 = 0,
    prefix_cache_misses: u64 = 0,
    prefix_cache_slots_used: usize = 0,
    prefix_cache_slots_max: usize = 0,
    prefix_cache_host_mb: u64 = 0,
};

const LoadedSlot = union(enum) {
    none,
    qwen: struct {
        tokenizer: tokenizer_mod.Tokenizer,
        weights: weights_mod.Qwen38Weights,
        engine: engine_mod.Qwen38Engine,
        vision: vision_mod.Qwen38Vision,
    },
    inkling2: struct {
        tokenizer: tokenizer_mod.Tokenizer,
        weights: inkling2_weights_mod.Inkling2Weights,
        engine: inkling2_engine_mod.Inkling2Engine,
        vision: inkling2_vision_mod.Inkling2Vision,
    },
    raon1: struct {
        tokenizer: tokenizer_mod.Tokenizer,
        weights: raon1_weights_mod.Raon1Weights,
        engine: raon1_engine_mod.Raon1Engine,
    },

    fn is_loaded(self: *const LoadedSlot) bool {
        return self.* != .none;
    }

    fn unload(self: *LoadedSlot, id: []const u8) void {
        switch (self.*) {
            .none => return,
            .qwen => |*q| {
                sys.print("[router] Unloading '{s}' (Qwen3.8-27B)...\n", .{id});
                q.vision.deinit();
                q.engine.deinit();
                q.weights.deinit();
                q.tokenizer.deinit();
            },
            .inkling2 => |*ink| {
                sys.print("[router] Unloading '{s}' (Inkling-2-Mini)...\n", .{id});
                ink.vision.deinit();
                ink.engine.deinit();
                ink.weights.deinit();
                ink.tokenizer.deinit();
            },
            .raon1 => |*r| {
                sys.print("[router] Unloading '{s}' (Raon-1-mini)...\n", .{id});
                r.engine.deinit();
                r.weights.deinit();
                r.tokenizer.deinit();
            },
        }
        self.* = .none;
        _ = cuda.le5090_cuda_device_sync();
        sys.print("[router] Slot '{s}' VRAM & host resources released.\n", .{id});
    }
};

const JobKind = enum {
    chat,
    completions,
    preload,
    unload,
    config,
    preset,
    cache_clear,
};

const ProfileOverride = struct {
    has_mode: bool = false,
    mode: constants.QuantMode = .fp8,
    has_kv: bool = false,
    kv_format: constants.KVFormat = .q4,
    has_ctx: bool = false,
    ctx: u32 = 0,

    fn any(self: ProfileOverride) bool {
        return self.has_mode or self.has_kv or self.has_ctx;
    }
};

const Job = struct {
    valid: bool = false,
    kind: JobKind = .chat,
    cfd: c_int = -1,
    target_idx: usize = 0,
    has_target: bool = false,
    profile: ProfileOverride = .{},
    enqueued_epoch: i64 = 0,
    body: []u8 = &.{},
    req_model: [256]u8 = @splat(0),
    req_model_len: usize = 0,

    fn is_admin(self: *const Job) bool {
        return self.kind != .chat and self.kind != .completions;
    }

    fn model_slice(self: *const Job) ?[]const u8 {
        if (self.req_model_len == 0) return null;
        return self.req_model[0..self.req_model_len];
    }

    fn cleanup(self: *Job) void {
        if (self.body.len > 0) sys.free_slice(u8, self.body);
        if (self.cfd >= 0) _ = sys.close(self.cfd);
        self.* = .{};
    }
};

const RouterState = struct {
    mu: sys.PthreadMutex = .{},
    cond: sys.PthreadCond = .{},
    cfg: RouterConfig = .{},
    stats: [max_routes]RouteStats = @splat(.{}),
    started_epoch: i64 = 0,
    last_req_epoch: i64 = 0,
    last_active_idx: ?usize = null,
    hot_swaps_total: u64 = 0,
    dropped_disconnects: u64 = 0,
    vram_free_bytes: usize = 0,
    vram_total_bytes: usize = 0,
    busy: bool = false,
    queue: [max_queue_jobs]Job = @splat(.{}),
    queue_count: usize = 0,
    affinity_streak: u32 = 0,
    worker_done: bool = false,

    fn lock(self: *RouterState) void {
        _ = sys.pthread_mutex_lock(&self.mu);
    }

    fn unlock(self: *RouterState) void {
        _ = sys.pthread_mutex_unlock(&self.mu);
    }

    fn signal(self: *RouterState) void {
        _ = sys.pthread_cond_signal(&self.cond);
    }

    fn broadcast(self: *RouterState) void {
        _ = sys.pthread_cond_broadcast(&self.cond);
    }

    fn enqueue(self: *RouterState, job: Job) bool {
        self.lock();
        defer self.unlock();
        if (self.queue_count >= max_queue_jobs) return false;
        self.queue[self.queue_count] = job;
        self.queue_count += 1;
        self.signal();
        return true;
    }

    fn remove_at_locked(self: *RouterState, idx: usize) Job {
        const j = self.queue[idx];
        var i: usize = idx;
        while (i + 1 < self.queue_count) : (i += 1) {
            self.queue[i] = self.queue[i + 1];
        }
        self.queue_count -= 1;
        self.queue[self.queue_count] = .{};
        return j;
    }

    /// Pop next job with:
    /// 1) Admin jobs first (FIFO)
    /// 2) Client-disconnect pruning before touching GPU
    /// 3) Exclusive-mode Model-Affinity batching with anti-starvation aging
    /// 4) Co-Resident mode 0s-switch FIFO
    fn pop_next_job_locked(self: *RouterState, loaded_exclusive_idx: ?usize) ?Job {
        // Prune disconnected inference clients immediately
        var pi: usize = 0;
        while (pi < self.queue_count) {
            if (!self.queue[pi].is_admin() and is_fd_disconnected(self.queue[pi].cfd)) {
                var dropped = self.remove_at_locked(pi);
                dropped.cleanup();
                self.dropped_disconnects += 1;
                continue;
            }
            pi += 1;
        }
        if (self.queue_count == 0) return null;

        // 1. Admin jobs run first in FIFO order
        var i: usize = 0;
        while (i < self.queue_count) : (i += 1) {
            if (self.queue[i].is_admin()) {
                return self.remove_at_locked(i);
            }
        }

        // 2. Exclusive mode affinity scheduling with anti-starvation cap
        if (!self.cfg.co_resident) {
            if (loaded_exclusive_idx) |cur_idx| {
                const now = sys.epoch_seconds();
                var oldest_other_age: i64 = 0;
                var first_match: ?usize = null;
                var j: usize = 0;
                while (j < self.queue_count) : (j += 1) {
                    const qj = &self.queue[j];
                    const target = if (qj.has_target) qj.target_idx else cur_idx;
                    if (target == cur_idx) {
                        if (first_match == null) first_match = j;
                    } else {
                        const age = now - qj.enqueued_epoch;
                        if (age > oldest_other_age) oldest_other_age = age;
                    }
                }
                if (first_match) |mi| {
                    if (self.affinity_streak < max_affinity_streak and oldest_other_age < starvation_age_sec) {
                        self.affinity_streak += 1;
                        return self.remove_at_locked(mi);
                    }
                }
            }
        }

        // 3. FIFO fallback (and Co-Resident default)
        self.affinity_streak = 0;
        return self.remove_at_locked(0);
    }
};

fn is_fd_disconnected(cfd: c_int) bool {
    if (cfd < 0) return true;
    var pfd = [_]sys.PollFd{.{ .fd = cfd, .events = sys.POLLHUP | sys.POLLERR, .revents = 0 }};
    const rc = sys.poll(&pfd, 1, 0);
    if (rc > 0 and (pfd[0].revents & (sys.POLLHUP | sys.POLLERR)) != 0) return true;
    return false;
}

fn estimate_route_vram_bytes(r: *const RouteEntry) u64 {
    const kv_mult: u64 = switch (r.kv_format) {
        .q4 => 1,
        .fp8 => 2,
        .bf16 => 4,
    };
    const ctx_u64: u64 = r.ctx;
    if (r.arch == .inkling2) {
        const w = inkling2_weights_mod.Inkling2Weights.estimate_vram_bytes(r.embed_on_host, r.mode, r.offload_layers);
        const swa_b: u64 = switch (r.swa_kv_format) {
            .bf16 => 360 * 1024 * 1024,
            .fp8 => 190 * 1024 * 1024,
            .q4 => 110 * 1024 * 1024,
        };
        const glob_b: u64 = ctx_u64 * 11 * 1024 * kv_mult;
        return w + swa_b + glob_b + 600 * 1024 * 1024;
    } else if (r.arch == .raon1) {
        const is_nvfp4 = std.mem.indexOf(u8, r.model_dir, "nvfp4") != null;
        const w = raon1_weights_mod.Raon1Weights.estimate_vram_bytes_ex(r.embed_on_host, r.mode, is_nvfp4);
        const mla_b: u64 = ctx_u64 * 7 * 576 * (if (r.kv_format == .bf16) @as(u64, 2) else @as(u64, 1));
        return w + mla_b + 650 * 1024 * 1024;
    } else {
        const emb_host = r.embed_on_host or (r.ctx > 131072);
        const w = weights_mod.Qwen38Weights.estimate_vram_bytes(emb_host, r.offload_layers);
        const kv_b: u64 = ctx_u64 * 20 * 1024 * kv_mult;
        return w + kv_b + 750 * 1024 * 1024;
    }
}

fn refresh_vram_metrics(state: *RouterState) void {
    var free_b: usize = 0;
    var total_b: usize = 0;
    if (cuda.le5090_cuda_mem_get_info(&free_b, &total_b) == 0) {
        state.lock();
        state.vram_free_bytes = free_b;
        state.vram_total_bytes = total_b;
        state.unlock();
    }
}

fn sync_prefix_stats(state: *RouterState, slots: *[max_routes]LoadedSlot) void {
    state.lock();
    defer state.unlock();
    var i: usize = 0;
    while (i < state.cfg.route_count) : (i += 1) {
        state.stats[i].loaded = slots[i].is_loaded();
        switch (slots[i]) {
            .inkling2 => |*ink| {
                state.stats[i].prefix_cache_hits = ink.engine.prefix_cache_hits;
                state.stats[i].prefix_cache_misses = ink.engine.prefix_cache_misses;
                state.stats[i].prefix_cache_slots_used = ink.engine.prefix_cache_used_slots();
                state.stats[i].prefix_cache_slots_max = inkling2_engine_mod.prefix_checkpoints_max;
                state.stats[i].prefix_cache_host_mb = ink.engine.prefix_cache_host_bytes() / (1024 * 1024);
            },
            .qwen => |*q| {
                state.stats[i].prefix_cache_hits = q.engine.prefix_cache_hits;
                state.stats[i].prefix_cache_misses = q.engine.prefix_cache_misses;
                state.stats[i].prefix_cache_slots_used = q.engine.prefix_cache_slots_used();
                state.stats[i].prefix_cache_slots_max = engine_mod.prefix_max_slots;
                state.stats[i].prefix_cache_host_mb = q.engine.prefix_cache_host_bytes() / (1024 * 1024);
            },
            .raon1 => |*r| {
                state.stats[i].prefix_cache_hits = r.engine.prefix_cache_hits;
                state.stats[i].prefix_cache_misses = r.engine.prefix_cache_misses;
                state.stats[i].prefix_cache_slots_used = r.engine.prefix_cache_slots_used();
                state.stats[i].prefix_cache_slots_max = 8;
                state.stats[i].prefix_cache_host_mb = r.engine.prefix_cache_host_bytes() / (1024 * 1024);
            },
            .none => {
                state.stats[i].prefix_cache_slots_used = 0;
                state.stats[i].prefix_cache_slots_max = 0;
                state.stats[i].prefix_cache_host_mb = 0;
            },
        }
    }
}

fn unload_slot_tracked(state: *RouterState, slots: *[max_routes]LoadedSlot, idx: usize) void {
    if (!slots[idx].is_loaded()) return;
    state.lock();
    const id = state.cfg.routes[idx].id;
    state.unlock();

    slots[idx].unload(id);

    state.lock();
    state.stats[idx].loaded = false;
    state.stats[idx].prefix_cache_slots_used = 0;
    state.stats[idx].prefix_cache_host_mb = 0;
    if (state.last_active_idx) |la| {
        if (la == idx) {
            state.last_active_idx = null;
            var k: usize = 0;
            while (k < state.cfg.route_count) : (k += 1) {
                if (slots[k].is_loaded()) {
                    state.last_active_idx = k;
                    break;
                }
            }
        }
    }
    state.unlock();
    refresh_vram_metrics(state);
}

fn unload_all_slots(state: *RouterState, slots: *[max_routes]LoadedSlot) void {
    state.lock();
    const rc = state.cfg.route_count;
    state.unlock();
    var i: usize = 0;
    while (i < rc) : (i += 1) {
        if (slots[i].is_loaded()) unload_slot_tracked(state, slots, i);
    }
}

fn ensure_slot_loaded(state: *RouterState, slots: *[max_routes]LoadedSlot, target_idx: usize) bool {
    const now = sys.epoch_seconds();
    if (slots[target_idx].is_loaded()) {
        state.lock();
        state.stats[target_idx].last_used_epoch = now;
        state.last_active_idx = target_idx;
        state.unlock();
        return true;
    }

    state.lock();
    const co_res = state.cfg.co_resident;
    const rc = state.cfg.route_count;
    const r = state.cfg.routes[target_idx];
    state.unlock();

    // Exclusive mode: unload all other loaded slots first
    if (!co_res) {
        var unloaded_any = false;
        var i: usize = 0;
        while (i < rc) : (i += 1) {
            if (i != target_idx and slots[i].is_loaded()) {
                unload_slot_tracked(state, slots, i);
                unloaded_any = true;
            }
        }
        if (unloaded_any) {
            state.lock();
            state.hot_swaps_total += 1;
            state.unlock();
        }
    } else {
        // Co-Resident VRAM Pre-Flight Guard: evict LRU other slot if free VRAM is too tight!
        const est_need = estimate_route_vram_bytes(&r);
        var free_b: usize = 0;
        var total_b: usize = 0;
        if (cuda.le5090_cuda_mem_get_info(&free_b, &total_b) == 0) {
            const safety_margin: u64 = 512 * 1024 * 1024;
            while (@as(u64, free_b) < est_need + safety_margin) {
                // Find LRU loaded slot != target_idx
                var lru_idx: ?usize = null;
                var lru_ts: i64 = std.math.maxInt(i64);
                state.lock();
                var k: usize = 0;
                while (k < rc) : (k += 1) {
                    if (k != target_idx and slots[k].is_loaded() and state.stats[k].last_used_epoch < lru_ts) {
                        lru_ts = state.stats[k].last_used_epoch;
                        lru_idx = k;
                    }
                }
                state.unlock();
                if (lru_idx) |ev| {
                    sys.print(
                        "[router] VRAM guard: free={d:.2} GiB < est_need={d:.2} GiB; evicting LRU slot '{s}'\n",
                        .{
                            @as(f64, @floatFromInt(free_b)) / (1024.0 * 1024.0 * 1024.0),
                            @as(f64, @floatFromInt(est_need)) / (1024.0 * 1024.0 * 1024.0),
                            state.cfg.routes[ev].id,
                        },
                    );
                    unload_slot_tracked(state, slots, ev);
                    state.lock();
                    state.hot_swaps_total += 1;
                    state.unlock();
                    _ = cuda.le5090_cuda_mem_get_info(&free_b, &total_b);
                } else {
                    break;
                }
            }
        }
    }

    sys.print(
        "[router] Loading slot '{s}' (arch={s}, mode={s}, kv={s}, swa_kv={s}, ctx={d}, embed_host={s}, offload={d}L, ablation={s})...\n",
        .{
            r.id,
            arch_name(r.arch),
            r.mode.name(),
            r.kv_format.name(),
            r.swa_kv_format.name(),
            r.ctx,
            if (r.embed_on_host) "true" else "false",
            r.offload_layers,
            if (r.effective_ablation_path().len > 0) "ON" else "OFF",
        },
    );

    const t0 = sys.monotonic_ns();
    var ok = false;
    switch (r.arch) {
        .inkling2 => {
            slots[target_idx] = .{ .inkling2 = .{
                .tokenizer = .{},
                .weights = .{},
                .engine = .{},
                .vision = .{},
            } };
            var ink = &slots[target_idx].inkling2;
            if (!ink.tokenizer.load(r.model_dir)) {
                slots[target_idx] = .none;
            } else if (!ink.weights.load_with_offload(r.model_dir, r.embed_on_host, r.effective_ablation_path(), r.mode, r.offload_layers)) {
                ink.tokenizer.deinit();
                slots[target_idx] = .none;
            } else {
                ink.engine.init(&ink.weights, r.ctx, r.use_graphs, r.kv_format, r.swa_kv_format);
                ink.engine.use_mtp = r.use_mtp;
                ink.engine.mtp_k = r.mtp_k;
                ink.engine.enable_prefix_cache();
                ink.vision.init(r.model_dir);
                ok = true;
            }
        },
        .qwen38 => {
            slots[target_idx] = .{ .qwen = .{
                .tokenizer = .{},
                .weights = .{},
                .engine = .{},
                .vision = .{},
            } };
            var q = &slots[target_idx].qwen;
            const emb_host = r.embed_on_host or (r.ctx > 131072);
            if (!q.tokenizer.load(r.model_dir)) {
                slots[target_idx] = .none;
            } else if (!q.weights.load_with_offload(r.model_dir, emb_host, r.effective_ablation_path(), r.offload_layers)) {
                q.tokenizer.deinit();
                slots[target_idx] = .none;
            } else {
                q.engine.init(&q.weights, r.ctx, r.use_graphs, r.kv_format);
                q.engine.use_mtp = r.use_mtp;
                q.engine.mtp_k = r.mtp_k;
                q.vision.init(r.model_dir);
                ok = true;
            }
        },
        .raon1 => {
            slots[target_idx] = .{ .raon1 = .{
                .tokenizer = .{},
                .weights = .{},
                .engine = .{},
            } };
            var rn = &slots[target_idx].raon1;
            const rkv: constants.KVFormat = if (r.kv_format == .bf16) .bf16 else .fp8;
            if (!rn.tokenizer.load(r.model_dir)) {
                slots[target_idx] = .none;
            } else if (!rn.weights.load(r.model_dir, r.embed_on_host, "", r.mode)) {
                rn.tokenizer.deinit();
                slots[target_idx] = .none;
            } else {
                rn.engine.init(&rn.weights, r.ctx, r.use_graphs, rkv);
                rn.engine.use_mtp = r.use_mtp;
                rn.engine.set_reasoning_effort(r.effort);
                ok = true;
            }
        },
    }

    const ms = (sys.monotonic_ns() - t0) / 1_000_000;
    state.lock();
    if (ok) {
        state.stats[target_idx].loaded = true;
        state.stats[target_idx].load_count += 1;
        state.stats[target_idx].last_load_ms = ms;
        state.stats[target_idx].last_used_epoch = sys.epoch_seconds();
        state.last_active_idx = target_idx;
    } else {
        state.stats[target_idx].errors_total += 1;
    }
    state.unlock();
    sync_prefix_stats(state, slots);
    refresh_vram_metrics(state);
    return ok;
}

fn gpu_worker_main(arg: ?*anyopaque) callconv(.c) ?*anyopaque {
    const state: *RouterState = @ptrCast(@alignCast(arg.?));

    var ink_bufs = inkling2_server_mod.Buffers.init();
    defer ink_bufs.deinit();
    var qwen_bufs = server_mod.Buffers.init();
    defer qwen_bufs.deinit();

    var slots: [max_routes]LoadedSlot = @splat(.none);
    defer unload_all_slots(state, &slots);

    var req_counter: u64 = 1;
    refresh_vram_metrics(state);

    // Optional startup preload
    state.lock();
    const preload_id = state.cfg.preload_id;
    const co_res_boot = state.cfg.co_resident;
    const rc_boot = state.cfg.route_count;
    state.unlock();

    if (preload_id.len > 0) {
        if (std.ascii.eqlIgnoreCase(preload_id, "all")) {
            var i: usize = 0;
            while (i < rc_boot) : (i += 1) {
                _ = ensure_slot_loaded(state, &slots, i);
                if (!co_res_boot) break;
            }
        } else {
            var i: usize = 0;
            while (i < rc_boot) : (i += 1) {
                state.lock();
                const m = state.cfg.routes[i].matches(preload_id);
                state.unlock();
                if (m) {
                    _ = ensure_slot_loaded(state, &slots, i);
                    break;
                }
            }
        }
    }

    while (!g_stop.load(.acquire)) {
        state.lock();
        // Identify currently loaded slot if exclusive
        var loaded_ex_idx: ?usize = null;
        if (!state.cfg.co_resident) {
            var k: usize = 0;
            while (k < state.cfg.route_count) : (k += 1) {
                if (slots[k].is_loaded()) {
                    loaded_ex_idx = k;
                    break;
                }
            }
        }

        var job_opt = state.pop_next_job_locked(loaded_ex_idx);
        if (job_opt == null and !g_stop.load(.acquire)) {
            var ts: sys.Timespec = .{ .tv_sec = 0, .tv_nsec = 0 };
            _ = sys.clock_gettime(sys.CLOCK_REALTIME, &ts);
            ts.tv_sec += 2;
            _ = sys.pthread_cond_timedwait(&state.cond, &state.mu, &ts);
            job_opt = state.pop_next_job_locked(loaded_ex_idx);
        }
        if (job_opt != null) state.busy = true;
        state.unlock();

        if (job_opt == null) {
            // Periodic per-slot idle auto-unload & VRAM refresh
            state.lock();
            const idle_lim = state.cfg.idle_unload_sec;
            const rc = state.cfg.route_count;
            state.unlock();
            if (idle_lim > 0) {
                const now = sys.epoch_seconds();
                var si: usize = 0;
                while (si < rc) : (si += 1) {
                    if (!slots[si].is_loaded()) continue;
                    state.lock();
                    const idle_s = now - state.stats[si].last_used_epoch;
                    const rid = state.cfg.routes[si].id;
                    state.unlock();
                    if (idle_s >= idle_lim) {
                        sys.print("[router] Slot '{s}' idle for {d}s (>= {d}s), auto-unloading...\n", .{ rid, idle_s, idle_lim });
                        unload_slot_tracked(state, &slots, si);
                    }
                }
            }
            refresh_vram_metrics(state);
            continue;
        }

        var job = job_opt.?;
        defer {
            job.cleanup();
            state.lock();
            state.busy = false;
            state.unlock();
        }

        switch (job.kind) {
            .preload => {
                const t0 = sys.monotonic_ns();
                apply_profile_override(state, &slots, job.target_idx, job.profile);
                const ok = ensure_slot_loaded(state, &slots, job.target_idx);
                const ms = (sys.monotonic_ns() - t0) / 1_000_000;
                if (!ok) {
                    _ = inkling2_server_mod.send_http(job.cfd, "500 Internal Server Error", "application/json", "{\"error\":{\"message\":\"Failed to load requested model\"}}");
                } else {
                    var w = sys.BufWriter.init(ink_bufs.resp);
                    state.lock();
                    const rid = state.cfg.routes[job.target_idx].id;
                    state.unlock();
                    _ = w.put_fmt("{{\"status\":\"loaded\",\"model\":\"{s}\",\"load_ms\":{d}}}", .{ rid, ms });
                    _ = inkling2_server_mod.send_http(job.cfd, "200 OK", "application/json", w.slice());
                }
            },
            .unload => {
                if (job.has_target) {
                    unload_slot_tracked(state, &slots, job.target_idx);
                    var w = sys.BufWriter.init(ink_bufs.resp);
                    state.lock();
                    const rid = state.cfg.routes[job.target_idx].id;
                    state.unlock();
                    _ = w.put_fmt("{{\"status\":\"unloaded\",\"model\":\"{s}\"}}", .{rid});
                    _ = inkling2_server_mod.send_http(job.cfd, "200 OK", "application/json", w.slice());
                } else {
                    unload_all_slots(state, &slots);
                    _ = inkling2_server_mod.send_http(job.cfd, "200 OK", "application/json", "{\"status\":\"unloaded\",\"model\":\"all\"}");
                }
            },
            .cache_clear => {
                state.lock();
                const rc = state.cfg.route_count;
                state.unlock();
                var i: usize = 0;
                while (i < rc) : (i += 1) {
                    switch (slots[i]) {
                        .inkling2 => |*ink| ink.engine.clear_prefix_cache(),
                        .raon1 => |*rn| rn.engine.clear_prefix_cache(),
                        .qwen => |*q| q.engine.clear_prefix_cache(),
                        else => {},
                    }
                }
                sync_prefix_stats(state, &slots);
                _ = inkling2_server_mod.send_http(job.cfd, "200 OK", "application/json", "{\"status\":\"cleared\"}");
            },
            .config => {
                handle_config_job(state, &slots, job.body, job.cfd, ink_bufs.resp);
            },
            .preset => {
                handle_preset_job(state, &slots, job.body, job.cfd, ink_bufs.resp);
            },
            .chat, .completions => {
                const is_chat = (job.kind == .chat);
                const target_idx: usize = blk: {
                    if (job.has_target) break :blk job.target_idx;
                    state.lock();
                    const la = state.last_active_idx orelse 0;
                    state.unlock();
                    break :blk la;
                };

                const req_start_ns = sys.monotonic_ns();
                apply_profile_override(state, &slots, target_idx, job.profile);
                if (!ensure_slot_loaded(state, &slots, target_idx)) {
                    _ = inkling2_server_mod.send_http(job.cfd, "500 Internal Server Error", "application/json", "{\"error\":{\"message\":\"Failed to load requested model\"}}");
                    continue;
                }

                state.lock();
                state.last_req_epoch = sys.epoch_seconds();
                state.stats[target_idx].requests_total += 1;
                state.stats[target_idx].last_used_epoch = state.last_req_epoch;
                const r = state.cfg.routes[target_idx];
                const cfg_host = state.cfg.host;
                const cfg_port = state.cfg.port;
                const cfg_api_key = state.cfg.api_key;
                state.unlock();

                const scfg: server_mod.QwenServerConfig = .{
                    .host = cfg_host,
                    .port = cfg_port,
                    .model_name = job.model_slice() orelse r.id,
                    .api_key = cfg_api_key,
                    .default_effort = r.effort,
                    .default_temperature = r.temperature,
                    .default_top_p = r.top_p,
                    .default_top_k = r.top_k,
                    .context_tokens_max = r.ctx,
                    .raw_thinking = r.raw_thinking,
                };

                switch (slots[target_idx]) {
                    .inkling2 => |*ink| {
                        // Apply live runtime-tunable MTP flags without requiring reload
                        ink.engine.use_mtp = r.use_mtp;
                        ink.engine.mtp_k = r.mtp_k;
                        if (is_chat) {
                            inkling2_server_mod.handle_chat_body(job.cfd, job.body, &ink.engine, &ink.tokenizer, &ink.vision, scfg, &ink_bufs, &req_counter);
                        } else {
                            inkling2_server_mod.handle_completions_body(job.cfd, job.body, &ink.engine, &ink.tokenizer, scfg, &ink_bufs, &req_counter);
                        }
                    },
                    .qwen => |*q| {
                        q.engine.use_mtp = r.use_mtp;
                        q.engine.mtp_k = r.mtp_k;
                        if (is_chat) {
                            server_mod.handle_chat_body(job.cfd, job.body, &q.engine, &q.tokenizer, &q.vision, scfg, &qwen_bufs);
                        } else {
                            server_mod.handle_completions_body(job.cfd, job.body, &q.engine, &q.tokenizer, scfg, &qwen_bufs);
                        }
                    },
                    .raon1 => |*rn| {
                        rn.engine.use_mtp = r.use_mtp;
                        if (is_chat) {
                            raon1_server_mod.handle_chat_body(job.cfd, job.body, &rn.engine, &rn.tokenizer, scfg, &qwen_bufs);
                        } else {
                            raon1_server_mod.handle_completions_body(job.cfd, job.body, &rn.engine, &rn.tokenizer, scfg, &qwen_bufs);
                        }
                    },
                    .none => {},
                }

                const dur_ms = (sys.monotonic_ns() - req_start_ns) / 1_000_000;
                state.lock();
                state.stats[target_idx].total_request_ms += dur_ms;
                state.stats[target_idx].last_used_epoch = sys.epoch_seconds();
                state.last_req_epoch = state.stats[target_idx].last_used_epoch;
                state.unlock();
                sync_prefix_stats(state, &slots);
            },
        }
    }

    // Drain any queued jobs on shutdown so no sockets/buffers leak
    state.lock();
    while (state.queue_count > 0) {
        var j = state.remove_at_locked(0);
        j.cleanup();
    }
    state.worker_done = true;
    state.unlock();
    return null;
}

fn canonical_effort(v: []const u8) ?[]const u8 {
    if (std.ascii.eqlIgnoreCase(v, "none")) return "none";
    if (std.ascii.eqlIgnoreCase(v, "minimal")) return "minimal";
    if (std.ascii.eqlIgnoreCase(v, "low")) return "low";
    if (std.ascii.eqlIgnoreCase(v, "medium")) return "medium";
    if (std.ascii.eqlIgnoreCase(v, "high")) return "high";
    if (std.ascii.eqlIgnoreCase(v, "xhigh")) return "xhigh";
    if (std.ascii.eqlIgnoreCase(v, "max")) return "max";
    return null;
}

fn handle_config_job(state: *RouterState, slots: *[max_routes]LoadedSlot, body: []const u8, cfd: c_int, resp_buf: []u8) void {
    var model_buf: [256]u8 = undefined;
    var str_buf: [64]u8 = undefined;
    const req_model = extract_json_string(body, "model", &model_buf);
    const reload_flag = extract_json_bool(body, "reload") orelse false;

    state.lock();
    if (extract_json_bool(body, "co_resident")) |cr| {
        state.cfg.co_resident = cr;
    }
    if (extract_json_u64(body, "idle_unload_seconds")) |iu| {
        state.cfg.idle_unload_sec = @intCast(@min(iu, 86400 * 7));
    }

    var target_idx_opt: ?usize = null;
    // Capture old weight-affecting values before applying changes
    var old_mode: constants.QuantMode = .fp8;
    var old_ctx: u32 = 0;
    var old_embed: bool = false;
    var old_offload: u32 = 0;
    var old_ablation: bool = false;
    if (req_model) |m| {
        var i: usize = 0;
        while (i < state.cfg.route_count) : (i += 1) {
            if (state.cfg.routes[i].matches(m)) {
                target_idx_opt = i;
                break;
            }
        }
        if (target_idx_opt == null) {
            state.unlock();
            _ = inkling2_server_mod.send_http(cfd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"Unknown model in config update\"}}");
            return;
        }
        var r = &state.cfg.routes[target_idx_opt.?];
        old_mode = r.mode;
        old_ctx = r.ctx;
        old_embed = r.embed_on_host;
        old_offload = r.offload_layers;
        old_ablation = r.ablation_enabled;
        if (extract_json_string(body, "mode", &str_buf)) |v| {
            if (std.mem.eql(u8, v, "exact")) r.mode = .exact else if (std.mem.eql(u8, v, "fp8")) r.mode = .fp8;
        }
        if (extract_json_string(body, "kv", &str_buf)) |v| {
            if (std.mem.eql(u8, v, "bf16")) r.kv_format = .bf16 else if (std.mem.eql(u8, v, "fp8")) r.kv_format = .fp8 else if (std.mem.eql(u8, v, "q4")) r.kv_format = .q4;
        }
        if (extract_json_string(body, "swa_kv", &str_buf)) |v| {
            if (std.mem.eql(u8, v, "bf16")) r.swa_kv_format = .bf16 else if (std.mem.eql(u8, v, "fp8")) r.swa_kv_format = .fp8 else if (std.mem.eql(u8, v, "q4")) r.swa_kv_format = .q4;
        }
        if (extract_json_u64(body, "ctx")) |cv| {
            r.ctx = @intCast(@max(4096, @min(cv, 524288)));
        }
        if (extract_json_bool(body, "embed_on_host")) |b| r.embed_on_host = b;
        if (extract_json_u64(body, "offload_layers")) |ov| {
            const cap: u64 = switch (r.arch) {
                .inkling2 => inkling2_weights_mod.physical_layers,
                .qwen38 => weights_mod.layer_count,
                .raon1 => 0,
            };
            r.offload_layers = @intCast(@min(ov, cap));
        }
        if (extract_json_bool(body, "use_mtp")) |b| r.use_mtp = b;
        if (extract_json_u64(body, "mtp_k")) |mv| {
            r.mtp_k = @intCast(@min(mv, 8));
            if (mv == 0) r.use_mtp = false;
        }
        if (extract_json_string(body, "effort", &str_buf)) |ev| {
            if (canonical_effort(ev)) |ce| r.effort = ce;
        }
        if (extract_json_f64(body, "temperature")) |tv| {
            r.temperature = @floatCast(@max(0.0, @min(tv, 2.0)));
        }
        if (extract_json_f64(body, "top_p")) |pv| {
            r.top_p = @floatCast(@max(0.05, @min(pv, 1.0)));
        }
        if (extract_json_u64(body, "top_k")) |kv| {
            r.top_k = @intCast(@min(kv, 500));
        }
        if (extract_json_bool(body, "ablation_enabled")) |b| r.ablation_enabled = b;
    }
    const co_res_now = state.cfg.co_resident;
    const rc = state.cfg.route_count;
    state.unlock();

    // If switching co_resident OFF while >1 slots are loaded, keep only last_active_idx
    if (!co_res_now) {
        state.lock();
        const keep = state.last_active_idx orelse 0;
        state.unlock();
        var i: usize = 0;
        while (i < rc) : (i += 1) {
            if (i != keep and slots[i].is_loaded()) unload_slot_tracked(state, slots, i);
        }
    }

    if (target_idx_opt) |ti| {
        if (reload_flag) {
            // Check if only kv_format/ctx changed (weight-affecting config unchanged)
            state.lock();
            const r = &state.cfg.routes[ti];
            const mode_changed = (r.mode != old_mode);
            const embed_changed = (r.embed_on_host != old_embed);
            const offload_changed = (r.offload_layers != old_offload);
            const ablation_changed = (r.ablation_enabled != old_ablation);
            const new_kv = r.kv_format;
            const new_ctx = r.ctx;
            const new_embed = r.embed_on_host;
            const arch = r.arch;
            state.unlock();

            const only_kv_ctx_changed = !mode_changed and !embed_changed and !offload_changed and !ablation_changed;
            var embed_flip = false;
            if (arch == .qwen38) {
                const old_emb = old_embed or (old_ctx > 131072);
                const new_emb = new_embed or (new_ctx > 131072);
                embed_flip = (old_emb != new_emb);
            }

            if (only_kv_ctx_changed and !embed_flip and slots[ti].is_loaded()) {
                reinit_slot_engine(state, slots, ti, new_kv, new_ctx);
            } else {
                unload_slot_tracked(state, slots, ti);
                if (!ensure_slot_loaded(state, slots, ti)) {
                    _ = inkling2_server_mod.send_http(cfd, "500 Internal Server Error", "application/json", "{\"error\":{\"message\":\"Config saved but model reload failed\"}}");
                    return;
                }
            }
        }
    }

    var w = sys.BufWriter.init(resp_buf);
    _ = w.put_fmt("{{\"status\":\"ok\",\"co_resident\":{s},\"reloaded\":{s}}}", .{
        if (co_res_now) "true" else "false",
        if (reload_flag and target_idx_opt != null) "true" else "false",
    });
    _ = inkling2_server_mod.send_http(cfd, "200 OK", "application/json", w.slice());
}

fn handle_preset_job(state: *RouterState, slots: *[max_routes]LoadedSlot, body: []const u8, cfd: c_int, resp_buf: []u8) void {
    var pbuf: [64]u8 = undefined;
    const preset = extract_json_string(body, "preset", &pbuf) orelse "";
    const load_all = extract_json_bool(body, "load_all") orelse false;

    const is_dual = std.mem.eql(u8, preset, "dual_simultaneous");
    const is_ex = std.mem.eql(u8, preset, "exclusive_max");
    if (!is_dual and !is_ex) {
        _ = inkling2_server_mod.send_http(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"Unknown preset (use exclusive_max or dual_simultaneous)\"}}");
        return;
    }

    // Unload existing slots cleanly before re-configuring memory profiles
    unload_all_slots(state, slots);

    state.lock();
    state.cfg.co_resident = is_dual;
    const rc = state.cfg.route_count;
    var i: usize = 0;
    while (i < rc) : (i += 1) {
        var r = &state.cfg.routes[i];
        if (is_dual) {
            if (r.arch == .inkling2) {
                // ~12.1 GiB VRAM: embed on host (-0.86G) + 5 MoE layers on host (-4.58G) + 32K Hybrid SWA-BF16/Global-Q4 KV
                r.mode = .fp8;
                r.kv_format = .q4;
                r.swa_kv_format = .bf16;
                r.ctx = 32768;
                r.embed_on_host = true;
                r.offload_layers = 5;
            } else if (r.arch == .raon1) {
                const is_nvfp4 = std.mem.indexOf(u8, r.model_dir, "nvfp4") != null;
                r.mode = .fp8;
                r.kv_format = .fp8;
                r.ctx = if (is_nvfp4) 131072 else 131072;
                r.embed_on_host = true;
                r.offload_layers = 0;
            } else {
                // ~13.3 GiB VRAM: embed on host (-2.59G) + 28 NVFP4 MLP layers on host (-3.78G) + 32K Q4 KV
                // Combined ~25.4 GiB -> leaves ~2.1+ GiB free VRAM headroom on RTX 5090 with BOTH models resident!
                r.mode = .exact;
                r.kv_format = .q4;
                r.ctx = 32768;
                r.embed_on_host = true;
                r.offload_layers = 28;
            }
        } else {
            if (r.arch == .inkling2) {
                r.mode = .fp8;
                r.kv_format = .q4;
                r.swa_kv_format = .bf16;
                r.ctx = 524288;
                r.embed_on_host = false;
                r.offload_layers = 0;
            } else if (r.arch == .raon1) {
                const is_nvfp4 = std.mem.indexOf(u8, r.model_dir, "nvfp4") != null;
                r.mode = .fp8;
                r.kv_format = .fp8;
                r.ctx = if (is_nvfp4) 262144 else 131072;
                r.embed_on_host = !is_nvfp4;
                r.offload_layers = 0;
            } else {
                r.mode = .exact;
                r.kv_format = .q4;
                r.ctx = 262144;
                r.embed_on_host = true;
                r.offload_layers = 0;
            }
        }
    }
    state.unlock();

    var loaded_cnt: usize = 0;
    if (load_all) {
        var li: usize = 0;
        while (li < rc) : (li += 1) {
            state.lock();
            const arch_li = state.cfg.routes[li].arch;
            state.unlock();
            if (is_dual and arch_li == .raon1) continue;
            if (ensure_slot_loaded(state, slots, li)) loaded_cnt += 1;
            if (!is_dual) break;
        }
    }

    var w = sys.BufWriter.init(resp_buf);
    _ = w.put_fmt("{{\"status\":\"ok\",\"preset\":\"{s}\",\"co_resident\":{s},\"loaded_count\":{d}}}", .{
        preset,
        if (is_dual) "true" else "false",
        loaded_cnt,
    });
    _ = inkling2_server_mod.send_http(cfd, "200 OK", "application/json", w.slice());
}

fn write_status_or_metrics_json(state: *RouterState, resp_buf: []u8, include_metrics: bool) []const u8 {
    state.lock();
    defer state.unlock();

    var w = sys.BufWriter.init(resp_buf);
    const active_id: []const u8 = if (state.last_active_idx) |idx|
        (if (idx < state.cfg.route_count and state.stats[idx].loaded) state.cfg.routes[idx].id else "")
    else
        "";
    const now = sys.epoch_seconds();
    const idle_s: i64 = @max(0, now - state.last_req_epoch);
    const uptime_s: i64 = @max(0, now - state.started_epoch);
    const vram_total_mb: u64 = state.vram_total_bytes / (1024 * 1024);
    const vram_free_mb: u64 = state.vram_free_bytes / (1024 * 1024);
    const vram_used_mb: u64 = if (vram_total_mb >= vram_free_mb) vram_total_mb - vram_free_mb else 0;

    var loaded_count: usize = 0;
    var ci: usize = 0;
    while (ci < state.cfg.route_count) : (ci += 1) {
        if (state.stats[ci].loaded) loaded_count += 1;
    }

    _ = w.put_fmt(
        "{{\"active_model\":\"{s}\",\"loaded_count\":{d},\"co_resident\":{s},\"busy\":{s},\"queue_depth\":{d},\"dropped_disconnects\":{d},\"idle_seconds\":{d},\"idle_unload_seconds\":{d},\"uptime_seconds\":{d},\"hot_swaps_total\":{d},\"vram_used_mb\":{d},\"vram_free_mb\":{d},\"vram_total_mb\":{d},\"routes\":[",
        .{
            active_id,
            loaded_count,
            if (state.cfg.co_resident) "true" else "false",
            if (state.busy) "true" else "false",
            state.queue_count,
            state.dropped_disconnects,
            idle_s,
            state.cfg.idle_unload_sec,
            uptime_s,
            state.hot_swaps_total,
            vram_used_mb,
            vram_free_mb,
            vram_total_mb,
        },
    );

    var i: usize = 0;
    while (i < state.cfg.route_count) : (i += 1) {
        if (i > 0) _ = w.put_byte(',');
        const r = &state.cfg.routes[i];
        const st = state.stats[i];
        const avg_ms: u64 = if (st.requests_total > 0) st.total_request_ms / st.requests_total else 0;
        _ = w.put_fmt(
            "{{\"id\":\"{s}\",\"arch\":\"{s}\",\"mode\":\"{s}\",\"kv\":\"{s}\",\"swa_kv\":\"{s}\",\"ctx\":{d},\"embed_on_host\":{s},\"offload_layers\":{d},\"use_mtp\":{s},\"mtp_k\":{d},\"effort\":\"{s}\",\"temperature\":{d:.2},\"top_p\":{d:.2},\"top_k\":{d},\"ablation_enabled\":{s},\"has_ablation_file\":{s},\"loaded\":{s},\"aliases\":[",
            .{
                r.id,
                arch_name(r.arch),
                r.mode.name(),
                r.kv_format.name(),
                r.swa_kv_format.name(),
                r.ctx,
                if (r.embed_on_host) "true" else "false",
                r.offload_layers,
                if (r.use_mtp) "true" else "false",
                r.mtp_k,
                r.effort,
                r.temperature,
                r.top_p,
                r.top_k,
                if (r.ablation_enabled) "true" else "false",
                if (r.ablation_path.len > 0) "true" else "false",
                if (st.loaded) "true" else "false",
            },
        );
        for (r.aliases[0..r.alias_count], 0..) |al, j| {
            if (j > 0) _ = w.put_byte(',');
            _ = w.put_fmt("\"{s}\"", .{al});
        }
        if (include_metrics) {
            _ = w.put_fmt(
                "],\"requests_total\":{d},\"errors_total\":{d},\"load_count\":{d},\"last_load_ms\":{d},\"avg_request_ms\":{d},\"prefix_cache_hits\":{d},\"prefix_cache_misses\":{d},\"prefix_cache_slots_used\":{d},\"prefix_cache_slots_max\":{d},\"prefix_cache_host_mb\":{d}}}",
                .{
                    st.requests_total,
                    st.errors_total,
                    st.load_count,
                    st.last_load_ms,
                    avg_ms,
                    st.prefix_cache_hits,
                    st.prefix_cache_misses,
                    st.prefix_cache_slots_used,
                    st.prefix_cache_slots_max,
                    st.prefix_cache_host_mb,
                },
            );
        } else {
            _ = w.put_slice("]}");
        }
    }
    _ = w.put_slice("]}");
    return w.slice();
}

fn file_exists(path: []const u8) bool {
    var pz: [1024]u8 = undefined;
    if (path.len >= pz.len) return false;
    @memcpy(pz[0..path.len], path);
    pz[path.len] = 0;
    const fd = sys.open(@ptrCast(pz[0..path.len :0]), sys.O_RDONLY);
    if (fd < 0) return false;
    _ = sys.close(fd);
    return true;
}

pub fn detect_arch(model_dir: []const u8) ModelArch {
    var pbuf: [1024]u8 = undefined;
    const pz = sys.join_path_z(&pbuf, model_dir, "/config.json");
    const fd = sys.open(pz, sys.O_RDONLY);
    if (fd < 0) return .qwen38;
    defer _ = sys.close(fd);
    var buf: [8192]u8 = undefined;
    const n = sys.read(fd, &buf, buf.len);
    if (n <= 0) return .qwen38;
    const slice = buf[0..@intCast(n)];
    if (std.mem.indexOf(u8, slice, "\"inkling2_loop\"") != null) return .inkling2;
    if (std.mem.indexOf(u8, slice, "\"raon1_mini\"") != null) return .raon1;
    return .qwen38;
}

/// Parses `--route id=dir|mode=fp8|kv=q4|swa-kv=bf16|ctx=262144|offload=0|embed_host=0|ablation=/path|effort=medium|temp=0.7|mtp=4|aliases=a,b`
pub fn parse_route_spec(spec: []const u8) ?RouteEntry {
    var r: RouteEntry = .{};
    var it = std.mem.splitScalar(u8, spec, '|');
    var first = true;
    while (it.next()) |part| {
        const eq = std.mem.indexOfScalar(u8, part, '=') orelse continue;
        const k = part[0..eq];
        const v = part[eq + 1 ..];
        if (first) {
            r.id = k;
            r.model_dir = v;
            r.arch = detect_arch(v);
            r.mode = if (r.arch == .qwen38) .exact else .fp8;
            r.mtp_k = if (r.arch == .qwen38) 4 else 7;
            if (r.arch == .raon1) {
                r.kv_format = .fp8;
                r.ctx = 131072;
                r.effort = "high";
                r.embed_on_host = true;
            }
            first = false;
            continue;
        }
        if (std.mem.eql(u8, k, "mode")) {
            r.mode = if (std.mem.eql(u8, v, "exact")) .exact else .fp8;
        } else if (std.mem.eql(u8, k, "kv")) {
            if (std.mem.eql(u8, v, "bf16")) r.kv_format = .bf16 else if (std.mem.eql(u8, v, "fp8")) r.kv_format = .fp8 else r.kv_format = .q4;
        } else if (std.mem.eql(u8, k, "swa-kv") or std.mem.eql(u8, k, "swa_kv")) {
            if (std.mem.eql(u8, v, "bf16")) r.swa_kv_format = .bf16 else if (std.mem.eql(u8, v, "fp8")) r.swa_kv_format = .fp8 else if (std.mem.eql(u8, v, "q4")) r.swa_kv_format = .q4 else r.swa_kv_format = .bf16;
        } else if (std.mem.eql(u8, k, "ctx")) {
            r.ctx = std.fmt.parseInt(u32, v, 10) catch r.ctx;
        } else if (std.mem.eql(u8, k, "offload") or std.mem.eql(u8, k, "offload_layers")) {
            r.offload_layers = std.fmt.parseInt(u32, v, 10) catch r.offload_layers;
        } else if (std.mem.eql(u8, k, "ablation")) {
            r.ablation_path = v;
            r.ablation_enabled = v.len > 0;
        } else if (std.mem.eql(u8, k, "effort")) {
            if (canonical_effort(v)) |ce| r.effort = ce;
        } else if (std.mem.eql(u8, k, "temp")) {
            r.temperature = std.fmt.parseFloat(f32, v) catch r.temperature;
        } else if (std.mem.eql(u8, k, "mtp")) {
            const m = std.fmt.parseInt(u32, v, 10) catch r.mtp_k;
            if (m == 0) {
                r.use_mtp = false;
            } else {
                r.use_mtp = true;
                r.mtp_k = m;
            }
        } else if (std.mem.eql(u8, k, "embed_host")) {
            r.embed_on_host = std.mem.eql(u8, v, "1") or std.mem.eql(u8, v, "true");
        } else if (std.mem.eql(u8, k, "aliases")) {
            var ait = std.mem.splitScalar(u8, v, ',');
            while (ait.next()) |al| {
                if (al.len > 0 and r.alias_count < max_aliases) {
                    r.aliases[r.alias_count] = al;
                    r.alias_count += 1;
                }
            }
        }
    }
    if (r.id.len == 0 or r.model_dir.len == 0) return null;
    return r;
}

pub fn auto_discover_routes(cfg: *RouterConfig) void {
    const dual = cfg.co_resident;
    if (file_exists("/opt/models/inkling-2-mini/config.json") and cfg.route_count < max_routes) {
        var r: RouteEntry = .{
            .id = "inkling-2-mini",
            .model_dir = "/opt/models/inkling-2-mini",
            .arch = .inkling2,
            .mode = .fp8,
            .kv_format = .q4,
            .swa_kv_format = .bf16,
            .ctx = if (dual) 32768 else 524288,
            .effort = "high",
            .temperature = 1.0,
            .top_k = 0,
            .mtp_k = 7,
            .embed_on_host = dual,
            .offload_layers = if (dual) 5 else 0,
        };
        if (file_exists("/opt/models/inkling-2-mini/inkling-2-mini-abliterated.safetensors")) {
            r.ablation_path = "/opt/models/inkling-2-mini/inkling-2-mini-abliterated.safetensors";
        } else if (file_exists("/opt/models/inkling-2-mini/ablation_48l.safetensors")) {
            r.ablation_path = "/opt/models/inkling-2-mini/ablation_48l.safetensors";
        }
        r.ablation_enabled = r.ablation_path.len > 0;
        r.aliases[0] = "inkling2-engine5090";
        r.aliases[1] = "inkling-2-mini-abliterated";
        r.aliases[2] = "inkling-2-mini-fp8";
        r.aliases[3] = "inkling2";
        r.aliases[4] = "inkling-2-mini-quality";
        r.alias_count = 5;
        cfg.routes[cfg.route_count] = r;
        cfg.route_count += 1;
    }
    if (file_exists("/opt/models/qwen38-27b-nvfp4/config.json") and cfg.route_count < max_routes) {
        // KV for q4 is reserved for the whole ctx up front (~20 KiB/token, 6.18 GiB at 262144 vs
        // 2.19 GiB at 65536), and on WSL2 it is shared with the Windows desktop. LE5090_QWEN38_CTX
        // tunes the default without losing the rest of this route (a hand-written --route replaces
        // the built-in table and drops both the ablation and every other model).
        const qwen38_ctx: u32 = if (dual) 32768 else blk: {
            const e = std.c.getenv("LE5090_QWEN38_CTX") orelse break :blk 262144;
            const v = std.fmt.parseInt(u32, std.mem.span(e), 10) catch break :blk 262144;
            break :blk @max(4096, @min(v, 524288));
        };
        var r: RouteEntry = .{
            .id = "qwen3.8-27b",
            .model_dir = "/opt/models/qwen38-27b-nvfp4",
            .arch = .qwen38,
            .mode = .exact,
            .kv_format = .q4,
            .ctx = qwen38_ctx,
            .effort = "medium",
            .temperature = 1.0,
            .mtp_k = 4,
            .embed_on_host = true,
            .offload_layers = if (dual) 28 else 0,
        };
        if (file_exists("/opt/models/qwen38-27b-nvfp4/qwen38-27b-ablation.safetensors")) {
            r.ablation_path = "/opt/models/qwen38-27b-nvfp4/qwen38-27b-ablation.safetensors";
        } else if (file_exists("/opt/models/qwen38-27b-nvfp4/ablation.safetensors")) {
            r.ablation_path = "/opt/models/qwen38-27b-nvfp4/ablation.safetensors";
        }
        r.ablation_enabled = r.ablation_path.len > 0;
        r.aliases[0] = "qwen38-engine5090";
        r.aliases[1] = "qwen3.8-27b-abliterated";
        r.aliases[2] = "qwen3.8-27b-nvfp4";
        r.aliases[3] = "qwen38";
        r.alias_count = 4;
        cfg.routes[cfg.route_count] = r;
        cfg.route_count += 1;
    }
    if (file_exists("/opt/models/raon-1-mini/config.json") and cfg.route_count < max_routes) {
        var r: RouteEntry = .{
            .id = "raon-1-mini",
            .model_dir = "/opt/models/raon-1-mini",
            .arch = .raon1,
            .mode = .fp8,
            .kv_format = .fp8,
            .ctx = 131072,
            .effort = "medium",
            .temperature = 1.0,
            .mtp_k = 7,
            .embed_on_host = true,
            .offload_layers = 0,
            .ablation_enabled = false,
        };
        r.aliases[0] = "raon1-engine5090";
        r.aliases[1] = "raon1";
        r.aliases[2] = "raon-1";
        r.aliases[3] = "raon";
        r.alias_count = 4;
        cfg.routes[cfg.route_count] = r;
        cfg.route_count += 1;
    }
    if (file_exists("/opt/models/raon-1-mini-nvfp4/config.json") and cfg.route_count < max_routes) {
        var r: RouteEntry = .{
            .id = "raon-1-mini-nvfp4",
            .model_dir = "/opt/models/raon-1-mini-nvfp4",
            .arch = .raon1,
            .mode = .fp8,
            .kv_format = .fp8,
            .ctx = 262144,
            .effort = "high",
            .temperature = 1.0,
            .mtp_k = 7,
            .embed_on_host = false,
            .offload_layers = 0,
            .ablation_enabled = false,
        };
        r.aliases[0] = "raon1-nvfp4-engine5090";
        r.aliases[1] = "raon1-nvfp4";
        r.aliases[2] = "raon-nvfp4";
        r.aliases[3] = "raon-1-nvfp4";
        r.alias_count = 4;
        cfg.routes[cfg.route_count] = r;
        cfg.route_count += 1;
    }
}

pub fn run_router_server(cfg_in: RouterConfig) u8 {
    var state: RouterState = .{
        .cfg = cfg_in,
        .started_epoch = sys.epoch_seconds(),
        .last_req_epoch = sys.epoch_seconds(),
    };
    if (state.cfg.route_count == 0) auto_discover_routes(&state.cfg);
    if (state.cfg.route_count == 0) {
        sys.eprint("[router] No routes configured and no models found under /opt/models/\n", .{});
        return 1;
    }

    _ = sys.pthread_mutex_init(&state.mu, null);
    _ = sys.pthread_cond_init(&state.cond, null);
    defer {
        _ = sys.pthread_cond_destroy(&state.cond);
        _ = sys.pthread_mutex_destroy(&state.mu);
    }

    _ = sys.signal(sys.SIGPIPE, sys.SIG_IGN);
    sys.set_signal_handler(sys.SIGINT, handle_sig);
    sys.set_signal_handler(sys.SIGTERM, handle_sig);

    const lfd = sys.socket(sys.AF_INET, sys.SOCK_STREAM, 0);
    if (lfd < 0) return 1;
    var reuse: i32 = 1;
    _ = sys.setsockopt(lfd, sys.SOL_SOCKET, sys.SO_REUSEADDR, @ptrCast(&reuse), @sizeOf(i32));

    var addr: sys.SockaddrIn = .{
        .sin_family = sys.AF_INET,
        .sin_port = sys.htons(state.cfg.port),
        .sin_addr = 0,
    };
    if (!std.mem.eql(u8, state.cfg.host, "0.0.0.0")) {
        var hz: [128]u8 = undefined;
        @memcpy(hz[0..state.cfg.host.len], state.cfg.host);
        hz[state.cfg.host.len] = 0;
        if (sys.inet_pton(sys.AF_INET, @ptrCast(&hz), &addr.sin_addr) != 1) {
            _ = sys.close(lfd);
            return 1;
        }
    }
    if (sys.bind(lfd, &addr, @sizeOf(sys.SockaddrIn)) < 0) {
        sys.eprint("[router] Failed to bind {s}:{d}\n", .{ state.cfg.host, state.cfg.port });
        _ = sys.close(lfd);
        return 1;
    }
    if (sys.listen(lfd, 64) < 0) {
        _ = sys.close(lfd);
        return 1;
    }
    g_lfd.store(lfd, .release);

    // Spawn dedicated GPU worker thread (all CUDA work isolated here!)
    var worker_tid: sys.PthreadT = 0;
    if (sys.pthread_create(&worker_tid, null, gpu_worker_main, @ptrCast(&state)) != 0) {
        sys.eprint("[router] Failed to spawn GPU worker thread\n", .{});
        _ = sys.close(lfd);
        return 1;
    }

    // Control-plane read/response buffers (used ONLY by accept thread)
    const ctrl_req_buf = sys.alloc_zeroed(u8, 32 * 1024 * 1024);
    defer sys.free_slice(u8, ctrl_req_buf);
    const ctrl_resp_buf = sys.alloc_zeroed(u8, 256 * 1024);
    defer sys.free_slice(u8, ctrl_resp_buf);

    sys.print(
        "[router] Built-In Multi-Model Router (2-Plane Non-Blocking + Co-Resident) listening on http://{s}:{d}/v1 (UI: http://{s}:{d}/ui, {d} routes, mode={s}, idle_unload={d}s)\n",
        .{
            state.cfg.host,
            state.cfg.port,
            state.cfg.host,
            state.cfg.port,
            state.cfg.route_count,
            if (state.cfg.co_resident) "co-resident" else "exclusive",
            state.cfg.idle_unload_sec,
        },
    );
    var ri: usize = 0;
    while (ri < state.cfg.route_count) : (ri += 1) {
        const r = &state.cfg.routes[ri];
        sys.print("  - route '{s}' -> {s} ({s}, mode={s}, kv={s}, swa_kv={s}, ctx={d}, offload={d}L)\n", .{
            r.id, r.model_dir, arch_name(r.arch), r.mode.name(), r.kv_format.name(), r.swa_kv_format.name(), r.ctx, r.offload_layers,
        });
    }

    const sock_timeout: sys.Timeval = .{ .tv_sec = 30, .tv_usec = 0 };

    while (!g_stop.load(.acquire)) {
        var pfd = [_]sys.PollFd{.{ .fd = lfd, .events = sys.POLLIN, .revents = 0 }};
        const prc = sys.poll(&pfd, 1, 2000);
        if (prc <= 0) {
            if (g_stop.load(.acquire)) break;
            continue;
        }

        const cfd = sys.accept(lfd, null, null);
        if (cfd < 0) {
            if (g_stop.load(.acquire)) break;
            continue;
        }

        var nodelay: i32 = 1;
        _ = sys.setsockopt(cfd, sys.IPPROTO_TCP, sys.TCP_NODELAY, @ptrCast(&nodelay), @sizeOf(i32));
        _ = sys.setsockopt(cfd, sys.SOL_SOCKET, sys.SO_RCVTIMEO, @ptrCast(&sock_timeout), @sizeOf(sys.Timeval));
        _ = sys.setsockopt(cfd, sys.SOL_SOCKET, sys.SO_SNDTIMEO, @ptrCast(&sock_timeout), @sizeOf(sys.Timeval));

        const req = inkling2_server_mod.read_http_request(cfd, ctrl_req_buf) orelse {
            _ = sys.close(cfd);
            continue;
        };

        // --- Instant <1ms Non-Blocking Control Plane Endpoints ---
        if (std.mem.eql(u8, req.method, "OPTIONS")) {
            _ = inkling2_server_mod.send_http(cfd, "204 No Content", "text/plain", "");
            _ = sys.close(cfd);
            continue;
        }
        if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/ui") or std.mem.eql(u8, req.path, "/ui/"))) {
            _ = inkling2_server_mod.send_http(cfd, "200 OK", "text/html; charset=utf-8", router_ui.html);
            _ = sys.close(cfd);
            continue;
        }
        if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/favicon.svg") or std.mem.eql(u8, req.path, "/favicon.ico"))) {
            _ = inkling2_server_mod.send_http(cfd, "200 OK", "image/svg+xml", router_ui.favicon_svg);
            _ = sys.close(cfd);
            continue;
        }
        if (std.mem.eql(u8, req.path, "/health") or std.mem.eql(u8, req.path, "/")) {
            var w = sys.BufWriter.init(ctrl_resp_buf);
            state.lock();
            const active_id: []const u8 = if (state.last_active_idx) |idx|
                (if (idx < state.cfg.route_count and state.stats[idx].loaded) state.cfg.routes[idx].id else "")
            else
                "";
            const co_res = state.cfg.co_resident;
            const qd = state.queue_count;
            const busy = state.busy;
            const rcnt = state.cfg.route_count;
            state.unlock();
            _ = w.put_fmt(
                "{{\"status\":\"ok\",\"engine\":\"llm-engine-5090-router\",\"active_model\":\"{s}\",\"co_resident\":{s},\"queue_depth\":{d},\"busy\":{s},\"routes\":{d}}}",
                .{ active_id, if (co_res) "true" else "false", qd, if (busy) "true" else "false", rcnt },
            );
            _ = inkling2_server_mod.send_http(cfd, "200 OK", "application/json", w.slice());
            _ = sys.close(cfd);
            continue;
        }
        if (std.mem.eql(u8, req.path, "/v1/models") or std.mem.eql(u8, req.path, "/models")) {
            var w = sys.BufWriter.init(ctrl_resp_buf);
            _ = w.put_slice("{\"object\":\"list\",\"data\":[");
            state.lock();
            var i: usize = 0;
            while (i < state.cfg.route_count) : (i += 1) {
                const r = &state.cfg.routes[i];
                if (i > 0) _ = w.put_byte(',');
                _ = w.put_fmt(
                    "{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"llm-engine-5090\",\"context_length\":{d}}}",
                    .{ r.id, r.ctx },
                );
            }
            state.unlock();
            _ = w.put_slice("]}");
            _ = inkling2_server_mod.send_http(cfd, "200 OK", "application/json", w.slice());
            _ = sys.close(cfd);
            continue;
        }
        if (std.mem.eql(u8, req.path, "/v1/router/status")) {
            const payload = write_status_or_metrics_json(&state, ctrl_resp_buf, false);
            _ = inkling2_server_mod.send_http(cfd, "200 OK", "application/json", payload);
            _ = sys.close(cfd);
            continue;
        }
        if (std.mem.eql(u8, req.path, "/v1/router/metrics")) {
            const payload = write_status_or_metrics_json(&state, ctrl_resp_buf, true);
            _ = inkling2_server_mod.send_http(cfd, "200 OK", "application/json", payload);
            _ = sys.close(cfd);
            continue;
        }

        // --- GPU-Plane Enqueued Endpoints (worker owns cfd + copied body!) ---
        var job: Job = .{
            .valid = true,
            .cfd = cfd,
            .enqueued_epoch = sys.epoch_seconds(),
        };

        var model_buf: [256]u8 = undefined;
        const is_post = std.mem.eql(u8, req.method, "POST");

        if (is_post and std.mem.eql(u8, req.path, "/v1/router/preload")) {
            const req_model = extract_json_string(req.body, "model", &model_buf);
            if (req_model == null) {
                _ = inkling2_server_mod.send_http(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"Missing model field\"}}");
                _ = sys.close(cfd);
                continue;
            }
            const resolved = resolve_route_profile(&state, req_model.?) orelse {
                var eb: [512]u8 = undefined;
                var ew = sys.BufWriter.init(&eb);
                _ = ew.put_fmt("{{\"error\":{{\"message\":\"Unknown model '{s}'\"}}}}", .{req_model.?});
                _ = inkling2_server_mod.send_http(cfd, "404 Not Found", "application/json", ew.slice());
                _ = sys.close(cfd);
                continue;
            };
            job.kind = .preload;
            job.target_idx = resolved.idx;
            job.profile = resolved.profile;
            job.has_target = true;
        } else if (is_post and std.mem.eql(u8, req.path, "/v1/router/unload")) {
            job.kind = .unload;
            if (extract_json_string(req.body, "model", &model_buf)) |m| {
                if (m.len > 0) {
                    const resolved = resolve_route_profile(&state, m) orelse {
                        _ = inkling2_server_mod.send_http(cfd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"Unknown model\"}}");
                        _ = sys.close(cfd);
                        continue;
                    };
                    job.target_idx = resolved.idx;
                    job.has_target = true;
                }
            }
        } else if (is_post and std.mem.eql(u8, req.path, "/v1/router/cache/clear")) {
            job.kind = .cache_clear;
        } else if (is_post and std.mem.eql(u8, req.path, "/v1/router/config")) {
            job.kind = .config;
        } else if (is_post and std.mem.eql(u8, req.path, "/v1/router/preset")) {
            job.kind = .preset;
        } else if (is_post and (std.mem.eql(u8, req.path, "/v1/chat/completions") or std.mem.eql(u8, req.path, "/chat/completions") or std.mem.eql(u8, req.path, "/v1/completions") or std.mem.eql(u8, req.path, "/completions"))) {
            const is_chat = std.mem.eql(u8, req.path, "/v1/chat/completions") or std.mem.eql(u8, req.path, "/chat/completions");
            job.kind = if (is_chat) .chat else .completions;
            if (extract_json_string(req.body, "model", &model_buf)) |m| {
                const resolved = resolve_route_profile(&state, m) orelse {
                    var eb: [512]u8 = undefined;
                    var ew = sys.BufWriter.init(&eb);
                    _ = ew.put_fmt("{{\"error\":{{\"message\":\"Unknown model '{s}'\"}}}}", .{m});
                    _ = inkling2_server_mod.send_http(cfd, "404 Not Found", "application/json", ew.slice());
                    _ = sys.close(cfd);
                    continue;
                };
                job.target_idx = resolved.idx;
                job.profile = resolved.profile;
                job.has_target = true;
                @memcpy(job.req_model[0..m.len], m);
                job.req_model_len = m.len;
            }
        } else {
            _ = inkling2_server_mod.send_http(cfd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"Not found\"}}");
            _ = sys.close(cfd);
            continue;
        }

        if (req.body.len > 0) {
            const copy = sys.alloc_zeroed(u8, req.body.len);
            @memcpy(copy, req.body);
            job.body = copy;
        }

        if (!state.enqueue(job)) {
            _ = inkling2_server_mod.send_http(cfd, "503 Service Unavailable", "application/json", "{\"error\":{\"message\":\"Router queue full, retry shortly\"}}");
            job.cleanup();
        }
    }

    // Clean shutdown: wake GPU worker, join, release listener
    if (g_lfd.swap(-1, .acq_rel) >= 0) _ = sys.close(lfd);
    state.lock();
    state.broadcast();
    state.unlock();
    _ = sys.pthread_join(worker_tid, null);
    sys.print("[router] Shutdown complete (all VRAM, host RAM, and sockets released).\n", .{});
    return 0;
}

const ResolvedRoute = struct {
    idx: usize,
    profile: ProfileOverride = .{},
};

fn find_route_idx(state: *RouterState, name: []const u8) ?usize {
    state.lock();
    defer state.unlock();
    var i: usize = 0;
    while (i < state.cfg.route_count) : (i += 1) {
        if (state.cfg.routes[i].matches(name)) return i;
    }
    return null;
}

/// Resolves exact route names OR dynamic `<base>@<opt>-<opt>...` profiles (e.g. `inkling-2-mini@exact-fp8-128k`,
/// `qwen3.8-27b@bf16-64k`, `raon-1-mini-nvfp4@bf16-256k`) so clients can independently select quant & context!
fn resolve_route_profile(state: *RouterState, name: []const u8) ?ResolvedRoute {
    if (find_route_idx(state, name)) |idx| {
        return .{ .idx = idx };
    }
    const at = std.mem.indexOfScalar(u8, name, '@') orelse return null;
    const base = name[0..at];
    const spec = name[at + 1 ..];
    if (base.len == 0 or spec.len == 0) return null;
    const idx = find_route_idx(state, base) orelse return null;

    var prof: ProfileOverride = .{};
    var it = std.mem.splitScalar(u8, spec, '-');
    var tok_count: usize = 0;
    while (it.next()) |tok| {
        if (tok.len == 0) continue;
        tok_count += 1;
        if (std.ascii.eqlIgnoreCase(tok, "exact")) {
            prof.has_mode = true;
            prof.mode = .exact;
        } else if (std.ascii.eqlIgnoreCase(tok, "fp8w")) {
            prof.has_mode = true;
            prof.mode = .fp8;
        } else if (std.ascii.eqlIgnoreCase(tok, "q4") or std.ascii.eqlIgnoreCase(tok, "q4kv")) {
            prof.has_kv = true;
            prof.kv_format = .q4;
        } else if (std.ascii.eqlIgnoreCase(tok, "fp8") or std.ascii.eqlIgnoreCase(tok, "fp8kv")) {
            prof.has_kv = true;
            prof.kv_format = .fp8;
        } else if (std.ascii.eqlIgnoreCase(tok, "bf16") or std.ascii.eqlIgnoreCase(tok, "bf16kv")) {
            prof.has_kv = true;
            prof.kv_format = .bf16;
        } else if (tok.len >= 2 and (tok[tok.len - 1] == 'k' or tok[tok.len - 1] == 'K')) {
            const k_val = std.fmt.parseInt(u32, tok[0 .. tok.len - 1], 10) catch return null;
            if (k_val < 4 or k_val > 1024) return null;
            prof.has_ctx = true;
            prof.ctx = k_val * 1024;
        } else {
            return null;
        }
    }
    if (tok_count == 0 or !prof.any()) return null;
    return .{ .idx = idx, .profile = prof };
}

fn reinit_slot_engine(state: *RouterState, slots: *[max_routes]LoadedSlot, idx: usize, new_kv: constants.KVFormat, new_ctx: u32) void {
    // Fast weight-keep re-init: re-initialize ONLY the engine in-place, keeping
    // weights, tokenizer, vision untouched. Used when only kv_format/ctx changed.
    const t0 = sys.monotonic_ns();
    state.lock();
    const r = state.cfg.routes[idx];
    const rid = r.id;
    const use_graphs = r.use_graphs;
    const use_mtp = r.use_mtp;
    const mtp_k = r.mtp_k;
    const swa_kv_format = r.swa_kv_format;
    const effort = r.effort;
    state.unlock();

    switch (slots[idx]) {
        .inkling2 => |*ink| {
            ink.engine.deinit();
            _ = cuda.le5090_cuda_device_sync();
            ink.engine.init(&ink.weights, new_ctx, use_graphs, new_kv, swa_kv_format);
            ink.engine.use_mtp = use_mtp;
            ink.engine.mtp_k = mtp_k;
            ink.engine.enable_prefix_cache();
        },
        .qwen => |*q| {
            q.engine.deinit();
            _ = cuda.le5090_cuda_device_sync();
            q.engine.init(&q.weights, new_ctx, use_graphs, new_kv);
            q.engine.use_mtp = use_mtp;
            q.engine.mtp_k = mtp_k;
        },
        .raon1 => |*rn| {
            const rkv: constants.KVFormat = if (new_kv == .bf16) .bf16 else .fp8;
            rn.engine.deinit();
            _ = cuda.le5090_cuda_device_sync();
            rn.engine.init(&rn.weights, new_ctx, use_graphs, rkv);
            rn.engine.use_mtp = use_mtp;
            rn.engine.set_reasoning_effort(effort);
        },
        .none => return,
    }

    const ms = (sys.monotonic_ns() - t0) / 1_000_000;
    state.lock();
    state.cfg.routes[idx].kv_format = new_kv;
    state.cfg.routes[idx].ctx = new_ctx;
    state.unlock();
    sync_prefix_stats(state, slots);
    refresh_vram_metrics(state);
    sys.print("[router] Fast weight-keep re-init '{s}' -> kv={s}, ctx={d} in {d}ms\n", .{
        rid, new_kv.name(), new_ctx, ms,
    });
}

fn apply_profile_override(state: *RouterState, slots: *[max_routes]LoadedSlot, idx: usize, prof: ProfileOverride) void {
    if (!prof.any()) return;
    state.lock();
    const r = &state.cfg.routes[idx];
    var new_mode = if (prof.has_mode) prof.mode else r.mode;
    var new_kv = if (prof.has_kv) prof.kv_format else r.kv_format;
    var new_ctx = if (prof.has_ctx) prof.ctx else r.ctx;
    if (r.arch == .qwen38) {
        new_mode = .exact;
        if (new_ctx > 262144) new_ctx = 262144;
    } else if (r.arch == .raon1) {
        if (new_kv == .q4) new_kv = .fp8;
        if (new_ctx > 262144) new_ctx = 262144;
    } else if (r.arch == .inkling2) {
        if (new_ctx > 1048576) new_ctx = 1048576;
    }
    const changed = (new_mode != r.mode) or (new_kv != r.kv_format) or (new_ctx != r.ctx);
    const rid = r.id;
    const old_mode = r.mode;
    const old_ctx = r.ctx;
    const embed_on_host = r.embed_on_host;
    const arch = r.arch;
    state.unlock();
    if (!changed) return;

    // Weight-affecting config check: mode change, or qwen38 embed_on_host flip via ctx threshold
    const mode_changed = (new_mode != old_mode);
    var embed_flip = false;
    if (arch == .qwen38) {
        const old_emb = embed_on_host or (old_ctx > 131072);
        const new_emb = embed_on_host or (new_ctx > 131072);
        embed_flip = (old_emb != new_emb);
    }

    // Fast weight-keep path: only kv/ctx changed AND weights can be kept
    if (slots[idx].is_loaded() and !mode_changed and !embed_flip) {
        reinit_slot_engine(state, slots, idx, new_kv, new_ctx);
        sys.print("[router] Profile switch '{s}' -> mode={s}, kv={s}, ctx={d} (weight-keep)\n", .{
            rid, new_mode.name(), new_kv.name(), new_ctx,
        });
        return;
    }

    if (slots[idx].is_loaded()) {
        unload_slot_tracked(state, slots, idx);
    }
    state.lock();
    state.cfg.routes[idx].mode = new_mode;
    state.cfg.routes[idx].kv_format = new_kv;
    state.cfg.routes[idx].ctx = new_ctx;
    state.unlock();
    sys.print("[router] Profile switch '{s}' -> mode={s}, kv={s}, ctx={d}\n", .{
        rid, new_mode.name(), new_kv.name(), new_ctx,
    });
}

// --- Zero-allocation top-level JSON field parsers ---
fn find_json_field_pos(body: []const u8, target_key: []const u8) ?usize {
    var p: usize = 0;
    tokenizer_mod.skip_ws(body, &p);
    if (p >= body.len or body[p] != '{') return null;
    p += 1;
    var kb: [128]u8 = undefined;
    var iter: u32 = 0;
    while (p < body.len and iter < 256) : (iter += 1) {
        tokenizer_mod.skip_ws(body, &p);
        if (p >= body.len or body[p] == '}') break;
        const k = tokenizer_mod.parse_json_string(body, &p, &kb) orelse break;
        tokenizer_mod.skip_ws(body, &p);
        if (p >= body.len or body[p] != ':') break;
        p += 1;
        tokenizer_mod.skip_ws(body, &p);
        if (std.mem.eql(u8, k, target_key)) return p;
        tokenizer_mod.skip_json_value(body, &p);
        tokenizer_mod.skip_ws(body, &p);
        if (p < body.len and body[p] == ',') p += 1;
    }
    return null;
}

fn extract_json_string(body: []const u8, key: []const u8, out: []u8) ?[]const u8 {
    var p = find_json_field_pos(body, key) orelse return null;
    if (p >= body.len or body[p] != '"') return null;
    return tokenizer_mod.parse_json_string(body, &p, out);
}

fn extract_json_bool(body: []const u8, key: []const u8) ?bool {
    const p = find_json_field_pos(body, key) orelse return null;
    if (p + 4 <= body.len and std.mem.eql(u8, body[p .. p + 4], "true")) return true;
    if (p + 5 <= body.len and std.mem.eql(u8, body[p .. p + 5], "false")) return false;
    return null;
}

fn extract_json_u64(body: []const u8, key: []const u8) ?u64 {
    const p = find_json_field_pos(body, key) orelse return null;
    var e = p;
    while (e < body.len and body[e] >= '0' and body[e] <= '9') : (e += 1) {}
    if (e == p) return null;
    return std.fmt.parseInt(u64, body[p..e], 10) catch null;
}

fn extract_json_f64(body: []const u8, key: []const u8) ?f64 {
    const p = find_json_field_pos(body, key) orelse return null;
    var e = p;
    while (e < body.len and ((body[e] >= '0' and body[e] <= '9') or body[e] == '.' or body[e] == '-' or body[e] == '+' or body[e] == 'e' or body[e] == 'E')) : (e += 1) {}
    if (e == p) return null;
    return std.fmt.parseFloat(f64, body[p..e]) catch null;
}

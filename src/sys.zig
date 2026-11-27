// Clean-room POSIX/libc host runtime helpers, formatted output, and bounded buffer writer
// for llm-engine-5090 (Zig 0.17.1 + Linux/WSL2).

const std = @import("std");

pub const O_RDONLY: c_int = 0;
pub const O_WRONLY: c_int = 1;
pub const O_CREAT: c_int = 0o100;
pub const O_TRUNC: c_int = 0o1000;
pub const SEEK_SET: c_int = 0;
pub const SEEK_END: c_int = 2;
pub const PROT_READ: c_int = 1;
pub const MAP_PRIVATE: c_int = 2;
pub const MAP_FAILED_ADDR: usize = std.math.maxInt(usize);
pub const POSIX_FADV_DONTNEED: c_int = 4;
pub const EINTR: c_int = 4;

pub const AF_INET: c_int = 2;
pub const SOCK_STREAM: c_int = 1;
pub const IPPROTO_TCP: c_int = 6;
pub const TCP_NODELAY: c_int = 1;
pub const SOL_SOCKET: c_int = 1;
pub const SO_REUSEADDR: c_int = 2;
pub const SO_RCVTIMEO: c_int = 20;
pub const SO_SNDTIMEO: c_int = 21;
pub const POLLIN: i16 = 0x0001;
pub const POLLERR: i16 = 0x0008;
pub const POLLHUP: i16 = 0x0010;
pub const SIGINT: c_int = 2;
pub const SIGPIPE: c_int = 13;
pub const SIGTERM: c_int = 15;
pub const SIG_IGN: usize = 1;

pub const Timeval = extern struct {
    tv_sec: i64 = 0,
    tv_usec: i64 = 0,
};

pub const PollFd = extern struct {
    fd: c_int = -1,
    events: i16 = 0,
    revents: i16 = 0,
};

pub const SockaddrIn = extern struct {
    sin_family: u16 = AF_INET,
    sin_port: u16 = 0,
    sin_addr: u32 = 0,
    sin_zero: [8]u8 = @splat(0),
};

pub const Timespec = extern struct {
    tv_sec: i64,
    tv_nsec: i64,
};
pub const CLOCK_REALTIME: c_int = 0;
pub const CLOCK_MONOTONIC: c_int = 1;

// ABI-safe opaque POSIX thread/mutex/cond storage (glibc x86_64: mutex=40B, cond=48B)
pub const PthreadT = usize;
pub const PthreadMutex = extern struct {
    raw: [64]u8 align(8) = @splat(0),
};
pub const PthreadCond = extern struct {
    raw: [64]u8 align(8) = @splat(0),
};

pub extern "c" fn pthread_create(thread: *PthreadT, attr: ?*const anyopaque, start_routine: *const fn (?*anyopaque) callconv(.c) ?*anyopaque, arg: ?*anyopaque) c_int;
pub extern "c" fn pthread_join(thread: PthreadT, retval: ?*?*anyopaque) c_int;
pub extern "c" fn pthread_mutex_init(mutex: *PthreadMutex, attr: ?*const anyopaque) c_int;
pub extern "c" fn pthread_mutex_destroy(mutex: *PthreadMutex) c_int;
pub extern "c" fn pthread_mutex_lock(mutex: *PthreadMutex) c_int;
pub extern "c" fn pthread_mutex_unlock(mutex: *PthreadMutex) c_int;
pub extern "c" fn pthread_cond_init(cond: *PthreadCond, attr: ?*const anyopaque) c_int;
pub extern "c" fn pthread_cond_destroy(cond: *PthreadCond) c_int;
pub extern "c" fn pthread_cond_signal(cond: *PthreadCond) c_int;
pub extern "c" fn pthread_cond_broadcast(cond: *PthreadCond) c_int;
pub extern "c" fn pthread_cond_timedwait(cond: *PthreadCond, mutex: *PthreadMutex, abstime: *const Timespec) c_int;
pub extern "c" fn clock_gettime(clk_id: c_int, tp: *Timespec) c_int;

pub extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
pub extern "c" fn close(fd: c_int) c_int;
pub extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
pub extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
pub extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
pub extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) *anyopaque;
pub extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;
pub extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
pub extern "c" fn malloc(size: usize) ?*anyopaque;
pub extern "c" fn realloc(ptr: ?*anyopaque, size: usize) ?*anyopaque;
pub extern "c" fn calloc(nmemb: usize, size: usize) ?*anyopaque;
pub extern "c" fn free(ptr: ?*anyopaque) void;
pub extern "c" fn socket(domain: c_int, kind: c_int, proto: c_int) c_int;
pub extern "c" fn setsockopt(fd: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
pub extern "c" fn bind(fd: c_int, addr: *const SockaddrIn, addrlen: u32) c_int;
pub extern "c" fn listen(fd: c_int, backlog: c_int) c_int;
pub extern "c" fn accept(fd: c_int, addr: ?*SockaddrIn, addrlen: ?*u32) c_int;
pub extern "c" fn poll(fds: [*]PollFd, nfds: usize, timeout_ms: c_int) c_int;
pub extern "c" fn inet_pton(af: c_int, src: [*:0]const u8, dst: *u32) c_int;
pub extern "c" fn signal(sig: c_int, handler: usize) usize;
pub extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
pub extern "c" fn popen(cmd: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
pub extern "c" fn pclose(fp: *anyopaque) c_int;
pub extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, fp: *anyopaque) usize;
pub extern "c" fn unlink(path: [*:0]const u8) c_int;
extern "c" fn __errno_location() *c_int;

pub fn epoch_seconds() i64 {
    var ts: Timespec = .{ .tv_sec = 0, .tv_nsec = 0 };
    _ = clock_gettime(CLOCK_REALTIME, &ts);
    return ts.tv_sec;
}

pub fn get_errno() c_int {
    return __errno_location().*;
}

pub inline fn htons(port: u16) u16 {
    return @byteSwap(port);
}

pub inline fn align_up(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

pub fn check(ok: bool) void {
    if (!ok) @panic("llm-engine-5090 invariant violated");
}

pub fn check_cuda(rc: i32) void {
    if (rc != 0) {
        eprint("[cuda] runtime error code={d}\n", .{rc});
        @panic("CUDA call failed");
    }
}

pub fn monotonic_ns() u64 {
    var ts: Timespec = .{ .tv_sec = 0, .tv_nsec = 0 };
    _ = clock_gettime(CLOCK_MONOTONIC, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

pub fn alloc_zeroed(comptime T: type, count: usize) []T {
    const raw = calloc(count, @sizeOf(T)) orelse @panic("host calloc OOM");
    const ptr: [*]T = @ptrCast(@alignCast(raw));
    return ptr[0..count];
}

pub fn alloc_uninit(comptime T: type, count: usize) []T {
    if (count == 0) return &.{};
    const raw = malloc(count * @sizeOf(T)) orelse @panic("host malloc OOM");
    const ptr: [*]T = @ptrCast(@alignCast(raw));
    return ptr[0..count];
}

pub fn realloc_uninit(comptime T: type, old: []T, new_count: usize) []T {
    if (new_count == 0) {
        free_slice(T, old);
        return &.{};
    }
    const old_ptr: ?*anyopaque = if (old.len > 0) @ptrCast(old.ptr) else null;
    const raw = realloc(old_ptr, new_count * @sizeOf(T)) orelse @panic("host realloc OOM");
    const ptr: [*]T = @ptrCast(@alignCast(raw));
    return ptr[0..new_count];
}

pub fn free_slice(comptime T: type, slice: []T) void {
    if (slice.len > 0) free(@ptrCast(slice.ptr));
}

pub fn join_path_z(buf: []u8, dir: []const u8, suffix: []const u8) [*:0]const u8 {
    check(dir.len + suffix.len + 1 <= buf.len);
    @memcpy(buf[0..dir.len], dir);
    @memcpy(buf[dir.len .. dir.len + suffix.len], suffix);
    buf[dir.len + suffix.len] = 0;
    return @ptrCast(buf[0 .. dir.len + suffix.len :0]);
}

pub fn write_all(fd: c_int, data: []const u8) bool {
    var sent: usize = 0;
    while (sent < data.len) {
        const n = write(fd, data[sent..].ptr, data.len - sent);
        if (n < 0) {
            if (get_errno() == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += @intCast(n);
    }
    return true;
}

pub fn print(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    _ = write_all(1, s);
}

pub fn eprint(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    _ = write_all(2, s);
}

pub fn set_signal_handler(sig: c_int, handler: *const fn (c_int) callconv(.c) void) void {
    _ = signal(sig, @intFromPtr(handler));
}

/// Fixed-buffer writer with safe bounds checks and JSON string escaping.
pub const BufWriter = struct {
    buf: []u8,
    len: usize = 0,

    pub fn init(buf: []u8) BufWriter {
        return .{ .buf = buf, .len = 0 };
    }

    pub fn reset(self: *BufWriter) void {
        self.len = 0;
    }

    pub fn slice(self: *const BufWriter) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn remaining(self: *const BufWriter) usize {
        return self.buf.len - self.len;
    }

    pub fn put_byte(self: *BufWriter, b: u8) bool {
        if (self.len >= self.buf.len) return false;
        self.buf[self.len] = b;
        self.len += 1;
        return true;
    }

    pub fn put_slice(self: *BufWriter, s: []const u8) bool {
        if (self.len + s.len > self.buf.len) return false;
        @memcpy(self.buf[self.len .. self.len + s.len], s);
        self.len += s.len;
        return true;
    }

    pub fn put_fmt(self: *BufWriter, comptime fmt: []const u8, args: anytype) bool {
        const res = std.fmt.bufPrint(self.buf[self.len..], fmt, args) catch return false;
        self.len += res.len;
        return true;
    }

    pub fn put_json_str(self: *BufWriter, s: []const u8) bool {
        if (!self.put_byte('"')) return false;
        const hex = "0123456789abcdef";
        for (s) |c| {
            switch (c) {
                '"' => if (!self.put_slice("\\\"")) return false,
                '\\' => if (!self.put_slice("\\\\")) return false,
                '\n' => if (!self.put_slice("\\n")) return false,
                '\r' => if (!self.put_slice("\\r")) return false,
                '\t' => if (!self.put_slice("\\t")) return false,
                0x08 => if (!self.put_slice("\\b")) return false,
                0x0C => if (!self.put_slice("\\f")) return false,
                else => {
                    if (c < 0x20) {
                        const esc = [6]u8{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 0xF] };
                        if (!self.put_slice(&esc)) return false;
                    } else {
                        if (!self.put_byte(c)) return false;
                    }
                },
            }
        }
        return self.put_byte('"');
    }
};

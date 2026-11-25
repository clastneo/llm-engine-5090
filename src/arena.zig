// Clean-room contiguous GPU bump allocator (256-byte aligned) for llm-engine-5090.

const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const sys = @import("sys.zig");

pub const GpuArena = struct {
    base: ?[*]u8 = null,
    cap: u64 = 0,
    used: u64 = 0,

    pub fn init(bytes: u64) GpuArena {
        sys.check(bytes > 0);
        const cap = sys.align_up(bytes, constants.vram_alignment_bytes);
        var ptr: ?*anyopaque = null;
        sys.check_cuda(cuda.le5090_cuda_malloc(&ptr, @intCast(cap)));
        sys.check(ptr != null);
        return .{
            .base = @ptrCast(ptr.?),
            .cap = cap,
            .used = 0,
        };
    }

    pub fn deinit(self: *GpuArena) void {
        if (self.base) |b| {
            sys.check_cuda(cuda.le5090_cuda_free(@ptrCast(b)));
        }
        self.* = .{};
    }

    pub fn alloc_raw(self: *GpuArena, bytes: u64) *anyopaque {
        sys.check(self.base != null and bytes > 0);
        const aligned = sys.align_up(bytes, constants.vram_alignment_bytes);
        sys.check(self.used + aligned <= self.cap);
        const ptr = self.base.? + @as(usize, @intCast(self.used));
        self.used += aligned;
        return @ptrCast(ptr);
    }

    pub fn alloc_many(self: *GpuArena, comptime T: type, count: u64) [*]T {
        const raw = self.alloc_raw(count * @sizeOf(T));
        return @ptrCast(@alignCast(raw));
    }
};

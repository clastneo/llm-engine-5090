// Comptime constants and enums for llm-engine-5090 (Qwen3.8-27B Blackwell engine).

pub const vram_alignment_bytes: u64 = 256;

pub const QuantMode = enum(u8) {
    exact = 0,
    fp8 = 1,

    pub fn name(self: QuantMode) []const u8 {
        return switch (self) {
            .exact => "exact",
            .fp8 => "fp8",
        };
    }
};

pub const WeightKind = enum(u8) {
    bf16 = 0,
    fp8 = 1,
    nvfp4 = 2,
    mxfp8 = 3,
};

pub const KVFormat = enum(u8) {
    bf16 = 0,
    fp8 = 1,
    q4 = 2,

    pub fn name(self: KVFormat) []const u8 {
        return switch (self) {
            .bf16 => "bf16",
            .fp8 => "fp8",
            .q4 => "q4",
        };
    }
};

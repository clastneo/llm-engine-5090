const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});

    const optimize: std.builtin.Optimize = b.option(
        std.builtin.Optimize,
        "optimize",
        "Optimization mode: fast (default), safe, small, debug",
    ) orelse switch (b.graph.release_mode) {
        .off, .any, .fast => .fast,
        .safe => .safe,
        .small => .small,
    };

    const cuda_arch = b.option(
        []const u8,
        "cuda-arch",
        "CUDA SM architecture (default: 120a for RTX 5090 Blackwell)",
    ) orelse "120a";

    const cuda_path = b.option(
        []const u8,
        "cuda-path",
        "CUDA toolkit root directory (default: /usr/local/cuda)",
    ) orelse "/usr/local/cuda";

    const nvcc_bin = b.fmt("{s}/bin/nvcc", .{cuda_path});
    const cuda_lib = b.fmt("{s}/lib64", .{cuda_path});
    const gencode = b.fmt("arch=compute_{s},code=sm_{s}", .{ cuda_arch, cuda_arch });

    const root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const cuda_headers = [_][]const u8{
        "cuda/config.hpp",
        "cuda/common.cuh",
    };

    const cuda_sources = [_]struct { src: []const u8, obj: []const u8 }{
        .{ .src = "cuda/kernels_linear.cu", .obj = "kernels_linear.o" },
        .{ .src = "cuda/kernels_qwen38.cu", .obj = "kernels_qwen38.o" },
        .{ .src = "cuda/kernels_vision.cu", .obj = "kernels_vision.o" },
        .{ .src = "cuda/kernels_inkling2.cu", .obj = "kernels_inkling2.o" },
        .{ .src = "cuda/kernels_inkling2_dspark.cu", .obj = "kernels_inkling2_dspark.o" },
        .{ .src = "cuda/kernels_inkling2_vision.cu", .obj = "kernels_inkling2_vision.o" },
        .{ .src = "cuda/kernels_raon1.cu", .obj = "kernels_raon1.o" },
        .{ .src = "cuda/kernels_dflash2.cu", .obj = "kernels_dflash2.o" },
    };

    for (cuda_sources) |cu| {
        const nvcc = b.addSystemCommand(&.{
            nvcc_bin,
            "-O3",
            "--use_fast_math",
            "-std=c++20",
            "-gencode",
            gencode,
            "--expt-relaxed-constexpr",
            "-I",
        });
        nvcc.addDirectoryArg(b.path("cuda"));
        nvcc.addArg("-c");
        nvcc.addFileArg(b.path(cu.src));
        nvcc.addArg("-o");
        const obj_file = nvcc.addOutputFileArg(cu.obj);
        for (cuda_headers) |hdr| {
            nvcc.addFileInput(b.path(hdr));
        }
        root_module.addObjectFile(obj_file);
    }

    root_module.addLibraryPath(.{ .cwd_relative = cuda_lib });
    root_module.linkSystemLibrary("cudart", .{});
    root_module.linkSystemLibrary("cublas", .{});
    root_module.linkSystemLibrary("cublasLt", .{});
    root_module.linkSystemLibrary("stdc++", .{});
    root_module.linkSystemLibrary("m", .{});
    root_module.linkSystemLibrary("pthread", .{});

    const exe = b.addExecutable(.{
        .name = "llm-engine-5090",
        .root_module = root_module,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run llm-engine-5090 with CLI arguments");
    run_step.dependOn(&run_cmd.step);
}

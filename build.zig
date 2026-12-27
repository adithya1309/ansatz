const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("ansatz", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const tests = b.addTest(.{ .root_module = mod });
    const run_tests = b.addRunArtifact(tests);
    b.step("test", "Run unit tests").dependOn(&run_tests.step);

    const demo = b.addExecutable(.{
        .name = "double_pendulum",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/double_pendulum.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "ansatz", .module = mod }},
        }),
    });
    b.step("demo", "Print RK4 energy drift for the double pendulum").dependOn(&b.addRunArtifact(demo).step);

    const bench = b.addExecutable(.{
        .name = "bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("benchmarks/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "ansatz", .module = mod }},
        }),
    });
    const run_bench = b.addRunArtifact(bench);
    run_bench.setCwd(b.path("."));
    run_bench.addPassthruArgs();
    b.step("bench", "Run benchmarks (use -Doptimize=ReleaseFast)").dependOn(&run_bench.step);
}

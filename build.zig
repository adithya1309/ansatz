const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("tensr", .{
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
            .imports = &.{.{ .name = "tensr", .module = mod }},
        }),
    });
    b.step("demo", "Print RK4 energy drift for the double pendulum").dependOn(&b.addRunArtifact(demo).step);
}

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const tensor = @import("tensor.zig");
const View = tensor.View;

pub const vector_len = std.simd.suggestVectorLength(f64) orelse 1;
const V = @Vector(vector_len, f64);

fn checkShapes(a: View, b: View, c: View) error{ShapeMismatch}!void {
    if (a.rank != 2 or b.rank != 2 or c.rank != 2) return error.ShapeMismatch;
    if (b.shape[0] != a.shape[1] or c.shape[0] != a.shape[0] or c.shape[1] != b.shape[1]) return error.ShapeMismatch;
    assert(c.isWritable());
    assert(!View.overlaps(c, a));
    assert(!View.overlaps(c, b));
}

fn zero(c: View) void {
    for (0..c.shape[0]) |i| {
        for (0..c.shape[1]) |j| c.data[c.offset + i * c.strides[0] + j * c.strides[1]] = 0;
    }
}

fn ikjRange(a: View, b: View, c: View, i_lo: usize, i_hi: usize, k_lo: usize, k_hi: usize, j_lo: usize, j_hi: usize) void {
    const unit = b.strides[1] == 1 and c.strides[1] == 1;
    for (i_lo..i_hi) |i| {
        const c_row = c.offset + i * c.strides[0];
        for (k_lo..k_hi) |k| {
            const aik = a.data[a.offset + i * a.strides[0] + k * a.strides[1]];
            const b_row = b.offset + k * b.strides[0];
            if (unit) {
                const cr = c.data[c_row + j_lo .. c_row + j_hi];
                const br = b.data[b_row + j_lo .. b_row + j_hi];
                for (cr, br) |*x, y| x.* += aik * y;
            } else {
                for (j_lo..j_hi) |j| c.data[c_row + j * c.strides[1]] += aik * b.data[b_row + j * b.strides[1]];
            }
        }
    }
}

pub fn matmulIkj(a: View, b: View, c: View) error{ShapeMismatch}!void {
    try checkShapes(a, b, c);
    zero(c);
    ikjRange(a, b, c, 0, a.shape[0], 0, a.shape[1], 0, b.shape[1]);
}

pub fn matmulBlocked(a: View, b: View, c: View) error{ShapeMismatch}!void {
    try checkShapes(a, b, c);
    zero(c);
    const ti = 64;
    const tk = 256;
    const tj = 512;
    const m = a.shape[0];
    const k = a.shape[1];
    const n = b.shape[1];
    var jj: usize = 0;
    while (jj < n) : (jj += tj) {
        var kk: usize = 0;
        while (kk < k) : (kk += tk) {
            var ii: usize = 0;
            while (ii < m) : (ii += ti) {
                ikjRange(a, b, c, ii, @min(ii + ti, m), kk, @min(kk + tk, k), jj, @min(jj + tj, n));
            }
        }
    }
}

pub const Config = struct { mr: usize, nr: usize, mc: usize, kc: usize, nc: usize };

pub const default_config: Config = if (vector_len >= 8)
    .{ .mr = 8, .nr = 24, .mc = 384, .kc = 384, .nc = 4080 }
else
    .{ .mr = 6, .nr = 8, .mc = 96, .kc = 384, .nc = 4096 };

pub fn Packed(comptime cfg: Config) type {
    comptime assert(cfg.nr % vector_len == 0 and cfg.mc % cfg.mr == 0 and cfg.nc % cfg.nr == 0);
    const mr = cfg.mr;
    const nr = cfg.nr;
    const nv = nr / vector_len;

    return struct {
        pub const config = cfg;

        pub const Workspace = struct {
            a: []f64,
            b: []f64,

            pub fn init(allocator: Allocator) Allocator.Error!Workspace {
                const a = try allocator.alloc(f64, cfg.mc * cfg.kc);
                errdefer allocator.free(a);
                return .{ .a = a, .b = try allocator.alloc(f64, cfg.kc * cfg.nc) };
            }

            pub fn deinit(self: *Workspace, allocator: Allocator) void {
                allocator.free(self.a);
                allocator.free(self.b);
                self.* = undefined;
            }
        };

        fn packA(dst: []f64, a: View, ic: usize, pc: usize, mcur: usize, kcur: usize) void {
            const rs = a.strides[0];
            const cs = a.strides[1];
            var i: usize = 0;
            while (i < mcur) : (i += mr) {
                const sliver = dst[(i / mr) * kcur * mr ..];
                const rows = @min(mr, mcur - i);
                for (0..kcur) |p| {
                    const col = a.offset + (ic + i) * rs + (pc + p) * cs;
                    for (0..mr) |r| sliver[p * mr + r] = if (r < rows) a.data[col + r * rs] else 0;
                }
            }
        }

        fn packB(dst: []f64, b: View, pc: usize, jc: usize, kcur: usize, ncur: usize) void {
            const rs = b.strides[0];
            const cs = b.strides[1];
            var j: usize = 0;
            while (j < ncur) : (j += nr) {
                const sliver = dst[(j / nr) * kcur * nr ..];
                const cols = @min(nr, ncur - j);
                for (0..kcur) |p| {
                    const row = b.offset + (pc + p) * rs + (jc + j) * cs;
                    for (0..nr) |t| sliver[p * nr + t] = if (t < cols) b.data[row + t * cs] else 0;
                }
            }
        }

        fn kernel(comptime rows: usize, comptime vecs: usize, kc: usize, a: []const f64, b: []const f64, c: View, row0: usize, col0: usize, ncols: usize) void {
            var acc: [rows][vecs]V = undefined;
            inline for (0..rows) |r| {
                inline for (0..vecs) |v| acc[r][v] = @splat(0);
            }
            for (0..kc) |p| {
                var bv: [vecs]V = undefined;
                inline for (0..vecs) |v| bv[v] = b[p * nr + v * vector_len ..][0..vector_len].*;
                inline for (0..rows) |r| {
                    const av: V = @splat(a[p * mr + r]);
                    inline for (0..vecs) |v| acc[r][v] = @mulAdd(V, av, bv[v], acc[r][v]);
                }
            }

            const rs = c.strides[0];
            const cs = c.strides[1];
            if (ncols == vecs * vector_len and cs == 1) {
                inline for (0..rows) |r| {
                    const row = c.data[c.offset + (row0 + r) * rs + col0 ..][0 .. vecs * vector_len];
                    inline for (0..vecs) |v| {
                        const dst: *[vector_len]f64 = row[v * vector_len ..][0..vector_len];
                        dst.* = @as(V, dst.*) + acc[r][v];
                    }
                }
                return;
            }
            inline for (0..rows) |r| {
                for (0..ncols) |j| {
                    const lanes: [vector_len]f64 = acc[r][j / vector_len];
                    c.data[c.offset + (row0 + r) * rs + (col0 + j) * cs] += lanes[j % vector_len];
                }
            }
        }

        pub fn matmul(ws: *const Workspace, a: View, b: View, c: View) error{ShapeMismatch}!void {
            try checkShapes(a, b, c);
            const m = a.shape[0];
            const k = a.shape[1];
            const n = b.shape[1];
            zero(c);

            var jc: usize = 0;
            while (jc < n) : (jc += cfg.nc) {
                const ncur = @min(cfg.nc, n - jc);
                var pc: usize = 0;
                while (pc < k) : (pc += cfg.kc) {
                    const kcur = @min(cfg.kc, k - pc);
                    packB(ws.b, b, pc, jc, kcur, ncur);
                    var ic: usize = 0;
                    while (ic < m) : (ic += cfg.mc) {
                        const mcur = @min(cfg.mc, m - ic);
                        packA(ws.a, a, ic, pc, mcur, kcur);
                        var jr: usize = 0;
                        while (jr < ncur) : (jr += nr) {
                            var ir: usize = 0;
                            while (ir < mcur) : (ir += mr) {
                                const rows: usize = @min(mr, mcur - ir);
                                const cols: usize = @min(nr, ncur - jr);
                                const as = ws.a[(ir / mr) * kcur * mr ..];
                                const bs = ws.b[(jr / nr) * kcur * nr ..];
                                const vecs = (cols + vector_len - 1) / vector_len;
                                switch (rows) {
                                    inline 1...mr => |r| switch (vecs) {
                                        inline 1...nv => |v| kernel(r, v, kcur, as, bs, c, ic + ir, jc + jr, cols),
                                        else => unreachable,
                                    },
                                    else => unreachable,
                                }
                            }
                        }
                    }
                }
            }
        }
    };
}

const testing = std.testing;
const Tensor = tensor.Tensor;
const ops = @import("ops.zig");

fn randomTensor(allocator: Allocator, rng: std.Random, shape: []const usize) !Tensor {
    const t = try Tensor.init(allocator, shape);
    for (t.data) |*x| x.* = rng.float(f64) * 2 - 1;
    return t;
}

// Per-element dot-product rounding bound: |C - C_ref| <= 2 k eps (|A||B|)_ij, plus a tiny absolute floor.
fn expectMatchesReference(a: View, b: View, c: View) !void {
    const m = a.shape[0];
    const k = a.shape[1];
    const n = b.shape[1];
    var ref = try Tensor.zeros(testing.allocator, &.{ m, n });
    defer ref.deinit(testing.allocator);
    try ops.matmul(a, b, ref.view());
    var abs_a = try ops.unaryAlloc(testing.allocator, .abs, a);
    defer abs_a.deinit(testing.allocator);
    var abs_b = try ops.unaryAlloc(testing.allocator, .abs, b);
    defer abs_b.deinit(testing.allocator);
    var bound = try Tensor.zeros(testing.allocator, &.{ m, n });
    defer bound.deinit(testing.allocator);
    try ops.matmul(abs_a.view(), abs_b.view(), bound.view());
    const gamma = 2 * @as(f64, @floatFromInt(k)) * std.math.floatEps(f64);
    for (0..m) |i| {
        for (0..n) |j| {
            const diff = @abs(c.at(&.{ i, j }) - ref.data[i * n + j]);
            try testing.expect(diff <= gamma * bound.data[i * n + j] + 1e-300);
        }
    }
}

const test_shapes = [_][3]usize{ .{ 1, 1, 1 }, .{ 7, 13, 5 }, .{ 97, 61, 83 }, .{ 130, 3, 9 }, .{ 4, 70, 151 }, .{ 6, 0, 5 } };

const tiny: Config = .{ .mr = 4, .nr = 2 * vector_len, .mc = 8, .kc = 5, .nc = 6 * vector_len };
const configs = .{ tiny, default_config };

fn runPacked(comptime cfg: Config, a: View, b: View, c: View) !void {
    const P = Packed(cfg);
    var ws = try P.Workspace.init(testing.allocator);
    defer ws.deinit(testing.allocator);
    try P.matmul(&ws, a, b, c);
}

test "every variant matches the reference on odd and rectangular shapes" {
    var prng = std.Random.DefaultPrng.init(40);
    const rng = prng.random();
    for (test_shapes) |s| {
        var a = try randomTensor(testing.allocator, rng, &.{ s[0], s[1] });
        defer a.deinit(testing.allocator);
        var b = try randomTensor(testing.allocator, rng, &.{ s[1], s[2] });
        defer b.deinit(testing.allocator);
        var c = try Tensor.full(testing.allocator, &.{ s[0], s[2] }, std.math.nan(f64));
        defer c.deinit(testing.allocator);

        try matmulIkj(a.view(), b.view(), c.view());
        try expectMatchesReference(a.view(), b.view(), c.view());
        @memset(c.data, std.math.nan(f64));
        try matmulBlocked(a.view(), b.view(), c.view());
        try expectMatchesReference(a.view(), b.view(), c.view());
        inline for (configs) |cfg| {
            @memset(c.data, std.math.nan(f64));
            try runPacked(cfg, a.view(), b.view(), c.view());
            try expectMatchesReference(a.view(), b.view(), c.view());
        }
    }
}

test "default config matches the reference at moderate size" {
    var prng = std.Random.DefaultPrng.init(41);
    const rng = prng.random();
    var a = try randomTensor(testing.allocator, rng, &.{ 300, 280 });
    defer a.deinit(testing.allocator);
    var b = try randomTensor(testing.allocator, rng, &.{ 280, 290 });
    defer b.deinit(testing.allocator);
    var c = try Tensor.init(testing.allocator, &.{ 300, 290 });
    defer c.deinit(testing.allocator);

    try runPacked(default_config, a.view(), b.view(), c.view());

    try expectMatchesReference(a.view(), b.view(), c.view());
}

test "non-contiguous inputs and a strided output leave the border untouched" {
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    var at = try randomTensor(testing.allocator, rng, &.{ 23, 37 });
    defer at.deinit(testing.allocator);
    var bw = try randomTensor(testing.allocator, rng, &.{ 23, 58 });
    defer bw.deinit(testing.allocator);
    var cw = try Tensor.full(testing.allocator, &.{ 37, 40 }, 7);
    defer cw.deinit(testing.allocator);
    const a = try at.view().transpose();
    const b = try bw.view().slice(1, 1, 58, 2);
    const c = try cw.view().slice(1, 5, 34, 1);

    try matmulIkj(a, b, c);
    try expectMatchesReference(a, b, c);
    try matmulBlocked(a, b, c);
    try expectMatchesReference(a, b, c);
    inline for (configs) |cfg| {
        try runPacked(cfg, a, b, c);
        try expectMatchesReference(a, b, c);
    }

    for (0..37) |i| {
        for (0..40) |j| {
            if (j < 5 or j >= 34) try testing.expectEqual(7, cw.data[i * 40 + j]);
        }
    }
}

test "mismatched shapes are rejected" {
    var a = try Tensor.zeros(testing.allocator, &.{ 2, 3 });
    defer a.deinit(testing.allocator);
    var c = try Tensor.zeros(testing.allocator, &.{ 2, 2 });
    defer c.deinit(testing.allocator);
    var v = try Tensor.zeros(testing.allocator, &.{3});
    defer v.deinit(testing.allocator);

    try testing.expectError(error.ShapeMismatch, matmulIkj(a.view(), a.view(), c.view()));
    try testing.expectError(error.ShapeMismatch, matmulBlocked(a.view(), v.view(), c.view()));
    try testing.expectError(error.ShapeMismatch, runPacked(default_config, a.view(), a.view(), c.view()));
}

fn allocatingWorkspace(allocator: Allocator) !void {
    var ws = try Packed(default_config).Workspace.init(allocator);
    ws.deinit(allocator);
}

test "allocation failure in workspace init leaks nothing" {
    try testing.checkAllAllocationFailures(testing.allocator, allocatingWorkspace, .{});
}

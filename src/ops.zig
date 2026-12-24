const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const tensor = @import("tensor.zig");
const Tensor = tensor.Tensor;
const View = tensor.View;
const StridedIter = tensor.StridedIter;
const max_rank = tensor.max_rank;

pub const BinaryOp = enum { add, sub, mul, div, pow };
pub const UnaryOp = enum { neg, exp, log, sin, cos, sqrt, abs };
pub const ReduceOp = enum { sum, mean, min, max, prod };

fn assertCanWrite(out: View, input: View) void {
    assert(out.isWritable());
    assert(View.sameLayout(out, input) or !View.overlaps(out, input));
}

fn assertNoAlias(out: View, input: View) void {
    assert(out.isWritable());
    assert(!View.overlaps(out, input));
}

fn broadcastInput(v: View, shape: []const usize) error{ShapeMismatch}!View {
    return v.broadcastTo(shape) catch |e| switch (e) {
        error.ShapeMismatch => error.ShapeMismatch,
        error.RankTooLarge, error.Overflow => unreachable,
    };
}

pub fn binary(comptime op: BinaryOp, a: View, b: View, out: View) error{ShapeMismatch}!void {
    const ab = try broadcastInput(a, out.dims());
    const bb = try broadcastInput(b, out.dims());
    assertCanWrite(out, ab);
    assertCanWrite(out, bb);
    var it = StridedIter(3).init(.{ ab, bb, out });
    while (it.next()) |o| {
        const x = ab.data[o[0]];
        const y = bb.data[o[1]];
        out.data[o[2]] = switch (op) {
            .add => x + y,
            .sub => x - y,
            .mul => x * y,
            .div => x / y,
            .pow => std.math.pow(f64, x, y),
        };
    }
}

pub fn binaryAlloc(allocator: Allocator, comptime op: BinaryOp, a: View, b: View) (tensor.ShapeError || Allocator.Error || error{ShapeMismatch})!Tensor {
    var buf: [max_rank]usize = undefined;
    const t = try Tensor.init(allocator, try tensor.broadcastShape(a.dims(), b.dims(), &buf));
    binary(op, a, b, t.view()) catch unreachable;
    return t;
}

pub fn unary(comptime op: UnaryOp, a: View, out: View) error{ShapeMismatch}!void {
    const ab = try broadcastInput(a, out.dims());
    assertCanWrite(out, ab);
    var it = StridedIter(2).init(.{ ab, out });
    while (it.next()) |o| {
        const x = ab.data[o[0]];
        out.data[o[1]] = switch (op) {
            .neg => -x,
            .exp => @exp(x),
            .log => @log(x),
            .sin => @sin(x),
            .cos => @cos(x),
            .sqrt => @sqrt(x),
            .abs => @abs(x),
        };
    }
}

pub fn unaryAlloc(allocator: Allocator, comptime op: UnaryOp, a: View) (tensor.ShapeError || Allocator.Error)!Tensor {
    const t = try Tensor.init(allocator, a.dims());
    unary(op, a, t.view()) catch unreachable;
    return t;
}

const pairwise_block = 128;

fn pairwiseSum(v: View) f64 {
    const n = v.size();
    if (n <= pairwise_block) {
        var s: f64 = 0;
        var it = StridedIter(1).init(.{v});
        while (it.next()) |o| s += v.data[o[0]];
        return s;
    }
    var axis: usize = 0;
    for (v.dims(), 0..) |d, k| {
        if (d > v.shape[axis]) axis = k;
    }
    const half = v.shape[axis] / 2;
    const lo = v.slice(axis, 0, half, 1) catch unreachable;
    const hi = v.slice(axis, half, v.shape[axis], 1) catch unreachable;
    return pairwiseSum(lo) + pairwiseSum(hi);
}

pub fn reduce(comptime op: ReduceOp, a: View) error{EmptyReduction}!f64 {
    const n = a.size();
    switch (op) {
        .sum => return pairwiseSum(a),
        .mean => {
            if (n == 0) return error.EmptyReduction;
            return pairwiseSum(a) / @as(f64, @floatFromInt(n));
        },
        .prod => {
            var p: f64 = 1;
            var it = StridedIter(1).init(.{a});
            while (it.next()) |o| p *= a.data[o[0]];
            return p;
        },
        .min, .max => {
            if (n == 0) return error.EmptyReduction;
            var it = StridedIter(1).init(.{a});
            var m = a.data[it.next().?[0]];
            while (it.next()) |o| {
                const x = a.data[o[0]];
                if (std.math.isNan(x)) return x;
                if (if (op == .min) x < m else x > m) m = x;
            }
            return m;
        },
    }
}

pub fn reduceAxis(comptime op: ReduceOp, a: View, axis: usize, out: View) error{ InvalidAxis, ShapeMismatch, EmptyReduction }!void {
    if (axis >= a.rank) return error.InvalidAxis;
    var fibers = a;
    fibers.shape[axis] = 1;
    const base = fibers.select(axis, 0) catch unreachable;
    if (!std.mem.eql(usize, base.dims(), out.dims())) return error.ShapeMismatch;
    assertNoAlias(out, a);
    var fiber: View = .{
        .data = a.data,
        .offset = 0,
        .rank = 1,
        .shape = @splat(0),
        .strides = @splat(0),
    };
    fiber.shape[0] = a.shape[axis];
    fiber.strides[0] = a.strides[axis];
    var it = StridedIter(2).init(.{ base, out });
    while (it.next()) |o| {
        fiber.offset = o[0];
        out.data[o[1]] = try reduce(op, fiber);
    }
}

pub fn dot(a: View, b: View) error{ShapeMismatch}!f64 {
    if (a.rank != 1 or b.rank != 1 or a.shape[0] != b.shape[0]) return error.ShapeMismatch;
    var s: f64 = 0;
    for (0..a.shape[0]) |i| s += a.data[a.offset + i * a.strides[0]] * b.data[b.offset + i * b.strides[0]];
    return s;
}

pub fn outer(a: View, b: View, out: View) error{ShapeMismatch}!void {
    if (a.rank != 1 or b.rank != 1 or out.rank != 2) return error.ShapeMismatch;
    if (out.shape[0] != a.shape[0] or out.shape[1] != b.shape[0]) return error.ShapeMismatch;
    assertNoAlias(out, a);
    assertNoAlias(out, b);
    for (0..a.shape[0]) |i| {
        for (0..b.shape[0]) |j| {
            out.data[out.offset + i * out.strides[0] + j * out.strides[1]] =
                a.data[a.offset + i * a.strides[0]] * b.data[b.offset + j * b.strides[0]];
        }
    }
}

pub fn matvec(m: View, x: View, y: View) error{ShapeMismatch}!void {
    if (m.rank != 2 or x.rank != 1 or y.rank != 1) return error.ShapeMismatch;
    if (m.shape[1] != x.shape[0] or m.shape[0] != y.shape[0]) return error.ShapeMismatch;
    assertNoAlias(y, m);
    assertNoAlias(y, x);
    for (0..m.shape[0]) |i| {
        var s: f64 = 0;
        for (0..m.shape[1]) |j| s += m.data[m.offset + i * m.strides[0] + j * m.strides[1]] * x.data[x.offset + j * x.strides[0]];
        y.data[y.offset + i * y.strides[0]] = s;
    }
}

pub fn matmul(a: View, b: View, c: View) error{ShapeMismatch}!void {
    if (a.rank != 2 or b.rank != 2 or c.rank != 2) return error.ShapeMismatch;
    const m = a.shape[0];
    const k = a.shape[1];
    const n = b.shape[1];
    if (b.shape[0] != k or c.shape[0] != m or c.shape[1] != n) return error.ShapeMismatch;
    assertNoAlias(c, a);
    assertNoAlias(c, b);
    for (0..m) |i| {
        for (0..n) |j| {
            var s: f64 = 0;
            for (0..k) |p| s += a.data[a.offset + i * a.strides[0] + p * a.strides[1]] * b.data[b.offset + p * b.strides[0] + j * b.strides[1]];
            c.data[c.offset + i * c.strides[0] + j * c.strides[1]] = s;
        }
    }
}

pub fn batchedMatmul(a: View, b: View, c: View) error{ShapeMismatch}!void {
    if (a.rank != 3 or b.rank != 3 or c.rank != 3) return error.ShapeMismatch;
    if (a.shape[0] != b.shape[0] or a.shape[0] != c.shape[0]) return error.ShapeMismatch;
    for (0..a.shape[0]) |i| {
        try matmul(a.select(0, i) catch unreachable, b.select(0, i) catch unreachable, c.select(0, i) catch unreachable);
    }
}

const testing = std.testing;

fn randomTensor(allocator: Allocator, rng: std.Random, shape: []const usize) !Tensor {
    const t = try Tensor.init(allocator, shape);
    for (t.data) |*x| x.* = rng.float(f64) * 2 - 1;
    return t;
}

fn expectAllClose(expected: View, actual: View, tol: f64) !void {
    try testing.expectEqualSlices(usize, expected.dims(), actual.dims());
    var it = StridedIter(2).init(.{ expected, actual });
    while (it.next()) |o| try testing.expectApproxEqAbs(expected.data[o[0]], actual.data[o[1]], tol);
}

test "binary ops broadcast a row against a column" {
    var col = try Tensor.fromSlice(testing.allocator, &.{ 3, 1 }, &.{ 10, 20, 30 });
    defer col.deinit(testing.allocator);
    var row = try Tensor.fromSlice(testing.allocator, &.{4}, &.{ 1, 2, 3, 4 });
    defer row.deinit(testing.allocator);

    var sum = try binaryAlloc(testing.allocator, .add, col.view(), row.view());
    defer sum.deinit(testing.allocator);
    var diff = try binaryAlloc(testing.allocator, .sub, col.view(), row.view());
    defer diff.deinit(testing.allocator);

    try testing.expectEqualSlices(usize, &.{ 3, 4 }, sum.view().dims());
    try testing.expectEqualSlices(f64, &.{ 11, 12, 13, 14, 21, 22, 23, 24, 31, 32, 33, 34 }, sum.data);
    try testing.expectEqual(26, diff.view().at(&.{ 2, 3 }));
}

test "scalar arithmetic through a rank-0 view" {
    var a = try Tensor.fromSlice(testing.allocator, &.{ 2, 2 }, &.{ 1, 2, 3, 4 });
    defer a.deinit(testing.allocator);
    var s = [_]f64{2};
    const scalar = try View.fromSlice(&s, &.{});

    var scaled = try binaryAlloc(testing.allocator, .mul, a.view(), scalar);
    defer scaled.deinit(testing.allocator);
    var squared = try binaryAlloc(testing.allocator, .pow, a.view(), scalar);
    defer squared.deinit(testing.allocator);
    var halved = try binaryAlloc(testing.allocator, .div, a.view(), scalar);
    defer halved.deinit(testing.allocator);

    try testing.expectEqualSlices(f64, &.{ 2, 4, 6, 8 }, scaled.data);
    try testing.expectEqualSlices(f64, &.{ 1, 4, 9, 16 }, squared.data);
    try testing.expectEqualSlices(f64, &.{ 0.5, 1, 1.5, 2 }, halved.data);
}

test "incompatible broadcast shapes are rejected" {
    var a = try Tensor.zeros(testing.allocator, &.{ 2, 3 });
    defer a.deinit(testing.allocator);
    var b = try Tensor.zeros(testing.allocator, &.{ 4, 3 });
    defer b.deinit(testing.allocator);
    var out = try Tensor.zeros(testing.allocator, &.{ 2, 3 });
    defer out.deinit(testing.allocator);

    try testing.expectError(error.ShapeMismatch, binaryAlloc(testing.allocator, .add, a.view(), b.view()));
    try testing.expectError(error.ShapeMismatch, binary(.add, a.view(), b.view(), out.view()));
    try testing.expectError(error.ShapeMismatch, binary(.add, a.view(), a.view(), b.view()));
}

test "in-place binary and unary" {
    var a = try Tensor.fromSlice(testing.allocator, &.{3}, &.{ 1, 4, 9 });
    defer a.deinit(testing.allocator);
    var b = try Tensor.fromSlice(testing.allocator, &.{3}, &.{ 1, 1, 1 });
    defer b.deinit(testing.allocator);

    try binary(.add, a.view(), b.view(), a.view());
    try unary(.sqrt, a.view(), a.view());

    try testing.expectEqualSlices(f64, &.{ @sqrt(2.0), @sqrt(5.0), @sqrt(10.0) }, a.data);
}

test "unary ops give known values" {
    const pi = std.math.pi;
    const cases = .{
        .{ UnaryOp.neg, [_]f64{ 2, -3 }, [_]f64{ -2, 3 } },
        .{ UnaryOp.exp, [_]f64{ 0, 1 }, [_]f64{ 1, std.math.e } },
        .{ UnaryOp.log, [_]f64{ 1, std.math.e }, [_]f64{ 0, 1 } },
        .{ UnaryOp.sin, [_]f64{ 0, pi / 6.0 }, [_]f64{ 0, 0.5 } },
        .{ UnaryOp.cos, [_]f64{ 0, pi / 3.0 }, [_]f64{ 1, 0.5 } },
        .{ UnaryOp.sqrt, [_]f64{ 4, 2 }, [_]f64{ 2, std.math.sqrt2 } },
        .{ UnaryOp.abs, [_]f64{ -3, 0.5 }, [_]f64{ 3, 0.5 } },
    };

    inline for (cases) |case| {
        const input: [2]f64 = case[1];
        var a = try Tensor.fromSlice(testing.allocator, &.{2}, &input);
        defer a.deinit(testing.allocator);
        var r = try unaryAlloc(testing.allocator, case[0], a.view());
        defer r.deinit(testing.allocator);
        for (case[2], r.data) |expected, actual| try testing.expectApproxEqAbs(expected, actual, 1e-15);
    }
}

test "ops on non-contiguous views match ops on contiguous clones" {
    var prng = std.Random.DefaultPrng.init(1);
    const rng = prng.random();
    var a = try randomTensor(testing.allocator, rng, &.{ 6, 5 });
    defer a.deinit(testing.allocator);
    var b = try randomTensor(testing.allocator, rng, &.{ 5, 6 });
    defer b.deinit(testing.allocator);
    const as = try a.view().slice(0, 0, 6, 2);
    const bt = try (try b.view().transpose()).slice(0, 1, 6, 2);
    var ac = try as.clone(testing.allocator);
    defer ac.deinit(testing.allocator);
    var bc = try bt.clone(testing.allocator);
    defer bc.deinit(testing.allocator);

    var strided = try binaryAlloc(testing.allocator, .mul, as, bt);
    defer strided.deinit(testing.allocator);
    var contiguous = try binaryAlloc(testing.allocator, .mul, ac.view(), bc.view());
    defer contiguous.deinit(testing.allocator);

    try testing.expectEqualSlices(f64, contiguous.data, strided.data);
    try testing.expectEqual(try reduce(.sum, ac.view()), try reduce(.sum, as));
    try testing.expectEqual(try reduce(.max, bc.view()), try reduce(.max, bt));
}

test "sum(A + B) equals sum(A) + sum(B)" {
    var prng = std.Random.DefaultPrng.init(2);
    const rng = prng.random();
    var a = try randomTensor(testing.allocator, rng, &.{ 37, 41 });
    defer a.deinit(testing.allocator);
    var b = try randomTensor(testing.allocator, rng, &.{ 37, 41 });
    defer b.deinit(testing.allocator);

    var ab = try binaryAlloc(testing.allocator, .add, a.view(), b.view());
    defer ab.deinit(testing.allocator);

    const lhs = try reduce(.sum, ab.view());
    const rhs = try reduce(.sum, a.view()) + try reduce(.sum, b.view());
    try testing.expectApproxEqAbs(rhs, lhs, 1e-12);
}

test "pairwise sum beats naive accumulation" {
    const n = 1_000_000;
    var t = try Tensor.full(testing.allocator, &.{n}, 0.1);
    defer t.deinit(testing.allocator);
    var naive: f64 = 0;
    for (t.data) |x| naive += x;

    const pairwise = try reduce(.sum, t.view());

    try testing.expect(@abs(pairwise - 1e5) < @abs(naive - 1e5));
    try testing.expectApproxEqAbs(1e5, pairwise, 1e-9);
}

test "reductions over the whole tensor and along an axis" {
    var a = try Tensor.fromSlice(testing.allocator, &.{ 2, 3 }, &.{ 1, -2, 3, 4, 5, -6 });
    defer a.deinit(testing.allocator);
    var rows = try Tensor.zeros(testing.allocator, &.{2});
    defer rows.deinit(testing.allocator);
    var cols = try Tensor.zeros(testing.allocator, &.{3});
    defer cols.deinit(testing.allocator);

    try reduceAxis(.sum, a.view(), 1, rows.view());
    try reduceAxis(.max, a.view(), 0, cols.view());

    try testing.expectEqual(5, try reduce(.sum, a.view()));
    try testing.expectApproxEqRel(5.0 / 6.0, try reduce(.mean, a.view()), 1e-15);
    try testing.expectEqual(-6, try reduce(.min, a.view()));
    try testing.expectEqual(5, try reduce(.max, a.view()));
    try testing.expectEqual(720, try reduce(.prod, a.view()));
    try testing.expectEqualSlices(f64, &.{ 2, 3 }, rows.data);
    try testing.expectEqualSlices(f64, &.{ 4, 5, 3 }, cols.data);
    try testing.expectError(error.ShapeMismatch, reduceAxis(.sum, a.view(), 0, rows.view()));
    try testing.expectError(error.InvalidAxis, reduceAxis(.sum, a.view(), 2, rows.view()));
}

test "empty reductions" {
    var e = try Tensor.zeros(testing.allocator, &.{ 2, 0 });
    defer e.deinit(testing.allocator);
    var out = try Tensor.full(testing.allocator, &.{2}, 7);
    defer out.deinit(testing.allocator);

    try testing.expectEqual(0, try reduce(.sum, e.view()));
    try testing.expectEqual(1, try reduce(.prod, e.view()));
    try testing.expectError(error.EmptyReduction, reduce(.mean, e.view()));
    try testing.expectError(error.EmptyReduction, reduce(.min, e.view()));
    try reduceAxis(.sum, e.view(), 1, out.view());
    try testing.expectEqualSlices(f64, &.{ 0, 0 }, out.data);
    try testing.expectError(error.EmptyReduction, reduceAxis(.max, e.view(), 1, out.view()));
}

test "min and max propagate NaN" {
    var a = try Tensor.fromSlice(testing.allocator, &.{3}, &.{ 1, std.math.nan(f64), 3 });
    defer a.deinit(testing.allocator);

    try testing.expect(std.math.isNan(try reduce(.min, a.view())));
    try testing.expect(std.math.isNan(try reduce(.max, a.view())));
}

test "dot is symmetric and outer/matvec give hand-computed values" {
    var a = try Tensor.fromSlice(testing.allocator, &.{3}, &.{ 1, 2, 3 });
    defer a.deinit(testing.allocator);
    var b = try Tensor.fromSlice(testing.allocator, &.{2}, &.{ 4, 5 });
    defer b.deinit(testing.allocator);
    var c = try Tensor.fromSlice(testing.allocator, &.{3}, &.{ -1, 0.5, 2 });
    defer c.deinit(testing.allocator);
    var o = try Tensor.zeros(testing.allocator, &.{ 3, 2 });
    defer o.deinit(testing.allocator);
    var y = try Tensor.zeros(testing.allocator, &.{2});
    defer y.deinit(testing.allocator);

    try outer(a.view(), b.view(), o.view());
    try matvec(try o.view().transpose(), a.view(), y.view());

    try testing.expectEqual(try dot(a.view(), c.view()), try dot(c.view(), a.view()));
    try testing.expectEqual(6, try dot(a.view(), c.view()));
    try testing.expectEqualSlices(f64, &.{ 4, 5, 8, 10, 12, 15 }, o.data);
    try testing.expectEqualSlices(f64, &.{ 56, 70 }, y.data);
    try testing.expectError(error.ShapeMismatch, dot(a.view(), b.view()));
    try testing.expectError(error.ShapeMismatch, matvec(o.view(), a.view(), y.view()));
}

test "matmul on rectangular shapes and k = 0" {
    var a = try Tensor.fromSlice(testing.allocator, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 });
    defer a.deinit(testing.allocator);
    var b = try Tensor.fromSlice(testing.allocator, &.{ 3, 1 }, &.{ 7, 8, 9 });
    defer b.deinit(testing.allocator);
    var c = try Tensor.zeros(testing.allocator, &.{ 2, 1 });
    defer c.deinit(testing.allocator);
    var e1 = try Tensor.zeros(testing.allocator, &.{ 2, 0 });
    defer e1.deinit(testing.allocator);
    var e2 = try Tensor.zeros(testing.allocator, &.{ 0, 3 });
    defer e2.deinit(testing.allocator);
    var z = try Tensor.full(testing.allocator, &.{ 2, 3 }, 9);
    defer z.deinit(testing.allocator);

    try matmul(a.view(), b.view(), c.view());
    try matmul(e1.view(), e2.view(), z.view());

    try testing.expectEqualSlices(f64, &.{ 50, 122 }, c.data);
    try testing.expectEqualSlices(f64, &.{ 0, 0, 0, 0, 0, 0 }, z.data);
    try testing.expectError(error.ShapeMismatch, matmul(a.view(), a.view(), c.view()));
}

test "(AB)^T equals B^T A^T" {
    var prng = std.Random.DefaultPrng.init(3);
    const rng = prng.random();
    var a = try randomTensor(testing.allocator, rng, &.{ 7, 5 });
    defer a.deinit(testing.allocator);
    var b = try randomTensor(testing.allocator, rng, &.{ 5, 9 });
    defer b.deinit(testing.allocator);
    var ab = try Tensor.zeros(testing.allocator, &.{ 7, 9 });
    defer ab.deinit(testing.allocator);
    var btat = try Tensor.zeros(testing.allocator, &.{ 9, 7 });
    defer btat.deinit(testing.allocator);

    try matmul(a.view(), b.view(), ab.view());
    try matmul(try b.view().transpose(), try a.view().transpose(), btat.view());

    try expectAllClose(try ab.view().transpose(), btat.view(), 1e-14);
}

test "batchedMatmul equals per-batch matmul" {
    var prng = std.Random.DefaultPrng.init(4);
    const rng = prng.random();
    var a = try randomTensor(testing.allocator, rng, &.{ 3, 4, 2 });
    defer a.deinit(testing.allocator);
    var b = try randomTensor(testing.allocator, rng, &.{ 3, 2, 5 });
    defer b.deinit(testing.allocator);
    var c = try Tensor.zeros(testing.allocator, &.{ 3, 4, 5 });
    defer c.deinit(testing.allocator);
    var single = try Tensor.zeros(testing.allocator, &.{ 4, 5 });
    defer single.deinit(testing.allocator);

    try batchedMatmul(a.view(), b.view(), c.view());

    for (0..3) |i| {
        try matmul(try a.view().select(0, i), try b.view().select(0, i), single.view());
        try expectAllClose(single.view(), try c.view().select(0, i), 0);
    }
    try testing.expectError(error.ShapeMismatch, batchedMatmul(a.view(), a.view(), c.view()));
}

fn allocatingOps(allocator: Allocator) !void {
    var a = try Tensor.fromSlice(allocator, &.{ 2, 1 }, &.{ 1, 2 });
    defer a.deinit(allocator);
    var b = try binaryAlloc(allocator, .add, a.view(), try a.view().transpose());
    defer b.deinit(allocator);
    var c = try unaryAlloc(allocator, .exp, b.view());
    defer c.deinit(allocator);
}

test "allocation failure in allocating ops leaks nothing" {
    try testing.checkAllAllocationFailures(testing.allocator, allocatingOps, .{});
}

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const tensor = @import("tensor.zig");
const Tensor = tensor.Tensor;
const View = tensor.View;
const StridedIter = tensor.StridedIter;

fn at2(v: View, i: usize, j: usize) usize {
    return v.offset + i * v.strides[0] + j * v.strides[1];
}

pub fn luFactor(a: View, piv: []usize) error{ ShapeMismatch, Singular }!void {
    if (a.rank != 2 or a.shape[0] != a.shape[1] or piv.len != a.shape[0]) return error.ShapeMismatch;
    assert(a.isWritable());
    const n = a.shape[0];
    const d = a.data;
    var max_abs: f64 = 0;
    var it = StridedIter(1).init(.{a});
    while (it.next()) |o| max_abs = @max(max_abs, @abs(d[o[0]]));
    const tol = @as(f64, @floatFromInt(n)) * std.math.floatEps(f64) * max_abs;
    for (0..n) |k| {
        var p = k;
        for (k + 1..n) |i| {
            if (@abs(d[at2(a, i, k)]) > @abs(d[at2(a, p, k)])) p = i;
        }
        piv[k] = p;
        const pivot = d[at2(a, p, k)];
        if (!(@abs(pivot) > tol)) return error.Singular;
        if (p != k) {
            for (0..n) |j| std.mem.swap(f64, &d[at2(a, k, j)], &d[at2(a, p, j)]);
        }
        for (k + 1..n) |i| {
            const l = d[at2(a, i, k)] / pivot;
            d[at2(a, i, k)] = l;
            for (k + 1..n) |j| d[at2(a, i, j)] -= l * d[at2(a, k, j)];
        }
    }
}

pub fn luSolve(lu: View, piv: []const usize, b: View) error{ShapeMismatch}!void {
    if (lu.rank != 2 or lu.shape[0] != lu.shape[1] or piv.len != lu.shape[0]) return error.ShapeMismatch;
    const n = lu.shape[0];
    if ((b.rank != 1 and b.rank != 2) or b.shape[0] != n) return error.ShapeMismatch;
    assert(b.isWritable());
    assert(!View.overlaps(b, lu));
    const cols = if (b.rank == 2) b.shape[1] else 1;
    const col_stride = if (b.rank == 2) b.strides[1] else 0;
    const rs = b.strides[0];
    const x = b.data;
    for (0..cols) |c| {
        const base = b.offset + c * col_stride;
        for (piv, 0..) |p, k| {
            assert(p < n);
            if (p != k) std.mem.swap(f64, &x[base + k * rs], &x[base + p * rs]);
        }
        for (0..n) |i| {
            var s = x[base + i * rs];
            for (0..i) |j| s -= lu.data[at2(lu, i, j)] * x[base + j * rs];
            x[base + i * rs] = s;
        }
        var i = n;
        while (i > 0) {
            i -= 1;
            var s = x[base + i * rs];
            for (i + 1..n) |j| s -= lu.data[at2(lu, i, j)] * x[base + j * rs];
            x[base + i * rs] = s / lu.data[at2(lu, i, i)];
        }
    }
}

pub fn solve(allocator: Allocator, a: View, b: View) (tensor.ShapeError || Allocator.Error || error{ ShapeMismatch, Singular })!Tensor {
    if (a.rank != 2 or a.shape[0] != a.shape[1]) return error.ShapeMismatch;
    if ((b.rank != 1 and b.rank != 2) or b.shape[0] != a.shape[0]) return error.ShapeMismatch;
    var lu = try a.clone(allocator);
    defer lu.deinit(allocator);
    const piv = try allocator.alloc(usize, a.shape[0]);
    defer allocator.free(piv);
    var x = try b.clone(allocator);
    errdefer x.deinit(allocator);
    try luFactor(lu.view(), piv);
    luSolve(lu.view(), piv, x.view()) catch unreachable;
    return x;
}

fn scaledTwoNorm(v: View) f64 {
    var scale: f64 = 0;
    var ssq: f64 = 1;
    var it = StridedIter(1).init(.{v});
    while (it.next()) |o| {
        const x = @abs(v.data[o[0]]);
        if (x == 0) continue;
        if (scale < x) {
            const r = scale / x;
            ssq = 1 + ssq * r * r;
            scale = x;
        } else {
            const r = x / scale;
            ssq += r * r;
        }
    }
    return scale * @sqrt(ssq);
}

pub const VectorNorm = enum { one, two, inf };

pub fn vectorNorm(comptime kind: VectorNorm, v: View) error{ShapeMismatch}!f64 {
    if (v.rank != 1) return error.ShapeMismatch;
    if (kind == .two) return scaledTwoNorm(v);
    var acc: f64 = 0;
    for (0..v.shape[0]) |i| {
        const x = @abs(v.data[v.offset + i * v.strides[0]]);
        acc = if (kind == .one) acc + x else @max(acc, x);
    }
    return acc;
}

pub const MatrixNorm = enum { one, inf, frobenius };

pub fn matrixNorm(comptime kind: MatrixNorm, m: View) error{ShapeMismatch}!f64 {
    if (m.rank != 2) return error.ShapeMismatch;
    switch (kind) {
        .frobenius => return scaledTwoNorm(m),
        .one => return matrixNorm(.inf, m.transpose() catch unreachable),
        .inf => {
            var best: f64 = 0;
            for (0..m.shape[0]) |i| {
                var row: f64 = 0;
                for (0..m.shape[1]) |j| row += @abs(m.data[at2(m, i, j)]);
                best = @max(best, row);
            }
            return best;
        },
    }
}

pub fn identity(allocator: Allocator, n: usize) (tensor.ShapeError || Allocator.Error)!Tensor {
    const t = try Tensor.zeros(allocator, &.{ n, n });
    for (0..n) |i| t.data[i * n + i] = 1;
    return t;
}

pub fn diag(allocator: Allocator, v: View) (tensor.ShapeError || Allocator.Error || error{ShapeMismatch})!Tensor {
    if (v.rank != 1) return error.ShapeMismatch;
    const n = v.shape[0];
    const t = try Tensor.zeros(allocator, &.{ n, n });
    for (0..n) |i| t.data[i * n + i] = v.data[v.offset + i * v.strides[0]];
    return t;
}

const testing = std.testing;
const ops = @import("ops.zig");

fn randomTensor(allocator: Allocator, rng: std.Random, shape: []const usize) !Tensor {
    const t = try Tensor.init(allocator, shape);
    for (t.data) |*x| x.* = rng.float(f64) * 2 - 1;
    return t;
}

fn residual(allocator: Allocator, a: View, x: View, b: View) !f64 {
    var ax = try Tensor.zeros(allocator, b.dims());
    defer ax.deinit(allocator);
    try ops.matvec(a, x, ax.view());
    try ops.binary(.sub, ax.view(), b, ax.view());
    return try vectorNorm(.inf, ax.view()) / (try matrixNorm(.inf, a) * try vectorNorm(.inf, x));
}

test "PA = LU for random matrices" {
    var prng = std.Random.DefaultPrng.init(10);
    const rng = prng.random();
    for ([_]usize{ 1, 2, 5, 17, 64 }) |n| {
        var a = try randomTensor(testing.allocator, rng, &.{ n, n });
        defer a.deinit(testing.allocator);
        var lu = try a.view().clone(testing.allocator);
        defer lu.deinit(testing.allocator);
        const piv = try testing.allocator.alloc(usize, n);
        defer testing.allocator.free(piv);

        try luFactor(lu.view(), piv);

        var l = try identity(testing.allocator, n);
        defer l.deinit(testing.allocator);
        var u = try Tensor.zeros(testing.allocator, &.{ n, n });
        defer u.deinit(testing.allocator);
        for (0..n) |i| {
            for (0..n) |j| {
                if (j < i) l.data[i * n + j] = lu.data[i * n + j] else u.data[i * n + j] = lu.data[i * n + j];
            }
        }
        var prod = try Tensor.zeros(testing.allocator, &.{ n, n });
        defer prod.deinit(testing.allocator);
        try ops.matmul(l.view(), u.view(), prod.view());
        var pa = try a.view().clone(testing.allocator);
        defer pa.deinit(testing.allocator);
        for (piv, 0..) |p, k| {
            for (0..n) |j| std.mem.swap(f64, &pa.data[k * n + j], &pa.data[p * n + j]);
        }
        try ops.binary(.sub, pa.view(), prod.view(), pa.view());
        const rel = try matrixNorm(.frobenius, pa.view()) / try matrixNorm(.frobenius, a.view());
        try testing.expect(rel < 1e-13);
    }
}

test "solve has small residual for vector and matrix right-hand sides" {
    var prng = std.Random.DefaultPrng.init(11);
    const rng = prng.random();
    const n = 64;
    var a = try randomTensor(testing.allocator, rng, &.{ n, n });
    defer a.deinit(testing.allocator);
    var b = try randomTensor(testing.allocator, rng, &.{n});
    defer b.deinit(testing.allocator);
    var bm = try randomTensor(testing.allocator, rng, &.{ n, 3 });
    defer bm.deinit(testing.allocator);

    var x = try solve(testing.allocator, a.view(), b.view());
    defer x.deinit(testing.allocator);
    var xm = try solve(testing.allocator, a.view(), bm.view());
    defer xm.deinit(testing.allocator);

    try testing.expect(try residual(testing.allocator, a.view(), x.view(), b.view()) < 1e-13);
    for (0..3) |c| {
        const xc = try xm.view().select(1, c);
        const bc = try bm.view().select(1, c);
        try testing.expect(try residual(testing.allocator, a.view(), xc, bc) < 1e-13);
    }
}

test "A times I equals A" {
    var prng = std.Random.DefaultPrng.init(12);
    var a = try randomTensor(testing.allocator, prng.random(), &.{ 4, 6 });
    defer a.deinit(testing.allocator);
    var eye = try identity(testing.allocator, 6);
    defer eye.deinit(testing.allocator);
    var c = try Tensor.zeros(testing.allocator, &.{ 4, 6 });
    defer c.deinit(testing.allocator);

    try ops.matmul(a.view(), eye.view(), c.view());

    try testing.expectEqualSlices(f64, a.data, c.data);
}

test "singular and malformed systems are rejected" {
    var s = try Tensor.fromSlice(testing.allocator, &.{ 2, 2 }, &.{ 1, 2, 2, 4 });
    defer s.deinit(testing.allocator);
    var z = try Tensor.zeros(testing.allocator, &.{ 3, 3 });
    defer z.deinit(testing.allocator);
    var r = try Tensor.zeros(testing.allocator, &.{ 2, 3 });
    defer r.deinit(testing.allocator);
    var b2 = try Tensor.zeros(testing.allocator, &.{2});
    defer b2.deinit(testing.allocator);
    var b3 = try Tensor.zeros(testing.allocator, &.{3});
    defer b3.deinit(testing.allocator);

    try testing.expectError(error.Singular, solve(testing.allocator, s.view(), b2.view()));
    try testing.expectError(error.Singular, solve(testing.allocator, z.view(), b3.view()));
    try testing.expectError(error.ShapeMismatch, solve(testing.allocator, r.view(), b2.view()));
    try testing.expectError(error.ShapeMismatch, solve(testing.allocator, s.view(), b3.view()));
}

test "Hilbert matrix: small residual despite large forward error" {
    const n = 10;
    var h = try Tensor.init(testing.allocator, &.{ n, n });
    defer h.deinit(testing.allocator);
    for (0..n) |i| {
        for (0..n) |j| h.data[i * n + j] = 1.0 / @as(f64, @floatFromInt(i + j + 1));
    }
    var ones = try Tensor.full(testing.allocator, &.{n}, 1);
    defer ones.deinit(testing.allocator);
    var b = try Tensor.zeros(testing.allocator, &.{n});
    defer b.deinit(testing.allocator);
    try ops.matvec(h.view(), ones.view(), b.view());

    var x = try solve(testing.allocator, h.view(), b.view());
    defer x.deinit(testing.allocator);

    var err = try x.view().clone(testing.allocator);
    defer err.deinit(testing.allocator);
    try ops.binary(.sub, err.view(), ones.view(), err.view());
    const forward = try vectorNorm(.inf, err.view());
    try testing.expect(try residual(testing.allocator, h.view(), x.view(), b.view()) < 1e-13);
    try testing.expect(forward > 1e-8);
    try testing.expect(forward < 1e-1);
}

test "norms give hand-computed values and avoid overflow" {
    var v = try Tensor.fromSlice(testing.allocator, &.{2}, &.{ 3, -4 });
    defer v.deinit(testing.allocator);
    var m = try Tensor.fromSlice(testing.allocator, &.{ 2, 2 }, &.{ 1, -2, 3, 4 });
    defer m.deinit(testing.allocator);
    var big = try Tensor.full(testing.allocator, &.{2}, 1e200);
    defer big.deinit(testing.allocator);
    var tiny = try Tensor.full(testing.allocator, &.{2}, 1e-200);
    defer tiny.deinit(testing.allocator);

    try testing.expectEqual(7, try vectorNorm(.one, v.view()));
    try testing.expectEqual(5, try vectorNorm(.two, v.view()));
    try testing.expectEqual(4, try vectorNorm(.inf, v.view()));
    try testing.expectEqual(6, try matrixNorm(.one, m.view()));
    try testing.expectEqual(7, try matrixNorm(.inf, m.view()));
    try testing.expectApproxEqRel(@sqrt(30.0), try matrixNorm(.frobenius, m.view()), 1e-15);
    try testing.expectApproxEqRel(1e200 * std.math.sqrt2, try vectorNorm(.two, big.view()), 1e-15);
    try testing.expectApproxEqRel(1e-200 * std.math.sqrt2, try vectorNorm(.two, tiny.view()), 1e-15);
    try testing.expectError(error.ShapeMismatch, vectorNorm(.two, m.view()));
    try testing.expectError(error.ShapeMismatch, matrixNorm(.one, v.view()));
}

test "identity and diag" {
    var v = try Tensor.fromSlice(testing.allocator, &.{3}, &.{ 1, 2, 3 });
    defer v.deinit(testing.allocator);

    var eye = try identity(testing.allocator, 2);
    defer eye.deinit(testing.allocator);
    var d = try diag(testing.allocator, v.view());
    defer d.deinit(testing.allocator);

    try testing.expectEqualSlices(f64, &.{ 1, 0, 0, 1 }, eye.data);
    try testing.expectEqualSlices(f64, &.{ 1, 0, 0, 0, 2, 0, 0, 0, 3 }, d.data);
    try testing.expectError(error.ShapeMismatch, diag(testing.allocator, eye.view()));
}

fn allocatingLinalg(allocator: Allocator) !void {
    var a = try Tensor.fromSlice(allocator, &.{ 2, 2 }, &.{ 2, 1, 1, 3 });
    defer a.deinit(allocator);
    var b = try Tensor.fromSlice(allocator, &.{2}, &.{ 1, 2 });
    defer b.deinit(allocator);
    var x = try solve(allocator, a.view(), b.view());
    defer x.deinit(allocator);
    var eye = try identity(allocator, 3);
    defer eye.deinit(allocator);
    var d = try diag(allocator, b.view());
    defer d.deinit(allocator);
}

test "allocation failure in linalg leaks nothing" {
    try testing.checkAllAllocationFailures(testing.allocator, allocatingLinalg, .{});
}

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const tensor = @import("tensor.zig");
const Tensor = tensor.Tensor;
const View = tensor.View;
const StridedIter = tensor.StridedIter;
const RowIter = tensor.RowIter;
const max_rank = tensor.max_rank;
const gemm = @import("gemm.zig");
const Pool = @import("pool.zig").Pool;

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

const W = std.simd.suggestVectorLength(f64) orelse 1;
const V = @Vector(W, f64);

const sum_block = 1024;
// 4 accumulators hide FP-add latency; 1 suffices on AVX-512 but halves AVX2 throughput (docs/benchmarks.md, E4).
const sum_accs = 4;

fn applyBinary(comptime op: BinaryOp, comptime T: type, x: T, y: T) T {
    return switch (op) {
        .add => x + y,
        .sub => x - y,
        .mul => x * y,
        .div => x / y,
        .pow => std.math.pow(f64, x, y),
    };
}

fn applyUnary(comptime op: UnaryOp, comptime T: type, x: T) T {
    return switch (op) {
        .neg => -x,
        .exp => @exp(x),
        .log => @log(x),
        .sin => @sin(x),
        .cos => @cos(x),
        .sqrt => @sqrt(x),
        .abs => @abs(x),
    };
}

fn flatSlice(v: View) []f64 {
    return v.data[v.offset..][0..v.size()];
}

fn flatBinary(comptime op: BinaryOp, x: []const f64, y: []const f64, z: []f64) void {
    var i: usize = 0;
    if (op != .pow) {
        while (i + W <= z.len) : (i += W) {
            const xv: V = x[i..][0..W].*;
            const yv: V = y[i..][0..W].*;
            z[i..][0..W].* = applyBinary(op, V, xv, yv);
        }
    }
    while (i < z.len) : (i += 1) z[i] = applyBinary(op, f64, x[i], y[i]);
}

fn flatUnary(comptime op: UnaryOp, x: []const f64, z: []f64) void {
    const arithmetic = switch (op) {
        .neg, .abs, .sqrt => true,
        .exp, .log, .sin, .cos => false,
    };
    var i: usize = 0;
    if (arithmetic) {
        while (i + W <= z.len) : (i += W) {
            const xv: V = x[i..][0..W].*;
            z[i..][0..W].* = applyUnary(op, V, xv);
        }
    }
    while (i < z.len) : (i += 1) z[i] = applyUnary(op, f64, x[i]);
}

pub fn binaryReference(comptime op: BinaryOp, a: View, b: View, out: View) error{ShapeMismatch}!void {
    const ab = try broadcastInput(a, out.dims());
    const bb = try broadcastInput(b, out.dims());
    assertCanWrite(out, ab);
    assertCanWrite(out, bb);
    var it = StridedIter(3).init(.{ ab, bb, out });
    while (it.next()) |o| out.data[o[2]] = applyBinary(op, f64, ab.data[o[0]], bb.data[o[1]]);
}

pub fn binary(comptime op: BinaryOp, a: View, b: View, out: View) error{ShapeMismatch}!void {
    const ab = try broadcastInput(a, out.dims());
    const bb = try broadcastInput(b, out.dims());
    assertCanWrite(out, ab);
    assertCanWrite(out, bb);
    if (out.size() == 0) return;
    if (ab.isContiguous() and bb.isContiguous() and out.isContiguous()) {
        flatBinary(op, flatSlice(ab), flatSlice(bb), flatSlice(out));
        return;
    }
    var rows = RowIter(3).init(.{ ab, bb, out });
    const len = rows.len;
    const sa = rows.strides[0];
    const sb = rows.strides[1];
    const so = rows.strides[2];
    const unit = std.mem.allEqual(usize, &rows.strides, 1);
    while (rows.next()) |o| {
        if (unit) {
            flatBinary(op, ab.data[o[0]..][0..len], bb.data[o[1]..][0..len], out.data[o[2]..][0..len]);
        } else {
            for (0..len) |j| out.data[o[2] + j * so] = applyBinary(op, f64, ab.data[o[0] + j * sa], bb.data[o[1] + j * sb]);
        }
    }
}

pub fn binaryAlloc(allocator: Allocator, comptime op: BinaryOp, a: View, b: View) (tensor.ShapeError || Allocator.Error || error{ShapeMismatch})!Tensor {
    var buf: [max_rank]usize = undefined;
    const t = try Tensor.init(allocator, try tensor.broadcastShape(a.dims(), b.dims(), &buf));
    binary(op, a, b, t.view()) catch unreachable;
    return t;
}

pub fn unaryReference(comptime op: UnaryOp, a: View, out: View) error{ShapeMismatch}!void {
    const ab = try broadcastInput(a, out.dims());
    assertCanWrite(out, ab);
    var it = StridedIter(2).init(.{ ab, out });
    while (it.next()) |o| out.data[o[1]] = applyUnary(op, f64, ab.data[o[0]]);
}

pub fn unary(comptime op: UnaryOp, a: View, out: View) error{ShapeMismatch}!void {
    const ab = try broadcastInput(a, out.dims());
    assertCanWrite(out, ab);
    if (out.size() == 0) return;
    if (ab.isContiguous() and out.isContiguous()) {
        flatUnary(op, flatSlice(ab), flatSlice(out));
        return;
    }
    var rows = RowIter(2).init(.{ ab, out });
    const len = rows.len;
    const sa = rows.strides[0];
    const so = rows.strides[1];
    const unit = std.mem.allEqual(usize, &rows.strides, 1);
    while (rows.next()) |o| {
        if (unit) {
            flatUnary(op, ab.data[o[0]..][0..len], out.data[o[1]..][0..len]);
        } else {
            for (0..len) |j| out.data[o[1] + j * so] = applyUnary(op, f64, ab.data[o[0] + j * sa]);
        }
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

fn flatSum(x: []const f64) f64 {
    if (x.len > sum_block) {
        const half = x.len / 2;
        return flatSum(x[0..half]) + flatSum(x[half..]);
    }
    const step = sum_accs * W;
    var acc: [sum_accs]V = undefined;
    inline for (0..sum_accs) |k| acc[k] = @splat(0);
    var i: usize = 0;
    while (i + step <= x.len) : (i += step) {
        inline for (0..sum_accs) |k| acc[k] += @as(V, x[i + k * W ..][0..W].*);
    }
    inline for (1..sum_accs) |k| acc[0] += acc[k];
    var s = @reduce(.Add, acc[0]);
    while (i < x.len) : (i += 1) s += x[i];
    return s;
}

fn flatProd(x: []const f64) f64 {
    var i: usize = 0;
    var acc: V = @splat(1);
    while (i + W <= x.len) : (i += W) acc *= @as(V, x[i..][0..W].*);
    var p = @reduce(.Mul, acc);
    while (i < x.len) : (i += 1) p *= x[i];
    return p;
}

fn firstNan(x: []const f64) ?f64 {
    for (x) |e| {
        if (std.math.isNan(e)) return e;
    }
    return null;
}

const minmax_accs = 4;

// A plain select lowers to one vmaxpd/vminpd; @min/@max add a NaN fixup per lane. NaNs are caught by the mask instead.
fn combine(comptime op: ReduceOp, acc: V, v: V) V {
    return if (op == .min) @select(f64, v < acc, v, acc) else @select(f64, v > acc, v, acc);
}

fn flatMinMax(comptime op: ReduceOp, x: []const f64) f64 {
    const step = minmax_accs * W;
    var i: usize = 0;
    var m = x[0];
    if (x.len >= step) {
        var acc: [minmax_accs]V = undefined;
        inline for (0..minmax_accs) |k| acc[k] = x[k * W ..][0..W].*;
        var nan = acc[0] != acc[0];
        inline for (1..minmax_accs) |k| nan = nan | (acc[k] != acc[k]);
        i = step;
        while (i + step <= x.len) : (i += step) {
            inline for (0..minmax_accs) |k| {
                const v: V = x[i + k * W ..][0..W].*;
                nan = nan | (v != v);
                acc[k] = combine(op, acc[k], v);
            }
        }
        if (@reduce(.Or, nan)) return firstNan(x).?;
        inline for (1..minmax_accs) |k| acc[0] = combine(op, acc[0], acc[k]);
        m = if (op == .min) @reduce(.Min, acc[0]) else @reduce(.Max, acc[0]);
    }
    while (i < x.len) : (i += 1) {
        const e = x[i];
        if (std.math.isNan(e)) return firstNan(x).?;
        if (if (op == .min) e < m else e > m) m = e;
    }
    return m;
}

pub fn reduceReference(comptime op: ReduceOp, a: View) error{EmptyReduction}!f64 {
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

pub fn reduce(comptime op: ReduceOp, a: View) error{EmptyReduction}!f64 {
    if (a.size() == 0 or !a.isContiguous()) return reduceReference(op, a);
    const x = flatSlice(a);
    return switch (op) {
        .sum => flatSum(x),
        .mean => flatSum(x) / @as(f64, @floatFromInt(x.len)),
        .prod => flatProdTree(x),
        .min, .max => flatMinMax(op, x),
    };
}

fn axisBase(a: View, axis: usize, out: View) error{ InvalidAxis, ShapeMismatch }!View {
    if (axis >= a.rank) return error.InvalidAxis;
    var fibers = a;
    fibers.shape[axis] = 1;
    const base = fibers.select(axis, 0) catch unreachable;
    if (!std.mem.eql(usize, base.dims(), out.dims())) return error.ShapeMismatch;
    assertNoAlias(out, a);
    return base;
}

fn reduceFibers(comptime op: ReduceOp, a: View, axis: usize, base: View, out: View) error{EmptyReduction}!void {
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

pub fn reduceAxis(comptime op: ReduceOp, a: View, axis: usize, out: View) error{ InvalidAxis, ShapeMismatch, EmptyReduction }!void {
    return reduceFibers(op, a, axis, try axisBase(a, axis, out), out);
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

// Minimum elements per worker, from the grain sweep (docs/benchmarks.md, 5a).
const elementwise_grain = 4096;
const reduce_grain = 8192;

fn workerCount(n: usize, size: usize, grain: usize) usize {
    return std.math.clamp(n / grain, 1, size);
}

fn chunkStart(aligned: bool, n: usize, offset: usize, w: usize, i: usize) usize {
    if (i == 0) return 0;
    if (i == w) return n;
    const raw = n * i / w;
    if (!aligned) return raw;
    const abs = (offset + raw) & ~@as(usize, 7);
    return @min(n, abs -| offset);
}

fn Split(comptime k: usize) type {
    return struct { views: [k]View, axis: usize, flat: bool };
}

fn prepareSplit(comptime k: usize, views: [k]View, flat_split: bool) Split(k) {
    const out = views[k - 1];
    var all_contiguous = true;
    for (views) |v| all_contiguous = all_contiguous and v.isContiguous();
    if (flat_split and all_contiguous) {
        var flat: [k]View = undefined;
        for (views, &flat) |v, *f| f.* = v.reshape(&.{v.size()}) catch unreachable;
        return .{ .views = flat, .axis = 0, .flat = true };
    }
    var axis: usize = 0;
    for (out.dims(), 0..) |d, j| {
        if (d > out.shape[axis]) axis = j;
    }
    return .{ .views = views, .axis = axis, .flat = false };
}

fn splitChunk(comptime k: usize, s: Split(k), i: usize, w: usize) [k]View {
    const out = s.views[k - 1];
    const axis = if (out.shape[0] >= w) 0 else s.axis;
    const len = out.shape[axis];
    const lo = chunkStart(s.flat, len, out.offset, w, i);
    const hi = chunkStart(s.flat, len, out.offset, w, i + 1);
    var parts: [k]View = undefined;
    for (s.views, &parts) |v, *p| p.* = v.slice(axis, lo, hi, 1) catch unreachable;
    return parts;
}

pub fn binaryParallel(pool: *Pool, comptime op: BinaryOp, a: View, b: View, out: View) error{ShapeMismatch}!void {
    const ab = try broadcastInput(a, out.dims());
    const bb = try broadcastInput(b, out.dims());
    assertCanWrite(out, ab);
    assertCanWrite(out, bb);
    const workers = workerCount(out.size(), pool.size(), elementwise_grain);
    if (workers == 1 or out.rank == 0) return binary(op, ab, bb, out);
    const Job = struct {
        s: Split(3),
        fn run(j: @This(), i: usize, w: usize) void {
            const p = splitChunk(3, j.s, i, w);
            binary(op, p[0], p[1], p[2]) catch unreachable;
        }
    };
    pool.run(workers, Job{ .s = prepareSplit(3, .{ ab, bb, out }, true) }, Job.run);
}

pub fn unaryParallel(pool: *Pool, comptime op: UnaryOp, a: View, out: View) error{ShapeMismatch}!void {
    const ab = try broadcastInput(a, out.dims());
    assertCanWrite(out, ab);
    const workers = workerCount(out.size(), pool.size(), elementwise_grain);
    if (workers == 1 or out.rank == 0) return unary(op, ab, out);
    const Job = struct {
        s: Split(2),
        fn run(j: @This(), i: usize, w: usize) void {
            const p = splitChunk(2, j.s, i, w);
            unary(op, p[0], p[1]) catch unreachable;
        }
    };
    pool.run(workers, Job{ .s = prepareSplit(2, .{ ab, out }, true) }, Job.run);
}

// The tree sum splits into up to 8 leaves per worker.
const max_reduce_workers = 16;
const max_leaves = 8 * max_reduce_workers;
const prod_block = 64 * 1024;
const prod_chunks = 64;

fn treeLeaves(start: usize, len: usize, depth: usize, leaves: *[max_leaves][2]usize, count: *usize) void {
    if (depth == 0 or len <= sum_block) {
        leaves[count.*] = .{ start, len };
        count.* += 1;
        return;
    }
    const half = len / 2;
    treeLeaves(start, half, depth - 1, leaves, count);
    treeLeaves(start + half, len - half, depth - 1, leaves, count);
}

fn combineTree(len: usize, depth: usize, partial: []const f64, next: *usize) f64 {
    if (depth == 0 or len <= sum_block) {
        next.* += 1;
        return partial[next.* - 1];
    }
    const half = len / 2;
    const left = combineTree(half, depth - 1, partial, next);
    return left + combineTree(len - half, depth - 1, partial, next);
}

fn flatProdTree(x: []const f64) f64 {
    if (x.len <= prod_block) return flatProd(x);
    var p: f64 = 1;
    for (0..prod_chunks) |c| p *= flatProd(x[x.len * c / prod_chunks .. x.len * (c + 1) / prod_chunks]);
    return p;
}

fn parallelSum(pool: *Pool, x: []const f64, workers: usize) f64 {
    var partial: [max_leaves]f64 = undefined;
    const depth = std.math.log2_int_ceil(usize, 8 * workers);
    var leaves: [max_leaves][2]usize = undefined;
    var count: usize = 0;
    treeLeaves(0, x.len, depth, &leaves, &count);
    const Job = struct {
        x: []const f64,
        leaves: []const [2]usize,
        partial: *[max_leaves]f64,
        fn run(j: @This(), i: usize, w: usize) void {
            const n = j.leaves.len;
            for (n * i / w..n * (i + 1) / w) |l| j.partial[l] = flatSum(j.x[j.leaves[l][0]..][0..j.leaves[l][1]]);
        }
    };
    pool.run(@min(workers, count), Job{ .x = x, .leaves = leaves[0..count], .partial = &partial }, Job.run);
    var next: usize = 0;
    return combineTree(x.len, depth, partial[0..count], &next);
}

pub fn reduceParallel(pool: *Pool, comptime op: ReduceOp, a: View) error{EmptyReduction}!f64 {
    const n = a.size();
    if (n == 0 or !a.isContiguous()) return reduce(op, a);
    const x = flatSlice(a);
    if (op == .prod) {
        const workers = @min(prod_chunks, workerCount(n, pool.size(), reduce_grain));
        if (workers == 1 or n <= prod_block) return flatProdTree(x);
        var partial: [prod_chunks]f64 = undefined;
        const Job = struct {
            x: []const f64,
            partial: *[prod_chunks]f64,
            fn run(j: @This(), i: usize, w: usize) void {
                for (prod_chunks * i / w..prod_chunks * (i + 1) / w) |c| {
                    j.partial[c] = flatProd(j.x[j.x.len * c / prod_chunks .. j.x.len * (c + 1) / prod_chunks]);
                }
            }
        };
        pool.run(workers, Job{ .x = x, .partial = &partial }, Job.run);
        var p: f64 = 1;
        for (partial) |c| p *= c;
        return p;
    }
    const workers = @min(max_reduce_workers, workerCount(n, pool.size(), reduce_grain));
    if (workers == 1) return reduce(op, a);
    switch (op) {
        .sum => return parallelSum(pool, x, workers),
        .mean => return parallelSum(pool, x, workers) / @as(f64, @floatFromInt(n)),
        .min, .max => {
            var partial: [max_leaves]f64 = undefined;
            const Job = struct {
                x: []const f64,
                partial: *[max_leaves]f64,
                fn run(j: @This(), i: usize, w: usize) void {
                    j.partial[i] = flatMinMax(op, j.x[j.x.len * i / w .. j.x.len * (i + 1) / w]);
                }
            };
            pool.run(workers, Job{ .x = x, .partial = &partial }, Job.run);
            var m = partial[0];
            for (partial[0..workers]) |v| {
                if (std.math.isNan(v)) return v;
                if (if (op == .min) v < m else v > m) m = v;
            }
            return m;
        },
        .prod => unreachable,
    }
}

pub fn reduceAxisParallel(pool: *Pool, comptime op: ReduceOp, a: View, axis: usize, out: View) error{ InvalidAxis, ShapeMismatch, EmptyReduction }!void {
    const base = try axisBase(a, axis, out);
    const workers = @min(out.size(), workerCount(a.size(), pool.size(), reduce_grain));
    if (workers <= 1 or a.shape[axis] == 0 or out.rank == 0) return reduceFibers(op, a, axis, base, out);
    const Job = struct {
        a: View,
        axis: usize,
        s: Split(2),
        fn run(j: @This(), i: usize, w: usize) void {
            const p = splitChunk(2, j.s, i, w);
            reduceFibers(op, j.a, j.axis, p[0], p[1]) catch unreachable;
        }
    };
    pool.run(workers, Job{ .a = a, .axis = axis, .s = prepareSplit(2, .{ base, out }, false) }, Job.run);
}

pub const ContractWorkspace = gemm.Packed(gemm.default_config).Workspace;

pub const ContractError = tensor.ShapeError || Allocator.Error || error{ InvalidAxis, ShapeMismatch };

fn contractionOperand(allocator: Allocator, v: View, groups: []const usize, copy: *?Tensor) (tensor.ShapeError || Allocator.Error)!View {
    if (v.merge(groups)) |m| return m else |_| {}
    copy.* = try v.clone(allocator);
    return copy.*.?.view().merge(groups) catch unreachable;
}

pub fn tensordot(allocator: Allocator, ws: *const ContractWorkspace, a: View, axes_a: []const usize, b: View, axes_b: []const usize) ContractError!Tensor {
    if (axes_a.len != axes_b.len) return error.ShapeMismatch;
    const nc = axes_a.len;
    var in_a: [max_rank]bool = @splat(false);
    var in_b: [max_rank]bool = @splat(false);
    for (axes_a, axes_b) |x, y| {
        if (x >= a.rank or y >= b.rank or in_a[x] or in_b[y]) return error.InvalidAxis;
        in_a[x] = true;
        in_b[y] = true;
        if (a.shape[x] != b.shape[y]) return error.ShapeMismatch;
    }
    const nfa = a.rank - nc;
    const nfb = b.rank - nc;
    if (nfa + nfb > max_rank) return error.RankTooLarge;

    var perm_a: [max_rank]usize = undefined;
    var perm_b: [max_rank]usize = undefined;
    var out_shape: [max_rank]usize = undefined;
    var fa: usize = 0;
    for (0..a.rank) |k| {
        if (in_a[k]) continue;
        perm_a[fa] = k;
        out_shape[fa] = a.shape[k];
        fa += 1;
    }
    @memcpy(perm_a[nfa..a.rank], axes_a);
    @memcpy(perm_b[0..nc], axes_b);
    var fb: usize = nc;
    for (0..b.rank) |k| {
        if (in_b[k]) continue;
        perm_b[fb] = k;
        out_shape[nfa + fb - nc] = b.shape[k];
        fb += 1;
    }
    const pa = a.permute(perm_a[0..a.rank]) catch unreachable;
    const pb = b.permute(perm_b[0..b.rank]) catch unreachable;

    var out = try Tensor.init(allocator, out_shape[0 .. nfa + nfb]);
    errdefer out.deinit(allocator);
    var copy_a: ?Tensor = null;
    defer if (copy_a) |*t| t.deinit(allocator);
    var copy_b: ?Tensor = null;
    defer if (copy_b) |*t| t.deinit(allocator);
    const a2 = try contractionOperand(allocator, pa, &.{ nfa, nc }, &copy_a);
    const b2 = try contractionOperand(allocator, pb, &.{ nc, nfb }, &copy_b);
    const c2 = out.view().merge(&.{ nfa, nfb }) catch unreachable;
    gemm.Packed(gemm.default_config).matmul(ws, a2, b2, c2) catch unreachable;
    return out;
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

const binary_ops = .{ BinaryOp.add, BinaryOp.sub, BinaryOp.mul, BinaryOp.div, BinaryOp.pow };
const unary_ops = .{ UnaryOp.neg, UnaryOp.exp, UnaryOp.log, UnaryOp.sin, UnaryOp.cos, UnaryOp.sqrt, UnaryOp.abs };

fn positiveTensor(rng: std.Random, shape: []const usize) !Tensor {
    const t = try Tensor.init(testing.allocator, shape);
    for (t.data) |*x| x.* = 0.1 + rng.float(f64) * 1.9;
    return t;
}

fn expectBitwise(expected: View, actual: View) !void {
    var it = StridedIter(2).init(.{ expected, actual });
    while (it.next()) |o| {
        try testing.expectEqual(@as(u64, @bitCast(expected.data[o[0]])), @as(u64, @bitCast(actual.data[o[1]])));
    }
}

test "elementwise fast paths match the reference bitwise on every layout" {
    var prng = std.Random.DefaultPrng.init(50);
    const rng = prng.random();
    var m = try positiveTensor(rng, &.{ 5, 37 });
    defer m.deinit(testing.allocator);
    var mt = try positiveTensor(rng, &.{ 37, 5 });
    defer mt.deinit(testing.allocator);
    var wide = try positiveTensor(rng, &.{ 5, 74 });
    defer wide.deinit(testing.allocator);
    var col = try positiveTensor(rng, &.{ 5, 1 });
    defer col.deinit(testing.allocator);
    var row = try positiveTensor(rng, &.{37});
    defer row.deinit(testing.allocator);
    var s = [_]f64{1.7};
    const scalar = try View.fromSlice(&s, &.{});
    const t = try mt.view().transpose();
    const stepped = try wide.view().slice(1, 0, 74, 2);
    const pairs = [_][2]View{ .{ m.view(), m.view() }, .{ t, m.view() }, .{ stepped, t }, .{ col.view(), row.view() }, .{ m.view(), scalar } };
    var ref = try Tensor.init(testing.allocator, &.{ 5, 37 });
    defer ref.deinit(testing.allocator);
    var out = try Tensor.init(testing.allocator, &.{ 5, 37 });
    defer out.deinit(testing.allocator);
    var out_t_buf = try Tensor.init(testing.allocator, &.{ 37, 5 });
    defer out_t_buf.deinit(testing.allocator);
    const out_t = try out_t_buf.view().transpose();
    var r0 = [_]f64{ 0, 0 };
    const ref0 = try View.fromSlice(r0[0..1], &.{});
    const out0 = try View.fromSlice(r0[1..2], &.{});

    {
        for (pairs) |p| {
            inline for (binary_ops) |op| {
                try binaryReference(op, p[0], p[1], ref.view());
                try binary(op, p[0], p[1], out.view());
                try expectBitwise(ref.view(), out.view());
                try binary(op, p[0], p[1], out_t);
                try expectBitwise(ref.view(), out_t);
            }
            inline for (unary_ops) |op| {
                try unaryReference(op, p[0], ref.view());
                try unary(op, p[0], out.view());
                try expectBitwise(ref.view(), out.view());
                try unary(op, p[0], out_t);
                try expectBitwise(ref.view(), out_t);
            }
        }
        try binaryReference(.mul, scalar, scalar, ref0);
        try binary(.mul, scalar, scalar, out0);
        try expectBitwise(ref0, out0);
    }
}

test "in-place fast paths match the reference bitwise" {
    var prng = std.Random.DefaultPrng.init(51);
    const rng = prng.random();
    var a = try positiveTensor(rng, &.{ 6, 41 });
    defer a.deinit(testing.allocator);
    var b = try positiveTensor(rng, &.{ 6, 41 });
    defer b.deinit(testing.allocator);
    var ref = try Tensor.init(testing.allocator, &.{ 6, 41 });
    defer ref.deinit(testing.allocator);
    try binaryReference(.div, a.view(), b.view(), ref.view());
    try unaryReference(.sqrt, ref.view(), ref.view());

    try binary(.div, a.view(), b.view(), a.view());
    try unary(.sqrt, a.view(), a.view());

    try expectBitwise(ref.view(), a.view());
}

fn compensatedSum(x: []const f64) [2]f64 {
    var s: f64 = 0;
    var c: f64 = 0;
    var abs: f64 = 0;
    for (x) |v| {
        const y = v - c;
        const t = s + y;
        c = (t - s) - y;
        s = t;
        abs += @abs(v);
    }
    return .{ s, abs };
}

test "fast reductions stay within the pairwise error bound" {
    var prng = std.Random.DefaultPrng.init(52);
    const rng = prng.random();
    const eps = std.math.floatEps(f64);
    for ([_]usize{ 1, 7, 4 * W + 3, 100_000, 1_000_000 }) |n| {
        var x = try randomTensor(testing.allocator, rng, &.{n});
        defer x.deinit(testing.allocator);
        var near_one = try Tensor.init(testing.allocator, &.{n});
        defer near_one.deinit(testing.allocator);
        for (near_one.data) |*e| e.* = 1 + (rng.float(f64) * 2 - 1) * 1e-3;
        const exact = compensatedSum(x.data);
        const ref_prod = try reduceReference(.prod, near_one.view());
        const nf: f64 = @floatFromInt(n);

        {
            const sum = try reduce(.sum, x.view());
            const mean = try reduce(.mean, x.view());
            const prod = try reduce(.prod, near_one.view());

            // Pairwise bound: (log2 n levels + one base block) * eps * sum|x|, plus the compensated sum's own 2 eps.
            const bound = (@ceil(std.math.log2(nf)) + sum_block + 2) * eps * exact[1];
            try testing.expect(@abs(sum - exact[0]) <= bound);
            try testing.expect(@abs(mean - exact[0] / nf) <= bound / nf + eps * @abs(exact[0] / nf));
            try testing.expect(@abs(prod - ref_prod) <= 2 * nf * eps * @abs(ref_prod));
            try testing.expectEqual(try reduceReference(.min, x.view()), try reduce(.min, x.view()));
            try testing.expectEqual(try reduceReference(.max, x.view()), try reduce(.max, x.view()));
        }
    }
}

test "fast min and max propagate NaN from the vector body and the tail" {
    var data: [12 * W + 3]f64 = undefined;
    for (&data, 0..) |*e, i| e.* = @floatFromInt(i);
    const v = try View.fromSlice(&data, &.{data.len});

    for ([_]usize{ 0, 1, 2 * W + 1, 5 * W + 2, 11 * W, data.len - 1 }) |pos| {
        data[pos] = std.math.nan(f64);
        try testing.expect(std.math.isNan(try reduce(.min, v)));
        try testing.expect(std.math.isNan(try reduce(.max, v)));
        data[pos] = @floatFromInt(pos);
    }
}

test "reduceAxis over the last axis matches per-row reference reductions" {
    var prng = std.Random.DefaultPrng.init(53);
    var a = try randomTensor(testing.allocator, prng.random(), &.{ 5, 300 });
    defer a.deinit(testing.allocator);
    var sums = try Tensor.init(testing.allocator, &.{5});
    defer sums.deinit(testing.allocator);
    var maxes = try Tensor.init(testing.allocator, &.{5});
    defer maxes.deinit(testing.allocator);

    try reduceAxis(.sum, a.view(), 1, sums.view());
    try reduceAxis(.max, a.view(), 1, maxes.view());

    for (0..5) |i| {
        const r = try a.view().select(0, i);
        try testing.expectApproxEqAbs(try reduceReference(.sum, r), sums.data[i], 1e-12);
        try testing.expectEqual(try reduceReference(.max, r), maxes.data[i]);
    }
}

fn naiveTensordot(a: View, axes_a: []const usize, b: View, axes_b: []const usize, comptime absolute: bool) !Tensor {
    var free_a: [max_rank]usize = undefined;
    var free_b: [max_rank]usize = undefined;
    var shape: [max_rank]usize = undefined;
    var nfa: usize = 0;
    var nfb: usize = 0;
    for (0..a.rank) |k| {
        if (std.mem.indexOfScalar(usize, axes_a, k) == null) {
            free_a[nfa] = k;
            shape[nfa] = a.shape[k];
            nfa += 1;
        }
    }
    for (0..b.rank) |k| {
        if (std.mem.indexOfScalar(usize, axes_b, k) == null) {
            free_b[nfb] = k;
            shape[nfa + nfb] = b.shape[k];
            nfb += 1;
        }
    }
    var kdim: usize = 1;
    for (axes_a) |x| kdim *= a.shape[x];
    const out = try Tensor.zeros(testing.allocator, shape[0 .. nfa + nfb]);
    for (out.data, 0..) |*o, flat| {
        var ia: [max_rank]usize = undefined;
        var ib: [max_rank]usize = undefined;
        var rem = flat;
        var k = nfa + nfb;
        while (k > 0) {
            k -= 1;
            const i = rem % shape[k];
            rem /= shape[k];
            if (k < nfa) ia[free_a[k]] = i else ib[free_b[k - nfa]] = i;
        }
        var sum: f64 = 0;
        for (0..kdim) |c| {
            var crem = c;
            var j = axes_a.len;
            while (j > 0) {
                j -= 1;
                const i = crem % a.shape[axes_a[j]];
                crem /= a.shape[axes_a[j]];
                ia[axes_a[j]] = i;
                ib[axes_b[j]] = i;
            }
            const x = a.at(ia[0..a.rank]);
            const y = b.at(ib[0..b.rank]);
            sum += if (absolute) @abs(x * y) else x * y;
        }
        o.* = sum;
    }
    return out;
}

// Dot-product rounding bound per output element: 2 k eps (|A||B|), plus a tiny absolute floor.
fn expectContraction(a: View, axes_a: []const usize, b: View, axes_b: []const usize, got: View) !void {
    var ref = try naiveTensordot(a, axes_a, b, axes_b, false);
    defer ref.deinit(testing.allocator);
    var mag = try naiveTensordot(a, axes_a, b, axes_b, true);
    defer mag.deinit(testing.allocator);
    try testing.expectEqualSlices(usize, ref.view().dims(), got.dims());
    var kdim: f64 = 1;
    for (axes_a) |x| kdim *= @floatFromInt(a.shape[x]);
    const gamma = 2 * kdim * std.math.floatEps(f64);
    var it = StridedIter(2).init(.{ ref.view(), got });
    while (it.next()) |o| {
        try testing.expect(@abs(ref.data[o[0]] - got.data[o[1]]) <= gamma * mag.data[o[0]] + 1e-300);
    }
}

test "tensordot matches a naive contraction" {
    var prng = std.Random.DefaultPrng.init(54);
    const rng = prng.random();
    var m75 = try randomTensor(testing.allocator, rng, &.{ 7, 5 });
    defer m75.deinit(testing.allocator);
    var m59 = try randomTensor(testing.allocator, rng, &.{ 5, 9 });
    defer m59.deinit(testing.allocator);
    var t465 = try randomTensor(testing.allocator, rng, &.{ 4, 6, 5 });
    defer t465.deinit(testing.allocator);
    var t536 = try randomTensor(testing.allocator, rng, &.{ 5, 3, 6 });
    defer t536.deinit(testing.allocator);
    var v3 = try randomTensor(testing.allocator, rng, &.{3});
    defer v3.deinit(testing.allocator);
    var v4 = try randomTensor(testing.allocator, rng, &.{4});
    defer v4.deinit(testing.allocator);
    var m34 = try randomTensor(testing.allocator, rng, &.{ 3, 4 });
    defer m34.deinit(testing.allocator);
    var m43 = try randomTensor(testing.allocator, rng, &.{ 4, 3 });
    defer m43.deinit(testing.allocator);
    var base = try randomTensor(testing.allocator, rng, &.{ 6, 4, 5 });
    defer base.deinit(testing.allocator);
    var m53 = try randomTensor(testing.allocator, rng, &.{ 5, 3 });
    defer m53.deinit(testing.allocator);
    var m57 = try randomTensor(testing.allocator, rng, &.{ 5, 7 });
    defer m57.deinit(testing.allocator);
    var empty = try Tensor.zeros(testing.allocator, &.{ 0, 5 });
    defer empty.deinit(testing.allocator);
    const transposed = try m57.view().transpose();
    const unmergeable = try base.view().permute(&.{ 1, 0, 2 });
    const Case = struct { View, []const usize, View, []const usize };
    const cases = [_]Case{
        .{ m75.view(), &.{1}, m59.view(), &.{0} },
        .{ t465.view(), &.{ 2, 1 }, t536.view(), &.{ 0, 2 } },
        .{ v3.view(), &.{}, v4.view(), &.{} },
        .{ m34.view(), &.{ 0, 1 }, m43.view(), &.{ 1, 0 } },
        .{ transposed, &.{1}, m59.view(), &.{0} },
        .{ unmergeable, &.{2}, m53.view(), &.{0} },
        .{ empty.view(), &.{1}, m59.view(), &.{0} },
    };

    var ws = try ContractWorkspace.init(testing.allocator, 1);
    defer ws.deinit(testing.allocator);

    for (cases) |c| {
        var got = try tensordot(testing.allocator, &ws, c[0], c[1], c[2], c[3]);
        defer got.deinit(testing.allocator);

        try expectContraction(c[0], c[1], c[2], c[3], got.view());
    }
}

test "tensordot rejects bad axes and shapes" {
    var a = try Tensor.zeros(testing.allocator, &.{ 2, 3 });
    defer a.deinit(testing.allocator);
    var b = try Tensor.zeros(testing.allocator, &.{ 3, 2 });
    defer b.deinit(testing.allocator);
    var big = try Tensor.zeros(testing.allocator, &.{ 1, 1, 1, 1, 1 });
    defer big.deinit(testing.allocator);
    const al = testing.allocator;
    var ws = try ContractWorkspace.init(al, 1);
    defer ws.deinit(al);

    try testing.expectError(error.ShapeMismatch, tensordot(al, &ws, a.view(), &.{1}, b.view(), &.{}));
    try testing.expectError(error.ShapeMismatch, tensordot(al, &ws, a.view(), &.{0}, b.view(), &.{0}));
    try testing.expectError(error.InvalidAxis, tensordot(al, &ws, a.view(), &.{2}, b.view(), &.{0}));
    try testing.expectError(error.InvalidAxis, tensordot(al, &ws, a.view(), &.{ 1, 1 }, b.view(), &.{ 0, 1 }));
    try testing.expectError(error.RankTooLarge, tensordot(al, &ws, big.view(), &.{}, big.view(), &.{}));
}

fn allocatingContraction(allocator: Allocator) !void {
    var base = try Tensor.zeros(allocator, &.{ 6, 4, 5 });
    defer base.deinit(allocator);
    var b = try Tensor.zeros(allocator, &.{ 5, 3 });
    defer b.deinit(allocator);
    var ws = try ContractWorkspace.init(allocator, 1);
    defer ws.deinit(allocator);
    var c = try tensordot(allocator, &ws, try base.view().permute(&.{ 1, 0, 2 }), &.{2}, b.view(), &.{0});
    defer c.deinit(allocator);
}

test "allocation failure in tensordot leaks nothing" {
    try testing.checkAllAllocationFailures(testing.allocator, allocatingContraction, .{});
}

const pool_sizes = [_]usize{ 1, 3, 16 };

test "parallel elementwise matches serial bitwise on every layout and pool size" {
    var prng = std.Random.DefaultPrng.init(60);
    const rng = prng.random();
    var flat_a = try positiveTensor(rng, &.{45_007});
    defer flat_a.deinit(testing.allocator);
    var flat_b = try positiveTensor(rng, &.{45_007});
    defer flat_b.deinit(testing.allocator);
    var m = try positiveTensor(rng, &.{ 5, 9001 });
    defer m.deinit(testing.allocator);
    var mt = try positiveTensor(rng, &.{ 9001, 5 });
    defer mt.deinit(testing.allocator);
    var wide = try positiveTensor(rng, &.{ 5, 18_002 });
    defer wide.deinit(testing.allocator);
    var col = try positiveTensor(rng, &.{ 5, 1 });
    defer col.deinit(testing.allocator);
    var row = try positiveTensor(rng, &.{9001});
    defer row.deinit(testing.allocator);
    var s = [_]f64{1.7};
    const scalar = try View.fromSlice(&s, &.{});
    var empty = try Tensor.zeros(testing.allocator, &.{ 0, 9001 });
    defer empty.deinit(testing.allocator);
    const Case = struct { View, View };
    const cases = [_]Case{
        .{ flat_a.view(), flat_b.view() },
        .{ m.view(), m.view() },
        .{ try mt.view().transpose(), m.view() },
        .{ try wide.view().slice(1, 0, 18_002, 2), try mt.view().transpose() },
        .{ col.view(), row.view() },
        .{ m.view(), scalar },
        .{ scalar, scalar },
        .{ empty.view(), empty.view() },
    };

    for (pool_sizes) |size| {
        const pool = try Pool.init(testing.allocator, testing.io, size);
        defer pool.deinit(testing.allocator);
        for (cases) |c| {
            var shape_buf: [max_rank]usize = undefined;
            const shape = try tensor.broadcastShape(c[0].dims(), c[1].dims(), &shape_buf);
            var ref = try Tensor.init(testing.allocator, shape);
            defer ref.deinit(testing.allocator);
            var out = try Tensor.init(testing.allocator, shape);
            defer out.deinit(testing.allocator);
            inline for (binary_ops) |op| {
                try binary(op, c[0], c[1], ref.view());
                try binaryParallel(pool, op, c[0], c[1], out.view());
                try expectBitwise(ref.view(), out.view());
            }
            inline for (unary_ops) |op| {
                try unary(op, c[0], ref.view());
                try unaryParallel(pool, op, c[0], out.view());
                try expectBitwise(ref.view(), out.view());
            }
        }
    }
}

test "parallel elementwise works in place" {
    var prng = std.Random.DefaultPrng.init(61);
    const rng = prng.random();
    var a = try positiveTensor(rng, &.{ 9, 4100 });
    defer a.deinit(testing.allocator);
    var b = try positiveTensor(rng, &.{ 9, 4100 });
    defer b.deinit(testing.allocator);
    var ref = try Tensor.init(testing.allocator, &.{ 9, 4100 });
    defer ref.deinit(testing.allocator);
    const pool = try Pool.init(testing.allocator, testing.io, 4);
    defer pool.deinit(testing.allocator);
    try binary(.div, a.view(), b.view(), ref.view());
    try unary(.sqrt, ref.view(), ref.view());

    try binaryParallel(pool, .div, a.view(), b.view(), a.view());
    try unaryParallel(pool, .sqrt, a.view(), a.view());

    try expectBitwise(ref.view(), a.view());
}

test "parallel sum and mean are bitwise equal to serial for every pool size" {
    var prng = std.Random.DefaultPrng.init(62);
    const rng = prng.random();
    for ([_]usize{ 1, 1025, 3 * 8193, 100_003, 1_000_000 }) |n| {
        var x = try randomTensor(testing.allocator, rng, &.{n});
        defer x.deinit(testing.allocator);
        const sum = try reduce(.sum, x.view());
        const mean = try reduce(.mean, x.view());

        for (pool_sizes ++ [_]usize{ 2, 8, 40 }) |size| {
            const pool = try Pool.init(testing.allocator, testing.io, size);
            defer pool.deinit(testing.allocator);

            try testing.expectEqual(@as(u64, @bitCast(sum)), @as(u64, @bitCast(try reduceParallel(pool, .sum, x.view()))));
            try testing.expectEqual(@as(u64, @bitCast(mean)), @as(u64, @bitCast(try reduceParallel(pool, .mean, x.view()))));
        }
    }
}

test "parallel min, max and prod match serial" {
    var prng = std.Random.DefaultPrng.init(63);
    const rng = prng.random();
    for ([_]usize{ 1, 3 * 8193, 100_003, 300_001 }) |n| {
        var x = try randomTensor(testing.allocator, rng, &.{n});
        defer x.deinit(testing.allocator);
        var near_one = try Tensor.init(testing.allocator, &.{n});
        defer near_one.deinit(testing.allocator);
        for (near_one.data) |*e| e.* = 1 + (rng.float(f64) * 2 - 1) * 1e-4;
        const prod = try reduce(.prod, near_one.view());

        for (pool_sizes ++ [_]usize{40}) |size| {
            const pool = try Pool.init(testing.allocator, testing.io, size);
            defer pool.deinit(testing.allocator);

            try testing.expectEqual(try reduce(.min, x.view()), try reduceParallel(pool, .min, x.view()));
            try testing.expectEqual(try reduce(.max, x.view()), try reduceParallel(pool, .max, x.view()));
            try testing.expectEqual(@as(u64, @bitCast(prod)), @as(u64, @bitCast(try reduceParallel(pool, .prod, near_one.view()))));
            for ([_]usize{ 0, n / 3, n - 1 }) |pos| {
                const saved = x.data[pos];
                x.data[pos] = std.math.nan(f64);
                try testing.expect(std.math.isNan(try reduceParallel(pool, .max, x.view())));
                try testing.expect(std.math.isNan(try reduceParallel(pool, .min, x.view())));
                x.data[pos] = saved;
            }
        }
    }
}

test "parallel reductions keep the empty-input errors" {
    const pool = try Pool.init(testing.allocator, testing.io, 4);
    defer pool.deinit(testing.allocator);
    var e = try Tensor.zeros(testing.allocator, &.{ 0, 3 });
    defer e.deinit(testing.allocator);

    try testing.expectError(error.EmptyReduction, reduceParallel(pool, .max, e.view()));
    try testing.expectError(error.EmptyReduction, reduceParallel(pool, .mean, e.view()));
    try testing.expectEqual(0, try reduceParallel(pool, .sum, e.view()));
}

test "parallel reduceAxis matches serial bitwise" {
    var prng = std.Random.DefaultPrng.init(64);
    const rng = prng.random();
    var a = try randomTensor(testing.allocator, rng, &.{ 370, 530 });
    defer a.deinit(testing.allocator);
    var thin = try randomTensor(testing.allocator, rng, &.{ 3, 100_000 });
    defer thin.deinit(testing.allocator);
    const Case = struct { View, usize };
    const cases = [_]Case{ .{ a.view(), 1 }, .{ a.view(), 0 }, .{ thin.view(), 1 }, .{ thin.view(), 0 }, .{ try a.view().transpose(), 1 } };

    for (pool_sizes) |size| {
        const pool = try Pool.init(testing.allocator, testing.io, size);
        defer pool.deinit(testing.allocator);
        for (cases) |c| {
            var shape = c[0];
            shape.shape[c[1]] = 1;
            const out_shape = (shape.select(c[1], 0) catch unreachable).dims();
            var ref = try Tensor.init(testing.allocator, out_shape);
            defer ref.deinit(testing.allocator);
            var out = try Tensor.init(testing.allocator, out_shape);
            defer out.deinit(testing.allocator);
            inline for (.{ ReduceOp.sum, ReduceOp.max }) |op| {
                try reduceAxis(op, c[0], c[1], ref.view());
                try reduceAxisParallel(pool, op, c[0], c[1], out.view());
                try expectBitwise(ref.view(), out.view());
            }
        }
    }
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

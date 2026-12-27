const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const tensor = @import("tensor.zig");
const Tensor = tensor.Tensor;
const View = tensor.View;
const gemm = @import("gemm.zig");
const Pool = @import("pool.zig").Pool;
const StridedIter = tensor.StridedIter;

fn at2(v: View, i: usize, j: usize) usize {
    return v.offset + i * v.strides[0] + j * v.strides[1];
}

pub fn luFactor(a: View, piv: []usize) error{ ShapeMismatch, Singular }!void {
    if (a.rank != 2 or a.shape[0] != a.shape[1] or piv.len != a.shape[0]) return error.ShapeMismatch;
    assert(a.isWritable());
    const n = a.shape[0];
    const d = a.data;
    const tol = singularTolerance(a);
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

const W = gemm.vector_len;
const V = @Vector(W, f64);
pub const Gemm = gemm.Packed(gemm.parallel_config);

fn singularTolerance(a: View) f64 {
    var max_abs: f64 = 0;
    for (0..a.shape[0]) |i| {
        var j: usize = 0;
        if (a.strides[1] == 1) {
            const row = a.data.ptr + at2(a, i, 0);
            var m: V = @splat(0);
            while (j + W <= a.shape[1]) : (j += W) m = @max(m, @abs(@as(V, row[j..][0..W].*)));
            max_abs = @max(max_abs, @reduce(.Max, m));
        }
        while (j < a.shape[1]) : (j += 1) max_abs = @max(max_abs, @abs(a.data[at2(a, i, j)]));
    }
    return @as(f64, @floatFromInt(a.shape[0])) * std.math.floatEps(f64) * max_abs;
}

fn subScaled(n: usize, alpha: f64, x: [*]const f64, xs: usize, y: [*]f64, ys: usize) void {
    var i: usize = 0;
    if (xs == 1 and ys == 1) {
        const av: V = @splat(-alpha);
        while (i + W <= n) : (i += W) y[i..][0..W].* = @mulAdd(V, av, x[i..][0..W].*, y[i..][0..W].*);
    }
    while (i < n) : (i += 1) y[i * ys] = @mulAdd(f64, -alpha, x[i * xs], y[i * ys]);
}

fn dot(n: usize, x: [*]const f64, xs: usize, y: [*]const f64, ys: usize) f64 {
    var i: usize = 0;
    var s: f64 = 0;
    if (xs == 1 and ys == 1) {
        var acc: [4]V = @splat(@splat(0));
        while (i + 4 * W <= n) : (i += 4 * W) {
            inline for (0..4) |u| acc[u] = @mulAdd(V, x[i + u * W ..][0..W].*, y[i + u * W ..][0..W].*, acc[u]);
        }
        while (i + W <= n) : (i += W) acc[0] = @mulAdd(V, x[i..][0..W].*, y[i..][0..W].*, acc[0]);
        s = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
    }
    while (i < n) : (i += 1) s = @mulAdd(f64, x[i * xs], y[i * ys], s);
    return s;
}

fn swapRows(a: View, i: usize, p: usize, c0: usize, c1: usize) void {
    if (i == p) return;
    for (c0..c1) |j| std.mem.swap(f64, &a.data[at2(a, i, j)], &a.data[at2(a, p, j)]);
}

fn block(a: View, r0: usize, r1: usize, c0: usize, c1: usize) View {
    const rows = a.slice(0, r0, r1, 1) catch unreachable;
    return rows.slice(1, c0, c1, 1) catch unreachable;
}

fn asMatrix(b: View) View {
    if (b.rank == 2) return b;
    var m = b;
    m.rank = 2;
    m.shape[1] = 1;
    m.strides[1] = 1;
    return m;
}

fn checkTriangular(a: View, b: View) error{ShapeMismatch}!View {
    if (a.rank != 2 or a.shape[0] != a.shape[1]) return error.ShapeMismatch;
    if ((b.rank != 1 and b.rank != 2) or b.shape[0] != a.shape[0]) return error.ShapeMismatch;
    assert(b.isWritable());
    assert(!View.overlaps(a, b));
    return asMatrix(b);
}

// Row-contiguous right-hand sides use row updates; otherwise each column is solved with dot products.
fn trsmKernel(comptime lower: bool, comptime unit: bool, a: View, b: View) void {
    const n = a.shape[0];
    const m = b.shape[1];
    const as0 = a.strides[0];
    const as1 = a.strides[1];
    const bs0 = b.strides[0];
    const ad = a.data.ptr + a.offset;
    const bd = b.data.ptr + b.offset;
    if (b.strides[1] == 1 and m > 1) {
        for (0..n) |step| {
            const i = if (lower) step else n - 1 - step;
            const row = bd + i * bs0;
            const lo: usize, const hi: usize = if (lower) .{ 0, i } else .{ i + 1, n };
            for (lo..hi) |j| subScaled(m, ad[i * as0 + j * as1], bd + j * bs0, 1, row, 1);
            if (!unit) {
                const d = ad[i * as0 + i * as1];
                const dv: V = @splat(d);
                var j: usize = 0;
                while (j + W <= m) : (j += W) row[j..][0..W].* = @as(V, row[j..][0..W].*) / dv;
                while (j < m) : (j += 1) row[j] /= d;
            }
        }
        return;
    }
    for (0..m) |c| {
        const col = bd + c * b.strides[1];
        for (0..n) |step| {
            const i = if (lower) step else n - 1 - step;
            const lo: usize, const hi: usize = if (lower) .{ 0, i } else .{ i + 1, n };
            var s = col[i * bs0] - dot(hi - lo, ad + i * as0 + lo * as1, as1, col + lo * bs0, bs0);
            if (!unit) s /= ad[i * as0 + i * as1];
            col[i * bs0] = s;
        }
    }
}

pub fn solveTriangular(comptime lower: bool, comptime unit_diag: bool, a: View, b: View) error{ShapeMismatch}!void {
    trsmKernel(lower, unit_diag, a, try checkTriangular(a, b));
}

fn TrsmColumns(comptime lower: bool, comptime unit: bool) type {
    return struct {
        a: View,
        b: View,

        fn run(job: @This(), i: usize, w: usize) void {
            const cols = job.b.shape[1];
            const lo = cols * i / w;
            const hi = cols * (i + 1) / w;
            if (lo == hi) return;
            trsmKernel(lower, unit, job.a, job.b.slice(1, lo, hi, 1) catch unreachable);
        }
    };
}

fn trsmParallel(comptime lower: bool, comptime unit: bool, pool: *Pool, a: View, b: View) void {
    const n = a.shape[0];
    const cols = b.shape[1];
    const workers = @max(1, @min(pool.size(), cols, n * n * cols / gemm.gemm_grain_flops));
    pool.run(workers, TrsmColumns(lower, unit){ .a = a, .b = b }, TrsmColumns(lower, unit).run);
}

// Block sizes and kernel choices below come from the M6 ablations in docs/benchmarks.md.
const trsm_block = 64;

fn trsmBlocked(comptime lower: bool, comptime unit: bool, pool: *Pool, ws: *const Gemm.Workspace, a: View, b: View) void {
    const n = a.shape[0];
    const m = b.shape[1];
    if (n <= trsm_block or m < 2) return trsmParallel(lower, unit, pool, a, b);
    var done: usize = 0;
    while (done < n) {
        const kk = @min(trsm_block, n - done);
        const lo, const hi = if (lower) .{ done, done + kk } else .{ n - done - kk, n - done };
        const bd = block(b, lo, hi, 0, m);
        trsmParallel(lower, unit, pool, block(a, lo, hi, lo, hi), bd);
        if (lower and hi < n) Gemm.matmulSubParallel(pool, ws, block(a, hi, n, lo, hi), bd, block(b, hi, n, 0, m)) catch unreachable;
        if (!lower and lo > 0) Gemm.matmulSubParallel(pool, ws, block(a, 0, lo, lo, hi), bd, block(b, 0, lo, 0, m)) catch unreachable;
        done += kk;
    }
}

pub fn solveTriangularBlocked(comptime lower: bool, comptime unit_diag: bool, pool: *Pool, ws: *const Gemm.Workspace, a: View, b: View) error{ShapeMismatch}!void {
    trsmBlocked(lower, unit_diag, pool, ws, a, try checkTriangular(a, b));
}

fn luPanel(pool: *Pool, ws: *const Gemm.Workspace, a: View, j0: usize, j1: usize, piv: []usize, tol: f64) error{Singular}!void {
    const n = a.shape[0];
    if (j1 - j0 > 1) {
        const jm = j0 + (j1 - j0) / 2;
        try luPanel(pool, ws, a, j0, jm, piv, tol);
        trsmKernel(true, true, block(a, j0, jm, j0, jm), block(a, j0, jm, jm, j1));
        Gemm.matmulSubParallel(pool, ws, block(a, jm, n, j0, jm), block(a, j0, jm, jm, j1), block(a, jm, n, jm, j1)) catch unreachable;
        return luPanel(pool, ws, a, jm, j1, piv, tol);
    }
    const d = a.data;
    const j = j0;
    var p = j;
    for (j + 1..n) |i| {
        if (@abs(d[at2(a, i, j)]) > @abs(d[at2(a, p, j)])) p = i;
    }
    piv[j] = p;
    const pivot = d[at2(a, p, j)];
    if (!(@abs(pivot) > tol)) return error.Singular;
    swapRows(a, j, p, 0, a.shape[1]);
    for (j + 1..n) |i| d[at2(a, i, j)] /= pivot;
}

pub fn luFactorBlocked(allocator: Allocator, pool: *Pool, ws: *const Gemm.Workspace, a: View, piv: []usize) (Allocator.Error || error{ ShapeMismatch, Singular })!void {
    if (a.rank != 2 or a.shape[0] != a.shape[1] or piv.len != a.shape[0]) return error.ShapeMismatch;
    assert(a.isWritable());
    const n = a.shape[0];
    const tol = singularTolerance(a);
    const nb = std.math.clamp(n / 16, 64, 256);
    const panel = try allocator.alloc(f64, n * @min(nb, n));
    defer allocator.free(panel);
    var k: usize = 0;
    while (k < n) : (k += nb) {
        const kk = @min(nb, n - k);
        const ap = block(a, k, n, k, k + kk);
        // A column-contiguous copy makes the panel's pivot search, swaps and scaling read contiguous memory.
        const bp = (View.fromSlice(panel[0 .. (n - k) * kk], &.{ kk, n - k }) catch unreachable).transpose() catch unreachable;
        ap.copyTo(bp) catch unreachable;
        try luPanel(pool, ws, bp, 0, kk, piv[k .. k + kk], tol);
        bp.copyTo(ap) catch unreachable;
        for (piv[k .. k + kk], k..) |*p, j| {
            p.* += k;
            swapRows(a, j, p.*, 0, k);
            swapRows(a, j, p.*, k + kk, n);
        }
        if (k + kk < n) {
            trsmBlocked(true, true, pool, ws, block(a, k, k + kk, k, k + kk), block(a, k, k + kk, k + kk, n));
            Gemm.matmulSubParallel(pool, ws, block(a, k + kk, n, k, k + kk), block(a, k, k + kk, k + kk, n), block(a, k + kk, n, k + kk, n)) catch unreachable;
        }
    }
}

pub fn solveBlocked(allocator: Allocator, pool: *Pool, ws: *const Gemm.Workspace, a: View, b: View) (tensor.ShapeError || Allocator.Error || error{ ShapeMismatch, Singular })!Tensor {
    if (a.rank != 2 or a.shape[0] != a.shape[1]) return error.ShapeMismatch;
    if ((b.rank != 1 and b.rank != 2) or b.shape[0] != a.shape[0]) return error.ShapeMismatch;
    var lu = try a.clone(allocator);
    defer lu.deinit(allocator);
    const piv = try allocator.alloc(usize, a.shape[0]);
    defer allocator.free(piv);
    var x = try b.clone(allocator);
    errdefer x.deinit(allocator);
    try luFactorBlocked(allocator, pool, ws, lu.view(), piv);
    const xm = asMatrix(x.view());
    for (piv, 0..) |p, k| swapRows(xm, k, p, 0, xm.shape[1]);
    trsmBlocked(true, true, pool, ws, lu.view(), xm);
    trsmBlocked(false, false, pool, ws, lu.view(), xm);
    return x;
}

fn choleskyKernel(a: View) error{NotPositiveDefinite}!void {
    const n = a.shape[0];
    const d = a.data;
    const cs = a.strides[1];
    for (0..n) |i| {
        const ri = d.ptr + at2(a, i, 0);
        for (0..i + 1) |j| {
            const s = d[at2(a, i, j)] - dot(j, ri, cs, d.ptr + at2(a, j, 0), cs);
            if (j < i) {
                d[at2(a, i, j)] = s / d[at2(a, j, j)];
            } else {
                if (!(s > 0)) return error.NotPositiveDefinite;
                d[at2(a, i, i)] = @sqrt(s);
            }
        }
    }
}

pub fn choleskyFactor(a: View) error{ ShapeMismatch, NotPositiveDefinite }!void {
    if (a.rank != 2 or a.shape[0] != a.shape[1]) return error.ShapeMismatch;
    assert(a.isWritable());
    return choleskyKernel(a);
}

const cholesky_block = 64;
const syrk_leaf = 32;

const SyrkLeaves = struct {
    c: View,
    l: View,

    fn run(job: SyrkLeaves, i: usize, w: usize) void {
        const n = job.c.shape[0];
        const leaves = (n + syrk_leaf - 1) / syrk_leaf;
        const k = job.l.shape[1];
        const ls = job.l.strides[1];
        for (leaves * i / w..leaves * (i + 1) / w) |leaf| {
            for (leaf * syrk_leaf..@min(n, (leaf + 1) * syrk_leaf)) |r| {
                for (leaf * syrk_leaf..r + 1) |s| {
                    job.c.data[at2(job.c, r, s)] -= dot(k, job.l.data.ptr + at2(job.l, r, 0), ls, job.l.data.ptr + at2(job.l, s, 0), ls);
                }
            }
        }
    }
};

fn syrkOffDiagonal(pool: *Pool, ws: *const Gemm.Workspace, c: View, l: View) void {
    const n = c.shape[0];
    const leaves = (n + syrk_leaf - 1) / syrk_leaf;
    if (leaves <= 1) return;
    const h = (leaves + 1) / 2 * syrk_leaf;
    const k = l.shape[1];
    syrkOffDiagonal(pool, ws, block(c, 0, h, 0, h), block(l, 0, h, 0, k));
    Gemm.matmulSubParallel(pool, ws, block(l, h, n, 0, k), (block(l, 0, h, 0, k).transpose() catch unreachable), block(c, h, n, 0, h)) catch unreachable;
    syrkOffDiagonal(pool, ws, block(c, h, n, h, n), block(l, h, n, 0, k));
}

pub fn choleskyBlocked(pool: *Pool, ws: *const Gemm.Workspace, a: View) error{ ShapeMismatch, NotPositiveDefinite }!void {
    if (a.rank != 2 or a.shape[0] != a.shape[1]) return error.ShapeMismatch;
    assert(a.isWritable());
    const n = a.shape[0];
    var k: usize = 0;
    while (k < n) : (k += cholesky_block) {
        const kk = @min(cholesky_block, n - k);
        try choleskyKernel(block(a, k, k + kk, k, k + kk));
        if (k + kk < n) {
            const l21 = block(a, k + kk, n, k, k + kk);
            const c = block(a, k + kk, n, k + kk, n);
            trsmBlocked(true, false, pool, ws, block(a, k, k + kk, k, k + kk), l21.transpose() catch unreachable);
            syrkOffDiagonal(pool, ws, c, l21);
            const leaves = (n - k - kk + syrk_leaf - 1) / syrk_leaf;
            const workers = @max(1, @min(pool.size(), leaves, (n - k - kk) * syrk_leaf * kk / gemm.gemm_grain_flops));
            pool.run(workers, SyrkLeaves{ .c = c, .l = l21 }, SyrkLeaves.run);
        }
    }
}

fn scaledTwoNorm(v: View) f64 {
    var scale: f64 = 0;
    var ssq: f64 = 1;
    var saw_inf = false;
    var it = StridedIter(1).init(.{v});
    while (it.next()) |o| {
        const x = @abs(v.data[o[0]]);
        if (x == 0) continue;
        if (std.math.isInf(x)) {
            saw_inf = true;
            continue;
        }
        if (scale < x) {
            const r = scale / x;
            ssq = 1 + ssq * r * r;
            scale = x;
        } else {
            const r = x / scale;
            ssq += r * r;
        }
    }
    if (saw_inf and !std.math.isNan(ssq)) return std.math.inf(f64);
    return scale * @sqrt(ssq);
}

pub const VectorNorm = enum { one, two, inf };

pub fn vectorNorm(comptime kind: VectorNorm, v: View) error{ShapeMismatch}!f64 {
    if (v.rank != 1) return error.ShapeMismatch;
    if (kind == .two) return scaledTwoNorm(v);
    var acc: f64 = 0;
    for (0..v.shape[0]) |i| {
        const x = @abs(v.data[v.offset + i * v.strides[0]]);
        if (std.math.isNan(x)) return x;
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
                if (std.math.isNan(row)) return row;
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

test "norms propagate NaN and return Inf for several infinite entries" {
    const inf = std.math.inf(f64);
    const nan = std.math.nan(f64);
    var two_inf = try Tensor.fromSlice(testing.allocator, &.{2}, &.{ inf, -inf });
    defer two_inf.deinit(testing.allocator);
    var inf_nan = try Tensor.fromSlice(testing.allocator, &.{2}, &.{ inf, nan });
    defer inf_nan.deinit(testing.allocator);
    var nan_first = try Tensor.fromSlice(testing.allocator, &.{2}, &.{ nan, 1 });
    defer nan_first.deinit(testing.allocator);
    var m = try Tensor.fromSlice(testing.allocator, &.{ 2, 2 }, &.{ nan, 0, 1, 1 });
    defer m.deinit(testing.allocator);
    var m_inf = try Tensor.fromSlice(testing.allocator, &.{ 2, 2 }, &.{ inf, 1, 1, inf });
    defer m_inf.deinit(testing.allocator);

    const infinite = [_]f64{ try vectorNorm(.two, two_inf.view()), try matrixNorm(.frobenius, m_inf.view()) };
    const not_a_number = [_]f64{ try vectorNorm(.two, inf_nan.view()), try vectorNorm(.inf, nan_first.view()), try vectorNorm(.one, nan_first.view()), try matrixNorm(.inf, m.view()), try matrixNorm(.one, m.view()), try matrixNorm(.frobenius, m.view()) };

    for (infinite) |x| try testing.expect(std.math.isPositiveInf(x));
    for (not_a_number) |x| try testing.expect(std.math.isNan(x));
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

const eps = std.math.floatEps(f64);

fn luResidual(a: View, lu: View, piv: []const usize) !f64 {
    const n = a.shape[0];
    var l = try identity(testing.allocator, n);
    defer l.deinit(testing.allocator);
    var u = try Tensor.zeros(testing.allocator, &.{ n, n });
    defer u.deinit(testing.allocator);
    for (0..n) |i| {
        for (0..n) |j| {
            if (j < i) l.data[i * n + j] = lu.at(&.{ i, j }) else u.data[i * n + j] = lu.at(&.{ i, j });
        }
    }
    var prod = try Tensor.zeros(testing.allocator, &.{ n, n });
    defer prod.deinit(testing.allocator);
    try ops.matmul(l.view(), u.view(), prod.view());
    var pa = try a.clone(testing.allocator);
    defer pa.deinit(testing.allocator);
    for (piv, 0..) |p, k| swapRows(pa.view(), k, p, 0, n);
    try ops.binary(.sub, pa.view(), prod.view(), pa.view());
    return try matrixNorm(.frobenius, pa.view()) / try matrixNorm(.frobenius, a);
}

test "blocked LU gives PA = LU within n eps for every pool size, block remainder and stride" {
    var prng = std.Random.DefaultPrng.init(13);
    const rng = prng.random();
    for ([_]usize{ 1, 3 }) |size| {
        const pool = try Pool.init(testing.allocator, testing.io, size);
        defer pool.deinit(testing.allocator);
        var ws = try Gemm.Workspace.init(testing.allocator, size);
        defer ws.deinit(testing.allocator);
        for ([_]usize{ 1, 5, 17, 64, 130, 300 }) |n| {
            var wide = try randomTensor(testing.allocator, rng, &.{ n, 2 * n });
            defer wide.deinit(testing.allocator);
            const a = try wide.view().slice(1, 0, 2 * n, 2);
            var work = try Tensor.init(testing.allocator, &.{ n, 2 * n });
            defer work.deinit(testing.allocator);
            const lu = try work.view().slice(1, 0, 2 * n, 2);
            const piv = try testing.allocator.alloc(usize, n);
            defer testing.allocator.free(piv);
            @memset(work.data, std.math.nan(f64));
            try a.copyTo(lu);

            try luFactorBlocked(testing.allocator, pool, &ws, lu, piv);

            try testing.expect(try luResidual(a, lu, piv) <= 8 * @as(f64, @floatFromInt(n)) * eps);
            for (0..n) |i| {
                for (0..n) |j| try testing.expect(std.math.isNan(work.data[i * 2 * n + 2 * j + 1]));
            }
        }
    }
}

test "blocked LU rejects the same singular and malformed inputs as the reference" {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    var ws = try Gemm.Workspace.init(testing.allocator, 2);
    defer ws.deinit(testing.allocator);
    var s = try Tensor.fromSlice(testing.allocator, &.{ 2, 2 }, &.{ 1, 2, 2, 4 });
    defer s.deinit(testing.allocator);
    var late = try identity(testing.allocator, 100);
    defer late.deinit(testing.allocator);
    late.data[90 * 100 + 90] = 0;
    var r = try Tensor.zeros(testing.allocator, &.{ 2, 3 });
    defer r.deinit(testing.allocator);
    var piv: [100]usize = undefined;

    try testing.expectError(error.Singular, luFactorBlocked(testing.allocator, pool, &ws, s.view(), piv[0..2]));
    try testing.expectError(error.Singular, luFactorBlocked(testing.allocator, pool, &ws, late.view(), piv[0..100]));
    try testing.expectError(error.ShapeMismatch, luFactorBlocked(testing.allocator, pool, &ws, r.view(), piv[0..2]));
    try testing.expectError(error.ShapeMismatch, luFactorBlocked(testing.allocator, pool, &ws, s.view(), piv[0..3]));
}

test "solveBlocked has a small residual for vector and matrix right-hand sides" {
    var prng = std.Random.DefaultPrng.init(14);
    const rng = prng.random();
    const n = 150;
    const pool = try Pool.init(testing.allocator, testing.io, 4);
    defer pool.deinit(testing.allocator);
    var ws = try Gemm.Workspace.init(testing.allocator, 4);
    defer ws.deinit(testing.allocator);
    var a = try randomTensor(testing.allocator, rng, &.{ n, n });
    defer a.deinit(testing.allocator);
    var b = try randomTensor(testing.allocator, rng, &.{n});
    defer b.deinit(testing.allocator);
    var bm = try randomTensor(testing.allocator, rng, &.{ n, 40 });
    defer bm.deinit(testing.allocator);

    var x = try solveBlocked(testing.allocator, pool, &ws, a.view(), b.view());
    defer x.deinit(testing.allocator);
    var xm = try solveBlocked(testing.allocator, pool, &ws, a.view(), bm.view());
    defer xm.deinit(testing.allocator);

    const bound = 8 * @as(f64, n) * eps;
    try testing.expect(try residual(testing.allocator, a.view(), x.view(), b.view()) <= bound);
    for (0..40) |c| try testing.expect(try residual(testing.allocator, a.view(), try xm.view().select(1, c), try bm.view().select(1, c)) <= bound);
    try testing.expectError(error.ShapeMismatch, solveBlocked(testing.allocator, pool, &ws, a.view(), (try bm.view().slice(0, 0, 3, 1))));
}

fn triangularResidual(t: View, x: View, b: View) !f64 {
    var tx = try Tensor.zeros(testing.allocator, b.dims());
    defer tx.deinit(testing.allocator);
    try ops.matmul(t, x, tx.view());
    try ops.binary(.sub, tx.view(), b, tx.view());
    return try matrixNorm(.inf, tx.view()) / (try matrixNorm(.inf, t) * try matrixNorm(.inf, x));
}

test "triangular solves have a small residual for all four variants and every right-hand-side layout" {
    var prng = std.Random.DefaultPrng.init(15);
    const rng = prng.random();
    const pool = try Pool.init(testing.allocator, testing.io, 3);
    defer pool.deinit(testing.allocator);
    var ws = try Gemm.Workspace.init(testing.allocator, 3);
    defer ws.deinit(testing.allocator);
    for ([_]usize{ 41, 150 }) |n| {
        var b = try randomTensor(testing.allocator, rng, &.{ n, 13 });
        defer b.deinit(testing.allocator);
        var bt = try randomTensor(testing.allocator, rng, &.{ 13, n });
        defer bt.deinit(testing.allocator);
        var bv = try randomTensor(testing.allocator, rng, &.{ n, 1 });
        defer bv.deinit(testing.allocator);
        var x = try Tensor.init(testing.allocator, &.{ n, 13 });
        defer x.deinit(testing.allocator);
        var xt = try Tensor.init(testing.allocator, &.{ 13, n });
        defer xt.deinit(testing.allocator);
        var xv = try Tensor.init(testing.allocator, &.{n});
        defer xv.deinit(testing.allocator);
        const xv_col = try xv.view().reshape(&.{ n, 1 });
        var t = try Tensor.zeros(testing.allocator, &.{ n, n });
        defer t.deinit(testing.allocator);
        var a = try Tensor.init(testing.allocator, &.{ n, n });
        defer a.deinit(testing.allocator);
        const nf: f64 = @floatFromInt(n);
        inline for (.{ true, false }) |lower| {
            inline for (.{ true, false }) |unit| {
                @memset(t.data, 0);
                @memset(a.data, std.math.nan(f64));
                for (0..n) |i| {
                    for (0..n) |j| {
                        if (i == j) {
                            t.data[i * n + j] = if (unit) 1 else 2 + rng.float(f64);
                            a.data[i * n + j] = if (unit) std.math.nan(f64) else t.data[i * n + j];
                        } else if ((j < i) == lower) {
                            t.data[i * n + j] = (rng.float(f64) * 2 - 1) / nf;
                            a.data[i * n + j] = t.data[i * n + j];
                        }
                    }
                }
                inline for (.{ false, true }) |blocked| {
                    @memcpy(x.data, b.data);
                    @memcpy(xt.data, bt.data);
                    @memcpy(xv.data, bv.data);

                    if (blocked) {
                        try solveTriangularBlocked(lower, unit, pool, &ws, a.view(), x.view());
                        try solveTriangularBlocked(lower, unit, pool, &ws, a.view(), try xt.view().transpose());
                        try solveTriangularBlocked(lower, unit, pool, &ws, a.view(), xv.view());
                    } else {
                        try solveTriangular(lower, unit, a.view(), x.view());
                        try solveTriangular(lower, unit, a.view(), try xt.view().transpose());
                        try solveTriangular(lower, unit, a.view(), xv.view());
                    }

                    try testing.expect(try triangularResidual(t.view(), x.view(), b.view()) <= 4 * nf * eps);
                    try testing.expect(try triangularResidual(t.view(), try xt.view().transpose(), try bt.view().transpose()) <= 4 * nf * eps);
                    try testing.expect(try triangularResidual(t.view(), xv_col, bv.view()) <= 4 * nf * eps);
                }
            }
        }
    }
}

test "a transposed triangular factor solves the right-side system X L^T = B" {
    var prng = std.Random.DefaultPrng.init(16);
    const rng = prng.random();
    const n = 100;
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    var ws = try Gemm.Workspace.init(testing.allocator, 2);
    defer ws.deinit(testing.allocator);
    var l = try Tensor.zeros(testing.allocator, &.{ n, n });
    defer l.deinit(testing.allocator);
    for (0..n) |i| {
        for (0..i) |j| l.data[i * n + j] = (rng.float(f64) * 2 - 1) / @as(f64, n);
        l.data[i * n + i] = 1 + rng.float(f64);
    }
    var b = try randomTensor(testing.allocator, rng, &.{ 9, n });
    defer b.deinit(testing.allocator);
    var x = try b.view().clone(testing.allocator);
    defer x.deinit(testing.allocator);

    try solveTriangularBlocked(true, false, pool, &ws, l.view(), try x.view().transpose());

    var xlt = try Tensor.zeros(testing.allocator, &.{ 9, n });
    defer xlt.deinit(testing.allocator);
    try ops.matmul(x.view(), try l.view().transpose(), xlt.view());
    try ops.binary(.sub, xlt.view(), b.view(), xlt.view());
    try testing.expect(try matrixNorm(.inf, xlt.view()) <= 4 * @as(f64, n) * eps * try matrixNorm(.inf, l.view()) * try matrixNorm(.inf, x.view()));
}

fn spdMatrix(rng: std.Random, n: usize) !Tensor {
    var g = try randomTensor(testing.allocator, rng, &.{ n, n });
    defer g.deinit(testing.allocator);
    var a = try Tensor.zeros(testing.allocator, &.{ n, n });
    try ops.matmul(try g.view().transpose(), g.view(), a.view());
    for (0..n) |i| a.data[i * n + i] += @floatFromInt(n);
    return a;
}

test "Cholesky gives A = L L^T within n eps and leaves the upper triangle untouched" {
    var prng = std.Random.DefaultPrng.init(17);
    const rng = prng.random();
    const pool = try Pool.init(testing.allocator, testing.io, 3);
    defer pool.deinit(testing.allocator);
    var ws = try Gemm.Workspace.init(testing.allocator, 3);
    defer ws.deinit(testing.allocator);
    for ([_]usize{ 1, 7, 33, 100, 150 }) |n| {
        var a = try spdMatrix(rng, n);
        defer a.deinit(testing.allocator);
        var work = try Tensor.init(testing.allocator, &.{ n, n });
        defer work.deinit(testing.allocator);
        var l = try Tensor.init(testing.allocator, &.{ n, n });
        defer l.deinit(testing.allocator);
        var llt = try Tensor.init(testing.allocator, &.{ n, n });
        defer llt.deinit(testing.allocator);
        inline for (.{ false, true }) |blocked| {
            for (0..n) |i| {
                for (0..n) |j| work.data[i * n + j] = if (j > i) 7 else a.data[i * n + j];
            }

            if (blocked) try choleskyBlocked(pool, &ws, work.view()) else try choleskyFactor(work.view());

            for (0..n) |i| {
                for (0..n) |j| {
                    if (j > i) try testing.expectEqual(7, work.data[i * n + j]);
                    l.data[i * n + j] = if (j > i) 0 else work.data[i * n + j];
                }
            }
            try ops.matmul(l.view(), try l.view().transpose(), llt.view());
            try ops.binary(.sub, llt.view(), a.view(), llt.view());
            try testing.expect(try matrixNorm(.frobenius, llt.view()) <= 4 * @as(f64, @floatFromInt(n)) * eps * try matrixNorm(.frobenius, a.view()));
        }
    }
}

test "blocked LU and Cholesky accept a row stride that is not a multiple of the column stride" {
    var prng = std.Random.DefaultPrng.init(19);
    const rng = prng.random();
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    var ws = try Gemm.Workspace.init(testing.allocator, 2);
    defer ws.deinit(testing.allocator);
    const n = 100;
    var spd = try spdMatrix(rng, n);
    defer spd.deinit(testing.allocator);
    var odd = try Tensor.init(testing.allocator, &.{ n, 2 * n - 1 });
    defer odd.deinit(testing.allocator);
    const a = try odd.view().slice(1, 0, 2 * n - 1, 2);
    var copy = try Tensor.init(testing.allocator, &.{ n, n });
    defer copy.deinit(testing.allocator);
    var piv: [n]usize = undefined;
    try spd.view().copyTo(a);
    try spd.view().copyTo(copy.view());

    try luFactorBlocked(testing.allocator, pool, &ws, a, &piv);
    const lu_residual = try luResidual(copy.view(), a, &piv);
    try spd.view().copyTo(a);
    try choleskyBlocked(pool, &ws, a);
    try choleskyFactor(copy.view());

    try testing.expect(lu_residual <= 8 * @as(f64, @floatFromInt(n)) * eps);
    for (0..n) |i| {
        for (0..i + 1) |j| try testing.expectApproxEqAbs(copy.data[i * n + j], a.data[at2(a, i, j)], 1e-12);
    }
}

test "Cholesky rejects indefinite and malformed matrices" {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    var ws = try Gemm.Workspace.init(testing.allocator, 2);
    defer ws.deinit(testing.allocator);
    var r = try Tensor.zeros(testing.allocator, &.{ 2, 3 });
    defer r.deinit(testing.allocator);
    var small = try Tensor.init(testing.allocator, &.{ 2, 2 });
    defer small.deinit(testing.allocator);
    var late = try Tensor.init(testing.allocator, &.{ 100, 100 });
    defer late.deinit(testing.allocator);
    var eye = try identity(testing.allocator, 100);
    defer eye.deinit(testing.allocator);

    inline for (.{ false, true }) |blocked| {
        @memcpy(small.data, &[_]f64{ 1, 2, 2, 1 });
        @memcpy(late.data, eye.data);
        late.data[90 * 100 + 90] = -1;
        if (blocked) {
            try testing.expectError(error.NotPositiveDefinite, choleskyBlocked(pool, &ws, small.view()));
            try testing.expectError(error.NotPositiveDefinite, choleskyBlocked(pool, &ws, late.view()));
            try testing.expectError(error.ShapeMismatch, choleskyBlocked(pool, &ws, r.view()));
        } else {
            try testing.expectError(error.NotPositiveDefinite, choleskyFactor(small.view()));
            try testing.expectError(error.NotPositiveDefinite, choleskyFactor(late.view()));
            try testing.expectError(error.ShapeMismatch, choleskyFactor(r.view()));
        }
    }
}

fn allocatingSolveBlocked(allocator: Allocator, pool: *Pool, ws: *const Gemm.Workspace) !void {
    var a = try Tensor.fromSlice(allocator, &.{ 2, 2 }, &.{ 2, 1, 1, 3 });
    defer a.deinit(allocator);
    var b = try Tensor.fromSlice(allocator, &.{2}, &.{ 1, 2 });
    defer b.deinit(allocator);
    var x = try solveBlocked(allocator, pool, ws, a.view(), b.view());
    x.deinit(allocator);
}

test "allocation failure in solveBlocked leaks nothing" {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    var ws = try Gemm.Workspace.init(testing.allocator, 2);
    defer ws.deinit(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, allocatingSolveBlocked, .{ pool, &ws });
}

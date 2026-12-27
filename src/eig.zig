const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const tensor = @import("tensor.zig");
const Tensor = tensor.Tensor;
const View = tensor.View;
const gemm = @import("gemm.zig");
const linalg = @import("linalg.zig");
const Pool = @import("pool.zig").Pool;

const W = gemm.vector_len;
const V = @Vector(W, f64);
const eps = std.math.floatEps(f64);
const max_sweeps = 50;

fn at2(v: View, i: usize, j: usize) usize {
    return v.offset + i * v.strides[0] + j * v.strides[1];
}

fn rotateRows(n: usize, c: f64, s: f64, x: [*]f64, y: [*]f64) void {
    var i: usize = 0;
    const cv: V = @splat(c);
    const sv: V = @splat(s);
    while (i + W <= n) : (i += W) {
        const xv: V = x[i..][0..W].*;
        const yv: V = y[i..][0..W].*;
        x[i..][0..W].* = cv * xv - sv * yv;
        y[i..][0..W].* = sv * xv + cv * yv;
    }
    while (i < n) : (i += 1) {
        const xi = x[i];
        x[i] = c * xi - s * y[i];
        y[i] = s * xi + c * y[i];
    }
}

const Rot = struct { p: usize, q: usize, c: f64, s: f64, app: f64, aqq: f64, apq: f64, t: f64 };

fn rotation(a: []const f64, n: usize, p: usize, q: usize) Rot {
    const app = a[p * n + p];
    const aqq = a[q * n + q];
    const apq = a[p * n + q];
    const theta = (aqq - app) / (2 * apq);
    const t = (if (theta >= 0) @as(f64, 1) else -1) / (@abs(theta) + std.math.hypot(theta, 1));
    const c = 1 / @sqrt(t * t + 1);
    return .{ .p = p, .q = q, .c = c, .s = t * c, .app = app, .aqq = aqq, .apq = apq, .t = t };
}

fn finishPair(a: []f64, n: usize, r: Rot) void {
    a[r.p * n + r.p] = r.app - r.t * r.apq;
    a[r.q * n + r.q] = r.aqq + r.t * r.apq;
    a[r.p * n + r.q] = 0;
    a[r.q * n + r.p] = 0;
}

fn offNorm(a: []const f64, n: usize) f64 {
    var s: f64 = 0;
    for (0..n) |i| {
        for (0..n) |j| {
            if (i != j) s += a[i * n + j] * a[i * n + j];
        }
    }
    return @sqrt(s);
}

fn rotateColumns(x: []f64, rots: []const Rot, active: []const bool) void {
    for (rots, active) |r, act| {
        if (!act) continue;
        const xp = x[r.p];
        x[r.p] = r.c * xp - r.s * x[r.q];
        x[r.q] = r.s * xp + r.c * x[r.q];
    }
}

// One round-robin step: every pair owns its two rows, so all rotations of a step apply in parallel,
// and each pair applies the column rotations to its rows while they are still in cache.
const RoundRobinStep = struct {
    a: []f64,
    vt: []f64,
    n: usize,
    pairs: []const [2]usize,
    rots: []const Rot,
    active: []const bool,

    fn run(job: RoundRobinStep, i: usize, w: usize) void {
        const n = job.n;
        const lo = job.pairs.len * i / w;
        const hi = job.pairs.len * (i + 1) / w;
        for (job.pairs[lo..hi], job.active[lo..hi], job.rots[lo..hi]) |pq, act, r| {
            if (act) {
                rotateRows(n, r.c, r.s, job.a.ptr + pq[0] * n, job.a.ptr + pq[1] * n);
                rotateRows(n, r.c, r.s, job.vt.ptr + pq[0] * n, job.vt.ptr + pq[1] * n);
            }
            for (pq) |row| {
                if (row < n) rotateColumns(job.a[row * n ..][0..n], job.rots, job.active);
            }
        }
        for (job.active[lo..hi], job.rots[lo..hi]) |act, r| {
            if (act) finishPair(job.a, n, r);
        }
    }
};

// Rotations with |a_pq| <= tau are skipped; the sweep loop stops once every off-diagonal entry is below it.
fn sweep(pool: *Pool, a: []f64, vt: []f64, n: usize, tau: f64, players: []usize, pairs: [][2]usize, rots: []Rot, active: []bool) void {
    const m = players.len;
    const workers = @max(1, @min(pool.size(), pairs.len, 3 * n * n / gemm.gemm_grain_flops));
    for (0..m - 1) |_| {
        for (pairs, rots, active, 0..) |*pq, *r, *act, k| {
            const x = players[k];
            const y = players[m - 1 - k];
            pq.* = .{ @min(x, y), @max(x, y) };
            act.* = pq[1] < n and @abs(a[pq[0] * n + pq[1]]) > tau;
            if (act.*) r.* = rotation(a, n, pq[0], pq[1]);
        }
        pool.run(workers, RoundRobinStep{ .a = a, .vt = vt, .n = n, .pairs = pairs, .rots = rots, .active = active }, RoundRobinStep.run);
        std.mem.rotate(usize, players[1..], m - 2);
    }
}

fn checkEigh(n: usize, w: View, v: View) error{ShapeMismatch}!void {
    if (w.rank != 1 or w.shape[0] != n or v.rank != 2 or v.shape[0] != n or v.shape[1] != n) return error.ShapeMismatch;
    assert(w.isWritable() and v.isWritable());
    assert(!View.overlaps(w, v));
}

pub fn eighJacobi(allocator: Allocator, pool: *Pool, a: View, w: View, v: View) (Allocator.Error || error{ ShapeMismatch, NoConvergence })!void {
    if (a.rank != 2 or a.shape[0] != a.shape[1]) return error.ShapeMismatch;
    const n = a.shape[0];
    try checkEigh(n, w, v);
    assert(!View.overlaps(a, w) and !View.overlaps(a, v));
    const work = try allocator.alloc(f64, 2 * n * n);
    defer allocator.free(work);
    const d = work[0 .. n * n];
    const vt = work[n * n ..];
    for (0..n) |i| {
        for (0..i + 1) |j| {
            d[i * n + j] = a.data[at2(a, i, j)];
            d[j * n + i] = d[i * n + j];
        }
    }
    @memset(vt, 0);
    for (0..n) |i| vt[i * n + i] = 1;
    var norm: f64 = 0;
    for (d) |x| norm += x * x;
    norm = @sqrt(norm);
    if (!std.math.isFinite(norm)) return error.NoConvergence;
    const tau = eps * norm / @as(f64, @floatFromInt(@max(n, 1)));
    const m = n + n % 2;
    const players = try allocator.alloc(usize, m);
    defer allocator.free(players);
    for (players, 0..) |*x, i| x.* = i;
    const pairs = try allocator.alloc([2]usize, m / 2);
    defer allocator.free(pairs);
    const rots = try allocator.alloc(Rot, m / 2);
    defer allocator.free(rots);
    const active = try allocator.alloc(bool, m / 2);
    defer allocator.free(active);
    var sweeps: usize = 0;
    while (!(offNorm(d, n) <= eps * norm)) : (sweeps += 1) {
        if (sweeps == max_sweeps) return error.NoConvergence;
        sweep(pool, d, vt, n, tau, players, pairs, rots, active);
    }
    for (players[0..n], 0..) |*x, i| x.* = i;
    const Diag = struct {
        fn less(diag: []const f64, x: usize, y: usize) bool {
            return diag[x] < diag[y];
        }
    };
    const diag = try allocator.alloc(f64, n);
    defer allocator.free(diag);
    for (diag, 0..) |*x, i| x.* = d[i * n + i];
    std.mem.sort(usize, players[0..n], @as([]const f64, diag), Diag.less);
    for (players[0..n], 0..) |src, j| {
        w.data[w.offset + j * w.strides[0]] = diag[src];
        for (0..n) |i| v.data[at2(v, i, j)] = vt[src * n + i];
    }
}

pub fn eighGeneralized(allocator: Allocator, pool: *Pool, ws: *const linalg.Gemm.Workspace, a: View, b: View, w: View, v: View) (Allocator.Error || tensor.ShapeError || error{ ShapeMismatch, NotPositiveDefinite, NoConvergence })!void {
    if (a.rank != 2 or a.shape[0] != a.shape[1] or b.rank != 2 or b.shape[0] != b.shape[1] or b.shape[0] != a.shape[0]) return error.ShapeMismatch;
    const n = a.shape[0];
    try checkEigh(n, w, v);
    assert(!View.overlaps(a, w) and !View.overlaps(a, v) and !View.overlaps(b, w) and !View.overlaps(b, v));
    var l = try b.clone(allocator);
    defer l.deinit(allocator);
    try linalg.choleskyBlocked(pool, ws, l.view());
    var c = try Tensor.init(allocator, &.{ n, n });
    defer c.deinit(allocator);
    for (0..n) |i| {
        for (0..i + 1) |j| {
            c.data[i * n + j] = a.data[at2(a, i, j)];
            c.data[j * n + i] = c.data[i * n + j];
        }
    }
    linalg.solveTriangularBlocked(true, false, pool, ws, l.view(), c.view()) catch unreachable;
    linalg.solveTriangularBlocked(true, false, pool, ws, l.view(), c.view().transpose() catch unreachable) catch unreachable;
    try eighJacobi(allocator, pool, c.view(), w, v);
    linalg.solveTriangularBlocked(false, false, pool, ws, l.view().transpose() catch unreachable, v) catch unreachable;
}

const testing = std.testing;
const ops = @import("ops.zig");

fn randomSymmetric(rng: std.Random, n: usize) !Tensor {
    var a = try Tensor.init(testing.allocator, &.{ n, n });
    for (0..n) |i| {
        for (0..i + 1) |j| {
            a.data[i * n + j] = rng.float(f64) * 2 - 1;
            a.data[j * n + i] = a.data[i * n + j];
        }
    }
    return a;
}

fn spdMatrix(rng: std.Random, n: usize) !Tensor {
    var g = try Tensor.init(testing.allocator, &.{ n, n });
    defer g.deinit(testing.allocator);
    for (g.data) |*x| x.* = rng.float(f64) * 2 - 1;
    var a = try Tensor.zeros(testing.allocator, &.{ n, n });
    try ops.matmul(try g.view().transpose(), g.view(), a.view());
    for (0..n) |i| a.data[i * n + i] += @floatFromInt(n);
    return a;
}

// Returns max(||A V - V diag(w)||_F / ||A||_F, ||V^T V - I||_F) over n eps.
fn eigenError(a: View, w: View, v: View) !f64 {
    const n = a.shape[0];
    var av = try Tensor.zeros(testing.allocator, &.{ n, n });
    defer av.deinit(testing.allocator);
    var vtv = try Tensor.zeros(testing.allocator, &.{ n, n });
    defer vtv.deinit(testing.allocator);
    try ops.matmul(a, v, av.view());
    try ops.matmul(try v.transpose(), v, vtv.view());
    for (0..n) |i| {
        for (0..n) |j| av.data[i * n + j] -= v.data[at2(v, i, j)] * w.data[w.offset + j * w.strides[0]];
        vtv.data[i * n + i] -= 1;
    }
    const an = try linalg.matrixNorm(.frobenius, a);
    const r = try linalg.matrixNorm(.frobenius, av.view()) / (if (an == 0) 1 else an);
    const o = try linalg.matrixNorm(.frobenius, vtv.view());
    return @max(r, o) / (@as(f64, @floatFromInt(n)) * eps);
}

test "Jacobi gives a small residual and orthonormal vectors for every pool size and odd or even n" {
    var prng = std.Random.DefaultPrng.init(61);
    for ([_]usize{ 1, 3 }) |size| {
        const pool = try Pool.init(testing.allocator, testing.io, size);
        defer pool.deinit(testing.allocator);
        for ([_]usize{ 1, 2, 7, 30, 41 }) |n| {
            var a = try randomSymmetric(prng.random(), n);
            defer a.deinit(testing.allocator);
            var w = try Tensor.init(testing.allocator, &.{n});
            defer w.deinit(testing.allocator);
            var v = try Tensor.init(testing.allocator, &.{ n, n });
            defer v.deinit(testing.allocator);
            try eighJacobi(testing.allocator, pool, a.view(), w.view(), v.view());

            try testing.expect(try eigenError(a.view(), w.view(), v.view()) <= 8);
            for (1..n) |i| try testing.expect(w.data[i - 1] <= w.data[i]);
        }
    }
}

test "Jacobi reads only the lower triangle and writes through strided outputs" {
    var prng = std.Random.DefaultPrng.init(62);
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    const n = 9;
    var a = try randomSymmetric(prng.random(), n);
    defer a.deinit(testing.allocator);
    var lower = try a.view().clone(testing.allocator);
    defer lower.deinit(testing.allocator);
    for (0..n) |i| {
        for (i + 1..n) |j| lower.data[i * n + j] = std.math.nan(f64);
    }
    var wbuf = try Tensor.init(testing.allocator, &.{ n, 2 });
    defer wbuf.deinit(testing.allocator);
    var vbuf = try Tensor.init(testing.allocator, &.{ n, n });
    defer vbuf.deinit(testing.allocator);
    const wv = try wbuf.view().select(1, 1);
    const v = try vbuf.view().transpose();

    try eighJacobi(testing.allocator, pool, lower.view(), wv, v);

    try testing.expect(try eigenError(a.view(), wv, v) <= 8);
}

test "Jacobi reproduces known spectra" {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    const n = 20;
    var t = try Tensor.zeros(testing.allocator, &.{ n, n });
    defer t.deinit(testing.allocator);
    for (0..n) |i| {
        t.data[i * n + i] = 2;
        if (i > 0) t.data[i * n + i - 1] = -1;
        if (i + 1 < n) t.data[i * n + i + 1] = -1;
    }
    var d = try Tensor.zeros(testing.allocator, &.{ 4, 4 });
    defer d.deinit(testing.allocator);
    for (0..4, [_]f64{ 3, -1, 3, 0.5 }) |i, x| d.data[i * 4 + i] = x;
    var u = try Tensor.fromSlice(testing.allocator, &.{4}, &.{ 1, 2, -1, 0.5 });
    defer u.deinit(testing.allocator);
    var rep = try Tensor.zeros(testing.allocator, &.{ 4, 4 });
    defer rep.deinit(testing.allocator);
    const uu = 1 + 4 + 1 + 0.25;
    var q = try Tensor.zeros(testing.allocator, &.{ 4, 4 });
    defer q.deinit(testing.allocator);
    for (0..4) |i| {
        for (0..4) |j| q.data[i * 4 + j] = (if (i == j) @as(f64, 1) else 0) - 2 * u.data[i] * u.data[j] / uu;
    }
    var qd = try Tensor.zeros(testing.allocator, &.{ 4, 4 });
    defer qd.deinit(testing.allocator);
    for (0..4) |i| {
        for (0..4, [_]f64{ 2, 2, 2, 5 }) |j, lambda| qd.data[i * 4 + j] = q.data[i * 4 + j] * lambda;
    }
    try ops.matmul(qd.view(), q.view(), rep.view());
    var one = try Tensor.fromSlice(testing.allocator, &.{ 1, 1 }, &.{-4.5});
    defer one.deinit(testing.allocator);
    var w = try Tensor.init(testing.allocator, &.{n});
    defer w.deinit(testing.allocator);
    var v = try Tensor.init(testing.allocator, &.{ n, n });
    defer v.deinit(testing.allocator);
    var w4 = try Tensor.init(testing.allocator, &.{4});
    defer w4.deinit(testing.allocator);
    var v4 = try Tensor.init(testing.allocator, &.{ 4, 4 });
    defer v4.deinit(testing.allocator);
    var w1 = try Tensor.init(testing.allocator, &.{1});
    defer w1.deinit(testing.allocator);
    var v1 = try Tensor.init(testing.allocator, &.{ 1, 1 });
    defer v1.deinit(testing.allocator);

    try eighJacobi(testing.allocator, pool, t.view(), w.view(), v.view());
    for (0..n) |k| {
        const expected = 2 - 2 * @cos(@as(f64, @floatFromInt(k + 1)) * std.math.pi / (n + 1));
        try testing.expectApproxEqAbs(expected, w.data[k], 8 * n * eps);
    }
    try testing.expect(try eigenError(t.view(), w.view(), v.view()) <= 8);

    try eighJacobi(testing.allocator, pool, d.view(), w4.view(), v4.view());
    try testing.expectEqualSlices(f64, &.{ -1, 0.5, 3, 3 }, w4.data);
    try testing.expect(try eigenError(d.view(), w4.view(), v4.view()) <= 8);

    try eighJacobi(testing.allocator, pool, rep.view(), w4.view(), v4.view());
    for (w4.data, [_]f64{ 2, 2, 2, 5 }) |got, expected| try testing.expectApproxEqAbs(expected, got, 32 * eps);
    try testing.expect(try eigenError(rep.view(), w4.view(), v4.view()) <= 8);

    try eighJacobi(testing.allocator, pool, one.view(), w1.view(), v1.view());
    try testing.expectEqualSlices(f64, &.{-4.5}, w1.data);
    try testing.expectEqualSlices(f64, &.{1}, v1.data);
}

test "Jacobi rejects malformed shapes and non-finite input" {
    const pool = try Pool.init(testing.allocator, testing.io, 1);
    defer pool.deinit(testing.allocator);
    var a = try Tensor.zeros(testing.allocator, &.{ 3, 3 });
    defer a.deinit(testing.allocator);
    var rect = try Tensor.zeros(testing.allocator, &.{ 3, 2 });
    defer rect.deinit(testing.allocator);
    var w = try Tensor.init(testing.allocator, &.{3});
    defer w.deinit(testing.allocator);
    var w2 = try Tensor.init(testing.allocator, &.{2});
    defer w2.deinit(testing.allocator);
    var v = try Tensor.init(testing.allocator, &.{ 3, 3 });
    defer v.deinit(testing.allocator);
    a.data[4] = std.math.inf(f64);

    try testing.expectError(error.ShapeMismatch, eighJacobi(testing.allocator, pool, rect.view(), w.view(), v.view()));
    try testing.expectError(error.ShapeMismatch, eighJacobi(testing.allocator, pool, a.view(), w2.view(), v.view()));
    try testing.expectError(error.ShapeMismatch, eighJacobi(testing.allocator, pool, a.view(), w.view(), rect.view()));
    try testing.expectError(error.NoConvergence, eighJacobi(testing.allocator, pool, a.view(), w.view(), v.view()));
}

test "generalized eigenvectors are B-orthonormal with a small residual" {
    var prng = std.Random.DefaultPrng.init(63);
    for ([_]usize{ 1, 3 }) |size| {
        const pool = try Pool.init(testing.allocator, testing.io, size);
        defer pool.deinit(testing.allocator);
        var ws = try linalg.Gemm.Workspace.init(testing.allocator, size);
        defer ws.deinit(testing.allocator);
        for ([_]usize{ 1, 6, 37 }) |n| {
            var a = try randomSymmetric(prng.random(), n);
            defer a.deinit(testing.allocator);
            var b = try spdMatrix(prng.random(), n);
            defer b.deinit(testing.allocator);
            var w = try Tensor.init(testing.allocator, &.{n});
            defer w.deinit(testing.allocator);
            var x = try Tensor.init(testing.allocator, &.{ n, n });
            defer x.deinit(testing.allocator);
            var bx = try Tensor.zeros(testing.allocator, &.{ n, n });
            defer bx.deinit(testing.allocator);
            var ax = try Tensor.zeros(testing.allocator, &.{ n, n });
            defer ax.deinit(testing.allocator);
            var xbx = try Tensor.zeros(testing.allocator, &.{ n, n });
            defer xbx.deinit(testing.allocator);
            try eighGeneralized(testing.allocator, pool, &ws, a.view(), b.view(), w.view(), x.view());

            try ops.matmul(b.view(), x.view(), bx.view());
            try ops.matmul(a.view(), x.view(), ax.view());
            try ops.matmul(try x.view().transpose(), bx.view(), xbx.view());
            for (0..n) |i| {
                for (0..n) |j| ax.data[i * n + j] -= bx.data[i * n + j] * w.data[j];
                xbx.data[i * n + i] -= 1;
            }
            const nf: f64 = @floatFromInt(n);
            const scale = try linalg.matrixNorm(.frobenius, a.view()) + try linalg.matrixNorm(.frobenius, b.view()) * @max(@abs(w.data[0]), @abs(w.data[n - 1]));
            try testing.expect(try linalg.matrixNorm(.frobenius, ax.view()) <= 8 * nf * eps * scale * try linalg.matrixNorm(.frobenius, x.view()));
            try testing.expect(try linalg.matrixNorm(.frobenius, xbx.view()) <= 8 * nf * eps);
            for (1..n) |i| try testing.expect(w.data[i - 1] <= w.data[i]);
        }
    }
}

test "generalized problem rejects an indefinite B" {
    const pool = try Pool.init(testing.allocator, testing.io, 1);
    defer pool.deinit(testing.allocator);
    var ws = try linalg.Gemm.Workspace.init(testing.allocator, 1);
    defer ws.deinit(testing.allocator);
    var a = try Tensor.fromSlice(testing.allocator, &.{ 2, 2 }, &.{ 1, 0, 0, 1 });
    defer a.deinit(testing.allocator);
    var b = try Tensor.fromSlice(testing.allocator, &.{ 2, 2 }, &.{ 1, 2, 2, 1 });
    defer b.deinit(testing.allocator);
    var w = try Tensor.init(testing.allocator, &.{2});
    defer w.deinit(testing.allocator);
    var v = try Tensor.init(testing.allocator, &.{ 2, 2 });
    defer v.deinit(testing.allocator);

    try testing.expectError(error.NotPositiveDefinite, eighGeneralized(testing.allocator, pool, &ws, a.view(), b.view(), w.view(), v.view()));
}

fn allocatingEigen(allocator: Allocator, pool: *Pool, ws: *const linalg.Gemm.Workspace) !void {
    var a = try Tensor.fromSlice(allocator, &.{ 3, 3 }, &.{ 2, 1, 0, 1, 3, 1, 0, 1, 4 });
    defer a.deinit(allocator);
    var b = try Tensor.fromSlice(allocator, &.{ 3, 3 }, &.{ 4, 1, 0, 1, 4, 1, 0, 1, 4 });
    defer b.deinit(allocator);
    var w = try Tensor.init(allocator, &.{3});
    defer w.deinit(allocator);
    var v = try Tensor.init(allocator, &.{ 3, 3 });
    defer v.deinit(allocator);
    try eighJacobi(allocator, pool, a.view(), w.view(), v.view());
    try eighGeneralized(allocator, pool, ws, a.view(), b.view(), w.view(), v.view());
}

test "allocation failure in the eigensolvers leaks nothing" {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    var ws = try linalg.Gemm.Workspace.init(testing.allocator, 2);
    defer ws.deinit(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, allocatingEigen, .{ pool, &ws });
}

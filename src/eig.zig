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

// Scales by a power of two so max |x| is in [0.5, 1): exact, and squares neither underflow nor overflow; E5 in docs/benchmarks.md.
fn scaleToUnit(x: []f64) error{NoConvergence}!i32 {
    var amax: f64 = 0;
    for (x) |xi| {
        if (!std.math.isFinite(xi)) return error.NoConvergence;
        amax = @max(amax, @abs(xi));
    }
    if (amax == 0) return 0;
    const exponent = std.math.frexp(amax).exponent;
    const s = std.math.ldexp(@as(f64, 1), -exponent);
    for (x) |*xi| xi.* *= s;
    return exponent;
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
    const exponent = try scaleToUnit(d);
    var norm: f64 = 0;
    for (d) |x| norm += x * x;
    norm = @sqrt(norm);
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
    const unscale = std.math.ldexp(@as(f64, 1), exponent);
    for (diag, 0..) |*x, i| x.* = d[i * n + i] * unscale;
    std.mem.sort(usize, players[0..n], @as([]const f64, diag), Diag.less);
    for (players[0..n], 0..) |src, j| {
        w.data[w.offset + j * w.strides[0]] = diag[src];
        for (0..n) |i| v.data[at2(v, i, j)] = vt[src * n + i];
    }
}

fn dotRow(x: []const f64, y: []const f64) f64 {
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + W <= x.len) : (i += W) acc += @as(V, x[i..][0..W].*) * @as(V, y[i..][0..W].*);
    var s = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) s += x[i] * y[i];
    return s;
}

// Rows of the trailing block below step k: p = tau * A22 v, or the rank-2 update A22 -= v w^T + w v^T.
const TrailingRows = struct {
    h: []f64,
    n: usize,
    k: usize,
    v: []const f64,
    p: []f64,
    tau: f64,
    update: bool,

    fn run(job: TrailingRows, t: usize, workers: usize) void {
        const k1 = job.k + 1;
        const m = job.n - k1;
        for (m * t / workers..m * (t + 1) / workers) |r| {
            const row = job.h[(k1 + r) * job.n + k1 ..][0..m];
            if (!job.update) {
                job.p[r] = job.tau * dotRow(row, job.v);
                continue;
            }
            const vr: V = @splat(job.v[r]);
            const pr: V = @splat(job.p[r]);
            var i: usize = 0;
            while (i + W <= m) : (i += W) {
                row[i..][0..W].* = @as(V, row[i..][0..W].*) - vr * @as(V, job.p[i..][0..W].*) - pr * @as(V, job.v[i..][0..W].*);
            }
            while (i < m) : (i += 1) row[i] -= job.v[r] * job.p[i] + job.p[r] * job.v[i];
        }
    }
};

// Rows of Q^T = H_{n-2} ... H_0 touched by reflector k: M_r -= tau (M_r . v) v^T.
const ReflectRows = struct {
    zt: []f64,
    n: usize,
    k: usize,
    v: []const f64,
    tau: f64,

    fn run(job: ReflectRows, t: usize, workers: usize) void {
        const k1 = job.k + 1;
        const m = job.n - k1;
        for (m * t / workers..m * (t + 1) / workers) |r| {
            const row = job.zt[(k1 + r) * job.n + k1 ..][0..m];
            const s: V = @splat(job.tau * dotRow(row, job.v));
            var i: usize = 0;
            while (i + W <= m) : (i += W) row[i..][0..W].* = @as(V, row[i..][0..W].*) - s * @as(V, job.v[i..][0..W].*);
            while (i < m) : (i += 1) row[i] -= s[0] * job.v[i];
        }
    }
};

// Applies one QL sweep's rotations (rows m-1..l, in order) to a column strip of Z^T, carrying the shared row in registers.
fn stripRotations(comptime L: usize, zt: []f64, n: usize, col: usize, m: usize, cs: []const [2]f64) void {
    const VL = @Vector(L, f64);
    var carry: VL = zt[m * n + col ..][0..L].*;
    var i = m;
    for (cs) |r| {
        i -= 1;
        const x: VL = zt[i * n + col ..][0..L].*;
        const c: VL = @splat(r[0]);
        const s: VL = @splat(r[1]);
        zt[(i + 1) * n + col ..][0..L].* = s * x + c * carry;
        carry = c * x - s * carry;
    }
    zt[i * n + col ..][0..L].* = carry;
}

const RotationStrips = struct {
    zt: []f64,
    n: usize,
    m: usize,
    cs: []const [2]f64,

    fn run(job: RotationStrips, t: usize, workers: usize) void {
        const blocks = job.n / W;
        var col = blocks * t / workers * W;
        const end = if (t + 1 == workers) job.n else blocks * (t + 1) / workers * W;
        while (col + 4 * W <= end) : (col += 4 * W) stripRotations(4 * W, job.zt, job.n, col, job.m, job.cs);
        while (col + W <= end) : (col += W) stripRotations(W, job.zt, job.n, col, job.m, job.cs);
        while (col < end) : (col += 1) stripRotations(1, job.zt, job.n, col, job.m, job.cs);
    }
};

const max_ql_iterations = 30;

// Panel and reflector block width for the reduction; E4 in docs/benchmarks.md.
const eigh_block = 64;

pub fn eigh(allocator: Allocator, pool: *Pool, ws: *const linalg.Gemm.Workspace, a: View, w: View, v: View) (Allocator.Error || error{ ShapeMismatch, NoConvergence })!void {
    return eighBlock(eigh_block, allocator, pool, ws, a, w, v);
}

fn sub2(a: View, r0: usize, r1: usize, c0: usize, c1: usize) View {
    return (a.slice(0, r0, r1, 1) catch unreachable).slice(1, c0, c1, 1) catch unreachable;
}

fn tr(a: View) View {
    return a.transpose() catch unreachable;
}

fn eighBlock(comptime nb: usize, allocator: Allocator, pool: *Pool, ws: *const linalg.Gemm.Workspace, a: View, w: View, v: View) (Allocator.Error || error{ ShapeMismatch, NoConvergence })!void {
    if (a.rank != 2 or a.shape[0] != a.shape[1]) return error.ShapeMismatch;
    const n = a.shape[0];
    try checkEigh(n, w, v);
    assert(!View.overlaps(a, w) and !View.overlaps(a, v));
    if (n == 0) return;
    const work = try allocator.alloc(f64, 2 * n * n + 6 * n);
    defer allocator.free(work);
    const h = work[0 .. n * n];
    const zt = work[n * n .. 2 * n * n];
    const d = work[2 * n * n ..][0..n];
    const e = work[2 * n * n + n ..][0..n];
    const tau = work[2 * n * n + 2 * n ..][0..n];
    const p = work[2 * n * n + 3 * n ..][0..n];
    const cs = std.mem.bytesAsSlice([2]f64, std.mem.sliceAsBytes(work[2 * n * n + 4 * n ..][0 .. 2 * n]));
    const extra = try allocator.alloc(f64, if (n > 2 * nb) 4 * n * nb + 2 * nb * nb + 2 * nb else 0);
    defer allocator.free(extra);
    for (0..n) |i| {
        for (0..i + 1) |j| {
            h[i * n + j] = a.data[at2(a, i, j)];
            h[j * n + i] = h[i * n + j];
        }
    }
    const exponent = try scaleToUnit(h);

    var k0: usize = 0;
    if (n > 2 * nb) {
        const wt = extra[0 .. nb * n];
        const y = extra[4 * n * nb + 2 * nb * nb ..][0 .. 2 * nb];
        const hv = View.fromSlice(h, &.{ n, n }) catch unreachable;
        const wv = View.fromSlice(wt, &.{ nb, n }) catch unreachable;
        while (n - k0 > 2 * nb) : (k0 += nb) {
            const k1 = k0 + nb;
            for (k0..k1) |j| {
                const jj = j - k0;
                const m = n - j - 1;
                const row = h[j * n + j ..][0 .. n - j];
                for (0..jj) |t| {
                    const vrow = h[(k0 + t) * n + j ..][0 .. n - j];
                    const wrow = wt[t * n + j ..][0 .. n - j];
                    const vj = vrow[0];
                    const wj = wrow[0];
                    for (row, vrow, wrow) |*xr, vc, wc| xr.* -= vc * wj + wc * vj;
                }
                const x = row[1..];
                d[j] = row[0];
                const alpha = x[0];
                const xnorm = @sqrt(dotRow(x[1..], x[1..]));
                const wcol = wt[jj * n + j + 1 ..][0..m];
                if (xnorm == 0) {
                    e[j] = alpha;
                    tau[j] = 0;
                    @memset(wcol, 0);
                    continue;
                }
                const beta = -std.math.copysign(std.math.hypot(alpha, xnorm), alpha);
                tau[j] = (beta - alpha) / beta;
                const scale = 1 / (alpha - beta);
                for (x[1..]) |*xi| xi.* *= scale;
                x[0] = 1;
                e[j] = beta;
                const workers = @max(1, @min(pool.size(), m, 2 * m * m / gemm.gemm_grain_flops));
                pool.run(workers, TrailingRows{ .h = h, .n = n, .k = j, .v = x, .p = p[0..m], .tau = tau[j], .update = false }, TrailingRows.run);
                for (0..jj) |t| {
                    y[t] = dotRow(wt[t * n + j + 1 ..][0..m], x);
                    y[nb + t] = dotRow(h[(k0 + t) * n + j + 1 ..][0..m], x);
                }
                for (0..jj) |t| {
                    const c1 = tau[j] * y[t];
                    const c2 = tau[j] * y[nb + t];
                    for (p[0..m], h[(k0 + t) * n + j + 1 ..][0..m], wt[t * n + j + 1 ..][0..m]) |*pr, vr, wr| pr.* -= c1 * vr + c2 * wr;
                }
                const half = 0.5 * tau[j] * dotRow(p[0..m], x);
                for (wcol, p[0..m], x) |*wr, pr, vr| wr.* = pr - half * vr;
            }
            const c = sub2(hv, k1, n, k1, n);
            const vt = sub2(hv, k0, k1, k1, n);
            const wtb = sub2(wv, 0, nb, k1, n);
            linalg.Gemm.matmulSubParallel(pool, ws, tr(vt), wtb, c) catch unreachable;
            linalg.Gemm.matmulSubParallel(pool, ws, tr(wtb), vt, c) catch unreachable;
        }
    }

    for (k0..n - 1) |k| {
        const m = n - k - 1;
        const x = h[k * n + k + 1 ..][0..m];
        d[k] = h[k * n + k];
        const alpha = x[0];
        const xnorm = @sqrt(dotRow(x[1..], x[1..]));
        if (xnorm == 0) {
            e[k] = alpha;
            tau[k] = 0;
            continue;
        }
        const beta = -std.math.copysign(std.math.hypot(alpha, xnorm), alpha);
        tau[k] = (beta - alpha) / beta;
        const scale = 1 / (alpha - beta);
        for (x[1..]) |*xi| xi.* *= scale;
        x[0] = 1;
        e[k] = beta;
        const workers = @max(1, @min(pool.size(), m, 2 * m * m / gemm.gemm_grain_flops));
        var job = TrailingRows{ .h = h, .n = n, .k = k, .v = x, .p = p[0..m], .tau = tau[k], .update = false };
        pool.run(workers, job, TrailingRows.run);
        const half = 0.5 * tau[k] * dotRow(p[0..m], x);
        for (p[0..m], x) |*pi, vi| pi.* -= half * vi;
        job.update = true;
        pool.run(workers, job, TrailingRows.run);
    }
    d[n - 1] = h[n * n - 1];
    e[n - 1] = 0;

    @memset(zt, 0);
    for (0..n) |i| zt[i * n + i] = 1;
    const blocks: usize = if (n > 2 * nb + 1) (n - 1 - 2 * nb) / nb else 0;
    var k = n - 1;
    while (k > blocks * nb) {
        k -= 1;
        if (tau[k] == 0) continue;
        const m = n - k - 1;
        const workers = @max(1, @min(pool.size(), m, 4 * m * m / gemm.gemm_grain_flops));
        pool.run(workers, ReflectRows{ .zt = zt, .n = n, .k = k, .v = h[k * n + k + 1 ..][0..m], .tau = tau[k] }, ReflectRows.run);
    }
    var blk: usize = blocks;
    while (blk > 0) {
        blk -= 1;
        const q0 = blk * nb;
        const m = n - q0 - 1;
        const ub = extra[0 .. m * nb];
        const xb = extra[n * nb ..][0 .. m * nb];
        const yb = extra[2 * n * nb ..][0 .. m * nb];
        const g = extra[4 * n * nb ..][0 .. nb * nb];
        const tm = extra[4 * n * nb + nb * nb ..][0 .. nb * nb];
        for (0..m) |r| {
            const row = q0 + 1 + r;
            for (0..nb) |i| {
                const kr = q0 + nb - 1 - i;
                ub[r * nb + i] = if (row > kr and tau[kr] != 0) h[kr * n + row] else 0;
            }
        }
        const ubv = View.fromSlice(ub, &.{ m, nb }) catch unreachable;
        const gv = View.fromSlice(g, &.{ nb, nb }) catch unreachable;
        const tv = View.fromSlice(tm, &.{ nb, nb }) catch unreachable;
        const xv = View.fromSlice(xb, &.{ m, nb }) catch unreachable;
        const yv = View.fromSlice(yb, &.{ m, nb }) catch unreachable;
        linalg.Gemm.matmulParallel(pool, ws, tr(ubv), ubv, gv) catch unreachable;
        @memset(tm, 0);
        for (0..nb) |i| {
            const ti = tau[q0 + nb - 1 - i];
            tm[i * nb + i] = ti;
            for (0..i) |l| {
                var s2: f64 = 0;
                for (l..i) |q| s2 += tm[l * nb + q] * g[q * nb + i];
                tm[l * nb + i] = -ti * s2;
            }
        }
        const mb = sub2(View.fromSlice(zt, &.{ n, n }) catch unreachable, q0 + 1, n, q0 + 1, n);
        linalg.Gemm.matmulParallel(pool, ws, mb, ubv, xv) catch unreachable;
        linalg.Gemm.matmulParallel(pool, ws, xv, tv, yv) catch unreachable;
        linalg.Gemm.matmulSubParallel(pool, ws, yv, tr(ubv), mb) catch unreachable;
    }

    for (0..n) |l| {
        var iter: usize = 0;
        while (true) {
            var m = l;
            while (m + 1 < n) : (m += 1) {
                if (@abs(e[m]) <= eps * (@abs(d[m]) + @abs(d[m + 1])) or @abs(e[m]) < std.math.floatMin(f64)) break;
            }
            if (m == l) break;
            if (iter == max_ql_iterations) return error.NoConvergence;
            iter += 1;
            var g = (d[l + 1] - d[l]) / (2 * e[l]);
            var r = std.math.hypot(g, 1);
            g = d[m] - d[l] + e[l] / (g + std.math.copysign(r, g));
            var s: f64 = 1;
            var c: f64 = 1;
            var pp: f64 = 0;
            var count: usize = 0;
            var i = m;
            var deflated = false;
            while (i > l) {
                i -= 1;
                const f = s * e[i];
                const b = c * e[i];
                r = std.math.hypot(f, g);
                e[i + 1] = r;
                if (r == 0) {
                    d[i + 1] -= pp;
                    e[m] = 0;
                    deflated = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - pp;
                r = (d[i] - g) * s + 2 * c * b;
                pp = s * r;
                d[i + 1] = g + pp;
                g = c * r - b;
                if (pool.size() > 1) {
                    cs[count] = .{ c, s };
                    count += 1;
                } else rotateRows(n, c, s, zt.ptr + i * n, zt.ptr + (i + 1) * n);
            }
            if (count > 0) {
                const workers = @max(1, @min(pool.size(), n / W, 6 * n * count / gemm.gemm_grain_flops));
                pool.run(workers, RotationStrips{ .zt = zt, .n = n, .m = m, .cs = cs[0..count] }, RotationStrips.run);
            }
            if (deflated) continue;
            d[l] -= pp;
            e[l] = g;
            e[m] = 0;
        }
    }

    const order = try allocator.alloc(usize, n);
    defer allocator.free(order);
    for (order, 0..) |*x, i| x.* = i;
    const Diag = struct {
        fn less(diag: []const f64, x: usize, y: usize) bool {
            return diag[x] < diag[y];
        }
    };
    std.mem.sort(usize, order, @as([]const f64, d), Diag.less);
    const unscale = std.math.ldexp(@as(f64, 1), exponent);
    for (order, 0..) |src, j| {
        w.data[w.offset + j * w.strides[0]] = d[src] * unscale;
        for (0..n) |i| v.data[at2(v, i, j)] = zt[src * n + i];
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
    try eigh(allocator, pool, ws, c.view(), w, v);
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

const Solver = enum { jacobi, tridiagonal };

fn solveEigh(comptime s: Solver, pool: *Pool, ws: *const linalg.Gemm.Workspace, a: View, w: View, v: View) !void {
    switch (s) {
        .jacobi => try eighJacobi(testing.allocator, pool, a, w, v),
        .tridiagonal => try eigh(testing.allocator, pool, ws, a, w, v),
    }
}

test "both solvers give a small residual and orthonormal vectors for every pool size and odd or even n" {
    inline for (.{ Solver.jacobi, Solver.tridiagonal }) |solver| {
        var prng = std.Random.DefaultPrng.init(61);
        for ([_]usize{ 1, 3 }) |size| {
            const pool = try Pool.init(testing.allocator, testing.io, size);
            defer pool.deinit(testing.allocator);
            var ws = try linalg.Gemm.Workspace.init(testing.allocator, pool.size());
            defer ws.deinit(testing.allocator);
            for ([_]usize{ 1, 2, 7, 30, 41 }) |n| {
                var a = try randomSymmetric(prng.random(), n);
                defer a.deinit(testing.allocator);
                var w = try Tensor.init(testing.allocator, &.{n});
                defer w.deinit(testing.allocator);
                var v = try Tensor.init(testing.allocator, &.{ n, n });
                defer v.deinit(testing.allocator);
                try solveEigh(solver, pool, &ws, a.view(), w.view(), v.view());

                try testing.expect(try eigenError(a.view(), w.view(), v.view()) <= 8);
                for (1..n) |i| try testing.expect(w.data[i - 1] <= w.data[i]);
            }
        }
    }
}

test "both solvers are accurate on matrices scaled near underflow and overflow" {
    inline for (.{ Solver.jacobi, Solver.tridiagonal }) |solver| {
        var prng = std.Random.DefaultPrng.init(63);
        const pool = try Pool.init(testing.allocator, testing.io, 2);
        defer pool.deinit(testing.allocator);
        var ws = try linalg.Gemm.Workspace.init(testing.allocator, pool.size());
        defer ws.deinit(testing.allocator);
        for ([_]usize{ 3, 150 }) |n| {
            var a = try randomSymmetric(prng.random(), n);
            defer a.deinit(testing.allocator);
            var scaled = try Tensor.init(testing.allocator, &.{ n, n });
            defer scaled.deinit(testing.allocator);
            var w = try Tensor.init(testing.allocator, &.{n});
            defer w.deinit(testing.allocator);
            var v = try Tensor.init(testing.allocator, &.{ n, n });
            defer v.deinit(testing.allocator);
            for ([_]f64{ 1e-170, 1e-300, 1e200, 1e300 }) |s| {
                for (scaled.data, a.data) |*y, x| y.* = s * x;

                try solveEigh(solver, pool, &ws, scaled.view(), w.view(), v.view());

                for (w.data) |*x| x.* /= s;
                try testing.expect(try eigenError(a.view(), w.view(), v.view()) <= 16);
            }
        }
    }
}

test "both solvers read only the lower triangle and write through strided outputs" {
    inline for (.{ Solver.jacobi, Solver.tridiagonal }) |solver| {
        var prng = std.Random.DefaultPrng.init(62);
        const pool = try Pool.init(testing.allocator, testing.io, 2);
        defer pool.deinit(testing.allocator);
        var ws = try linalg.Gemm.Workspace.init(testing.allocator, pool.size());
        defer ws.deinit(testing.allocator);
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

        try solveEigh(solver, pool, &ws, lower.view(), wv, v);

        try testing.expect(try eigenError(a.view(), wv, v) <= 8);
    }
}

test "both solvers reproduce known spectra" {
    inline for (.{ Solver.jacobi, Solver.tridiagonal }) |solver| {
        const pool = try Pool.init(testing.allocator, testing.io, 2);
        defer pool.deinit(testing.allocator);
        var ws = try linalg.Gemm.Workspace.init(testing.allocator, pool.size());
        defer ws.deinit(testing.allocator);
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

        try solveEigh(solver, pool, &ws, t.view(), w.view(), v.view());
        for (0..n) |k| {
            const expected = 2 - 2 * @cos(@as(f64, @floatFromInt(k + 1)) * std.math.pi / (n + 1));
            try testing.expectApproxEqAbs(expected, w.data[k], 8 * n * eps);
        }
        try testing.expect(try eigenError(t.view(), w.view(), v.view()) <= 8);

        try solveEigh(solver, pool, &ws, d.view(), w4.view(), v4.view());
        try testing.expectEqualSlices(f64, &.{ -1, 0.5, 3, 3 }, w4.data);
        try testing.expect(try eigenError(d.view(), w4.view(), v4.view()) <= 8);

        try solveEigh(solver, pool, &ws, rep.view(), w4.view(), v4.view());
        for (w4.data, [_]f64{ 2, 2, 2, 5 }) |got, expected| try testing.expectApproxEqAbs(expected, got, 32 * eps);
        try testing.expect(try eigenError(rep.view(), w4.view(), v4.view()) <= 8);

        try solveEigh(solver, pool, &ws, one.view(), w1.view(), v1.view());
        try testing.expectEqualSlices(f64, &.{-4.5}, w1.data);
        try testing.expectEqualSlices(f64, &.{1}, v1.data);
    }
}

test "eigh matches Jacobi on larger and already tridiagonal input for every block size and pool size" {
    var prng = std.Random.DefaultPrng.init(64);
    const pool1 = try Pool.init(testing.allocator, testing.io, 1);
    defer pool1.deinit(testing.allocator);
    const pool = try Pool.init(testing.allocator, testing.io, 3);
    defer pool.deinit(testing.allocator);
    var ws = try linalg.Gemm.Workspace.init(testing.allocator, 3);
    defer ws.deinit(testing.allocator);
    const n = 150;
    var a = try randomSymmetric(prng.random(), n);
    defer a.deinit(testing.allocator);
    var t = try Tensor.zeros(testing.allocator, &.{ n, n });
    defer t.deinit(testing.allocator);
    for (0..n) |i| {
        t.data[i * n + i] = prng.random().float(f64);
        if (i > 0) {
            t.data[i * n + i - 1] = prng.random().float(f64) - 0.5;
            t.data[(i - 1) * n + i] = t.data[i * n + i - 1];
        }
    }
    var wj = try Tensor.init(testing.allocator, &.{n});
    defer wj.deinit(testing.allocator);
    var w = try Tensor.init(testing.allocator, &.{n});
    defer w.deinit(testing.allocator);
    var v = try Tensor.init(testing.allocator, &.{ n, n });
    defer v.deinit(testing.allocator);
    const scale = try linalg.matrixNorm(.frobenius, a.view());

    for ([_]View{ a.view(), t.view() }) |m| {
        try eighJacobi(testing.allocator, pool, m, wj.view(), v.view());
        inline for (.{ 16, 32, 64 }) |nb| {
            for ([_]*Pool{ pool1, pool }) |p| {
                try eighBlock(nb, testing.allocator, p, &ws, m, w.view(), v.view());

                try testing.expect(try eigenError(m, w.view(), v.view()) <= 8);
                for (wj.data, w.data) |x, y| try testing.expectApproxEqAbs(x, y, 8 * n * eps * scale);
            }
        }
    }
}

test "both solvers reject malformed shapes and non-finite input" {
    inline for (.{ Solver.jacobi, Solver.tridiagonal }) |solver| {
        const pool = try Pool.init(testing.allocator, testing.io, 1);
        defer pool.deinit(testing.allocator);
        var ws = try linalg.Gemm.Workspace.init(testing.allocator, pool.size());
        defer ws.deinit(testing.allocator);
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

        try testing.expectError(error.ShapeMismatch, solveEigh(solver, pool, &ws, rect.view(), w.view(), v.view()));
        try testing.expectError(error.ShapeMismatch, solveEigh(solver, pool, &ws, a.view(), w2.view(), v.view()));
        try testing.expectError(error.ShapeMismatch, solveEigh(solver, pool, &ws, a.view(), w.view(), rect.view()));
        try testing.expectError(error.NoConvergence, solveEigh(solver, pool, &ws, a.view(), w.view(), v.view()));
    }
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
    try eigh(allocator, pool, ws, a.view(), w.view(), v.view());
    try eighGeneralized(allocator, pool, ws, a.view(), b.view(), w.view(), v.view());
}

test "allocation failure in the eigensolvers leaks nothing" {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    var ws = try linalg.Gemm.Workspace.init(testing.allocator, 2);
    defer ws.deinit(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, allocatingEigen, .{ pool, &ws });
}

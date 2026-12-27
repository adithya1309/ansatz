const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const tensor = @import("tensor.zig");
const Tensor = tensor.Tensor;
const View = tensor.View;
const linalg = @import("linalg.zig");
const eig = @import("eig.zig");
const gemm = @import("gemm.zig");
const Pool = @import("pool.zig").Pool;
const Dual = @import("dual.zig").Dual;

const W = gemm.vector_len;
const V = @Vector(W, f64);

pub const Error = tensor.ShapeError || Allocator.Error || error{ ShapeMismatch, NotPositiveDefinite };

pub fn accelerationsReference(allocator: Allocator, system: anytype, q: []const f64, qd: []const f64, qdd: []f64) (tensor.ShapeError || Allocator.Error || error{ ShapeMismatch, Singular })!void {
    const n = q.len;
    if (qd.len != n or qdd.len != n) return error.ShapeMismatch;
    const D2 = Dual(Dual(f64));
    const z = try allocator.alloc(D2, 2 * n);
    defer allocator.free(z);
    for (z[0..n], q) |*d, v| d.* = .{ .val = .{ .val = v, .eps = 0 }, .eps = .{ .val = 0, .eps = 0 } };
    for (z[n..], qd) |*d, v| d.* = .{ .val = .{ .val = v, .eps = 0 }, .eps = .{ .val = 0, .eps = 0 } };
    var mass = try Tensor.init(allocator, &.{ n, n });
    defer mass.deinit(allocator);
    var rhs = try Tensor.init(allocator, &.{n});
    defer rhs.deinit(allocator);

    for (0..n) |i| {
        z[n + i].eps.val = 1;
        var r: f64 = 0;
        for (0..2 * n) |j| {
            z[j].val.eps = 1;
            const l = system.lagrangian(D2, z[0..n], z[n..]);
            z[j].val.eps = 0;
            if (j < n) {
                r -= l.eps.eps * qd[j];
                if (j == i) r += l.val.eps;
            } else {
                mass.data[i * n + (j - n)] = l.eps.eps;
            }
        }
        rhs.data[i] = r;
        z[n + i].eps.val = 0;
    }

    var x = try linalg.solve(allocator, mass.view(), rhs.view());
    defer x.deinit(allocator);
    @memcpy(qdd, x.data);
}

// Worker t owns rows t, t + workers, ...: M_ij for j >= i, and -d/dqd_i (grad_q L . qd) through one directional seed on q.
fn AccelRows(comptime System: type) type {
    return struct {
        system: System,
        q: []const f64,
        qd: []const f64,
        bufs: []Dual(Dual(f64)),
        mass: []f64,
        rhs: []f64,

        fn run(job: @This(), t: usize, workers: usize) void {
            const D2 = Dual(Dual(f64));
            const n = job.q.len;
            const z = job.bufs[2 * n * t ..][0 .. 2 * n];
            for (z[0..n], job.q) |*d, v| d.* = .{ .val = .{ .val = v, .eps = 0 }, .eps = .{ .val = 0, .eps = 0 } };
            for (z[n..], job.qd) |*d, v| d.* = .{ .val = .{ .val = v, .eps = 0 }, .eps = .{ .val = 0, .eps = 0 } };
            var i = t;
            while (i < n) : (i += workers) {
                z[n + i].eps.val = 1;
                for (i..n) |j| {
                    z[n + j].val.eps = 1;
                    const m = job.system.lagrangian(D2, z[0..n], z[n..]).eps.eps;
                    z[n + j].val.eps = 0;
                    job.mass[i * n + j] = m;
                    job.mass[j * n + i] = m;
                }
                for (z[0..n], job.qd) |*d, v| d.val.eps = v;
                job.rhs[i] = -job.system.lagrangian(D2, z[0..n], z[n..]).eps.eps;
                for (z[0..n]) |*d| d.val.eps = 0;
                z[n + i].eps.val = 0;
            }
        }
    };
}

pub fn accelerations(allocator: Allocator, pool: *Pool, system: anytype, q: []const f64, qd: []const f64, qdd: []f64) Error!void {
    const n = q.len;
    if (qd.len != n or qdd.len != n) return error.ShapeMismatch;
    const workers = @max(1, @min(pool.size(), n));
    const bufs = try allocator.alloc(Dual(Dual(f64)), 2 * n * workers);
    defer allocator.free(bufs);
    const z = try allocator.alloc(Dual(f64), 2 * n);
    defer allocator.free(z);
    var mass = try Tensor.init(allocator, &.{ n, n });
    defer mass.deinit(allocator);
    var rhs = try Tensor.init(allocator, &.{n});
    defer rhs.deinit(allocator);
    const Rows = AccelRows(@TypeOf(system));
    pool.run(workers, Rows{ .system = system, .q = q, .qd = qd, .bufs = bufs, .mass = mass.data, .rhs = rhs.data }, Rows.run);
    for (z[0..n], q) |*d, v| d.* = .{ .val = v, .eps = 0 };
    for (z[n..], qd) |*d, v| d.* = .{ .val = v, .eps = 0 };
    for (0..n) |i| {
        z[i].eps = 1;
        rhs.data[i] += system.lagrangian(Dual(f64), z[0..n], z[n..]).eps;
        z[i].eps = 0;
    }
    try linalg.choleskyFactor(mass.view());
    linalg.solveTriangular(true, false, mass.view(), rhs.view()) catch unreachable;
    linalg.solveTriangular(false, false, mass.view().transpose() catch unreachable, rhs.view()) catch unreachable;
    @memcpy(qdd, rhs.data);
}

pub fn energy(allocator: Allocator, system: anytype, q: []const f64, qd: []const f64) (Allocator.Error || error{ShapeMismatch})!f64 {
    const n = q.len;
    if (qd.len != n) return error.ShapeMismatch;
    const D = Dual(f64);
    const z = try allocator.alloc(D, 2 * n);
    defer allocator.free(z);
    for (z[0..n], q) |*d, v| d.* = .{ .val = v, .eps = 0 };
    for (z[n..], qd) |*d, v| d.* = .{ .val = v, .eps = v };
    const l = system.lagrangian(D, z[0..n], z[n..]);
    return l.eps - l.val;
}

pub fn rk4Step(allocator: Allocator, pool: *Pool, system: anytype, q: []f64, qd: []f64, dt: f64) Error!void {
    const n = q.len;
    if (qd.len != n) return error.ShapeMismatch;
    const buf = try allocator.alloc(f64, 10 * n);
    defer allocator.free(buf);
    const kq = buf[0 .. 4 * n];
    const kv = buf[4 * n .. 8 * n];
    const tq = buf[8 * n .. 9 * n];
    const tv = buf[9 * n .. 10 * n];
    const frac = [_]f64{ 0, 0.5, 0.5, 1 };
    // Stage 0 reads k at h = 0, and 0 * NaN from stale memory would be NaN.
    @memset(buf[0 .. 8 * n], 0);

    for (0..4) |s| {
        const prev = if (s == 0) 0 else (s - 1) * n;
        const h = frac[s] * dt;
        for (0..n) |i| {
            tq[i] = q[i] + h * kq[prev + i];
            tv[i] = qd[i] + h * kv[prev + i];
        }
        @memcpy(kq[s * n ..][0..n], tv);
        try accelerations(allocator, pool, system, tq, tv, kv[s * n ..][0..n]);
    }
    for (0..n) |i| {
        q[i] += dt / 6 * (kq[i] + 2 * kq[n + i] + 2 * kq[2 * n + i] + kq[3 * n + i]);
        qd[i] += dt / 6 * (kv[i] + 2 * kv[n + i] + 2 * kv[2 * n + i] + kv[3 * n + i]);
    }
}

fn checkSquare(n: usize, m: View) error{ShapeMismatch}!void {
    if (m.rank != 2 or m.shape[0] != n or m.shape[1] != n) return error.ShapeMismatch;
}

pub fn linearize(allocator: Allocator, system: anytype, q0: []const f64, mass: View, stiffness: View) (Allocator.Error || error{ShapeMismatch})!void {
    const n = q0.len;
    try checkSquare(n, mass);
    try checkSquare(n, stiffness);
    assert(mass.isWritable() and stiffness.isWritable() and !View.overlaps(mass, stiffness));
    const D2 = Dual(Dual(f64));
    const z = try allocator.alloc(D2, 2 * n);
    defer allocator.free(z);
    for (z[0..n], q0) |*d, v| d.* = .{ .val = .{ .val = v, .eps = 0 }, .eps = .{ .val = 0, .eps = 0 } };
    for (z[n..]) |*d| d.* = .{ .val = .{ .val = 0, .eps = 0 }, .eps = .{ .val = 0, .eps = 0 } };
    for ([_]View{ mass, stiffness }, [_]usize{ n, 0 }, [_]f64{ 1, -1 }) |out, base, sign| {
        for (0..n) |i| {
            z[base + i].eps.val = 1;
            for (i..n) |j| {
                z[base + j].val.eps = 1;
                const h = sign * system.lagrangian(D2, z[0..n], z[n..]).eps.eps;
                z[base + j].val.eps = 0;
                out.data[out.offset + i * out.strides[0] + j * out.strides[1]] = h;
                out.data[out.offset + j * out.strides[0] + i * out.strides[1]] = h;
            }
            z[base + i].eps.val = 0;
        }
    }
}

pub fn normalModes(allocator: Allocator, pool: *Pool, ws: *const linalg.Gemm.Workspace, mass: View, stiffness: View, omega: View, modes: View) (Allocator.Error || tensor.ShapeError || error{ ShapeMismatch, NotPositiveDefinite, NoConvergence, Unstable })!void {
    try eig.eighGeneralized(allocator, pool, ws, stiffness, mass, omega, modes);
    const n = omega.shape[0];
    if (n == 0) return;
    const at = struct {
        fn f(v: View, i: usize) *f64 {
            return &v.data[v.offset + i * v.strides[0]];
        }
    }.f;
    const top = @max(@abs(at(omega, 0).*), @abs(at(omega, n - 1).*));
    if (at(omega, 0).* < -8 * @as(f64, @floatFromInt(n)) * std.math.floatEps(f64) * top) return error.Unstable;
    for (0..n) |i| at(omega, i).* = @sqrt(@max(at(omega, i).*, 0));
}

pub const PendulumChain = struct {
    m: f64,
    l: f64,
    g: f64,

    pub fn lagrangian(self: PendulumChain, comptime S: type, q: []const S, qd: []const S) S {
        var vx = S.constant(0);
        var vy = S.constant(0);
        var depth = S.constant(0);
        var kinetic = S.constant(0);
        var height = S.constant(0);
        for (q, qd) |qi, qdi| {
            const c = qi.cos();
            vx = vx.add(c.mul(qdi));
            vy = vy.add(qi.sin().mul(qdi));
            depth = depth.add(c);
            kinetic = kinetic.add(vx.mul(vx).add(vy.mul(vy)));
            height = height.add(depth);
        }
        return kinetic.scale(0.5 * self.m * self.l * self.l).add(height.scale(self.m * self.g * self.l));
    }
};

const inertia_chunks = 64;
// m, m dx, m dy, m dz, m dx^2, m dy^2, m dz^2, m dx dy, m dx dz, m dy dz relative to the origin, then the smallest mass.
const Moments = [11]f64;

// Fixed chunks independent of the pool size, so the result is bitwise identical for every thread count.
const MomentChunks = struct {
    points: View,
    masses: View,
    origin: [3]f64,
    partial: *[inertia_chunks]Moments,

    fn run(job: MomentChunks, t: usize, workers: usize) void {
        const n = job.points.shape[0];
        const p = job.points;
        for (inertia_chunks * t / workers..inertia_chunks * (t + 1) / workers) |ch| {
            var acc: [10]V = @splat(@splat(0));
            var low: V = @splat(std.math.inf(f64));
            var i = n * ch / inertia_chunks;
            const end = n * (ch + 1) / inertia_chunks;
            while (i < end) {
                const lanes = @min(W, end - i);
                var xs: [3][W]f64 = @splat(@splat(0));
                var ma: [W]f64 = @splat(0);
                var mlow: [W]f64 = @splat(std.math.inf(f64));
                for (0..lanes) |l| {
                    for (0..3) |c| xs[c][l] = p.data[p.offset + (i + l) * p.strides[0] + c * p.strides[1]] - job.origin[c];
                    ma[l] = job.masses.data[job.masses.offset + (i + l) * job.masses.strides[0]];
                    mlow[l] = ma[l];
                }
                low = @min(low, @as(V, mlow));
                const m: V = ma;
                const x: V = xs[0];
                const y: V = xs[1];
                const z: V = xs[2];
                const mx = m * x;
                const my = m * y;
                const mz = m * z;
                acc[0] += m;
                acc[1] += mx;
                acc[2] += my;
                acc[3] += mz;
                acc[4] += mx * x;
                acc[5] += my * y;
                acc[6] += mz * z;
                acc[7] += mx * y;
                acc[8] += mx * z;
                acc[9] += my * z;
                i += lanes;
            }
            for (job.partial[ch][0..10], acc) |*s, a| s.* = @reduce(.Add, a);
            job.partial[ch][10] = @reduce(.Min, low);
        }
    }
};

fn checkInertia(points: View, masses: View, out: View) error{ShapeMismatch}!void {
    if (points.rank != 2 or points.shape[1] != 3 or masses.rank != 1 or masses.shape[0] != points.shape[0]) return error.ShapeMismatch;
    try checkSquare(3, out);
    assert(out.isWritable() and !View.overlaps(out, points) and !View.overlaps(out, masses));
}

// S = sum m (x - c)(x - c)^T, given as xx, yy, zz, xy, xz, yz; writes I = tr(S) 1 - S.
fn writeInertia(s: [6]f64, out: View) void {
    const vals = [9]f64{ s[1] + s[2], -s[3], -s[4], -s[3], s[0] + s[2], -s[5], -s[4], -s[5], s[0] + s[1] };
    for (0..3) |i| {
        for (0..3) |j| out.data[out.offset + i * out.strides[0] + j * out.strides[1]] = vals[i * 3 + j];
    }
}

// One pass of moments about the first point, then the parallel-axis shift to the center of mass: the shift
// keeps the cancellation at the size of the cloud rather than its distance from the origin (docs/benchmarks.md, I2).
pub fn inertia(pool: *Pool, points: View, masses: View, out: View) error{ ShapeMismatch, NonPositiveMass }!void {
    try checkInertia(points, masses, out);
    const n = points.shape[0];
    var origin = [3]f64{ 0, 0, 0 };
    if (n > 0) {
        for (&origin, 0..) |*o, k| o.* = points.data[points.offset + k * points.strides[1]];
    }
    var partial: [inertia_chunks]Moments = undefined;
    const workers = @max(1, @min(pool.size(), inertia_chunks, n / 4096));
    pool.run(workers, MomentChunks{ .points = points, .masses = masses, .origin = origin, .partial = &partial }, MomentChunks.run);
    var sum: Moments = @splat(0);
    sum[10] = std.math.inf(f64);
    for (partial) |c| {
        for (sum[0..10], c[0..10]) |*s, x| s.* += x;
        sum[10] = @min(sum[10], c[10]);
    }
    const total = sum[0];
    if (!(sum[10] >= 0) or !(total > 0) or !std.math.isFinite(total)) return error.NonPositiveMass;
    const c = [3]f64{ sum[1] / total, sum[2] / total, sum[3] / total };
    writeInertia(.{
        sum[4] - total * c[0] * c[0],
        sum[5] - total * c[1] * c[1],
        sum[6] - total * c[2] * c[2],
        sum[7] - total * c[0] * c[1],
        sum[8] - total * c[0] * c[2],
        sum[9] - total * c[1] * c[2],
    }, out);
}

pub fn inertiaReference(points: View, masses: View, out: View) error{ ShapeMismatch, NonPositiveMass }!void {
    try checkInertia(points, masses, out);
    const n = points.shape[0];
    var total: f64 = 0;
    var c = [3]f64{ 0, 0, 0 };
    for (0..n) |i| {
        const m = masses.data[masses.offset + i * masses.strides[0]];
        if (!(m >= 0)) return error.NonPositiveMass;
        total += m;
        for (&c, 0..) |*ck, k| ck.* += m * points.data[points.offset + i * points.strides[0] + k * points.strides[1]];
    }
    if (!(total > 0) or !std.math.isFinite(total)) return error.NonPositiveMass;
    for (&c) |*ck| ck.* /= total;
    var s = [6]f64{ 0, 0, 0, 0, 0, 0 };
    for (0..n) |i| {
        const m = masses.data[masses.offset + i * masses.strides[0]];
        var d: [3]f64 = undefined;
        for (&d, c, 0..) |*dk, ck, k| dk.* = points.data[points.offset + i * points.strides[0] + k * points.strides[1]] - ck;
        s[0] += m * d[0] * d[0];
        s[1] += m * d[1] * d[1];
        s[2] += m * d[2] * d[2];
        s[3] += m * d[0] * d[1];
        s[4] += m * d[0] * d[2];
        s[5] += m * d[1] * d[2];
    }
    writeInertia(s, out);
}

const testing = std.testing;

const Sho = struct {
    m: f64,
    k: f64,

    pub fn lagrangian(self: Sho, comptime S: type, q: []const S, qd: []const S) S {
        return qd[0].mul(qd[0]).scale(0.5 * self.m).sub(q[0].mul(q[0]).scale(0.5 * self.k));
    }
};

const Pendulum = struct {
    m: f64,
    l: f64,
    g: f64,

    pub fn lagrangian(self: Pendulum, comptime S: type, q: []const S, qd: []const S) S {
        const kinetic = qd[0].mul(qd[0]).scale(0.5 * self.m * self.l * self.l);
        return kinetic.add(q[0].cos().scale(self.m * self.g * self.l));
    }
};

const DoublePendulum = struct {
    m1: f64,
    m2: f64,
    l1: f64,
    l2: f64,
    g: f64,

    pub fn lagrangian(self: DoublePendulum, comptime S: type, q: []const S, qd: []const S) S {
        const m12 = self.m1 + self.m2;
        const t1 = qd[0].mul(qd[0]).scale(0.5 * m12 * self.l1 * self.l1);
        const t2 = qd[1].mul(qd[1]).scale(0.5 * self.m2 * self.l2 * self.l2);
        const t12 = qd[0].mul(qd[1]).mul(q[0].sub(q[1]).cos()).scale(self.m2 * self.l1 * self.l2);
        const v1 = q[0].cos().scale(m12 * self.g * self.l1);
        const v2 = q[1].cos().scale(self.m2 * self.g * self.l2);
        return t1.add(t2).add(t12).add(v1).add(v2);
    }
};

const CartPendulum = struct {
    cart: f64,
    m: f64,
    l: f64,
    g: f64,

    pub fn lagrangian(self: CartPendulum, comptime S: type, q: []const S, qd: []const S) S {
        const tc = qd[0].mul(qd[0]).scale(0.5 * (self.cart + self.m));
        const tx = qd[0].mul(qd[1]).mul(q[1].cos()).scale(self.m * self.l);
        const tp = qd[1].mul(qd[1]).scale(0.5 * self.m * self.l * self.l);
        return tc.add(tx).add(tp).add(q[1].cos().scale(self.m * self.g * self.l));
    }
};

fn expectAccelerations(system: anytype, q: []const f64, qd: []const f64, out: []f64) !void {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    var fast: [16]f64 = undefined;
    try accelerationsReference(testing.allocator, system, q, qd, out);
    try accelerations(testing.allocator, pool, system, q, qd, fast[0..q.len]);
    for (out, fast[0..q.len]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-12 * @max(1, @abs(x)));
}

fn expectClose(expected: f64, actual: f64) !void {
    try testing.expectApproxEqAbs(expected, actual, 1e-12 * @max(1, @abs(expected)));
}

fn randomState(rng: std.Random, q: []f64, qd: []f64) void {
    for (q) |*x| x.* = (rng.float(f64) * 2 - 1) * std.math.pi;
    for (qd) |*x| x.* = (rng.float(f64) * 2 - 1) * 3;
}

test "SHO and pendulum match hand-derived equations of motion" {
    var prng = std.Random.DefaultPrng.init(30);
    const rng = prng.random();
    const sho = Sho{ .m = 1.7, .k = 3.2 };
    const pend = Pendulum{ .m = 0.8, .l = 1.3, .g = 9.81 };
    for (0..20) |_| {
        var q: [1]f64 = undefined;
        var qd: [1]f64 = undefined;
        randomState(rng, &q, &qd);
        var a_sho: [1]f64 = undefined;
        var a_pend: [1]f64 = undefined;

        try expectAccelerations(sho, &q, &qd, &a_sho);
        try expectAccelerations(pend, &q, &qd, &a_pend);
        const e_sho = try energy(testing.allocator, sho, &q, &qd);
        const e_pend = try energy(testing.allocator, pend, &q, &qd);

        try expectClose(-sho.k / sho.m * q[0], a_sho[0]);
        try expectClose(-pend.g / pend.l * @sin(q[0]), a_pend[0]);
        try expectClose(0.5 * sho.m * qd[0] * qd[0] + 0.5 * sho.k * q[0] * q[0], e_sho);
        try expectClose(0.5 * pend.m * pend.l * pend.l * qd[0] * qd[0] - pend.m * pend.g * pend.l * @cos(q[0]), e_pend);
    }
}

test "double pendulum matches the closed-form equations of motion" {
    var prng = std.Random.DefaultPrng.init(31);
    const rng = prng.random();
    const p = DoublePendulum{ .m1 = 1.2, .m2 = 0.7, .l1 = 1.1, .l2 = 0.9, .g = 9.81 };
    for (0..20) |_| {
        var q: [2]f64 = undefined;
        var qd: [2]f64 = undefined;
        randomState(rng, &q, &qd);
        var a: [2]f64 = undefined;

        try expectAccelerations(p, &q, &qd, &a);
        const e = try energy(testing.allocator, p, &q, &qd);

        const d = q[0] - q[1];
        const den = 2 * p.m1 + p.m2 - p.m2 * @cos(2 * d);
        const a1 = (-p.g * (2 * p.m1 + p.m2) * @sin(q[0]) - p.m2 * p.g * @sin(q[0] - 2 * q[1]) -
            2 * @sin(d) * p.m2 * (qd[1] * qd[1] * p.l2 + qd[0] * qd[0] * p.l1 * @cos(d))) / (p.l1 * den);
        const a2 = 2 * @sin(d) * (qd[0] * qd[0] * p.l1 * (p.m1 + p.m2) + p.g * (p.m1 + p.m2) * @cos(q[0]) +
            qd[1] * qd[1] * p.l2 * p.m2 * @cos(d)) / (p.l2 * den);
        const kinetic = 0.5 * (p.m1 + p.m2) * p.l1 * p.l1 * qd[0] * qd[0] + 0.5 * p.m2 * p.l2 * p.l2 * qd[1] * qd[1] +
            p.m2 * p.l1 * p.l2 * qd[0] * qd[1] * @cos(d);
        const potential = -(p.m1 + p.m2) * p.g * p.l1 * @cos(q[0]) - p.m2 * p.g * p.l2 * @cos(q[1]);
        try expectClose(a1, a[0]);
        try expectClose(a2, a[1]);
        try expectClose(kinetic + potential, e);
    }
}

test "cart-pendulum matches the hand-solved 2x2 system" {
    var prng = std.Random.DefaultPrng.init(32);
    const rng = prng.random();
    const p = CartPendulum{ .cart = 2.5, .m = 0.6, .l = 0.8, .g = 9.81 };
    for (0..20) |_| {
        var q: [2]f64 = undefined;
        var qd: [2]f64 = undefined;
        randomState(rng, &q, &qd);
        var a: [2]f64 = undefined;

        try expectAccelerations(p, &q, &qd, &a);
        const e = try energy(testing.allocator, p, &q, &qd);

        const s = @sin(q[1]);
        const c = @cos(q[1]);
        const w2 = qd[1] * qd[1];
        const den = p.cart + p.m * s * s;
        const xdd = (p.m * p.l * s * w2 + p.m * p.g * s * c) / den;
        const thdd = -(p.cart + p.m) * p.g * s / (p.l * den) - p.m * c * s * w2 / den;
        const kinetic = 0.5 * (p.cart + p.m) * qd[0] * qd[0] + p.m * p.l * c * qd[0] * qd[1] + 0.5 * p.m * p.l * p.l * w2;
        try expectClose(xdd, a[0]);
        try expectClose(thdd, a[1]);
        try expectClose(kinetic - p.m * p.g * p.l * c, e);
    }
}

test "RK4 converges at fourth order on the SHO" {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    const sho = Sho{ .m = 1, .k = 1 };
    var errs: [3]f64 = undefined;

    for ([_]usize{ 10, 20, 40 }, &errs) |steps, *err| {
        var q = [_]f64{1};
        var qd = [_]f64{0};
        const dt = 1.0 / @as(f64, @floatFromInt(steps));
        for (0..steps) |_| try rk4Step(testing.allocator, pool, sho, &q, &qd, dt);
        err.* = @abs(q[0] - @cos(1.0)) + @abs(qd[0] + @sin(1.0));
    }

    for (0..2) |i| {
        const order = std.math.log2(errs[i] / errs[i + 1]);
        try testing.expect(order > 3.9 and order < 4.1);
    }
}

test "RK4 ignores whatever the allocator's memory held" {
    const pool = try Pool.init(testing.allocator, testing.io, 1);
    defer pool.deinit(testing.allocator);
    const sho = Sho{ .m = 1, .k = 1 };
    var poisoned: [4096]u8 align(64) = undefined;
    @memset(&poisoned, 0xff);
    var fba = std.heap.FixedBufferAllocator.init(&poisoned);
    var q = [_]f64{1};
    var qd = [_]f64{0};
    var q_ref = [_]f64{1};
    var qd_ref = [_]f64{0};

    try rk4Step(fba.allocator(), pool, sho, &q, &qd, 0.1);
    try rk4Step(testing.allocator, pool, sho, &q_ref, &qd_ref, 0.1);

    try testing.expectEqual(q_ref[0], q[0]);
    try testing.expectEqual(qd_ref[0], qd[0]);
}

test "RK4 energy drift on the double pendulum stays bounded" {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    const p = DoublePendulum{ .m1 = 1, .m2 = 1, .l1 = 1, .l2 = 1, .g = 9.81 };
    var q = [_]f64{ 2, 2 };
    var qd = [_]f64{ 0, 0 };
    const e0 = try energy(testing.allocator, p, &q, &qd);
    var worst: f64 = 0;

    for (0..10_000) |_| {
        try rk4Step(testing.allocator, pool, p, &q, &qd, 1e-3);
        const e = try energy(testing.allocator, p, &q, &qd);
        worst = @max(worst, @abs(e - e0) / @abs(e0));
    }

    try testing.expect(worst < 1e-7);
}

test "mismatched lengths and singular mass matrices are rejected" {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    const sho = Sho{ .m = 1, .k = 1 };
    const massless = Sho{ .m = 0, .k = 1 };
    var q = [_]f64{ 1, 2 };
    var qd = [_]f64{1};
    var a = [_]f64{0};

    try testing.expectError(error.ShapeMismatch, accelerations(testing.allocator, pool, sho, &q, &qd, &a));
    try testing.expectError(error.ShapeMismatch, accelerationsReference(testing.allocator, sho, &q, &qd, &a));
    try testing.expectError(error.ShapeMismatch, energy(testing.allocator, sho, &q, &qd));
    try testing.expectError(error.ShapeMismatch, rk4Step(testing.allocator, pool, sho, &q, &qd, 0.1));
    try testing.expectError(error.NotPositiveDefinite, accelerations(testing.allocator, pool, massless, q[0..1], &qd, &a));
    try testing.expectError(error.Singular, accelerationsReference(testing.allocator, massless, q[0..1], &qd, &a));
}

fn allocatingMechanics(allocator: Allocator, pool: *Pool) !void {
    const p = DoublePendulum{ .m1 = 1, .m2 = 1, .l1 = 1, .l2 = 1, .g = 9.81 };
    var q = [_]f64{ 0.3, -0.2 };
    var qd = [_]f64{ 0.1, 0.4 };
    var a: [2]f64 = undefined;
    try accelerations(allocator, pool, p, &q, &qd, &a);
    try accelerationsReference(allocator, p, &q, &qd, &a);
    _ = try energy(allocator, p, &q, &qd);
    try rk4Step(allocator, pool, p, &q, &qd, 1e-2);
}

test "allocation failure in mechanics leaks nothing" {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, allocatingMechanics, .{pool});
}

const SpringChain = struct {
    m: f64,
    k: f64,

    pub fn lagrangian(self: SpringChain, comptime S: type, q: []const S, qd: []const S) S {
        var kinetic = S.constant(0);
        var potential = S.constant(0);
        var prev = S.constant(0);
        for (q, qd) |qi, qdi| {
            kinetic = kinetic.add(qdi.mul(qdi));
            const stretch = qi.sub(prev);
            potential = potential.add(stretch.mul(stretch));
            prev = qi;
        }
        potential = potential.add(prev.mul(prev));
        return kinetic.scale(0.5 * self.m).sub(potential.scale(0.5 * self.k));
    }
};

test "pendulum chains of one and two links match the pendulum and double pendulum" {
    var prng = std.Random.DefaultPrng.init(70);
    const rng = prng.random();
    const chain = PendulumChain{ .m = 0.9, .l = 1.2, .g = 9.81 };
    const pend = Pendulum{ .m = 0.9, .l = 1.2, .g = 9.81 };
    const double = DoublePendulum{ .m1 = 0.9, .m2 = 0.9, .l1 = 1.2, .l2 = 1.2, .g = 9.81 };
    for (0..10) |_| {
        var q: [2]f64 = undefined;
        var qd: [2]f64 = undefined;
        randomState(rng, &q, &qd);
        var expected: [2]f64 = undefined;
        var expected1: [1]f64 = undefined;
        var a: [2]f64 = undefined;
        var a1: [1]f64 = undefined;
        try accelerationsReference(testing.allocator, double, &q, &qd, &expected);
        try accelerationsReference(testing.allocator, pend, q[0..1], qd[0..1], &expected1);

        try expectAccelerations(chain, &q, &qd, &a);
        try expectAccelerations(chain, q[0..1], qd[0..1], &a1);

        for (expected, a) |x, y| try expectClose(x, y);
        try expectClose(expected1[0], a1[0]);
        try expectClose(try energy(testing.allocator, double, &q, &qd), try energy(testing.allocator, chain, &q, &qd));
    }
}

test "accelerations matches the reference on a long chain for every pool size" {
    var prng = std.Random.DefaultPrng.init(71);
    const chain = PendulumChain{ .m = 1.1, .l = 0.7, .g = 9.81 };
    const n = 9;
    var q: [n]f64 = undefined;
    var qd: [n]f64 = undefined;
    randomState(prng.random(), &q, &qd);
    var expected: [n]f64 = undefined;
    try accelerationsReference(testing.allocator, chain, &q, &qd, &expected);
    var scale: f64 = 0;
    for (expected) |x| scale = @max(scale, @abs(x));

    for ([_]usize{ 1, 3, 16 }) |size| {
        const pool = try Pool.init(testing.allocator, testing.io, size);
        defer pool.deinit(testing.allocator);
        var a: [n]f64 = undefined;
        try accelerations(testing.allocator, pool, chain, &q, &qd, &a);

        for (expected, a) |x, y| try testing.expectApproxEqAbs(x, y, 1e-9 * scale);
    }
}

test "linearize recovers the closed-form chain matrices" {
    const n = 6;
    const springs = SpringChain{ .m = 1.5, .k = 2.25 };
    const chain = PendulumChain{ .m = 1.5, .l = 0.5, .g = 9.75 };
    var mass = try Tensor.init(testing.allocator, &.{ n, n });
    defer mass.deinit(testing.allocator);
    var stiff = try Tensor.init(testing.allocator, &.{ n, n });
    defer stiff.deinit(testing.allocator);
    var pmass = try Tensor.init(testing.allocator, &.{ n, n });
    defer pmass.deinit(testing.allocator);
    var pstiff = try Tensor.init(testing.allocator, &.{ n, n });
    defer pstiff.deinit(testing.allocator);
    const q0: [n]f64 = @splat(0);

    try linearize(testing.allocator, springs, &q0, mass.view(), stiff.view());
    try linearize(testing.allocator, chain, &q0, pmass.view(), try pstiff.view().transpose());

    for (0..n) |i| {
        for (0..n) |j| {
            const diag: f64 = if (i == j) 1 else 0;
            const near: f64 = if (i == j + 1 or j == i + 1) 1 else 0;
            try expectClose(springs.m * diag, mass.data[i * n + j]);
            try expectClose(springs.k * (2 * diag - near), stiff.data[i * n + j]);
            try expectClose(chain.m * chain.l * chain.l * @as(f64, @floatFromInt(n - @max(i, j))), pmass.data[i * n + j]);
            try expectClose(chain.m * chain.g * chain.l * @as(f64, @floatFromInt(n - i)) * diag, pstiff.data[i * n + j]);
        }
    }
}

test "normal modes of a spring chain match the analytic frequencies and shapes" {
    const n = 50;
    const m = 1.3;
    const k = 2.1;
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    var ws = try linalg.Gemm.Workspace.init(testing.allocator, 2);
    defer ws.deinit(testing.allocator);
    var mass = try Tensor.init(testing.allocator, &.{ n, n });
    defer mass.deinit(testing.allocator);
    var stiff = try Tensor.init(testing.allocator, &.{ n, n });
    defer stiff.deinit(testing.allocator);
    var omega = try Tensor.init(testing.allocator, &.{n});
    defer omega.deinit(testing.allocator);
    var modes = try Tensor.init(testing.allocator, &.{ n, n });
    defer modes.deinit(testing.allocator);
    const q0: [n]f64 = @splat(0);
    try linearize(testing.allocator, SpringChain{ .m = m, .k = k }, &q0, mass.view(), stiff.view());

    try normalModes(testing.allocator, pool, &ws, mass.view(), stiff.view(), omega.view(), modes.view());

    const top = 2 * @sqrt(k / m);
    for (0..n) |c| {
        const theta = @as(f64, @floatFromInt(c + 1)) * std.math.pi / (n + 1);
        try testing.expectApproxEqAbs(top * @sin(theta / 2), omega.data[c], 8 * n * std.math.floatEps(f64) * top);
        var dot: f64 = 0;
        for (0..n) |j| dot += modes.data[j * n + c] * @sin(@as(f64, @floatFromInt(j + 1)) * theta);
        try testing.expectApproxEqAbs(1, @abs(dot) * @sqrt(m * 2 / @as(f64, n + 1)), 1e-10);
    }
}

test "pendulum chain modes and stability" {
    const pool = try Pool.init(testing.allocator, testing.io, 1);
    defer pool.deinit(testing.allocator);
    var ws = try linalg.Gemm.Workspace.init(testing.allocator, 1);
    defer ws.deinit(testing.allocator);
    var mass = try Tensor.init(testing.allocator, &.{ 2, 2 });
    defer mass.deinit(testing.allocator);
    var stiff = try Tensor.init(testing.allocator, &.{ 2, 2 });
    defer stiff.deinit(testing.allocator);
    var omega = try Tensor.init(testing.allocator, &.{2});
    defer omega.deinit(testing.allocator);
    var modes = try Tensor.init(testing.allocator, &.{ 2, 2 });
    defer modes.deinit(testing.allocator);
    var m1 = try Tensor.init(testing.allocator, &.{ 1, 1 });
    defer m1.deinit(testing.allocator);
    var k1 = try Tensor.init(testing.allocator, &.{ 1, 1 });
    defer k1.deinit(testing.allocator);
    var w1 = try Tensor.init(testing.allocator, &.{1});
    defer w1.deinit(testing.allocator);
    var v1 = try Tensor.init(testing.allocator, &.{ 1, 1 });
    defer v1.deinit(testing.allocator);
    const g = 9.81;
    const l = 0.8;
    try linearize(testing.allocator, PendulumChain{ .m = 1.4, .l = l, .g = g }, &.{ 0, 0 }, mass.view(), stiff.view());
    try linearize(testing.allocator, Pendulum{ .m = 1, .l = 1, .g = -g }, &.{0}, m1.view(), k1.view());

    try normalModes(testing.allocator, pool, &ws, mass.view(), stiff.view(), omega.view(), modes.view());
    const inverted = normalModes(testing.allocator, pool, &ws, m1.view(), k1.view(), w1.view(), v1.view());

    try expectClose(@sqrt(g / l * (2 - std.math.sqrt2)), omega.data[0]);
    try expectClose(@sqrt(g / l * (2 + std.math.sqrt2)), omega.data[1]);
    try testing.expectError(error.Unstable, inverted);
}

test "RK4 energy drift on an eight-link chain stays bounded" {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    const chain = PendulumChain{ .m = 1, .l = 0.5, .g = 9.81 };
    var q: [8]f64 = @splat(0.4);
    var qd: [8]f64 = @splat(0);
    const e0 = try energy(testing.allocator, chain, &q, &qd);
    var worst: f64 = 0;

    for (0..500) |_| {
        try rk4Step(testing.allocator, pool, chain, &q, &qd, 1e-3);
        worst = @max(worst, @abs(try energy(testing.allocator, chain, &q, &qd) - e0) / @abs(e0));
    }

    try testing.expect(worst < 1e-7);
}

fn expectInertia(expected: [9]f64, out: View, tol: f64) !void {
    var scale: f64 = 0;
    for (expected) |x| scale = @max(scale, @abs(x));
    for (0..3) |i| {
        for (0..3) |j| try testing.expectApproxEqAbs(expected[i * 3 + j], out.data[out.offset + i * out.strides[0] + j * out.strides[1]], tol * scale);
    }
}

test "inertia of a hand-computed cloud and a midpoint-lattice cube" {
    const pool = try Pool.init(testing.allocator, testing.io, 3);
    defer pool.deinit(testing.allocator);
    var pts = [_]f64{ 1, 0, 0, -1, 0, 0, 0, 2, 0, 0, -2, 0 };
    var ms = [_]f64{ 1, 1, 0.5, 0.5 };
    const g = 20;
    const side = 1.5;
    const mass = 3.0;
    var cube = try Tensor.init(testing.allocator, &.{ g * g * g, 3 });
    defer cube.deinit(testing.allocator);
    var cm = try Tensor.full(testing.allocator, &.{g * g * g}, mass / @as(f64, g * g * g));
    defer cm.deinit(testing.allocator);
    for (0..g) |i| {
        for (0..g) |j| {
            for (0..g) |k| {
                const row = (i * g + j) * g + k;
                for ([_]usize{ i, j, k }, 0..) |idx, c| cube.data[row * 3 + c] = 4 + ((@as(f64, @floatFromInt(idx)) + 0.5) / g - 0.5) * side;
            }
        }
    }
    var out: [9]f64 = undefined;
    const ov = try View.fromSlice(&out, &.{ 3, 3 });
    const lattice: f64 = mass * side * side * (1 - 1.0 / @as(f64, g * g)) / 6;

    try inertia(pool, try View.fromSlice(&pts, &.{ 4, 3 }), try View.fromSlice(&ms, &.{4}), ov);
    try expectInertia(.{ 4, 0, 0, 0, 2, 0, 0, 0, 6 }, ov, 1e-15);
    try inertia(pool, cube.view(), cm.view(), ov);
    try expectInertia(.{ lattice, 0, 0, 0, lattice, 0, 0, 0, lattice }, ov, 1e-12);
    try inertiaReference(cube.view(), cm.view(), ov);
    try expectInertia(.{ lattice, 0, 0, 0, lattice, 0, 0, 0, lattice }, ov, 1e-12);
}

test "Monte Carlo sphere and cylinder clouds approach the analytic inertia" {
    var prng = std.Random.DefaultPrng.init(72);
    const rng = prng.random();
    const pool = try Pool.init(testing.allocator, testing.io, 3);
    defer pool.deinit(testing.allocator);
    const n = 100_000;
    const r = 0.7;
    const h = 2.0;
    const mass = 5.0;
    var sphere = try Tensor.init(testing.allocator, &.{ n, 3 });
    defer sphere.deinit(testing.allocator);
    var cyl = try Tensor.init(testing.allocator, &.{ n, 3 });
    defer cyl.deinit(testing.allocator);
    var ms = try Tensor.full(testing.allocator, &.{n}, mass / @as(f64, n));
    defer ms.deinit(testing.allocator);
    for (0..n) |i| {
        while (true) {
            const p = [3]f64{ rng.float(f64) * 2 - 1, rng.float(f64) * 2 - 1, rng.float(f64) * 2 - 1 };
            if (p[0] * p[0] + p[1] * p[1] + p[2] * p[2] > 1) continue;
            for (0..3) |c| sphere.data[i * 3 + c] = r * p[c];
            break;
        }
        while (true) {
            const x = rng.float(f64) * 2 - 1;
            const y = rng.float(f64) * 2 - 1;
            if (x * x + y * y > 1) continue;
            cyl.data[i * 3 + 0] = r * x;
            cyl.data[i * 3 + 1] = r * y;
            cyl.data[i * 3 + 2] = h * (rng.float(f64) - 0.5);
            break;
        }
    }
    var out: [9]f64 = undefined;
    const ov = try View.fromSlice(&out, &.{ 3, 3 });
    const is = 0.4 * mass * r * r;
    const ia: f64 = mass * (3 * r * r + h * h) / 12.0;
    const iz = 0.5 * mass * r * r;

    try inertia(pool, sphere.view(), ms.view(), ov);
    const sphere_out = out;
    try inertia(pool, cyl.view(), ms.view(), ov);

    const axes = [3]f64{ ia, ia, iz };
    for (0..3) |i| {
        try testing.expectApproxEqRel(is, sphere_out[i * 4], 0.02);
        try testing.expectApproxEqRel(axes[i], out[i * 4], 0.02);
    }
    for ([_]usize{ 1, 2, 3, 5, 6, 7 }) |off| {
        try testing.expect(@abs(sphere_out[off]) < 0.02 * is);
        try testing.expect(@abs(out[off]) < 0.02 * iz);
    }
}

test "inertia rotates covariantly, ignores translation and is bitwise identical across pool sizes" {
    var prng = std.Random.DefaultPrng.init(73);
    const rng = prng.random();
    const n = 30_011;
    var pts = try Tensor.init(testing.allocator, &.{ n, 3 });
    defer pts.deinit(testing.allocator);
    var moved = try Tensor.init(testing.allocator, &.{ 3, n });
    defer moved.deinit(testing.allocator);
    var ms = try Tensor.init(testing.allocator, &.{n});
    defer ms.deinit(testing.allocator);
    for (pts.data) |*x| x.* = rng.float(f64) * 2 - 1;
    for (ms.data) |*x| x.* = rng.float(f64) + 0.1;
    const ca = @cos(0.7);
    const sa = @sin(0.7);
    const cb = @cos(-1.1);
    const sb = @sin(-1.1);
    const rot = [9]f64{ ca * cb, -sa, ca * sb, sa * cb, ca, sa * sb, -sb, 0, cb };
    const shift = [3]f64{ 3, -2, 5 };
    for (0..n) |i| {
        for (0..3) |r| {
            var s = shift[r];
            for (0..3) |c| s += rot[r * 3 + c] * pts.data[i * 3 + c];
            moved.data[r * n + i] = s;
        }
    }
    var base: [9]f64 = undefined;
    var turned: [9]f64 = undefined;
    var reference: [9]f64 = undefined;
    var bits: [9]f64 = undefined;
    try inertiaReference(pts.view(), ms.view(), try View.fromSlice(&reference, &.{ 3, 3 }));
    var expected: [9]f64 = undefined;
    for (0..3) |i| {
        for (0..3) |j| {
            var s: f64 = 0;
            for (0..3) |a| {
                for (0..3) |b| s += rot[i * 3 + a] * reference[a * 3 + b] * rot[j * 3 + b];
            }
            expected[i * 3 + j] = s;
        }
    }

    for ([_]usize{ 1, 3, 8 }, 0..) |size, run| {
        const pool = try Pool.init(testing.allocator, testing.io, size);
        defer pool.deinit(testing.allocator);
        try inertia(pool, try moved.view().transpose(), ms.view(), try View.fromSlice(&turned, &.{ 3, 3 }));
        try inertia(pool, pts.view(), ms.view(), try View.fromSlice(&base, &.{ 3, 3 }));

        try expectInertia(reference, try View.fromSlice(&base, &.{ 3, 3 }), 1e-12);
        try expectInertia(expected, try View.fromSlice(&turned, &.{ 3, 3 }), 1e-12);
        if (run == 0) bits = base;
        try testing.expectEqualSlices(f64, &bits, &base);
    }
}

test "inertia rejects bad shapes and masses" {
    const pool = try Pool.init(testing.allocator, testing.io, 1);
    defer pool.deinit(testing.allocator);
    var pts = [_]f64{ 1, 2, 3, 4, 5, 6 };
    var neg = [_]f64{ 1, -0.5 };
    var zero = [_]f64{ 0, 0 };
    var three = [_]f64{ 1, 1, 1 };
    var out: [9]f64 = undefined;
    const ov = try View.fromSlice(&out, &.{ 3, 3 });
    const p = try View.fromSlice(&pts, &.{ 2, 3 });

    try testing.expectError(error.ShapeMismatch, inertia(pool, try View.fromSlice(&pts, &.{ 3, 2 }), try View.fromSlice(&three, &.{3}), ov));
    try testing.expectError(error.ShapeMismatch, inertia(pool, p, try View.fromSlice(&three, &.{3}), ov));
    try testing.expectError(error.ShapeMismatch, inertia(pool, p, try View.fromSlice(&zero, &.{2}), try View.fromSlice(out[0..4], &.{ 2, 2 })));
    try testing.expectError(error.NonPositiveMass, inertia(pool, p, try View.fromSlice(&neg, &.{2}), ov));
    try testing.expectError(error.NonPositiveMass, inertia(pool, p, try View.fromSlice(&zero, &.{2}), ov));
    try testing.expectError(error.NonPositiveMass, inertiaReference(p, try View.fromSlice(&neg, &.{2}), ov));
    try testing.expectError(error.ShapeMismatch, inertiaReference(p, try View.fromSlice(&three, &.{3}), ov));
}

fn allocatingApps(allocator: Allocator, pool: *Pool, ws: *const linalg.Gemm.Workspace) !void {
    const chain = PendulumChain{ .m = 1, .l = 1, .g = 9.81 };
    var mass = try Tensor.init(allocator, &.{ 3, 3 });
    defer mass.deinit(allocator);
    var stiff = try Tensor.init(allocator, &.{ 3, 3 });
    defer stiff.deinit(allocator);
    var omega = try Tensor.init(allocator, &.{3});
    defer omega.deinit(allocator);
    var modes = try Tensor.init(allocator, &.{ 3, 3 });
    defer modes.deinit(allocator);
    var q = [_]f64{ 0.1, 0.2, 0.3 };
    var qd = [_]f64{ 0.3, 0.2, 0.1 };
    var a: [3]f64 = undefined;
    try linearize(allocator, chain, &.{ 0, 0, 0 }, mass.view(), stiff.view());
    try normalModes(allocator, pool, ws, mass.view(), stiff.view(), omega.view(), modes.view());
    try accelerations(allocator, pool, chain, &q, &qd, &a);
}

test "allocation failure in linearize, normal modes and accelerations leaks nothing" {
    const pool = try Pool.init(testing.allocator, testing.io, 2);
    defer pool.deinit(testing.allocator);
    var ws = try linalg.Gemm.Workspace.init(testing.allocator, 2);
    defer ws.deinit(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, allocatingApps, .{ pool, &ws });
}

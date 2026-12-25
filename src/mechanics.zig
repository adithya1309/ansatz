const std = @import("std");
const Allocator = std.mem.Allocator;
const tensor = @import("tensor.zig");
const Tensor = tensor.Tensor;
const linalg = @import("linalg.zig");
const Dual = @import("dual.zig").Dual;

pub const Error = tensor.ShapeError || Allocator.Error || error{ ShapeMismatch, Singular };

pub fn accelerations(allocator: Allocator, system: anytype, q: []const f64, qd: []const f64, qdd: []f64) Error!void {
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

pub fn rk4Step(allocator: Allocator, system: anytype, q: []f64, qd: []f64, dt: f64) Error!void {
    const n = q.len;
    if (qd.len != n) return error.ShapeMismatch;
    const buf = try allocator.alloc(f64, 10 * n);
    defer allocator.free(buf);
    const kq = buf[0 .. 4 * n];
    const kv = buf[4 * n .. 8 * n];
    const tq = buf[8 * n .. 9 * n];
    const tv = buf[9 * n .. 10 * n];
    const frac = [_]f64{ 0, 0.5, 0.5, 1 };

    for (0..4) |s| {
        const prev = if (s == 0) 0 else (s - 1) * n;
        const h = frac[s] * dt;
        for (0..n) |i| {
            tq[i] = q[i] + h * kq[prev + i];
            tv[i] = qd[i] + h * kv[prev + i];
        }
        @memcpy(kq[s * n ..][0..n], tv);
        try accelerations(allocator, system, tq, tv, kv[s * n ..][0..n]);
    }
    for (0..n) |i| {
        q[i] += dt / 6 * (kq[i] + 2 * kq[n + i] + 2 * kq[2 * n + i] + kq[3 * n + i]);
        qd[i] += dt / 6 * (kv[i] + 2 * kv[n + i] + 2 * kv[2 * n + i] + kv[3 * n + i]);
    }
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

        try accelerations(testing.allocator, sho, &q, &qd, &a_sho);
        try accelerations(testing.allocator, pend, &q, &qd, &a_pend);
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

        try accelerations(testing.allocator, p, &q, &qd, &a);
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

        try accelerations(testing.allocator, p, &q, &qd, &a);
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
    const sho = Sho{ .m = 1, .k = 1 };
    var errs: [3]f64 = undefined;

    for ([_]usize{ 10, 20, 40 }, &errs) |steps, *err| {
        var q = [_]f64{1};
        var qd = [_]f64{0};
        const dt = 1.0 / @as(f64, @floatFromInt(steps));
        for (0..steps) |_| try rk4Step(testing.allocator, sho, &q, &qd, dt);
        err.* = @abs(q[0] - @cos(1.0)) + @abs(qd[0] + @sin(1.0));
    }

    for (0..2) |i| {
        const order = std.math.log2(errs[i] / errs[i + 1]);
        try testing.expect(order > 3.9 and order < 4.1);
    }
}

test "RK4 energy drift on the double pendulum stays bounded" {
    const p = DoublePendulum{ .m1 = 1, .m2 = 1, .l1 = 1, .l2 = 1, .g = 9.81 };
    var q = [_]f64{ 2, 2 };
    var qd = [_]f64{ 0, 0 };
    const e0 = try energy(testing.allocator, p, &q, &qd);
    var worst: f64 = 0;

    for (0..10_000) |_| {
        try rk4Step(testing.allocator, p, &q, &qd, 1e-3);
        const e = try energy(testing.allocator, p, &q, &qd);
        worst = @max(worst, @abs(e - e0) / @abs(e0));
    }

    try testing.expect(worst < 1e-7);
}

test "mismatched lengths and singular mass matrices are rejected" {
    const sho = Sho{ .m = 1, .k = 1 };
    const massless = Sho{ .m = 0, .k = 1 };
    var q = [_]f64{ 1, 2 };
    var qd = [_]f64{1};
    var a = [_]f64{0};

    try testing.expectError(error.ShapeMismatch, accelerations(testing.allocator, sho, &q, &qd, &a));
    try testing.expectError(error.ShapeMismatch, energy(testing.allocator, sho, &q, &qd));
    try testing.expectError(error.ShapeMismatch, rk4Step(testing.allocator, sho, &q, &qd, 0.1));
    try testing.expectError(error.Singular, accelerations(testing.allocator, massless, q[0..1], &qd, &a));
}

fn allocatingMechanics(allocator: Allocator) !void {
    const p = DoublePendulum{ .m1 = 1, .m2 = 1, .l1 = 1, .l2 = 1, .g = 9.81 };
    var q = [_]f64{ 0.3, -0.2 };
    var qd = [_]f64{ 0.1, 0.4 };
    var a: [2]f64 = undefined;
    try accelerations(allocator, p, &q, &qd, &a);
    _ = try energy(allocator, p, &q, &qd);
    try rk4Step(allocator, p, &q, &qd, 1e-2);
}

test "allocation failure in mechanics leaks nothing" {
    try testing.checkAllAllocationFailures(testing.allocator, allocatingMechanics, .{});
}

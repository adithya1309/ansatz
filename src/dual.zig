const std = @import("std");
const Allocator = std.mem.Allocator;

pub fn Dual(comptime T: type) type {
    return struct {
        val: T,
        eps: T,

        const Self = @This();
        const base = T == f64;

        fn lift(c: f64) T {
            return if (base) c else T.constant(c);
        }
        fn tAdd(a: T, b: T) T {
            return if (base) a + b else a.add(b);
        }
        fn tSub(a: T, b: T) T {
            return if (base) a - b else a.sub(b);
        }
        fn tMul(a: T, b: T) T {
            return if (base) a * b else a.mul(b);
        }
        fn tDiv(a: T, b: T) T {
            return if (base) a / b else a.div(b);
        }
        fn tNeg(a: T) T {
            return if (base) -a else a.neg();
        }
        fn tScale(a: T, c: f64) T {
            return if (base) a * c else a.scale(c);
        }
        fn tPow(a: T, p: f64) T {
            return if (base) std.math.pow(f64, a, p) else a.pow(p);
        }
        fn tExp(a: T) T {
            return if (base) @exp(a) else a.exp();
        }
        fn tLog(a: T) T {
            return if (base) @log(a) else a.log();
        }
        fn tSin(a: T) T {
            return if (base) @sin(a) else a.sin();
        }
        fn tCos(a: T) T {
            return if (base) @cos(a) else a.cos();
        }
        fn tSqrt(a: T) T {
            return if (base) @sqrt(a) else a.sqrt();
        }
        fn tIsZero(a: T) bool {
            return if (base) a == 0 else a.isZero();
        }

        fn isZero(a: Self) bool {
            return tIsZero(a.val) and tIsZero(a.eps);
        }

        pub fn constant(c: f64) Self {
            return .{ .val = lift(c), .eps = lift(0) };
        }

        pub fn add(a: Self, b: Self) Self {
            return .{ .val = tAdd(a.val, b.val), .eps = tAdd(a.eps, b.eps) };
        }

        pub fn sub(a: Self, b: Self) Self {
            return .{ .val = tSub(a.val, b.val), .eps = tSub(a.eps, b.eps) };
        }

        pub fn mul(a: Self, b: Self) Self {
            return .{ .val = tMul(a.val, b.val), .eps = tAdd(tMul(a.eps, b.val), tMul(a.val, b.eps)) };
        }

        pub fn div(a: Self, b: Self) Self {
            const num = tSub(tMul(a.eps, b.val), tMul(a.val, b.eps));
            return .{ .val = tDiv(a.val, b.val), .eps = tDiv(num, tMul(b.val, b.val)) };
        }

        pub fn neg(a: Self) Self {
            return .{ .val = tNeg(a.val), .eps = tNeg(a.eps) };
        }

        pub fn scale(a: Self, c: f64) Self {
            return .{ .val = tScale(a.val, c), .eps = tScale(a.eps, c) };
        }

        pub fn pow(a: Self, p: f64) Self {
            return .{ .val = tPow(a.val, p), .eps = if (tIsZero(a.eps)) a.eps else tMul(a.eps, tScale(tPow(a.val, p - 1), p)) };
        }

        pub fn exp(a: Self) Self {
            const e = tExp(a.val);
            return .{ .val = e, .eps = tMul(a.eps, e) };
        }

        pub fn log(a: Self) Self {
            return .{ .val = tLog(a.val), .eps = if (tIsZero(a.eps)) a.eps else tDiv(a.eps, a.val) };
        }

        pub fn sin(a: Self) Self {
            return .{ .val = tSin(a.val), .eps = tMul(a.eps, tCos(a.val)) };
        }

        pub fn cos(a: Self) Self {
            return .{ .val = tCos(a.val), .eps = tNeg(tMul(a.eps, tSin(a.val))) };
        }

        pub fn sqrt(a: Self) Self {
            const s = tSqrt(a.val);
            return .{ .val = s, .eps = if (tIsZero(a.eps)) a.eps else tDiv(a.eps, tScale(s, 2)) };
        }
    };
}

pub fn gradient(allocator: Allocator, f: anytype, x: []const f64, out: []f64) (Allocator.Error || error{ShapeMismatch})!void {
    if (out.len != x.len) return error.ShapeMismatch;
    const D = Dual(f64);
    const xs = try allocator.alloc(D, x.len);
    defer allocator.free(xs);
    for (xs, x) |*d, v| d.* = .{ .val = v, .eps = 0 };
    for (out, 0..) |*g, i| {
        xs[i].eps = 1;
        g.* = f.eval(D, xs).eps;
        xs[i].eps = 0;
    }
}

pub fn jacobian(allocator: Allocator, f: anytype, x: []const f64, m: usize, out: []f64) (Allocator.Error || error{ShapeMismatch})!void {
    const n = x.len;
    const size = std.math.mul(usize, m, n) catch return error.ShapeMismatch;
    if (out.len != size) return error.ShapeMismatch;
    const len = std.math.add(usize, n, m) catch return error.ShapeMismatch;
    const D = Dual(f64);
    const buf = try allocator.alloc(D, len);
    defer allocator.free(buf);
    const xs = buf[0..n];
    const ys = buf[n..];
    for (xs, x) |*d, v| d.* = .{ .val = v, .eps = 0 };
    for (0..n) |j| {
        xs[j].eps = 1;
        f.eval(D, xs, ys);
        xs[j].eps = 0;
        for (ys, 0..) |y, i| out[i * n + j] = y.eps;
    }
}

pub fn hessian(allocator: Allocator, f: anytype, x: []const f64, out: []f64) (Allocator.Error || error{ShapeMismatch})!void {
    const n = x.len;
    const size = std.math.mul(usize, n, n) catch return error.ShapeMismatch;
    if (out.len != size) return error.ShapeMismatch;
    const D2 = Dual(Dual(f64));
    const xs = try allocator.alloc(D2, n);
    defer allocator.free(xs);
    for (xs, x) |*d, v| d.* = .{ .val = .{ .val = v, .eps = 0 }, .eps = .{ .val = 0, .eps = 0 } };
    for (0..n) |i| {
        xs[i].eps.val = 1;
        for (i..n) |j| {
            xs[j].val.eps = 1;
            const h = f.eval(D2, xs).eps.eps;
            xs[j].val.eps = 0;
            out[i * n + j] = h;
            out[j * n + i] = h;
        }
        xs[i].eps.val = 0;
    }
}

const testing = std.testing;

test "each primitive has the analytic value and derivative" {
    const D = Dual(f64);
    const b = D{ .val = 1.7, .eps = 0.5 };
    for ([_]f64{ 0.3, 1.1, 2.7 }) |x| {
        const a = D{ .val = x, .eps = 1 };

        const cases = [_]struct { D, f64, f64 }{
            .{ a.add(b), x + 1.7, 1.5 },
            .{ a.sub(b), x - 1.7, 0.5 },
            .{ a.mul(b), x * 1.7, 1.7 + x * 0.5 },
            .{ a.div(b), x / 1.7, (1.7 - x * 0.5) / (1.7 * 1.7) },
            .{ a.neg(), -x, -1 },
            .{ a.scale(3), 3 * x, 3 },
            .{ a.pow(2.5), std.math.pow(f64, x, 2.5), 2.5 * std.math.pow(f64, x, 1.5) },
            .{ a.exp(), @exp(x), @exp(x) },
            .{ a.log(), @log(x), 1 / x },
            .{ a.sin(), @sin(x), @cos(x) },
            .{ a.cos(), @cos(x), -@sin(x) },
            .{ a.sqrt(), @sqrt(x), 0.5 / @sqrt(x) },
        };

        for (cases) |c| {
            try testing.expectApproxEqRel(c[1], c[0].val, 1e-14);
            try testing.expectApproxEqRel(c[2], c[0].eps, 1e-14);
        }
    }
}

test "chain rule through a composite" {
    const D = Dual(f64);
    const x = 0.8;
    const a = D{ .val = x, .eps = 1 };

    const y = a.mul(a).sin().mul(a.exp());

    const expected = 2 * x * @cos(x * x) * @exp(x) + @sin(x * x) * @exp(x);
    try testing.expectApproxEqRel(@sin(x * x) * @exp(x), y.val, 1e-14);
    try testing.expectApproxEqRel(expected, y.eps, 1e-14);
}

test "nested duals give second derivatives" {
    const D2 = Dual(Dual(f64));
    const x = 1.3;
    const z = D2{ .val = .{ .val = x, .eps = 1 }, .eps = .{ .val = 1, .eps = 0 } };

    const cube = z.mul(z).mul(z);
    const cube_pow = z.pow(3);
    const s = z.sin();

    try testing.expectApproxEqRel(x * x * x, cube.val.val, 1e-14);
    try testing.expectApproxEqRel(3 * x * x, cube.val.eps, 1e-14);
    try testing.expectApproxEqRel(3 * x * x, cube.eps.val, 1e-14);
    try testing.expectApproxEqRel(6 * x, cube.eps.eps, 1e-14);
    try testing.expectApproxEqRel(6 * x, cube_pow.eps.eps, 1e-14);
    try testing.expectApproxEqRel(-@sin(x), s.eps.eps, 1e-14);
}

test "an untouched input at zero leaves sqrt, log and pow derivatives finite" {
    const Sum = struct {
        fn eval(_: @This(), comptime T: type, x: []const T) T {
            const y = x[1];
            return x[0].mul(x[0]).add(y.sqrt()).add(y.pow(0.5)).add(y.pow(0)).add(y.add(T.constant(1)).log()).add(y.mul(y).log().scale(0));
        }
    };
    const x = [_]f64{ 1.5, 0 };
    var grad: [2]f64 = undefined;
    var hess: [4]f64 = undefined;

    const D = Dual(f64);
    var seeded = [_]D{ .{ .val = 1.5, .eps = 1 }, .{ .val = 0, .eps = 0 } };
    const first = Sum.eval(.{}, D, &seeded).eps;
    try gradient(testing.allocator, Sum{}, &x, &grad);
    try hessian(testing.allocator, Sum{}, &x, &hess);

    try testing.expectEqual(3, first);
    try testing.expectEqual(3, grad[0]);
    try testing.expectEqual(2, hess[0]);
    try testing.expect(!std.math.isFinite(grad[1]));
}

const Rosenbrock = struct {
    pub fn eval(_: Rosenbrock, comptime S: type, x: []const S) S {
        const a = S.constant(1).sub(x[0]);
        const b = x[1].sub(x[0].mul(x[0]));
        return a.mul(a).add(b.mul(b).scale(100));
    }
};

test "gradient and hessian of Rosenbrock match analytic values" {
    const x = [_]f64{ -0.7, 1.9 };
    var g: [2]f64 = undefined;
    var h: [4]f64 = undefined;

    try gradient(testing.allocator, Rosenbrock{}, &x, &g);
    try hessian(testing.allocator, Rosenbrock{}, &x, &h);

    const r = x[1] - x[0] * x[0];
    try testing.expectApproxEqRel(-2 * (1 - x[0]) - 400 * x[0] * r, g[0], 1e-14);
    try testing.expectApproxEqRel(200 * r, g[1], 1e-14);
    try testing.expectApproxEqRel(2 - 400 * r + 800 * x[0] * x[0], h[0], 1e-14);
    try testing.expectApproxEqRel(-400 * x[0], h[1], 1e-14);
    try testing.expectApproxEqRel(-400 * x[0], h[2], 1e-14);
    try testing.expectApproxEqRel(200, h[3], 1e-14);
}

const Polar = struct {
    pub fn eval(_: Polar, comptime S: type, x: []const S, y: []S) void {
        y[0] = x[0].mul(x[1].cos());
        y[1] = x[0].mul(x[1].sin());
    }
};

test "jacobian of polar to cartesian matches analytic value" {
    const x = [_]f64{ 2.5, 0.6 };
    var j: [4]f64 = undefined;

    try jacobian(testing.allocator, Polar{}, &x, 2, &j);

    try testing.expectApproxEqRel(@cos(x[1]), j[0], 1e-14);
    try testing.expectApproxEqRel(-x[0] * @sin(x[1]), j[1], 1e-14);
    try testing.expectApproxEqRel(@sin(x[1]), j[2], 1e-14);
    try testing.expectApproxEqRel(x[0] * @cos(x[1]), j[3], 1e-14);
}

const Mixed = struct {
    pub fn eval(_: Mixed, comptime S: type, x: []const S) S {
        const top = x[0].mul(x[1]).exp().add(x[2].sqrt().mul(x[0].add(S.constant(2)).log()));
        return top.div(S.constant(1).add(x[1].mul(x[1])));
    }
};

test "gradient agrees with central finite differences" {
    const x = [_]f64{ 0.4, -0.9, 1.6 };
    var g: [3]f64 = undefined;

    try gradient(testing.allocator, Mixed{}, &x, &g);

    const D = Dual(f64);
    const h = 1e-5;
    for (0..3) |i| {
        var lo: [3]D = undefined;
        var hi: [3]D = undefined;
        for (0..3) |k| {
            const step: f64 = if (k == i) h else 0;
            lo[k] = .{ .val = x[k] - step, .eps = 0 };
            hi[k] = .{ .val = x[k] + step, .eps = 0 };
        }
        const fd = (Mixed.eval(.{}, D, &hi).val - Mixed.eval(.{}, D, &lo).val) / (2 * h);
        try testing.expectApproxEqAbs(fd, g[i], 1e-6);
    }
}

test "helpers reject mismatched output sizes" {
    const x = [_]f64{ 1, 2 };
    var small: [1]f64 = undefined;

    try testing.expectError(error.ShapeMismatch, gradient(testing.allocator, Rosenbrock{}, &x, &small));
    try testing.expectError(error.ShapeMismatch, hessian(testing.allocator, Rosenbrock{}, &x, &small));
    try testing.expectError(error.ShapeMismatch, jacobian(testing.allocator, Polar{}, &x, 2, &small));
}

fn allocatingHelpers(allocator: Allocator) !void {
    const x = [_]f64{ 0.5, 1.5 };
    var g: [2]f64 = undefined;
    var m: [4]f64 = undefined;
    try gradient(allocator, Rosenbrock{}, &x, &g);
    try jacobian(allocator, Polar{}, &x, 2, &m);
    try hessian(allocator, Rosenbrock{}, &x, &m);
}

test "allocation failure in AD helpers leaks nothing" {
    try testing.checkAllAllocationFailures(testing.allocator, allocatingHelpers, .{});
}

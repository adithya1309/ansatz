const std = @import("std");
const ansatz = @import("ansatz");
const mechanics = ansatz.mechanics;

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

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const pool = try ansatz.Pool.init(allocator, init.io, 1);
    defer pool.deinit(allocator);
    const system = DoublePendulum{ .m1 = 1, .m2 = 1, .l1 = 1, .l2 = 1, .g = 9.81 };
    const duration = 20.0;

    std.debug.print("double pendulum, theta1 = theta2 = 2 rad, at rest, T = {d} s, RK4\n", .{duration});
    std.debug.print("{s:>8} {s:>8} {s:>14}\n", .{ "dt", "steps", "max |dE/E0|" });
    for ([_]usize{ 2_000, 20_000, 200_000 }) |steps| {
        const dt = duration / @as(f64, @floatFromInt(steps));
        var q = [_]f64{ 2, 2 };
        var qd = [_]f64{ 0, 0 };
        const e0 = try mechanics.energy(allocator, system, &q, &qd);
        var worst: f64 = 0;
        for (0..steps) |_| {
            try mechanics.rk4Step(allocator, pool, system, &q, &qd, dt);
            const e = try mechanics.energy(allocator, system, &q, &qd);
            worst = @max(worst, @abs(e - e0) / @abs(e0));
        }
        std.debug.print("{e:>8.0} {d:>8} {e:>14.3}\n", .{ dt, steps, worst });
    }
}

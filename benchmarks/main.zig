const std = @import("std");
const builtin = @import("builtin");
const ansatz = @import("ansatz");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const View = ansatz.View;
const Tensor = ansatz.Tensor;
const gemm = ansatz.gemm;

const W = gemm.vector_len;
const V = @Vector(W, f64);

const Stats = struct { median: f64, q1: f64, q3: f64 };

fn nowNs(io: Io) f64 {
    return @floatFromInt(Io.Clock.awake.now(io).nanoseconds);
}

fn measure(io: Io, ctx: anytype) Stats {
    const min_sample_ns = 1e6;
    ctx.run();
    var t = nowNs(io);
    ctx.run();
    const single = nowNs(io) - t;
    const inner: usize = if (min_sample_ns > single) @intFromFloat(@ceil(min_sample_ns / @max(single, 1))) else 1;
    const count: usize = if (single * @as(f64, @floatFromInt(inner)) > 2.5e8) 7 else 21;
    var samples: [21]f64 = undefined;
    for (samples[0..count]) |*s| {
        t = nowNs(io);
        for (0..inner) |_| ctx.run();
        s.* = (nowNs(io) - t) / @as(f64, @floatFromInt(inner));
    }
    const sorted = samples[0..count];
    std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
    return .{ .median = sorted[count / 2], .q1 = sorted[count / 4], .q3 = sorted[(3 * count) / 4] };
}

const SYSTEM_POWER_STATUS = extern struct {
    ac_line_status: u8,
    battery_flag: u8,
    battery_life_percent: u8,
    system_status_flag: u8,
    battery_life_time: u32,
    battery_full_life_time: u32,
};
extern "kernel32" fn GetSystemPowerStatus(status: *SYSTEM_POWER_STATUS) callconv(.winapi) c_int;

fn acStatus() []const u8 {
    var s: SYSTEM_POWER_STATUS = undefined;
    if (GetSystemPowerStatus(&s) == 0) return "unknown";
    return switch (s.ac_line_status) {
        0 => "battery",
        1 => "AC",
        else => "unknown",
    };
}

fn commandOutput(arena: Allocator, io: Io, argv: []const []const u8) []const u8 {
    const r = std.process.run(arena, io, .{ .argv = argv }) catch return "unknown";
    return std.mem.trim(u8, r.stdout, " \r\n");
}

fn powerMode(arena: Allocator, io: Io) []const u8 {
    const out = commandOutput(arena, io, &.{ "reg", "query", "HKLM\\SYSTEM\\CurrentControlSet\\Control\\Power\\User\\PowerSchemes", "/v", "ActiveOverlayAcPowerScheme" });
    if (std.mem.indexOf(u8, out, "ded574b5-45a0-4f42-8737-46345c09c238") != null) return "best performance";
    if (std.mem.indexOf(u8, out, "961cc777-2547-4f9d-8174-7d86181b8a7a") != null) return "best power efficiency";
    if (std.mem.indexOf(u8, out, "00000000-0000-0000-0000-000000000000") != null) return "balanced";
    return "unknown";
}

fn createCsv(io: Io, arena: Allocator, suite: []const u8) !Io.File {
    try Io.Dir.cwd().createDirPath(io, "benchmarks/results");
    const path = try std.fmt.allocPrint(arena, "benchmarks/results/{s}-{s}.csv", .{ suite, builtin.cpu.model.name });
    std.debug.print("writing {s}\n", .{path});
    return Io.Dir.cwd().createFile(io, path, .{});
}

fn writeHeader(w: *Io.Writer, io: Io, arena: Allocator, peak: ?f64) !void {
    const secs: u64 = @intCast(@divTrunc(Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));
    const day = (std.time.epoch.EpochSeconds{ .secs = secs }).getEpochDay();
    const yd = day.calculateYearDay();
    const md = yd.calculateMonthDay();
    const cfg = gemm.default_config;
    try w.print("# date: {d}-{d:0>2}-{d:0>2}\n", .{ yd.year, md.month.numeric(), md.day_index + 1 });
    try w.print("# zig: {s}\n# optimize: {s}\n# cpu: {s}\n# vector_len: {d}\n# threads: 1\n", .{ builtin.zig_version_string, @tagName(builtin.mode), builtin.cpu.model.name, W });
    try w.print("# power_scheme: {s}\n", .{commandOutput(arena, io, &.{ "powercfg", "/getactivescheme" })});
    try w.print("# power_mode: {s}\n# power_source: {s}\n", .{ powerMode(arena, io), acStatus() });
    try w.print("# gemm_default: mr={d} nr={d} mc={d} kc={d} nc={d}\n", .{ cfg.mr, cfg.nr, cfg.mc, cfg.kc, cfg.nc });
    if (peak) |p| try w.print("# fma_peak_gflops: {d:.2}\n", .{p});
}

fn FmaChains(comptime chains: usize) type {
    return struct {
        iters: usize,
        pub fn run(self: @This()) void {
            var acc: [chains]V = undefined;
            inline for (0..chains) |i| acc[i] = @splat(@floatFromInt(i));
            var x: V = @splat(0.999999);
            var y: V = @splat(1e-6);
            std.mem.doNotOptimizeAway(&x);
            std.mem.doNotOptimizeAway(&y);
            for (0..self.iters) |_| {
                inline for (0..chains) |i| acc[i] = @mulAdd(V, acc[i], x, y);
            }
            var sum: V = @splat(0);
            inline for (0..chains) |i| sum += acc[i];
            std.mem.doNotOptimizeAway(sum);
        }
    };
}

const fma_iters = 1 << 20;

// Best over chain counts: 16 chains spill on AVX2 (16 vector registers), and 4 suffice for 512-bit FMA.
fn fmaPeak(io: Io) f64 {
    var best: f64 = 0;
    inline for (.{ 4, 8, 16 }) |chains| best = @max(best, fmaGflops(io, chains)[1]);
    return best;
}

fn fmaGflops(io: Io, comptime chains: usize) struct { Stats, f64 } {
    const s = measure(io, FmaChains(chains){ .iters = fma_iters });
    const flops: f64 = 2 * W * chains * fma_iters;
    return .{ s, flops / s.median };
}

const Copy = struct {
    src: []const f64,
    dst: []f64,
    pub fn run(self: Copy) void {
        @memcpy(self.dst, self.src);
        std.mem.doNotOptimizeAway(self.dst.ptr);
    }
};

const KernelFn = *const fn (View, View, View) error{ShapeMismatch}!void;

const FnCase = struct {
    f: KernelFn,
    a: View,
    b: View,
    c: View,
    pub fn run(self: FnCase) void {
        self.f(self.a, self.b, self.c) catch unreachable;
    }
};

fn PackedCase(comptime cfg: gemm.Config) type {
    return struct {
        ws: *const gemm.Packed(cfg).Workspace,
        a: View,
        b: View,
        c: View,
        pub fn run(self: @This()) void {
            gemm.Packed(cfg).matmul(self.ws, self.a, self.b, self.c) catch unreachable;
        }
    };
}

const Problem = struct {
    a: Tensor,
    b: Tensor,
    c: Tensor,
    m: usize,
    n: usize,
    k: usize,

    fn init(allocator: Allocator, rng: std.Random, m: usize, n: usize, k: usize) !Problem {
        var a = try Tensor.init(allocator, &.{ m, k });
        errdefer a.deinit(allocator);
        var b = try Tensor.init(allocator, &.{ k, n });
        errdefer b.deinit(allocator);
        const c = try Tensor.zeros(allocator, &.{ m, n });
        for (a.data) |*x| x.* = rng.float(f64) * 2 - 1;
        for (b.data) |*x| x.* = rng.float(f64) * 2 - 1;
        return .{ .a = a, .b = b, .c = c, .m = m, .n = n, .k = k };
    }

    fn deinit(self: *Problem, allocator: Allocator) void {
        self.a.deinit(allocator);
        self.b.deinit(allocator);
        self.c.deinit(allocator);
    }

    fn gflops(self: Problem, s: Stats) f64 {
        return 2 * @as(f64, @floatFromInt(self.m * self.n * self.k)) / s.median;
    }
};

fn timePacked(io: Io, allocator: Allocator, comptime cfg: gemm.Config, p: Problem, a: View) !Stats {
    var ws = try gemm.Packed(cfg).Workspace.init(allocator, 1);
    defer ws.deinit(allocator);
    return measure(io, PackedCase(cfg){ .ws = &ws, .a = a, .b = p.b.view(), .c = p.c.view() });
}

fn roofline(io: Io, arena: Allocator, allocator: Allocator) !void {
    const file = try createCsv(io, arena, "roofline");
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var fw = file.writer(io, &buf);
    const w = &fw.interface;
    try writeHeader(w, io, arena, null);
    try w.print("metric,param,median_ns,q1_ns,q3_ns,value,unit\n", .{});
    inline for (.{ 1, 4, 8, 16, 24 }) |chains| {
        const r = fmaGflops(io, chains);
        try w.print("fma_chains,{d},{d:.0},{d:.0},{d:.0},{d:.2},GFLOP/s\n", .{ chains, r[0].median, r[0].q1, r[0].q3, r[1] });
        std.debug.print("fma chains={d}: {d:.2} GFLOP/s\n", .{ chains, r[1] });
    }
    const len = (256 << 20) / @sizeOf(f64);
    const src = try allocator.alloc(f64, len);
    defer allocator.free(src);
    const dst = try allocator.alloc(f64, len);
    defer allocator.free(dst);
    @memset(src, 1);
    @memset(dst, 0);
    const s = measure(io, Copy{ .src = src, .dst = dst });
    const gbs = 2 * @as(f64, @floatFromInt(len * @sizeOf(f64))) / s.median;
    try w.print("copy_bandwidth,256MiB,{d:.0},{d:.0},{d:.0},{d:.2},GB/s\n", .{ s.median, s.q1, s.q3, gbs });
    std.debug.print("copy 256 MiB: {d:.2} GB/s (read+write)\n", .{gbs});
    try w.flush();
}

fn matmulSuite(io: Io, arena: Allocator, allocator: Allocator, rng: std.Random) !void {
    const peak = fmaPeak(io);
    const file = try createCsv(io, arena, "matmul");
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var fw = file.writer(io, &buf);
    const w = &fw.interface;
    try writeHeader(w, io, arena, peak);
    try w.print("kernel,m,n,k,median_ns,q1_ns,q3_ns,gflops,pct_peak\n", .{});
    const shapes = [_][3]usize{ .{ 64, 64, 64 }, .{ 128, 128, 128 }, .{ 256, 256, 256 }, .{ 512, 512, 512 }, .{ 1024, 1024, 1024 }, .{ 2048, 2048, 2048 }, .{ 4096, 256, 256 }, .{ 2048, 2048, 64 } };
    const fns = [_]struct { []const u8, KernelFn }{ .{ "naive", ansatz.ops.matmul }, .{ "ikj", gemm.matmulIkj }, .{ "blocked", gemm.matmulBlocked } };
    for (shapes) |s| {
        var p = try Problem.init(allocator, rng, s[0], s[1], s[2]);
        defer p.deinit(allocator);
        const big = s[0] * s[1] * s[2] > 1024 * 1024 * 1024;
        for (fns) |f| {
            if (big and !std.mem.eql(u8, f[0], "blocked")) continue;
            const st = measure(io, FnCase{ .f = f[1], .a = p.a.view(), .b = p.b.view(), .c = p.c.view() });
            try writeMatmulRow(w, f[0], p, st, peak);
        }
        const st = try timePacked(io, allocator, gemm.default_config, p, p.a.view());
        try writeMatmulRow(w, "packed", p, st, peak);
    }
    try w.flush();
}

fn writeMatmulRow(w: *Io.Writer, name: []const u8, p: Problem, s: Stats, peak: f64) !void {
    const g = p.gflops(s);
    try w.print("{s},{d},{d},{d},{d:.0},{d:.0},{d:.0},{d:.3},{d:.1}\n", .{ name, p.m, p.n, p.k, s.median, s.q1, s.q3, g, 100 * g / peak });
    std.debug.print("{s:>8} {d}x{d}x{d}: {d:.2} GFLOP/s ({d:.1}% of peak)\n", .{ name, p.m, p.n, p.k, g, 100 * g / peak });
}

fn cfgWith(mr: usize, nr: usize, mc_target: usize, kc: usize) gemm.Config {
    return .{ .mr = mr, .nr = nr, .mc = @max(mr, (mc_target / mr) * mr), .kc = kc, .nc = (4096 / nr) * nr };
}

const tile_candidates = blk: {
    const shapes: []const [2]usize = if (W >= 8) &.{ .{ 8, 24 }, .{ 12, 16 }, .{ 14, 16 } } else &.{ .{ 6, 8 }, .{ 4, 12 } };
    var list: [shapes.len * 9]gemm.Config = undefined;
    var i: usize = 0;
    for (shapes) |s| {
        for ([_]usize{ 128, 256, 384 }) |kc| {
            for ([_]usize{ 96, 192, 384 }) |mc| {
                list[i] = cfgWith(s[0], s[1], mc, kc);
                i += 1;
            }
        }
    }
    break :blk list;
};

fn tilesSuite(io: Io, arena: Allocator, allocator: Allocator, rng: std.Random) !void {
    const peak = fmaPeak(io);
    const file = try createCsv(io, arena, "tiles");
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var fw = file.writer(io, &buf);
    const w = &fw.interface;
    try writeHeader(w, io, arena, peak);
    try w.print("mr,nr,mc,kc,nc,n,median_ns,q1_ns,q3_ns,gflops,pct_peak\n", .{});
    var p = try Problem.init(allocator, rng, 1024, 1024, 1024);
    defer p.deinit(allocator);
    var best: f64 = 0;
    var best_name: [64]u8 = undefined;
    var best_len: usize = 0;
    inline for (tile_candidates) |cfg| {
        const s = try timePacked(io, allocator, cfg, p, p.a.view());
        const g = p.gflops(s);
        try w.print("{d},{d},{d},{d},{d},1024,{d:.0},{d:.0},{d:.0},{d:.3},{d:.1}\n", .{ cfg.mr, cfg.nr, cfg.mc, cfg.kc, cfg.nc, s.median, s.q1, s.q3, g, 100 * g / peak });
        std.debug.print("mr={d} nr={d} mc={d} kc={d}: {d:.2} GFLOP/s\n", .{ cfg.mr, cfg.nr, cfg.mc, cfg.kc, g });
        if (g > best) {
            best = g;
            best_len = (try std.fmt.bufPrint(&best_name, "mr={d} nr={d} mc={d} kc={d} nc={d}", .{ cfg.mr, cfg.nr, cfg.mc, cfg.kc, cfg.nc })).len;
        }
    }
    try w.print("# best: {s} ({d:.2} GFLOP/s)\n", .{ best_name[0..best_len], best });
    std.debug.print("best: {s}\n", .{best_name[0..best_len]});
    try w.flush();
}

const ops = ansatz.ops;

fn BinCase(comptime op: ops.BinaryOp, comptime reference: bool) type {
    return struct {
        a: View,
        b: View,
        c: View,
        pub fn run(s: @This()) void {
            const f = if (reference) ops.binaryReference else ops.binary;
            f(op, s.a, s.b, s.c) catch unreachable;
        }
    };
}

fn UnCase(comptime op: ops.UnaryOp, comptime reference: bool) type {
    return struct {
        a: View,
        c: View,
        pub fn run(s: @This()) void {
            const f = if (reference) ops.unaryReference else ops.unary;
            f(op, s.a, s.c) catch unreachable;
        }
    };
}

fn RedCase(comptime op: ops.ReduceOp, comptime reference: bool) type {
    return struct {
        a: View,
        pub fn run(s: @This()) void {
            const f = if (reference) ops.reduceReference else ops.reduce;
            std.mem.doNotOptimizeAway(f(op, s.a) catch unreachable);
        }
    };
}

fn CopyCase(comptime reference: bool) type {
    return struct {
        src: View,
        dst: View,
        pub fn run(s: @This()) void {
            (if (reference) s.src.copyToReference(s.dst) else s.src.copyTo(s.dst)) catch unreachable;
        }
    };
}

fn randomFill(t: Tensor, rng: std.Random, lo: f64, hi: f64) void {
    for (t.data) |*x| x.* = lo + rng.float(f64) * (hi - lo);
}

fn copyGbs(io: Io, allocator: Allocator, n: usize) !f64 {
    const src = try allocator.alloc(f64, n);
    defer allocator.free(src);
    const dst = try allocator.alloc(f64, n);
    defer allocator.free(dst);
    @memset(src, 1);
    @memset(dst, 0);
    return @as(f64, @floatFromInt(16 * n)) / measure(io, Copy{ .src = src, .dst = dst }).median;
}

fn writeElementwiseRow(w: *Io.Writer, kernel: []const u8, layout: []const u8, n: usize, s: Stats, bytes_per_elem: usize, copy: f64) !void {
    const gbs = @as(f64, @floatFromInt(bytes_per_elem * n)) / s.median;
    try w.print("{s},{s},{d},{d:.0},{d:.0},{d:.0},{d:.3},{d:.1}\n", .{ kernel, layout, n, s.median, s.q1, s.q3, gbs, 100 * gbs / copy });
    std.debug.print("{s:<14} {s:<11} n={d:<9} {d:>8.2} GB/s ({d:.0}% of copy)\n", .{ kernel, layout, n, gbs, 100 * gbs / copy });
}

fn elementwiseSuite(io: Io, arena: Allocator, allocator: Allocator, rng: std.Random) !void {
    const file = try createCsv(io, arena, "elementwise");
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var fw = file.writer(io, &buf);
    const w = &fw.interface;
    try writeHeader(w, io, arena, null);
    try w.print("# bytes moved per element: binary 24, unary 16, copyTo 16, reduction 8, broadcast binary 8 (output only); copy ceiling is memcpy at the same n, 16 bytes per element\n", .{});
    try w.print("kernel,layout,n,median_ns,q1_ns,q3_ns,gbs,pct_copy\n", .{});

    for ([_]usize{ 1_000, 100_000, 10_000_000 }) |n| {
        const copy = try copyGbs(io, allocator, n);
        var a = try Tensor.init(allocator, &.{n});
        defer a.deinit(allocator);
        var b = try Tensor.init(allocator, &.{n});
        defer b.deinit(allocator);
        var c = try Tensor.init(allocator, &.{n});
        defer c.deinit(allocator);
        randomFill(a, rng, 0.1, 2);
        randomFill(b, rng, 0.1, 2);
        const av = a.view();
        const bv = b.view();
        const cv = c.view();
        inline for (.{ false, true }) |ref| {
            const sfx = if (ref) "_reference" else "";
            try writeElementwiseRow(w, "add" ++ sfx, "contiguous", n, measure(io, BinCase(.add, ref){ .a = av, .b = bv, .c = cv }), 24, copy);
            try writeElementwiseRow(w, "mul" ++ sfx, "contiguous", n, measure(io, BinCase(.mul, ref){ .a = av, .b = bv, .c = cv }), 24, copy);
            try writeElementwiseRow(w, "sqrt" ++ sfx, "contiguous", n, measure(io, UnCase(.sqrt, ref){ .a = av, .c = cv }), 16, copy);
            try writeElementwiseRow(w, "exp" ++ sfx, "contiguous", n, measure(io, UnCase(.exp, ref){ .a = av, .c = cv }), 16, copy);
            try writeElementwiseRow(w, "sum" ++ sfx, "contiguous", n, measure(io, RedCase(.sum, ref){ .a = av }), 8, copy);
            try writeElementwiseRow(w, "max" ++ sfx, "contiguous", n, measure(io, RedCase(.max, ref){ .a = av }), 8, copy);
        }
    }

    for ([_]usize{ 316, 3162 }) |side| {
        const n = side * side;
        const copy = try copyGbs(io, allocator, n);
        var a = try Tensor.init(allocator, &.{ side, side });
        defer a.deinit(allocator);
        var b = try Tensor.init(allocator, &.{ side, side });
        defer b.deinit(allocator);
        var c = try Tensor.init(allocator, &.{ side, side });
        defer c.deinit(allocator);
        var col = try Tensor.init(allocator, &.{ side, 1 });
        defer col.deinit(allocator);
        var row = try Tensor.init(allocator, &.{side});
        defer row.deinit(allocator);
        randomFill(a, rng, -1, 1);
        randomFill(b, rng, -1, 1);
        randomFill(col, rng, -1, 1);
        randomFill(row, rng, -1, 1);
        const at = try a.view().transpose();
        inline for (.{ false, true }) |ref| {
            const name = if (ref) "add_reference" else "add";
            try writeElementwiseRow(w, name, "transposed", n, measure(io, BinCase(.add, ref){ .a = at, .b = b.view(), .c = c.view() }), 24, copy);
            try writeElementwiseRow(w, name, "broadcast", n, measure(io, BinCase(.add, ref){ .a = col.view(), .b = row.view(), .c = c.view() }), 8, copy);
            const copy_name = if (ref) "copyTo_reference" else "copyTo";
            try writeElementwiseRow(w, copy_name, "transposed", n, measure(io, CopyCase(ref){ .src = at, .dst = c.view() }), 16, copy);
            try writeElementwiseRow(w, copy_name, "colslice", n / 2, measure(io, CopyCase(ref){ .src = try a.view().slice(1, 0, side / 2, 1), .dst = try c.view().slice(1, 0, side / 2, 1) }), 16, copy);
        }
    }
    try w.flush();
}

const Contraction = struct { a: View, axes_a: []const usize, b: View, axes_b: []const usize };

const TdotCase = struct {
    allocator: Allocator,
    ws: *const ops.ContractWorkspace,
    k: Contraction,
    pub fn run(s: TdotCase) void {
        var t = ops.tensordot(s.allocator, s.ws, s.k.a, s.k.axes_a, s.k.b, s.k.axes_b) catch unreachable;
        t.deinit(s.allocator);
    }
};

fn writeContractRow(w: *Io.Writer, kernel: []const u8, shape: []const u8, s: Stats, flops: f64, peak: f64) !void {
    const g = flops / s.median;
    try w.print("{s},{s},{d:.0},{d:.0},{d:.0},{d:.3},{d:.1}\n", .{ kernel, shape, s.median, s.q1, s.q3, g, 100 * g / peak });
    std.debug.print("{s:<22} {s:<28} {d:>7.2} GFLOP/s ({d:.1}% of peak)\n", .{ kernel, shape, g, 100 * g / peak });
}

fn contractSuite(io: Io, arena: Allocator, allocator: Allocator, rng: std.Random) !void {
    const peak = fmaPeak(io);
    const file = try createCsv(io, arena, "contract");
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var fw = file.writer(io, &buf);
    const w = &fw.interface;
    try writeHeader(w, io, arena, peak);
    try w.print("kernel,shape,median_ns,q1_ns,q3_ns,gflops,pct_peak\n", .{});
    var ws = try ops.ContractWorkspace.init(allocator, 1);
    defer ws.deinit(allocator);

    for ([_]usize{ 64, 256, 512, 1024 }) |n| {
        var p = try Problem.init(allocator, rng, n, n, n);
        defer p.deinit(allocator);
        const shape = try std.fmt.allocPrint(arena, "{d}x{d}x{d}", .{ n, n, n });
        const k = Contraction{ .a = p.a.view(), .axes_a = &.{1}, .b = p.b.view(), .axes_b = &.{0} };
        try writeContractRow(w, "packed_matmul", shape, measure(io, PackedCase(gemm.default_config){ .ws = &ws, .a = p.a.view(), .b = p.b.view(), .c = p.c.view() }), 2 * @as(f64, @floatFromInt(n * n * n)), peak);
        try writeContractRow(w, "tensordot", shape, measure(io, TdotCase{ .allocator = allocator, .ws = &ws, .k = k }), 2 * @as(f64, @floatFromInt(n * n * n)), peak);
    }

    var a = try Tensor.init(allocator, &.{ 128, 64, 64 });
    defer a.deinit(allocator);
    var b = try Tensor.init(allocator, &.{ 64, 64, 128 });
    defer b.deinit(allocator);
    var a_swapped = try Tensor.init(allocator, &.{ 64, 128, 64 });
    defer a_swapped.deinit(allocator);
    randomFill(a, rng, -1, 1);
    randomFill(b, rng, -1, 1);
    randomFill(a_swapped, rng, -1, 1);
    const flops: f64 = 2 * 128 * 4096 * 128;
    const merged = Contraction{ .a = a.view(), .axes_a = &.{ 1, 2 }, .b = b.view(), .axes_b = &.{ 0, 1 } };
    const cloned = Contraction{ .a = try a_swapped.view().permute(&.{ 1, 0, 2 }), .axes_a = &.{ 1, 2 }, .b = b.view(), .axes_b = &.{ 0, 1 } };
    try writeContractRow(w, "tensordot_merge", "128x64x64 . 64x64x128", measure(io, TdotCase{ .allocator = allocator, .ws = &ws, .k = merged }), flops, peak);
    try writeContractRow(w, "tensordot_clone", "(64x128x64)^T . 64x64x128", measure(io, TdotCase{ .allocator = allocator, .ws = &ws, .k = cloned }), flops, peak);
    try w.flush();
}

const Pool = ansatz.Pool;

const EmptyJob = struct {
    pool: *Pool,
    fn noop(_: u8, _: usize, _: usize) void {}
    pub fn run(s: EmptyJob) void {
        s.pool.run(s.pool.size(), @as(u8, 0), noop);
    }
};

const ParCopy = struct {
    pool: *Pool,
    src: []const f64,
    dst: []f64,
    fn chunk(s: ParCopy, i: usize, w: usize) void {
        const lo = s.src.len * i / w;
        const hi = s.src.len * (i + 1) / w;
        @memcpy(s.dst[lo..hi], s.src[lo..hi]);
    }
    pub fn run(s: ParCopy) void {
        s.pool.run(s.pool.size(), s, chunk);
    }
};

fn ParBin(comptime op: ops.BinaryOp) type {
    return struct {
        pool: *Pool,
        a: View,
        b: View,
        c: View,
        pub fn run(s: @This()) void {
            ops.binaryParallel(s.pool, op, s.a, s.b, s.c) catch unreachable;
        }
    };
}

fn ParUn(comptime op: ops.UnaryOp) type {
    return struct {
        pool: *Pool,
        a: View,
        c: View,
        pub fn run(s: @This()) void {
            ops.unaryParallel(s.pool, op, s.a, s.c) catch unreachable;
        }
    };
}

fn ParRed(comptime op: ops.ReduceOp) type {
    return struct {
        pool: *Pool,
        a: View,
        pub fn run(s: @This()) void {
            std.mem.doNotOptimizeAway(ops.reduceParallel(s.pool, op, s.a) catch unreachable);
        }
    };
}

const ParAxis = struct {
    pool: *Pool,
    a: View,
    out: View,
    pub fn run(s: ParAxis) void {
        ops.reduceAxisParallel(s.pool, .sum, s.a, 0, s.out) catch unreachable;
    }
};

fn writeParallelRow(w: *Io.Writer, kernel: []const u8, threads: usize, n: usize, s: Stats, work: f64, unit: []const u8) !void {
    const rate = work / s.median;
    try w.print("{s},{d},{d},{d:.0},{d:.0},{d:.0},{d:.3},{s}\n", .{ kernel, threads, n, s.median, s.q1, s.q3, rate, unit });
    std.debug.print("{s:<10} t={d:<2} n={d:<9} {d:>12.2} {s}\n", .{ kernel, threads, n, rate, unit });
}

fn parallelSuite(io: Io, arena: Allocator, allocator: Allocator, rng: std.Random) !void {
    const file = try createCsv(io, arena, "parallel");
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var fw = file.writer(io, &buf);
    const w = &fw.interface;
    try writeHeader(w, io, arena, null);
    try w.print("# logical_cpus: {d}\n# threads column overrides the threads header; bytes per element: binary 24, unary 16, copy 16, reduction 8\n", .{try std.Thread.getCpuCount()});
    try w.print("kernel,threads,n,median_ns,q1_ns,q3_ns,rate,unit\n", .{});

    const big = 10_000_000;
    var a = try Tensor.init(allocator, &.{big});
    defer a.deinit(allocator);
    var b = try Tensor.init(allocator, &.{big});
    defer b.deinit(allocator);
    var c = try Tensor.init(allocator, &.{big});
    defer c.deinit(allocator);
    randomFill(a, rng, 0.1, 2);
    randomFill(b, rng, 0.1, 2);
    var col_out = try Tensor.init(allocator, &.{10_000});
    defer col_out.deinit(allocator);
    const cols = try a.view().reshape(&.{ 1_000, 10_000 });

    for ([_]usize{ 1, 2, 4, 8, 12, 15, 16 }) |t| {
        const pool = try Pool.init(allocator, io, t);
        defer pool.deinit(allocator);
        if (t > 1) try writeParallelRow(w, "empty_job", t, 0, measure(io, EmptyJob{ .pool = pool }), 1e9, "jobs/s");
        try writeParallelRow(w, "copy", t, big, measure(io, ParCopy{ .pool = pool, .src = a.data, .dst = c.data }), 16 * big, "GB/s");
        for ([_]usize{ 100_000, 1_000_000, big }) |n| {
            const av = try a.view().slice(0, 0, n, 1);
            const bv = try b.view().slice(0, 0, n, 1);
            const cv = try c.view().slice(0, 0, n, 1);
            const nf: f64 = @floatFromInt(n);
            try writeParallelRow(w, "add", t, n, measure(io, ParBin(.add){ .pool = pool, .a = av, .b = bv, .c = cv }), 24 * nf, "GB/s");
            try writeParallelRow(w, "mul", t, n, measure(io, ParBin(.mul){ .pool = pool, .a = av, .b = bv, .c = cv }), 24 * nf, "GB/s");
            try writeParallelRow(w, "sqrt", t, n, measure(io, ParUn(.sqrt){ .pool = pool, .a = av, .c = cv }), 16 * nf, "GB/s");
            try writeParallelRow(w, "exp", t, n, measure(io, ParUn(.exp){ .pool = pool, .a = av, .c = cv }), 16 * nf, "GB/s");
            try writeParallelRow(w, "sum", t, n, measure(io, ParRed(.sum){ .pool = pool, .a = av }), 8 * nf, "GB/s");
            try writeParallelRow(w, "max", t, n, measure(io, ParRed(.max){ .pool = pool, .a = av }), 8 * nf, "GB/s");
        }
        try writeParallelRow(w, "sum_axis0", t, big, measure(io, ParAxis{ .pool = pool, .a = cols, .out = col_out.view() }), 8 * big, "GB/s");
    }
    try w.flush();
}

fn ParFma(comptime chains: usize) type {
    return struct {
        pool: *Pool,
        fn chunk(_: @This(), _: usize, _: usize) void {
            FmaChains(chains).run(.{ .iters = fma_iters });
        }
        pub fn run(self: @This()) void {
            self.pool.run(self.pool.size(), self, chunk);
        }
    };
}

fn parallelFmaPeak(io: Io, pool: *Pool) f64 {
    var best: f64 = 0;
    inline for (.{ 4, 8, 16 }) |chains| {
        const s = measure(io, ParFma(chains){ .pool = pool });
        best = @max(best, @as(f64, @floatFromInt(pool.size() * 2 * W * chains * fma_iters)) / s.median);
    }
    return best;
}

const ParMatmul = struct {
    pool: *Pool,
    ws: *const gemm.Packed(gemm.parallel_config).Workspace,
    a: View,
    b: View,
    c: View,
    pub fn run(self: ParMatmul) void {
        gemm.Packed(gemm.parallel_config).matmulParallel(self.pool, self.ws, self.a, self.b, self.c) catch unreachable;
    }
};

fn gemmParallelSuite(io: Io, arena: Allocator, allocator: Allocator, rng: std.Random) !void {
    const file = try createCsv(io, arena, "gemm_parallel");
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var fw = file.writer(io, &buf);
    const w = &fw.interface;
    try writeHeader(w, io, arena, null);
    const pc = gemm.parallel_config;
    var masks_buf: [64]usize = undefined;
    try w.print("# gemm_parallel: mr={d} nr={d} mc={d} kc={d} nc={d}\n# logical_cpus: {d}\n# core_masks:", .{ pc.mr, pc.nr, pc.mc, pc.kc, pc.nc, try std.Thread.getCpuCount() });
    for (ansatz.pool.coreMasks(&masks_buf)) |m| try w.print(" 0x{x}", .{m});
    try w.print("\n# threads column overrides the threads header; pct_peak is against fma_peak measured on the same thread count\n", .{});
    try w.print("kernel,threads,m,n,k,median_ns,q1_ns,q3_ns,gflops,pct_peak\n", .{});
    const shapes = [_][3]usize{ .{ 256, 256, 256 }, .{ 512, 512, 512 }, .{ 1024, 1024, 1024 }, .{ 2048, 2048, 2048 }, .{ 4096, 256, 256 }, .{ 2048, 2048, 64 }, .{ 256, 4096, 256 } };
    var problems: [shapes.len]Problem = undefined;
    for (&problems, shapes) |*p, sh| p.* = try Problem.init(allocator, rng, sh[0], sh[1], sh[2]);
    defer for (&problems) |*p| p.deinit(allocator);
    for ([_]usize{ 1, 2, 4, 6, 8, 10, 12, 14, 15, 16 }) |t| {
        const pool = try Pool.init(allocator, io, t);
        defer pool.deinit(allocator);
        var ws = try gemm.Packed(pc).Workspace.init(allocator, t);
        defer ws.deinit(allocator);
        const peak = parallelFmaPeak(io, pool);
        try w.print("fma_peak,{d},0,0,0,0,0,0,{d:.3},100.0\n", .{ t, peak });
        std.debug.print("t={d:<2} fma peak {d:.1} GFLOP/s\n", .{ t, peak });
        for (problems) |p| {
            const s = measure(io, ParMatmul{ .pool = pool, .ws = &ws, .a = p.a.view(), .b = p.b.view(), .c = p.c.view() });
            const g = p.gflops(s);
            try w.print("matmul,{d},{d},{d},{d},{d:.0},{d:.0},{d:.0},{d:.3},{d:.1}\n", .{ t, p.m, p.n, p.k, s.median, s.q1, s.q3, g, 100 * g / peak });
            std.debug.print("t={d:<2} {d}x{d}x{d}: {d:.1} GFLOP/s ({d:.1}%)\n", .{ t, p.m, p.n, p.k, g, 100 * g / peak });
        }
    }
    try w.flush();
}

const linalg = ansatz.linalg;
const eig = ansatz.eig;
const LGemm = linalg.Gemm;
const eps = std.math.floatEps(f64);

// |A x - b|_inf / (|A|_inf |x|_inf n eps) for a contiguous n x n A.
fn backwardError(a: []const f64, x: []const f64, b: []const f64) f64 {
    const n = x.len;
    var r: f64 = 0;
    var an: f64 = 0;
    for (0..n) |i| {
        var s = -b[i];
        var sum: f64 = 0;
        for (a[i * n ..][0..n], x) |aij, xj| {
            s += aij * xj;
            sum += @abs(aij);
        }
        r = @max(r, @abs(s));
        an = @max(an, sum);
    }
    var xn: f64 = 0;
    for (x) |v| xn = @max(xn, @abs(v));
    return r / (an * xn * @as(f64, @floatFromInt(n)) * eps);
}

fn spdFill(allocator: Allocator, rng: std.Random, pool: *Pool, ws: *const LGemm.Workspace, a: Tensor) !void {
    const n = a.shape[0];
    var g = try Tensor.init(allocator, &.{ n, n });
    defer g.deinit(allocator);
    randomFill(g, rng, -1, 1);
    try LGemm.matmulParallel(pool, ws, try g.view().transpose(), g.view(), a.view());
    for (0..n) |i| a.data[i * n + i] += @floatFromInt(n);
}

const Factor = enum { lu, lu_reference, cholesky, cholesky_reference };

const Square = struct {
    n: usize,
    src: Tensor,
    work: Tensor,
    piv: []usize,

    fn init(allocator: Allocator, n: usize) !Square {
        var src = try Tensor.init(allocator, &.{ n, n });
        errdefer src.deinit(allocator);
        var work = try Tensor.init(allocator, &.{ n, n });
        errdefer work.deinit(allocator);
        return .{ .n = n, .src = src, .work = work, .piv = try allocator.alloc(usize, n) };
    }

    fn deinit(self: *Square, allocator: Allocator) void {
        self.src.deinit(allocator);
        self.work.deinit(allocator);
        allocator.free(self.piv);
    }

    // Backward error of one solve with the factors left in work.
    fn factorError(self: Square, comptime kind: Factor, allocator: Allocator, rng: std.Random) !f64 {
        const b = try allocator.alloc(f64, self.n);
        defer allocator.free(b);
        const x = try allocator.alloc(f64, self.n);
        defer allocator.free(x);
        for (b) |*v| v.* = rng.float(f64) * 2 - 1;
        @memcpy(x, b);
        const xv = try View.fromSlice(x, &.{self.n});
        switch (kind) {
            .lu, .lu_reference => try linalg.luSolve(self.work.view(), self.piv, xv),
            .cholesky, .cholesky_reference => {
                try linalg.solveTriangular(true, false, self.work.view(), xv);
                try linalg.solveTriangular(false, false, try self.work.view().transpose(), xv);
            },
        }
        return backwardError(self.src.data, x, b);
    }
};

fn FactorCase(comptime kind: Factor) type {
    return struct {
        allocator: Allocator,
        pool: *Pool,
        ws: *const LGemm.Workspace,
        p: *const Square,
        pub fn run(self: @This()) void {
            @memcpy(self.p.work.data, self.p.src.data);
            const a = self.p.work.view();
            switch (kind) {
                .lu => linalg.luFactorBlocked(self.allocator, self.pool, self.ws, a, self.p.piv) catch unreachable,
                .lu_reference => linalg.luFactor(a, self.p.piv) catch unreachable,
                .cholesky => linalg.choleskyBlocked(self.pool, self.ws, a) catch unreachable,
                .cholesky_reference => linalg.choleskyFactor(a) catch unreachable,
            }
            std.mem.doNotOptimizeAway(a.data.ptr);
        }
    };
}

const SolveCase = struct {
    allocator: Allocator,
    pool: *Pool,
    ws: *const LGemm.Workspace,
    a: View,
    b: View,
    pub fn run(self: SolveCase) void {
        var x = linalg.solveBlocked(self.allocator, self.pool, self.ws, self.a, self.b) catch unreachable;
        std.mem.doNotOptimizeAway(x.data.ptr);
        x.deinit(self.allocator);
    }
};

fn TrsmCase(comptime blocked: bool) type {
    return struct {
        pool: *Pool,
        ws: *const LGemm.Workspace,
        l: View,
        src: []const f64,
        b: View,
        pub fn run(self: @This()) void {
            @memcpy(self.b.data, self.src);
            if (blocked) linalg.solveTriangularBlocked(true, false, self.pool, self.ws, self.l, self.b) catch unreachable else linalg.solveTriangular(true, false, self.l, self.b) catch unreachable;
            std.mem.doNotOptimizeAway(self.b.data.ptr);
        }
    };
}

// Multi-second cases get three samples and no warm-up.
fn measureSlow(io: Io, ctx: anytype) Stats {
    var samples: [3]f64 = undefined;
    for (&samples) |*s| {
        const t = nowNs(io);
        ctx.run();
        s.* = nowNs(io) - t;
    }
    std.mem.sort(f64, &samples, {}, std.sort.asc(f64));
    return .{ .median = samples[1], .q1 = samples[0], .q3 = samples[2] };
}

const EigProblem = struct {
    n: usize,
    a: Tensor,
    b: Tensor,
    w: Tensor,
    v: Tensor,

    fn init(allocator: Allocator, rng: std.Random, pool: *Pool, ws: *const LGemm.Workspace, n: usize) !EigProblem {
        var a = try Tensor.init(allocator, &.{ n, n });
        errdefer a.deinit(allocator);
        for (0..n) |i| {
            for (0..i + 1) |j| {
                a.data[i * n + j] = rng.float(f64) * 2 - 1;
                a.data[j * n + i] = a.data[i * n + j];
            }
        }
        var b = try Tensor.init(allocator, &.{ n, n });
        errdefer b.deinit(allocator);
        try spdFill(allocator, rng, pool, ws, b);
        var w = try Tensor.init(allocator, &.{n});
        errdefer w.deinit(allocator);
        return .{ .n = n, .a = a, .b = b, .w = w, .v = try Tensor.init(allocator, &.{ n, n }) };
    }

    fn deinit(self: *EigProblem, allocator: Allocator) void {
        self.a.deinit(allocator);
        self.b.deinit(allocator);
        self.w.deinit(allocator);
        self.v.deinit(allocator);
    }

    // max(||A V - B V diag(w)||_F / ((||A||_F + ||B||_F max|w|) ||V||_F), ||V^T B V - I||_F) over n eps, with B = I unless generalized.
    fn eigenError(self: EigProblem, allocator: Allocator, pool: *Pool, ws: *const LGemm.Workspace, generalized: bool) !f64 {
        const n = self.n;
        var av = try Tensor.init(allocator, &.{ n, n });
        defer av.deinit(allocator);
        var bv = try self.v.view().clone(allocator);
        defer bv.deinit(allocator);
        var g = try Tensor.init(allocator, &.{ n, n });
        defer g.deinit(allocator);
        try LGemm.matmulParallel(pool, ws, self.a.view(), self.v.view(), av.view());
        if (generalized) try LGemm.matmulParallel(pool, ws, self.b.view(), self.v.view(), bv.view());
        try LGemm.matmulParallel(pool, ws, try self.v.view().transpose(), bv.view(), g.view());
        for (0..n) |i| {
            for (0..n) |j| av.data[i * n + j] -= bv.data[i * n + j] * self.w.data[j];
            g.data[i * n + i] -= 1;
        }
        const wmax = @max(@abs(self.w.data[0]), @abs(self.w.data[n - 1]));
        const bn = if (generalized) try linalg.matrixNorm(.frobenius, self.b.view()) else @sqrt(@as(f64, @floatFromInt(n)));
        const scale = (try linalg.matrixNorm(.frobenius, self.a.view()) + bn * wmax) * try linalg.matrixNorm(.frobenius, self.v.view());
        const r = try linalg.matrixNorm(.frobenius, av.view()) / scale;
        const o = try linalg.matrixNorm(.frobenius, g.view());
        return @max(r, o) / (@as(f64, @floatFromInt(n)) * eps);
    }
};

fn EigCase(comptime generalized: bool) type {
    return struct {
        allocator: Allocator,
        pool: *Pool,
        ws: *const LGemm.Workspace,
        p: *const EigProblem,
        pub fn run(self: @This()) void {
            const p = self.p;
            if (generalized) eig.eighGeneralized(self.allocator, self.pool, self.ws, p.a.view(), p.b.view(), p.w.view(), p.v.view()) catch unreachable else eig.eighJacobi(self.allocator, self.pool, p.a.view(), p.w.view(), p.v.view()) catch unreachable;
            std.mem.doNotOptimizeAway(p.v.data.ptr);
        }
    };
}

fn writeLinalgRow(w: *Io.Writer, kernel: []const u8, threads: usize, n: usize, nrhs: usize, s: Stats, copy: f64, flops: f64, err: f64) !void {
    const g = flops / @max(s.median - copy, 1);
    try w.print("{s},{d},{d},{d},{d:.0},{d:.0},{d:.0},{d:.0},{d:.3},{d:.3}\n", .{ kernel, threads, n, nrhs, s.median, s.q1, s.q3, copy, g, err });
    std.debug.print("{s:<18} t={d} n={d:<5} nrhs={d:<5} {d:>10.3} ms {d:>8.2} GFLOP/s  err {d:.3} n*eps\n", .{ kernel, threads, n, nrhs, s.median / 1e6, g, err });
}

fn timeFactor(comptime kind: Factor, w: *Io.Writer, io: Io, allocator: Allocator, rng: std.Random, pool: *Pool, ws: *const LGemm.Workspace, p: *const Square) !void {
    const copy = measure(io, Copy{ .src = p.src.data, .dst = p.work.data }).median;
    const s = measure(io, FactorCase(kind){ .allocator = allocator, .pool = pool, .ws = ws, .p = p });
    const nf: f64 = @floatFromInt(p.n);
    const flops = if (kind == .lu or kind == .lu_reference) 2 * nf * nf * nf / 3 else nf * nf * nf / 3;
    try writeLinalgRow(w, @tagName(kind), pool.size(), p.n, 0, s, copy, flops, try p.factorError(kind, allocator, rng));
}

fn linalgSuite(io: Io, arena: Allocator, allocator: Allocator, rng: std.Random) !void {
    const file = try createCsv(io, arena, "linalg");
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var fw = file.writer(io, &buf);
    const w = &fw.interface;
    try writeHeader(w, io, arena, null);
    try w.print("# threads column overrides the threads header. gflops uses nominal flops (lu and solve 2n^3/3, cholesky n^3/3, trsm n^2 nrhs, eigh and eigh_generalized n^3) over median minus copy_ns, where copy_ns refreshes the in-place input. err_neps: solve backward error over n eps for the factorizations and solve, max(residual, orthogonality) over n eps for the eigensolvers, 0 = not measured\n", .{});
    try w.print("kernel,threads,n,nrhs,median_ns,q1_ns,q3_ns,copy_ns,gflops,err_neps\n", .{});
    for ([_]usize{ 1, 8 }) |t| {
        const pool = try Pool.init(allocator, io, t);
        defer pool.deinit(allocator);
        var ws = try LGemm.Workspace.init(allocator, t);
        defer ws.deinit(allocator);
        for ([_]usize{ 256, 512, 1024, 2048, 4096 }) |n| {
            var p = try Square.init(allocator, n);
            defer p.deinit(allocator);
            randomFill(p.src, rng, -1, 1);
            if (t == 1 and n <= 2048) try timeFactor(.lu_reference, w, io, allocator, rng, pool, &ws, &p);
            try timeFactor(.lu, w, io, allocator, rng, pool, &ws, &p);
            var b = try Tensor.init(allocator, &.{n});
            defer b.deinit(allocator);
            randomFill(b, rng, -1, 1);
            const solve = SolveCase{ .allocator = allocator, .pool = pool, .ws = &ws, .a = p.src.view(), .b = b.view() };
            const s = measure(io, solve);
            var x = try linalg.solveBlocked(allocator, pool, &ws, p.src.view(), b.view());
            defer x.deinit(allocator);
            const nf: f64 = @floatFromInt(n);
            try writeLinalgRow(w, "solve", t, n, 1, s, 0, 2 * nf * nf * nf / 3, backwardError(p.src.data, x.data, b.data));
            try spdFill(allocator, rng, pool, &ws, p.src);
            if (t == 1 and n <= 2048) try timeFactor(.cholesky_reference, w, io, allocator, rng, pool, &ws, &p);
            try timeFactor(.cholesky, w, io, allocator, rng, pool, &ws, &p);
        }
        for ([_]usize{ 1024, 2048 }) |n| {
            var l = try Tensor.init(allocator, &.{ n, n });
            defer l.deinit(allocator);
            const inv_n = 1 / @as(f64, @floatFromInt(n));
            for (0..n) |i| {
                for (0..n) |j| l.data[i * n + j] = if (j < i) (rng.float(f64) * 2 - 1) * inv_n else if (j == i) 1 + rng.float(f64) else 0;
            }
            for ([_]usize{ 1, 64, n }) |nrhs| {
                var src = try Tensor.init(allocator, &.{ n, nrhs });
                defer src.deinit(allocator);
                randomFill(src, rng, -1, 1);
                var b = try Tensor.init(allocator, &.{ n, nrhs });
                defer b.deinit(allocator);
                const copy = measure(io, Copy{ .src = src.data, .dst = b.data }).median;
                const flops = @as(f64, @floatFromInt(n * n * nrhs));
                inline for (.{ false, true }) |blocked| {
                    if (blocked or t == 1) {
                        const s = measure(io, TrsmCase(blocked){ .pool = pool, .ws = &ws, .l = l.view(), .src = src.data, .b = b.view() });
                        try writeLinalgRow(w, if (blocked) "trsm" else "trsm_reference", t, n, nrhs, s, copy, flops, 0);
                    }
                }
            }
        }
        for ([_]usize{ 64, 128, 256, 512, 1024, 2000 }) |n| {
            if (n == 2000 and t == 1) continue;
            var p = try EigProblem.init(allocator, rng, pool, &ws, n);
            defer p.deinit(allocator);
            const nf: f64 = @floatFromInt(n);
            inline for (.{ false, true }) |generalized| {
                if (!generalized or (n >= 128 and n <= 1024)) {
                    const case = EigCase(generalized){ .allocator = allocator, .pool = pool, .ws = &ws, .p = &p };
                    const s = if (n >= 1024) measureSlow(io, case) else measure(io, case);
                    try writeLinalgRow(w, if (generalized) "eigh_generalized" else "eigh", t, n, 0, s, 0, nf * nf * nf, try p.eigenError(allocator, pool, &ws, generalized));
                }
            }
        }
        try w.flush();
    }
}

const mech = ansatz.mechanics;

fn writeAppsRow(w: *Io.Writer, kernel: []const u8, threads: usize, n: usize, s: Stats, err: f64, extra: f64) !void {
    try w.print("{s},{d},{d},{d:.0},{d:.0},{d:.0},{d:.3},{e:.3}\n", .{ kernel, threads, n, s.median, s.q1, s.q3, err, extra });
    std.debug.print("{s:<18} t={d} n={d:<9} {d:>12.3} ms  err {d:.3}  extra {e:.3}\n", .{ kernel, threads, n, s.median / 1e6, err, extra });
}

const ModesCase = struct {
    allocator: Allocator,
    pool: *Pool,
    ws: *const LGemm.Workspace,
    mass: View,
    stiff: View,
    omega: View,
    modes: View,
    pub fn run(self: ModesCase) void {
        mech.normalModes(self.allocator, self.pool, self.ws, self.mass, self.stiff, self.omega, self.modes) catch unreachable;
        std.mem.doNotOptimizeAway(self.modes.data.ptr);
    }
};

const EighFast = struct {
    allocator: Allocator,
    pool: *Pool,
    ws: *const LGemm.Workspace,
    p: *const EigProblem,
    pub fn run(self: EighFast) void {
        eig.eigh(self.allocator, self.pool, self.ws, self.p.a.view(), self.p.w.view(), self.p.v.view()) catch unreachable;
        std.mem.doNotOptimizeAway(self.p.v.data.ptr);
    }
};

const StepCase = struct {
    allocator: Allocator,
    pool: *Pool,
    q: []f64,
    qd: []f64,
    pub fn run(self: StepCase) void {
        mech.rk4Step(self.allocator, self.pool, mech.PendulumChain{ .m = 1, .l = 0.5, .g = 9.81 }, self.q, self.qd, 1e-4) catch unreachable;
        std.mem.doNotOptimizeAway(self.q.ptr);
    }
};

const MassSolveCase = struct {
    src: []const f64,
    work: View,
    rhs_src: []const f64,
    rhs: View,
    pub fn run(self: MassSolveCase) void {
        @memcpy(self.work.data, self.src);
        @memcpy(self.rhs.data, self.rhs_src);
        linalg.choleskyFactor(self.work) catch unreachable;
        linalg.solveTriangular(true, false, self.work, self.rhs) catch unreachable;
        linalg.solveTriangular(false, false, self.work.transpose() catch unreachable, self.rhs) catch unreachable;
        std.mem.doNotOptimizeAway(self.rhs.data.ptr);
    }
};

const InertiaCase = struct {
    pool: *Pool,
    points: View,
    masses: View,
    out: View,
    pub fn run(self: InertiaCase) void {
        mech.inertia(self.pool, self.points, self.masses, self.out) catch unreachable;
        std.mem.doNotOptimizeAway(self.out.data.ptr);
    }
};

const Body = enum { cube, sphere, cylinder };

fn fillBody(body: Body, rng: std.Random, pts: Tensor) void {
    const n = pts.shape[0];
    for (0..n) |i| {
        const p = pts.data[i * 3 ..][0..3];
        while (true) {
            for (p) |*x| x.* = rng.float(f64) * 2 - 1;
            const r2 = p[0] * p[0] + p[1] * p[1];
            switch (body) {
                .cube => {
                    for (p) |*x| x.* *= 0.5;
                    break;
                },
                .sphere => if (r2 + p[2] * p[2] <= 1) break,
                .cylinder => if (r2 <= 1) break,
            }
        }
    }
}

// Unit total mass: cube of side 1, sphere of radius 1, cylinder of radius 1 and height 2 along z.
fn bodyInertia(body: Body) [3]f64 {
    return switch (body) {
        .cube => .{ 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0 },
        .sphere => .{ 0.4, 0.4, 0.4 },
        .cylinder => .{ (3.0 + 4.0) / 12.0, (3.0 + 4.0) / 12.0, 0.5 },
    };
}

fn appsSuite(io: Io, arena: Allocator, allocator: Allocator, rng: std.Random) !void {
    const file = try createCsv(io, arena, "apps");
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var fw = file.writer(io, &buf);
    const w = &fw.interface;
    try writeHeader(w, io, arena, null);
    try w.print("# threads column overrides the threads header.\n", .{});
    try w.print("# chain_modes: fixed-fixed spring chain m=1.3 k=2.1 through normalModes; err_neps = max |omega - analytic| / (n eps omega_max), extra = max (1 - |<v_k, analytic mode>|) over all modes\n", .{});
    try w.print("# eigh, eigh_generalized: err_neps = max(residual, orthogonality) over n eps\n", .{});
    try w.print("# pendulum_step: one rk4Step (4 accelerations) of an n-link PendulumChain; pendulum_mass_solve: one Cholesky solve of its n x n mass matrix (accelerations does one per call)\n", .{});
    try w.print("# inertia_*: n uniform points of unit total mass; time is the same kernel for all bodies; err_neps = 0, extra = max |I - analytic| / I_max (Monte Carlo error ~ 1/sqrt(n))\n", .{});
    try w.print("kernel,threads,n,median_ns,q1_ns,q3_ns,err_neps,extra\n", .{});
    for ([_]usize{ 1, 8 }) |t| {
        const pool = try Pool.init(allocator, io, t);
        defer pool.deinit(allocator);
        var ws = try LGemm.Workspace.init(allocator, t);
        defer ws.deinit(allocator);

        for ([_]usize{ 16, 64, 256, 1024, 2000 }) |n| {
            const m = 1.3;
            const k = 2.1;
            var mass = try Tensor.zeros(allocator, &.{ n, n });
            defer mass.deinit(allocator);
            var stiff = try Tensor.zeros(allocator, &.{ n, n });
            defer stiff.deinit(allocator);
            var omega = try Tensor.init(allocator, &.{n});
            defer omega.deinit(allocator);
            var modes = try Tensor.init(allocator, &.{ n, n });
            defer modes.deinit(allocator);
            for (0..n) |i| {
                mass.data[i * n + i] = m;
                stiff.data[i * n + i] = 2 * k;
                if (i > 0) stiff.data[i * n + i - 1] = -k;
                if (i + 1 < n) stiff.data[i * n + i + 1] = -k;
            }
            const case = ModesCase{ .allocator = allocator, .pool = pool, .ws = &ws, .mass = mass.view(), .stiff = stiff.view(), .omega = omega.view(), .modes = modes.view() };
            const s = if (n >= 1024) measureSlow(io, case) else measure(io, case);
            const nf: f64 = @floatFromInt(n);
            const top = 2 * @sqrt(k / m);
            var werr: f64 = 0;
            var verr: f64 = 0;
            for (0..n) |c| {
                const theta = @as(f64, @floatFromInt(c + 1)) * std.math.pi / (nf + 1);
                werr = @max(werr, @abs(omega.data[c] - top * @sin(theta / 2)));
                var dot: f64 = 0;
                for (0..n) |j| dot += modes.data[j * n + c] * @sin(@as(f64, @floatFromInt(j + 1)) * theta);
                verr = @max(verr, @abs(1 - @abs(dot) * @sqrt(2 * m / (nf + 1))));
            }
            try writeAppsRow(w, "chain_modes", t, n, s, werr / (nf * eps * top), verr);
        }

        for ([_]usize{ 64, 256, 512, 1024, 2000 }) |n| {
            var p = try EigProblem.init(allocator, rng, pool, &ws, n);
            defer p.deinit(allocator);
            const fast = EighFast{ .allocator = allocator, .pool = pool, .ws = &ws, .p = &p };
            const s = if (n >= 1024) measureSlow(io, fast) else measure(io, fast);
            try writeAppsRow(w, "eigh", t, n, s, try p.eigenError(allocator, pool, &ws, false), 0);
            if (n >= 256) {
                const gen = EigCase(true){ .allocator = allocator, .pool = pool, .ws = &ws, .p = &p };
                const sg = if (n >= 1024) measureSlow(io, gen) else measure(io, gen);
                try writeAppsRow(w, "eigh_generalized", t, n, sg, try p.eigenError(allocator, pool, &ws, true), 0);
            }
        }

        for ([_]usize{ 2, 4, 8, 16, 32, 64, 128, 256 }) |n| {
            const q = try allocator.alloc(f64, n);
            defer allocator.free(q);
            const qd = try allocator.alloc(f64, n);
            defer allocator.free(qd);
            for (q) |*x| x.* = rng.float(f64) - 0.5;
            for (qd) |*x| x.* = rng.float(f64) * 2 - 1;
            const s = measure(io, StepCase{ .allocator = allocator, .pool = pool, .q = q, .qd = qd });
            try writeAppsRow(w, "pendulum_step", t, n, s, 0, 0);
            if (t == 1) {
                var mass = try Tensor.init(allocator, &.{ n, n });
                defer mass.deinit(allocator);
                var stiff = try Tensor.init(allocator, &.{ n, n });
                defer stiff.deinit(allocator);
                try mech.linearize(allocator, mech.PendulumChain{ .m = 1, .l = 0.5, .g = 9.81 }, q, mass.view(), stiff.view());
                var work = try Tensor.init(allocator, &.{ n, n });
                defer work.deinit(allocator);
                var rhs = try Tensor.init(allocator, &.{n});
                defer rhs.deinit(allocator);
                const solve = MassSolveCase{ .src = mass.data, .work = work.view(), .rhs_src = qd, .rhs = rhs.view() };
                try writeAppsRow(w, "pendulum_mass_solve", t, n, measure(io, solve), 0, 0);
            }
        }

        for ([_]usize{ 1_000, 10_000, 100_000, 1_000_000, 10_000_000 }) |n| {
            var pts = try Tensor.init(allocator, &.{ n, 3 });
            defer pts.deinit(allocator);
            var ms = try Tensor.full(allocator, &.{n}, 1 / @as(f64, @floatFromInt(n)));
            defer ms.deinit(allocator);
            var out: [9]f64 = undefined;
            const ov = try View.fromSlice(&out, &.{ 3, 3 });
            for ([_]Body{ .cube, .sphere, .cylinder }) |body| {
                fillBody(body, rng, pts);
                const s = measure(io, InertiaCase{ .pool = pool, .points = pts.view(), .masses = ms.view(), .out = ov });
                const expected = bodyInertia(body);
                const top = @max(expected[0], expected[2]);
                var err: f64 = 0;
                for (0..3) |i| {
                    for (0..3) |j| err = @max(err, @abs(out[i * 3 + j] - (if (i == j) expected[i] else 0)) / top);
                }
                try writeAppsRow(w, switch (body) {
                    .cube => "inertia_cube",
                    .sphere => "inertia_sphere",
                    .cylinder => "inertia_cylinder",
                }, t, n, s, 0, err);
            }
        }
        try w.flush();
    }
}

pub fn main(init: std.process.Init) !void {
    if (builtin.mode != .fast) {
        std.debug.print("benchmarks must be built with -Doptimize=ReleaseFast\n", .{});
        std.process.exit(1);
    }
    const io = init.io;
    const arena = init.arena.allocator();
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(arena);
    const suite = if (args.len > 1) args[1] else "";
    var prng = std.Random.DefaultPrng.init(4);
    const rng = prng.random();
    const all = std.mem.eql(u8, suite, "all");
    var ran = false;
    if (all or std.mem.eql(u8, suite, "roofline")) {
        try roofline(io, arena, allocator);
        ran = true;
    }
    if (all or std.mem.eql(u8, suite, "matmul")) {
        try matmulSuite(io, arena, allocator, rng);
        ran = true;
    }
    if (all or std.mem.eql(u8, suite, "tiles")) {
        try tilesSuite(io, arena, allocator, rng);
        ran = true;
    }
    if (all or std.mem.eql(u8, suite, "elementwise")) {
        try elementwiseSuite(io, arena, allocator, rng);
        ran = true;
    }
    if (all or std.mem.eql(u8, suite, "contract")) {
        try contractSuite(io, arena, allocator, rng);
        ran = true;
    }
    if (all or std.mem.eql(u8, suite, "gemm_parallel")) {
        try gemmParallelSuite(io, arena, allocator, rng);
        ran = true;
    }
    if (all or std.mem.eql(u8, suite, "parallel")) {
        try parallelSuite(io, arena, allocator, rng);
        ran = true;
    }
    if (all or std.mem.eql(u8, suite, "linalg")) {
        try linalgSuite(io, arena, allocator, rng);
        ran = true;
    }
    if (all or std.mem.eql(u8, suite, "apps")) {
        try appsSuite(io, arena, allocator, rng);
        ran = true;
    }
    if (!ran) {
        std.debug.print("usage: zig build bench -Doptimize=ReleaseFast -- roofline|matmul|tiles|elementwise|contract|parallel|gemm_parallel|linalg|apps|all\n", .{});
        std.process.exit(1);
    }
}
